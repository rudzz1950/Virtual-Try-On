"""Metric-guided meshing, seam welding, and RGBA atlas baking (Paper Eq. 6 & Table S6).

Implements:
  - Riemannian 2x2 SPD metric tensor M(q) combining:
      1. normal turn:     ||J_n e||^2 / theta^2
      2. midpoint gap:    (1 / 8*eps) * sum_k e^T |H_{x_k}| e
      3. surface length:  e^T G e / h_max^2
  - Adaptive interior site placement guided by local metric density sqrt(det(M))
    + Delaunay triangulation clipped strictly inside each chart polygon
    (with optional mmg2d CLI detection hook)
  - Union-Find seam welding of matched boundary pairs (preserving separate UV coords per chart)
  - RGBA texture atlas baking with nearest-neighbor gutter padding
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import Delaunay
from shapely.geometry import Point, Polygon
from shapely import covers, polygons
import trimesh

from ..config import MesherConfig
from .contours import ChartContour, extract_chart_contours
from .seam_pairing import BoundarySamples, SeamPair, pair_seam_boundaries, sample_chart_boundaries, synchronized_boundaries


@dataclass
class AtlasMeshResult:
    """Output of converting a continuous AtlasField to a textured mesh with native UVs."""

    mesh: trimesh.Trimesh  # Welded 3D mesh (connected across paired seams, open at unpaired edges)
    unwelded_mesh: trimesh.Trimesh  # Per-chart triangles (keeps split UV vertices intact)
    uv_per_vertex: np.ndarray  # (V_unwelded, 2) native atlas UV coordinates
    face_chart_ids: np.ndarray  # (F,) chart ID per face
    atlas_texture: np.ndarray  # (H, W, 4) uint8 RGBA texture baked from a(q)
    charts: list[ChartContour]
    seam_pairs: list[SeamPair]
    boundary_samples: BoundarySamples
    weld_map: np.ndarray  # (V_unwelded,) -> welded vertex index


def _abs_sym_2x2(h00: np.ndarray, h01: np.ndarray, h11: np.ndarray) -> np.ndarray:
    """Compute matrix absolute value |H| (eigenvalues replaced by |lambda_i|) for batched 2x2 symmetric matrices."""
    # Exact closed-form 2x2 eigendecomposition
    tr = 0.5 * (h00 + h11)
    df = 0.5 * (h00 - h11)
    rad = np.sqrt(df * df + h01 * h01)
    l1 = tr + rad
    l2 = tr - rad
    a1 = np.abs(l1)
    a2 = np.abs(l2)

    # Eigenvector angle phi
    phi = 0.5 * np.arctan2(2.0 * h01, h00 - h11)
    c = np.cos(phi)
    s = np.sin(phi)
    cc, ss, cs = c * c, s * s, c * s

    out = np.empty(h00.shape + (2, 2), dtype=np.float32)
    out[..., 0, 0] = a1 * cc + a2 * ss
    out[..., 0, 1] = (a1 - a2) * cs
    out[..., 1, 0] = out[..., 0, 1]
    out[..., 1, 1] = a1 * ss + a2 * cc
    return out


def compute_riemannian_metric(
    uv: np.ndarray,
    eval_xyz_fn: Callable[[np.ndarray], np.ndarray],
    bbox_diag: float,
    cfg: MesherConfig,
    du_eps: float = 1e-3,
    uv_bounds: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> np.ndarray:
    """Evaluate the 2x2 SPD Riemannian metric tensor M(q) of Paper Eq. (6).

    e^T M e = ||J_n e||^2 / theta^2 + (1 / (8 eps)) sum_{k=1}^3 e^T |H_{x_k}| e + e^T G e / h_max^2

    Args:
        uv: (Q, 2) UV coordinates inside a single chart.
        eval_xyz_fn: callable mapping (Q, 2) UV -> (Q, 3) 3D positions.
        bbox_diag: Bounding-box diagonal L of the decoded surface.
        cfg: MesherConfig tolerances (theta_deg, eps_ratio, hmax_divisor).
        du_eps: Finite-difference step in UV (clamped cleanly inside `uv_bounds`).
        uv_bounds: (u0, v0, u1, v1) bounds of the chart to avoid crossing cuts.

    Returns:
        (Q, 2, 2) float32 symmetric positive-definite metric matrices.
    """
    pts = np.asarray(uv, dtype=np.float32)
    u0, v0, u1, v1 = uv_bounds
    h = float(du_eps)
    # Keep finite-difference stencil inside the chart domain
    h_u = min(h, 0.25 * max(u1 - u0, 1e-4))
    h_v = min(h, 0.25 * max(v1 - v0, 1e-4))

    uc = np.clip(pts[:, 0], u0 + h_u, u1 - h_u)
    vc = np.clip(pts[:, 1], v0 + h_v, v1 - h_v)

    def _pt(du: float, dv: float) -> np.ndarray:
        return np.stack([uc + du, vc + dv], axis=-1).astype(np.float32)

    p00 = eval_xyz_fn(_pt(0.0, 0.0)).astype(np.float32)
    pp0 = eval_xyz_fn(_pt(+h_u, 0.0)).astype(np.float32)
    pm0 = eval_xyz_fn(_pt(-h_u, 0.0)).astype(np.float32)
    p0p = eval_xyz_fn(_pt(0.0, +h_v)).astype(np.float32)
    p0m = eval_xyz_fn(_pt(0.0, -h_v)).astype(np.float32)
    ppp = eval_xyz_fn(_pt(+h_u, +h_v)).astype(np.float32)
    ppm = eval_xyz_fn(_pt(+h_u, -h_v)).astype(np.float32)
    pmp = eval_xyz_fn(_pt(-h_u, +h_v)).astype(np.float32)
    pmm = eval_xyz_fn(_pt(-h_u, -h_v)).astype(np.float32)

    # First derivatives and first fundamental form G = J_x^T J_x
    xu = (pp0 - pm0) / (2.0 * h_u)
    xv = (p0p - p0m) / (2.0 * h_v)
    g00 = np.sum(xu * xu, axis=-1)
    g01 = np.sum(xu * xv, axis=-1)
    g11 = np.sum(xv * xv, axis=-1)

    # Second derivatives (Hessians H_{x_k}) and |H_{x_k}|
    xuu = (pp0 - 2.0 * p00 + pm0) / (h_u * h_u)
    xvv = (p0p - 2.0 * p00 + p0m) / (h_v * h_v)
    xuv = (ppp - ppm - pmp + pmm) / (4.0 * h_u * h_v)

    eps = max(cfg.eps_ratio * bbox_diag, 1e-6)
    h_sum = np.zeros((len(pts), 2, 2), dtype=np.float32)
    for k in range(3):
        h_sum += _abs_sym_2x2(xuu[:, k], xuv[:, k], xvv[:, k])
    m_gap = h_sum / (8.0 * eps)

    # Normal Jacobian term ||J_n e||^2 / theta^2
    def _normal_at(p_center: np.ndarray, pu_p: np.ndarray, pu_m: np.ndarray, pv_p: np.ndarray, pv_m: np.ndarray) -> np.ndarray:
        du = (pu_p - pu_m) / (2.0 * h_u)
        dv = (pv_p - pv_m) / (2.0 * h_v)
        cr = np.cross(dv, du)
        return cr / np.maximum(np.linalg.norm(cr, axis=-1, keepdims=True), 1e-8)

    # Fast one-sided normal finite differences reusing already-evaluated 9-point stencil
    def _n_fd(d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
        cr = np.cross(d2, d1)
        return cr / np.maximum(np.linalg.norm(cr, axis=-1, keepdims=True), 1e-8)

    n_up = _n_fd((pp0 - p00) / h_u, (ppp - ppm) / (2.0 * h_v))
    n_um = _n_fd((p00 - pm0) / h_u, (pmp - pmm) / (2.0 * h_v))
    n_vp = _n_fd((ppp - pmp) / (2.0 * h_u), (p0p - p00) / h_v)
    n_vm = _n_fd((ppm - pmm) / (2.0 * h_u), (p00 - p0m) / h_v)
    _ = _normal_at  # keep helper clear

    nu = (n_up - n_um) / h_u
    nv = (n_vp - n_vm) / h_v
    theta = np.deg2rad(max(cfg.theta_deg, 1.0))
    inv_t2 = 1.0 / (theta * theta)
    m_norm = np.empty((len(pts), 2, 2), dtype=np.float32)
    m_norm[:, 0, 0] = np.sum(nu * nu, axis=-1) * inv_t2
    m_norm[:, 0, 1] = np.sum(nu * nv, axis=-1) * inv_t2
    m_norm[:, 1, 0] = m_norm[:, 0, 1]
    m_norm[:, 1, 1] = np.sum(nv * nv, axis=-1) * inv_t2

    # Surface-length term e^T G e / h_max^2
    h_max = max(bbox_diag / max(cfg.hmax_divisor, 1.0), 1e-5)
    inv_h2 = 1.0 / (h_max * h_max)
    m_len = np.empty((len(pts), 2, 2), dtype=np.float32)
    m_len[:, 0, 0] = g00 * inv_h2
    m_len[:, 0, 1] = g01 * inv_h2
    m_len[:, 1, 0] = m_len[:, 0, 1]
    m_len[:, 1, 1] = g11 * inv_h2

    metric = m_norm + m_gap + m_len
    # Floor eigenvalues mildly for numerical SPD stability
    metric[:, 0, 0] = np.maximum(metric[:, 0, 0], 1e-4)
    metric[:, 1, 1] = np.maximum(metric[:, 1, 1], 1e-4)
    return metric


def metric_edge_length(e_uv: np.ndarray, metric: np.ndarray) -> np.ndarray:
    """Compute Riemannian edge length sqrt(e^T M e)."""
    val = np.einsum("...i,...ij,...j->...", e_uv, metric, e_uv)
    return np.sqrt(np.maximum(val, 0.0))


def _mesh_single_chart_adaptive(
    chart_id: int,
    boundary_uv: np.ndarray,
    eval_xyz_fn: Callable[[np.ndarray], np.ndarray],
    bbox_diag: float,
    cfg: MesherConfig,
    max_interior_pts: int = 360,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Triangulate one chart with boundary vertices kept fixed & metric-weighted interior sites.

    Returns:
        uv_verts: (V, 2) with first `len(boundary_uv)` entries identical to `boundary_uv`
        faces: (F, 3) int64 indices strictly inside chart polygon
        n_boundary: number of leading boundary vertices
    """
    b_uv = np.asarray(boundary_uv, dtype=np.float32)
    n_b = len(b_uv)
    poly = Polygon(b_uv)
    if not poly.is_valid:
        poly = poly.buffer(0.0)

    u0, v0, u1, v1 = float(b_uv[:, 0].min()), float(b_uv[:, 1].min()), float(b_uv[:, 0].max()), float(b_uv[:, 1].max())
    # Build candidate interior lattice & compute metric density sqrt(det(M))
    n_lat = max(8, min(28, int(round(np.sqrt(max_interior_pts * 2.5)))))
    lu = np.linspace(u0, u1, n_lat, dtype=np.float32)[1:-1]
    lv = np.linspace(v0, v1, n_lat, dtype=np.float32)[1:-1]

    interior_uv = np.empty((0, 2), dtype=np.float32)
    if len(lu) > 0 and len(lv) > 0:
        uu, vv = np.meshgrid(lu, lv, indexing="xy")
        cand = np.stack([uu.ravel(), vv.ravel()], axis=-1)
        inside_mask = np.array([poly.contains(Point(float(p[0]), float(p[1]))) for p in cand], dtype=bool)
        cand = cand[inside_mask]

        if len(cand) > 0:
            # Evaluate metric density on interior candidates to concentrate triangles on high curvature
            m_cand = compute_riemannian_metric(
                cand, eval_xyz_fn, bbox_diag=bbox_diag, cfg=cfg, uv_bounds=(u0, v0, u1, v1)
            )
            det_m = np.maximum(
                m_cand[:, 0, 0] * m_cand[:, 1, 1] - m_cand[:, 0, 1] * m_cand[:, 1, 0],
                1e-8,
            )
            density = np.sqrt(det_m)
            target_n = min(len(cand), max(16, int(max_interior_pts * min(1.0, (u1 - u0) * (v1 - v0) * 6.0 + 0.35))))
            # Always keep a coarse uniform scaffold (prevents holes) + density-weighted samples
            if len(cand) <= target_n:
                interior_uv = cand
            else:
                rng = np.random.default_rng(seed + chart_id * 37)
                n_uni = target_n // 2
                n_curv = target_n - n_uni
                uni_idx = np.linspace(0, len(cand) - 1, n_uni, dtype=np.int64)
                probs = density / density.sum()
                curv_idx = rng.choice(len(cand), size=n_curv, replace=False, p=probs)
                keep = np.unique(np.concatenate([uni_idx, curv_idx]))
                interior_uv = cand[keep]

    all_uv = np.concatenate([b_uv, interior_uv], axis=0) if len(interior_uv) > 0 else b_uv
    tri = Delaunay(all_uv)
    simplices = tri.simplices.astype(np.int64)

    # A sliver outside a nearly straight seam can have a rounded centroid
    # inside the panel. Require the entire triangle to be covered.
    faces = simplices[covers(poly, polygons(all_uv[simplices]))]
    if not len(faces):
        raise ValueError("No interior triangles for chart %d" % chart_id)
    return all_uv, faces, n_b


def front_projection(mesh: trimesh.Trimesh) -> np.ndarray:
    """Continuous 2D print coordinates for a rest-pose garment, shared at welds.

    Use for a frontal graphic or plaid. Depth is ignored, so the back repeats
    the front and steeply angled surfaces can stretch the print.
    """
    xy = np.asarray(mesh.vertices)[:, :2]
    span = np.ptp(xy, axis=0)
    return (xy - xy.min(axis=0) - span / 2) / max(span.max(), 1e-8) + .5


def bake_rgba_atlas(
    eval_appearance_fn: Callable[[np.ndarray], np.ndarray],
    support_grid: np.ndarray,
    res: int = 512,
    gutter_px: int = 8,
    *, boundary: BoundarySamples | None = None, seam_pairs: list[SeamPair] | None = None,
) -> np.ndarray:
    """Bake continuous appearance field a(q) into an RGBA texture image with gutter dilation."""
    lin = np.linspace(0.0, 1.0, res, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin, indexing="xy")
    uv = np.stack([uu.ravel(), vv.ravel()], axis=-1)

    # Resize/sample support mask to texture resolution
    sh, sw = support_grid.shape
    iy = np.clip(np.round(vv * (sh - 1)).astype(np.int64), 0, sh - 1)
    ix = np.clip(np.round(uu * (sw - 1)).astype(np.int64), 0, sw - 1)
    inside = support_grid[iy, ix] <= 0.0

    rgba = np.zeros((res, res, 4), dtype=np.float32)
    flat_inside = inside.ravel()
    if flat_inside.any():
        rgba_in = np.asarray(eval_appearance_fn(uv[flat_inside]), dtype=np.float32)
        rgba.reshape(-1, 4)[flat_inside] = np.clip(rgba_in[:, :4], 0.0, 1.0)

    if boundary is not None and seam_pairs:
        _align_seam_texels(rgba, inside, boundary, seam_pairs)

    # Nearest-neighbor gutter padding (prevents bilinear seam bleeding)
    if gutter_px > 0 and inside.any() and (~inside).any():
        dist, indices = distance_transform_edt(~inside, return_indices=True)
        pad_mask = (~inside) & (dist <= float(gutter_px))
        rgba[pad_mask] = rgba[indices[0][pad_mask], indices[1][pad_mask]]

    return np.clip(np.round(rgba * 255.0), 0, 255).astype(np.uint8)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def paired_boundary_edges(boundary, pairs):
    """Yield the two UV edges of each weld in matching direction."""
    welds = _UnionFind(len(boundary.uv))
    for pair in pairs:
        welds.union(pair.idx_a, pair.idx_b)
    seen = {}
    for start, end in boundary.chart_slices:
        for i in range(start, end):
            j = i + 1 if i + 1 < end else start
            a, b = welds.find(i), welds.find(j)
            key = min(a, b), max(a, b)
            edge = (i, j) if a < b else (j, i)
            if key in seen:
                yield seen[key], edge
            else:
                seen[key] = edge


def _align_seam_texels(rgba, inside, boundary, pairs):
    """Share a narrow border across cuts before extending the texture gutter."""
    res = len(rgba)
    uv = boundary.uv * (res - 1)
    links = [(p.idx_a, p.idx_b) for p in pairs]
    samples = [uv[links]]
    for edges in paired_boundary_edges(boundary, pairs):
        a, b = uv[np.array(edges)].transpose(1, 0, 2)
        # Subdivide both sides together until each step is at most half a texel.
        steps = 2
        while steps < 2*np.abs(b-a).max():
            steps *= 2
        t = np.arange(1, steps)[:, None, None] / steps
        samples.append(a + t*(b-a))
    xy = np.rint(np.concatenate(samples)).astype(int).clip(0, res-1)
    pixels, inverse = np.unique(xy[..., 1]*res + xy[..., 0], return_inverse=True)
    groups = _UnionFind(len(pixels))
    for a, b in inverse.reshape(-1, 2):
        groups.union(int(a), int(b))
    # Nearest rounding can put both sides outside the mask. Pull those
    # colors from their own interiors before computing one shared border.
    if not inside.any():
        return
    y, x = np.divmod(pixels, res)
    nearest = distance_transform_edt(~inside, return_distances=False, return_indices=True)
    colors = rgba[tuple(nearest[:, y, x])]
    roots = np.array([groups.find(i) for i in range(len(pixels))])
    total = np.zeros((len(pixels), 4))
    np.add.at(total, roots, colors)
    rgba[y, x] = total[roots] / np.bincount(roots)[roots, None]
    inside[y, x] = True


def atlas_field_to_mesh(
    eval_xyz_fn: Callable[[np.ndarray], np.ndarray],
    eval_appearance_fn: Callable[[np.ndarray], np.ndarray],
    eval_support_fn: Callable[[np.ndarray], np.ndarray],
    cfg: MesherConfig,
    eval_boundary_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    use_boundary_heads: bool = True,
    seam_uv_step: float = 0.02,
    seam_match_radius: float = 0.025,
    max_interior_pts_per_chart: int = 360,
    min_chart_area_uv: float = 1e-3,
    use_raw_contours: list[ChartContour] | None = None,
) -> AtlasMeshResult:
    """Convert any continuous AtlasField evaluator into a seam-welded, textured mesh with native UVs.

    Works identically with:
      - Analytical parametric `GarmentAtlas` fields (Phase 3 verification)
      - Trained `AtlasFieldVAE` neural decoders (Phase 2 -> Phase 3 handoff)
    """
    g_res = cfg.uv_grid_res
    lin = np.linspace(0.0, 1.0, g_res, dtype=np.float32)
    uu, vv = np.meshgrid(lin, lin, indexing="xy")
    uv_grid = np.stack([uu.ravel(), vv.ravel()], axis=-1)
    supp_grid = np.asarray(eval_support_fn(uv_grid), dtype=np.float32).reshape(g_res, g_res)

    charts = (
        use_raw_contours
        if use_raw_contours is not None
        else extract_chart_contours(supp_grid, support_fn=eval_support_fn, min_area_uv=min_chart_area_uv)
    )
    if not charts:
        raise RuntimeError("No UV charts found where support s(q) <= 0")

    # Resample chart boundaries uniformly and pair cuts via T_hat(q) + open-boundary filtering
    synced = None
    if use_boundary_heads and eval_boundary_fn is not None:
        synced = synchronized_boundaries(charts, eval_xyz_fn, eval_boundary_fn,
                                         seam_uv_step, seam_match_radius)
    if synced is not None:
        bnd_samples, seam_pairs = synced
    else:
        bnd_samples = sample_chart_boundaries(
            charts=charts,
            eval_xyz_fn=eval_xyz_fn,
            eval_boundary_fn=eval_boundary_fn,
            uv_step=seam_uv_step,
        )
        seam_pairs = pair_seam_boundaries(
            samples=bnd_samples,
            charts=charts,
            match_radius=seam_match_radius,
            use_boundary_heads=use_boundary_heads,
        )

    bbox_min = bnd_samples.xyz.min(axis=0)
    bbox_max = bnd_samples.xyz.max(axis=0)
    bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))
    bbox_diag = max(bbox_diag, 1e-3)

    # Mesh each chart interior keeping the exact resampled boundary vertices fixed
    verts_list = []
    uvs_list = []
    faces_list = []
    face_cid_list = []
    bnd_global_to_vert = np.full(len(bnd_samples.uv), -1, dtype=np.int64)
    v_offset = 0

    for c_idx, c in enumerate(charts):
        s_start, s_end = bnd_samples.chart_slices[c_idx]
        c_b_uv = bnd_samples.uv[s_start:s_end]
        uv_c, faces_c, n_b = _mesh_single_chart_adaptive(
            chart_id=c.chart_id,
            boundary_uv=c_b_uv,
            eval_xyz_fn=eval_xyz_fn,
            bbox_diag=bbox_diag,
            cfg=cfg,
            max_interior_pts=max_interior_pts_per_chart,
        )
        xyz_c = np.asarray(eval_xyz_fn(uv_c), dtype=np.float32)

        bnd_global_to_vert[s_start:s_end] = np.arange(v_offset, v_offset + n_b, dtype=np.int64)
        verts_list.append(xyz_c)
        uvs_list.append(uv_c)
        faces_list.append(faces_c + v_offset)
        face_cid_list.append(np.full(len(faces_c), c.chart_id, dtype=np.int64))
        v_offset += len(uv_c)

    unwelded_verts = np.concatenate(verts_list, axis=0)
    unwelded_uvs = np.concatenate(uvs_list, axis=0)
    unwelded_faces = np.concatenate(faces_list, axis=0)
    face_chart_ids = np.concatenate(face_cid_list, axis=0)

    # Weld paired seam vertices via Union-Find while preserving separate render UVs per chart side
    uf = _UnionFind(len(unwelded_verts))
    for pair in seam_pairs:
        va = int(bnd_global_to_vert[pair.idx_a])
        vb = int(bnd_global_to_vert[pair.idx_b])
        if va >= 0 and vb >= 0:
            uf.union(va, vb)

    roots = np.array([uf.find(i) for i in range(len(unwelded_verts))], dtype=np.int64)
    unique_roots, inverse = np.unique(roots, return_inverse=True)

    welded_verts = np.zeros((len(unique_roots), 3), dtype=np.float32)
    counts = np.zeros((len(unique_roots), 1), dtype=np.float32)
    np.add.at(welded_verts, inverse, unwelded_verts)
    np.add.at(counts, inverse, 1.0)
    welded_verts = welded_verts / np.maximum(counts, 1.0)
    welded_faces = inverse[unwelded_faces]

    # Sample vertex RGBA colors for quick preview alongside baked RGBA atlas texture
    unwelded_rgba = np.clip(
        np.round(np.asarray(eval_appearance_fn(unwelded_uvs), dtype=np.float32)[:, :4] * 255.0),
        0,
        255,
    ).astype(np.uint8)
    unwelded_mesh = trimesh.Trimesh(
        vertices=unwelded_verts, faces=unwelded_faces, vertex_colors=unwelded_rgba, process=False
    )

    welded_rgba = np.zeros((len(unique_roots), 4), dtype=np.float32)
    np.add.at(welded_rgba, inverse, unwelded_rgba.astype(np.float32))
    welded_rgba = np.clip(np.round(welded_rgba / np.maximum(counts, 1.0)), 0, 255).astype(np.uint8)
    welded_mesh = trimesh.Trimesh(
        vertices=welded_verts, faces=welded_faces, vertex_colors=welded_rgba, process=False
    )

    # Mirrored panels may traverse their shared cut in the same direction.
    if not welded_mesh.is_winding_consistent:
        before = welded_mesh.faces.copy()
        trimesh.repair.fix_winding(welded_mesh)
        flipped = np.any(before != welded_mesh.faces, axis=1)
        unwelded_mesh.faces[flipped] = unwelded_mesh.faces[flipped, ::-1]

    atlas_tex = bake_rgba_atlas(
        eval_appearance_fn=eval_appearance_fn,
        support_grid=supp_grid,
        res=cfg.texture_res,
        gutter_px=cfg.texture_gutter_px,
        boundary=bnd_samples, seam_pairs=seam_pairs,
    )

    return AtlasMeshResult(
        mesh=welded_mesh,
        unwelded_mesh=unwelded_mesh,
        uv_per_vertex=unwelded_uvs,
        face_chart_ids=face_chart_ids,
        atlas_texture=atlas_tex,
        charts=charts,
        seam_pairs=seam_pairs,
        boundary_samples=bnd_samples,
        weld_map=inverse,
    )
