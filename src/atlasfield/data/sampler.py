"""5-set AtlasField surface and support sampler (Paper Sec. 3.2 & Table S1).

Samples:
  - U (Uniform): Evenly across charts with guaranteed minimum per chart
  - C (Curvature): 25% on sharp creases/folds, 75% curvature-weighted
  - B (Boundary): Chart contours with partner UVs T(q), cut segments, and open labels
  - T (Texture): Weighted by ||grad a_RGB||^4 to preserve fine prints & logos
  - O (Support): 60% within 2 px of boundary, 20% at 2-8 px, 20% farther (decoder-only)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import SamplerConfig
from .parametric_garments import EdgeSide, GarmentAtlas, edge_point_local


@dataclass
class SurfaceSampleSet:
    """Surface samples used as encoder inputs and decoder queries (U, C, T)."""

    uv: np.ndarray  # (M, 2) in [0, 1]^2
    xyz: np.ndarray  # (M, 3) in [-1, 1]^3
    rgba: np.ndarray  # (M, 4) in [0, 1]^4
    support: np.ndarray  # (M, 1) truncated UV SDF in [-1, 1]
    du: np.ndarray  # (M, 3) dx/du
    dv: np.ndarray  # (M, 3) dx/dv
    normal: np.ndarray  # (M, 3) unit normal
    chart_id: np.ndarray  # (M,) int panel index


@dataclass
class BoundarySampleSet(SurfaceSampleSet):
    """Boundary contour samples (B) with seam partner & cut-segment supervision."""

    partner_uv: np.ndarray  # (M, 2) in [0, 1]^2 (equals uv when open)
    partner_xyz: np.ndarray  # (M, 3)
    partner_normal: np.ndarray  # (M, 3)
    is_open: np.ndarray  # (M, 1) float32 in {0.0, 1.0}
    seg_uv_a: np.ndarray  # (M, 3, 2) start, mid, end UVs on this cut side
    seg_uv_b: np.ndarray  # (M, 3, 2) matching UVs on partner cut side
    seg_ref_vec: np.ndarray  # (M, 3) reference 3D vector (end - start)


@dataclass
class SupportSampleSet:
    """Decoder-only UV support samples (O) concentrated near chart boundaries."""

    uv: np.ndarray  # (M, 2) in [0, 1]^2
    support: np.ndarray  # (M, 1) truncated UV SDF in [-1, 1]


@dataclass
class AtlasFieldBatch:
    """Complete 5-set training/evaluation sample bundle for one garment asset."""

    name: str
    uniform: SurfaceSampleSet
    curvature: SurfaceSampleSet
    boundary: BoundarySampleSet
    texture: SurfaceSampleSet
    support: SupportSampleSet


def compute_uv_support_sdf(
    uv: np.ndarray,
    uv_boxes: list[tuple[float, float, float, float]],
    truncation: float = 0.008,
) -> np.ndarray:
    """Compute exact truncated signed distance s(q) in [-1, 1] to rectangular chart boundaries.

    Convention (Paper Eq. 1 & Sec. A.1):
      - s(q) <= 0 inside chart support S
      - s(q) == 0 on chart boundaries dS
      - s(q) > 0 outside charts
      - Truncated at `truncation` (0.8% of atlas side = 8 px at 1024^2) and scaled to [-1, 1].
    """
    pts = np.asarray(uv, dtype=np.float32)
    u = pts[..., 0]
    v = pts[..., 1]

    best_sd = np.full(u.shape, np.inf, dtype=np.float32)
    for u0, v0, u1, v1 in uv_boxes:
        dx_out = np.maximum(np.maximum(u0 - u, 0.0), u - u1)
        dy_out = np.maximum(np.maximum(v0 - v, 0.0), v - v1)
        dist_out = np.sqrt(dx_out * dx_out + dy_out * dy_out)

        dist_in = np.minimum(np.minimum(u - u0, u1 - u), np.minimum(v - v0, v1 - v))
        inside = (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1)
        sd = np.where(inside, -dist_in, dist_out)
        best_sd = np.minimum(best_sd, sd)

    return np.clip(best_sd / max(truncation, 1e-6), -1.0, 1.0)[..., None].astype(np.float32)


def _subtract_intervals(
    covered: list[tuple[float, float]], eps: float = 1e-5
) -> list[tuple[float, float]]:
    """Return sub-intervals of [0, 1] NOT covered by any interval in `covered`."""
    if not covered:
        return [(0.0, 1.0)]
    normed = sorted((min(a, b), max(a, b)) for a, b in covered)
    merged: list[tuple[float, float]] = []
    for a, b in normed:
        if not merged or a > merged[-1][1] + eps:
            merged.append((a, b))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))

    open_parts: list[tuple[float, float]] = []
    cursor = 0.0
    for a, b in merged:
        if a - cursor > eps:
            open_parts.append((cursor, a))
        cursor = max(cursor, b)
    if 1.0 - cursor > eps:
        open_parts.append((cursor, 1.0))
    return open_parts


def _eval_panel_surface(
    atlas: GarmentAtlas,
    panel_idx: int,
    s: np.ndarray,
    t: np.ndarray,
    uv_boxes: list[tuple[float, float, float, float]],
    truncation: float,
) -> SurfaceSampleSet:
    panel = atlas.panels[panel_idx]
    uv = panel.local_to_atlas_uv(s, t)
    xyz = panel.eval_xyz(s, t)
    rgba = panel.eval_rgba(s, t)
    du, dv, normal = panel.eval_tangents_and_normal(s, t)
    support = compute_uv_support_sdf(uv, uv_boxes, truncation=truncation)
    chart_id = np.full((len(s),), panel_idx, dtype=np.int64)
    return SurfaceSampleSet(
        uv=uv, xyz=xyz, rgba=rgba, support=support, du=du, dv=dv, normal=normal, chart_id=chart_id
    )


def _concat_surface_sets(sets: list[SurfaceSampleSet]) -> SurfaceSampleSet:
    return SurfaceSampleSet(
        uv=np.concatenate([x.uv for x in sets], axis=0),
        xyz=np.concatenate([x.xyz for x in sets], axis=0),
        rgba=np.concatenate([x.rgba for x in sets], axis=0),
        support=np.concatenate([x.support for x in sets], axis=0),
        du=np.concatenate([x.du for x in sets], axis=0),
        dv=np.concatenate([x.dv for x in sets], axis=0),
        normal=np.concatenate([x.normal for x in sets], axis=0),
        chart_id=np.concatenate([x.chart_id for x in sets], axis=0),
    )


def _allocate_counts(weights: np.ndarray, total: int, min_each: int = 0) -> np.ndarray:
    n = len(weights)
    if min_each * n > total:
        min_each = total // n
    counts = np.full(n, min_each, dtype=np.int64)
    rem = total - int(counts.sum())
    if rem > 0:
        probs = np.maximum(weights, 1e-8)
        probs = probs / probs.sum()
        raw = probs * rem
        add = np.floor(raw).astype(np.int64)
        counts += add
        leftover = rem - int(add.sum())
        if leftover > 0:
            order = np.argsort(-(raw - add))
            counts[order[:leftover]] += 1
    return counts


def _sample_uniform(
    atlas: GarmentAtlas,
    cfg: SamplerConfig,
    uv_boxes: list[tuple[float, float, float, float]],
    rng: np.random.Generator,
) -> SurfaceSampleSet:
    areas = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in uv_boxes], dtype=np.float64)
    counts = _allocate_counts(areas, cfg.n_uniform, min_each=cfg.min_uniform_per_chart)
    parts = []
    for idx, cnt in enumerate(counts):
        s = rng.uniform(0.0, 1.0, size=int(cnt)).astype(np.float32)
        t = rng.uniform(0.0, 1.0, size=int(cnt)).astype(np.float32)
        parts.append(_eval_panel_surface(atlas, idx, s, t, uv_boxes, cfg.sdf_truncation_ratio))
    return _concat_surface_sets(parts)


def _sample_curvature_and_texture(
    atlas: GarmentAtlas,
    cfg: SamplerConfig,
    uv_boxes: list[tuple[float, float, float, float]],
    rng: np.random.Generator,
    grid_n: int = 40,
) -> tuple[SurfaceSampleSet, SurfaceSampleSet]:
    """Build per-panel normal-variation & RGB-gradient^4 maps and sample sets C and T."""
    lin = (np.arange(grid_n, dtype=np.float32) + 0.5) / grid_n
    ss, tt = np.meshgrid(lin, lin, indexing="xy")
    s_flat, t_flat = ss.ravel(), tt.ravel()
    cell_step = 1.0 / grid_n

    curv_weights_all = []
    tex_weights_all = []
    panel_curv_scores = []
    panel_tex_scores = []

    for panel in atlas.panels:
        _, _, normals = panel.eval_tangents_and_normal(s_flat, t_flat)
        n_grid = normals.reshape(grid_n, grid_n, 3)
        dn_u = np.linalg.norm(np.diff(n_grid, axis=1, append=n_grid[:, -1:, :]), axis=-1)
        dn_v = np.linalg.norm(np.diff(n_grid, axis=0, append=n_grid[-1:, :, :]), axis=-1)
        curv = (dn_u + dn_v).ravel() + 1e-4

        rgb = panel.eval_rgba(s_flat, t_flat)[:, :3].reshape(grid_n, grid_n, 3)
        dr_u = np.linalg.norm(np.diff(rgb, axis=1, append=rgb[:, -1:, :]), axis=-1)
        dr_v = np.linalg.norm(np.diff(rgb, axis=0, append=rgb[-1:, :, :]), axis=-1)
        grad_mag = np.sqrt(dr_u * dr_u + dr_v * dr_v)
        # Paper Table S1: albedo-gradient weights ||grad a_RGB||^4
        tex_w = (grad_mag ** 4).ravel() + 1e-5

        panel_curv_scores.append(curv)
        panel_tex_scores.append(tex_w)
        curv_weights_all.append(float(curv.sum()))
        tex_weights_all.append(float(tex_w.sum()))

    curv_counts = _allocate_counts(np.array(curv_weights_all), cfg.n_curvature, min_each=8)
    tex_counts = _allocate_counts(np.array(tex_weights_all), cfg.n_texture, min_each=8)

    curv_parts = []
    tex_parts = []
    for idx in range(len(atlas.panels)):
        # Curvature: 25% top-decile creases + 75% curvature-weighted (Table S1)
        c_cnt = int(curv_counts[idx])
        c_scores = panel_curv_scores[idx]
        n_crease = c_cnt // 4
        n_weighted = c_cnt - n_crease
        thresh = np.quantile(c_scores, 0.90)
        crease_cells = np.flatnonzero(c_scores >= thresh)
        if len(crease_cells) == 0:
            crease_cells = np.arange(len(c_scores))
        chosen_crease = rng.choice(crease_cells, size=n_crease, replace=True)
        chosen_weight = rng.choice(len(c_scores), size=n_weighted, replace=True, p=c_scores / c_scores.sum())
        c_cells = np.concatenate([chosen_crease, chosen_weight])
        s_c = np.clip(s_flat[c_cells] + rng.uniform(-0.5, 0.5, size=c_cnt) * cell_step, 0.0, 1.0).astype(np.float32)
        t_c = np.clip(t_flat[c_cells] + rng.uniform(-0.5, 0.5, size=c_cnt) * cell_step, 0.0, 1.0).astype(np.float32)
        curv_parts.append(_eval_panel_surface(atlas, idx, s_c, t_c, uv_boxes, cfg.sdf_truncation_ratio))

        # Texture: weighted by ||grad a_RGB||^4
        t_cnt = int(tex_counts[idx])
        t_scores = panel_tex_scores[idx]
        t_cells = rng.choice(len(t_scores), size=t_cnt, replace=True, p=t_scores / t_scores.sum())
        s_t = np.clip(s_flat[t_cells] + rng.uniform(-0.5, 0.5, size=t_cnt) * cell_step, 0.0, 1.0).astype(np.float32)
        t_t = np.clip(t_flat[t_cells] + rng.uniform(-0.5, 0.5, size=t_cnt) * cell_step, 0.0, 1.0).astype(np.float32)
        tex_parts.append(_eval_panel_surface(atlas, idx, s_t, t_t, uv_boxes, cfg.sdf_truncation_ratio))

    return _concat_surface_sets(curv_parts), _concat_surface_sets(tex_parts)


def _sample_boundary(
    atlas: GarmentAtlas,
    cfg: SamplerConfig,
    uv_boxes: list[tuple[float, float, float, float]],
    rng: np.random.Generator,
) -> BoundarySampleSet:
    """Sample chart contours with exact bidirectional seam partners and open-boundary labels."""
    panel_idx_map = {p.name: i for i, p in enumerate(atlas.panels)}
    # Track sewn intervals per (panel_name, edge)
    covered: dict[tuple[str, EdgeSide], list[tuple[float, float]]] = {}

    # Build list of directed boundary segments:
    # (panel_a_idx, edge_a, a_range, panel_b_idx_or_None, edge_b_or_None, b_range_or_None, uv_len)
    segments: list[tuple[int, EdgeSide, tuple[float, float], int | None, EdgeSide | None, tuple[float, float] | None, float]] = []

    def edge_uv_len(p_idx: int, edge: EdgeSide, r: tuple[float, float]) -> float:
        u0, v0, u1, v1 = uv_boxes[p_idx]
        span = (u1 - u0) if edge in ("bottom", "top") else (v1 - v0)
        return float(abs(r[1] - r[0]) * span)

    for seam in atlas.seams:
        ia = panel_idx_map[seam.panel_a]
        ib = panel_idx_map[seam.panel_b]
        covered.setdefault((seam.panel_a, seam.edge_a), []).append(seam.a_range)
        covered.setdefault((seam.panel_b, seam.edge_b), []).append(seam.b_range)
        # Forward A -> B and reverse B -> A
        segments.append((ia, seam.edge_a, seam.a_range, ib, seam.edge_b, seam.b_range, edge_uv_len(ia, seam.edge_a, seam.a_range)))
        segments.append((ib, seam.edge_b, seam.b_range, ia, seam.edge_a, seam.a_range, edge_uv_len(ib, seam.edge_b, seam.b_range)))

    # Add all uncovered intervals as OPEN boundaries (T(q) = empty)
    all_edges: tuple[EdgeSide, ...] = ("bottom", "top", "left", "right")
    for p_idx, panel in enumerate(atlas.panels):
        for edge in all_edges:
            for r0, r1 in _subtract_intervals(covered.get((panel.name, edge), [])):
                segments.append((p_idx, edge, (r0, r1), None, None, None, edge_uv_len(p_idx, edge, (r0, r1))))

    weights = np.array([seg[6] for seg in segments], dtype=np.float64)
    counts = _allocate_counts(weights, cfg.n_boundary, min_each=2)

    uv_l, xyz_l, rgba_l, supp_l, du_l, dv_l, norm_l, cid_l = [], [], [], [], [], [], [], []
    p_uv_l, p_xyz_l, p_norm_l, open_l, seg_a_l, seg_b_l, seg_vec_l = [], [], [], [], [], [], []

    dtau = 0.04  # local cut-segment half-width for cut-segment position/direction/anti-collapse losses
    for seg, cnt in zip(segments, counts):
        cnt = int(cnt)
        if cnt <= 0:
            continue
        ia, edge_a, a_rng, ib, edge_b, b_rng, _ = seg
        tau = rng.uniform(0.0, 1.0, size=cnt).astype(np.float32)
        tau_lo = np.clip(tau - dtau, 0.0, 1.0)
        tau_hi = np.clip(tau + dtau, 0.0, 1.0)

        pa = atlas.panels[ia]
        param_a = a_rng[0] + tau * (a_rng[1] - a_rng[0])
        sa, ta = edge_point_local(edge_a, param_a)
        uv_a = pa.local_to_atlas_uv(sa, ta)
        xyz_a = pa.eval_xyz(sa, ta)
        rgba_a = pa.eval_rgba(sa, ta)
        du_a, dv_a, norm_a = pa.eval_tangents_and_normal(sa, ta)
        supp_a = np.zeros((cnt, 1), dtype=np.float32)

        # Segment start, mid, end on side A
        s_a0, t_a0 = edge_point_local(edge_a, a_rng[0] + tau_lo * (a_rng[1] - a_rng[0]))
        s_a2, t_a2 = edge_point_local(edge_a, a_rng[0] + tau_hi * (a_rng[1] - a_rng[0]))
        seg_uv_a = np.stack([pa.local_to_atlas_uv(s_a0, t_a0), uv_a, pa.local_to_atlas_uv(s_a2, t_a2)], axis=1)
        ref_vec = pa.eval_xyz(s_a2, t_a2) - pa.eval_xyz(s_a0, t_a0)

        if ib is not None and edge_b is not None and b_rng is not None:
            pb = atlas.panels[ib]
            param_b = b_rng[0] + tau * (b_rng[1] - b_rng[0])
            sb, tb = edge_point_local(edge_b, param_b)
            uv_b = pb.local_to_atlas_uv(sb, tb)
            xyz_b = pb.eval_xyz(sb, tb)
            _, _, norm_b = pb.eval_tangents_and_normal(sb, tb)
            is_open = np.zeros((cnt, 1), dtype=np.float32)

            s_b0, t_b0 = edge_point_local(edge_b, b_rng[0] + tau_lo * (b_rng[1] - b_rng[0]))
            s_b2, t_b2 = edge_point_local(edge_b, b_rng[0] + tau_hi * (b_rng[1] - b_rng[0]))
            seg_uv_b = np.stack([pb.local_to_atlas_uv(s_b0, t_b0), uv_b, pb.local_to_atlas_uv(s_b2, t_b2)], axis=1)
        else:
            uv_b = uv_a.copy()
            xyz_b = xyz_a.copy()
            norm_b = norm_a.copy()
            is_open = np.ones((cnt, 1), dtype=np.float32)
            seg_uv_b = seg_uv_a.copy()

        uv_l.append(uv_a)
        xyz_l.append(xyz_a)
        rgba_l.append(rgba_a)
        supp_l.append(supp_a)
        du_l.append(du_a)
        dv_l.append(dv_a)
        norm_l.append(norm_a)
        cid_l.append(np.full((cnt,), ia, dtype=np.int64))
        p_uv_l.append(uv_b)
        p_xyz_l.append(xyz_b)
        p_norm_l.append(norm_b)
        open_l.append(is_open)
        seg_a_l.append(seg_uv_a)
        seg_b_l.append(seg_uv_b)
        seg_vec_l.append(ref_vec)

    return BoundarySampleSet(
        uv=np.concatenate(uv_l, axis=0),
        xyz=np.concatenate(xyz_l, axis=0),
        rgba=np.concatenate(rgba_l, axis=0),
        support=np.concatenate(supp_l, axis=0),
        du=np.concatenate(du_l, axis=0),
        dv=np.concatenate(dv_l, axis=0),
        normal=np.concatenate(norm_l, axis=0),
        chart_id=np.concatenate(cid_l, axis=0),
        partner_uv=np.concatenate(p_uv_l, axis=0),
        partner_xyz=np.concatenate(p_xyz_l, axis=0),
        partner_normal=np.concatenate(p_norm_l, axis=0),
        is_open=np.concatenate(open_l, axis=0),
        seg_uv_a=np.concatenate(seg_a_l, axis=0),
        seg_uv_b=np.concatenate(seg_b_l, axis=0),
        seg_ref_vec=np.concatenate(seg_vec_l, axis=0),
    )


def _sample_support(
    cfg: SamplerConfig,
    uv_boxes: list[tuple[float, float, float, float]],
    boundary_uv: np.ndarray,
    rng: np.random.Generator,
) -> SupportSampleSet:
    """Table S1 Support set O: 60% within 2 px of boundary, 20% 2-8 px, 20% farther."""
    px = 1.0 / 1024.0  # Paper defines pixel bands on a 1024^2 grid
    n_near = int(round(0.60 * cfg.n_support))
    n_mid = int(round(0.20 * cfg.n_support))
    n_far = cfg.n_support - n_near - n_mid

    def jitter_from_boundary(n: int, r_min: float, r_max: float) -> np.ndarray:
        idx = rng.integers(0, len(boundary_uv), size=n)
        base = boundary_uv[idx]
        angle = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32)
        radius = rng.uniform(r_min, r_max, size=n).astype(np.float32)
        offset = np.stack([np.cos(angle) * radius, np.sin(angle) * radius], axis=-1)
        return np.clip(base + offset, 0.0, 1.0).astype(np.float32)

    uv_near = jitter_from_boundary(n_near, 0.0, 2.0 * px)
    uv_mid = jitter_from_boundary(n_mid, 2.0 * px, 8.0 * px)
    uv_far = rng.uniform(0.0, 1.0, size=(n_far, 2)).astype(np.float32)
    uv = np.concatenate([uv_near, uv_mid, uv_far], axis=0)
    support = compute_uv_support_sdf(uv, uv_boxes, truncation=cfg.sdf_truncation_ratio)
    return SupportSampleSet(uv=uv, support=support)


def sample_garment_atlas(
    atlas: GarmentAtlas,
    cfg: SamplerConfig,
    seed: int = 0,
) -> AtlasFieldBatch:
    """Generate the complete 5-set AtlasField sample bundle (U, C, B, T, O) for a garment."""
    rng = np.random.default_rng(seed)
    uv_boxes = [p.uv_box for p in atlas.panels]

    u_set = _sample_uniform(atlas, cfg, uv_boxes, rng)
    c_set, t_set = _sample_curvature_and_texture(atlas, cfg, uv_boxes, rng)
    b_set = _sample_boundary(atlas, cfg, uv_boxes, rng)
    o_set = _sample_support(cfg, uv_boxes, b_set.uv, rng)

    return AtlasFieldBatch(
        name=atlas.name,
        uniform=u_set,
        curvature=c_set,
        boundary=b_set,
        texture=t_set,
        support=o_set,
    )
