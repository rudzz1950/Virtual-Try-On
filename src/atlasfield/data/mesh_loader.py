"""Universal 3D garment mesh loader with artist UV preservation & area-proportional repacking.

Addresses ISSUE-002 (Phase 4): allows plugging in real 3D sewing-pattern / clothed-human
datasets (GarmentCodeData, SewFactory, BEDLAM, Cloth3D) exported as .obj / .glb / .ply
into the exact `AtlasFieldBatch` format expected by `AtlasField-VAE`.

Following Paper Sec. 4:
  - Preserves artist-authored UV charts (connected components in UV space)
  - Normalizes 3D geometry into [-1, 1]^3
  - Repacks all charts into [0, 1]^2, scaled in proportion to 3D surface area
  - Identifies sewn seam edges (shared 3D position across UV cuts) vs. open edges
  - Optional texture image sampling (or falls back to vertex colors / neutral gray)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import trimesh

from ..config import SamplerConfig


@dataclass
class LoadedGarmentMesh:
    """Normalized 3D garment mesh with repacked non-overlapping UV charts."""

    name: str
    mesh: trimesh.Trimesh  # split-UV triangle mesh (vertices & faces share UV indexing)
    uv: np.ndarray  # (V, 2) repacked atlas UVs in [0, 1]^2
    chart_ids: np.ndarray  # (F,) int chart index per face
    n_charts: int
    texture_rgba: np.ndarray | None  # (H, W, 4) float32 in [0, 1] if present
    seam_edge_count: int
    open_edge_count: int
    texture_uv: np.ndarray | None = None  # original coordinates of the source image


def _normalize_xyz(verts: np.ndarray, margin: float = 0.92) -> np.ndarray:
    """Center mesh at origin and scale largest extent into [-margin, margin]."""
    v = np.asarray(verts, dtype=np.float32)
    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    center = 0.5 * (bmin + bmax)
    max_ext = float(np.max(bmax - bmin))
    max_ext = max(max_ext, 1e-6)
    return ((v - center) / (0.5 * max_ext) * margin).astype(np.float32)


def _find_uv_charts(faces: np.ndarray, uv: np.ndarray, uv_tol: float = 1e-5) -> tuple[np.ndarray, int]:
    """Group faces into UV-space connected components (artist-authored charts)."""
    n_f = len(faces)
    if n_f == 0:
        return np.zeros(0, dtype=np.int64), 0

    # Quantize UV coordinates to identify vertices sharing the same UV location
    q_uv = np.round(uv / max(uv_tol, 1e-7)).astype(np.int64)
    _, uv_vid = np.unique(q_uv, axis=0, return_inverse=True)

    # Connect faces sharing at least one quantized UV vertex
    f_uv = uv_vid[faces]
    rows = np.repeat(np.arange(n_f, dtype=np.int64), 3)
    cols = f_uv.ravel()
    # Build bipartite vertex->face links
    n_u = int(uv_vid.max()) + 1
    adj_vf = csr_matrix((np.ones(len(rows), dtype=np.int8), (cols, rows)), shape=(n_u, n_f))
    adj_ff = adj_vf.T @ adj_vf
    n_charts, face_labels = connected_components(adj_ff, directed=False)
    return face_labels.astype(np.int64), int(n_charts)


def repack_uv_charts_area_proportional(
    verts: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    face_chart_ids: np.ndarray,
    n_charts: int,
    pad: float = 0.015,
) -> np.ndarray:
    """Repack UV charts into [0, 1]^2 using shelf packing, scaled by 3D surface area."""
    if n_charts == 0:
        return uv.astype(np.float32)

    # Per-face 3D and UV areas
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    a3 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=-1)
    q0, q1, q2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    au = 0.5 * np.abs((q1[:, 0] - q0[:, 0]) * (q2[:, 1] - q0[:, 1]) - (q1[:, 1] - q0[:, 1]) * (q2[:, 0] - q0[:, 0]))

    chart_items = []
    for c in range(n_charts):
        f_mask = face_chart_ids == c
        if not np.any(f_mask):
            continue
        v_idx = np.unique(faces[f_mask].ravel())
        c_uv = uv[v_idx]
        umin, vmin = c_uv.min(axis=0)
        umax, vmax = c_uv.max(axis=0)
        w = max(float(umax - umin), 1e-5)
        h = max(float(vmax - vmin), 1e-5)
        area_3d = float(a3[f_mask].sum())
        area_uv = max(float(au[f_mask].sum()), 1e-8)
        scale = float(np.sqrt(max(area_3d, 1e-8) / area_uv))
        chart_items.append(
            {
                "c": c,
                "v_idx": v_idx,
                "umin": float(umin),
                "vmin": float(vmin),
                "w_scaled": w * scale,
                "h_scaled": h * scale,
                "scale": scale,
            }
        )

    # Sort tallest first for compact shelf packing
    chart_items.sort(key=lambda item: -item["h_scaled"])

    total_area = sum(item["w_scaled"] * item["h_scaled"] for item in chart_items)
    target_side = max(float(np.sqrt(total_area * 1.25)), max(i["w_scaled"] for i in chart_items))
    gap = pad * target_side

    # Shelf pack
    x = gap
    y = gap
    shelf_h = 0.0
    max_x = target_side
    placements = []
    for item in chart_items:
        w, h = item["w_scaled"], item["h_scaled"]
        if x + w + gap > target_side and x > gap:
            x = gap
            y += shelf_h + gap
            shelf_h = 0.0
        placements.append((item, x, y))
        x += w + gap
        max_x = max(max_x, x)
        shelf_h = max(shelf_h, h)
    max_y = y + shelf_h + gap

    # Normalize packed coordinates cleanly into [0, 1]^2
    norm_span = max(max_x, max_y, 1e-6)
    repacked = np.zeros_like(uv, dtype=np.float32)
    for item, px, py in placements:
        v_idx = item["v_idx"]
        sc = item["scale"]
        u_new = (px + (uv[v_idx, 0] - item["umin"]) * sc) / norm_span
        v_new = (py + (uv[v_idx, 1] - item["vmin"]) * sc) / norm_span
        repacked[v_idx, 0] = np.clip(u_new, 0.0, 1.0)
        repacked[v_idx, 1] = np.clip(v_new, 0.0, 1.0)
    return repacked


def _classify_boundary_edges(
    verts: np.ndarray,
    faces: np.ndarray,
    pos_tol: float = 1e-4,
) -> tuple[int, int]:
    """Count boundary edges that match another boundary edge in 3D (sewn seams) vs. unpaired (open)."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    edges_sorted = np.sort(edges, axis=1)
    u_edges, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    bnd_edges = u_edges[counts == 1]
    if len(bnd_edges) == 0:
        return 0, 0

    mids = 0.5 * (verts[bnd_edges[:, 0]] + verts[bnd_edges[:, 1]])
    tree = cKDTree(mids)
    dists, _ = tree.query(mids, k=min(2, len(mids)))
    if len(mids) < 2:
        return 0, len(mids)
    nearest_other = dists[:, 1]
    is_seam = nearest_other <= pos_tol
    return int(is_seam.sum()), int((~is_seam).sum())


def load_garment_mesh(
    path: str | Path,
    texture_path: str | Path | None = None,
    repack_uvs: bool = True,
    pad: float = 0.02,
) -> LoadedGarmentMesh:
    """Load an external .obj / .glb / .ply garment mesh with artist UVs & area-proportional repacking."""
    mesh_path = Path(path)
    if not mesh_path.exists():
        raise FileNotFoundError(f"Garment mesh not found: {mesh_path}")

    loaded = trimesh.load(mesh_path, process=False, force="mesh")
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"Expected a Trimesh from {mesh_path}, got {type(loaded)}")

    verts = _normalize_xyz(np.asarray(loaded.vertices, dtype=np.float32))
    faces = np.asarray(loaded.faces, dtype=np.int64)

    # Extract UVs from visual metadata or generate planar fallback
    uv = None
    if hasattr(loaded.visual, "uv") and loaded.visual.uv is not None and len(loaded.visual.uv) == len(verts):
        uv = np.asarray(loaded.visual.uv, dtype=np.float32)
    else:
        # Fallback: planar XY projection normalized to [0, 1]^2
        xy = verts[:, :2]
        span = np.maximum(xy.max(axis=0) - xy.min(axis=0), 1e-6)
        uv = ((xy - xy.min(axis=0)) / span * 0.9 + 0.05).astype(np.float32)

    texture_uv = uv.copy()
    chart_ids, n_charts = _find_uv_charts(faces, uv)
    if repack_uvs and n_charts > 0:
        uv = repack_uv_charts_area_proportional(verts, faces, uv, chart_ids, n_charts, pad=pad)

    seam_cnt, open_cnt = _classify_boundary_edges(verts, faces)

    tex_rgba = None
    if texture_path is not None and Path(texture_path).exists():
        img = Image.open(texture_path).convert("RGBA")
        tex_rgba = (np.asarray(img, dtype=np.float32) / 255.0).clip(0.0, 1.0)
    elif hasattr(loaded.visual, "material") and getattr(loaded.visual.material, "image", None) is not None:
        img = loaded.visual.material.image.convert("RGBA")
        tex_rgba = (np.asarray(img, dtype=np.float32) / 255.0).clip(0.0, 1.0)

    out_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    return LoadedGarmentMesh(
        name=mesh_path.stem,
        mesh=out_mesh,
        uv=uv,
        chart_ids=chart_ids,
        n_charts=n_charts,
        texture_rgba=tex_rgba,
        texture_uv=texture_uv,
        seam_edge_count=seam_cnt,
        open_edge_count=open_cnt,
    )


def save_garment_obj_with_uv(
    mesh: trimesh.Trimesh,
    uv: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Write a triangle mesh with explicit per-vertex UV coordinates to Wavefront .obj."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    t_uv = np.asarray(uv, dtype=np.float32)

    lines = ["# Garment-AtlasField exported OBJ with native UV atlas"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for q in t_uv:
        lines.append(f"vt {q[0]:.6f} {q[1]:.6f}")
    for f in faces:
        a, b, c = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def sample_loaded_mesh_surface(
    loaded: LoadedGarmentMesh,
    cfg: SamplerConfig,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Sample uniform surface points (uv, xyz, rgba, normal, chart_id) from a LoadedGarmentMesh."""
    rng = np.random.default_rng(seed)
    v = loaded.mesh.vertices
    f = loaded.mesh.faces
    t = loaded.uv
    areas = np.maximum(loaded.mesh.area_faces.astype(np.float64), 0.0)
    probs = areas / max(float(areas.sum()), 1e-12)

    n = cfg.n_uniform
    f_idx = rng.choice(len(f), size=n, replace=True, p=probs)
    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n)).astype(np.float32)
    r2 = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    w0 = (1.0 - r1)[:, None]
    w1 = (r1 * (1.0 - r2))[:, None]
    w2 = (r1 * r2)[:, None]

    tri_v = v[f[f_idx]]
    tri_uv = t[f[f_idx]]
    xyz = (w0 * tri_v[:, 0] + w1 * tri_v[:, 1] + w2 * tri_v[:, 2]).astype(np.float32)
    uv = (w0 * tri_uv[:, 0] + w1 * tri_uv[:, 1] + w2 * tri_uv[:, 2]).astype(np.float32)
    normals = loaded.mesh.face_normals[f_idx].astype(np.float32)

    if loaded.texture_rgba is not None:
        lookup = uv
        if loaded.texture_uv is not None:
            src = loaded.texture_uv[f[f_idx]]
            lookup = w0 * src[:, 0] + w1 * src[:, 1] + w2 * src[:, 2]
        th, tw, _ = loaded.texture_rgba.shape
        ix = np.clip(np.round(lookup[:, 0] * (tw - 1)).astype(np.int64), 0, tw - 1)
        iy = np.clip(np.round((1.0 - lookup[:, 1]) * (th - 1)).astype(np.int64), 0, th - 1)
        rgba = loaded.texture_rgba[iy, ix].astype(np.float32)
    else:
        rgba = np.ones((n, 4), dtype=np.float32) * np.array([0.75, 0.75, 0.78, 1.0], dtype=np.float32)

    return {
        "uv": uv,
        "xyz": xyz,
        "rgba": rgba,
        "normal": normals,
        "chart_id": loaded.chart_ids[f_idx],
    }
