"""Surface-structure and UV-atlas evaluation metrics (Paper Sec. 3.5, B.2, Table S7, Sec. E).

Metrics implemented:
  - Extrinsic:
      * CD: unsquared symmetric Chamfer distance (0.5 * (d_rec->ref + d_ref->rec))
      * NC: unsigned normal consistency |n^T n'|
      * Cov.: bidirectional unambiguous correspondence coverage (%)
  - Surface structure (connectivity & intrinsic distances):
      * FC: false-connection rate Pr(C_rec=1 | C_ref=0) (%)
      * FD: false-disconnection rate Pr(C_rec=0 | C_ref=1) (%)
      * PGD: paired geodesic distortion mean |log((d_rec + delta)/(d_ref + delta))|
  - UV atlas quality (Sec. E & Table S13):
      * charts, effective_charts, tiny_pct (<0.1% area), conformal_distortion (sigma1/sigma2),
        compactness (P^2 / (4 pi A)), raggedness
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
import trimesh


@dataclass
class SurfaceStructureReport:
    """Complete reconstruction + surface-structure evaluation report."""

    cd: float  # unsquared Chamfer distance
    nc: float  # unsigned normal consistency in [0, 1]
    coverage_pct: float  # bidirectional unambiguous correspondence coverage (%)
    fc_pct: float | None  # false-connection rate (%) or None if single-component ref
    fd_pct: float | None  # false-disconnection rate (%)
    pgd: float | None  # paired geodesic distortion (raw, multiply by 1e3 for Table 1 units)
    n_ref_components: int
    n_rec_components: int
    n_matched_forward: int
    n_pgd_pairs: int


@dataclass
class UVAtlasStats:
    """UV atlas quality metrics (Paper Table 2 & Table S13)."""

    charts: int
    effective_charts: float
    tiny_pct: float
    conformal_mean: float
    conformal_median: float
    compactness_median: float
    raggedness_median: float


def _mesh_graph_and_components(mesh: trimesh.Trimesh) -> tuple[csr_matrix, np.ndarray, int]:
    """Build weighted undirected edge graph and vertex connected-component labels."""
    n_v = len(mesh.vertices)
    edges = mesh.edges_unique
    if len(edges) == 0:
        empty = csr_matrix((n_v, n_v), dtype=np.float64)
        return empty, np.arange(n_v, dtype=np.int64), n_v
    lens = mesh.edges_unique_length.astype(np.float64)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.concatenate([lens, lens])
    graph = csr_matrix((data, (rows, cols)), shape=(n_v, n_v))
    n_comp, labels = connected_components(graph, directed=False)
    return graph, labels, int(n_comp)


def _sample_points_with_meta(
    mesh: trimesh.Trimesh,
    n_samples: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area-uniform sample points returning (xyz, face_normals, face_indices)."""
    rng = np.random.default_rng(seed)
    areas = np.maximum(mesh.area_faces.astype(np.float64), 0.0)
    total = float(areas.sum())
    if total <= 0.0:
        raise ValueError("Mesh has zero surface area")
    probs = areas / total
    f_idx = rng.choice(len(mesh.faces), size=n_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n_samples))
    r2 = rng.uniform(0.0, 1.0, size=n_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    tri_v = mesh.vertices[mesh.faces[f_idx]]
    pts = (w0[:, None] * tri_v[:, 0] + w1[:, None] * tri_v[:, 1] + w2[:, None] * tri_v[:, 2]).astype(np.float64)
    normals = mesh.face_normals[f_idx].astype(np.float64)
    return pts, normals, f_idx


def _nearest_vertex_for_points(mesh: trimesh.Trimesh, pts: np.ndarray, f_idx: np.ndarray) -> np.ndarray:
    tri_idx = mesh.faces[f_idx]
    tri_v = mesh.vertices[tri_idx]
    dists = np.linalg.norm(tri_v - pts[:, None, :], axis=-1)
    best_local = np.argmin(dists, axis=-1)
    return tri_idx[np.arange(len(pts)), best_local]


def _unambiguous_matches(
    src_pts: np.ndarray,
    src_face_idx: np.ndarray,
    src_comp_labels: np.ndarray,
    src_mesh: trimesh.Trimesh,
    dst_mesh: trimesh.Trimesh,
    diag_l: float,
    match_radius_ratio: float = 0.03,
    competing_margin_ratio: float = 0.001,
    return_tol_ratio: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project `src_pts` onto `dst_mesh` with Paper Sec. B.2 unambiguous-match checks."""
    match_r = match_radius_ratio * diag_l
    margin = competing_margin_ratio * diag_l
    ret_tol = return_tol_ratio * diag_l

    # Closest-point query via high-density KDTree proxy (fast, zero external deps)
    dst_dense, _, dst_dense_f = _sample_points_with_meta(dst_mesh, n_samples=max(40000, len(dst_mesh.faces) * 4), seed=123)
    src_dense, _, src_dense_f = _sample_points_with_meta(src_mesh, n_samples=max(40000, len(src_mesh.faces) * 4), seed=456)

    _, dst_graph_labels, _ = _mesh_graph_and_components(dst_mesh)
    dst_dense_comp = dst_graph_labels[dst_mesh.faces[dst_dense_f, 0]]
    src_dense_comp = src_comp_labels[src_mesh.faces[src_dense_f, 0]]

    tree_dst = cKDTree(dst_dense)
    tree_src = cKDTree(src_dense)

    dists, nn_idx = tree_dst.query(src_pts, k=1)
    dst_pts = dst_dense[nn_idx]
    dst_f = dst_dense_f[nn_idx]
    dst_comp = dst_dense_comp[nn_idx]

    # Return projection onto source mesh
    ret_dists, ret_idx = tree_src.query(dst_pts, k=1)
    ret_pts = src_dense[ret_idx]
    ret_comp = src_dense_comp[ret_idx]
    src_comp = src_comp_labels[src_mesh.faces[src_face_idx, 0]]

    ret_err = np.linalg.norm(ret_pts - src_pts, axis=-1)
    accepted = (dists <= match_r) & (ret_comp == src_comp) & (ret_err <= ret_tol)

    # Competing-sheet check on destination mesh: reject if another component lies within d + margin
    k_check = min(12, len(dst_dense))
    cand_d, cand_i = tree_dst.query(src_pts, k=k_check)
    if k_check > 1:
        cand_comp = dst_dense_comp[cand_i]
        other_close = (cand_comp != dst_comp[:, None]) & (cand_d <= (dists[:, None] + margin))
        accepted &= ~np.any(other_close, axis=-1)

    return accepted, dst_pts, dst_f


def evaluate_surface_structure(
    ref_mesh: trimesh.Trimesh,
    rec_mesh: trimesh.Trimesh,
    n_cd_samples: int = 20000,
    n_struct_samples: int = 2048,
    n_pgd_points: int = 192,
    min_pgd_pair_dist_ratio: float = 0.02,
    pgd_delta: float = 1e-6,
    seed: int = 0,
) -> SurfaceStructureReport:
    """Compute CD, NC, Coverage, FC, FD, and PGD between `ref_mesh` and `rec_mesh`."""
    # Reference bounding-box diagonal L (paper normalizes distances by L)
    bounds = ref_mesh.bounds
    diag_l = float(np.linalg.norm(bounds[1] - bounds[0]))
    diag_l = max(diag_l, 1e-6)
    max_ext = float(np.max(bounds[1] - bounds[0]))
    max_ext = max(max_ext, 1e-6)

    # 1. Extrinsic CD (unsquared) & unsigned NC in normalized frame
    p_ref_cd, n_ref_cd, _ = _sample_points_with_meta(ref_mesh, n_cd_samples, seed=seed)
    p_rec_cd, n_rec_cd, _ = _sample_points_with_meta(rec_mesh, n_cd_samples, seed=seed + 1)
    p_ref_norm = p_ref_cd / max_ext
    p_rec_norm = p_rec_cd / max_ext

    d_r2g, i_r2g = cKDTree(p_rec_norm).query(p_ref_norm, k=1)
    d_g2r, i_g2r = cKDTree(p_ref_norm).query(p_rec_norm, k=1)
    cd = 0.5 * (float(d_r2g.mean()) + float(d_g2r.mean()))
    nc_r2g = np.abs(np.sum(n_ref_cd * n_rec_cd[i_r2g], axis=-1)).mean()
    nc_g2r = np.abs(np.sum(n_rec_cd * n_ref_cd[i_g2r], axis=-1)).mean()
    nc = float(0.5 * (nc_r2g + nc_g2r))

    # 2. Connectivity graphs
    ref_graph, ref_labels, n_ref_c = _mesh_graph_and_components(ref_mesh)
    rec_graph, rec_labels, n_rec_c = _mesh_graph_and_components(rec_mesh)

    # 3. Bidirectional unambiguous correspondence coverage
    f_pts, _, f_fidx = _sample_points_with_meta(ref_mesh, n_struct_samples, seed=seed + 10)
    r_pts, _, r_fidx = _sample_points_with_meta(rec_mesh, n_struct_samples, seed=seed + 11)

    acc_f, f_dst_pts, f_dst_f = _unambiguous_matches(
        f_pts, f_fidx, ref_labels, ref_mesh, rec_mesh, diag_l=diag_l
    )
    acc_r, _, _ = _unambiguous_matches(
        r_pts, r_fidx, rec_labels, rec_mesh, ref_mesh, diag_l=diag_l
    )
    cov_pct = 100.0 * float(acc_f.sum() + acc_r.sum()) / float(2 * n_struct_samples)

    # 4. FC and FD over all unordered pairs of accepted forward points (Sec. 3.5)
    acc_idx = np.flatnonzero(acc_f)
    n_acc = len(acc_idx)
    fc_pct: float | None = None
    fd_pct: float | None = None

    if n_acc >= 2:
        c_ref = ref_labels[ref_mesh.faces[f_fidx[acc_idx], 0]]
        c_rec = rec_labels[rec_mesh.faces[f_dst_f[acc_idx], 0]]

        # Efficient class-pair counting using component histograms (exact, O(N + K^2))
        total_pairs = n_acc * (n_acc - 1) // 2
        _, ref_inv, ref_cnts = np.unique(c_ref, return_inverse=True, return_counts=True)
        _, rec_inv, rec_cnts = np.unique(c_rec, return_inverse=True, return_counts=True)
        same_ref = int(np.sum(ref_cnts * (ref_cnts - 1) // 2))
        diff_ref = total_pairs - same_ref

        # Joint contingency table
        joint_ids = ref_inv * (len(rec_cnts) + 1) + rec_inv
        _, j_cnts = np.unique(joint_ids, return_counts=True)
        same_both = int(np.sum(j_cnts * (j_cnts - 1) // 2))
        same_rec = int(np.sum(rec_cnts * (rec_cnts - 1) // 2))

        merged = same_rec - same_both  # ref-disconnected, rec-connected
        split = same_ref - same_both  # ref-connected, rec-disconnected

        if diff_ref > 0:
            fc_pct = 100.0 * float(merged) / float(diff_ref)
        if same_ref > 0:
            fd_pct = 100.0 * float(split) / float(same_ref)

    # 5. PGD on first n_pgd_points forward points using exact edge-length Dijkstra
    pgd_val: float | None = None
    n_pgd_pairs = 0
    sub_n = min(n_pgd_points, n_struct_samples)
    pgd_keep = np.flatnonzero(acc_f[:sub_n])
    if len(pgd_keep) >= 8:
        ref_v_ids = _nearest_vertex_for_points(ref_mesh, f_pts[pgd_keep], f_fidx[pgd_keep])
        rec_v_ids = _nearest_vertex_for_points(rec_mesh, f_dst_pts[pgd_keep], f_dst_f[pgd_keep])
        c_ref_p = ref_labels[ref_v_ids]
        c_rec_p = rec_labels[rec_v_ids]

        d_ref_mat = dijkstra(ref_graph, directed=False, indices=ref_v_ids)[:, ref_v_ids] / diag_l
        d_rec_mat = dijkstra(rec_graph, directed=False, indices=rec_v_ids)[:, rec_v_ids] / diag_l

        iu, ju = np.triu_indices(len(pgd_keep), k=1)
        valid = (
            (c_ref_p[iu] == c_ref_p[ju])
            & (c_rec_p[iu] == c_rec_p[ju])
            & np.isfinite(d_ref_mat[iu, ju])
            & np.isfinite(d_rec_mat[iu, ju])
            & (d_ref_mat[iu, ju] >= min_pgd_pair_dist_ratio)
        )
        if int(valid.sum()) >= 8:
            dr = d_ref_mat[iu[valid], ju[valid]]
            dg = d_rec_mat[iu[valid], ju[valid]]
            pgd_val = float(np.mean(np.abs(np.log((dg + pgd_delta) / (dr + pgd_delta)))))
            n_pgd_pairs = int(valid.sum())

    return SurfaceStructureReport(
        cd=cd,
        nc=nc,
        coverage_pct=cov_pct,
        fc_pct=fc_pct,
        fd_pct=fd_pct,
        pgd=pgd_val,
        n_ref_components=n_ref_c,
        n_rec_components=n_rec_c,
        n_matched_forward=n_acc,
        n_pgd_pairs=n_pgd_pairs,
    )


def compute_uv_atlas_stats(
    verts_3d: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    face_chart_ids: np.ndarray,
) -> UVAtlasStats:
    """Compute UV atlas quality statistics (Paper Sec. E, Table 2 & Table S13)."""
    v = np.asarray(verts_3d, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    t = np.asarray(uv, dtype=np.float64)
    cid = np.asarray(face_chart_ids, dtype=np.int64)

    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    area_3d = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=-1)
    total_area_3d = max(float(area_3d.sum()), 1e-12)

    q0, q1, q2 = t[f[:, 0]], t[f[:, 1]], t[f[:, 2]]
    w1, w2 = q1 - q0, q2 - q0
    area_uv = 0.5 * np.abs(w1[:, 0] * w2[:, 1] - w1[:, 1] * w2[:, 0])

    # Per-triangle conformal distortion sigma_1 / sigma_2 >= 1
    ratios = []
    weights = []
    for i in range(len(f)):
        if area_3d[i] < 1e-12 or area_uv[i] < 1e-12:
            continue
        # Local orthonormal 2D basis in 3D triangle plane
        l1 = np.linalg.norm(e1[i])
        if l1 < 1e-12:
            continue
        b1 = e1[i] / l1
        n = np.cross(e1[i], e2[i])
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        b2 = np.cross(n / ln, b1)
        x_mat = np.array([[l1, np.dot(e2[i], b1)], [0.0, np.dot(e2[i], b2)]], dtype=np.float64)
        u_mat = np.array([[w1[i, 0], w2[i, 0]], [w1[i, 1], w2[i, 1]]], dtype=np.float64)
        try:
            jac = u_mat @ np.linalg.inv(x_mat)
        except np.linalg.LinAlgError:
            continue
        sv = np.linalg.svd(jac, compute_uv=False)
        if sv[-1] > 1e-12:
            ratios.append(float(sv[0] / sv[-1]))
            weights.append(float(area_3d[i]))

    if ratios:
        r_arr = np.asarray(ratios)
        w_arr = np.asarray(weights)
        conf_mean = float(np.sum(r_arr * w_arr) / np.sum(w_arr))
        conf_med = float(np.median(r_arr))
    else:
        conf_mean, conf_med = 1.0, 1.0

    # Per-chart statistics
    unique_c = np.unique(cid)
    n_charts = len(unique_c)
    chart_areas_3d = np.array([area_3d[cid == c].sum() for c in unique_c], dtype=np.float64)
    p = chart_areas_3d / np.maximum(chart_areas_3d.sum(), 1e-12)
    p_nz = p[p > 0]
    eff_charts = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
    tiny_pct = 100.0 * float(chart_areas_3d[p < 0.001].sum() / total_area_3d)

    compact_vals = []
    rag_vals = []
    step_3d = 0.02 * np.sqrt(total_area_3d)
    for c in unique_c:
        mask = cid == c
        fc = f[mask]
        a_uv = float(area_uv[mask].sum())
        a_3d = float(area_3d[mask].sum())
        if a_uv < 1e-12:
            continue
        # Extract boundary edges of this chart (edges appearing once)
        edges = np.sort(
            np.concatenate([fc[:, [0, 1]], fc[:, [1, 2]], fc[:, [2, 0]]], axis=0), axis=1
        )
        u_edges, counts = np.unique(edges, axis=0, return_counts=True)
        b_edges = u_edges[counts == 1]
        if len(b_edges) == 0:
            continue
        perim = float(np.linalg.norm(t[b_edges[:, 1]] - t[b_edges[:, 0]], axis=-1).sum())
        compact_vals.append((perim * perim) / (4.0 * np.pi * a_uv))

        # Approximate raggedness ratio comparing perimeter to coarse chord step
        uv_scale = np.sqrt(a_uv / max(a_3d, 1e-12))
        coarse_step = max(step_3d * uv_scale, 1e-5)
        e_lens = np.linalg.norm(t[b_edges[:, 1]] - t[b_edges[:, 0]], axis=-1)
        rag_vals.append(max(1.0, float(perim / max(np.sum(np.minimum(e_lens, coarse_step * 2.0)), 1e-8))))

    return UVAtlasStats(
        charts=n_charts,
        effective_charts=eff_charts,
        tiny_pct=tiny_pct,
        conformal_mean=conf_mean,
        conformal_median=conf_med,
        compactness_median=float(np.median(compact_vals)) if compact_vals else 1.0,
        raggedness_median=float(np.median(rag_vals)) if rag_vals else 1.0,
    )
