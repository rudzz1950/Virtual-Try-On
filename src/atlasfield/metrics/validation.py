"""Surface and texture metrics used during VAE training."""

import numpy as np
import torch
from scipy.ndimage import label
from scipy.spatial import cKDTree

from atlasfield.config import MesherConfig
from atlasfield.data.sampler import compute_uv_support_sdf
from atlasfield.meshing.metric_mesher import (
    atlas_field_to_mesh,
    bake_rgba_atlas,
    paired_boundary_edges,
)
from atlasfield.metrics.surface_structure import (
    _mesh_graph_and_components,
    evaluate_surface_structure,
)


def plaid_logo(uv):
    u, v = uv.T
    stripe = (u * 12 % 1 < 0.25) | (v * 12 % 1 < 0.25)
    rgb = np.where(stripe[:, None], [0.8, 0.2, 0.1], [0.1, 0.2, 0.6])
    rgb[np.abs(u - 0.25) + np.abs(v - 0.7) < 0.055] = 1.0
    return np.column_stack((rgb, np.ones(len(uv))))


@torch.no_grad()
def evaluate_atlas(model, cfg, device, garment, atlas, data, anchors):
    mean, _ = model.encode(anchors, data)
    z = model.decoder.refine(mean)

    def query(uv, support=False):
        q = torch.as_tensor(uv, device=device, dtype=torch.float32)[None]
        return model.decoder.decode_queries(q, z, eval_support_only=support)

    def boundary(uv):
        field = query(uv)
        return field.partner_uv[0].cpu().numpy(), field.open_logit[
            0
        ].sigmoid().cpu().numpy()

    def sdf(uv):
        return query(uv, True).support.cpu().numpy().reshape(-1)

    res = atlas_field_to_mesh(
        lambda uv: query(uv).xyz[0].cpu().numpy(),
        lambda uv: query(uv).appearance[0].cpu().numpy(),
        sdf,
        MesherConfig(uv_grid_res=256, texture_res=256, texture_gutter_px=4),
        eval_boundary_fn=boundary,
        seam_uv_step=0.012,
        seam_match_radius=0.035,
        max_interior_pts_per_chart=180,
    )
    ref = atlas.to_trimesh(grid_res=21, weld_tol=1e-4)
    report = evaluate_surface_structure(
        ref, res.mesh, n_cd_samples=12000, n_struct_samples=1024, n_pgd_points=96
    )
    b = res.boundary_samples
    print(garment, report)
    _, labels, count = _mesh_graph_and_components(res.mesh)
    areas = np.bincount(
        labels[res.mesh.faces[:, 0]], weights=res.mesh.area_faces, minlength=count
    )
    print("component area %", np.round(100 * areas / areas.sum(), 3))
    print(
        "charts",
        len(res.charts),
        "expected",
        len(atlas.panels),
        "seam pairs",
        len(res.seam_pairs),
        "predicted sewn samples",
        int((b.open_prob <= 0.5).sum()),
    )
    # Connected components cannot distinguish a single tack from a continuous seam.
    ids = res.weld_map[cKDTree(res.uv_per_vertex).query(b.uv)[1]]
    edge_counts = np.bincount(res.mesh.edges_unique_inverse.ravel())
    loops = len(res.mesh.outline().entities)
    print(
        "nonmanifold edges",
        int((edge_counts > 2).sum()),
        "degenerate faces",
        int((res.mesh.area_faces < 1e-12).sum()),
        "open loops",
        loops,
        "consistent winding",
        res.mesh.is_winding_consistent,
    )
    shared = {tuple(e) for e in res.mesh.edges_unique[edge_counts == 2]}
    sewn_edges = []
    for start, end in b.chart_slices:
        idx = np.arange(start, end)
        for i, j in zip(idx, np.roll(idx, -1)):
            if max(b.open_prob[i], b.open_prob[j]) <= 0.5:
                sewn_edges.append(tuple(sorted((ids[i], ids[j]))))
    gaps = sum(e not in shared for e in sewn_edges)
    print("exposed predicted seam edges", gaps, "/", len(sewn_edges))
    # Probe a direct UV texture replacement without moving or remeshing vertices.
    axis = np.linspace(0, 1, 256, dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    support = sdf(grid)
    actual = support <= 0
    expected = (
        compute_uv_support_sdf(
            grid, [p.uv_box for p in atlas.panels], cfg.sampler.sdf_truncation_ratio
        ).ravel()
        <= 0
    )
    print("support IoU", (expected & actual).sum() / (expected | actual).sum())
    islands, n = label(actual.reshape(256, 256))
    sizes = np.bincount(islands.ravel())[1:]
    print("raw UV islands", n, "pixel counts", sorted(sizes, reverse=True)[:15])
    print("retained areas", [round(c.area_uv, 5) for c in res.charts])
    # A stray island can be large enough to survive the area filter. Check
    # correspondence to reference panels for diagnostics only.
    panel_ids = []
    for panel in atlas.panels:
        u0, v0, u1, v1 = panel.uv_box
        panel_ids.append(
            islands[round(255 * (v0 + v1) / 2), round(255 * (u0 + u1) / 2)]
        )
    stray = [int(size) for i, size in enumerate(sizes, 1) if i not in panel_ids]
    print(
        "islands covering panel centers",
        len(set(panel_ids) - {0}),
        "stray pixels",
        sum(stray),
        "largest stray",
        max(stray, default=0),
    )
    tex = bake_rgba_atlas(
        plaid_logo,
        support.reshape(256, 256),
        256,
        4,
        boundary=b,
        seam_pairs=res.seam_pairs,
    )
    x, y = np.rint(b.uv * 255).astype(int).clip(0, 255).T
    colors = tex[y, x, :3]
    mismatches = sum(
        not np.array_equal(colors[p.idx_a], colors[p.idx_b]) for p in res.seam_pairs
    )
    print(
        "plaid/logo nearest-texel mismatches at welds",
        mismatches,
        "/",
        len(res.seam_pairs),
    )
    edges = np.array(list(paired_boundary_edges(b, res.seam_pairs)), dtype=int).reshape(
        -1, 2, 2
    )
    t = np.arange(1, 8)[:, None, None, None] / 8
    spans = b.uv[edges] * 255
    xy = np.rint((1 - t) * spans[:, :, 0] + t * spans[:, :, 1]).astype(int).clip(0, 255)
    rgba = tex[xy[..., 1], xy[..., 0]]
    errors = np.any(rgba[:, :, 0] != rgba[:, :, 1], axis=-1)
    print("plaid/logo interior mismatches", errors.sum(), "/", errors.size)
    topology = (
        not np.any(edge_counts > 2)
        and not np.any(res.mesh.area_faces < 1e-12)
        and res.mesh.is_winding_consistent
        and loops == len(ref.outline().entities)
    )
    print("reference openings", len(ref.outline().entities))
    # FC has no denominator on a connected reference.
    fc_ok = report.n_ref_components == 1 or (
        report.fc_pct is not None and report.fc_pct < 1
    )
    structural = (
        len(res.charts) == len(atlas.panels)
        and report.n_rec_components == report.n_ref_components
        and fc_ok
        and report.fd_pct is not None
        and report.fd_pct < 1
        and report.nc > 0.95
    )
    continuous = bool(
        sewn_edges
        and res.seam_pairs
        and len(edges)
        and topology
        and not gaps
        and not mismatches
        and not errors.any()
    )
    return dict(
        garment=garment,
        **vars(report),
        charts=len(res.charts),
        expected=len(atlas.panels),
        pairs=len(res.seam_pairs),
        exposed=gaps,
        sewn=len(sewn_edges),
        loops=loops,
        expected_loops=len(ref.outline().entities),
        iou=float((expected & actual).sum() / (expected | actual).sum()),
        texture_errors=int(mismatches + errors.sum()),
        structural=bool(structural),
        continuous=continuous,
        passed=bool(structural and continuous),
    )
