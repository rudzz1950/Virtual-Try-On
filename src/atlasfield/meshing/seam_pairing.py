"""Boundary seam pairing guided by partner UV field T_hat(q) (Paper Sec. 3.3 & Table S6 steps 4-5).

Pairs boundary samples along chart cuts to mutual nearest neighbors in 3D:
  1. Searches first on the chart containing predicted partner UV T_hat(q) when available.
  2. Falls back to the nearest candidate chart in 3D (supporting proximity-only ablation).
  3. Rejects matches predicted open over >50% of their run length.
  4. Keeps valid symmetric seam pairs (chart_a, idx_a) <-> (chart_b, idx_b) and leaves
     unpaired boundaries (necklines, cuffs, hems, open jacket fronts) open.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.spatial import cKDTree

from .contours import ChartContour, resample_closed_polyline


@dataclass
class BoundarySamples:
    """Resampled boundary points across all charts with evaluated 3D & boundary heads."""

    chart_ids: np.ndarray  # (M,) int
    local_indices: np.ndarray  # (M,) int index within its chart loop
    uv: np.ndarray  # (M, 2)
    xyz: np.ndarray  # (M, 3)
    partner_uv: np.ndarray | None  # (M, 2) predicted T_hat(q)
    open_prob: np.ndarray | None  # (M,) sigmoid(open_logit)
    chart_slices: list[tuple[int, int]]  # (start, end) slice per chart


@dataclass
class SeamPair:
    """Matched vertex pair across an atlas cut."""

    idx_a: int  # global index into BoundarySamples
    idx_b: int  # global index into BoundarySamples
    dist_3d: float


def sample_chart_boundaries(
    charts: list[ChartContour],
    eval_xyz_fn: Callable[[np.ndarray], np.ndarray],
    eval_boundary_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    uv_step: float = 0.015,
) -> BoundarySamples:
    """Uniformly resample all chart boundary loops and query geometry + boundary heads."""
    uv_list = []
    cid_list = []
    lidx_list = []
    slices: list[tuple[int, int]] = []
    cursor = 0

    for c in charts:
        pts = resample_closed_polyline(c.uv, step=uv_step)
        n = len(pts)
        uv_list.append(pts)
        cid_list.append(np.full(n, c.chart_id, dtype=np.int64))
        lidx_list.append(np.arange(n, dtype=np.int64))
        slices.append((cursor, cursor + n))
        cursor += n

    uv_all = np.concatenate(uv_list, axis=0).astype(np.float32)
    cid_all = np.concatenate(cid_list, axis=0)
    lidx_all = np.concatenate(lidx_list, axis=0)
    xyz_all = np.asarray(eval_xyz_fn(uv_all), dtype=np.float32)

    partner_uv = None
    open_prob = None
    if eval_boundary_fn is not None:
        p_uv, p_open = eval_boundary_fn(uv_all)
        partner_uv = np.asarray(p_uv, dtype=np.float32)
        open_prob = np.asarray(p_open, dtype=np.float32).reshape(-1)

    return BoundarySamples(
        chart_ids=cid_all,
        local_indices=lidx_all,
        uv=uv_all,
        xyz=xyz_all,
        partner_uv=partner_uv,
        open_prob=open_prob,
        chart_slices=slices,
    )


def _locate_chart_by_uv(uv: np.ndarray, charts: list[ChartContour], pad: float = 0.015) -> np.ndarray:
    """Assign each query UV to the chart whose padded bounding box contains it (nearest center tie-break)."""
    n = len(uv)
    out = np.full(n, -1, dtype=np.int64)
    best_dist = np.full(n, np.inf, dtype=np.float32)
    for c in charts:
        u0, v0, u1, v1 = c.bbox
        cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        inside = (
            (uv[:, 0] >= u0 - pad)
            & (uv[:, 0] <= u1 + pad)
            & (uv[:, 1] >= v0 - pad)
            & (uv[:, 1] <= v1 + pad)
        )
        d = (uv[:, 0] - cu) ** 2 + (uv[:, 1] - cv) ** 2
        upd = inside & (d < best_dist)
        out[upd] = c.chart_id
        best_dist[upd] = d[upd]
    return out


def pair_seam_boundaries(
    samples: BoundarySamples,
    charts: list[ChartContour],
    match_radius: float = 0.02,
    use_boundary_heads: bool = True,
    open_threshold: float = 0.5,
    min_uv_sep_same_chart: float = 0.05,
    min_run_length: int = 2,
) -> list[SeamPair]:
    """Find mutual nearest-neighbor seam pairs across chart cuts (Table S6 step 4).

    Args:
        samples: Resampled boundary points with 3D positions and optional T_hat / open_prob.
        charts: List of chart contours.
        match_radius: Maximum allowed 3D distance between paired seam points.
        use_boundary_heads: If True, prioritize T_hat(q)'s target chart and filter open edges.
        open_threshold: Points with open_prob > open_threshold are flagged open.
        min_uv_sep_same_chart: Minimum UV separation for self-seams (e.g., sleeve underarm seam).
        min_run_length: Minimum consecutive matched points along a boundary to reject noise specks.

    Returns:
        Deduplicated list of `SeamPair` objects with idx_a < idx_b.
    """
    m = len(samples.uv)
    if m == 0:
        return []

    tree_3d = cKDTree(samples.xyz)
    has_partner_uv = use_boundary_heads and (samples.partner_uv is not None)
    has_open = use_boundary_heads and (samples.open_prob is not None)

    target_chart = (
        _locate_chart_by_uv(samples.partner_uv, charts)
        if has_partner_uv and samples.partner_uv is not None
        else np.full(m, -1, dtype=np.int64)
    )

    best_match = np.full(m, -1, dtype=np.int64)
    best_dist = np.full(m, np.inf, dtype=np.float32)

    # Query candidate neighbors within match_radius
    cand_lists = tree_3d.query_ball_point(samples.xyz, r=match_radius)
    for i in range(m):
        if has_open and samples.open_prob is not None and samples.open_prob[i] > open_threshold:
            continue
        cands = cand_lists[i]
        if not cands:
            continue
        c_arr = np.asarray(cands, dtype=np.int64)
        c_arr = c_arr[c_arr != i]
        if len(c_arr) == 0:
            continue

        # Exclude trivially adjacent points on the same chart boundary (only allow self-seam across chart!)
        same_c = samples.chart_ids[c_arr] == samples.chart_ids[i]
        if np.any(same_c):
            uv_sep = np.linalg.norm(samples.uv[c_arr] - samples.uv[i], axis=-1)
            c_arr = c_arr[(~same_c) | (uv_sep >= min_uv_sep_same_chart)]
        if len(c_arr) == 0:
            continue

        # Reject candidates predicted open
        if has_open and samples.open_prob is not None:
            c_arr = c_arr[samples.open_prob[c_arr] <= open_threshold]
        if len(c_arr) == 0:
            continue

        # Paper Table S6 step 4: search first on the chart containing predicted partner T_hat(q)
        if has_partner_uv and target_chart[i] >= 0:
            on_pred = c_arr[samples.chart_ids[c_arr] == target_chart[i]]
            if len(on_pred) > 0:
                c_arr = on_pred

        d3 = np.linalg.norm(samples.xyz[c_arr] - samples.xyz[i], axis=-1)
        j_rel = int(np.argmin(d3))
        best_match[i] = int(c_arr[j_rel])
        best_dist[i] = float(d3[j_rel])

    # Keep only mutual nearest-neighbor matches (symmetric cut pairing)
    mutual = np.zeros(m, dtype=bool)
    for i in range(m):
        j = best_match[i]
        if j >= 0 and best_match[j] == i:
            mutual[i] = True

    # Filter isolated single-point false positives by checking contiguous runs along each chart
    if min_run_length > 1:
        keep_run = np.zeros(m, dtype=bool)
        for start, end in samples.chart_slices:
            n = end - start
            if n == 0:
                continue
            flags = mutual[start:end]
            run_len = np.zeros(n, dtype=np.int64)
            # Forward pass (with wrap-around handled once)
            cnt = 0
            for k in range(2 * n):
                idx = k % n
                if flags[idx]:
                    cnt += 1
                    run_len[idx] = max(run_len[idx], cnt)
                else:
                    cnt = 0
            keep_run[start:end] = flags & (run_len >= min_run_length)
        # Re-symmetrize after run filtering
        mutual = keep_run & np.array(
            [bool(best_match[i] >= 0 and keep_run[best_match[i]]) for i in range(m)],
            dtype=bool,
        )

    pairs: list[SeamPair] = []
    seen: set[tuple[int, int]] = set()
    for i in range(m):
        if not mutual[i]:
            continue
        j = int(best_match[i])
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        pairs.append(SeamPair(idx_a=key[0], idx_b=key[1], dist_3d=float(best_dist[i])))
    return pairs

def synchronized_boundaries(charts, xyz_fn, boundary_fn, step, radius):
    """Split loops at partner changes and sample reciprocal cuts in lockstep."""
    from scipy.ndimage import generic_filter

    density = 6
    b = sample_chart_boundaries(charts, xyz_fn, boundary_fn, step / density)
    tree = cKDTree(b.uv)
    partner = tree.query(b.partner_uv)[1]
    labels = b.chart_ids[partner]
    labels[b.open_prob > .5] = -1
    runs = []
    following = []
    owner = np.empty(len(labels), dtype=int)

    def mode(x):
        return np.bincount(x.astype(int) + 1).argmax() - 1

    for start, end in b.chart_slices:
        # Smooth isolated predictions near junctions without crossing UV charts.
        tags = labels[start:end]
        for _ in range(2):
            tags = generic_filter(tags, mode, size=4*density+1, mode="wrap")
        cuts = np.flatnonzero(tags != np.roll(tags, 1))
        if not len(cuts):
            return None
        following.extend(len(runs) + np.roll(np.arange(len(cuts)), -1))
        for a, c in zip(cuts, np.roll(cuts, -1)):
            ids = start + (a + np.arange((c-a) % len(tags))) % len(tags)
            owner[ids] = len(runs)
            runs.append((ids, tags[a]))

    mates = []
    counts = []
    for ids, tag in runs:
        if len(ids) <= 2*density:
            return None
        counts.append(max(2, round(len(ids)/density)))
        middle = ids[len(ids)//4:3*len(ids)//4]
        mates.append(np.bincount(owner[partner[middle]]).argmax() if tag >= 0 else -1)
    for i, j in enumerate(mates):
        if j >= 0:
            if i == j or mates[j] != i:
                return None
            counts[i] = counts[j] = max(counts[i], counts[j])

    # Join the endpoints of reciprocal runs, including three-way junctions.
    starts = np.array([ids[0] for ids, _ in runs])
    groups = np.arange(len(runs))
    for i, j in enumerate(mates):
        if j <= i:
            continue
        a, c = [i, following[i]], [j, following[j]]
        x, y = b.xyz[starts[a]], b.xyz[starts[c]]
        if np.linalg.norm(x-y[::-1]) < np.linalg.norm(x-y):
            c.reverse()
        for left, right in zip(a, c):
            groups[groups == groups[right]] = groups[left]

    # Pick nearby contour samples with minimal 3D spread. Penalize large
    # shifts to keep open ends in place and never reorder adjacent cuts.
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        if len(members) < 2:
            continue
        choices = []
        for k in members:
            start, end = b.chart_slices[b.chart_ids[starts[k]]]
            delta = np.arange(-density, density+1)
            choices.append(start + (starts[k]-start+delta) % (end-start))
        choices = np.array(choices)
        xyz = b.xyz[choices]
        candidates = xyz.reshape(-1, 3)
        costs = np.linalg.norm(candidates[:,None,None,:]-xyz, axis=-1)
        costs += np.abs(delta) * radius / (6*density)
        best = costs.min(axis=-1).sum(axis=-1).argmin()
        starts[members] = choices[np.arange(len(members)), costs[best].argmin(axis=-1)]

    # Each junction is shared by both incident runs. Include it once per loop.
    points, indices, slices = [], [], []
    offset = 0
    for k, ((ids, _), n) in enumerate(zip(runs, counts)):
        chart = b.chart_ids[ids[0]]
        if len(slices) <= chart:
            slices.append((offset, offset))
        start, end = b.chart_slices[chart]
        t = np.arange(n) * ((starts[following[k]]-starts[k]) % (end-start)) / n
        lo = start + (starts[k] - start + t.astype(int)) % (end-start)
        hi = start + (lo - start + 1) % (end-start)
        points.append(b.uv[lo] + (t % 1)[:, None]*(b.uv[hi]-b.uv[lo]))
        indices.append(np.arange(offset, offset+n+1))
        offset += n
        slices[-1] = (slices[-1][0], offset)
    uv = np.concatenate(points).astype(np.float32)
    xyz = xyz_fn(uv)
    puv, prob = boundary_fn(uv)
    chart_ids = np.repeat(np.arange(len(slices)), [e-s for s,e in slices])
    local = np.concatenate([np.arange(e-s) for s,e in slices])
    for ids in indices:
        start, end = slices[chart_ids[ids[0]]]
        if ids[-1] == end:
            ids[-1] = start

    pairs = []
    for i, j in enumerate(mates):
        if j <= i:
            continue
        a, c = indices[i], indices[j]
        if np.linalg.norm(xyz[a]-xyz[c[::-1]]) < np.linalg.norm(xyz[a]-xyz[c]):
            c = c[::-1]
        dist = np.linalg.norm(xyz[a]-xyz[c], axis=1)
        if np.max(dist) > radius:
            return None
        pairs.extend(SeamPair(int(x), int(y), float(d)) for x,y,d in zip(a,c,dist))
    return BoundarySamples(chart_ids, local, uv, xyz, puv, prob.reshape(-1), slices), pairs
