"""UV support contour extraction, root refinement, and RDP simplification (Table S6 steps 1 & 3).

Traces chart boundaries as the zero level-set {q : s(q) = 0} of the continuous
UV support field s: [0, 1]^2 -> [-1, 1] using Marching Squares, refines contour
vertices toward s(q) = 0 by 1D root-finding along the local gradient, and simplifies
polylines with Ramer-Douglas-Peucker (RDP) plus optional metric-checked vertex removal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from skimage.measure import find_contours


@dataclass
class ChartContour:
    """Closed polyline contour of one chart in UV space [0, 1]^2."""

    chart_id: int
    uv: np.ndarray  # (K, 2) ordered closed-loop vertices (first != last)
    bbox: tuple[float, float, float, float]  # (u0, v0, u1, v1)
    area_uv: float


def _polygon_area_uv(uv: np.ndarray) -> float:
    x = uv[:, 0]
    y = uv[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _ensure_ccw(uv: np.ndarray) -> np.ndarray:
    x = uv[:, 0]
    y = uv[:, 1]
    signed = 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if signed < 0.0:
        return uv[::-1].copy()
    return uv


def rdp_simplify_closed(points: np.ndarray, tol: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification for a closed 2D polyline (iterative)."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n <= 4 or tol <= 0.0:
        return pts.astype(np.float32)

    # Split closed loop at the two most distant points (anchor 0 and farthest index)
    d0 = np.linalg.norm(pts - pts[0], axis=-1)
    far = int(np.argmax(d0))
    if far == 0 or far == n - 1:
        return pts.astype(np.float32)

    def _rdp_open(chain: np.ndarray) -> np.ndarray:
        m = len(chain)
        if m <= 2:
            return chain
        keep = np.zeros(m, dtype=bool)
        keep[0] = True
        keep[-1] = True
        stack: list[tuple[int, int]] = [(0, m - 1)]
        while stack:
            i, j = stack.pop()
            if j <= i + 1:
                continue
            a = chain[i]
            b = chain[j]
            ab = b - a
            ab_len_sq = float(np.dot(ab, ab))
            seg = chain[i + 1 : j]
            if ab_len_sq < 1e-18:
                dists = np.linalg.norm(seg - a, axis=-1)
            else:
                t = np.clip(np.dot(seg - a, ab) / ab_len_sq, 0.0, 1.0)
                proj = a + t[:, None] * ab[None, :]
                dists = np.linalg.norm(seg - proj, axis=-1)
            k_rel = int(np.argmax(dists))
            if float(dists[k_rel]) > tol:
                k = i + 1 + k_rel
                keep[k] = True
                stack.append((i, k))
                stack.append((k, j))
        return chain[keep]

    half1 = _rdp_open(pts[: far + 1])
    half2 = _rdp_open(np.concatenate([pts[far:], pts[:1]], axis=0))
    out = np.concatenate([half1[:-1], half2[:-1]], axis=0)
    if len(out) < 3:
        return pts.astype(np.float32)
    return out.astype(np.float32)


def refine_contour_roots(
    uv: np.ndarray,
    support_fn: Callable[[np.ndarray], np.ndarray],
    iters: int = 3,
    eps: float = 1e-4,
) -> np.ndarray:
    """Refine contour UV vertices toward s(q) = 0 using damped Newton steps along grad(s)."""
    pts = np.asarray(uv, dtype=np.float32).copy()
    for _ in range(iters):
        s0 = support_fn(pts).reshape(-1)
        pu_p = np.clip(pts + np.array([eps, 0.0], dtype=np.float32), 0.0, 1.0)
        pu_m = np.clip(pts - np.array([eps, 0.0], dtype=np.float32), 0.0, 1.0)
        pv_p = np.clip(pts + np.array([0.0, eps], dtype=np.float32), 0.0, 1.0)
        pv_m = np.clip(pts - np.array([0.0, eps], dtype=np.float32), 0.0, 1.0)

        gu = (support_fn(pu_p).reshape(-1) - support_fn(pu_m).reshape(-1)) / np.maximum(
            pu_p[:, 0] - pu_m[:, 0], 1e-6
        )
        gv = (support_fn(pv_p).reshape(-1) - support_fn(pv_m).reshape(-1)) / np.maximum(
            pv_p[:, 1] - pv_m[:, 1], 1e-6
        )
        g_norm_sq = gu * gu + gv * gv
        valid = g_norm_sq > 1e-6
        step_scale = np.where(valid, np.clip(s0 / np.maximum(g_norm_sq, 1e-6), -0.01, 0.01), 0.0)
        pts[:, 0] = np.clip(pts[:, 0] - step_scale * gu, 0.0, 1.0)
        pts[:, 1] = np.clip(pts[:, 1] - step_scale * gv, 0.0, 1.0)
    return pts


def extract_chart_contours(
    support_grid: np.ndarray,
    support_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    min_area_uv: float = 1e-4,
    rdp_tol_px: float = 0.25,
    refine_iters: int = 2,
) -> list[ChartContour]:
    """Extract, root-refine, and RDP-simplify closed chart contours from a 2D support SDF grid.

    Args:
        support_grid: (H, W) array where s <= 0 inside charts and s > 0 outside.
            Row index corresponds to v in [0, 1], column index to u in [0, 1].
        support_fn: Optional continuous s(q) evaluator for sub-pixel root refinement.
        min_area_uv: Discard tiny spurious loops smaller than this UV area.
        rdp_tol_px: RDP simplification tolerance in grid pixels.
        refine_iters: Number of Newton root-finding iterations when `support_fn` is given.

    Returns:
        List of `ChartContour` objects ordered deterministically by chart area (descending).
    """
    grid = np.asarray(support_grid, dtype=np.float32)
    h, w = grid.shape
    raw_contours = find_contours(grid, level=0.0)

    # Convert pixel coords (row=v, col=u) -> UV in [0, 1]^2
    tol_uv = rdp_tol_px / float(max(h, w))
    candidates: list[tuple[float, np.ndarray]] = []
    for c in raw_contours:
        if len(c) < 6:
            continue
        # Remove duplicate closing vertex if Marching Squares emitted it
        if np.linalg.norm(c[0] - c[-1]) < 1e-4:
            c = c[:-1]
        if len(c) < 4:
            continue
        u = c[:, 1] / float(max(w - 1, 1))
        v = c[:, 0] / float(max(h - 1, 1))
        uv = np.stack([u, v], axis=-1).astype(np.float32)
        if support_fn is not None and refine_iters > 0:
            uv = refine_contour_roots(uv, support_fn, iters=refine_iters)
        uv = rdp_simplify_closed(uv, tol=tol_uv)
        if len(uv) < 3:
            continue
        uv = _ensure_ccw(uv)
        area = _polygon_area_uv(uv)
        if area < min_area_uv:
            continue
        candidates.append((area, uv))

    # Sort largest chart first for deterministic chart IDs
    candidates.sort(key=lambda item: -item[0])
    charts: list[ChartContour] = []
    for cid, (area, uv) in enumerate(candidates):
        u0, v0 = float(uv[:, 0].min()), float(uv[:, 1].min())
        u1, v1 = float(uv[:, 0].max()), float(uv[:, 1].max())
        charts.append(ChartContour(chart_id=cid, uv=uv, bbox=(u0, v0, u1, v1), area_uv=area))
    return charts


def resample_closed_polyline(uv: np.ndarray, step: float) -> np.ndarray:
    """Uniformly resample a closed 2D polyline in UV arc-length at spacing `step`."""
    pts = np.asarray(uv, dtype=np.float64)
    closed = np.concatenate([pts, pts[:1]], axis=0)
    diffs = np.diff(closed, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=-1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-12:
        return pts.astype(np.float32)
    n_samples = max(4, int(round(total / max(step, 1e-6))))
    s_query = np.linspace(0.0, total, n_samples, endpoint=False)
    u_res = np.interp(s_query, cum, closed[:, 0])
    v_res = np.interp(s_query, cum, closed[:, 1])
    return np.stack([u_res, v_res], axis=-1).astype(np.float32)
