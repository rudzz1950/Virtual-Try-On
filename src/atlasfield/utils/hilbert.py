"""2D Hilbert curve ordering and 5D Farthest Point Sampling (FPS).

Implements:
  - 1D Hilbert traversal index on a power-of-two UV grid (paper Sec. 3.4, Fig. S2)
  - 5D FPS in equally weighted normalized (u, v, x, y, z) coordinates (paper Sec. 3.2, A.1)
"""

from __future__ import annotations

import numpy as np
import torch


def uv_to_hilbert_index(uv: np.ndarray, grid_res: int = 1024) -> np.ndarray:
    """Map 2D UV coordinates in [0, 1]^2 to 1D Hilbert curve indices in [0, grid_res^2 - 1].

    Args:
        uv: Array of shape (..., 2) with coordinates in [0, 1].
        grid_res: Power-of-two grid resolution (paper uses 1024).

    Returns:
        Integer array of shape (...) containing 1D Hilbert traversal indices.
    """
    if grid_res <= 0 or (grid_res & (grid_res - 1)) != 0:
        raise ValueError(f"grid_res must be a positive power of two, got {grid_res}")

    uv_arr = np.asarray(uv, dtype=np.float64)
    orig_shape = uv_arr.shape[:-1]
    pts = np.clip(uv_arr.reshape(-1, 2), 0.0, 1.0 - 1e-12)

    x = np.floor(pts[:, 0] * grid_res).astype(np.int64)
    y = np.floor(pts[:, 1] * grid_res).astype(np.int64)
    x = np.clip(x, 0, grid_res - 1)
    y = np.clip(y, 0, grid_res - 1)

    d = np.zeros(len(pts), dtype=np.int64)
    s = grid_res // 2
    while s > 0:
        rx = (x & s) > 0
        ry = (y & s) > 0
        d += (s * s) * ((3 * rx.astype(np.int64)) ^ ry.astype(np.int64))

        # Rotate quadrant when ry == 0
        rot = ~ry
        flip = rot & rx
        x_rot = np.where(flip, (grid_res - 1) - x, x)
        y_rot = np.where(flip, (grid_res - 1) - y, y)
        # Swap x and y wherever ry == 0
        x_new = np.where(rot, y_rot, x_rot)
        y_new = np.where(rot, x_rot, y_rot)
        x, y = x_new, y_new
        s //= 2

    return d.reshape(orig_shape)


def hilbert_sort_indices(uv: np.ndarray, grid_res: int = 1024) -> np.ndarray:
    """Return stable sort permutation ordering 2D UV anchors along the 1D Hilbert curve."""
    h_idx = uv_to_hilbert_index(uv, grid_res=grid_res)
    return np.argsort(h_idx, kind="stable")


def farthest_point_sampling_5d(
    uv: np.ndarray | torch.Tensor,
    xyz: np.ndarray | torch.Tensor,
    num_anchors: int,
    seed: int = 0,
) -> np.ndarray:
    """Farthest point sampling in equally weighted normalized 5D (u, v, x, y, z) space.

    Paper Sec. A.1: "We select N anchor points from the uniform sample set via farthest
    point sampling in normalized 5D (u, v, x, y, z) space, weighting UV and 3D distances
    equally."

    Because UV is 2D in [0, 1]^2 (max squared distance 2) and XYZ is 3D in [-1, 1]^3
    (max squared distance 12), we normalize UV to [-1, 1]^2 (max sq dist 8, RMS per dim
    matched) and scale UV by sqrt(3/2) so expected squared UV distance equals expected
    squared 3D distance.

    Args:
        uv: (M, 2) coordinates in [0, 1]^2.
        xyz: (M, 3) coordinates in [-1, 1]^3.
        num_anchors: Number of anchors N to select (N <= M).
        seed: Seed for choosing the initial point deterministically.

    Returns:
        Integer indices of shape (num_anchors,) into the input arrays.
    """
    uv_np = uv.detach().cpu().numpy() if isinstance(uv, torch.Tensor) else np.asarray(uv)
    xyz_np = xyz.detach().cpu().numpy() if isinstance(xyz, torch.Tensor) else np.asarray(xyz)
    uv_np = uv_np.astype(np.float32, copy=False)
    xyz_np = xyz_np.astype(np.float32, copy=False)

    m = len(uv_np)
    if num_anchors > m:
        raise ValueError(f"num_anchors ({num_anchors}) exceeds number of samples ({m})")

    # Normalize UV from [0, 1] -> [-1, 1] and balance 2D vs 3D Euclidean contributions
    uv_norm = (uv_np * 2.0 - 1.0) * np.sqrt(1.5, dtype=np.float32)
    xyz_span = np.maximum(xyz_np.max(axis=0) - xyz_np.min(axis=0), 1e-6)
    xyz_center = 0.5 * (xyz_np.max(axis=0) + xyz_np.min(axis=0))
    xyz_norm = (xyz_np - xyz_center) / (0.5 * xyz_span.max())

    pts5 = np.concatenate([uv_norm, xyz_norm], axis=-1)  # (M, 5)

    rng = np.random.default_rng(seed)
    selected = np.empty(num_anchors, dtype=np.int64)
    start_idx = int(rng.integers(0, m))
    selected[0] = start_idx

    diff = pts5 - pts5[start_idx]
    min_dist_sq = np.einsum("ij,ij->i", diff, diff)

    for i in range(1, num_anchors):
        nxt = int(np.argmax(min_dist_sq))
        selected[i] = nxt
        diff = pts5 - pts5[nxt]
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        np.minimum(min_dist_sq, dist_sq, out=min_dist_sq)

    return selected
