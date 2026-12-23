"""Depth-guided refinement of V3 with independent cloth layers."""

import cv2
import numpy as np


def refine(person, base, depth, upper, pants, protected):
    if (
        depth.shape != person.shape[:2]
        or not np.isfinite(depth).all()
        or depth.min() <= 0
    ):
        raise ValueError("Expected positive finite depth aligned to the person")
    upper = upper & ~protected
    pants = pants & ~protected & ~upper
    result = person.copy()
    h, w = depth.shape
    y, x = np.indices((h, w), dtype=np.float32)
    scale = max(1.0, min(h, w) / 150)
    z = np.log(depth.astype(np.float32))

    def blur(a, radius):
        return cv2.GaussianBlur(a, (0, 0), radius * scale)

    for mask, front in [(upper, protected), (pants, protected | upper)]:
        if not mask.any():
            continue
        m = mask.astype(np.float32)
        # Smooth only within the current garment to avoid wall depth leaking in.
        surface = blur(z * m, 2) / np.maximum(blur(m, 2), 1e-6)
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        inside = np.clip((dist - 1) / (3 * scale), 0, 1)
        dy, dx = np.gradient(surface)
        # Bound inverse texture sampling by the distance to the silhouette.
        reach = np.minimum(0.45 * dist, 1.6 * scale) * inside
        sx = x + reach * np.tanh(dx * scale * 65)
        sy = y + reach * np.tanh(dy * scale * 45) * 0.55
        warped = cv2.remap(
            base, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        # Only nearer protected regions or coat hems cast contact shadows.
        f = front.astype(np.float32)
        weight = blur(f, 1.6)
        near = blur(f * z, 1.6) / np.maximum(weight, 1e-6)
        occlusion = np.clip((surface - near) / 0.035, 0, 1) * np.minimum(1, 3 * weight)
        light = 1 + 0.085 * inside * np.tanh(dx * scale * 55) - 0.18 * occlusion
        cloth = warped.astype(np.float32) * light[..., None]
        result[mask] = np.rint(cloth[mask]).clip(0, 255).astype(np.uint8)
    return result
