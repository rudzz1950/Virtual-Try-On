"""Transfer product textures into the segmented top and trouser regions."""

import cv2
import numpy as np

from .clothing_parser import extract_garment_foreground


def _soft_shading_map(
    person_rgb: np.ndarray, mask: np.ndarray, strength: float = 0.45
) -> np.ndarray:
    """Soft tanh-compressed fold/shadow map clamped strictly to [0.72, 1.08]."""
    luma = (
        0.299 * person_rgb[..., 0]
        + 0.587 * person_rgb[..., 1]
        + 0.114 * person_rgb[..., 2]
    ).astype(np.float32)
    vals = luma[mask]
    med = max(float(np.median(vals)), 25.0)
    # Remove high-frequency noise & keep smooth macro studio lighting + cloth folds
    luma_smooth = cv2.GaussianBlur(luma, (17, 17), 0)
    raw = (luma_smooth - med) / max(med, 35.0)
    comp = np.tanh(raw * 1.4)
    # Asymmetric clamp: allow natural dark shadows (0.72) while preventing white blowouts (1.08!)
    shade = np.clip(1.0 + strength * comp, 0.72, 1.08)
    return shade.astype(np.float32)


def _inpaint_garment_bg(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Fill non-foreground pixels of a cutout using nearest valid fabric pixel (zero white leaks!)."""
    fg = alpha > 0.45
    if fg.all() or not fg.any():
        return rgb.copy()
    mask_u8 = (~fg).astype(np.uint8) * 255
    filled = cv2.inpaint(rgb, mask_u8, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    return filled


def _fit_jeans_per_leg(
    person_rgb: np.ndarray,
    pants_mask: np.ndarray,
    jeans_rgb: np.ndarray,
    jeans_alpha: np.ndarray,
    pose,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp left & right distressed jean legs independently to eliminate inner-thigh seam gaps."""
    h, w, _ = person_rgb.shape
    ys, xs = np.where(pants_mask)
    if len(xs) < 20:
        return np.zeros_like(person_rgb), np.zeros((h, w), dtype=np.float32)

    j_filled = _inpaint_garment_bg(jeans_rgb, jeans_alpha)
    gh, gw, _ = j_filled.shape
    src_mid = gw // 2

    # Build smooth midline separating viewer-left leg (person right) and viewer-right leg (person left)
    r_hip, l_hip = pose.pt("right_hip"), pose.pt("left_hip")
    r_an, l_an = pose.pt("right_ankle"), pose.pt("left_ankle")
    hip_mx = 0.5 * (r_hip[0] + l_hip[0])
    an_mx = 0.5 * (r_an[0] + l_an[0])
    y0, y1 = int(ys.min()), int(ys.max())

    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij"
    )
    t_row = np.clip((yy - y0) / max(float(y1 - y0), 1.0), 0.0, 1.0)
    mid_x = hip_mx * (1.0 - t_row) + an_mx * t_row

    shade = _soft_shading_map(person_rgb, pants_mask, strength=0.40)
    out_rgb = np.zeros((h, w, 3), dtype=np.float32)

    # Warp each leg half independently using its own tight source & target bounds
    legs = [
        (pants_mask & (xx < mid_x), j_filled[:, :src_mid]),  # viewer-left leg
        (pants_mask & (xx >= mid_x), j_filled[:, src_mid:]),  # viewer-right leg
    ]
    for leg_mask, src_leg in legs:
        ly, lx = np.where(leg_mask)
        if len(lx) < 10:
            continue
        ly0, ly1 = int(ly.min()), int(ly.max())
        sh, sw, _ = src_leg.shape

        # Compute clean row span of THIS leg only (no gap across thighs!)
        for ry in range(ly0, ly1 + 1):
            rx = np.where(leg_mask[ry])[0]
            if len(rx) == 0:
                continue
            tv = (ry - y0) / max(float(y1 - y0), 1.0)
            sy = int(np.clip(round(tv * (sh - 1)), 0, sh - 1))
            tx0, tx1 = float(rx.min()), float(rx.max())
            u = np.clip((rx.astype(np.float32) - tx0) / max(tx1 - tx0, 1.0), 0.0, 1.0)
            sx = np.clip(np.round(u * (sw - 1)).astype(np.int64), 0, sw - 1)
            out_rgb[ry, rx] = src_leg[sy, sx].astype(np.float32)

    # Gently smooth tiny vertical step transitions along the hip-to-ankle midline
    out_rgb = np.clip(out_rgb * shade[..., None], 0.0, 255.0)
    alpha = cv2.GaussianBlur(
        pants_mask.astype(np.float32), (5, 5), 0
    ) * pants_mask.astype(np.float32)
    return np.clip(np.round(out_rgb), 0, 255).astype(np.uint8), alpha


def _inpaint_garment_edge_fabric(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Inpaint outside cutout strictly from eroded interior fabric (zero pale edge halo!)."""
    fg = alpha > 0.70
    # Erode 3 px inward to discard bright anti-aliased flat-lay edge pixels
    fg_inner = (
        cv2.erode(
            fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        > 0
    )
    if not fg_inner.any():
        fg_inner = fg
    mask_u8 = (~fg_inner).astype(np.uint8) * 255
    return cv2.inpaint(rgb, mask_u8, inpaintRadius=11, flags=cv2.INPAINT_TELEA)


def fit(person_rgb, coat_rgb, jeans_rgb, parse, pose):
    coat_fg, coat_a = extract_garment_foreground(coat_rgb, tol=28.0)
    jeans_fg, jeans_a = extract_garment_foreground(jeans_rgb, tol=26.0)

    upper_clean = parse.upper_mask & (~parse.protected_mask)
    pants_clean = parse.pants_mask & (~parse.protected_mask)

    if not upper_clean.any() or pants_clean.sum() < 20:
        raise ValueError("Use a full-body portrait with a visible top and trousers.")

    # Coat: crop tighter inside the flared shoulders (16% each side) + eroded fabric fill
    ch_full = coat_fg.shape[0]
    cut_y = int(round(0.81 * ch_full))
    c_filled = _inpaint_garment_edge_fabric(coat_fg[:cut_y], coat_a[:cut_y])
    gh, gw, _ = c_filled.shape
    ys, xs = np.where(upper_clean)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    margin_u = int(0.16 * gw)
    c_core = c_filled[:, margin_u : gw - margin_u]
    c_res = cv2.resize(
        c_core, (x1 - x0 + 1, y1 - y0 + 1), interpolation=cv2.INTER_CUBIC
    )
    shade_u = _soft_shading_map(person_rgb, upper_clean, strength=0.44)
    coat_buf = np.zeros_like(person_rgb, dtype=np.float32)
    coat_buf[y0 : y1 + 1, x0 : x1 + 1] = c_res.astype(np.float32)
    coat_buf = np.clip(coat_buf * shade_u[..., None], 0.0, 255.0)
    # Feather edges gently inward so coat blends softly against wall/neck/bag
    u_alpha = cv2.GaussianBlur(
        upper_clean.astype(np.float32), (7, 7), 0
    ) * upper_clean.astype(np.float32)

    jeans_warped, j_alpha = _fit_jeans_per_leg(
        person_rgb, pants_clean, jeans_fg, jeans_a, pose
    )

    comp = person_rgb.astype(np.float32)
    comp = (
        comp * (1.0 - j_alpha[..., None])
        + jeans_warped.astype(np.float32) * j_alpha[..., None]
    )
    comp = comp * (1.0 - u_alpha[..., None]) + coat_buf * u_alpha[..., None]

    return comp, upper_clean, pants_clean
