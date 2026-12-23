"""Contact shadows, directional lighting and deterministic camera grain."""

import cv2
import numpy as np


def apply_ao_contact_shadows(
    comp: np.ndarray,
    upper_mask: np.ndarray,
    pants_mask: np.ndarray,
    protected_mask: np.ndarray,
) -> np.ndarray:
    """Add soft photographic ambient-occlusion contact shadows at bag, collar, and waist seams."""
    out = comp.astype(np.float32).copy()
    k_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    k_med = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    # 1. Soft shadow cast by protected foreground (head/chin/neck + black bag) onto adjacent coat
    prot_dil = cv2.dilate(protected_mask.astype(np.uint8), k_big).astype(np.float32)
    prot_blur = cv2.GaussianBlur(prot_dil, (21, 21), 0)
    ao_prot = (
        prot_blur
        * upper_mask.astype(np.float32)
        * (1.0 - protected_mask.astype(np.float32))
    )
    out *= (1.0 - 0.28 * np.clip(ao_prot, 0.0, 1.0))[..., None]

    # 2. Subtle drop shadow cast by bottom hem of trench coat onto upper waistband of jeans
    upper_dil = cv2.dilate(upper_mask.astype(np.uint8), k_med).astype(np.float32)
    upper_blur = cv2.GaussianBlur(upper_dil, (17, 17), 0)
    # Shift shadow slightly downward (mimics overhead studio light!)
    M = np.float32([[1, 0, -2], [0, 1, 7]])
    h, w = upper_mask.shape
    upper_down = cv2.warpAffine(upper_blur, M, (w, h))
    ao_waist = upper_down * pants_mask.astype(np.float32)
    out *= (1.0 - 0.30 * np.clip(ao_waist, 0.0, 1.0))[..., None]

    # 3. Soft directional studio vignette matching right-to-left wall light on the replaced garment
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij"
    )
    cloth = upper_mask | pants_mask
    if np.any(cloth):
        cx = float(xx[cloth].mean())
        cw = max(float(xx[cloth].max() - xx[cloth].min()), 1.0)
        # Right side lit gently (+4%), left side softly shadowed (-16%)
        dir_light = np.clip(1.0 + 0.14 * ((xx - cx) / (0.5 * cw)), 0.84, 1.06)
        out[cloth] *= dir_light[cloth, None]

    return np.clip(out, 0.0, 255.0)


def match_camera_tone_and_grain(
    garment_rgb: np.ndarray,
    person_rgb: np.ndarray,
    cloth_mask: np.ndarray,
    seed: int = 7,
) -> np.ndarray:
    """Match subtle studio warmth & high-frequency camera grain of the original photo."""
    out = garment_rgb.astype(np.float32).copy()
    # Match subtle RGB tint drift toward warm studio background
    bg_l = person_rgb[:24, :24].mean(axis=(0, 1)).astype(np.float32)
    bg_gray = float(bg_l.mean())
    tint = np.clip(bg_l / max(bg_gray, 1.0), 0.96, 1.05)
    out[cloth_mask] *= (0.65 + 0.35 * tint)[None, :]

    # Add realistic fine camera sensor grain matched to original photo's flat wall noise
    wall = person_rgb[:64, :64].astype(np.float32)
    wall_hp = wall - cv2.GaussianBlur(wall, (5, 5), 0)
    grain_std = float(np.clip(wall_hp.std(), 0.8, 3.2))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, grain_std, size=out.shape).astype(np.float32)
    out[cloth_mask] += noise[cloth_mask]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
