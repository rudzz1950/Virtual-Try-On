"""Segment clothing and extract product photos against plain backgrounds."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_PARSER_CACHE = None

LABEL_NAMES = {
    0: "background",
    1: "hat",
    2: "hair",
    3: "sunglasses",
    4: "upper_clothes",
    5: "skirt",
    6: "pants",
    7: "dress",
    8: "belt",
    9: "left_shoe",
    10: "right_shoe",
    11: "face",
    12: "left_leg",
    13: "right_leg",
    14: "left_arm",
    15: "right_arm",
    16: "bag",
    17: "scarf",
}


@dataclass
class ClothingParseResult:
    """Semantic human parsing masks at exact original photo resolution."""

    labels: np.ndarray  # (H, W) int64 class IDs (0..17)
    upper_mask: np.ndarray  # (H, W) bool — jacket / shirt / top
    pants_mask: np.ndarray  # (H, W) bool — trousers / jeans
    protected_mask: np.ndarray  # (H, W) bool — face, hair, hands/arms, shoes, bag


def parse_human_clothing(
    person_rgb: np.ndarray, device: str | None = None
) -> ClothingParseResult:
    """Segment human clothing & protected regions using SegFormer (`mattmdjaga/segformer_b2_clothes`)."""
    global _PARSER_CACHE
    from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_id = "mattmdjaga/segformer_b2_clothes"
    if _PARSER_CACHE is None:
        processor = SegformerImageProcessor.from_pretrained(model_id)
        model = AutoModelForSemanticSegmentation.from_pretrained(model_id).eval()
        _PARSER_CACHE = (processor, model)
    processor, model = _PARSER_CACHE
    model.to(dev)

    h, w, _ = person_rgb.shape
    pil_img = Image.fromarray(person_rgb)
    inputs = processor(images=pil_img, return_tensors="pt").to(dev)
    with torch.no_grad():
        logits = model(**inputs).logits
    upsampled = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
    labels = upsampled.argmax(dim=1)[0].cpu().numpy().astype(np.int64)

    upper_mask = (labels == 4) | (labels == 7) | (labels == 17)
    pants_mask = (labels == 6) | (labels == 8)
    # Strictly protect identity & foreground objects: hair, face, arms/hands, shoes, bag!
    protected_mask = np.isin(labels, [1, 2, 3, 9, 10, 11, 12, 13, 14, 15, 16])

    return ClothingParseResult(
        labels=labels,
        upper_mask=upper_mask,
        pants_mask=pants_mask,
        protected_mask=protected_mask,
    )


def extract_garment_foreground(
    garment_rgb: np.ndarray, tol: float = 20.0
) -> tuple[np.ndarray, np.ndarray]:
    """Remove studio white/light-gray flat-lay background via border-seeded flood-fill.

    Returns:
        (cropped_rgb uint8, cropped_alpha float32 in [0, 1]) tightly cropped to the garment!
    """
    rgb = np.asarray(garment_rgb, dtype=np.uint8).copy()
    h, w, _ = rgb.shape

    # Sample background color from the 4 border corners
    corners = np.concatenate(
        [
            rgb[:10, :10].reshape(-1, 3),
            rgb[:10, -10:].reshape(-1, 3),
            rgb[-10:, :10].reshape(-1, 3),
            rgb[-10:, -10:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    bg_col = np.median(corners, axis=0)

    # Candidate background pixels: close in color to the studio background
    dist = np.linalg.norm(rgb.astype(np.float32) - bg_col[None, None, :], axis=-1)
    bg_cand = (dist < tol).astype(np.uint8)

    # Keep ONLY background regions connected to the image border (preserves interior white stripes/ripped holes!)
    num_l, cc = cv2.connectedComponents(bg_cand, connectivity=8)
    border_labels = np.unique(
        np.concatenate([cc[0, :], cc[-1, :], cc[:, 0], cc[:, -1]])
    )
    is_bg = np.isin(cc, border_labels[border_labels > 0])
    fg = (~is_bg).astype(np.uint8)

    # Close tiny pinholes inside garment & smooth edges gently
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    fg = cv2.morphologyEx(
        fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    ys, xs = np.where(fg > 0)
    if len(xs) < 20:
        return rgb, np.ones((h, w), dtype=np.float32)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    alpha = cv2.GaussianBlur(fg[y0:y1, x0:x1].astype(np.float32), (3, 3), 0)
    return rgb[y0:y1, x0:x1], np.clip(alpha, 0.0, 1.0)
