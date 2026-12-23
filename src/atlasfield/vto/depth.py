"""Single-view relative depth using the official DA3 Small network."""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_model
from torch import nn
from torchvision.transforms.functional import normalize, to_tensor

CACHE = Path.home() / ".cache" / "atlasfield-v4"


@torch.inference_mode()
def estimate(rgb):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = CACHE / "weights"
    source = CACHE / "da3" / "src"
    if not source.is_dir() or not (folder / "model.safetensors").is_file():
        raise FileNotFoundError("Run python scripts/setup_depth.py first.")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from depth_anything_3.cfg import create_object

    wrapper = nn.Module()
    wrapper.model = create_object(OmegaConf.load(folder / "config.json").config)
    load_model(wrapper, str(folder / "model.safetensors"), strict=True)
    h, w = rgb.shape[:2]
    size = tuple(max(14, round(d * 36 / max(w, h)) * 14) for d in (w, h))
    x = to_tensor(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA))
    x = normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    pred = wrapper.model.eval().to(device)(x[None, None].to(device))
    depth = pred.depth.squeeze().cpu().numpy()
    if depth.ndim != 2 or not np.isfinite(depth).all() or depth.min() <= 0:
        raise ValueError("Invalid DA3 depth")
    return cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
