"""Locate the primary person and their COCO joints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torchvision

COCO_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

_CACHED_MODEL = None


@dataclass
class DetectedPose:
    """17 COCO keypoints in image pixel coordinates (x, y, score)."""

    keypoints: dict[str, np.ndarray]  # name -> (x, y, score)
    bbox: tuple[float, float, float, float]
    score: float

    def pt(self, name: str) -> np.ndarray:
        return self.keypoints[name][:2].astype(np.float32)


def detect_person_pose(
    person_rgb: np.ndarray, device: str | None = None
) -> DetectedPose:
    """Detect the primary person's 17 COCO keypoints via torchvision Keypoint R-CNN."""
    global _CACHED_MODEL
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if _CACHED_MODEL is None:
        _CACHED_MODEL = torchvision.models.detection.keypointrcnn_resnet50_fpn(
            weights="DEFAULT"
        ).eval()
    _CACHED_MODEL.to(dev)

    t = torchvision.transforms.functional.to_tensor(person_rgb).to(dev)
    with torch.no_grad():
        out = _CACHED_MODEL([t])[0]

    if len(out["scores"]) == 0:
        raise RuntimeError("No person detected in image")

    # Pick highest-confidence person detection
    best_i = int(torch.argmax(out["scores"]).item())
    kps = out["keypoints"][best_i].cpu().numpy()
    scores = out["keypoints_scores"][best_i].cpu().numpy()
    box = out["boxes"][best_i].cpu().numpy()

    kp_dict = {
        name: np.array(
            [float(kps[i, 0]), float(kps[i, 1]), float(scores[i])], dtype=np.float32
        )
        for i, name in enumerate(COCO_NAMES)
    }
    return DetectedPose(
        keypoints=kp_dict,
        bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
        score=float(out["scores"][best_i].item()),
    )
