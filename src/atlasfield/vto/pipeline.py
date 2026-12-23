"""Coordinate the image models and compositing stages without filesystem I/O."""

from .clothing_parser import parse_human_clothing
from .depth import estimate
from .depth_refine import refine
from .fitting import fit
from .lighting import apply_ao_contact_shadows, match_camera_tone_and_grain
from .pose_estimator import detect_person_pose


def render(person, coat, jeans):
    """Return an RGB uint8 image matching the portrait dimensions."""
    masks = parse_human_clothing(person)
    pose = detect_person_pose(person)
    composite, upper, lower = fit(person, coat, jeans, masks, pose)
    lit = apply_ao_contact_shadows(composite, upper, lower, masks.protected_mask)
    base = match_camera_tone_and_grain(lit, person, upper | lower)
    return refine(person, base, estimate(person), upper, lower, masks.protected_mask)
