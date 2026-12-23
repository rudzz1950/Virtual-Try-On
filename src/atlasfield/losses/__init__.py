"""Loss functions for Garment-AtlasField."""

from .atlas_loss import compute_atlasfield_vae_loss, ramp_scale

__all__ = ["compute_atlasfield_vae_loss", "ramp_scale"]
