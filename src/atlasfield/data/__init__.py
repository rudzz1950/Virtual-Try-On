"""Garment atlas generators, loaders, and 5-set AtlasField samplers."""

from .parametric_garments import (
    GarmentAtlas,
    GarmentPanel,
    SeamSpec,
    build_layered_outfit,
    build_long_sleeve,
    build_open_jacket,
    build_skirt,
    build_trousers,
    build_tshirt,
    generate_garment,
)
from .sampler import (
    AtlasFieldBatch,
    BoundarySampleSet,
    SupportSampleSet,
    SurfaceSampleSet,
    compute_uv_support_sdf,
    sample_garment_atlas,
)

__all__ = [
    "GarmentPanel",
    "SeamSpec",
    "GarmentAtlas",
    "build_tshirt",
    "build_open_jacket",
    "build_skirt",
    "build_trousers",
    "build_layered_outfit",
    "build_long_sleeve",
    "generate_garment",
    "SurfaceSampleSet",
    "BoundarySampleSet",
    "SupportSampleSet",
    "AtlasFieldBatch",
    "compute_uv_support_sdf",
    "sample_garment_atlas",
]
