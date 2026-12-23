"""Surface-structure and UV atlas evaluation metrics for Garment-AtlasField."""

from .surface_structure import (
    SurfaceStructureReport,
    UVAtlasStats,
    compute_uv_atlas_stats,
    evaluate_surface_structure,
)

__all__ = [
    "SurfaceStructureReport",
    "UVAtlasStats",
    "evaluate_surface_structure",
    "compute_uv_atlas_stats",
]
