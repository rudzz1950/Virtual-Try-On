"""Metric-guided meshing, contour extraction, seam pairing, and texture baking."""

from .contours import ChartContour, extract_chart_contours, rdp_simplify_closed, refine_contour_roots, resample_closed_polyline
from .metric_mesher import front_projection, AtlasMeshResult, atlas_field_to_mesh, bake_rgba_atlas, compute_riemannian_metric, metric_edge_length
from .seam_pairing import BoundarySamples, SeamPair, pair_seam_boundaries, sample_chart_boundaries

__all__ = [
    "ChartContour",
    "extract_chart_contours",
    "rdp_simplify_closed",
    "refine_contour_roots",
    "resample_closed_polyline",
    "BoundarySamples",
    "SeamPair",
    "sample_chart_boundaries",
    "pair_seam_boundaries",
    "front_projection",
    "AtlasMeshResult",
    "compute_riemannian_metric",
    "metric_edge_length",
    "atlas_field_to_mesh",
    "bake_rgba_atlas",
]
