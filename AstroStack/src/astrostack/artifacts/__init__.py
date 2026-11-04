"""Artifacts module for AstroStack."""
from .deepghost import DeepGhostDetector, ray_tracing_mask
from .transient import (
    detect_cosmic_ray_mask,
    detect_trail_mask,
    detect_transient_artifacts,
)

__all__ = [
    "DeepGhostDetector",
    "ray_tracing_mask",
    "detect_cosmic_ray_mask",
    "detect_trail_mask",
    "detect_transient_artifacts",
]
