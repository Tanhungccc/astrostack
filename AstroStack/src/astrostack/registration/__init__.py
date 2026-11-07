"""Registration module for AstroStack."""
from .star_alignment import (
    detect_stars, build_triangle_patterns, match_triangles, compute_affine_transform,
)
from .pipeline import register_images, register_image_list, RegistrationMethod, RegistrationResult
from .distortion import DistortionModel, fit_distortion_model, apply_distortion_correction
from .phase import PCParams, PCEstimate, estimate_pc_translation
from .wcs_bootstrap import (
    WCSBootstrapResult, WCSBootstrapper, relative_wcs, telemetry_event, wcs_to_header,
)

__all__ = [
    "detect_stars", "build_triangle_patterns", "match_triangles", "compute_affine_transform",
    "register_images", "register_image_list", "RegistrationMethod", "RegistrationResult",
    "DistortionModel", "fit_distortion_model", "apply_distortion_correction",
    "PCParams", "PCEstimate", "estimate_pc_translation",
    "WCSBootstrapResult", "WCSBootstrapper", "relative_wcs", "telemetry_event", "wcs_to_header",
]
