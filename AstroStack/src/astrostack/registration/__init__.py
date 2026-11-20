"""Registration module for AstroStack."""
from .star_alignment import (
    detect_stars, build_triangle_patterns, match_triangles, compute_affine_transform,
)
from .pipeline import register_images, register_image_list, RegistrationMethod, RegistrationResult
from .distortion import DistortionModel, fit_distortion_model, apply_distortion_correction
from .phase import PCParams, PCEstimate, estimate_pc_translation

# WCS bootstrap is optional machinery (header seed + Gaia patch; only some
# CLI routes engage it) and its plate-solving import chain costs ~0.9 s of
# EVERY run's startup (card 85: measured 0.86 s in the fused-CLI profile).
# Import it lazily on first attribute access (PEP 562) — `from
# astrostack.registration import WCSBootstrapper` keeps working, the
# package import no longer pays for it.
_WCS_BOOTSTRAP_NAMES = frozenset({
    "WCSBootstrapResult", "WCSBootstrapper", "relative_wcs",
    "telemetry_event", "wcs_to_header",
})


def __getattr__(name: str):
    if name in _WCS_BOOTSTRAP_NAMES:
        from . import wcs_bootstrap as _wcs_bootstrap

        return getattr(_wcs_bootstrap, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_WCS_BOOTSTRAP_NAMES))


__all__ = [
    "detect_stars", "build_triangle_patterns", "match_triangles", "compute_affine_transform",
    "register_images", "register_image_list", "RegistrationMethod", "RegistrationResult",
    "DistortionModel", "fit_distortion_model", "apply_distortion_correction",
    "PCParams", "PCEstimate", "estimate_pc_translation",
    "WCSBootstrapResult", "WCSBootstrapper", "relative_wcs", "telemetry_event", "wcs_to_header",
]
