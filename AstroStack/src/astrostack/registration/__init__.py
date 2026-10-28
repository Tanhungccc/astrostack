"""Image registration and alignment module for AstroStack."""

from .dft_correlation import compute_dft_shift, DFTShiftResult
from .star_alignment import (
    detect_stars,
    build_triangle_patterns,
    match_triangles,
    compute_affine_transform,
)
from .distortion import fit_distortion_model, apply_distortion_correction
from .pipeline import register_images, RegistrationMethod

__all__ = [
    'compute_dft_shift',
    'DFTShiftResult',
    'detect_stars',
    'build_triangle_patterns',
    'match_triangles',
    'compute_affine_transform',
    'fit_distortion_model',
    'apply_distortion_correction',
    'register_images',
    'RegistrationMethod',
]
