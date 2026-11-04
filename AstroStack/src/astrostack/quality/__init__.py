"""
Quality estimation module for astrophotography.

Provides star detection, PSF fitting, FWHM measurement, and quality scoring.
Reference: Siril quality.c
"""

from .psf import (
    PSFFitResult,
    moffat_profile,
    gaussian_profile,
    fit_moffat_psf,
    fit_gaussian_psf,
    fit_psf_auto,
    compute_fwhm_moffat,
    compute_fwhm_gaussian
)

from .star_detection import (
    StarDetection,
    estimate_background,
    detect_stars_log,
    refine_centroid,
    detect_and_refine_stars,
    extract_star_image
)

from .fwhm import (
    FWHMMeasurement,
    compute_radial_profile,
    measure_fwhm_profile,
    measure_fwhm_psf,
    measure_fwhm,
    measure_image_fwhm,
    fwhm_to_arcseconds,
    estimate_seeing
)

from .analyzer import (
    QualityReport,
    analyze_fits_quality,
)
from .tilt import detect_tilt
from .aberration import detect_aberration

from .quality_score import (
    QualityMetrics,
    QualityScore,
    compute_fwhm_score,
    compute_snr_score,
    compute_saturation_score,
    measure_image_snr,
    measure_saturation,
    compute_quality_score,
    compute_relative_quality,
    rank_images_by_quality,
    filter_images_by_quality,
    select_best_images
)

__all__ = [
    # FITS quality analyzer (out-of-core, per-file report)
    'QualityReport',
    'analyze_fits_quality',

    # PSF fitting
    'PSFFitResult',
    'moffat_profile',
    'gaussian_profile',
    'fit_moffat_psf',
    'fit_gaussian_psf',
    'fit_psf_auto',
    'compute_fwhm_moffat',
    'compute_fwhm_gaussian',
    
    # Star detection
    'StarDetection',
    'estimate_background',
    'detect_stars_log',
    'refine_centroid',
    'detect_and_refine_stars',
    'extract_star_image',
    
    # FWHM measurement
    'FWHMMeasurement',
    'compute_radial_profile',
    'measure_fwhm_profile',
    'measure_fwhm_psf',
    'measure_fwhm',
    'measure_image_fwhm',
    'fwhm_to_arcseconds',
    'estimate_seeing',
    
    # Quality scoring
    'QualityMetrics',
    'QualityScore',
    'compute_fwhm_score',
    'compute_snr_score',
    'compute_saturation_score',
    'measure_image_snr',
    'measure_saturation',
    'compute_quality_score',
    'compute_relative_quality',
    'rank_images_by_quality',
    'filter_images_by_quality',
    'select_best_images',
]
