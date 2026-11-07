"""Deconvolution module for AstroStack (card 36).

Slice 1: FFT Richardson-Lucy (TV-regularized, early stop) + one-pass
Wiener.  Split-Bregman / VST are card-36 phases 3-4.
"""
from .rl_deconv import (
    DeconvParams,
    apply_rl_deconvolution,
    deconvolve_image,
    deconvolve_rl_fft,
    edgetaper_psf,
    measure_psf_fwhm,
    moffat_kernel,
    richardson_lucy,
)
from .wiener import deconvolve_wiener

__all__ = [
    "DeconvParams",
    "apply_rl_deconvolution",
    "deconvolve_image",
    "deconvolve_rl_fft",
    "deconvolve_wiener",
    "edgetaper_psf",
    "measure_psf_fwhm",
    "moffat_kernel",
    "richardson_lucy",
]
