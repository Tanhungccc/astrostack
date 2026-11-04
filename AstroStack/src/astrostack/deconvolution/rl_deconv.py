"""Richardson-Lucy deconvolution for AstroStack."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _gaussian_psf(size: int) -> np.ndarray:
    sigma = size / 6.0
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    psf = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return psf / psf.sum()


def richardson_lucy(image: np.ndarray, psf: np.ndarray, iterations: int = 15) -> np.ndarray:
    image = np.asarray(image, dtype=np.float64)
    psf = np.asarray(psf, dtype=np.float64)
    psf = psf / psf.sum()
    estimate = np.full_like(image, max(image.mean(), 1e-6))
    psf_mirror = psf[::-1, ::-1]
    for _ in range(iterations):
        conv = ndimage.convolve(estimate, psf, mode="reflect")
        conv = np.where(conv <= 0, 1e-12, conv)
        ratio = image / conv
        estimate *= ndimage.convolve(ratio, psf_mirror, mode="reflect")
        estimate = np.clip(estimate, 0, None)
    return estimate.astype(np.float32)


def apply_rl_deconvolution(rgb: np.ndarray, iterations: int = 15, psf_size: int = 15) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Expected (H,W,3)")
    psf = _gaussian_psf(psf_size)
    out = np.stack([richardson_lucy(arr[..., c], psf, iterations) for c in range(3)], axis=-1)
    return out.astype(np.float32)
