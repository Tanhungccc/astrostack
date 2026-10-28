"""GPU-accelerated Bayer pattern debayering with CuPy."""

from __future__ import annotations

import numpy as np
from astrostack.gpu import gpu_available, get_cupy


def debayer_gpu(mosaic: np.ndarray, pattern: str = "GRBG") -> np.ndarray:
    """Debayer CFA mosaic to RGB using GPU.

    Args:
        mosaic: 2D CFA mosaic (H, W) uint16 or float
        pattern: Bayer pattern 'RGGB', 'GRBG', 'BGGR', 'GBRG'

    Returns:
        RGB image (H, W, 3) float32
    """
    if not gpu_available():
        raise RuntimeError("GPU not available")

    cp = get_cupy()
    mosaic_gpu = cp.asarray(mosaic, dtype=cp.float32)

    # Convert to GRBG layout first
    if pattern.upper() != 'GRBG':
        mosaic_gpu = _convert_to_grbg_gpu(mosaic_gpu, pattern)

    # Bilinear debayer
    rgb = _debayer_bilinear_gpu(mosaic_gpu)

    # Convert back to CPU
    return cp.asnumpy(rgb)


def _convert_to_grbg_gpu(mosaic: cp.ndarray, pattern: str) -> cp.ndarray:
    """Convert any Bayer pattern to GRBG on GPU."""
    cp = get_cupy()

    h, w = mosaic.shape
    if h % 2 or w % 2:
        raise ValueError("CFA dimensions must be even")

    pattern = pattern.upper()
    if pattern == 'GRBG':
        return mosaic

    # Extract 2x2 tiles
    tiles = mosaic.reshape(h//2, 2, w//2, 2).transpose(0, 2, 1, 3)

    # Pattern → GRBG index mapping
    pattern_map = {
        'RGGB': [2, 0, 3, 1],
        'BGGR': [1, 3, 0, 2],
        'GBRG': [0, 2, 1, 3],
    }

    if pattern not in pattern_map:
        raise ValueError(f"Unknown Bayer pattern: {pattern}")

    idx = pattern_map[pattern]
    flat = tiles.reshape(h//2, w//2, 4)
    reordered = cp.empty_like(flat)
    for i, j in enumerate(idx):
        reordered[:, :, i] = flat[:, :, j]

    return reordered.reshape(h//2, w//2, 2, 2).transpose(0, 2, 1, 3).reshape(h, w)


def _debayer_bilinear_gpu(mosaic: cp.ndarray) -> cp.ndarray:
    """GRBG bilinear debayering on GPU."""
    cp = get_cupy()

    # Pad for boundary handling
    padded = cp.pad(mosaic, 1, mode='reflect')
    center = padded[1:-1, 1:-1]
    left = padded[1:-1, :-2]
    right = padded[1:-1, 2:]
    up = padded[:-2, 1:-1]
    down = padded[2:, 1:-1]
    diagonal = (padded[:-2, :-2] + padded[:-2, 2:] +
                padded[2:, :-2] + padded[2:, 2:]) * 0.25
    horizontal = (left + right) * 0.5
    vertical = (up + down) * 0.5

    # Create masks for GRBG pattern
    h, w = center.shape
    rows = cp.arange(h)[:, None] % 2 == 0
    cols = cp.arange(w)[None, :] % 2 == 0
    red_sites = rows & ~cols          # G(0,0), R(0,1), B(1,0), G(1,1) layout
    blue_sites = ~rows & cols
    green_even = rows & cols
    green_odd = ~rows & ~cols
    green_sites = green_even | green_odd

    red = cp.where(red_sites, center,
                  cp.where(green_even, horizontal,
                          cp.where(green_odd, vertical, diagonal)))
    green = cp.where(green_sites, center,
                    cp.where(red_sites, horizontal, vertical))
    blue = cp.where(blue_sites, center,
                   cp.where(green_even, vertical,
                           cp.where(green_odd, horizontal, diagonal)))

    return cp.stack((red, green, blue), axis=-1)


__all__ = ['debayer_gpu']
