"""Tiled background extraction (Siril-style) for AstroStack."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator


def tiled_background(image: np.ndarray, tile_size: int = 64,
                     sigma_clip: float = 3.0, order: int = 3) -> np.ndarray:
    """Estimate a smooth background surface via tiled median + interpolation.

    Returns a 2D float32 background map with the same shape as image.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("Expected 2D image")
    h, w = img.shape
    # tile grid
    nty = max(1, h // tile_size)
    ntx = max(1, w // tile_size)
    ty = np.zeros(nty, dtype=np.float64)
    tx = np.zeros(ntx, dtype=np.float64)
    grid = np.zeros((nty, ntx), dtype=np.float64)
    for iy in range(nty):
        for ix in range(ntx):
            y0 = int(iy * tile_size)
            y1 = min(h, y0 + tile_size)
            x0 = int(ix * tile_size)
            x1 = min(w, x0 + tile_size)
            patch = img[y0:y1, x0:x1]
            finite = patch[np.isfinite(patch)]
            if finite.size == 0:
                grid[iy, ix] = 0.0
            else:
                med = np.median(finite)
                sd = np.std(finite) + 1e-12
                inl = finite[np.abs(finite - med) < sigma_clip * sd]
                grid[iy, ix] = float(np.median(inl)) if inl.size else float(med)
            # Place the sample at the TILE CENTRE, not its top-left corner.
            ty[iy] = (y0 + y1 - 1) / 2.0
            tx[ix] = (x0 + x1 - 1) / 2.0
    # Guard interpolation order: cubic/quintic need enough grid points.
    if nty < 2 or ntx < 2:
        # Constant background (single tile) -- no interpolation possible.
        return np.full((h, w), float(grid[0, 0]) if grid.size else 0.0,
                       dtype=np.float32)
    if order >= 3:
        method = "cubic"
    elif order >= 2:
        method = "linear"
    elif order >= 1:
        method = "linear"
    else:
        method = "nearest"
    # Downgrade if not enough points for the requested order.
    if method == "cubic" and (nty < 4 or ntx < 4):
        method = "linear"
    try:
        interp = RegularGridInterpolator((ty, tx), grid, method=method,
                                         bounds_error=False, fill_value=None)
    except ValueError:
        interp = RegularGridInterpolator((ty, tx), grid, method="linear",
                                         bounds_error=False, fill_value=None)
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.column_stack([yy.ravel(), xx.ravel()])
    bg = interp(pts).reshape(h, w)
    bg = np.nan_to_num(bg, nan=0.0)
    return bg.astype(np.float32)


def remove_tiled_background(image: np.ndarray, tile_size: int = 64,
                             sigma_clip: float = 3.0) -> np.ndarray:
    img = np.asarray(image, dtype=np.float32)
    bg = tiled_background(img, tile_size=tile_size, sigma_clip=sigma_clip)
    return (img - bg).astype(np.float32)


__all__ = ["tiled_background", "remove_tiled_background"]