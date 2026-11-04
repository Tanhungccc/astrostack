"""Partial-Attribution Instance Segmentation (PAIS) helpers for AstroStack."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed
from skimage.feature import peak_local_max


def watershed_deblend(image: np.ndarray, min_distance: int = 5, threshold: float = 0.0) -> np.ndarray:
    """Marker-controlled watershed deblending of overlapping sources.

    Improvement over the plain geometry-seeded watershed: markers are
    seeded from local intensity maxima of a lightly smoothed image (not
    from the distance transform of the mask), so every source core seeds
    its own segment and a featureless frame yields no segments at all.
    The resulting hard segmentation feeds the PAIS partial-attribution
    masks (see ``partial_attribution_masks``).
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError("Expected 2D image")
    mask = img > threshold
    # Light smoothing so per-pixel noise does not seed spurious segments.
    smooth = ndimage.gaussian_filter(img, sigma=1.0)
    coords = peak_local_max(smooth, min_distance=min_distance, labels=mask)
    markers = np.zeros_like(mask, dtype=int)
    if len(coords):
        markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
        markers = ndimage.label(markers)[0]
    seg = watershed(-img, markers, mask=mask)
    return seg


def partial_attribution_masks(image: np.ndarray, sources: list, n_nearest: int = 3):
    """Placeholder PCR encoding: returns center-of-mass + simple fractional masks.

    Full PAIS requires a trained network; this provides the data structures.
    """
    img = np.asarray(image, dtype=np.float32)
    h, w = img.shape[:2]
    com = np.zeros((h, w), dtype=np.float32)
    for (y, x) in sources:
        yy, xx = np.mgrid[:h, :w]
        com += np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 8 ** 2))
    com = np.clip(com, 0, 1)
    # fractional masks: uniform split among n_nearest (placeholder)
    masks = []
    if sources:
        for (y, x) in sources:
            m = np.exp(-((np.arange(w)[None, :] - x) ** 2 + (np.arange(h)[:, None] - y) ** 2) / (2 * 8 ** 2))
            masks.append(m)
        stack = np.stack(masks, axis=-1)
        stack = stack / (stack.sum(axis=-1, keepdims=True) + 1e-12)
    else:
        stack = np.zeros((h, w, 1), dtype=np.float32)
    return com, stack


__all__ = ["watershed_deblend", "partial_attribution_masks"]
