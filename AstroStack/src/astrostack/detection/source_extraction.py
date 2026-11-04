"""Source extraction algorithms for AstroStack (classical)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.morphology import remove_small_objects
from skimage.measure import label


def sextractor_like(image: np.ndarray, threshold_sigma: float = 3.0,
                    min_area: int = 5) -> np.ndarray:
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError("Expected 2D")
    bg = np.median(img)
    noise = np.std(img) + 1e-12
    thr = bg + threshold_sigma * noise
    mask = img > thr
    mask = remove_small_objects(mask, min_size=min_area)
    labeled = label(mask)
    return labeled


def noisechisel_like(image: np.ndarray, quantile: float = 0.3) -> np.ndarray:
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError("Expected 2D")
    thr = np.quantile(img, quantile)
    mask = img > thr
    # morphology: close small holes
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = remove_small_objects(mask, min_size=10)
    labeled = label(mask)
    return labeled


def mtobjects_like(image: np.ndarray, min_area: int = 5) -> np.ndarray:
    """Max-tree-inspired: threshold at multiple levels, keep significant components."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError("Expected 2D")
    levels = np.linspace(img.min(), img.max(), 8)
    out = np.zeros_like(img, dtype=int)
    label_counter = 1
    for lev in levels[::-1]:
        mask = img >= lev
        mask = remove_small_objects(mask, min_size=min_area)
        lab = label(mask)
        # add new components
        for region_label in range(1, lab.max() + 1):
            comp = lab == region_label
            if not np.any(out[comp]):
                out[comp] = label_counter
                label_counter += 1
    return out


__all__ = ["sextractor_like", "noisechisel_like", "mtobjects_like"]
