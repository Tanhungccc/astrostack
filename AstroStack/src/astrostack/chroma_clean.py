"""Chroma noise cleaning for AstroStack (star-preserving background cleaner).

Status: NOT wired into the processing pipeline yet. `scripts/method_search.py`
keeps its own copy of `clean_outside` for the NGC 7293 experiment, so edits
here do not change that harness; integrate into `integration/pipeline.py`
before relying on it from the CLI or GUI.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def clean_outside(arr: np.ndarray, mask: np.ndarray,
                  sigma_ch: float = 30.0, sigma_l: float = 4.0,
                  feather: float = 3.0) -> np.ndarray:
    """Remove chroma mottle outside the protected (nebula/star) mask.

    Luma is preserved (stars kept sharp); chroma field is computed on a
    star+nebula-filled version so the background mottle is estimated
    without contamination from real signal.
    """
    img = np.asarray(arr, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Expected (H,W,3)")
    m = np.clip(ndimage.gaussian_filter(np.clip(mask, 0, 1).astype(np.float32),
                                        feather, mode="nearest"), 0, 1)
    L = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    Ls = ndimage.gaussian_filter(L, sigma_l, mode="nearest")
    dl = (Ls - L)[..., None]
    out = img.copy()
    # fill stars+nebula in chroma before computing field
    star_nebula = mask > 0.3
    for c in (0, 2):
        ch = img[..., c] - img[..., 1]
        # filled chroma: inside protected region use local median
        filled = ch.copy()
        if star_nebula.any():
            med_val = float(np.median(ch[star_nebula]))
            filled[star_nebula] = med_val
        sm = ndimage.gaussian_filter(filled, sigma_ch, mode="nearest")
        out[..., c] = img[..., 1] + ch * m + sm * (1 - m)
    out = out + dl * (1 - m[..., None])
    return np.clip(out, 0, None).astype(np.float32)


def remove_background_tint(image: np.ndarray, far_mask: np.ndarray = None) -> np.ndarray:
    """Per-channel neutral lift: subtract median tint from background region."""
    img = np.asarray(image, dtype=np.float32).copy()
    if far_mask is None:
        h, w = img.shape[:2]
        yy, xx = np.mgrid[:h, :w]
        cy, cx = h // 2, w // 2
        far_mask = np.hypot(yy - cy, xx - cx) > min(h, w) * 0.3
    for c in range(3):
        bg = img[..., c][far_mask]
        if bg.size:
            med = float(np.median(bg))
            img[..., c] = img[..., c] - med
    return np.clip(img, 0, None).astype(np.float32)


__all__ = ["clean_outside", "remove_background_tint"]
