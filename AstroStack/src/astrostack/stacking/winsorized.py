"""Winsorized sigma rejection for AstroStack."""
from __future__ import annotations

import numpy as np


def winsorized_sigma_stack(frames: np.ndarray, sigma: float = 3.0,
                          iterations: int = 3) -> np.ndarray:
    """Stack frames with winsorized sigma clipping.

    Per pixel across frames: iteratively winsorize (clip values into
    [median - sigma*sd, median + sigma*sd]) and average the result.
    Vectorized over all pixels — the math matches the original per-pixel
    loop, which needed hours on real frames.  NaN frames are excluded
    (nan-median / nan-std), consistent with the rest of the stackers.

    frames: (N, H, W) or (N, H, W, C).
    """
    frames = np.asarray(frames)
    squeeze = frames.ndim == 3
    if squeeze:
        frames = frames[:, :, :, None]
    if frames.dtype != np.float32:
        frames = frames.astype(np.float32)
    # private copy — the caller's array must not be winsorized in place
    # (frames[:, c] views are shared between stacking methods)
    v = frames.copy()
    for _ in range(iterations):
        med = np.nanmedian(v, axis=0, keepdims=True)
        dev = np.where(np.isfinite(v), v - med, 0.0)
        cnt = np.isfinite(v).sum(axis=0, keepdims=True)
        sd = np.sqrt((dev * dev).sum(axis=0, keepdims=True) / np.maximum(cnt, 1))
        lo = med - sigma * (sd + 1e-12)
        hi = med + sigma * (sd + 1e-12)
        v = np.where(np.isfinite(v), np.clip(v, lo, hi), np.nan)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(v, axis=0)
    if squeeze:
        out = out[..., 0]
    return out.astype(np.float32)


__all__ = ["winsorized_sigma_stack"]
