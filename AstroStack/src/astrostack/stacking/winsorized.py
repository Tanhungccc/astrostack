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


def moments_winsorized_ref(
    samples: np.ndarray,
    kappa: float = 3.0,
) -> float:
    """CPU golden reference of the fused hybrid estimator (card S4 §7).

    Two self-consistent rounds over one pixel's samples, no sorting:

        µ0, s0  = moments(x)                      (robust-ish, outlier-laden)
        keep    = |x - µ0| <= kappa * s0          (kappa gate)
        µ1, s1  = moments(x[keep])                (clean moments)
        y       = clip(x, µ1 - kappa*s1, µ1 + kappa*s1)   (winsorize ALL)
        return  mean(y over finite x)

    This is the pure anchor the fused GPU pass-3 kernel is parity-tested
    against; xp-compatible (numpy here), no I/O, deterministic.
    """
    x = np.asarray(samples, dtype=np.float64)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return float("nan")
    mu0 = finite.mean()
    s0 = finite.std()
    if s0 <= 0.0:
        return float(mu0)
    keep = np.abs(finite - mu0) <= kappa * s0
    clean = finite[keep]
    if clean.size < 3:
        clean = finite
    mu1 = clean.mean()
    s1 = clean.std()
    lo, hi = mu1 - kappa * s1, mu1 + kappa * s1
    y = np.clip(x, lo, hi)
    return float(np.nanmean(np.where(np.isfinite(x), y, np.nan)))


__all__ = ["winsorized_sigma_stack", "moments_winsorized_ref"]
