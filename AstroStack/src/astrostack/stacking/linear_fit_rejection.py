"""Linear-fit rejection for AstroStack (Siril-style)."""
from __future__ import annotations

import numpy as np


def linear_fit_rejection_stack(frames: np.ndarray, sigma: float = 3.0,
                                iterations: int = 5) -> np.ndarray:
    """Stack frames using linear-fit rejection.

    For each pixel, fits a line across the frame index and rejects
    outliers beyond sigma * residual_std, then averages the inliers.
    Vectorized over all pixels (identical math to the original per-pixel
    loop, which needed hours on real frames); the per-pixel inlier
    iteration and its early stop are preserved.  NaN frames are excluded
    from the fit; a pixel with no valid frames comes out NaN.

    frames: (N, H, W) or (N, H, W, C).
    """
    frames = np.asarray(frames)
    squeeze = frames.ndim == 3
    if squeeze:
        frames = frames[:, :, :, None]
    if frames.dtype != np.float32:
        frames = frames.astype(np.float32)
    n = frames.shape[0]
    # (N, H, W, C) is C-contiguous, so this reshape is an (N, P, C) view
    y = frames.reshape(n, -1, frames.shape[-1])
    p, c = y.shape[1], y.shape[2]

    x = np.arange(n, dtype=np.float32)
    inl = np.isfinite(y)

    x_c = x - x.mean()

    for _ in range(iterations):
        cnt = inl.sum(axis=0)  # (P, C)
        ok = cnt >= 2
        cnt_safe = np.maximum(cnt, 1)
        ym = np.where(inl, y, 0.0).sum(axis=0) / cnt_safe
        xim = np.where(inl, x[:, None, None], 0.0).sum(axis=0) / cnt_safe
        # x_c must broadcast on the N axis, not the trailing C axis
        xc3 = x_c[:, None, None]
        sxy = ((xc3 * (y - ym[None])) * inl).sum(axis=0)
        sxx = (inl * (xc3 * xc3)).sum(axis=0)
        slope = np.where(ok, sxy / np.maximum(sxx, 1e-12), 0.0)
        intercept = ym - slope * xim
        model = slope[None] * x[:, None, None] + intercept[None]  # (N,P,C)
        resid = np.where(inl, y - model, np.inf)
        sd = np.sqrt(
            np.where(inl, resid * resid, 0.0).sum(axis=0) / cnt_safe
        ) + 1e-12
        new_inl = inl & (np.abs(resid) < sigma * sd)
        if np.array_equal(new_inl, inl):
            break
        inl = new_inl

    cnt = inl.sum(axis=0)
    with np.errstate(invalid="ignore"):
        out = np.where(cnt > 0,
                       np.where(inl, y, 0.0).sum(axis=0) / np.maximum(cnt, 1),
                       np.nan)
    out = out.reshape(frames.shape[1], frames.shape[2], frames.shape[3])
    if squeeze:
        out = out[..., 0]
    return out.astype(np.float32)


__all__ = ["linear_fit_rejection_stack"]
