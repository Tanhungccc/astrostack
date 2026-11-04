"""Star eccentricity (roundness) measurement for AstroStack."""
from __future__ import annotations

import numpy as np


def measure_eccentricity(image, center, radius=8):
    img = np.asarray(image, dtype=np.float64)
    if img.ndim == 3:
        img = img[..., 1] if img.shape[2] >= 2 else img[..., 0]
    h, w = img.shape[:2]
    cx, cy = center
    xi, yi = int(round(cx)), int(round(cy))
    r = max(2, int(radius))
    if xi - r < 0 or yi - r < 0 or xi + r >= w or yi + r >= h:
        return float("nan")
    patch = img[yi - r:yi + r + 1, xi - r:xi + r + 1]
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    weights = np.clip(patch - np.median(patch), 0, None)
    total = weights.sum()
    if total <= 0:
        return float("nan")
    mx = (weights * xx).sum() / total
    my = (weights * yy).sum() / total
    mxx = (weights * (xx - mx) ** 2).sum() / total
    myy = (weights * (yy - my) ** 2).sum() / total
    mxy = (weights * (xx - mx) * (yy - my)).sum() / total
    trace = mxx + myy
    det = mxx * myy - mxy * mxy
    disc = max(trace * trace - 4 * det, 0.0)
    lam1 = (trace + np.sqrt(disc)) / 2.0
    lam2 = (trace - np.sqrt(disc)) / 2.0
    if lam1 <= 0:
        return 0.0
    return float(np.sqrt(1.0 - lam2 / lam1))


def mean_star_eccentricity(image, stars, radius=8):
    vals = []
    for s in stars:
        x = getattr(s, "x", None)
        y = getattr(s, "y", None)
        if x is None:
            try:
                x, y = s[0], s[1]
            except Exception:
                continue
        e = measure_eccentricity(image, (float(x), float(y)), radius=radius)
        if np.isfinite(e):
            vals.append(e)
    if not vals:
        return float("nan")
    return float(np.median(vals))