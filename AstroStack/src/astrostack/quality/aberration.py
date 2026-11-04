"""Aberration detection for AstroStack: detect optical aberrations via star shapes."""
from __future__ import annotations

import numpy as np
from astrostack.quality.star_detection import detect_and_refine_stars


def detect_aberration(image: np.ndarray, min_stars: int = 20) -> dict:
    """Detect optical aberrations (coma, astigmatism) via star eccentricity map.

    Returns dict with mean_eccentricity, max_eccentricity, coma_score,
    astigmatism_score, aberrated (bool).
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:
        img = img.mean(axis=2) if img.shape[2] == 3 else img[..., 0]
    h, w = img.shape
    stars = detect_and_refine_stars(img)
    if len(stars) < min_stars:
        return {"mean_eccentricity": 0.0, "max_eccentricity": 0.0,
                "coma_score": 0.0, "astigmatism_score": 0.0,
                "aberrated": False, "n_stars": len(stars)}
    eccs = []
    for s in stars:
        e = _star_eccentricity(img, s.x, s.y)
        eccs.append(e)
    eccs = np.array(eccs)
    # coma: eccentricity increases with distance from center (radial)
    cx, cy = w / 2, h / 2
    rads = np.array([np.hypot(s.x - cx, s.y - cy) for s in stars])
    if rads.std() > 0:
        coma_corr = np.corrcoef(rads, eccs)[0, 1]
    else:
        coma_corr = 0.0
    astig = float(eccs.std())
    mean_e = float(eccs.mean())
    max_e = float(eccs.max())
    aberrated = bool(mean_e > 0.3 or abs(coma_corr) > 0.5 or astig > 0.15)
    return {"mean_eccentricity": mean_e, "max_eccentricity": max_e,
            "coma_score": float(abs(coma_corr)), "astigmatism_score": astig,
            "aberrated": aberrated, "n_stars": len(stars)}


def _star_eccentricity(img, x, y, size=11):
    h, w = img.shape
    half = size // 2
    x0, x1 = max(0, int(x) - half), min(w, int(x) + half + 1)
    y0, y1 = max(0, int(y) - half), min(h, int(y) + half + 1)
    patch = img[y0:y1, x0:x1]
    if patch.size == 0 or patch.std() == 0:
        return 0.0
    # eccentricity via second moments
    yy, xx = np.mgrid[:patch.shape[0], :patch.shape[1]]
    weights = patch - patch.min()
    wsum = weights.sum() + 1e-12
    mx = (xx * weights).sum() / wsum
    my = (yy * weights).sum() / wsum
    mxx = ((xx - mx) ** 2 * weights).sum() / wsum
    myy = ((yy - my) ** 2 * weights).sum() / wsum
    mxy = ((xx - mx) * (yy - my) * weights).sum() / wsum
    # eigenvalues of covariance
    trace = mxx + myy
    det = mxx * myy - mxy * mxy
    disc = np.sqrt(max(trace * trace / 4 - det, 0))
    lam1 = trace / 2 + disc
    lam2 = trace / 2 - disc
    if lam1 <= 0:
        return 0.0
    e = np.sqrt(1 - lam2 / lam1)
    return float(e)


__all__ = ["detect_aberration"]
