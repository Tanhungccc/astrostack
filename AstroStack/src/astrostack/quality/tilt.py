"""Tilt detection for AstroStack: detect sensor tilt via FWHM gradient."""
from __future__ import annotations

import numpy as np
from astrostack.quality.star_detection import detect_and_refine_stars


def detect_tilt(image: np.ndarray, min_stars: int = 20) -> dict:
    """Detect sensor tilt by fitting a plane to per-star FWHM across the field.

    Returns dict with tilt_angle_deg, gradient, r_squared, n_stars.
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:
        img = img.mean(axis=2) if img.shape[2] == 3 else img[..., 0]
    h, w = img.shape
    stars = detect_and_refine_stars(img)
    if len(stars) < min_stars:
        return {"tilt_angle_deg": 0.0, "gradient": (0.0, 0.0),
                "r_squared": 0.0, "n_stars": len(stars), "tilted": False}
    xs = np.array([s.x for s in stars], dtype=float)
    ys = np.array([s.y for s in stars], dtype=float)
    # FWHM proxy: use star intensity spread or a fixed; here use radial profile
    # We'll approximate FWHM from star brightness peak width using local std
    fwhms = np.array([_estimate_fwhm(img, s.x, s.y) for s in stars], dtype=float)
    # fit plane: fwhm = a*x + b*y + c
    A = np.column_stack([xs, ys, np.ones_like(xs)])
    coef, *_ = np.linalg.lstsq(A, fwhms, rcond=None)
    pred = A @ coef
    ss_res = np.sum((fwhms - pred) ** 2)
    ss_tot = np.sum((fwhms - fwhms.mean()) ** 2) + 1e-12
    r2 = 1 - ss_res / ss_tot
    grad = (float(coef[0]), float(coef[1]))
    tilt_angle = float(np.degrees(np.arctan2(np.hypot(*grad), 1.0)))
    tilted = bool(r2 > 0.3 and np.hypot(*grad) > 0.05)
    return {"tilt_angle_deg": tilt_angle, "gradient": grad,
            "r_squared": float(r2), "n_stars": len(stars), "tilted": tilted}


def _estimate_fwhm(img, x, y, size=11):
    h, w = img.shape
    half = size // 2
    x0, x1 = max(0, int(x) - half), min(w, int(x) + half + 1)
    y0, y1 = max(0, int(y) - half), min(h, int(y) + half + 1)
    patch = img[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    # NaN-guard: one NaN in the patch would otherwise propagate through std
    # into the plane fit and report a silent NaN tilt (digest 48 A9).  Card
    # 45 replaces this whole estimator (edge-clip + HFR) — keep the guard
    # there too.  Border-truncated patches naturally read a smaller std;
    # that bias is the card-45 replacement's job, not a silent NaN.
    finite = patch[np.isfinite(patch)]
    if finite.size < 4:
        return 0.0
    # FWHM approx: 2.355 * sigma of gaussian fit via std (finite-masked)
    return float(np.std(finite) * 2.355)


__all__ = ["detect_tilt"]
