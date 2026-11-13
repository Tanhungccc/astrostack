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
    x0, x1 = max(0, int(round(x)) - half), min(w, int(round(x)) + half + 1)
    y0, y1 = max(0, int(round(y)) - half), min(h, int(round(y)) + half + 1)
    patch = np.asarray(img[y0:y1, x0:x1], dtype=np.float64)
    if patch.size < 16:
        return 0.0
    finite_mask = np.isfinite(patch)
    if finite_mask.sum() < 16:
        # All/mostly NaN: no width estimate, not a silent NaN (digest 48 A9).
        return 0.0
    # Background-subtracted intensity-weighted second-moment FWHM
    # (Gaussian-equivalent: 2*sqrt(2*ln(2))*sigma).  Replaces the old
    # 2.355*std(entire patch incl. background), which measured background
    # spread, not star profile width, and was wrong for Moffat PSFs
    # (vault: công thức 2.355·std sai cho Moffat).  A full Moffat fit is
    # heavier; this moment estimator is robust and profile-agnostic as a
    # width measure for tilt-gradient fitting.
    finite_vals = patch[finite_mask]
    bg = float(np.median(finite_vals))
    resid = np.where(finite_mask, patch - bg, 0.0)
    weights = np.where(resid > 0.0, resid, 0.0)
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        return 0.0
    yy, xx = np.indices(patch.shape, dtype=np.float64)
    cx = float((weights * xx).sum() / total)
    cy = float((weights * yy).sum() / total)
    var_x = float((weights * (xx - cx) ** 2).sum() / total)
    var_y = float((weights * (yy - cy) ** 2).sum() / total)
    sigma = float(np.sqrt(max(0.0, (var_x + var_y) / 2.0)))
    if not np.isfinite(sigma) or sigma <= 0.0:
        return 0.0
    fwhm = 2.354820045 * sigma
    # Sanity bounds: reject degenerate/background-only blobs.
    if not (0.5 <= fwhm <= float(size * 2)):
        return 0.0
    return float(fwhm)


__all__ = ["detect_tilt"]
