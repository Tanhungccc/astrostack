"""Photometric Color Calibration (PCC) using a local/offline catalog.

.. deprecated:: 2026-11-15
    LEGACY path (plan "Kế hoạch PCC, WCS và plate solving" §P1 decision):
    the production flows are ``photometric_calib.photometric_color_calibration``
    (CLI ``color-calibrate`` / ``spcc``, GUI) which share the gate contract
    (``PCCGateConfig``), provenance (``PCCProvenance``) and the shared
    aperture-photometry core.  This triangle-solver variant has no caller
    outside ``celestial.__init__`` exports; it is kept as an independent
    module for reference/parity experiments and is NOT hardened against the
    new gates (doctrine 26 §7: one-algorithm-one-implementation).  Do not
    wire it into auto-calibration flows.

Mirrors Siril's PCC: plate-solve the image, match detected stars to
catalog stars, and derive a per-channel gain so the measured star colours
match the catalog (B-V) colours.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from astrostack.quality.star_detection import detect_stars_log


@dataclass
class PCCResult:
    rgb: np.ndarray
    gains: tuple[float, float, float]
    n_matched: int
    solved: bool


def _detect_stars_rgb(rgb: np.ndarray, max_stars: int = 200):
    lum = rgb[..., 1] if rgb.ndim == 3 else rgb
    stars = detect_stars_log(lum, sigma=2.0)
    # detect_stars_log returns list of (x,y,brightness,...)? Check.
    return stars


def photometric_color_calibrate(
    rgb: np.ndarray,
    catalog_ra_dec: np.ndarray,
    catalog_color: Optional[np.ndarray] = None,
    focal_length_mm: float = 160.0,
    pixel_size_um: float = 2.9,
) -> PCCResult:
    """Calibrate RGB colours against a local catalog.

    catalog_ra_dec: (N,2) array of (ra_deg, dec_deg).
    catalog_color:  (N,) array of B-V (or any colour index); if None,
        falls back to star white balance (neutral average).
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image (H, W, 3)")

    # Detect stars (up-front: every path below needs them)
    stars = _detect_stars_rgb(rgb, max_stars=200)
    if not stars or len(stars) < 5:
        # fallback: neutral star WB
        from astrostack.color_calib import star_white_balance, neutralize_background
        neu, _ = neutralize_background(rgb)
        cal, gains, _ = star_white_balance(neu)
        return PCCResult(rgb=cal, gains=gains, n_matched=0, solved=False)

    # Match catalog entries back onto the image.  The local triangle solver
    # returns a WCS plus the matched star pairs; only those inlier pairs
    # carry a real (catalog colour <-> measured flux) correspondence.
    try:
        from astrostack.celestial.plate_solving import solve_plate
        img_gray = rgb[..., 1]
        sol = solve_plate(img_gray, catalog_ra_dec)
        solved = True
        wcs = sol.wcs if sol is not None else None
        # solve_plate matches detected stars to catalog entries internally;
        # recover the pairing via pixel proximity (<= 2 px) between detected
        # stars and WCS-projected catalog positions.
        pairs: list[tuple[int, int]] = []
        if wcs is not None and getattr(sol, "matches", None):
            cat_xy = np.asarray(
                wcs.all_world2pix(
                    np.asarray(catalog_ra_dec)[:, 0],
                    np.asarray(catalog_ra_dec)[:, 1],
                    0,
                )
            ).T
            det_xy = np.asarray([[s.x, s.y] for s in stars])
            for ci, j in sol.matches:
                if 0 <= j < len(det_xy) and 0 <= ci < len(cat_xy):
                    if np.hypot(*(det_xy[j] - cat_xy[ci])) <= 2.0:
                        pairs.append((j, ci))
    except Exception:
        sol, wcs, pairs = None, None, []
        solved = False

    # Need catalog colours AND a solved pairing; otherwise white balance.
    if catalog_color is None or not solved or len(pairs) < 5:
        from astrostack.color_calib import star_white_balance, neutralize_background
        neu, _ = neutralize_background(rgb)
        cal, gains, n = star_white_balance(neu)
        return PCCResult(rgb=cal, gains=gains, n_matched=len(pairs), solved=solved)

    # Per-star measured R/G and B/G (aperture photometry on the raw stack,
    # before any white-balancing) regressed against catalog B-V through the
    # shared photometric fitter: R/G = a_r + b_r*(B-V), B/G = a_b + b_b*(B-V).
    from astrostack.color_calib import neutralize_background
    from astrostack.photometry import PhotometryParams, measure_star_photometry
    from astrostack.photometric_calib import GaiaStar, StarMatch, fit_photometric_model

    neu, _ = neutralize_background(rgb)
    catalog_color = np.asarray(catalog_color, dtype=float)
    params = PhotometryParams()  # legacy geometry r_ap=6, r_in=6, r_out=12
    # Measure all matched detections in one call (enables crowding flags).
    det_indices = [det_idx for det_idx, _ in pairs]
    det_coords = [(stars[i].x, stars[i].y) for i in det_indices]
    measurements = measure_star_photometry(rgb, det_coords, params=params)
    matches: list[StarMatch] = []
    for (det_idx, cat_idx), m in zip(pairs, measurements):
        if not m.usable:
            continue
        if any((not np.isfinite(f)) or f <= 0.0 for f in m.flux):
            continue
        flux = tuple(float(f) for f in m.flux)
        bv = float(catalog_color[cat_idx]) if cat_idx < len(catalog_color) else 0.0
        matches.append(
            StarMatch(
                x=m.x,
                y=m.y,
                gaia=GaiaStar(
                    source_id=cat_idx,
                    ra_deg=float(catalog_ra_dec[cat_idx][0]),
                    dec_deg=float(catalog_ra_dec[cat_idx][1]),
                    g_mag=0.0,
                    bp_rp=bv,
                ),
                measured_flux=flux,  # type: ignore[arg-type]
            )
        )
    if len(matches) < 5:
        from astrostack.color_calib import star_white_balance
        cal, gains, n = star_white_balance(neu)
        return PCCResult(rgb=cal, gains=gains, n_matched=len(matches), solved=solved)

    gains, _offsets, _n_out, _r2 = fit_photometric_model(matches)
    out = neu.astype(np.float32, copy=True)
    for c, g in enumerate(gains):
        out[..., c] *= float(g)
    return PCCResult(rgb=out, gains=tuple(float(g) for g in gains), n_matched=len(matches), solved=solved)