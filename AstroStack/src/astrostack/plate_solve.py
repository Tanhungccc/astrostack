"""Field astrometric solve for AstroStack (no external solver required).

Seestar FITS carry RA/DEC of the pointing but NO full WCS keywords, and
neither astrometry.net nor ASTAP is guaranteed on user machines.  This
module solves a tangent-plane plate from a handful of detected stars vs a
Gaia DR3 catalog patch: coarse rotation search + affine least-squares refine
(no distortion terms).  Precision is ~5-15 px (~13-40 arcsec at 2.66
arcsec/px) — sufficient to screen recovered stars for gross mismatches, not
for arcsec-level photometry.

API
---
``solve_field(detected, gaia_radec, center_radec, plate_scale_degpx,
              tol_px=40.0)`` -> ``{m, score, pairs, theta, cx, cy}`` where
``m`` is the 2x3 affine (px -> px) mapping projected Gaia positions onto the
image.

The projected coordinates of any Gaia source follow from ``project()`` +
the affine *m*.
"""

from __future__ import annotations

import numpy as np

__all__ = ["project", "solve_field"]


def project(ra, dec, ra_c, dec_c, plate_scale_degpx, theta_deg, cx_px, cy_px):
    """Tangent-plane projection centred at (ra_c, dec_c), plate scale, rotation."""
    d2r = np.pi / 180.0
    dra = (np.asarray(ra) - ra_c) * d2r * np.cos(dec_c * d2r)
    ddec = (np.asarray(dec) - dec_c) * d2r
    s = plate_scale_degpx * d2r
    x = dra / s
    y = ddec / s
    th = theta_deg * d2r
    cos, sin = np.cos(th), np.sin(th)
    return cx_px + cos * x - sin * y, cy_px + sin * x + cos * y


def solve_field(
    detected,
    gaia_radec,
    center_radec,
    plate_scale_degpx,
    tol_px: float = 40.0,
    top_n: int = 25,
):
    """Solve affine mapping Gaia -> image from detected star positions.

    ``detected``: list of (y, x, flux); ``gaia_radec``: (N, 2) array of
    (ra, dec) degrees.  Returns a dict with affine matrix ``m`` (2x3),
    median score (px), number of matched pairs and the coarse rotation/centre.
    """
    detected = np.asarray(detected, dtype=np.float64)
    ra_g = np.asarray(gaia_radec[:, 0], dtype=np.float64)
    dec_g = np.asarray(gaia_radec[:, 1], dtype=np.float64)
    top = detected[np.argsort(-detected[:, 2])[:top_n]]
    ra_c, dec_c = center_radec

    # coarse rotation + centre search (anchored near the star cloud centre)
    xmin, xmax = detected[:, 1].min(), detected[:, 1].max()
    ymin, ymax = detected[:, 0].min(), detected[:, 0].max()
    best = None
    for th in range(0, 360, 4):
        for cx0 in np.linspace(xmin, xmax, 7):
            for cy0 in np.linspace(ymin, ymax, 7):
                px, py = project(ra_g, dec_g, ra_c, dec_c, plate_scale_degpx, th, cx0, cy0)
                d = np.hypot(px - top[:, 1][:, None], py - top[:, 0][:, None])
                nn = d.min(axis=0)
                score = float(np.median(np.sort(nn)[: min(8, len(nn))]))
                if best is None or score < best[0]:
                    best = (score, cx0, cy0, th)

    score0, cx0, cy0, th = best
    for dth in (-2, -1, 0, 1, 2):
        for dcx in range(-20, 21, 5):
            for dcy in range(-20, 21, 5):
                px, py = project(ra_g, dec_g, ra_c, dec_c, plate_scale_degpx, th + dth, cx0 + dcx, cy0 + dcy)
                d = np.hypot(px - top[:, 1][:, None], py - top[:, 0][:, None])
                nn = d.min(axis=0)
                score = float(np.median(np.sort(nn)[: min(8, len(nn))]))
                if score < score0:
                    score0, cx0, cy0, th = score, cx0 + dcx, cy0 + dcy, th + dth

    # affine LSQ refine on nearest-neighbour pairs
    px, py = project(ra_g, dec_g, ra_c, dec_c, plate_scale_degpx, th, cx0, cy0)
    pairs = []
    for cy, cx, _f in top:
        d = np.hypot(px - cx, py - cy)
        i = int(np.argmin(d))
        if d[i] < tol_px:
            pairs.append((cx, cy, px[i], py[i]))
    m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    if len(pairs) >= 4:
        A = np.stack(
            [[x, y, 1.0, 0.0, 0.0, 0.0] for x, y, _, _ in pairs]
            + [[0.0, 0.0, 0.0, x, y, 1.0] for x, y, _, _ in pairs]
        )
        b = np.concatenate([[u for _, _, u, _ in pairs], [v for _, _, _, v in pairs]])
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        m = np.array([[coef[0], coef[1], coef[2]], [coef[3], coef[4], coef[5]]])
        px2 = m[0, 0] * px + m[0, 1] * py + m[0, 2]
        py2 = m[1, 0] * px + m[1, 1] * py + m[1, 2]
        d = np.hypot(px2 - top[:, 1][:, None], py2 - top[:, 0][:, None])
        score0 = float(np.median(np.sort(d.min(axis=0))[: min(8, len(top))]))

    return {"m": m, "score": score0, "pairs": len(pairs), "theta": th,
            "cx": cx0, "cy": cy0}
