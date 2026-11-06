"""S5 star-recovery cross-check against Gaia DR3 (NGC 7293 field).

Pipeline:
  1. Extract bright point sources from the S4 master G-plane (median-bg
     subtracted, local maxima, centroid via 1st moments).
  2. Query Gaia DR3 around NGC 7293 (RA 337.4086, Dec -20.8388), radius
     0.75 deg, G < 16.5.
  3. Solve a tangent-plane mapping (plate scale 2.66 arcsec/px, free
     rotation + 2-pt offset) by brute-force rotation search over the ~15
     brightest detections vs Gaia, then refine by nearest-neighbour median.
  4. Score every newly recovered star (S5 - S4 significant positive excess
     in at least one plane) against the solved Gaia plate: matched vs
     unmatched (suspect algorithm-spawned), with chromatic flag (per-plane
     amplitude imbalance).

Usage: py -3.13 reports/acceptance_825/s5_gaia_crosscheck.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

AR = REPO / "reports" / "acceptance_825"
RA_C, DEC_C = 337.4086, -20.8388  # NGC 7293 centre
RADIUS_DEG = 0.75
G_LIMIT = 18.0
PLATE_SCALE = 2.66 / 3600.0  # deg per px
MATCH_TOL_PX = 60.0
MAG_LIMIT_MATCH = 15.5


def extract_sources(plane: np.ndarray, bg_size: int = 15, thresh_adu: float = 800.0):
    bg = ndimage.median_filter(plane, size=bg_size, mode="reflect")
    res = plane - bg
    local_max = ndimage.maximum_filter(res, size=11) == res
    sources = []
    yy, xx = np.nonzero(local_max & (res > thresh_adu))
    for y, x in zip(yy, xx):
        y0, y1 = max(0, y - 2), min(plane.shape[0], y + 3)
        x0, x1 = max(0, x - 2), min(plane.shape[1], x + 3)
        w = res[y0:y1, x0:x1].clip(min=0)
        if w.sum() <= 0:
            continue
        cy = float((np.arange(y0, y1)[:, None] * w).sum() / w.sum())
        cx = float((np.arange(x0, x1)[None, :] * w).sum() / w.sum())
        sources.append((cy, cx, float(w.sum())))
    # dedup within 12 px by peak brightness
    sources.sort(key=lambda s: -s[2])
    keep = []
    for s in sources:
        if all(np.hypot(s[0] - k[0], s[1] - k[1]) > 12.0 for k in keep):
            keep.append(s)
    return keep


def query_gaia(g_limit: float = G_LIMIT):
    from astroquery.gaia import Gaia
    Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
    Gaia.ROW_LIMIT = 50000
    job = Gaia.launch_job(
        f"SELECT source_id, ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {RA_C}, {DEC_C}, {RADIUS_DEG})) = 1 "
        f"AND phot_g_mean_mag < {g_limit}"
    )
    t = job.get_results()
    ra = np.asarray(t["ra"], dtype=np.float64)
    dec = np.asarray(t["dec"], dtype=np.float64)
    g = np.asarray(t["phot_g_mean_mag"], dtype=np.float64)
    return ra, dec, g


def project(ra, dec, theta_deg, cx_px, cy_px):
    """Tangent-plane projection centred at (RA_C, DEC_C) + plate scale + rotation."""
    d2r = np.pi / 180.0
    dra = (ra - RA_C) * d2r * np.cos(DEC_C * d2r)
    ddec = (dec - DEC_C) * d2r
    s = PLATE_SCALE * d2r
    x = dra / s
    y = ddec / s
    th = theta_deg * d2r
    cos, sin = np.cos(th), np.sin(th)
    return cx_px + cos * x - sin * y, cy_px + sin * x + cos * y


def main() -> int:
    master_path = Path(sys.argv[1]) if len(sys.argv) > 1 else AR / "w50_S5_plus_recovery.fits"
    baseline_path = Path(sys.argv[2]) if len(sys.argv) > 2 else AR / "w50_S4_optwmean.fits"
    g_limit = float(sys.argv[3]) if len(sys.argv) > 3 else G_LIMIT
    s4 = fits.getdata(baseline_path).astype(np.float32)
    s5 = fits.getdata(master_path).astype(np.float32)
    print("extracting sources from S4 G-plane ...")
    g_sources = extract_sources(s4[1])
    print(f"  {len(g_sources)} sources (top 5 flux={[round(s[2]) for s in g_sources[:5]]})")

    print("querying Gaia DR3 ...")
    ra, dec, g = query_gaia()
    print(f"  {ra.size} Gaia sources (G<{G_LIMIT})")
    bright = g < MAG_LIMIT_MATCH
    ra_b, dec_b, g_b = ra[bright], dec[bright], g[bright]
    print(f"  {ra_b.size} bright (G<{MAG_LIMIT_MATCH}) used for solve")

    top = np.asarray(g_sources[: min(25, len(g_sources))])
    best = None
    # Anchor the tangent point on NGC 7293 itself (ring centre in the master),
    # so only rotation (+ small centre wobble) is solved.
    for th in range(0, 360, 2):
        for cx0 in np.linspace(1850, 1930, 5):
            for cy0 in np.linspace(1050, 1130, 5):
                px, py = project(ra_b, dec_b, th, cx0, cy0)
                d = np.hypot(px - top[:, 1][:, None], py - top[:, 0][:, None])
                nn = d.min(axis=0)
                score = float(np.median(np.sort(nn)[: min(8, len(nn))]))
                if best is None or score < best[0]:
                    best = (score, cx0, cy0, th)
    # fine refinement around the coarse best
    score0, cx0, cy0, th = best
    for dth in (-2, -1, 0, 1, 2):
        for dcx in range(-15, 16, 5):
            for dcy in range(-15, 16, 5):
                px, py = project(ra_b, dec_b, th + dth, cx0 + dcx, cy0 + dcy)
                d = np.hypot(px - top[:, 1][:, None], py - top[:, 0][:, None])
                nn = d.min(axis=0)
                score = float(np.median(np.sort(nn)[: min(8, len(nn))]))
                if score < score0:
                    score0, cx0, cy0, th = score, cx0 + dcx, cy0 + dcy, th + dth
    best = (score0, cx0, cy0, th)

    # Affine LSQ refine on nearest-neighbour pairs (rotation+translation+scale).
    px, py = project(ra_b, dec_b, best[3], best[1], best[2])
    pairs = []
    for cy, cx, _f in top:
        d = np.hypot(px - cx, py - cy)
        i = int(np.argmin(d))
        if d[i] < 40.0:
            pairs.append((cx, cy, px[i], py[i]))
    if len(pairs) >= 4:
        A = np.stack(
            [[x, y, 1.0, 0.0, 0.0, 0.0] for x, y, _, _ in pairs]
            + [[0.0, 0.0, 0.0, x, y, 1.0] for x, y, _, _ in pairs]
        )
        b = np.concatenate([[u for _, _, u, _ in pairs], [v for _, _, _, v in pairs]])
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        m = np.array([[coef[0], coef[1], coef[2]], [coef[3], coef[4], coef[5]]])

        def project_affine(ra, dec, center=(best[1], best[2])):
            px0, py0 = project(ra, dec, best[3], best[1], best[2])
            return m[0, 0] * px0 + m[0, 1] * py0 + m[0, 2], \
                   m[1, 0] * px0 + m[1, 1] * py0 + m[1, 2]

        px, py = project_affine(ra, dec)
        d = np.hypot(px - top[:, 1][:, None], py - top[:, 0][:, None])
        nn = d.min(axis=0)
        score0 = float(np.median(np.sort(nn)[: min(8, len(nn))]))
        print(f"affine refine: score={score0:.1f}px (pairs={len(pairs)})")
    else:
        px, py = project(ra, dec, best[3], best[1], best[2])
    best = (score0, best[1], best[2], best[3])
    print(f"solve: score={best[0]:.1f}px centre=({best[1]:.0f},{best[2]:.0f}) theta={best[3]}")

    cx0, cy0, th = best[1], best[2], best[3]
    px, py = project(ra, dec, th, cx0, cy0)
    # matched bright gaia
    matched_bright = 0
    dists = []
    for s in g_sources:
        d = np.hypot(px - s[1], py - s[0])
        i = int(np.argmin(d))
        if d[i] < MATCH_TOL_PX:
            matched_bright += 1
            dists.append(float(d[i]))
    print(f"matched bright sources: {matched_bright}/{len(g_sources)} "
          f"(median dist {np.median(dists):.1f}px)" if dists else
          f"matched bright sources: {matched_bright}/{len(g_sources)}")

    # newly recovered stars: S5-S4 significant excess in >=1 plane
    diff = s5.astype(np.float64) - s4.astype(np.float64)
    sig = np.median(np.abs(diff - np.median(diff))) * 1.4826 * 6.0
    rec = diff.max(axis=0) > max(sig, 3.0)
    yy, xx = np.nonzero(rec)
    # group into candidate stars (simple grid bucket 15px)
    rec_stars = []
    order = np.argsort(-diff.max(axis=0)[rec])
    for y, x in zip(yy[order], xx[order]):
        if all(np.hypot(y - a[0], x - a[1]) > 15.0 for a in rec_stars):
            rec_stars.append((y, x))
    print(f"newly recovered star candidates: {len(rec_stars)}")

    n_match = 0
    n_unmatch = 0
    chroma = 0
    for y, x in rec_stars:
        d = np.hypot(px - x, py - y)
        ok = bool((d < MATCH_TOL_PX).any())
        # chromatic: per-plane excess imbalance strong
        exc = [float(diff[c, y, x]) for c in range(3)]
        imbal = max(exc) - min(exc) > 150.0
        if ok:
            n_match += 1
        else:
            n_unmatch += 1
            if imbal:
                chroma += 1
        print(f"  star@({y:.0f},{x:.0f}) exc={[round(e) for e in exc]} "
              f"{'MATCH' if ok else 'NO-MATCH'}{' CHROMA' if imbal and not ok else ''}")
    print(f"\nsummary: matched={n_match} unmatched={n_unmatch} (of which chromatic-suspect={chroma})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
