#!/usr/bin/env python3
"""F50 validation metrics — reimplements the historical stepwise_50.py
measurement functions verbatim (ring_snr_approx pinned at CY,CX=1880,1089,
chromatic_blobs, star_count, fwhm_g) plus:

- channel balance R/G, B/G medians
- background MAD (ADU, G plane, interior)
- saturation fraction (>=65000 and ==65535)
- NaN count
- top-25 canary star survival: aperture flux in master G vs debayered raw
  frame-0 G (local-max recentering within +-14 px, aperture r=4, bg r=14 —
  same constants as reports/acceptance_825/canary_survival.py)

Usage: py -3.13 -I f50_metrics.py <master.fits> <frames_dir> [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

CY, CX = 1880, 1089  # historical pinned ring centre (stepwise_50.py)
STAR = (3118, 1282)  # historical bright-star probe


def ring_snr_approx(plane):
    yy, xx = np.mgrid[0: plane.shape[0], 0: plane.shape[1]]
    r2 = (yy - CY) ** 2 + (xx - CX) ** 2
    ring = plane[(r2 >= 55 ** 2) & (r2 < 85 ** 2)]
    ann = plane[(r2 >= 150 ** 2) & (r2 < 250 ** 2)]
    sigma = 1.4826 * np.median(np.abs(ann - np.median(ann)))
    return float((np.median(ring) - np.median(ann)) / max(sigma, 1e-9))


def fwhm_g(plane, cy, cx):
    crop = plane[cy - 20: cy + 21, cx - 20: cx + 21]
    pk = np.unravel_index(np.argmax(crop), crop.shape)
    row = crop[pk[0], :]
    above = np.nonzero(row > row.max() * 0.5)[0]
    return (above.max() - above.min() + 1) if len(above) else 0


def chromatic_blobs(data):
    """Historical method (stepwise_50.py, unchanged): pixels with |R-G|>250 or
    |B-G|>250 away from bright star cores (lum > sky+2500)."""
    r, g, b = data
    rg = np.abs(r - g)
    bg = np.abs(b - g)
    lum = (r + g + b) / 3.0
    sky = float(np.median(lum))
    core = lum > sky + 2500
    blob = ((rg > 250) | (bg > 250)) & ~core
    return int(blob.sum())


def star_count(plane):
    bg = ndimage.median_filter(plane, size=31, mode="reflect")
    res = plane - bg
    sigma = 1.4826 * np.median(np.abs(res - np.median(res)))
    return int((res > 5 * sigma).sum())


def aperture_flux(img, pts, r=4, bgr=14):
    """Same as canary_survival.aperture_flux: recenter each point on the
    nearest local max within +-14 px, subtract local median background."""
    out = []
    H, W = img.shape
    for cy, cx in pts:
        y1 = max(0, cy - 14); y2 = min(H, cy + 15)
        x1 = max(0, cx - 14); x2 = min(W, cx + 15)
        win = img[y1:y2, x1:x2]
        if win.size == 0:
            out.append(0.0); continue
        di, dj = np.unravel_index(np.argmax(win), win.shape)
        cy, cx = y1 + int(di), x1 + int(dj)
        y0, y1 = max(0, cy - r), min(H, cy + r + 1)
        x0, x1 = max(0, cx - r), min(W, cx + r + 1)
        patch = img[y0:y1, x0:x1]
        by0, by1 = max(0, cy - bgr), min(H, cy + bgr + 1)
        bx0, bx1 = max(0, cx - bgr), min(W, cx + bgr + 1)
        bgt = float(np.median(img[by0:by1, bx0:bx1]))
        out.append(float(patch.sum()) - bgt * patch.size)
    return out


def detect_top_stars(plane, n=25):
    """Top-n brightest local maxima (5x5 max filter, interior margin 30px),
    min separation 12 px — canary_survival.detect_canaries pattern minus the
    residual-poly detrending (kept simple per mission fallback spec)."""
    lm = ndimage.maximum_filter(plane, size=5, mode="nearest")
    yy, xx = np.mgrid[0: plane.shape[0], 0: plane.shape[1]]
    interior = (yy > 30) & (yy < plane.shape[0] - 30) & \
               (xx > 30) & (xx < plane.shape[1] - 30)
    cand = (plane == lm) & interior
    ys, xs = np.nonzero(cand)
    peaks = plane[ys, xs]
    order = np.argsort(-peaks)
    kept = []
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        if any((y - ky) ** 2 + (x - kx) ** 2 < 144 for ky, kx in kept):
            continue
        kept.append((y, x))
        if len(kept) >= n:
            break
    return sorted(kept)


def debayer_frame0(frames_dir: Path):
    """Debay frame 0 (GRBG) -> (3,H,W) float32 using the repo's cfa module."""
    files = sorted(frames_dir.glob("*.fit"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    from astrostack.cfa import debayer_any_pattern
    raw = fits.getdata(files[0]).astype(np.float32)
    return debayer_any_pattern(raw, "GRBG")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("master")
    ap.add_argument("frames_dir")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    d = fits.getdata(args.master).astype(np.float32)
    r, g, b = d[0], d[1], d[2]
    med_r, med_g, med_b = (float(np.median(d[c])) for c in range(3))
    interior = g[200:-200, 200:-200]
    mad_g = float(1.4826 * np.median(np.abs(interior - np.median(interior))))

    res = {
        "master": str(args.master),
        "shape": list(d.shape),
        "nan_count": int(np.isnan(d).sum()),
        "med_R": med_r, "med_G": med_g, "med_B": med_b,
        "R_over_G": round(med_r / med_g, 4),
        "B_over_G": round(med_b / med_g, 4),
        "bg_MAD_G_ADU": round(mad_g, 3),
        "ring_snr_pinned": round(ring_snr_approx(g), 3),
        "fwhm_star": int(fwhm_g(g, *STAR)),
        "chroma_blobs": chromatic_blobs(d),
        "stars_5sig": star_count(g),
        "sat_pct_65000": round(float((d >= 65000).sum()) / d.size * 100, 4),
        "sat_pct_65535": round(float((d >= 65535).sum()) / d.size * 100, 4),
    }

    # top-25 canary survival vs debayered raw frame 0
    pts = detect_top_stars(g, 25)
    ref = debayer_frame0(Path(args.frames_dir))  # (H, W, 3) channels-last
    fm = aperture_flux(g, pts)
    fr = aperture_flux(ref[..., 1], pts)
    ratios = []
    for (m, rr) in zip(fm, fr):
        if rr > 0 and m > 0:
            ratios.append(m / rr)
    ratios_arr = np.array(ratios)
    res["canary_top25"] = {
        "n": len(ratios),
        "median_flux_ratio": round(float(np.median(ratios_arr)), 3) if len(ratios) else None,
        "min_flux_ratio": round(float(ratios_arr.min()), 3) if len(ratios) else None,
        "max_flux_ratio": round(float(ratios_arr.max()), 3) if len(ratios) else None,
        "pct_within_0.8_1.2": round(float(((ratios_arr > 0.8) & (ratios_arr < 1.2)).mean() * 100), 1) if len(ratios) else None,
    }

    print(json.dumps(res, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
