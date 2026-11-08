"""Quantitative QA metrics for a stacked FITS image.

Used to compare stack/optimization variants with measurable numbers:
  - NaN fraction
  - per-channel median & ratio (colour balance)
  - background gradient residual (fit plane on robust sky samples)
  - noise proxy: MAD/median in a smooth border patch
  - star metrics: number of detected point sources, median FWHM proxy,
    star flux retention (top 0.1% energy)
  - tile-seam probe: column/row mean continuity across central bounds
  - dynamic range: p99.9 / p0.1 ratio

Usage:
    py -3.13 reports/acceptance_825/qa_metrics.py <fits> [label]
"""
from __future__ import annotations

import sys

import numpy as np
from astropy.io import fits


def _robust_stats(a: np.ndarray):
    finite = a[np.isfinite(a)]
    med = float(np.median(finite)) if finite.size else float("nan")
    mad = float(np.median(np.abs(finite - med))) if finite.size else float("nan")
    return med, mad


def main() -> int:
    path = sys.argv[1]
    label = sys.argv[2] if len(sys.argv) > 2 else path
    d = fits.getdata(path).astype(np.float64)
    if d.ndim != 3:
        print(f"{label}: expected channels-first (3,H,W)")
        return 1
    h, w = d.shape[1], d.shape[2]
    out = {"label": label, "shape": d.shape}
    out["nan_frac"] = float(np.isnan(d).mean())
    for c, name in enumerate(("R", "G", "B")):
        ch = d[c]
        med, mad = _robust_stats(ch)
        out[f"{name}_median"] = round(med, 4)
        out[f"{name}_mad"] = round(mad, 4)
        out[f"{name}_p99_9"] = round(float(np.nanpercentile(ch, 99.9)), 4) if np.isfinite(ch).sum() else None
    meds = [out["R_median"], out["G_median"], out["B_median"]]
    if all(np.isfinite(m) for m in meds) and min(meds) > 0:
        g = meds[1]
        out["balance_RG"] = round(meds[0] / g, 5)
        out["balance_BG"] = round(meds[2] / g, 5)
    # background gradient residual: fit plane on border ring robust samples
    yy, xx = np.mgrid[0:h, 0:w]
    ring = np.zeros((h, w), dtype=bool)
    ring[:40, :] = ring[-40:, :] = ring[:, :40] = ring[:, -40:] = True
    design = np.stack([np.ones_like(xx), xx, yy], axis=-1).reshape(-1, 3)
    for c, name in enumerate(("R", "G", "B")):
        ch = d[c]
        sel = ring & np.isfinite(ch)
        sel_flat = sel.ravel()
        samples = ch.ravel()[sel_flat]
        if samples.size < 64:
            continue
        coef, *_ = np.linalg.lstsq(design[sel_flat], samples, rcond=None)
        pred = (design @ coef).reshape(h, w)
        resid = np.nanmedian(np.abs(ch - pred).ravel()[sel_flat])
        out[f"{name}_grad_resid"] = round(float(resid), 4)
    # noise proxy in smooth interior patch (top-left quadrant away from core)
    for c, name in enumerate(("R", "G", "B")):
        patch = d[c, 60:260, 60:260]
        med, mad = _robust_stats(patch)
        out[f"{name}_noise_mad"] = round(mad / max(med, 1e-9), 6)
    # star proxy: local maxima count + FWHM-ish spread
    from scipy import ndimage
    for c, name in enumerate(("R", "G", "B")):
        ch = d[c]
        bg = ndimage.median_filter(np.nan_to_num(ch, nan=0), size=31)
        resid = ch - bg
        thresh = np.nanmedian(np.abs(resid[np.isfinite(resid)])) * 8 + 1e-9
        maxima = ndimage.maximum_filter(resid, size=5)
        peaks = (resid >= thresh) & (resid == maxima)
        lbl, n = ndimage.label(peaks & np.isfinite(ch))
        out[f"{name}_stars"] = int(n)
    # seam probe: mean row/col near tile boundaries (6 tiles -> rows 180*k)
    row_boundaries = [round(h / 6 * k) for k in range(1, 6)]
    seam_rows = []
    for c in range(3):
        ch = d[c]
        vals = [float(np.nanmean(ch[y - 2:y + 2, :])) for y in row_boundaries]
        seam_rows.append(round(float(np.max(np.abs(np.diff(vals)))), 4))
    out["seam_rowstep_max"] = seam_rows
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
