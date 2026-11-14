"""Measure a 50-frame NGC7293 master: star-peak proxy + PSF + star count.

Protocol matched to the 2026-11-13 daily note (translation max 12,628 on the
50-frame fused mean).  Reports per master:
  - max / p99.99 / median (raw ADU, channel-max across R/G/B)
  - star count (detect_stars on green superpixels, the same detector the
    registration ladder uses)
  - FWHM (quality.measure_image_fwhm on the green superpixels)

Run:  PYTHONPATH=src py -3.13 scripts/measure_f50_master_20261113.py M1.fits M2.fits ...
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def measure(path: Path) -> dict:
    from astrostack.cfa import grbg_green_superpixels
    from astrostack.quality import measure_image_fwhm
    from astrostack.registration.star_alignment import detect_stars
    from astrostack.fits_io import open_fits

    with open_fits(path) as hdu:
        data = np.asarray(hdu[0].data, dtype=np.float64)  # (3, H, W)
    if data.ndim != 3:
        raise SystemExit(f"{path.name}: expected (3,H,W), got {data.shape}")

    finite = np.isfinite(data)
    ch_max = np.nanmax(np.where(finite, data, -np.inf), axis=(1, 2))
    p9999 = float(np.nanpercentile(data[:, finite[0]], 99.99))
    median = float(np.nanmedian(data))

    # Green superpixels of the raw mosaic?  The master is already (3,H,W)
    # RGB, so use the green channel directly at full res for stars/FWHM.
    green = data[1]
    stars = detect_stars(green, max_stars=200)
    try:
        fwhm_val = float(measure_image_fwhm(green).fwhm_pixels)
    except (TypeError, ValueError, AttributeError):
        fwhm_val = float("nan")

    return {
        "name": path.name,
        "max_rgb": tuple(round(float(v), 1) for v in ch_max),
        "p99.99": round(p9999, 1),
        "median": round(median, 1),
        "stars_top200": len(stars),
        "fwhm_px": round(fwhm_val, 3) if np.isfinite(fwhm_val) else None,
    }


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        raise SystemExit(__doc__)
    rows = [measure(p) for p in paths]
    keys = ["max_rgb", "p99.99", "median", "stars_top200", "fwhm_px"]
    print(f"{'master':<44} " + " ".join(f"{k:>18}" for k in keys))
    for r in rows:
        print(f"{r['name']:<44} "
              + " ".join(f"{str(r[k]):>18}" for k in keys))


if __name__ == "__main__":
    main()
