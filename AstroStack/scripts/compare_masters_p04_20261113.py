"""P0.4: compare two masters on the common finite region (F31 protocol).

Reports median / p99 / max |delta| plus per-star peak ratio and FWHM delta
between the tiled winsorized (golden estimator) and fused kappa masters.

Run:  PYTHONPATH=src py -3.13 scripts/compare_masters_p04_20261113.py A.fits B.fits
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def load(path: Path) -> np.ndarray:
    from astrostack.fits_io import open_fits

    with open_fits(path) as hdu:
        return np.asarray(hdu[0].data, dtype=np.float64)


def main() -> None:
    a_path, b_path = (Path(p) for p in sys.argv[1:3])
    a, b = load(a_path), load(b_path)
    if a.shape != b.shape:
        raise SystemExit(f"shape mismatch: {a.shape} vs {b.shape}")
    common = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a[common] - b[common])
    print(f"A = {a_path.name}\nB = {b_path.name}")
    print(f"common finite: {common.mean() * 100:.2f}% of pixels")
    print(f"|delta| median={np.median(d):.3f}  p99={np.percentile(d, 99):.3f}  "
          f"max={d.max():.1f} ADU")

    # Per-star peak ratio B/A on the brightest reference stars of A.
    from astrostack.registration.star_alignment import detect_stars

    stars = detect_stars(a[1], max_stars=60)
    ratios = []
    for s in stars:
        x, y = int(round(s.x)), int(round(s.y))
        if not (2 < x < a.shape[2] - 2 and 2 < y < a.shape[1] - 2):
            continue
        pa = float(np.nanmax(a[1, y - 2:y + 3, x - 2:x + 3]))
        pb = float(np.nanmax(b[1, y - 2:y + 3, x - 2:x + 3]))
        if pa > 500:
            ratios.append(pb / pa)
    if ratios:
        r = np.array(ratios)
        print(f"per-star peak ratio B/A: n={len(r)} median={np.median(r):.4f} "
              f"p10={np.percentile(r, 10):.4f} p90={np.percentile(r, 90):.4f}")


if __name__ == "__main__":
    sys.exit(main())
