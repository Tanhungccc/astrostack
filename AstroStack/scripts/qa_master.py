#!/usr/bin/env python
"""Master QA gate — run after every stack (card 56 §8).

Prints: shape/dtype, finite%, per-channel min/max/mean/median, robust sky σ,
5σ star count (G-plane), and writes a display-stretched PNG preview.

Usage:
    py -3.13 scripts/qa_master.py <master.fits> [--preview path]
Exit 0 = sane; exit 1 = suspicious (star count < 50 or non-finite > 0.1%).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import maximum_filter, label


def star_count(d: np.ndarray, thresh_sigma: float = 5.0, box: int = 11):
    if d.ndim == 3 and d.shape[0] == 3:
        d = d[1]  # G plane
    elif d.ndim == 3 and d.shape[-1] == 3:
        d = d[..., 1]
    sky = float(np.median(d))
    mad = float(np.median(np.abs(d - sky)))
    sigma = float(1.4826 * mad)
    peaks = (d == maximum_filter(d, size=box)) & (
        d > sky + thresh_sigma * sigma)
    _lab, n = label(peaks)
    return int(n), sky, sigma


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("master", type=Path)
    ap.add_argument("--preview", type=Path, default=None)
    args = ap.parse_args()

    d = fits.getdata(args.master)
    print(f"file: {args.master}")
    print(f"shape: {d.shape} dtype: {d.dtype}")
    f = np.isfinite(d)
    nf = int((~f).sum())
    print(f"finite: {100*f.mean():.2f}% (non-finite {nf})")

    if d.ndim == 3 and d.shape[0] == 3:
        ch = d.reshape(3, -1)
        for i in range(3):
            print(f"  ch{i}: min {float(ch[i].min()):.1f} max {float(ch[i].max()):.1f} "
                  f"mean {float(ch[i].mean()):.1f} median {float(np.median(ch[i])):.1f}")
        rgb = np.moveaxis(d, 0, -1)
    else:
        print(f"  min {float(d.min()):.1f} max {float(d.max()):.1f} "
              f"mean {float(d.mean()):.1f} median {float(np.median(d)):.1f}")
        rgb = np.stack([d] * 3, axis=-1)

    n, sky, sigma = star_count(d)
    print(f"stars>5σ: {n}, sky={sky:.1f}, σ={sigma:.2f}")

    if args.preview:
        lo, hi = np.percentile(rgb, [1, 99.5])
        img = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)
        img = img ** (1 / 2.2)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.imsave(args.preview, img)
        print(f"preview: {args.preview}")

    return 1 if (nf > 0.001 * d.size or n < 50) else 0


if __name__ == "__main__":
    raise SystemExit(main())
