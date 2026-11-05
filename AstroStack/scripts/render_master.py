"""Deterministic master renderer for AstroStack stacks (LRGB + stretch).

Kills the guesswork: every render is fully parameterized and reproducible.

Usage:
    py -3.13 scripts/render_master.py <master.fits> <out.png> \
        [--window med|mad] [--mad-mult 30] [--black-mad 1] \
        [--arcsinh 4] [--chroma-sigma 3.0] [--median-pre 2] \
        [--crop CROP] [--save-fits]

Window options:
  --window mad   lo = median - black_mad*MAD, hi = median + mad_mult*MAD
  --window med   lo = p0.1, hi = p99.9 (JPG-style)
The default (mad) is the astrophysical one; the ring sits at +8..30 MAD.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
from astropy.io import fits
from PIL import Image
from scipy import ndimage


def mad_scale(a):
    med = np.median(a)
    return med, float(np.median(np.abs(a - med)) * 1.4826)


def render(master_path, out_path, *, window="mad", mad_mult=30.0, black_mad=1.0,
           arcsinh=4.0, chroma_sigma=3.0, median_pre=2, crop=0,
           subtract_bg=0.0):
    d = fits.getdata(master_path).astype(np.float64)
    if median_pre:
        d = np.stack([ndimage.median_filter(d[c], size=median_pre) for c in range(3)])
    if subtract_bg > 0:
        # remove the slowly-varying sky/LP gradient; the structure layer
        # (ring, stars, faint detail) then owns the full display range —
        # the same trick Siril's -output_norm applies (crush background).
        bg = np.stack(
            [ndimage.gaussian_filter(d[c], sigma=subtract_bg) for c in range(3)]
        )
        d = d - bg

    Y = d.mean(axis=0)
    if chroma_sigma > 0:
        out = np.empty_like(d)
        for c in range(3):
            out[c] = Y + ndimage.gaussian_filter(d[c] - Y, sigma=chroma_sigma)
    else:
        out = d

    if window == "med":
        lo, hi = np.percentile(Y[::4, ::4], [0.1, 99.9])
        if hi <= lo:
            hi = lo + 1.0
    else:
        med, mad = mad_scale(Y[::4, ::4])
        lo = med - black_mad * mad
        hi = med + mad_mult * mad

    x = np.clip((out - lo) / (hi - lo), 0.0, 1.0)
    if arcsinh > 0:
        x = np.arcsinh(arcsinh * x) / np.arcsinh(arcsinh)

    img = (np.nan_to_num(x.transpose(1, 2, 0)) * 255).astype(np.uint8)
    if crop:
        h, w = img.shape[:2]
        img = img[h // 2 - crop: h // 2 + crop, w // 2 - crop: w // 2 + crop]
    Image.fromarray(img).save(out_path)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("master")
    ap.add_argument("out")
    ap.add_argument("--window", default="mad", choices=("mad", "med"))
    ap.add_argument("--mad-mult", type=float, default=30.0)
    ap.add_argument("--black-mad", type=float, default=1.0)
    ap.add_argument("--arcsinh", type=float, default=4.0)
    ap.add_argument("--chroma-sigma", type=float, default=3.0)
    ap.add_argument("--median-pre", type=int, default=2)
    ap.add_argument("--crop", type=int, default=0)
    ap.add_argument("--subtract-bg", type=float, default=0.0,
                    help="gaussian sigma for background subtraction before stretching")
    args = ap.parse_args()
    render(args.master, args.out, window=args.window, mad_mult=args.mad_mult,
           black_mad=args.black_mad, arcsinh=args.arcsinh,
           chroma_sigma=args.chroma_sigma, median_pre=args.median_pre,
           crop=args.crop, subtract_bg=args.subtract_bg)
    print(f"rendered {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
