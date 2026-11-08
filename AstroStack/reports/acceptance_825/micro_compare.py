"""Micro comparison: per-patch pair metrics (Siril vs AstroStack).

Samples a grid of small patches from the central field of two stack outputs,
subtracts the per-patch median (renders the additive pedestal irrelevant),
aligns by best integer shift (±max_shift), and reports per-patch Pearson
correlation + bright-tail flux ratio.  Intended for the "compare pair by
pair, small patches" workflow instead of whole-frame pixel correlation.

Usage:
    py -3.13 reports/acceptance_825/micro_compare.py \
        <siril.fits> <astrostack.fits> \
        [--patch 512] [--grid 5] [--max-shift 16] [--top-frac 0.001]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
from astropy.io import fits


def best_shift_corr(x: np.ndarray, y: np.ndarray, max_shift: int) -> tuple[float, tuple[int, int]]:
    fx = np.fft.fft2(x)
    fy = np.fft.fft2(y)
    cc = np.fft.ifft2(fx * np.conj(fy)).real
    h, w = cc.shape
    cy, cx = np.unravel_index(int(np.argmax(cc)), cc.shape)
    dy = (cy - h // 2) % h - h // 2
    dx = (cx - w // 2) % w - w // 2
    if abs(dy) > max_shift:
        dy = 0
    if abs(dx) > max_shift:
        dx = 0
    ys = np.roll(np.roll(y, dy, axis=0), dx, axis=1)
    mask = np.isfinite(x) & np.isfinite(ys)
    if mask.sum() < 64:
        return float("nan"), (dy, dx)
    return float(np.corrcoef(x[mask], ys[mask])[0, 1]), (dy, dx)


def patch_metrics(a: np.ndarray, b: np.ndarray, max_shift: int, top_frac: float):
    am = a - np.median(a)
    bm = b - np.median(b)
    corr, shift = best_shift_corr(am, bm, max_shift)
    # bright-tail flux retention proxy: top fraction of positive residual energy
    k = max(1, int(am.size * top_frac))
    fa = np.sort(am.ravel())[-k:].sum()
    fb = np.sort(bm.ravel())[-k:].sum()
    return corr, shift, float(fa / max(fb, 1e-12))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("siril")
    ap.add_argument("astrostack")
    ap.add_argument("--patch", type=int, default=512)
    ap.add_argument("--grid", type=int, default=5)
    ap.add_argument("--max-shift", type=int, default=16)
    ap.add_argument("--top-frac", type=float, default=1e-3)
    args = ap.parse_args()

    a = fits.getdata(args.siril).astype(np.float64)
    b = fits.getdata(args.astrostack).astype(np.float64)
    assert a.shape == b.shape, f"shape mismatch {a.shape} vs {b.shape}"
    h, w = a.shape[1], a.shape[2]
    p, g = args.patch, args.grid
    y0 = (h - p * g) // 2
    x0 = (w - p * g) // 2
    assert y0 >= 0 and x0 >= 0, "patch*grid larger than image"

    print(f"# Micro compare: {g}x{g} patches of {p}x{p} (central), max_shift={args.max_shift}")
    print(f"| ch | patch | corr | shift | A/S flux |")
    print("|---|---|---|---|---|")
    per_ch = {c: [] for c in range(3)}
    for c in range(3):
        for i in range(g):
            for j in range(g):
                pa = a[c, y0 + i * p: y0 + (i + 1) * p, x0 + j * p: x0 + (j + 1) * p]
                pb = b[c, y0 + i * p: y0 + (i + 1) * p, x0 + j * p: x0 + (j + 1) * p]
                corr, shift, flux = patch_metrics(pa, pb, args.max_shift, args.top_frac)
                per_ch[c].append((corr, flux))
                print(f"| {c} | ({i},{j}) | {corr:.4f} | {shift} | {flux:.4f} |")
    print("\n## Summary")
    for c, name in enumerate(("R", "G", "B")):
        corrs = np.array([v[0] for v in per_ch[c]])
        fluxes = np.array([v[1] for v in per_ch[c]])
        finite = np.isfinite(corrs)
        print(
            f"| {name} | median corr {np.median(corrs[finite]):.4f} | "
            f"p25/p75 {np.percentile(corrs[finite],25):.4f}/{np.percentile(corrs[finite],75):.4f} | "
            f"median A/S flux {np.median(fluxes):.4f} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
