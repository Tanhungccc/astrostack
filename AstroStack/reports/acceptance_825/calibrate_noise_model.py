"""Photon-transfer calibration for opt_wmean from 30 sky patches.

Fit var = g*mean + c (ADU^2 vs ADU) across patches with different sky
levels.  g = gain (ADU/e-), c = read-noise^2 - g*bias.  Reports gain and
read-noise estimate for --opt-gain/--opt-bias/--opt-read-noise.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

SRC = Path(r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007\NGC 7293_sub")
FRAMES = sorted(SRC.glob("*.fit"))[:30]
PATCHES = [
    (120, 3000, 240, 3120), (180, 900, 300, 1020),
    (520, 3200, 640, 3320), (1600, 300, 1720, 420),
    (2000, 3200, 2120, 3320), (1200, 100, 1320, 220),
]


def main() -> int:
    stack = {p: [] for p in PATCHES}
    for p in FRAMES:
        with fits.open(p, memmap=False) as h:
            d = h[0].data.astype(np.float32)
        if d.ndim == 3:
            d = d[0]
        for key in PATCHES:
            y0, x0, y1, x1 = key
            stack[key].append(d[y0:y1, x0:x1].ravel())

    all_m, all_v = [], []
    for key, vals in stack.items():
        arr = np.stack(vals)          # (N, patch_px)
        m = arr.mean(axis=0)
        v = arr.var(axis=0)
        finite = np.isfinite(m) & np.isfinite(v)
        all_m.append(m[finite]); all_v.append(v[finite])
    all_m = np.concatenate(all_m)
    all_v = np.concatenate(all_v)
    lo, hi = np.percentile(all_m, [10, 90])
    sel = (all_m >= lo) & (all_m <= hi)
    A = np.vstack([all_m[sel], np.ones(int(sel.sum()))]).T
    g, c = np.linalg.lstsq(A, all_v[sel], rcond=None)[0]
    print(f"pixels used: {int(sel.sum())}")
    print(f"mean range: {all_m[sel].min():.1f} .. {all_m[sel].max():.1f} ADU")
    print(f"gain g = {g:.4f} ADU/e-")
    print(f"intercept c = {c:.2f} ADU^2")
    rn = float(np.sqrt(max(c, 0.0)))
    print(f"read-noise estimate = {rn:.2f} ADU")
    # bias: solve c = rn^2 - g*bias -> bias = (rn^2 - c)/g
    bias = (rn ** 2 - c) / g if abs(g) > 1e-9 else 0.0
    print(f"implied bias = {bias:.1f} ADU")
    print("recommended: --opt-gain %.4f --opt-bias %.1f --opt-read-noise %.2f"
          % (g, bias, rn))
    return 0


if __name__ == "__main__":
    sys.exit(main())
