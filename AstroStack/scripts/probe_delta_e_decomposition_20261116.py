"""AP-18 diagnosis: is our sky really more coloured, or is the ruler scaling it?

Measures the two masters from the same 20 Helix LP frames:
  * per-channel sky medians and their RATIOS (scale-free)
  * signed a*, b* (systematic hue offset vs tile-to-tile scatter)
  * delta-E recomputed WITHOUT the sRGB inverse-OETF (linear Lab) to test whether
    the gamma step is what inflates ours
  * delta-E from channel ratios only (fully scale-free)
If ours is worse under every ruler, it is a real colour problem and the cure is a
neutralisation step; if only the shipped ruler says so, the metric is the bug.
"""
import json
import math
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, 'src')
from astrostack.qc.beauty_metrics import (  # noqa: E402
    SKY_TILES, _delta_e_from_rgb, _tile_medians, measure_master,
)

M = math.hypot


def lab_from_ratio(r: float, g: float, b: float, *, gamma: bool) -> tuple[float, float]:
    """a*, b* from channel values, with or without the sRGB inverse companding."""
    c = np.array([r, g, b], float)
    c = np.clip(c / max(c.max(), 1e-12), 0, None)
    lin = (((c + 0.055) / 1.055) ** 2.4 if gamma else c)
    m = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = m @ lin
    XN, YN, ZN = 0.95047, 1.0, 1.08883

    def f(t, n):
        v = t / n
        return v ** (1 / 3) if v > 0.008856 else (903.3 * v + 16) / 116
    fx, fy, fz = f(xyz[0], XN), f(xyz[1], YN), f(xyz[2], ZN)
    return 500 * (fx - fy), 200 * (fy - fz)


def rgb_of(path):
    with fits.open(path, memmap=False) as hd:
        data = np.asarray(hd[0].data, dtype=np.float64)
    if data.ndim == 2:
        from astrostack import cfa
        pat = str(hd[0].header.get("BAYERPAT") or "GRBG")
        data = cfa.debayer_any_pattern(data, pat.lower()) if hasattr(cfa, "debayer_any_pattern") else data
    if data.shape[0] == 3:
        return np.moveaxis(data, 0, -1), hd[0].header
    return data, hd[0].header


def analyse(tag, path):
    rgb, hdr = rgb_of(path)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    grid = _tile_medians(lum, SKY_TILES)
    h, w = lum.shape
    ys = np.linspace(0, h, SKY_TILES + 1).astype(int)
    xs = np.linspace(0, w, SKY_TILES + 1).astype(int)
    rows = []
    for i in range(SKY_TILES):
        for j in range(SKY_TILES):
            if not np.isfinite(grid[i, j]):
                continue
            blk = rgb[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            mean = np.nanmean(blk.reshape(-1, 3), axis=0)
            if np.all(np.isfinite(mean)) and np.all(mean > 0):
                rows.append(mean)
    A = np.array(rows)
    dark = A[A[:, 0] + A[:, 1] + A[:, 2] <= np.median(A.sum(1))]  # darkest half by luminance
    ratios = dark / dark[:, 1:2]
    de_shipped = np.median([_delta_e_from_rgb(v) for v in dark])
    de_gamma = np.median([M(*lab_from_ratio(*v, gamma=True)) for v in dark])
    de_linear = np.median([M(*lab_from_ratio(*v, gamma=False)) for v in dark])
    ab = np.array([lab_from_ratio(*v, gamma=True) for v in dark])
    print(f"\n=== {tag}  ({len(dark)} dark sky tiles of {len(A)})")
    print(f"  sky medians        R={np.median(dark[:,0]):12.4f} G={np.median(dark[:,1]):12.4f} B={np.median(dark[:,2]):12.4f}")
    print(f"  channel ratios     R/G={np.median(ratios[:,0]):.5f}  B/G={np.median(ratios[:,2]):.5f}"
          f"   (1.0 = neutral)")
    print(f"  ratio scatter s/dark tiles  R/G={ratios[:,0].std():.5f}  B/G={ratios[:,2].std():.5f}")
    print(f"  signed mean a*,b*  {ab[:,0].mean():+.4f} , {ab[:,1].mean():+.4f}"
          f"   | tile scatter s(a*)={ab[:,0].std():.4f} s(b*)={ab[:,1].std():.4f}")
    print(f"  deltaE shipped     {de_shipped:.4f}   (max-normalised + sRGB OETF)")
    print(f"  deltaE same but WITHOUT gamma  {de_gamma:.4f}")
    print(f"  deltaE LINEAR lab (no OETF)    {de_linear:.4f}")
    return dark, ratios, ab


if __name__ == "__main__":
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    ours = d["metrics"]["astrostack"]["master"]
    siril = d["metrics"]["siril"]["master"]
    analyse("ASTROSTACK", ours)
    analyse("SIRIL", siril)
    print("\n--- sanity: identical input through both rulers")
    neutral = np.array([1200.0, 1200.0, 1200.0])
    off = np.array([1210.0, 1200.0, 1192.0])
    for name, v in (("perfectly neutral", neutral), ("0.8% R high / 0.7% B low", off)):
        print(f"  {name:26s} shipped dE={_delta_e_from_rgb(v):.4f}   "
              f"linear dE={M(*lab_from_ratio(*v, gamma=False)):.4f}")
    scaled = off * 1.5e-5
    print(f"  {'same offsets, tiny ADU':26s} shipped dE={_delta_e_from_rgb(scaled):.4f}"
          f"   (scale invariance check)")
