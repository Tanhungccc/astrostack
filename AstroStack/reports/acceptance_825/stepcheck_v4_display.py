"""Step 0+1 display v4: polynomial background model + MAD/MTF stretch.

Background: reuse our own ABE machinery (auto_optimize._cell_background +
_fit_surface) — robust per-cell darkest-quantile samples with iterative
sigma-clip (rejects stars and the nebula by construction), then a smooth
low-order 2D polynomial surface.  No sliding-median kernel.

Stretch: black point = median - k*MAD of the residual (no lower noise
floor clipping of signal), white point = max(residual) (never clips the
top), then a Siril-style Midtones Transfer Function (MTF) to lift the
midtones where the faint Helix sits while compressing the star peaks —
implemented here as the standard monotone MTF curve y=(m-1)x/((2m-1)x-m).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image
from scipy import ndimage

sys.path.insert(0, "src")
from astrostack.auto_optimize import _cell_background, _fit_surface

FRAME = Path(
    r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007\NGC 7293_sub"
) / "Light_NGC 7293_10.0s_LP_20260724-235042.fit"

CY, CX = 1880, 1089
STARS = [
    (3118, 1282), (2920, 1503), (544, 1645), (2654, 2007), (3572, 1600),
    (1004, 1026), (501, 274), (3657, 1894), (3641, 1510), (3028, 593),
    (3161, 130), (2940, 617), (1162, 650), (1464, 1423), (832, 1067),
    (3329, 543), (3074, 2049), (2662, 1256), (2278, 297),
]


def poly_surface(d, gh=10, gw=14, order=3, sigma=2.5):
    h, w = d.shape
    ys = np.linspace(0, h, gh + 1).astype(int)
    xs = np.linspace(0, w, gw + 1).astype(int)
    cells, cx_all, cy_all, wt_all = [], [], [], []
    for i in range(gh):
        y0, y1 = ys[i], ys[i + 1]
        cy = 0.5 * (y0 + y1)
        for j in range(gw):
            x0, x1 = xs[j], xs[j + 1]
            cx = 0.5 * (x0 + x1)
            bg, wt = _cell_background(d[y0:y1, x0:x1], sigma)
            if bg is None:
                continue
            cells.append(bg); cx_all.append(cx); cy_all.append(cy); wt_all.append(wt)
    ev = _fit_surface(cells, cx_all, cy_all, wt_all, order=order)
    if ev is None:
        raise RuntimeError("surface fit failed")
    yy, xx = np.mgrid[0:h, 0:w]
    return ev(xx, yy).astype(np.float32)


def mtf(x, m):
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = (m - 1.0) * x / ((2.0 * m - 1.0) * x - m)
    return np.clip(y, 0.0, 1.0)


def aperture_flux(a, pts, r=5, bgr=12):
    tot = 0.0
    H, W = a.shape
    for cy, cx in pts:
        y0, y1 = max(0, cy - r), min(H, cy + r + 1)
        x0, x1 = max(0, cx - r), min(W, cx + r + 1)
        patch = a[y0:y1, x0:x1]
        by0, by1 = max(0, cy - bgr), min(H, cy + bgr + 1)
        bx0, bx1 = max(0, cx - bgr), min(W, cx + bgr + 1)
        bgt = float(np.median(a[by0:by1, bx0:bx1]))
        tot += float(patch.sum()) - bgt * patch.size
    return tot, tot / len(pts)


def ring_contrast(a, cy=CY, cx=CX, r1=55, r2=85, a1=150, a2=250):
    yy, xx = np.mgrid[0: a.shape[0], 0: a.shape[1]]
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    ring = a[(r2 >= r1 ** 2) & (r2 < r2 ** 2)]
    ann = a[(r2 >= a1 ** 2) & (r2 < a2 ** 2)]
    return float(np.median(ring) - np.median(ann))


def main() -> int:
    d = fits.getdata(FRAME, memmap=False).astype(np.float32)
    print("fitting polynomial background (grid 10x14, order 3)...", flush=True)
    surf = poly_surface(d)
    resid = d - surf
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med))) * 1.4826
    lo_v4 = med - 3.0 * mad
    # White point: max of a 5x5 median-filtered residual — star cores
    # (FWHM ~2-3 px) survive, isolated cosmic/hot single-pixel spikes are
    # removed, so the display range is not stretched by one outlier pixel.
    hi_v4 = float(np.max(ndimage.median_filter(resid, size=5)))
    print(f"background model: min={surf.min():.1f} max={surf.max():.1f} "
          f"ADU (spread {surf.max()-surf.min():.1f})")
    print(f"residual: median={med:.1f} MAD={mad:.2f} -> anchors lo={lo_v4:.1f} "
          f"hi={hi_v4:.1f}")
    x = np.clip((resid - lo_v4) / (hi_v4 - lo_v4), 0.0, 1.0)
    v4_mtf = mtf(x, 0.35)
    # asinh comparison on same anchors
    v4_asinh = np.arcsinh(4.0 * x) / np.arcsinh(4.0)

    # reference: v2 (full window asinh) for the star/ring baselines
    lo2, hi2 = np.percentile(d, [0.5, 99.9])
    v2 = np.arcsinh(4.0 * np.clip((d - lo2) / (hi2 - lo2), 0, 1)) / np.arcsinh(4.0)

    for name, a in [("v2_full", v2), ("v4_mtf", v4_mtf), ("v4_asinh", v4_asinh)]:
        tot, mean = aperture_flux(a, STARS)
        rc = ring_contrast(a)
        # visible stars: peaks above 0.5 at the reference positions
        vis = sum(1 for cy, cx in STARS
                  if a[cy - 2: cy + 3, cx - 2: cx + 3].max() > 0.5)
        print(f"{name}: star_flux_total={tot:.1f} mean={mean:.3f} "
              f"ring_contrast={rc:.4f} visible_stars={vis}/{len(STARS)}")

    def save(img, path):
        h, w = img.shape
        Image.fromarray((img * 255).astype(np.uint8)).save(path)
        cy, cx = CY, CX
        Image.fromarray((img[cy - 450: cy + 450, cx - 450: cx + 450] * 255)
                        .astype(np.uint8)).save(path.replace(".png", "_ring.png"))

    save(v4_mtf, "reports/acceptance_825/stepcheck_frame_raw_v4_mtf_full.png")
    save(v4_asinh, "reports/acceptance_825/stepcheck_frame_raw_v4_asinh_full.png")
    print("saved v4 full + ring (mtf, asinh)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
