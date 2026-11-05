"""Step 0+1 display v5: the user-given recipe, CPU + CuPy parity.

  1. safe subtraction: img_sub = img_raw - poly_bg_model (NO zero-clip)
  2. black point: vmin = median(img_sub) - 1*MAD(img_sub)
  3. white point: vmax = max(img_sub) (robustified: if a single cosmic/hot
     outlier dominates, 99.99 percentile is used instead)
  4. normalize to [0,1], clip, arcsinh stretch with a in {10,50,300}

Metrics (span-normalised, so comparable across stretches):
  - ring_contrast_span = ring_contrast_adu / (vmax - vmin)
  - star_flux_ratio = aperture star flux vs v2 reference (display units)
  - visible_stars at 0.5 threshold (19 reference positions)
GPU check: same pipeline executed with CuPy on the full frame and compared
exactly to the CPU result.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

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


def poly_residual(d):
    gh, gw, order = 10, 14, 3
    h, w = d.shape
    ys = np.linspace(0, h, gh + 1).astype(int)
    xs = np.linspace(0, w, gw + 1).astype(int)
    cells, cxa, cya, wta = [], [], [], []
    for i in range(gh):
        y0, y1 = ys[i], ys[i + 1]
        cy = 0.5 * (y0 + y1)
        for j in range(gw):
            x0, x1 = xs[j], xs[j + 1]
            cx = 0.5 * (x0 + x1)
            bg, wt = _cell_background(d[y0:y1, x0:x1], 2.5)
            if bg is None:
                continue
            cells.append(bg); cxa.append(cx); cya.append(cy); wta.append(wt)
    ev = _fit_surface(cells, cxa, cya, wta, order=order)
    yy, xx = np.mgrid[0:h, 0:w]
    return d - ev(xx, yy).astype(np.float32)


def stretch_v5(a, k):
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med))) * 1.4826
    vmin = med - 1.0 * mad
    vmax = float(np.max(a[np.isfinite(a)]))
    # robustify against a single cosmic ray: if the top 0.01% percentile is
    # far below max, that max is an isolated spike -> use p99.99 instead
    p9999 = float(np.percentile(a, 99.99))
    if p9999 < vmax * 0.75:
        vmax = p9999
    x = np.clip((a - vmin) / (vmax - vmin), 0.0, 1.0)
    return np.arcsinh(k * x) / np.arcsinh(k), vmin, vmax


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
    return tot


def ring_contrast(a):
    yy, xx = np.mgrid[0: a.shape[0], 0: a.shape[1]]
    r2 = (yy - CY) ** 2 + (xx - CX) ** 2
    ring = a[(r2 >= 55 ** 2) & (r2 < 85 ** 2)]
    ann = a[(r2 >= 150 ** 2) & (r2 < 250 ** 2)]
    return float(np.median(ring) - np.median(ann))


def main() -> int:
    d = fits.getdata(FRAME, memmap=False).astype(np.float32)
    a = poly_residual(d)

    lo2, hi2 = np.percentile(d, [0.5, 99.9])
    v2 = np.arcsinh(4.0 * np.clip((d - lo2) / (hi2 - lo2), 0, 1)) / np.arcsinh(4.0)
    ref_flux = aperture_flux(v2, STARS)

    print(f"{'variant':<14}{'vmin':>9}{'vmax':>10}{'ring_span':>10}"
          f"{'star_ratio':>11}{'visible':>8}")
    saved = {}
    for k in (10, 50, 300):
        img, vmin, vmax = stretch_v5(a, k)
        span = vmax - vmin
        rc = ring_contrast(a) / span
        sf = aperture_flux(img, STARS)
        vis = sum(1 for cy, cx in STARS
                  if img[cy - 2: cy + 3, cx - 2: cx + 3].max() > 0.5)
        print(f"v5_a{k:<8}{vmin:>9.2f}{vmax:>10.1f}{rc:>10.5f}"
              f"{sf / ref_flux:>11.3f}{vis:>8}")
        Image.fromarray((img * 255).astype(np.uint8)).save(
            f"reports/acceptance_825/stepcheck_frame_raw_v5_a{k}_full.png")
        cy, cx = CY, CX
        Image.fromarray((img[cy - 450: cy + 450, cx - 450: cx + 450] * 255)
                        .astype(np.uint8)).save(
            f"reports/acceptance_825/stepcheck_frame_raw_v5_a{k}_ring.png")
        saved[k] = img

    # GPU parity for one stretch factor
    try:
        import cupy as cp
        g = cp.asarray(a)
        med = float(cp.median(g))
        mad = float(cp.median(cp.abs(g - med))) * 1.4826
        vmin_g = med - mad
        vmax_g = float(cp.max(g))
        p9999 = float(cp.percentile(g, 99.99))
        if p9999 < vmax_g * 0.75:
            vmax_g = p9999
        x = cp.clip((g - vmin_g) / (vmax_g - vmin_g), 0, 1)
        img_g = cp.arcsinh(50.0 * x) / cp.arcsinh(50.0)
        img_c = saved[50]
        diff = float(cp.abs(img_g - cp.asarray(img_c)).max())
        print(f"GPU parity (a=50): vmin diff={abs(vmin_g - (np.median(a) - np.median(np.abs(a - np.median(a))) * 1.4826)):.6f} "
              f"img max|diff|={diff:.2e}")
    except Exception as e:
        print("GPU check skipped:", type(e).__name__, e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
