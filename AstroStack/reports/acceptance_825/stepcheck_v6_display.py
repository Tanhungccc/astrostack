"""Step 0+1 display v6: SP-anchored stretch with highlight protection.

Own formulation (not copied from Siril/GHS, same design goals):
  - no clipping: black = median - 1*MAD, white = max (robustified vs a
    single cosmic ray via p99.99 fallback)
  - a symmetry point SP anchored on the sky histogram (robust mode)
  - faint midtones (SP and below) are lifted with a mild power law
    gamma1 < 1; highlights above SP are compressed with gamma2 > 1
  - highlight protection: above HP the curve blends back toward identity,
    so star flux stays near-linear and is not flattened (the arcsinh
    killer), while the nebula midtones are strongly boosted

Metric comparison against asinh variants on the same frame:
  - star flux retention (aperture, display units, vs v2 reference)
  - ring contrast in span units (structure visible in display)
  - visible reference stars at 0.5 threshold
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


def anchors(a):
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med))) * 1.4826
    vmin = med - 1.0 * mad
    vmax = float(np.max(a[np.isfinite(a)]))
    p9999 = float(np.percentile(a, 99.99))
    if p9999 < vmax * 0.75:
        vmax = p9999
    return vmin, vmax


def sp_anchored(x, sp, g1, g2, hp=0.85):
    """Piecewise power law about SP, blended to identity above HP."""
    x = np.asarray(x, dtype=np.float64)
    sp = max(float(sp), 1e-6)
    y = np.where(
        x <= sp,
        sp * np.power(np.clip(x / sp, 0.0, 1.0), g1),
        sp + (1.0 - sp) * np.power(
            np.clip((x - sp) / (1.0 - sp), 0.0, 1.0), g2),
    )
    # highlight protection: smoothly merge toward identity above hp
    t = np.clip((x - hp) / (1.0 - hp), 0.0, 1.0)
    return (1.0 - t) * y + t * x


def asinh_k(x, k):
    return np.arcsinh(k * x) / np.arcsinh(k)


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
    vmin, vmax = anchors(a)
    x_raw = (a - vmin) / (vmax - vmin)          # unclipped for SP choice
    x = np.clip(x_raw, 0.0, 1.0)

    lo2, hi2 = np.percentile(d, [0.5, 99.9])
    v2 = asinh_k(np.clip((d - lo2) / (hi2 - lo2), 0, 1), 4.0)
    ref_flux = aperture_flux(v2, STARS)

    # symmetry point: robust low tail of the POSITIVE unclipped values
    # (the sky peak in the residual histogram, safe from the negative tail)
    pos = x_raw[x_raw > 0]
    sp = float(np.percentile(pos, 8)) if pos.size else 0.05

    variants = {"asinh_a50": asinh_k(x, 50.0),
                "asinh_a300": asinh_k(x, 300.0),
                "v6_sp": sp_anchored(x, sp, 0.35, 1.8, hp=0.85)}
    print(f"SP (sky mode) = {sp:.4f}; vmin={vmin:.2f} vmax={vmax:.1f}")
    print(f"{'variant':<12}{'star_ratio':>11}{'ring_span':>10}{'visible':>8}")
    for name, img in variants.items():
        sf = aperture_flux(img, STARS)
        rc = ring_contrast(a) / (vmax - vmin)
        # local "lift" of midtone signal: contrast gain at the ring level
        vis = sum(1 for cy, cx in STARS
                  if img[cy - 2: cy + 3, cx - 2: cx + 3].max() > 0.5)
        print(f"{name:<12}{sf / ref_flux:>11.3f}{rc:>10.5f}{vis:>8}")
        Image.fromarray((img * 255).astype(np.uint8)).save(
            f"reports/acceptance_825/stepcheck_frame_raw_{name}_full.png")
        cy, cx = CY, CX
        Image.fromarray((img[cy - 450: cy + 450, cx - 450: cx + 450] * 255)
                        .astype(np.uint8)).save(
            f"reports/acceptance_825/stepcheck_frame_raw_{name}_ring.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
