"""Diagnose the faint close-pair-below-Helix suppression in step-2 preview.

Hypothesis: the sp-hp stretch is applied to the RAW frame (pedestal
~1197 ADU), so the whole display dynamic range sits at x~0.017, and the
faint pair (peaks of a few tens of ADU above sky) is pushed against the
black floor.  The stretch was designed for background-subtracted data.
This script measures the pair's flux/SNR on the raw stretch vs the
poly-residual stretch.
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


def sp_hp(d):
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med))) * 1.4826
    vmin = med - 1.0 * mad
    vmax = float(np.max(d)); p9999 = float(np.percentile(d, 99.99))
    if p9999 < 0.75 * vmax:
        vmax = p9999
    x = np.clip((d - vmin) / (vmax - vmin), 0.0, 1.0)
    pos = x[x > 0]
    sp = float(np.percentile(pos, 8)) if pos.size else 0.05
    sp = max(sp, 1e-6)
    g1, g2, hp = 0.35, 1.8, 0.85
    y = np.where(
        x <= sp,
        sp * np.power(np.clip(x / sp, 0.0, 1.0), g1),
        sp + (1.0 - sp) * np.power(
            np.clip((x - sp) / (1.0 - sp), 0.0, 1.0), g2),
    )
    t = np.clip((x - hp) / (1.0 - hp), 0.0, 1.0)
    return (1.0 - t) * y + t * x, vmin, vmax, sp


def aperture_flux(a, cy, cx, r=4, bgr=14):
    y0, y1 = max(0, cy - r), min(a.shape[0], cy + r + 1)
    x0, x1 = max(0, cx - r), min(a.shape[1], cx + r + 1)
    patch = a[y0:y1, x0:x1]
    by0, by1 = max(0, cy - bgr), min(a.shape[0], cy + bgr + 1)
    bx0, bx1 = max(0, cx - bgr), min(a.shape[1], cx + bgr + 1)
    bgt = float(np.median(a[by0:by1, bx0:bx1]))
    return float(patch.sum()) - bgt * patch.size


def main() -> int:
    d = fits.getdata(FRAME, memmap=False).astype(np.float32)
    r = poly_residual(d)

    # locate the close pair: brightest local-max pair (separation 4-12 px)
    # strictly below the Helix centre row (y > 1089+250), in the residual
    bg = ndimage.median_filter(r, size=31, mode="reflect")
    res = r - bg
    noise = 1.4826 * np.median(np.abs(res - np.median(res)))
    lm = ndimage.maximum_filter(res, size=5, mode="nearest")
    ys, xs = np.nonzero((res == lm) & (res > 5 * noise) & (np.indices(res.shape)[0] > 1400))
    peaks = res[ys, xs]
    order = np.argsort(-peaks)
    pairs = []
    for i in range(min(len(order), 200)):
        y1, x1 = ys[order[i]], xs[order[i]]
        for j in range(i + 1, min(len(order), 200)):
            y2, x2 = ys[order[j]], xs[order[j]]
            sep = np.hypot(y2 - y1, x2 - x1)
            if 4 <= sep <= 14:
                pairs.append((sep, y1, x1, y2, x2))
                break
        if len(pairs) >= 3:
            break
    print(f"close-pair candidates below Helix (sep 4-14px): {len(pairs)}")
    for sep, y1, x1, y2, x2 in pairs[:3]:
        amp1 = float(res[y1, x1]); amp2 = float(res[y2, x2])
        print(f"  pair sep={sep:.1f}px at ({y1},{x1}) amp={amp1:.1f}ADU "
              f"and ({y2},{x2}) amp={amp2:.1f}ADU (noise={noise:.1f})")
        # display metrics on raw vs residual stretch
        img_raw, _, _, sp_raw = sp_hp(d)
        img_res, _, _, sp_res = sp_hp(r)
        f_raw = aperture_flux(img_raw, y1, x1) + aperture_flux(img_raw, y2, x2)
        f_res = aperture_flux(img_res, y1, x1) + aperture_flux(img_res, y2, x2)
        pk_raw = max(float(img_raw[y1, x1]), float(img_raw[y2, x2]))
        pk_res = max(float(img_res[y1, x1]), float(img_res[y2, x2]))
        print(f"    display: raw-stretch sp={sp_raw:.4f} pair_flux={f_raw:.2f} "
              f"peak={pk_raw:.3f} | residual-stretch sp={sp_res:.4f} "
              f"pair_flux={f_res:.2f} peak={pk_res:.3f}")

    # save comparison crops around the first pair
    if pairs:
        sep, y1, x1, y2, x2 = pairs[0]
        cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
        img_raw, _, _, _ = sp_hp(d)
        img_res, _, _, _ = sp_hp(r)
        for tag, img in [("raw", img_raw), ("residual", img_res)]:
            crop = (img[cy - 150: cy + 150, cx - 150: cx + 150] * 255).astype(np.uint8)
            Image.fromarray(crop).save(
                f"reports/acceptance_825/step2_pair_{tag}.png")
        print(f"saved step2_pair_raw/residual.png centred at ({cy},{cx})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
