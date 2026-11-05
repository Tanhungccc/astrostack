"""Display-variant audit for step 0+1 (raw frame preview).

Measures how much star intensity and Helix ring contrast each display
variant retains, to justify the safest preview config:

  v1      subsample window (::8) + arcsinh
  v2      full-resolution window + arcsinh
  v3_bgK median-background subtraction (kernel K) + arcsinh on residual

The ring band and local annulus follow the ring-SNR recipe, evaluated in
display-float units (0..1) so they are comparable across variants.  Large
kernels (128/256/512) are evaluated on a 4x downsampled plane (equivalent
kernels 32/64/128) because a full-res median with a 512 window is
prohibitively slow and the principle (kernel size vs object scale) is what
matters.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

FRAME = Path(
    r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007\NGC 7293_sub"
) / "Light_NGC 7293_10.0s_LP_20260724-235042.fit"

# Reference stars: interior subset of the Siril brightest detections.
STARS = [
    (3118, 1282), (2920, 1503), (544, 1645), (2654, 2007), (3572, 1600),
    (1004, 1026), (501, 274), (3657, 1894), (3641, 1510), (3028, 593),
    (3161, 130), (2940, 617), (1162, 650), (1464, 1423), (832, 1067),
    (3329, 543), (3074, 2049), (2662, 1256), (2278, 297),
]
CY, CX = 1880, 1089  # Helix centre
R_RING, R_RING2 = 55, 85
R_ANN, R_ANN2 = 150, 250


def stretch(x, lo, hi, k=4.0):
    y = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return np.arcsinh(k * y) / np.arcsinh(k)


def star_flux(a, r=5):
    """Aperture flux (sum minus local background * area) over reference
    stars; returns ratio to v2 (full window), which is the reference."""
    tot = 0.0
    for cy, cx in STARS:
        y0, y1 = cy - r, cy + r + 1
        x0, x1 = cx - r, cx + r + 1
        patch = a[y0:y1, x0:x1]
        bg = float(np.median(a[cy - 12: cy + 13, cx - 12: cx + 13]))
        tot += float(patch.sum()) - bg * patch.size
    return tot


def ring_contrast(a, cy=CY, cx=CX, r1=R_RING, r2=R_RING2,
                  a1=R_ANN, a2=R_ANN2):
    yy, xx = np.mgrid[0: a.shape[0], 0: a.shape[1]]
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    ring = a[(r2 >= r1 ** 2) & (r2 < r2 ** 2)]
    ann = a[(r2 >= a1 ** 2) & (r2 < a2 ** 2)]
    if ring.size == 0 or ann.size == 0:
        return float("nan")
    return float(np.median(ring) - np.median(ann))


def far_annulus_std(a, cy=CY, cx=CX, amin=300):
    yy, xx = np.mgrid[0: a.shape[0], 0: a.shape[1]]
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    far = a[r2 >= amin ** 2]
    if far.size == 0:
        return float("nan")
    return float(far.std())


def bgmodel(a, k):
    r = a - ndimage.median_filter(a, size=k)
    lo, hi = np.percentile(r, [1, 99.9])
    return stretch(r, lo, hi)


def main() -> int:
    d = fits.getdata(FRAME, memmap=False).astype(np.float32)
    lo1, hi1 = np.percentile(d[::8, ::8], [0.5, 99.9])
    lo2, hi2 = np.percentile(d, [0.5, 99.9])
    v1 = stretch(d, lo1, hi1)
    v2 = stretch(d, lo2, hi2)
    v3_31 = bgmodel(d, 31)

    # 4x downsampled plane for the big kernels
    ds = d.reshape(d.shape[0] // 4, 4, d.shape[1] // 4, 4).mean(axis=(1, 3))
    big = {k: bgmodel(ds, k // 4) for k in (128, 256, 512)}

    ref_flux = star_flux(v2)
    print(f"{'variant':<16}{'star_flux%':>11}{'ring_contrast':>14}{'farstd':>10}")
    rows = [("v1_subsample", v1), ("v2_full", v2), ("v3_bg31", v3_31)]
    for name, a in rows:
        sp = 100.0 * star_flux(a) / ref_flux
        print(f"{name:<16}{sp:>11.1f}{ring_contrast(a):>14.4f}"
              f"{far_annulus_std(a):>10.4f}")
    # big kernels: scaled centre/radii on the 4x downsampled plane
    print("-- 4x downsampled plane (scaled metrics) --")
    for k, a in big.items():
        sp = 100.0 * star_flux(a) / star_flux(
            stretch(ds, *np.percentile(ds, [0.5, 99.9]))
        )
        print(f"v3_bg{k:<7}{sp:>11.1f}"
              f"{ring_contrast(a, cy=CY // 4, cx=CX // 4,
                              r1=R_RING // 4, r2=R_RING2 // 4,
                              a1=R_ANN // 4, a2=R_ANN2 // 4):>14.4f}"
              f"{far_annulus_std(a, cy=CY // 4, cx=CX // 4, amin=75):>10.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
