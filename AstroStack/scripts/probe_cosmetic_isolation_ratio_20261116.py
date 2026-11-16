"""Measure rho = (centre - cross_median) / (centre - same_median) for every pixel
the current gate flags, split by inside/outside star footprints, on real frames.

If rho separates defects from undersampled star cores with a usable gap, the
dimensionless isolation ratio is the right cure.  Also sweeps the absolute
warm floor needed to bring a clean-noise flag rate under 1e-5.
"""
import glob
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack import cfa
from astrostack.cosmetic import cosmetic_correction
from astrostack.fits_stack import _bayer_pattern, _read_image
from astrostack.registration.phase import star_centroids

SIGMA = 8.0
NEIGH = [(-2, -2), (-2, 0), (-2, 2), (0, -2), (0, 2), (2, -2), (2, 0), (2, 2)]


def stats(mos):
    """Recompute the gate's own intermediates (same machinery, no repair)."""
    h, w = mos.shape
    finite = np.isfinite(mos)
    pad = np.pad(np.where(finite, mos, np.nan), 2, constant_values=np.nan)
    same = np.stack([pad[2 + dy: 2 + dy + h, 2 + dx: 2 + dx + w] for dy, dx in NEIGH])
    med = np.nanmedian(same, axis=0)
    mad = np.nanmedian(np.abs(same - med), axis=0) * 1.4826
    grid = np.where(finite, mos, np.nan)
    cmad = np.empty((2, 2), np.float32)
    for r in (0, 1):
        for c in (0, 1):
            sub = grid[r::2, c::2]
            m = np.nanmedian(sub)
            cmad[r, c] = np.nanmedian(np.abs(sub - m)) * 1.4826
    rr, cc = np.mgrid[0:h, 0:w]
    scale = np.maximum(np.where(np.isfinite(mad), mad, np.inf), cmad[rr % 2, cc % 2])
    scale = np.maximum(scale, 1e-6)
    cross = np.stack([
        pad[1:1 + h, 2:2 + w], pad[3:3 + h, 2:2 + w],
        pad[2:2 + h, 1:1 + w], pad[2:2 + h, 3:3 + w],
    ])
    cmed = np.nanmedian(cross, axis=0)
    smax = np.nanmax(np.where(finite, same, -np.inf), axis=0)
    ctr = np.where(finite, mos, np.nan)
    return ctr, med, cmed, smax, scale


def footprint(shape, pts, r=5):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    f = np.zeros(shape, bool)
    for py, px in pts:
        y0, x0 = int(round(py * 2)), int(round(px * 2))
        f |= (yy - y0) ** 2 + (xx - x0) ** 2 <= r * r
    return f


def main(paths):
    print(f"{'frame':<26}{'flag':>8}{'rho defect p05':>16}{'rho star p95':>14}"
          f"{'gap?':>7}{'floor px>5sc':>14}{'>8sc':>8}")
    for p in paths:
        shape = fits.getheader(p)["NAXIS2"], fits.getheader(p)["NAXIS1"]
        mos = np.asarray(_read_image(Path(p), shape), np.float32)
        pat = _bayer_pattern(Path(p))
        mos = cfa.convert_pattern_to_grbg(mos, pat) if pat else mos
        _, mask = cosmetic_correction(mos, sigma=SIGMA, warm_fraction=0.3)
        ctr, med, cmed, smax, scale = stats(mos)
        excess_same = ctr - med
        excess_cross = ctr - cmed
        rho = excess_cross / np.maximum(excess_same, 1e-6)
        g = cfa.grbg_green_superpixels(mos)
        pts = star_centroids(g, k_sigma=6.0, max_stars=150)
        field = footprint(mos.shape, pts)
        on_star = mask & field
        off_star = mask & ~field
        # how many off-star flags are merely noise (excess below an absolute floor)?
        ex = excess_same / scale
        r_def = np.sort(excess_cross[mask] / np.maximum(excess_same[mask], 1e-6))
        print(f"{Path(p).name[:24]:<26}{int(mask.sum()):>8}"
              f"{np.percentile(rho[off_star], 5) if off_star.any() else float('nan'):>16.3f}"
              f"{np.percentile(rho[on_star], 95) if on_star.any() else float('nan'):>14.3f}"
              f"{str(bool(off_star.any() and on_star.any() and np.percentile(rho[on_star],95) < np.percentile(rho[off_star],5))):>7}"
              f"{int(np.sum(ex[mask] < 5.0)):>14}{int(np.sum(ex[mask] < 8.0)):>8}")
        print(f"   on_star={int(on_star.sum())} off_star={int(off_star.sum())} "
              f"rho_star_med={np.median(rho[on_star]) if on_star.any() else float('nan'):.3f} "
              f"rho_def_med={np.median(rho[off_star]) if off_star.any() else float('nan'):.3f}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
