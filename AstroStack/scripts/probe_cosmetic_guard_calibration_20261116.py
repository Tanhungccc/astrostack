"""Card 53 / AP-23: choose the two guards by measurement, then check they keep
genuine thermal sites.

A warm pixel is (a) far above the local noise and (b) spike-shaped relative to
its own colour.  Neither alone separates it from the failure modes:
  * noise tail  -> passes (b), fails (a)      <- 99.6 % of current flags
  * star core   -> passes (a), fails (b)      <- FWHM ~2 px, undersampled
"Genuine" is defined independently of the gate: a site flagged in >=6/8 frames
of a fixed-mount sequence, which noise cannot be and a star is not (stars move
between frames by the dither; the sites that repeat are detector-fixed).
"""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack import cfa
from astrostack.fits_stack import _bayer_pattern, _read_image

sys.path.insert(0, str(Path(__file__).parent))
from probe_cosmetic_isolation_ratio_20261116 import SIGMA, stats  # noqa: E402

FLOORS = (4.0, 5.0, 6.0, 8.0)
RHOS = (0.0, 0.6, 0.75, 0.9)


def gate(ctr, med, cmed, scale, floor, rho_min):
    ex_same = ctr - med
    ex_cross = ctr - cmed
    rho = ex_cross / np.maximum(ex_same, 1e-6)
    return (ex_same > floor * scale) & (rho >= rho_min)


def main(glob_str, n_frames=8):
    paths = sorted(Path(x) for x in Path(glob_str).parent.glob(Path(glob_str).name))[:n_frames]
    masks, temps = [], None
    for p in paths:
        hdr = fits.getheader(p)
        mos = np.asarray(_read_image(p, (int(hdr["NAXIS2"]), int(hdr["NAXIS1"]))), np.float32)
        pat = _bayer_pattern(p)
        mos = np.asarray(cfa.convert_pattern_to_grbg(mos, pat) if pat else mos, np.float32)
        ctr, med, cmed, smax, scale = stats(mos)
        ex = ctr - med
        cur = (  # the gate as it exists today, warm_fraction=0.3 equivalent
            np.isfinite(med) & np.isfinite(cmed) & (ex > 0.3 * SIGMA * scale)
            & (ctr > cmed + scale) & (ex > SIGMA * 0.0 + np.maximum(0, 0))  # warm branch
            & (np.abs(ctr - cmed) <= SIGMA * scale)  # excluded from hot first pass
        ) | (
            np.isfinite(med) & np.isfinite(cmed)
            & (np.abs(ex) > SIGMA * scale) & (np.abs(ctr - cmed) > SIGMA * scale)
            & (ctr > med) & (ctr > cmed) & (ctr > smax)
        )
        masks.append(cur)
        temps = (ctr, med, cmed, scale) if temps is None else temps
    stack = np.sum(masks, axis=0)
    repeat = stack >= max(3, int(0.75 * len(paths)))  # detector-fixed site
    ctr, med, cmed, scale = temps
    print(f"{len(paths)} frames | current flags/frame={int(masks[0].sum())} "
          f"| sites repeating in >=75% of frames: {int(repeat.sum())}")
    print(f"{'floor':>6}{'rho':>6}{'flags':>10}{'kept of genuine':>18}{'genuine/frame':>15}")
    for floor in FLOORS:
        for rho_min in RHOS:
            g = gate(ctr, med, cmed, scale, floor, rho_min)
            n = int(g.sum())
            kept = int((g & repeat).sum())
            print(f"{floor:>6.1f}{rho_min:>6.2f}{n:>10}{100 * kept / max(1, int(repeat.sum())):>17.1f}%"
                  f"{kept / max(1, len(paths)):>15.0f}")
    print(f"\nhot-only baseline (sigma=8, no warm): {int(masks[0][-1:].sum()) if False else ''}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bench_siril/in/Light_NGC 7293_10.0s_LP_0*.fit")
