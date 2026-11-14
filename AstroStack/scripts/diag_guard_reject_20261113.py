"""Diag P0.2c follow-up: are the guard-rejected star affines actually WRONG?

The 825-frame count pass rejected 681/780 star solutions with a median
star-vs-phase disagreement of 47.8 px (max 117.5).  Two hypotheses:
  H1 (guard correct): the triangle matches are self-consistent but WRONG
      (aliased sparse field) -> few real stars support the matrix at sub-px.
  H2 (phase wrong / guard space wrong): the matrix is real, the phase
      translation is the outlier -> the matrix has wide star support.

Falsification measurement per frame: apply the star matrix to the moving
frame's detected stars, take each star's nearest reference star, and report
the fraction landing within 1 px.  Do the same for the pure phase
translation (identity + t).  Whichever transform has wide support describes
the real displacement.

Run:  PYTHONPATH=src py -3.13 scripts/diag_guard_reject_20261113.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

DATA_DIR = Path(r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007\NGC 7293_sub")
FRAMES = [
    "Light_NGC 7293_10.0s_LP_20260725-010812.fit",   # min disagreement 5.6 px
    "Light_NGC 7293_10.0s_LP_20260725-001009.fit",   # median disagreement 47.8 px
    "Light_NGC 7293_10.0s_LP_20260725-014034.fit",   # max disagreement 117.5 px
]


def load_green(path: Path) -> np.ndarray:
    from astrostack.cosmetic import cosmetic_correction
    from astrostack.cfa import convert_pattern_to_grbg, grbg_green_superpixels
    from astrostack.fits_io import detect_cfa_pattern, open_fits

    with open_fits(path) as hdu:
        header = hdu[0].header
        mosaic = np.asarray(hdu[0].data, dtype=np.float64)
    pattern = detect_cfa_pattern(header, None, mosaic.shape)
    mosaic = convert_pattern_to_grbg(mosaic, pattern)
    mosaic, _ = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=0.0)
    return grbg_green_superpixels(mosaic)


def support(stars_src, stars_dst, affine, tol=1.0):
    """Fraction of src stars whose affine-mapped position has a dst star within tol px."""
    if affine is None or len(stars_src) == 0 or len(stars_dst) == 0:
        return 0.0, float("nan")
    src = np.array([(s.x, s.y) for s in stars_src])
    dst = np.array([(s.x, s.y) for s in stars_dst])
    mapped = src @ affine[:2, :2].T + affine[:2, 2]
    d = np.linalg.norm(mapped[:, None, :] - dst[None, :, :], axis=2).min(axis=1)
    frac = float(np.mean(d <= tol))
    return frac, float(np.median(d))


def main() -> None:
    from astrostack.cfa import estimate_translation_hierarchical
    from astrostack.registration.pipeline import register_images
    from astrostack.registration.star_alignment import detect_stars

    ref = load_green(DATA_DIR / "Light_NGC 7293_10.0s_LP_20260724-235042.fit")
    ref_stars = detect_stars(ref)
    print(f"ref stars: {len(ref_stars)}")
    for name in FRAMES:
        mov = load_green(DATA_DIR / name)
        mov_stars = detect_stars(mov)
        phase = estimate_translation_hierarchical(ref, mov)
        try:
            result = register_images(ref, mov, method="star", return_matrix=True,
                                     downscale_for_estimation=1)
            m = np.asarray(result.transform_matrix, float)
            conf = result.confidence
        except Exception as exc:  # noqa: BLE001 - diagnostic prints the reason
            m, conf = None, f"raised: {exc}"
        phase_m = np.array([[1.0, 0.0, float(phase.dx)],
                            [0.0, 1.0, float(phase.dy)],
                            [0.0, 0.0, 1.0]])
        sup_m, med_m = support(mov_stars, ref_stars, m)
        sup_p, med_p = support(mov_stars, ref_stars, phase_m)
        print(f"\n{name}")
        print(f"  mov stars: {len(mov_stars)}  phase=({phase.dx:+.2f},{phase.dy:+.2f})")
        print(f"  star matrix: conf={conf} tx={None if m is None else round(float(m[0,2]),2)} "
              f"ty={None if m is None else round(float(m[1,2]),2)}")
        print(f"  support<1px: star matrix {sup_m*100:.0f}% (med {med_m:.2f}px) | "
              f"phase {sup_p*100:.0f}% (med {med_p:.2f}px)")


if __name__ == "__main__":
    sys.exit(main())
