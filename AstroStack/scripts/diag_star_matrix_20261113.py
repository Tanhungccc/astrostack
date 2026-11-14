"""Diag P0.2c: pin the star-matrix convention against known truth.

Question (2026-11-13): fits_stack._estimate_registrations model="star" stores
register_images(...).transform_matrix directly as source_map and guards it
against phase.dx.  star_alignment.compute_affine_transform builds the matrix
via _estimate_affine_from_points(mov_sample, ref_sample) -> mov->ref, while
the working translation path stores +d (ref->mov sampling map).  If the star
matrix is the mov->ref CORRECTION (t = -d), both the guard (compares -d vs
+d) and the source_map (needs +d) are sign-broken.

Three measurements:
  S. Synthetic control: mov = scipy.ndimage.shift(ref, d) with known d ->
     read off what phase.dx and the star matrix translation mean.
  R. Real 2-frame NGC7293 pair -> the same quantities.
  G. Guard simulation: current |star - phase| vs sign-fixed |star + phase|,
     plus inverse-based source_map translation vs phase.

Run:  PYTHONPATH=src py -3.13 scripts/diag_star_matrix_20261113.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = Path(r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007\NGC 7293_sub")

WARM_FRACTION = 0.0  # cosmetic default used by read_green (production)


def load_green_superpixels(path: Path) -> np.ndarray:
    """Mirror fits_stack.estimate_path.read_green exactly."""
    from astrostack.cosmetic import cosmetic_correction
    from astrostack.cfa import convert_pattern_to_grbg, grbg_green_superpixels
    from astrostack.fits_io import detect_cfa_pattern, open_fits

    with open_fits(path) as hdu:
        header = hdu[0].header
        mosaic = np.asarray(hdu[0].data, dtype=np.float64)
    pattern = detect_cfa_pattern(header, None, mosaic.shape)
    if pattern is None:
        raise SystemExit(f"{path.name}: no CFA pattern detected - not a Seestar CFA frame?")
    mosaic = convert_pattern_to_grbg(mosaic, pattern)
    mosaic, _ = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=WARM_FRACTION)
    return grbg_green_superpixels(mosaic)


def star_estimate(ref: np.ndarray, mov: np.ndarray):
    from astrostack.registration.pipeline import register_images

    result = register_images(ref, mov, method="star", return_matrix=True,
                             downscale_for_estimation=1)
    m = np.asarray(result.transform_matrix, dtype=float)
    return m, float(result.confidence), result.metadata


def phase_estimate(ref: np.ndarray, mov: np.ndarray):
    from astrostack.cfa import estimate_translation_hierarchical

    est = estimate_translation_hierarchical(ref, mov)
    return float(est.dx), float(est.dy), float(est.response)


def report(tag: str, ref: np.ndarray, mov: np.ndarray, known_d: tuple | None):
    t0 = time.perf_counter()
    matrix, confidence, meta = star_estimate(ref, mov)
    t_star = time.perf_counter() - t0
    t0 = time.perf_counter()
    pdx, pdy, presp = phase_estimate(ref, mov)
    t_phase = time.perf_counter() - t0

    stx, sty = float(matrix[0, 2]), float(matrix[1, 2])
    rot = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    scale = float(np.sqrt(abs(np.linalg.det(matrix[:2, :2]))))

    # Inverse of the star matrix = ref->mov sampling map = source_map contract.
    m33 = np.array([[matrix[0, 0], matrix[0, 1], stx],
                    [matrix[1, 0], matrix[1, 1], sty],
                    [0.0, 0.0, 1.0]])
    inv = np.linalg.inv(m33)

    print(f"\n=== {tag} ===")
    if known_d is not None:
        print(f"  known displacement d (dx, dy) = {known_d}")
    print(f"  phase:      dx={pdx:+.3f} dy={pdy:+.3f} resp={presp:.1f}  ({t_phase:.2f}s)")
    print(f"  star:       tx={stx:+.3f} ty={sty:+.3f} conf={confidence:.3f} "
          f"rot={rot:+.3f}deg scale={scale:.4f} n_inliers={meta.get('n_inliers')} "
          f"medres={meta.get('median_residual_px')}  ({t_star:.2f}s)")
    print(f"  star inv:   tx={float(inv[0, 2]):+.3f} ty={float(inv[1, 2]):+.3f}")
    print(f"  |star - phase| = {np.hypot(stx - pdx, sty - pdy):.3f}   (current guard, superpx units)")
    print(f"  |star + phase| = {np.hypot(stx + pdx, sty + pdy):.3f}   (sign-fixed guard)")
    print(f"  |inv  - phase| = {np.hypot(float(inv[0, 2]) - pdx, float(inv[1, 2]) - pdy):.3f}   (source_map check)")
    return dict(matrix=matrix, conf=confidence, pdx=pdx, pdy=pdy)


def main() -> None:
    files = sorted(DATA_DIR.glob("*.fit")) + sorted(DATA_DIR.glob("*.fits"))
    if len(files) < 2:
        raise SystemExit(f"need >=2 frames in {DATA_DIR}, found {len(files)}")
    f0, f1 = files[0], files[1]
    print(f"ref = {f0.name}\nmov = {f1.name}")

    ref = load_green_superpixels(f0)
    mov = load_green_superpixels(f1)
    print(f"green superpixels: {ref.shape} {ref.dtype}")

    # --- S. Synthetic control: known displacement pins both conventions ----
    from scipy import ndimage

    d = (3.4, -2.1)  # (dy, dx): mov content displaced by d relative to ref
    mov_syn = ndimage.shift(ref, shift=d, order=3, mode="nearest")
    report("S. synthetic shift (known truth)", ref, mov_syn, known_d=d)

    # --- R. Real pair -------------------------------------------------------
    report("R. real NGC7293 frame0 vs frame1", ref, mov, known_d=None)

    # --- E. End-to-end through the fixed fits_stack branch ------------------
    from astrostack.fits_io import detect_cfa_pattern, open_fits
    from astrostack.fits_stack import _estimate_registrations

    patterns = {}
    full_shape = None
    for p in (f0, f1):
        with open_fits(p) as hdu:
            patterns[p] = detect_cfa_pattern(hdu[0].header, None, hdu[0].data.shape)
            if full_shape is None:
                full_shape = hdu[0].data.shape
    estimates = _estimate_registrations(
        [f0, f1],
        (full_shape[0], full_shape[1]),
        model="star",
        saturation_limits={},
        cfa_patterns=patterns,
        workers=1,
        use_gpu=False,
    )
    est = estimates[1]
    print("\n=== E. _estimate_registrations model='star' (frame1) ===")
    print(f"  method={est.method} response={est.response:.3f} "
          f"dx={est.dx:+.3f} dy={est.dy:+.3f} (superpx)")
    sm = np.asarray(est.source_map, dtype=float)
    print(f"  source_map tx={sm[0, 2]:+.3f} ty={sm[1, 2]:+.3f} (full-res)")
    print(f"  linear part: a={sm[0, 0]:+.5f} b={sm[0, 1]:+.5f} "
          f"c={sm[1, 0]:+.5f} d={sm[1, 1]:+.5f}")


if __name__ == "__main__":
    sys.exit(main())
