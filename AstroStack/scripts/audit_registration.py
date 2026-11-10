#!/usr/bin/env python
"""Audit per-frame registration against an INDEPENDENT star-centroid truth.

Why: the phase-correlation path returns (0,0) or wildly wrong shifts on real
dithered Seestar frames (measured 2026-11-10: 7 of 18 Eagle frames were off by
more than 1 px, two of them by 613 px and 945 px while the true dither was
(-39,-26) and (-17,+20)).  Everything downstream — combiner choice, drizzle,
master quality — is decided by those numbers, so they need an audit that does
not trust the correlator.

Truth = mode of the pairwise centroid offsets between the reference and the
moving frame, refined by the median of the offsets inside that mode (votes =
how many star pairs support it).  That is independent of the FFT machinery and
of the static sensor pattern that drags correlation to zero lag.

Read-only: this script never modifies frames, caches or configuration.

Usage::

    PYTHONPATH=src py -3.13 scripts/audit_registration.py \
        --frames "D:/Users/LENOVO/Downloads/Eagle nebula-*/**/*.fit" \
        --limit 475 --out astro_masters/audit_eagle.csv

CSV columns: frame, app_dx, app_dy, truth_dx, truth_dy, err_px,
star_match_fraction, votes, n_stars_ref, n_stars_mov
"""

from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import center_of_mass, label, maximum_filter
from scipy.spatial import cKDTree

from astrostack.ai.real_holdout import robust_sigma
from astrostack.cfa import (debayer_any_pattern, estimate_translation_hierarchical,
                            grbg_green_superpixels)
from astrostack.fits_io import detect_cfa_pattern
from astrostack.registration.phase import prepare_phase_image

MAX_OFFSET = 150.0      # search radius for the truth mode (px)
MODE_WINDOW = 2.5       # offsets counted as "same mode" (px)
MATCH_TOL = 2.0         # star-match tolerance for the quality column (px)


def load_mono(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(raw mosaic, luminance) for one light frame."""
    header = fits.getheader(path)
    raw = fits.getdata(path).astype(np.float32)
    rgb = debayer_any_pattern(raw, detect_cfa_pattern(header) or "GRBG")
    if rgb.ndim == 3 and rgb.shape[0] == 3:
        mono = rgb.mean(axis=0)
    elif rgb.ndim == 3:
        mono = rgb.mean(axis=-1)
    else:  # pragma: no cover - defensive
        mono = rgb
    return raw, mono


def star_peaks(img: np.ndarray, *, nsigma: float = 6.0,
               max_stars: int = 250) -> np.ndarray:
    """Brightest isolated peaks (y, x) on a high-pass image."""
    from scipy.ndimage import gaussian_filter

    high_pass = img - gaussian_filter(img, 3.0)
    sigma = robust_sigma(high_pass)
    if not np.isfinite(sigma) or sigma <= 0:
        return np.empty((0, 2), dtype=np.float64)
    peaks = (high_pass == maximum_filter(high_pass, size=7)) & \
            (high_pass > nsigma * robust_sigma(high_pass))
    labels, count = label(peaks)
    if count == 0:
        return np.empty((0, 2), dtype=np.float64)
    centres = np.asarray(center_of_mass(peaks, labels, range(1, count + 1)),
                         dtype=np.float64)
    values = np.array([high_pass[int(round(y)), int(round(x))]
                       for y, x in centres])
    order = np.argsort(values)[::-1][:max_stars]
    return centres[order]


def truth_shift(ref_stars: np.ndarray, mov_stars: np.ndarray) -> tuple[float, float, int]:
    """Mode-of-pairwise-offsets translation (dy, dx) with its vote count."""
    if len(ref_stars) < 5 or len(mov_stars) < 5:
        return 0.0, 0.0, 0
    offsets = (mov_stars[:, None, :] - ref_stars[None, :, :]).reshape(-1, 2)
    offsets = offsets[np.abs(offsets).max(axis=1) < MAX_OFFSET]
    if len(offsets) < 5:
        return 0.0, 0.0, 0
    bins = np.arange(-MAX_OFFSET, MAX_OFFSET + 1.0, 1.0)
    histogram, edges = np.histogramdd(offsets, bins=[bins, bins])
    cell = np.unravel_index(int(np.argmax(histogram)), histogram.shape)
    mode = np.array([edges[0][cell[0]] + 0.5, edges[1][cell[1]] + 0.5])
    inside = np.abs(offsets - mode).max(axis=1) < MODE_WINDOW
    if inside.sum() < 3:
        return 0.0, 0.0, 0
    estimate = np.median(offsets[inside], axis=0)
    return float(estimate[0]), float(estimate[1]), int(inside.sum())


def app_shift(raw_ref: np.ndarray, raw_mov: np.ndarray) -> tuple[float, float]:
    """The production estimator on green superpixels, in SENSOR pixels."""
    ref_g = grbg_green_superpixels(raw_ref)
    mov_g = grbg_green_superpixels(raw_mov)
    estimate = estimate_translation_hierarchical(
        prepare_phase_image(ref_g), prepare_phase_image(mov_g))
    return 2.0 * float(estimate.dy), 2.0 * float(estimate.dx)


def match_fraction(ref_stars: np.ndarray, mov_stars: np.ndarray,
                   dy: float, dx: float) -> float:
    if len(ref_stars) == 0 or len(mov_stars) == 0:
        return 0.0
    tree = cKDTree(mov_stars)
    predicted = ref_stars + np.array([dy, dx], dtype=np.float64)
    distances, _ = tree.query(predicted, k=1, distance_upper_bound=MATCH_TOL)
    return float(np.count_nonzero(np.isfinite(distances))) / float(len(ref_stars))


def audit(frames: list[Path], limit: int, err_limit: float) -> list[dict]:
    if limit and len(frames) > limit:
        step = max(1, len(frames) // limit)
        frames = frames[::step][:limit]
    rows: list[dict] = []
    raw_ref, mono_ref = load_mono(frames[0])
    ref_stars = star_peaks(mono_ref)
    for path in frames:
        raw, mono = load_mono(path)
        mov_stars = star_peaks(mono)
        truth_dy, truth_dx, votes = truth_shift(ref_stars, mov_stars)
        app_dy, app_dx = app_shift(raw_ref, raw)
        err = float(max(abs(app_dy - truth_dy), abs(app_dx - truth_dx)))
        rows.append({
            "frame": path.name,
            "app_dx": round(app_dx, 3), "app_dy": round(app_dy, 3),
            "truth_dx": round(truth_dx, 3), "truth_dy": round(truth_dy, 3),
            "err_px": round(err, 3),
            "star_match_fraction": round(match_fraction(ref_stars, mov_stars,
                                                        truth_dy, truth_dx), 3),
            "votes": votes,
            "n_stars_ref": int(len(ref_stars)),
            "n_stars_mov": int(len(mov_stars)),
        })
        print(f"[{len(rows):4d}] {path.name[:42]:42s} app=({app_dy:8.2f},"
              f"{app_dx:8.2f}) truth=({truth_dy:8.2f},{truth_dx:8.2f}) "
              f"err={err:8.2f}{'  BAD' if err > err_limit else ''}", flush=True)
    return rows


def summarise(rows: list[dict], err_limit: float) -> dict:
    errors = np.array([r["err_px"] for r in rows], dtype=np.float64)
    bad = [r["frame"] for r in rows if r["err_px"] > err_limit]
    return {
        "n_frames": len(rows),
        f"n_err_gt_{err_limit}px": len(bad),
        "err_p50": float(np.percentile(errors, 50)) if len(errors) else None,
        "err_p95": float(np.percentile(errors, 95)) if len(errors) else None,
        "err_max": float(errors.max()) if len(errors) else None,
        "bad_frames": bad,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", required=True,
                    help="glob for light frames (quoted)")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--err-limit", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=None, help="CSV path")
    args = ap.parse_args(argv)

    paths = [Path(p) for p in sorted(glob.glob(args.frames, recursive=True))]
    paths = [p for p in paths if p.suffix.lower() in {".fit", ".fits", ".fts"}]
    if len(paths) < 2:
        print(f"ERROR: need >=2 frames, found {len(paths)}", file=sys.stderr)
        return 2
    rows = audit(paths, args.limit, args.err_limit)
    summary = summarise(rows, args.err_limit)

    print("\n=== summary ===")
    for key, value in summary.items():
        if key != "bad_frames":
            print(f"{key}: {value}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
