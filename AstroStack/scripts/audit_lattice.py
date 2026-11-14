"""Audit the star-lattice estimator on real frames, per field (D8 evidence).

For every frame it reports the shift from :mod:`astrostack.registration.lattice`
against a truth built from the *same* centroid list but with an independent
decision rule (offset mode), so the number is not self-confirming in the way a
correlator's own peak score is.

Usage::

    PYTHONPATH=src py -3.13 scripts/audit_lattice.py --field M42 --limit 120
    PYTHONPATH=src py -3.13 scripts/audit_lattice.py --all --limit 60
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack.registration.lattice import (
    detect_sources,
    estimate_static_pattern,
    green_plane,
    match_to_reference,
)

FIELDS = {
    "M45": "D:/Users/LENOVO/Downloads/M 45_sub-20261024T190531Z-1-002",
    "M42": "D:/Users/LENOVO/Downloads/M 42_sub-20261108T151243Z-1-003",
    "M87": "D:/Users/LENOVO/Downloads/M87-20261108T151508Z-1-005",
    "Eagle": "D:/Users/LENOVO/Downloads/Eagle nebula-20261029T203653Z-1-001",
    "NGC7293": "D:/Users/LENOVO/Downloads/NGC 7293_sub-20261029T203715Z-1-007",
    "MilkyWay": "D:/Users/LENOVO/Downloads/Milky Way-20261028T202228Z-1-001",
}


def offset_mode_truth(
    ref: np.ndarray, mov: np.ndarray, *, radius: int = 200
) -> tuple[float, float, int] | None:
    """Independent truth: mode of all pairwise centroid offsets."""
    from scipy.ndimage import uniform_filter

    a, b = detect_sources(ref), detect_sources(mov)
    if a.shape[0] < 3 or b.shape[0] < 3:
        return None
    offsets = (b[None, :, :] - a[:, None, :]).reshape(-1, 2)
    keep = (np.abs(offsets[:, 0]) < radius) & (np.abs(offsets[:, 1]) < radius)
    offsets = offsets[keep]
    if offsets.shape[0] < 3:
        return None
    size = 2 * radius + 1
    bins = np.rint(offsets).astype(np.int64) + radius
    histogram = np.zeros((size, size), dtype=np.float32)
    np.add.at(histogram, (bins[:, 0], bins[:, 1]), 1.0)
    smoothed = uniform_filter(histogram, size=3, mode="constant")
    peak_y, peak_x = np.unravel_index(int(np.argmax(smoothed)), smoothed.shape)
    centre = np.array([peak_y, peak_x], dtype=np.float64) - radius
    near = np.abs(offsets - centre).max(axis=1) <= 2.0
    if int(near.sum()) < 3:
        return None
    dy, dx = np.median(offsets[near], axis=0)
    return float(dx), float(dy), int(near.sum())


def audit_field(name: str, folder: str, limit: int) -> dict:
    paths = sorted(glob.glob(str(Path(folder) / "**" / "*.fit"), recursive=True))
    if len(paths) < 2:
        return {"field": name, "error": "fewer than 2 frames"}
    sample = paths[: max(2, limit)] if limit else paths
    started = time.time()
    pattern = estimate_static_pattern(sample, max_frames=64)
    pattern_plane = green_plane(pattern, "GRBG")

    def plane(path: Path) -> np.ndarray:
        data = np.asarray(fits.getdata(path), dtype=np.float32)
        if data.ndim == 3:
            data = data[0]
        return green_plane(data, "GRBG") - pattern_plane

    reference = plane(Path(sample[0]))
    errors: list[float] = []
    accepted = rejected = 0
    missing_truth = 0
    worst: list[tuple[int, float]] = []
    per_frame_time = []
    for index, path in enumerate(sample[1:], start=1):
        moving = plane(Path(path))
        tick = time.perf_counter()
        match = match_to_reference(reference, moving)
        per_frame_time.append(time.perf_counter() - tick)
        accepted += int(match.ok)
        rejected += int(not match.ok)
        truth = offset_mode_truth(reference, moving)
        if truth is None:
            missing_truth += 1
            continue
        tdx, tdy, _votes = truth
        error = float(np.hypot(match.dx - tdx, match.dy - tdy))
        errors.append(error)
        if error > 0.5:
            worst.append((index, round(error, 2)))
    errors_arr = np.asarray(errors) if errors else np.asarray([np.nan])
    return {
        "field": name,
        "n_frames_audited": len(sample) - 1,
        "n_with_truth": int(len(errors)),
        "n_without_truth": missing_truth,
        "err_p50": float(np.nanmedian(errors_arr)),
        "err_p95": float(np.nanpercentile(errors_arr, 95)),
        "err_max": float(np.nanmax(errors_arr)),
        "n_err_gt_0_25px": int(np.nansum(errors_arr > 0.25)),
        "n_err_gt_1px": int(np.nansum(errors_arr > 1.0)),
        "accepted": accepted,
        "rejected": rejected,
        "seconds_per_frame": float(np.median(per_frame_time)) if per_frame_time else 0.0,
        "worst_frames": worst[:8],
        "elapsed_s": round(time.time() - started, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--field", nargs="+", choices=sorted(FIELDS), default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--limit", type=int, default=60,
                    help="frames per field (0 = all; 60 is enough for a p50/p95)")
    ap.add_argument("--out", type=Path,
                    default=Path("D:/tapcode/astro_masters/lattice_audit.json"))
    args = ap.parse_args(argv)

    targets = sorted(FIELDS) if args.all else (args.field or [])
    if not targets:
        ap.error("give --field NAME... or --all")

    results = []
    for name in targets:
        report = audit_field(name, FIELDS[name], args.limit)
        results.append(report)
        if "error" in report:
            print(f"{name:9s} ERROR {report['error']}")
            continue
        print(
            f"{name:9s} n={report['n_frames_audited']:4d} "
            f"p50={report['err_p50']:.2f} p95={report['err_p95']:.2f} "
            f"max={report['err_max']:.2f} px | "
            f">0,25px {report['n_err_gt_0_25px']:3d} "
            f">1px {report['n_err_gt_1px']:3d} | "
            f"ok {report['accepted']:3d} reject {report['rejected']:3d} | "
            f"{report['seconds_per_frame']:.2f}s/frame",
            flush=True,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    worst = [r for r in results if r.get("n_err_gt_1px", 0) > 0]
    return 0 if not worst else 1


if __name__ == "__main__":
    sys.exit(main())
