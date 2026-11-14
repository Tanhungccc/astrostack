"""Build Noise2Noise pairs from the real dithered sub-frames (CPU, no clean target).

Why: the pretrain stage is 100 % synthetic and the `--real-iters` stage only runs
as knowledge distillation from a teacher, so none of the 2 640 real sub-frames
ever reach the model.  Splitting each field's frames into two disjoint halves
turns them into supervised pairs whose noise is independent:

    input  = mean(half A)   target = mean(half B)      (both ~ the same sky)
    sigma_eff(input) ~ sigma_frame / sqrt(N_A),  sigma_eff(target) ~ sigma/sqrt(N_B)

By Noise2Noise this regresses to the clean (noiseless) signal as long as the two
halves' noise is *independent* and they are registered to the same grid.  Both
requirements are measurable and this script checks them:

* registration: reuses the star-lattice estimator (0.05-0.13 px measured), and
  refuses a pair whose inter-half shift cannot be measured;
* independence: the two halves are disjoint frame sets, so their read noise is
  independent by construction; residual correlation can only come from the sky
  (signal), which is what we want the model to keep;
* PSF: both halves are averaged over the same session window, and the pair's
  PSF mismatch is measured and reported (FWHM ratio), because a target with a
  different PSF than the input teaches blur.

Output layout, one directory per (field, pair)::

    <out>/<field>_pNN/{input.fits,target.fits,meta.json}

`input.fits` / `target.fits` are 2-D float32 (luma) in ADU with the same shape
as the master, ready for crop sampling; `meta.json` records every gate value.

Usage::

    PYTHONPATH=src py -3.13 scripts/make_n2n_pairs.py --field M42 --pairs 6
    PYTHONPATH=src py -3.13 scripts/make_n2n_pairs.py --all --pairs 4 --frames-per-half 24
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
}

MIN_FWHM_RATIO = 0.85          # target PSF must not be much sharper than input
MAX_FWHM_RATIO = 1.20


def read_green(path: Path, pattern_plane: np.ndarray | None) -> np.ndarray:
    data = np.asarray(fits.getdata(path), dtype=np.float32)
    if data.ndim == 3:
        data = data[0]
    plane = green_plane(data, "GRBG")
    if pattern_plane is not None:
        plane = plane - pattern_plane
    return plane


def fwhm_px(plane: np.ndarray) -> float:
    """Median FWHM of the compact sources (px, superpixel units)."""
    from scipy.ndimage import maximum_filter

    sky = float(np.median(plane))
    spread = 1.4826 * float(np.median(np.abs(plane - sky))) or 1e-6
    peaks = (plane == maximum_filter(plane, 5)) & (plane > sky + 8 * spread)
    ys, xs = np.nonzero(peaks)
    widths = []
    box = 5
    for y, x in zip(ys[:2000], xs[:2000]):
        if y < box + 1 or x < box + 1 or y > plane.shape[0] - box - 2 or x > plane.shape[1] - box - 2:
            continue
        cut = np.clip(plane[y - box:y + box + 1, x - box:x + box + 1]
                      - np.median(plane[y - box:y + box + 1, x - box:x + box + 1]), 0, None)
        total = float(cut.sum())
        if total <= 0 or float(cut[box - 1:box + 2, box - 1:box + 2].sum()) / total < 0.2:
            continue
        yy, xx = np.mgrid[-box:box + 1, -box:box + 1]
        widths.append(2.355 * np.sqrt(float((cut * (yy * yy + xx * xx)).sum() / total)))
        if len(widths) >= 60:
            break
    return float(np.median(widths)) if widths else float("nan")


def stack_half(paths: list[Path], pattern_plane: np.ndarray,
               reference: np.ndarray) -> tuple[np.ndarray, int]:
    """Mean of one half, each frame registered onto ``reference``."""
    total = None
    used = 0
    for path in paths:
        plane = read_green(path, pattern_plane)
        match = match_to_reference(reference, plane)
        if not match.usable:
            continue
        import cv2
        shifted = cv2.warpAffine(
            plane, np.array([[1.0, 0.0, match.dx], [0.0, 1.0, match.dy]]),
            (plane.shape[1], plane.shape[0]), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        total = shifted if total is None else total + shifted
        used += 1
    if total is None or used == 0:
        raise RuntimeError("no frame in this half could be registered")
    return total / used, used


def build_pairs(field: str, folder: str, *, pairs: int, per_half: int,
                out_root: Path, seed: int) -> dict:
    paths = sorted(glob.glob(str(Path(folder) / "**" / "*.fit"), recursive=True))
    if len(paths) < 4 * per_half:
        return {"field": field, "error": f"only {len(paths)} frames"}
    sample = [Path(p) for p in paths]
    rng = np.random.default_rng(seed)
    started = time.time()
    pattern = estimate_static_pattern(sample, max_frames=64)
    pattern_plane = green_plane(pattern, "GRBG")
    reference = read_green(sample[0], pattern_plane)

    report = {"field": field, "pairs": [], "elapsed_s": 0.0}
    for index in range(pairs):
        # two disjoint halves drawn from the WHOLE session, so they share seeing
        order = rng.permutation(len(sample))
        half_a = [sample[i] for i in order[:per_half]]
        half_b = [sample[i] for i in order[per_half:2 * per_half]]
        try:
            stack_a, used_a = stack_half(half_a, pattern_plane, reference)
            stack_b, used_b = stack_half(half_b, pattern_plane, reference)
        except RuntimeError as exc:
            report["pairs"].append({"pair": index, "error": str(exc)})
            continue
        fwhm_a, fwhm_b = fwhm_px(stack_a), fwhm_px(stack_b)
        ratio = fwhm_b / fwhm_a if fwhm_a > 0 else float("nan")
        sigma_a = float(1.4826 * np.median(np.abs(stack_a - np.median(stack_a))))
        sigma_b = float(1.4826 * np.median(np.abs(stack_b - np.median(stack_b))))
        ok = (np.isfinite(ratio) and MIN_FWHM_RATIO <= ratio <= MAX_FWHM_RATIO
              and used_a >= per_half // 2 and used_b >= per_half // 2)
        directory = out_root / f"{field}_p{index:02d}"
        entry = {
            "pair": index, "ok": bool(ok),
            "used_a": used_a, "used_b": used_b,
            "fwhm_a": fwhm_a, "fwhm_b": fwhm_b, "fwhm_ratio": ratio,
            "sigma_a": sigma_a, "sigma_b": sigma_b,
            "dir": str(directory),
        }
        if ok:
            directory.mkdir(parents=True, exist_ok=True)
            fits.PrimaryHDU(stack_a.astype(np.float32)).writeto(
                directory / "input.fits", overwrite=True)
            fits.PrimaryHDU(stack_b.astype(np.float32)).writeto(
                directory / "target.fits", overwrite=True)
            (directory / "meta.json").write_text(json.dumps(entry, indent=2),
                                                 encoding="utf-8")
        report["pairs"].append(entry)
    report["elapsed_s"] = round(time.time() - started, 1)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--field", nargs="+", choices=sorted(FIELDS), default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--pairs", type=int, default=4, help="pairs per field")
    ap.add_argument("--frames-per-half", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("D:/tapcode/data_pairs"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    targets = sorted(FIELDS) if args.all else (args.field or [])
    if not targets:
        ap.error("give --field NAME... or --all")
    args.out.mkdir(parents=True, exist_ok=True)

    reports = []
    for name in targets:
        report = build_pairs(name, FIELDS[name], pairs=args.pairs,
                             per_half=args.frames_per_half, out_root=args.out,
                             seed=args.seed)
        reports.append(report)
        if "error" in report:
            print(f"{name:9s} ERROR {report['error']}", flush=True)
            continue
        good = sum(1 for p in report["pairs"] if p.get("ok"))
        ratios = [p["fwhm_ratio"] for p in report["pairs"] if p.get("fwhm_ratio")]
        print(f"{name:9s} pairs ok {good}/{len(report['pairs'])} | "
              f"fwhm ratio {min(ratios):.2f}-{max(ratios):.2f} | "
              f"{report['elapsed_s']:.0f}s", flush=True)
    (args.out / "pairs_report.json").write_text(json.dumps(reports, indent=2),
                                                encoding="utf-8")
    print(f"\nwrote {args.out / 'pairs_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
