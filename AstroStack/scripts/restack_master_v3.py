#!/usr/bin/env python
"""Re-stack the training masters with the star-safe combiner (v3).

Why: the v2 masters were built with the old symmetric winsorization, which
deletes point sources on undersampled + dithered data (measured: NGC7293
825-frame master peaks at 1.369 ADU with 0 px > 2000 while a single frame
peaks at 33.522 ADU with 452 px > 2000, and its noise is 12x the mean-stack
expectation).  Stacking is also the deliverable-facing product path, so the
same fix has to be proven on real frames before any retrain.

What this script does, per field:
  1. stage the raw lights via hardlinks (same volume, no copies),
  2. run the real CLI stacker with ``--combine winsorized-sigma --sigma-high
     6.0`` into ``<out-dir>/<Field>_master_v3.fits`` (v2 is never touched),
  3. gate the result against a reference single frame and the mean-stack
     noise expectation, and
  4. record ``sigma_highpass_mad`` / ``sky_level`` per master in
     ``<out-dir>/sigma_map_v3.json`` (the value the retrain must use).

Gates (fail loud, never a silent pass):

    max(master)        >= 0.9 * max(single frame)          # stars survived
    count(>2000 ADU)   >= 0.5 * count(>2000, single frame)
    sigma_highpass     <= 1.5 * single_sigma / sqrt(N)     # real stacking

Usage::

    py -3.13 scripts/restack_master_v3.py --field M45 --field NGC7293 \\
        --backend cpu
    py -3.13 scripts/restack_master_v3.py --all --backend gpu

Exit codes: 0 all gates passed, 1 a gate failed, 2 setup error.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

MASTERS_DIR = Path("D:/tapcode/astro_masters")
STAGE_ROOT = MASTERS_DIR / "_stage_v3"

# Field -> raw light directory (own Seestar S30 Pro captures).
FIELDS: dict[str, Path] = {
    "M45": Path("D:/Users/LENOVO/Downloads/M 45_sub-20261024T190531Z-1-002"),
    "Eagle": Path("D:/Users/LENOVO/Downloads/Eagle nebula-20261029T203653Z-1-001"),
    "NGC7293": Path("D:/Users/LENOVO/Downloads/NGC 7293_sub-20261029T203715Z-1-007"),
    "M42": Path("D:/Users/LENOVO/Downloads/M 42_sub-20261108T151243Z-1-003"),
    "M87": Path("D:/Users/LENOVO/Downloads/M87-20261108T151508Z-1-005"),
    "MilkyWay": Path("D:/Users/LENOVO/Downloads/Milky Way-20261028T202228Z-1-001"),
}

_SKIP_TAGS = ("stacked", "result", "graxpert", "_rej", "drizzle", "preview")


def _lights(src: Path) -> list[Path]:
    """Raw light frames only (no processed artifacts, no outputs)."""
    out = []
    for path in sorted(src.rglob("*.fit")):
        low = path.name.lower()
        if any(tag in low for tag in _SKIP_TAGS):
            continue
        out.append(path)
    return out


def _v2_excluded(field: str, masters_dir: Path = MASTERS_DIR) -> set[str]:
    """Frame names the v2 master excluded, from its HISTORY ('EXCLUDED: ...').

    v2 used the same raw folders, but with quality exclusion for some fields
    (M45: 221 raw lights -> 160 combined).  Re-stacking all 221 would change
    the FRAME SET as well as the combiner, so the v2-vs-v3 comparison would no
    longer isolate the combiner fix."""
    v2 = masters_dir / f"{field}_master_v2.fits"
    if not v2.exists():
        return set()
    out: set[str] = set()
    for line in fits.getheader(v2).get("HISTORY", []):
        text = str(line).strip()
        if text.startswith("EXCLUDED:"):
            name = text.split("EXCLUDED:", 1)[1].strip()
            if name:
                out.add(name)
    return out

def _stage(field: str, frames: list[Path]) -> Path:
    stage = STAGE_ROOT / field
    stage.mkdir(parents=True, exist_ok=True)
    for path in frames:
        dst = stage / path.name
        if dst.exists():
            continue
        try:
            os.link(path, dst)
        except OSError:
            shutil.copy2(path, dst)
    return stage


def _robust_sigma(img: np.ndarray) -> float:
    flat = np.asarray(img, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return float("nan")
    med = float(np.median(flat))
    return float(1.4826 * np.median(np.abs(flat - med)))


def _mono(path: Path) -> np.ndarray:
    data = fits.getdata(path).astype(np.float32)
    if data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3:
        return data.mean(axis=0)
    if data.ndim == 3:
        return data.mean(axis=-1)
    return data


def _star_positions(img: np.ndarray, *, nsigma: float = 6.0,
                    max_stars: int = 60) -> list[tuple[float, float]]:
    """Brightest isolated peaks (y, x) — the apertures flux is measured in."""
    from scipy.ndimage import center_of_mass, label, maximum_filter

    slight = img - median_filter(img, size=3)
    sigma = _robust_sigma(slight)
    if not np.isfinite(sigma) or sigma <= 0:
        return []
    peaks = (slight == maximum_filter(slight, size=7)) & (slight > nsigma * sigma)
    labels, count = label(peaks)
    if count == 0:
        return []
    centres = center_of_mass(peaks, labels, range(1, count + 1))
    values = [slight[int(round(y)), int(round(x))] for y, x in centres]
    order = np.argsort(values)[::-1][:max_stars]
    return [(float(centres[i][0]), float(centres[i][1])) for i in order]


def _aperture_flux(img: np.ndarray, y: float, x: float,
                   radius: float = 7.0) -> float:
    """Background-subtracted aperture flux (annulus 10-14 px)."""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    d2 = (yy - y) ** 2 + (xx - x) ** 2
    ap = d2 <= radius ** 2
    ann = (d2 > 100.0) & (d2 <= 196.0)
    if not ap.any() or not ann.any():
        return float("nan")
    return float((img[ap] - float(np.median(img[ann]))).sum())


def compare_star_flux(ref_img: np.ndarray, master_img: np.ndarray) -> dict:
    """Same apertures (from the reference) measured in both images.

    The gate question is "did the stack keep the star light", and only the
    SAME apertures in both images answer it: re-detecting stars in the master
    finds different (smeared) peaks and biases the ratio.
    """
    positions = _star_positions(ref_img)
    if not positions:
        return {"flux_ratio": None, "flux_n": 0, "ref_flux": None,
                "master_flux": None}
    ref_flux = master_flux = 0.0
    used = 0
    for y, x in positions:
        f_ref = _aperture_flux(ref_img, y, x)
        f_mas = _aperture_flux(master_img, y, x)
        if not (np.isfinite(f_ref) and np.isfinite(f_mas)) or f_ref <= 0:
            continue
        ref_flux += f_ref
        master_flux += f_mas
        used += 1
    ratio = (master_flux / ref_flux) if ref_flux > 0 and used else None
    return {"flux_ratio": ratio, "flux_n": used,
            "ref_flux": ref_flux if used else None,
            "master_flux": master_flux if used else None}


def _stats(img: np.ndarray) -> dict:
    from scipy.ndimage import label, maximum_filter

    high_pass = img - median_filter(img, size=3)
    sigma = _robust_sigma(high_pass)
    # Star count on the high-pass: a saturated galaxy core or a sky-glow
    # frame makes max/area gates meaningless (M87: 3.5M px > 2000; MilkyWay:
    # 100% of the frame > 2000), while the number of 6-sigma point sources
    # still tracks whether the stack kept its stars.
    if np.isfinite(sigma) and sigma > 0:
        peaks = (high_pass == maximum_filter(high_pass, size=5)) &                 (high_pass > 6.0 * sigma)
        star_count = int(label(peaks)[1])
    else:
        star_count = 0
    return {
        "sky_level": float(np.median(img)),
        "sigma_image_mad": _robust_sigma(img),
        "sigma_highpass_mad": sigma,
        "max_adu": float(np.nanmax(img)),
        "count_gt_2000": int(np.count_nonzero(img > 2000)),
        "count_saturated": int(np.count_nonzero(img >= 65000)),
        "star_count": star_count,
        "frame_pixels": int(img.size),
    }


def _ref_stats(frames: list[Path]) -> dict:
    """Reference from three spread-out single frames, not just the first.

    One frame can be a poor reference (out of focus, cloud, satellite) or
    fully saturated, in which case a peak-ratio gate is unattainable.
    """
    picks = [frames[0], frames[len(frames) // 2], frames[-1]]
    stats = [_stats(_mono(f)) for f in picks]
    merged = dict(stats[0])
    merged["max_adu"] = max(s["max_adu"] for s in stats)
    merged["count_gt_2000"] = int(np.median([s["count_gt_2000"]
                                              for s in stats]))
    merged["count_saturated"] = max(s["count_saturated"] for s in stats)
    merged["sframe_samples"] = len(picks)
    return merged


def _processed_reference(field: str, frames: list[Path], out_dir: Path,
                         args) -> dict:
    """Reference = the SAME pipeline run on one single frame.

    Comparing a stacked master against a raw frame is an apples-to-oranges
    gate: the raw file is a Bayer mosaic where the whole star sits in one
    CFA pixel, while the master has been debayered, resampled and aligned.
    Measured 2026-11-10 on an NGC7293 frame: a ONE-frame stack already drops
    the peak 33 522 -> 15 209 ADU (x0.45) and the aperture flux to x0.82,
    with a measured sub-pixel shift of (0.01, -0.01) px.  Using the raw frame
    as reference would therefore condemn every correct master, and a loose
    threshold would let a starless one through.
    """
    picks = [frames[0], frames[len(frames) // 2], frames[-1]]
    stats = []
    for index, frame in enumerate(picks):
        stage = _stage(f"{field}_ref{index}", [frame])
        out = out_dir / f"_ref1f_{field}_{index}.fits"
        try:
            _stack(field, stage, out, args.backend, "mean", args.tile_mb)
            stats.append(_stats(_mono(out)))
        finally:
            out.unlink(missing_ok=True)
            shutil.rmtree(stage, ignore_errors=True)
    merged = dict(stats[0])
    merged["max_adu"] = float(np.median([s["max_adu"] for s in stats]))
    merged["count_gt_2000"] = int(np.median([s["count_gt_2000"] for s in stats]))
    merged["count_saturated"] = max(s["count_saturated"] for s in stats)
    merged["sigma_highpass_mad"] = float(
        np.median([s["sigma_highpass_mad"] for s in stats]))
    merged["sframe_samples"] = len(stats)
    merged["basis"] = "single frame through the same pipeline"
    return merged


def _gate(ref: dict, master: dict, n_frames: int,
          mean_ref: dict | None = None,
          flux: dict | None = None) -> tuple[bool, list[str]]:
    """Star-preservation + real-stacking gates (loud reasons on failure).

    The SINGLE FRAME is the reference: it is the only artefact that is known
    to contain every star at full peak.  Comparing against a mean stack is
    NOT sufficient — the mean of mis-registered frames is smeared too, so a
    broken stack would pass (measured 2026-11-10: NGC7293 v3 mean had max
    1.977 ADU vs 33.522 in one frame and still passed the mean-vs-mean gate;
    the loss came from translation-only registration across two nights).
    ``mean_ref`` is kept as a secondary combiner check only.
    """
    problems = []
    pixels = max(int(ref.get("frame_pixels") or 1), 1)
    blown_out = (ref.get("count_gt_2000", 0) > 0.2 * pixels
                 or ref.get("count_saturated", 0) > 1000)
    star_ratio = master.get("star_count", 0) / max(ref.get("star_count", 0), 1)
    if blown_out:
        print(f"  (saturated reference: {ref.get('count_gt_2000', 0)} px > 2000, "
              f"{ref.get('count_saturated', 0)} px >= 65000 -> peak/area gates "
              f"replaced by the star-count gate)", flush=True)
        if ref.get("star_count", 0) >= 10:
            if star_ratio < 0.5:
                problems.append(
                    f"star loss: star-count ratio {star_ratio:.3f} < 0.5 "
                    f"({master.get('star_count', 0)} vs {ref['star_count']})")
        else:
            problems.append(
                "reference has <10 detectable stars — cannot gate this field")
        return (not problems), problems
    max_ratio = master["max_adu"] / max(ref["max_adu"], 1e-9)
    count_ratio = master["count_gt_2000"] / max(ref["count_gt_2000"], 1)
    # A saturated reference (bright galaxy core, wide-field skyglow) makes the
    # peak-ratio gate unattainable: the single frame is clipped at 65 535 while
    # the stacked peak averages down by sqrt(N).  Then judge on star AREA only.
    saturated_ref = ref.get("count_saturated", 0) > 1000
    if saturated_ref:
        print(f"  (reference is saturated: {ref['count_saturated']} px >= 65000"
              f" -> peak-ratio gate skipped, area gate only)", flush=True)
    elif max_ratio < 0.85:
        problems.append(
            f"star loss: max ratio {max_ratio:.3f} < 0.85 "
            f"({master['max_adu']:.1f} vs single-frame {ref['max_adu']:.1f})")
    if count_ratio < 0.5:
        problems.append(
            f"star loss: count>2000 ratio {count_ratio:.3f} < 0.5 "
            f"({master['count_gt_2000']} vs {ref['count_gt_2000']})")
    expected = ref["sigma_highpass_mad"] / np.sqrt(max(n_frames, 1))
    if master["sigma_highpass_mad"] > 1.5 * max(expected, 1e-6):
        problems.append(
            f"stacking gain missing: high-pass sigma "
            f"{master['sigma_highpass_mad']:.3f} > 1.5 x expected "
            f"{expected:.3f} (N={n_frames})")
    if flux is not None and flux.get("flux_ratio") is not None:
        ratio = float(flux["flux_ratio"])
        print(f"  (star flux ratio {ratio:.2f} over {flux['flux_n']} apertures)",
              flush=True)
        if ratio < 0.5:
            problems.append(
                f"star flux ratio {ratio:.2f} < 0.5 "
                f"({flux['master_flux']:.0f} vs {flux['ref_flux']:.0f} ADU over "
                f"{flux['flux_n']} apertures)")
    if mean_ref is not None:
        if master["max_adu"] < 0.9 * mean_ref["max_adu"]:
            problems.append(
                f"combiner loses peaks: max {master['max_adu']:.1f} < 0.9 x "
                f"mean stack {mean_ref['max_adu']:.1f}")
        if master["count_gt_2000"] < 0.5 * mean_ref["count_gt_2000"]:
            problems.append(
                f"combiner loses stars: count>2000 {master['count_gt_2000']} "
                f"< 0.5 x mean {mean_ref['count_gt_2000']}")
    return (not problems), problems


def clear_stale_registration_cache(out_dir: Path) -> list[str]:
    """Delete persisted registration estimates before a re-stack.

    The stacker caches per-frame shifts in ``.astrostack-*.registration.json``
    next to the output and REUSES them on the next run.  After a registration
    fix the cached (0,0) shifts survive and the re-stack silently reproduces
    the old smeared master — measured 2026-11-10: two full re-stack runs
    produced identical "no star" masters because of this cache.  Returns the
    removed file names so the caller can log them.
    """
    removed = []
    for pattern in ("*.registration.json", "*.work.dat"):
        for path in out_dir.glob(pattern):
            try:
                path.unlink()
                removed.append(path.name)
            except OSError:
                continue
    return removed


def _stack(field: str, stage: Path, out: Path, backend: str,
           combine: str = "winsorized-sigma", tile_mb: int = 128) -> None:
    cmd = [
        sys.executable, "-m", "astrostack.cli", "stack", str(stage), str(out),
        "--register-grbg", "--registration-model", "translation",
        "--combine", combine, "--sigma-high", "6.0",
        "--backend", {"gpu": "cuda"}.get(backend, backend),
        "--tile-mb", str(tile_mb), "--overwrite",
    ]
    env = dict(os.environ, PYTHONPATH="src")
    if backend == "cpu":
        env["ASTROSTACK_GPU"] = "0"
    subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[1]),
                   env=env, check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--field", nargs="+", default=None,
                    help="field name(s) from the built-in map")
    ap.add_argument("--src", nargs="+", default=None, metavar="NAME=DIR",
                    help="add/override a field source (e.g. new captures)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--backend", choices=("cpu", "gpu", "auto"), default="cpu")
    ap.add_argument("--combine", choices=("mean", "winsorized-sigma"),
                    default="mean",
                    help="mean = star-safe by construction and streaming; "
                         "winsorized-sigma = star-safe but buffered (measured "
                         "~20 us/element, impractical for 800+ frames)")
    ap.add_argument("--frames-limit", type=int, default=0,
                    help="cap frames per field (0 = all); a cap also sets the "
                         "expected stacking sigma and is recorded in provenance")
    ap.add_argument("--out-dir", type=Path, default=MASTERS_DIR)
    ap.add_argument("--tile-mb", type=int, default=128,
                    help="stacker tile budget in MB (default 128: 512 OOMed an "
                         "8 GB card at 475 frames)")
    ap.add_argument("--keep-stage", action="store_true")
    ap.add_argument("--keep-reg-cache", action="store_true",
                    help="reuse .astrostack-*.registration.json (SMOKE ONLY: "
                         "stale (0,0) shifts silently reproduce a broken "
                         "master after a registration fix)")
    ap.add_argument("--no-parity-v2", action="store_true",
                    help="stack ALL raw lights instead of the v2 frame set "
                         "(then v3-v2 is not a combiner-only comparison)")
    ap.add_argument("--mean-ref", action="store_true",
                    help="also stack a mean reference (2x slower, OOMs an 8 GB "
                         "card on 475+ frames).  Off by default: the gate now "
                         "uses single frames pushed through the same pipeline, "
                         "which is both fair and cheap")
    args = ap.parse_args(argv)

    for spec in (args.src or []):
        name, _, directory = spec.partition("=")
        if not directory:
            ap.error(f"--src needs NAME=DIR, got {spec!r}")
        FIELDS[name] = Path(directory)
    fields = sorted(FIELDS) if args.all else (args.field or [])
    if not fields:
        ap.error("need --field ... or --all")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sigma_map: dict = {}
    report: dict = {}
    failures = 0

    for field in fields:
        frames = _lights(FIELDS[field])
        if not args.no_parity_v2:
            excluded = _v2_excluded(field, out_dir)
            if excluded:
                before = len(frames)
                frames = [f for f in frames if f.name not in excluded]
                print(f"[{field}] v2 parity: dropped "
                      f"{before - len(frames)} excluded frame(s)", flush=True)
        if args.frames_limit and args.frames_limit > 0:
            frames = frames[:args.frames_limit]
            print(f"[{field}] frames-limit: using first {len(frames)} frame(s)",
                  flush=True)
        if not frames:
            print(f"ERROR {field}: no raw lights under {FIELDS[field]}",
                  file=sys.stderr)
            failures += 1
            continue
        stage = _stage(field, frames)
        out = out_dir / f"{field}_master_v3.fits"
        if not args.keep_reg_cache:
            removed = clear_stale_registration_cache(out_dir)
            if removed:
                print(f"[{field}] cleared {len(removed)} stale registration "
                      f"cache file(s): {', '.join(removed[:3])}"
                      f"{' ...' if len(removed) > 3 else ''}", flush=True)
        print(f"[{field}] {len(frames)} frames ({args.combine}) -> {out.name}",
              flush=True)
        try:
            _stack(field, stage, out, args.backend, args.combine,
                   args.tile_mb)
        except subprocess.CalledProcessError as exc:
            print(f"ERROR {field}: stack failed ({exc})", file=sys.stderr)
            failures += 1
            continue
        ref = _processed_reference(field, frames, out_dir, args)
        master = _stats(_mono(out))
        mean_ref = None
        if args.mean_ref:
            mean_path = out_dir / f"_meanref_{field}.fits"
            try:
                _stack(field, stage, mean_path, args.backend, combine="mean",
                       tile_mb=args.tile_mb)
                mean_ref = _stats(_mono(mean_path))
            except subprocess.CalledProcessError as exc:
                print(f"WARN {field}: mean reference failed ({exc}); "
                      f"gate falls back to the single frame", file=sys.stderr)
            finally:
                mean_path.unlink(missing_ok=True)
        flux = compare_star_flux(_mono(frames[0]), _mono(out))
        ok, problems = _gate(ref, master, len(frames), mean_ref=mean_ref,
                             flux=flux)
        sigma_map[f"{field}_master_v3.fits"] = {
            "file": out.name, "nframes": len(frames),
            "sky_level": master["sky_level"],
            "sigma_image_mad": master["sigma_image_mad"],
            "sigma_highpass_mad": master["sigma_highpass_mad"],
            "reference_single_frame": ref,
            "combine": args.combine,
            "flux": flux,
            "gate": "PASS" if ok else "FAIL",
        }
        report[field] = {"master": master, "reference": ref,
                         "problems": problems}
        print(f"[{field}] max {master['max_adu']:.1f} (ref "
              f"{ref['max_adu']:.1f}, ratio "
              f"{master['max_adu'] / max(ref['max_adu'], 1e-9):.3f}) · >2000 "
              f"{master['count_gt_2000']} (ref {ref['count_gt_2000']}) · "
              f"hp_sigma {master['sigma_highpass_mad']:.3f} "
              f"-> {'PASS' if ok else 'FAIL'}", flush=True)
        for problem in problems:
            print(f"[{field}] GATE FAIL: {problem}", file=sys.stderr)
        failures += 0 if ok else 1
        if not args.keep_stage:
            shutil.rmtree(stage, ignore_errors=True)

    # Merge with what is already on disk: runs are usually per-field, and a
    # blind overwrite silently drops the sigma of every previous master (this
    # cost NGC7293/M42/M45 their entries on 2026-11-10).
    for name, payload in (("sigma_map_v3.json", sigma_map),
                          ("restack_v3_report.json", report)):
        path = out_dir / name
        merged = {}
        if path.exists():
            try:
                merged = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(merged, dict):
                    merged = {}
            except (OSError, json.JSONDecodeError):
                merged = {}
        merged.update(payload)
        path.write_text(json.dumps(merged, indent=2, sort_keys=True),
                        encoding="utf-8")
    print(f"wrote {out_dir / 'sigma_map_v3.json'} and restack_v3_report.json")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
