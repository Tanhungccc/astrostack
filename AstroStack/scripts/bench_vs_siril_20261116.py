"""Card 50 harness: run Siril and AstroStack on the same frames, measure both.

The product claim (user, 2026-11-16) is *one command, no knobs, an image
measurably better than Siril on the same data*.  This script is the measuring
stick: it feeds one directory of light frames to both pipelines at their own
defaults, then computes the card-50 matrix on each master with the pure core in
``astrostack.qc.beauty_metrics``.

It deliberately prints a matrix, never a verdict: the weighting that turns eight
numbers into one score is an open user decision (card 50 §7).

Fairness rules implemented here (read card 50 §2 before quoting any number):

* both pipelines get their own default recipe; only rejection (sigma 3/3) and
  normalization class (additive-with-scale / IKSS) are pinned identical, because
  they change photometry;
* geometry/noise metrics are measured on a **green-referenced plane built without
  interpolation** (our RGB master -> green channel; Siril's CFA master -> mean of
  the two green photosites), so neither side banks a demosaicing win;
* colour metrics on the Siril side are computed after debayering its mosaic with
  **our** debayerer, labelled ``colour_condition`` in the JSON;
* SNR is normalised by sqrt(accepted exposure), so silently dropping frames
  cannot buy a noise win.

Refusals are loud: no ``siril-cli`` -> ``SIRIL_UNAVAILABLE`` and exit 3, with no
partial comparison written.

Reproduce
---------
    PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/bench_vs_siril_20261116.py \
        --name helix_lp --frames "bench_siril/in/Light_NGC 7293_10.0s_LP_*.fit" \
        --max-frames 20 --work C:/Users/LENOVO/AppData/Local/Temp/bench50 \
        --json reports/research_20261106/50_headtohead_helix_lp.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SIRIL_SCRIPT = """requires 1.2.6
cd "{work}"
link {seq}
register {seq} -2pass
cd "{work}"
seqapplyreg {seq}
cd "{work}"
stack r_{seq} rej 3 3 -norm=addscale -out=stacked
"""

DEFAULT_SIRIL_WINDOWS = r"C:/Program Files/Siril/bin/siril-cli.exe"


def find_siril(explicit: str | None) -> Path:
    """Locate the Siril console binary; refuse rather than compare against nothing."""
    candidates = [explicit] if explicit else []
    candidates += [shutil.which("siril-cli"), shutil.which("siril")]
    if platform.system() == "Windows":
        candidates.append(DEFAULT_SIRIL_WINDOWS)
    for item in candidates:
        if item and Path(item).exists():
            return Path(item)
    raise SystemExit(
        "SIRIL_UNAVAILABLE: siril-cli not found (tried: "
        + ", ".join(str(c) for c in candidates if c)
        + "). Pass --siril-bin <path>; no partial comparison is written.")


def select_homogeneous(paths: list[Path], max_frames: int, offset: int = 0
                     ) -> tuple[list[Path], float, int]:
    """Longest run of **equal-exposure** frames, capped at ``max_frames``.

    Both stacks reject mixed exposure -- ours loudly (``fused: light exposure
    mismatch … Exposure normalization is not implemented``, measured 2026-11-16 on
    the NGC 7023 folder, which mixes 10 s and 20 s) and Siril's registration
    collapses on it too.  Feeding a mixed sequence would compare two failures, so
    the harness restricts itself to one exposure class and says which.
    """
    from astropy.io import fits

    groups: dict[float, list[Path]] = {}
    for path in paths:
        try:
            with fits.open(path, memmap=False) as hdul:
                header = hdul[0].header
            exposure = float(header.get("EXPTIME") or header.get("INTERVAL") or 0.0)
        except Exception:  # noqa: BLE001 - unreadable file: skip, say so later
            continue
        groups.setdefault(round(exposure, 3), []).append(path)
    if not groups:
        raise SystemExit("NO_READABLE_FRAMES: every candidate failed to open")
    exposure = max(groups, key=lambda key: len(groups[key]))
    bucket = groups[exposure]
    return bucket[offset:offset + max_frames], float(exposure), len(paths)


def read_frames(paths: list[Path]) -> tuple[float, float, str]:
    """(exposure per frame s, saturation ceiling ADU, CFA pattern) from headers."""
    from astropy.io import fits

    from astrostack.fits_io import detect_cfa_pattern

    with fits.open(paths[0], memmap=False) as hdul:
        header = hdul[0].header
        data = hdul[0].data
    exposure = float(header.get("EXPTIME") or header.get("INTERVAL") or 1.0)
    ceiling = 0.0
    for key in ("SATURATE", "MAXLIN", "HIERARCH MAXPixelValue"):
        value = header.get(key)
        if value:
            ceiling = float(value)
            break
    if not ceiling and data is not None:
        ceiling = float(np.nanmax(data)) if np.isfinite(data).any() else 0.0
    pattern = detect_cfa_pattern(header) or "GRBG"
    return exposure, ceiling, str(pattern)


def _frame_identity(frames: list[Path]) -> str:
    """Stable fingerprint of a frame set (name + size + mtime), for reuse guards."""
    import hashlib

    h = hashlib.sha256()
    for f in frames:
        st = f.stat()
        h.update(f"{f.name}|{st.st_size}|{int(st.st_mtime_ns)}\n".encode())
    return h.hexdigest()[:16]


def run_siril(siril_bin: Path, frames: list[Path], work: Path, reuse: bool
              ) -> tuple[Path | None, float, str]:
    """Scripted Siril workflow; returns (master | None, wall seconds, log tail).

    A Siril failure is **data, not a crash**: on 2026-11-16 its asterism matcher
    (``atFindTrans``) refused the NGC 7023 field entirely ("Cannot perform star
    matching … Image 20 skipped"), so the harness records the failure and keeps
    measuring our side.  ``master is None`` then appears in the JSON as
    ``siril_status: failed`` -- which is itself a result worth having.
    """
    seq_dir = work / "seq"
    master = seq_dir / "stacked.fit"
    manifest = seq_dir / "frames.identity.json"
    identity = _frame_identity(frames)
    if reuse:
        if master.exists():
            # A cached master may only be reused if it was produced from THESE
            # frames.  Measured 2026-11-16: with a shared work dir, --reuse-siril
            # silently compared three other fields against the Helix LP Siril
            # master -- the card-47 stale-master class of bug, in our own harness.
            if not manifest.exists():
                raise SystemExit(
                    f"refusing to reuse {master}: no identity manifest next to it "
                    f"(written by a run older than this check).  Re-run without "
                    f"--reuse-siril, or point --work at a field-specific directory."
                )
            cached = json.loads(manifest.read_text(encoding="utf-8"))
            if cached.get("identity") != identity:
                raise SystemExit(
                    f"refusing to reuse {master}: it was built from a DIFFERENT "
                    f"frame set (cached {cached.get('n_frames')} frames, "
                    f"{cached.get('identity')[:12]}\u2026 vs current "
                    f"{len(frames)} frames, {identity[:12]}\u2026).  Siril numbers "
                    f"from another field are not a benchmark, they are a trap."
                )
            return master, 0.0, f"reused existing {master} (identity verified)"
        return None, 0.0, (
            f"--reuse-siril requested but {master} does not exist yet; run once "
            f"without --reuse-siril"
        )
    if seq_dir.exists():
        shutil.rmtree(seq_dir)
    seq_dir.mkdir(parents=True)
    # Inputs are copied under a prefix that cannot be mistaken for the sequence
    # itself: ``link <seq>`` writes ``<seq>_00001.fit`` into the same directory,
    # and an input named like the sequence makes Siril's loader refuse the run
    # ("doesn't start at the frame number 0 with the specified fixed size
    # index") -- measured 2026-11-16.
    for index, frame in enumerate(frames):
        shutil.copyfile(frame, seq_dir / f"raw_{index:05d}.fit")
    script = work / "bench.ssf"
    script.write_text(SIRIL_SCRIPT.format(work=seq_dir.as_posix(), seq="seq"),
                      encoding="utf-8")
    started = time.perf_counter()
    proc = subprocess.run([str(siril_bin), "-d", str(seq_dir), "-s", str(script)],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=3600)
    elapsed = time.perf_counter() - started
    log = ((proc.stdout or "") + "\n" + (proc.stderr or ""))
    flat = log.replace("\r", "\n")
    reasons = [line.strip() for line in flat.split("\n")
               if any(word in line for word in
                      ("Cannot perform", "failed", "Error in line", "invalid"))]
    if proc.returncode != 0 or not master.exists():
        return None, elapsed, " | ".join(reasons[-4:]) or log[-400:]
    manifest.write_text(json.dumps({
        "identity": identity,
        "n_frames": len(frames),
        "first": frames[0].name,
        "last": frames[-1].name,
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=1), encoding="utf-8")
    return master, elapsed, " | ".join(reasons[-3:]) or "ok"


def run_astrostack(frames: list[Path], out_dir: Path, extra: list[str]) -> tuple[Path, float, int, str]:
    """Our pipeline at its own defaults; returns (master, seconds, frames used, log tail)."""
    in_dir = out_dir / "in"
    if in_dir.exists():
        shutil.rmtree(in_dir)
    in_dir.mkdir(parents=True)
    for frame in frames:
        shutil.copyfile(frame, in_dir / frame.name)
    master = out_dir / "ours.fit"
    cmd = [sys.executable, "-m", "astrostack.cli", "stack", str(in_dir), str(master),
           "--register", "--registration-model", "translation",
           # card 142 §: the fairness pin must be IMPLEMENTED -- without
           # --combine the CLI defaults to "mean" while Siril runs "rej 3 3",
           # so "rejection pinned identical" was only a promise (measured:
           # STACKMTH=MEAN on the master).  sigma-clip @3/3 == rej 3 3 class.
           "--combine", "sigma-clip",
           "--sigma-low", "3", "--sigma-high", "3", "--normalize", "addscale",
           "--engine", "auto", "--overwrite", *extra]
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
               PYTHONUTF8="1")
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, timeout=3600)
    elapsed = time.perf_counter() - started
    if proc.returncode != 0 or not master.exists():
        tail = (proc.stdout or "")[-1500:] + "\n" + (proc.stderr or "")[-1500:]
        raise SystemExit(f"ASTROSTACK_UNAVAILABLE: rc={proc.returncode}\n{tail}")
    from astropy.io import fits

    with fits.open(master, memmap=False) as hdul:
        used = int(hdul[0].header.get("NSTACK") or 0)
        norm = str(hdul[0].header.get("REGMETH") or "")
    return master, elapsed, used, f"{(proc.stderr or '')[-300:]} | REGMETH={norm}"


def load_master(path: Path) -> np.ndarray:
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        return np.asarray(hdul[0].data, dtype=np.float32)


def debayer_for_metrics(mosaic: np.ndarray, pattern: str) -> np.ndarray:
    """Colour-conditioned RGB for a CFA master, using our debayerer (card 50 §2.4)."""
    from astrostack.cfa import convert_pattern_to_grbg, debayer_any_pattern

    grbg = convert_pattern_to_grbg(mosaic, pattern) if pattern.upper() != "GRBG" else mosaic
    rgb = debayer_any_pattern(grbg, "GRBG")       # returns (H,W,3)
    return np.asarray(rgb, dtype=np.float32)


def measure_side(path: Path, *, pattern: str, ceiling: float, exposure_total: float,
                 frames_kept: int, frames_in: int, knobs: int) -> dict:
    """Measure one master at **full sampling**, so both sides are comparable.

    Our master is bilinear-debayered RGB (header ``DEBAYER=BILINEAR``), so a CFA
    master from Siril is put through the *same* bilinear debayer before any
    pixel-scale metric.  The green-mean plane (half sampling, no interpolation) is
    kept only as a within-CFA diagnostic — comparing it against a full-resolution
    plane is what produced the bogus first-run table on 2026-11-16.
    """
    from astrostack.qc.beauty_metrics import measure_master

    data = load_master(path)
    kwargs = dict(exposure_s=exposure_total, ceiling=ceiling or None,
                  frames_kept=frames_kept,
                  frames_dropped=max(0, frames_in - frames_kept),
                  knobs_touched=knobs)
    if data.ndim == 2:
        rgb = debayer_for_metrics(data, pattern)
        out = measure_master(rgb, **kwargs).as_dict()
        out["layout"] = "cfa_mosaic -> bilinear RGB (same debayer as ours)"
        diagnostic = measure_master(data, pattern=pattern).as_dict()
        out["green_mean_diagnostic"] = {k: diagnostic.get(k)
                                       for k in ("fwhm_px", "elongation", "n_stars")}
        out["colour_condition"] = "debayered with astrostack.cfa (card 50 §2.3)"
    else:
        out = measure_master(data, **kwargs).as_dict()
        out["layout"] = "rgb"
    out["shape"] = list(np.shape(data))
    out["master"] = str(path)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Head-to-head harness (card 50)")
    ap.add_argument("--frames", required=True, help="glob of light frames")
    ap.add_argument("--name", default="field")
    ap.add_argument("--max-frames", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0,
                    help="skip N frames of the chosen exposure class (the first 20 "
                         "of the 825-frame Helix session are the same files as "
                         "bench_siril/in, so compare a different slice)")
    ap.add_argument("--work", default="", help="scratch dir (default: temp)")
    ap.add_argument("--siril-bin", default=None)
    ap.add_argument("--pattern", default=None, help="override CFA pattern")
    ap.add_argument("--reuse-siril", action="store_true",
                    help="keep an existing seq/stacked.fit instead of re-running Siril")
    ap.add_argument("--engine", default="auto", choices=("auto", "tiled", "fused"))
    ap.add_argument("--tile-mb", default="128")
    ap.add_argument("--json", default="", help="write the matrix here")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra flags for our CLI (each one is counted in knobs_touched)")
    args = ap.parse_args()

    paths = sorted(Path(p) for p in glob.glob(args.frames))
    if len(paths) < 3:
        print(f"need >= 3 frames, found {len(paths)}", file=sys.stderr)
        return 2
    paths, exposure, n_seen = select_homogeneous(paths, args.max_frames,
                                                 args.offset)
    if len(paths) < 3:
        print(f"no exposure class with >= 3 frames (found {len(paths)})",
              file=sys.stderr)
        return 2
    # Field-specific scratch dir: a shared one is how --reuse-siril came to
    # compare three fields against one cached Siril master (see run_siril).
    default_work = os.path.join(os.environ.get("TEMP", "/tmp"), "bench50",
                               re.sub(r"[^A-Za-z0-9_.-]+", "_", args.name))
    work = Path(args.work or default_work)
    work.mkdir(parents=True, exist_ok=True)

    _, ceiling, detected = read_frames(paths)
    pattern = (args.pattern or detected).upper()
    total_exposure = exposure * len(paths)

    print(f"[{args.name}] {len(paths)} of {n_seen} frames x {exposure:g}s "
          f"(single exposure class), pattern={pattern}, ceiling={ceiling:g}",
          flush=True)
    siril_bin = find_siril(args.siril_bin)
    siril_master, siril_secs, siril_note = run_siril(siril_bin, paths, work,
                                                     args.reuse_siril)
    if siril_master is None:
        print(f"  siril   : {siril_secs:6.1f}s FAILED -> {siril_note[:220]}",
              flush=True)
    else:
        print(f"  siril   : {siril_secs:6.1f}s -> {siril_master.name}", flush=True)
    our_master, our_secs, our_kept, our_note = run_astrostack(
        paths, work / "ours", ["--engine", args.engine, "--tile-mb", args.tile_mb,
                               *args.extra])
    print(f"  astrostack: {our_secs:5.1f}s -> {our_master.name} (NSTACK={our_kept})",
          flush=True)

    sides = {
        "astrostack": measure_side(our_master, pattern=pattern, ceiling=ceiling,
                                   exposure_total=total_exposure,
                                   frames_kept=our_kept or len(paths),
                                   frames_in=len(paths), knobs=len(args.extra)),
    }
    if siril_master is not None:
        sides["siril"] = measure_side(
            siril_master, pattern=pattern, ceiling=ceiling,
            exposure_total=total_exposure, frames_kept=len(paths),
            frames_in=len(paths), knobs=0)
    else:
        sides["siril"] = {"siril_status": "failed",
                          "failure": siril_note[:600],
                          "wall_s": round(siril_secs, 1)}
    report = {
        "card": "50",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "field": args.name,
        "frames": args.frames,
        "frames_seen": n_seen,
        "frames_used": len(paths),
        "exposure_s_per_frame": exposure,
        "cfa_pattern": pattern,
        "ceiling_adu": ceiling,
        "siril_version": subprocess.run([str(siril_bin), "--version"],
                                        capture_output=True, text=True,
                                        encoding="utf-8",
                                        errors="replace").stdout.strip(),
        "timings_s": {"siril": round(siril_secs, 1),
                      "astrostack": round(our_secs, 1)},
        "recipes": {
            "siril": "link -> register -2pass -> seqapplyreg -> stack rej 3 3 "
                     "-norm=addscale",
            "astrostack": "stack --register --registration-model translation "
                          "--combine sigma-clip "
                          f"--sigma-low 3 --sigma-high 3 --normalize addscale "
                          f"--engine {args.engine} --tile-mb {args.tile_mb}",
        },
        "notes": {"siril": siril_note[-300:], "astrostack": our_note[-300:]},
        "metrics": sides,
        "verdict": None,
        "verdict_reason": "weights for a composite score are an open user decision "
                          "(card 50 §7); this harness reports the matrix only.",
    }
    text = json.dumps(report, indent=1)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")
        print(f"wrote {args.json}")
    print("\n--- matrix (no verdict; card 50 §7) ---")
    if sides["siril"].get("siril_status") == "failed":
        print("  Siril produced no master on this field -- its asterism matcher "
              f"failed:\n    {siril_note[:300]}")
        print("  (recorded in the JSON; our side is still measured.)")
        return 0
    keys = ("fwhm_px", "fwhm_se", "elongation", "n_stars", "snr_per_sqrt_s",
            "delta_e_sky", "hot_residue", "bg_gradient", "bg_gradient_pct",
            "sky_level", "nan_fraction", "frames_kept", "frames_dropped",
            "knobs_touched")
    print(f"{'metric':24s} {'siril':>14s} {'astrostack':>14s}")
    for key in keys:
        left, right = sides["siril"].get(key), sides["astrostack"].get(key)
        def fmt(value):
            if isinstance(value, float):
                return f"{value:.4f}"
            return "—" if value is None else str(value)
        print(f"{key:24s} {fmt(left):>14s} {fmt(right):>14s}")
    for side, block in sides.items():
        if block.get("notes"):
            print(f"  notes[{side}]: {block['notes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
