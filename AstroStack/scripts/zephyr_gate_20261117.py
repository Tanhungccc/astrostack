"""ZEPHYR acceptance gate on real frames (card 04 §7.4, 2026-11-17).

Runs the gate the product must clear before ANY "beats Siril on real data"
claim: same input pixels, both engines stacked, the card-50 matrix measured
on both masters at equal sampling.

- ZEPHYR: its own product path (`zephyr stack`, defaults: blot gate ON,
  adaptive pixfrac, CFA routing) with its own phase-correlation registrar
  (--shifts auto).  Registration differs from Siril's (-2pass star
  registration) and that is DECLARED, not hidden: this is a product-level
  comparison, not a kernel-level one.
- Siril 1.2.6 headless, its shipped default warp: `register -2pass`,
  `seqapplyreg`, `stack r_seq rej 3 3 -norm=addscale` (recipe measured
  workable in scripts/bench_vs_siril_20261116.py).
- Measurement (S29: cached artefacts are re-verified against input identity;
  card-50: Siril's stacked CFA mosaic is debayered with the SAME debayer
  before any pixel-scale metric, and both masters are cropped to the
  intersection of their CLIP keys before comparison).

Usage::

    PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/zephyr_gate_20261117.py \
        --frames "bench_siril/in/Light_NGC 7293_10.0s_LP_*.fit" \
        --n-frames 20 --work .zscratch/gate/helix_lp

Refusals are loud: no siril-cli -> SIRIL_UNAVAILABLE and exit 3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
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


def identity_of(frames: list[Path]) -> str:
    h = hashlib.sha256()
    for f in frames:
        st = f.stat()
        h.update(f"{f.name}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()


def find_siril(explicit: str | None) -> Path:
    import shutil as sh
    candidates = [explicit] if explicit else []
    candidates += [sh.which("siril-cli"), sh.which("siril")]
    if platform.system() == "Windows":
        candidates.append(DEFAULT_SIRIL_WINDOWS)
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    print("SIRIL_UNAVAILABLE: siril-cli not found; the gate needs BOTH engines. "
          "Pass --siril-bin.", file=sys.stderr)
    raise SystemExit(3)


def crop_frames(frames: list[Path], out_dir: Path, rows: int, cols: int,
                size: int, reuse: bool) -> list[Path]:
    """Declared crop window (full frames wait on the speed pass): the same
    pixels go to both engines."""
    from astropy.io import fits

    out_dir.mkdir(parents=True, exist_ok=True)
    outs = []
    for i, f in enumerate(frames):
        dst = out_dir / f"raw_{i:05d}.fit"
        outs.append(dst)
        if reuse and dst.exists():
            continue
        with fits.open(f, memmap=False) as hdul:
            data = np.asarray(hdul[0].data)[rows:rows + size, cols:cols + size]
            fits.PrimaryHDU(data.astype(np.float32), hdul[0].header).writeto(
                dst, overwrite=True)
    return outs


def run_zephyr(in_dir: Path, master: Path, cfa: str | None) -> tuple[float, str]:
    cmd = [sys.executable, "-m", "zephyr", "stack", str(in_dir / "raw_*.fit"),
           "-o", str(master), "--shifts", "auto", "--overwrite",
           "--apcor-radius", "3.0", "--tile-rows", "256"]
    if cfa:
        cmd += ["--cfa", cfa]
    t0 = time.perf_counter()
    # Explicit file redirect, NOT inherited stdout: in a detached chain
    # (launcher -> gate -> CLI) the grandchild's inherited stdio handles write
    # into the void on Windows (measured 2026-11-17: returncode arrives, output
    # never does).  This log is also the run's durable CLI record.
    cli_log = (in_dir.parent / "zephyr_cli.log").open("ab")
    try:
        proc = subprocess.run(cmd, timeout=14400, stdout=cli_log,
                              stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONPATH": "src",
                                   "PYTHONUTF8": "1"})
    finally:
        cli_log.close()
    dt = time.perf_counter() - t0
    if proc.returncode != 0 or not master.exists():
        print(f"ZEPHYR_FAILED rc={proc.returncode} — see "
              f"{in_dir.parent / 'zephyr_cli.log'}", file=sys.stderr)
        raise SystemExit(2)
    return dt, "ok"


def run_siril(siril_bin: Path, in_dir: Path, master: Path) -> tuple[float, str]:
    seq_dir = in_dir.parent / "siril_seq"
    if master.exists():
        return 0.0, "reused"
    seq_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(in_dir.glob("raw_*.fit")):
        shutil.copyfile(f, seq_dir / f.name)   # prefix cannot match the seq name
    script = seq_dir / "gate.ssf"
    script.write_text(SIRIL_SCRIPT.format(work=seq_dir.resolve().as_posix(),
                                          seq="seq"),
                      encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run([str(siril_bin), "-d", str(seq_dir.resolve()),
                           "-s", str(script.resolve())],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=7200)
    dt = time.perf_counter() - t0
    log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    produced = seq_dir / "stacked.fit"      # -out=stacked, written in seq dir
    if not produced.exists():
        print(log[-2000:])
        print("SIRIL_FAILED", file=sys.stderr)
        raise SystemExit(3)
    shutil.copyfile(produced, master)
    return dt, "ok"


def intersection_crop(a: np.ndarray, b: np.ndarray, ha, hb):
    """Crop two masters to the intersection of their CLIP keys (card 52):
    never A/B masters with different canvases."""
    def clip(h, shape):
        x = int(h.get("CLIPX", 0)); y = int(h.get("CLIPY", 0))
        w = int(h.get("CLIPW", shape[-1])); hh = int(h.get("CLIPH", shape[-2]))
        return x, y, w, hh
    ax, ay, aw, ah = clip(ha, a.shape)
    bx, by, bw, bh = clip(hb, b.shape)
    x0, y0 = max(ax, bx), max(ay, by)
    x1 = min(ax + aw, bx + bw); y1 = min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        raise SystemExit(f"masters do not overlap: {(ax, ay, aw, ah)} vs {(bx, by, bw, bh)}")

    def cut(m, ox, oy):
        if m.ndim == 3 and m.shape[0] == 3:
            return m[:, oy - 0:oy + (y1 - y0), ox - 0:ox + (x1 - x0)]
        return m[oy:oy + (y1 - y0), ox:ox + (x1 - x0)]
    a2, b2 = cut(a, ax, ay), cut(b, bx, by)
    if a2.shape != b2.shape:
        raise SystemExit(f"crop shapes differ: {a2.shape} vs {b2.shape}")
    return a2, b2


def main() -> int:
    ap = argparse.ArgumentParser(description="ZEPHYR acceptance gate (card 04 §7.4)")
    ap.add_argument("--frames", required=True, help="glob of raw light frames")
    ap.add_argument("--n-frames", type=int, default=20)
    ap.add_argument("--rows", type=int, default=850)
    ap.add_argument("--cols", type=int, default=1250)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--cfa", default="GRBG")
    ap.add_argument("--exposure-s", type=float, default=10.0)
    ap.add_argument("--work", default=".zscratch/gate/helix_lp")
    ap.add_argument("--siril-bin", default=None)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--only", choices=("crops", "zephyr", "siril", "measure"),
                    default=None)
    args = ap.parse_args()

    root = Path(".")
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    frames = sorted(root.glob(args.frames))[: args.n_frames]
    if len(frames) < 6:
        raise SystemExit(f"need >= 6 frames, got {len(frames)}")
    ident = identity_of(frames)
    manifest = work / "frames.identity.json"
    if args.reuse and manifest.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if old.get("identity") != ident:
            raise SystemExit(
                "REUSE_REFUSED: input frames changed since the cached run "
                f"({old.get('identity', '?')[:12]} != {ident[:12]}) — the S29 "
                "lesson: never reuse a cached benchmark artefact without "
                "verifying its inputs")
    manifest.write_text(json.dumps({
        "identity": ident, "n_frames": len(frames),
        "first": frames[0].name, "last": frames[-1].name,
        "crop": {"rows": args.rows, "cols": args.cols, "size": args.size},
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=1), encoding="utf-8")

    in_dir = work / "in"
    if args.only in (None, "crops"):
        t0 = time.perf_counter()
        crop_frames(frames, in_dir, args.rows, args.cols, args.size, args.reuse)
        print(f"gate: cropped {len(frames)} frames -> {in_dir} "
              f"({args.size}x{args.size} @ {args.rows},{args.cols}) "
              f"in {time.perf_counter() - t0:.1f}s", flush=True)
    if args.only == "crops":
        return 0

    zmaster = work / "zephyr_master.fits"
    if args.only in (None, "zephyr"):
        dt, tail = run_zephyr(in_dir, zmaster, args.cfa)
        print(f"gate: ZEPHYR stacked in {dt:.1f}s  ({tail})", flush=True)
    if args.only == "zephyr":
        return 0

    smaster = work / "siril_stacked.fits"
    if args.only in (None, "siril"):
        siril_bin = find_siril(args.siril_bin)
        dt, tail = run_siril(siril_bin, in_dir, smaster)
        print(f"gate: Siril stacked in {dt:.1f}s  ({tail})", flush=True)
    if args.only == "siril":
        return 0

    from astropy.io import fits

    from astrostack.cfa import debayer_any_pattern
    from astrostack.qc.beauty_metrics import measure_master

    with fits.open(zmaster) as h:
        zimg = np.asarray(h[0].data, dtype=np.float64)
        zhdr = h[0].header
    with fits.open(smaster) as h:
        simg = np.asarray(h[0].data, dtype=np.float64)
        shdr = h[0].header
    if simg.ndim == 2:
        # card-50: debayer the competitor's mosaic with a real debayer BEFORE
        # any pixel-scale metric — the green-mean plane is H/2 x W/2 sampling
        simg = debayer_any_pattern(simg, args.cfa, method="bilinear")
        simg = np.moveaxis(simg, -1, 0)          # -> channels-first like zephyr
    zimg, simg = intersection_crop(zimg, simg, zhdr, shdr)

    exptime = args.exposure_s * len(frames)
    mz = measure_master(zimg, pattern=args.cfa, exposure_s=exptime,
                        frames_kept=len(frames))
    ms = measure_master(simg, pattern=args.cfa, exposure_s=exptime,
                        frames_kept=len(frames))

    keys = ("fwhm_px", "elongation", "n_stars", "snr_per_sqrt_s", "delta_e_sky",
            "hot_residue", "bg_gradient_pct", "sky_level", "nan_fraction")
    table = {}
    print(f"\n{'metric':18s} {'ZEPHYR':>12s} {'Siril':>12s} {'ratio z/s':>10s}")
    print("-" * 55)
    for k in keys:
        vz, vs = getattr(mz, k), getattr(ms, k)
        ratio = (vz / vs) if vs not in (0, 0.0) else float("nan")
        table[k] = {"zephyr": vz, "siril": vs, "ratio": ratio}
        print(f"{k:18s} {vz:12.4f} {vs:12.4f} {ratio:10.4f}")

    # -- anti-artifact rows (round 2, 2026-11-17) ---------------------------
    # (a) n_stars is a sigma-RELATIVE detector and this engine keeps its noise
    #     (no L4 smoothing / winsorized clipping), so the sigma denominator
    #     alone flips that ranking.  Peaks at FIXED fraction-of-sky thresholds
    #     are noise-class independent.
    from scipy.ndimage import maximum_filter

    def peaks_frac(img2d, sky, fracs=(0.025, 0.05, 0.1, 0.2)):
        out = {}
        for f in fracs:
            thr = sky * (1.0 + f)
            out[f] = int(((img2d == maximum_filter(img2d, 9))
                          & (img2d > thr)).sum())
        return out

    zpk = peaks_frac(zimg[1], mz.sky_level)
    spk = peaks_frac(simg[1], ms.sky_level)
    for f in zpk:
        k = f"peaks_gt_{100 * f:.1f}pct_sky"
        table[k] = {"zephyr": zpk[f], "siril": spk[f],
                    "ratio": zpk[f] / spk[f] if spk[f] else float("nan")}
        print(f"{k:18s} {zpk[f]:12d} {spk[f]:12d} {table[k]['ratio']:10.4f}")

    # (b) per-channel gradients: the luminance row can hide channel behaviour
    #     (Siril's luminance 0.044 is LOWER than each of its own channels
    #     0.24/0.20/0.11 — a cancellation inside that row), so the channel rows
    #     are the interpretable ones.
    for c, name in enumerate("RGB"):
        gzc = measure_master(np.stack([zimg[c]] * 3), exposure_s=exptime)
        gsc = measure_master(np.stack([simg[c]] * 3), exposure_s=exptime)
        k = f"bg_gradient_{name}"
        ratio = (gzc.bg_gradient_pct / gsc.bg_gradient_pct
                 if gsc.bg_gradient_pct else float("nan"))
        table[k] = {"zephyr": gzc.bg_gradient_pct, "siril": gsc.bg_gradient_pct,
                    "ratio": ratio}
        print(f"{k:18s} {gzc.bg_gradient_pct:12.4f} "
              f"{gsc.bg_gradient_pct:12.4f} {ratio:10.4f}")
    out = {
        "gate": "card 04 §7.4", "frames": len(frames),
        "crop": {"rows": args.rows, "cols": args.cols, "size": args.size},
        "zephyr_master": zmaster.name, "siril_master": smaster.name,
        "zephyr_notes": list(mz.notes), "siril_notes": list(ms.notes),
        "matrix": table,
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (work / "gate_matrix.json").write_text(json.dumps(out, indent=1),
                                           encoding="utf-8")
    print(f"\ngate: matrix written to {work / 'gate_matrix.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
