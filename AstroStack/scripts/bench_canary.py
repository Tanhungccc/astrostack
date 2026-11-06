"""P0 canary bench harness (card 40 §1): fresh-subprocess CLI runs with
telemetry parsing, run-twice sha256 determinism and frozen thresholds.

Probe-mirrors-production (R30): every measured run is a fresh subprocess of
the real CLI (bench_phase4_gpu_reg.py:78-85 shape), wall clock taken around
the subprocess (never ``done.elapsed_s``, which starts after registration —
fits_stack.py:4974).  This host process imports only helpers (numpy, astropy,
the perf skeleton); it never runs ``astrostack.cli`` itself.

GPU runs are gated on an idle nvidia-smi (bench_phase4_gpu_reg.py:34-59
``gpu_idle()`` reused verbatim), strictly sequential; busy => exit 2 with no
partial verdict.  Determinism compares the sha256 of the float32 *data array*
(NOT the file: STACKDEV/path provenance headers differ by design).

Usage:
    py -3.13 scripts/bench_canary.py [--device both|cpu|cuda] [--runs 2]
        [--skip-parity] [--out PATH] [--frames-dir DIR] [--list-checks]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))  # probe_f50_parity.py:20-22 pattern
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402  (host-side checksum/parity only)

CANARY_FRAMES = REPO / "reports" / "acceptance_825" / "canary_work" / "frames30"
DEFAULT_OUT = REPO / "reports" / "perf_cpu_gpu" / "canary30_results.json"
RUN_ROOT = REPO / "reports" / "perf_cpu_gpu" / "canary30_p0"
ROTATE_KEEP = 5
SCHEMA = 2
RAM_SAMPLE_S = 0.5
VRAM_SAMPLE_S = 0.5
PARITY_MAX_SIDE = 1024
FALLBACK_EVENTS = (
    "method_fallback",
    "oom_fallback",
    "gpu_fallback",
    "sentinel_budget_skip",
)
THRESHOLDS = {
    "gpu_wall_s_max": 45.0,  # interim; tightened to <=26 s after PR1
    "gpu_registration_s_max": 8.0,
    "determinism": "bitwise",
    "fallback_events_max": 0,
}
PHASE_KEYS = (
    "phase_inspect_s",
    "phase_filter_s",
    "phase_weights_s",
    "phase_normalize_s",
    "phase_registration_s",
    "phase_setup_s",
)


def numba_pin() -> str:
    """NUMBA_NUM_THREADS pin: min(8, cores-1) — card 40 §3 change 1."""
    return str(min(8, max(1, (os.cpu_count() or 2) - 1)))


def build_env() -> dict:
    """Subprocess environment: the R0/R07 pins, all recorded into the JSON."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMBA_NUM_THREADS"] = numba_pin()
    env["OMP_NUM_THREADS"] = "1"
    env["ASTROSTACK_CUDA_BATCH"] = "8"  # R07 determinism contract (ceiling)
    if not env.get("CUPY_CACHE_DIR"):
        try:
            from astrostack.perf.policy import perf_dir

            cache = perf_dir() / "cupy_cache"
        except Exception:
            cache = Path.home() / ".astrostack" / "perf" / "cupy_cache"
        env["CUPY_CACHE_DIR"] = str(cache)  # persistent NVRTC cache (ADR 32)
    return env


def gpu_idle() -> tuple[bool, str]:
    """GPU idle gate (R16) — verbatim from bench_phase4_gpu_reg.py:34-59."""
    own_pid = str(os.getpid())
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        compute = [
            ln.strip() for ln in apps.stdout.splitlines()
            if ln.strip() and ln.strip().split(",")[0].strip() != own_pid
        ]
        if compute:
            return False, f"GPU compute processes active: {compute}"
        util = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        text = util.stdout.strip().splitlines()
        if not text:
            return False, "nvidia-smi utilization query returned no data"
        percent = int(text[0].strip().rstrip("%"))
        if percent >= 5:
            return False, f"GPU utilization {percent}% >= 5%"
        return True, ""
    except Exception as exc:
        return False, f"nvidia-smi unavailable ({exc})"


def telemetry(dirpath: Path) -> dict:
    """Aggregate one run's telemetry (bench_phase4_gpu_reg.py:62-71 promoted).

    Keeps the first of each event type plus EVERY fallback-family event
    (method_fallback, oom_fallback, gpu_fallback, sentinel_budget_skip).
    """
    events: dict = {}
    fallbacks: list[dict] = []
    log = Path(dirpath) / ".astrostack-telemetry.jsonl"
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        name = ev.get("event")
        if name in FALLBACK_EVENTS:
            fallbacks.append(ev)
        events.setdefault(name, ev)
    events["fallback_events"] = fallbacks
    return events


def cli_command(device: str, frames: Path, out: Path) -> list[str]:
    """The frozen canary command shape (bench_phase4_gpu_reg.py:78-85)."""
    return [
        sys.executable, "-m", "astrostack.cli", "stack", str(frames), str(out),
        "--register-grbg", "--registration-model", "translation",
        "--overwrite", "--tile-mb", "64", "--device", device,
    ]


def data_sha256(fits_path: Path) -> str | None:
    """sha256 of the float32 data array (channels-first stack), pixels untouched."""
    try:
        from astropy.io import fits

        with fits.open(fits_path, memmap=False) as hdul:
            for hdu in hdul:
                data = getattr(hdu, "data", None)
                if data is not None:
                    arr = np.ascontiguousarray(data, dtype=np.float32)
                    return hashlib.sha256(arr.tobytes()).hexdigest()
    except Exception:
        return None
    return None


def _sample_tree_rss_mb(pid: int) -> float:
    try:
        import psutil

        root = psutil.Process(pid)
        total = 0
        for proc in [root, *root.children(recursive=True)]:
            try:
                total += proc.memory_info().rss
            except Exception:
                pass
        return total / (1024 * 1024)
    except Exception:
        return 0.0


def _vram_used_mb() -> float:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
        return float(out.stdout.strip().splitlines()[0].strip())
    except Exception:
        return 0.0


def _monitor_loop(stop: threading.Event, sample_fn, peak: list) -> None:
    while not stop.is_set():
        value = sample_fn()
        if value > peak[0]:
            peak[0] = value
        stop.wait(RAM_SAMPLE_S)


def warm_gpu_pool() -> float:
    """Throwaway CudaBackend() init re-tunes the CuPy pool (probe_f50 lesson).

    Returns seconds — counted as warmup, never as measurement (card 40 §5).
    """
    start = time.perf_counter()
    try:
        from astrostack.backends import CudaBackend

        backend = CudaBackend()
        del backend
    except Exception:
        pass
    return time.perf_counter() - start


def run_single(
    device: str,
    frames_dir: Path,
    out_root: Path,
    tag: str,
    *,
    repo: Path = REPO,
    env: dict | None = None,
    timeout_s: int = 900,
) -> dict:
    """One measured run: fresh CLI subprocess, wall clock, telemetry parse."""
    frames_dir = Path(frames_dir)
    out_root = Path(out_root)
    outdir = out_root / f"{device}_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / "stack.fits"
    env = env or build_env()

    vram_base = _vram_used_mb() if device == "cuda" else 0.0
    stop = threading.Event()
    ram_peak = [0.0]
    vram_peak = [0.0]
    # The RAM monitor needs the child pid, which only exists after Popen; the
    # closure reads it from the Popen handle appended below.
    proc_holder: list = []

    def _ram_sample():
        if proc_holder and proc_holder[0] is not None:
            return _sample_tree_rss_mb(proc_holder[0].pid)
        return 0.0

    monitors = [
        threading.Thread(target=_monitor_loop, args=(stop, _ram_sample, ram_peak), daemon=True)
    ]
    if device == "cuda":
        monitors.append(
            threading.Thread(
                target=_monitor_loop,
                args=(stop, lambda: _vram_used_mb() - vram_base, vram_peak),
                daemon=True,
            )
        )
    for thread in monitors:
        thread.start()

    cmd = cli_command(device, frames_dir, out)
    start = time.perf_counter()
    proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env=env, cwd=str(repo),
    )
    proc_holder.append(proc)
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        stop.set()
        return {
            "device": device, "tag": tag, "ok": False,
            "wall_s": time.perf_counter() - start,
            "error": f"timeout after {timeout_s}s",
        }
    wall = time.perf_counter() - start
    stop.set()
    for thread in monitors:
        thread.join(timeout=2.0)

    if proc.returncode != 0:
        return {
            "device": device, "tag": tag, "ok": False, "wall_s": wall,
            "error": (stderr or "")[-2000:] or f"rc={proc.returncode}",
        }

    events = telemetry(outdir)
    phases_ev = events.get("phases", {})
    done_ev = events.get("done", {})
    dispatch = events.get("dispatch", {})
    phases = {key: float(phases_ev.get(key) or 0.0) for key in PHASE_KEYS}
    combine_s = done_ev.get("phase_combine_s")
    phases["phase_combine_s"] = float(combine_s) if combine_s is not None else None
    row = {
        "device": dispatch.get("device") or device,
        "tag": tag,
        "wall_s": round(wall, 3),
        "phases": phases,
        # Whole post-registration bucket: done.elapsed_s starts after the
        # registration pre-pass (fits_stack.py:4974 started anchor).
        "combine_write_s": float(done_ev.get("elapsed_s") or 0.0),
        "dispatch": {
            "tile_mb": dispatch.get("tile_mb"),
            "workers": dispatch.get("workers"),
            "vram_free_mb": dispatch.get("vram_free_mb"),
        },
        "peak_ram_mb": round(ram_peak[0], 1),
        "peak_vram_mb": round(vram_peak[0], 1) if device == "cuda" else 0.0,
        "fallback_events": events.get("fallback_events", []),
        "checksum_sha256": data_sha256(out),
        "ok": True,
    }
    return row


def parity_check(cpu_path: Path, cuda_path: Path) -> dict:
    """Informational CPU-vs-GPU parity (Keys-a vs B-spline divergence known).

    Both stacks are channels-first (3, H, W); pixels are only read, never
    modified, and no per-channel stretch is applied (AGENTS gotcha).
    """
    from astropy.io import fits

    def load(path: Path) -> np.ndarray:
        with fits.open(path, memmap=False) as hdul:
            for hdu in hdul:
                data = getattr(hdu, "data", None)
                if data is not None:
                    return np.asarray(data, dtype=np.float32)
        raise ValueError(f"no data in {path}")

    ref = load(cpu_path)
    cmp_arr = load(cuda_path)
    stride_y = max(1, -(-ref.shape[-2] // PARITY_MAX_SIDE))
    stride_x = max(1, -(-ref.shape[-1] // PARITY_MAX_SIDE))
    ref_d = ref[..., ::stride_y, ::stride_x]
    cmp_d = cmp_arr[..., ::stride_y, ::stride_x]
    finite = np.isfinite(ref_d) & np.isfinite(cmp_d)
    if not finite.any():
        return {"max_rel_diff": None, "cpu_checksum_sha256": None}
    denom = float(np.max(np.abs(ref_d[finite])))
    max_rel = float(np.max(np.abs(ref_d[finite] - cmp_d[finite]))) / (denom or 1.0)
    return {
        "max_rel_diff": max_rel,
        "cpu_checksum_sha256": hashlib.sha256(
            np.ascontiguousarray(ref_d, dtype=np.float32).tobytes()
        ).hexdigest(),
    }


def determinism_match(rows: list[dict]) -> bool | None:
    """Bitwise data-hash equality across the successful runs of one device."""
    hashes = [r.get("checksum_sha256") for r in rows if r.get("ok")]
    if len(hashes) < 2:
        return None
    return len(set(hashes)) == 1


def decide_verdict(results: dict) -> str:
    """Frozen verdict: FAIL on any threshold breach; SKIP only when gated."""
    if results.get("gpu_busy"):
        return "SKIP(GPU busy)"
    runs = results.get("runs") or []
    if not runs or any(not r.get("ok") for r in runs):
        return "FAIL"
    thresholds = results.get("thresholds") or THRESHOLDS
    for row in runs:
        if len(row.get("fallback_events") or []) > int(
            thresholds.get("fallback_events_max", 0)
        ):
            return "FAIL"
        if row.get("device") == "cuda":
            wall = row.get("wall_s")
            reg = (row.get("phases") or {}).get("phase_registration_s")
            if wall is None or wall > float(thresholds["gpu_wall_s_max"]):
                return "FAIL"
            if reg is None or reg > float(thresholds["gpu_registration_s_max"]):
                return "FAIL"
    determinism = results.get("determinism") or {}
    if not determinism:
        return "FAIL"  # bitwise determinism is mandatory (card 40 §1.3)
    for match in determinism.values():
        if match is not True:
            return "FAIL"
    return "PASS"


def rotate_results(path: Path) -> None:
    """Move an existing results file to a timestamped archive; keep 5 newest."""
    path = Path(path)
    if not path.exists():
        return
    stamp = time.strftime("%Y%m%d_%H%M")
    archive = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
    try:
        shutil.move(str(path), str(archive))
    except OSError:
        return
    archives = sorted(path.parent.glob(f"{path.stem}_*{path.suffix}"))
    for old in archives[:-ROTATE_KEEP]:
        try:
            old.unlink()
        except OSError:
            pass


def fixture_info(frames_dir: Path) -> dict:
    """Fixture descriptor: count, shape and CFA pattern of the first frame."""
    files = sorted(
        p for p in Path(frames_dir).iterdir()
        if p.suffix.lower() in (".fit", ".fits")
    )
    info: dict = {"dir": str(frames_dir), "n_frames": len(files), "shape": None, "pattern": None}
    if not files:
        return info
    try:
        from astropy.io import fits

        from astrostack.fits_io import detect_cfa_pattern

        with fits.open(files[0], memmap=False) as hdul:
            data = hdul[0].data
            if data is not None:
                info["shape"] = [int(data.shape[0]), int(data.shape[1])]
            info["pattern"] = detect_cfa_pattern(hdul[0].header) or "mono"
    except Exception:
        pass
    return info


def fingerprint_header(results: dict) -> None:
    """Record the host fingerprint key + resolved tier (card 40 §2 integration b)."""
    try:
        from astrostack.perf.capability import collect_fingerprint, fingerprint_key
        from astrostack.perf.policy import resolve_tier

        fp = collect_fingerprint()
        results["host_fingerprint_key"] = "sha256:" + fingerprint_key(fp)
        results["tier"] = resolve_tier(fp)
    except Exception as exc:  # header is observability, never a gate
        results["host_fingerprint_key"] = f"unavailable: {exc}"


def _has_fits(frames_dir: Path) -> bool:
    try:
        return any(
            p.suffix.lower() in (".fit", ".fits") for p in Path(frames_dir).iterdir()
        )
    except OSError:
        return False


def list_checks(args: argparse.Namespace) -> int:
    """Validation mode: report readiness without running anything."""
    frames = Path(args.frames_dir) if args.frames_dir else CANARY_FRAMES
    idle, reason = gpu_idle()
    checks = {
        "python": sys.version.split()[0],
        "interpreter": sys.executable,
        "frames_dir": str(frames),
        "frames_present": _has_fits(frames),
        "gpu_idle": idle if idle else f"NO ({reason})",
        "output_path": str(Path(args.out) if args.out else DEFAULT_OUT),
        "run_root": str(RUN_ROOT),
        "numba_pin": numba_pin(),
        "thresholds": THRESHOLDS,
        "command_shape": " ".join(cli_command("<device>", frames, "<out>/stack.fits")),
    }
    for key, value in checks.items():
        print(f"{key}: {value}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P0 canary bench harness")
    parser.add_argument("--device", choices=("both", "cpu", "cuda"), default="both")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--out", default=None, help="results JSON path")
    parser.add_argument("--frames-dir", default=None, help="override the canary fixture")
    parser.add_argument(
        "--list-checks", action="store_true",
        help="validate readiness (fixture, GPU idle, thresholds) and exit",
    )
    args = parser.parse_args(argv)
    if args.runs < 2:
        parser.error("--runs must be >= 2 (run-twice determinism is mandatory)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_checks:
        return list_checks(args)

    frames = Path(args.frames_dir) if args.frames_dir else CANARY_FRAMES
    if not frames.is_dir() or not _has_fits(frames):
        print(f"ABORT: canary fixture missing or empty: {frames}", file=sys.stderr)
        return 2

    devices = ["cpu", "cuda"] if args.device == "both" else [args.device]
    if "cuda" in devices:
        idle, reason = gpu_idle()
        if not idle:
            print(f"ABORT: GPU busy — no partial verdict ({reason})", file=sys.stderr)
            return 2

    env = build_env()
    results: dict = {
        "schema": SCHEMA,
        "run_date": time.strftime("%Y-%m-%d"),
        "env": {
            key: env.get(key)
            for key in ("OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS",
                        "OMP_NUM_THREADS", "ASTROSTACK_CUDA_BATCH", "CUPY_CACHE_DIR")
        },
        "fixture": fixture_info(frames),
        "thresholds": dict(THRESHOLDS),
        "runs": [],
        "parity": None,
        "determinism": {},
        "gpu_busy": False,
        "gpu_warmup_s": None,
    }
    fingerprint_header(results)

    if "cuda" in devices:
        results["gpu_warmup_s"] = round(warm_gpu_pool(), 3)

    out_root = RUN_ROOT
    for device in devices:
        device_rows = []
        for index in range(1, args.runs + 1):
            row = run_single(device, frames, out_root, tag=f"r{index}", env=env)
            results["runs"].append(row)
            device_rows.append(row)
            if row.get("ok"):
                phases = row.get("phases") or {}
                print(
                    f"{device:5s} r{index}: wall={row['wall_s']:.2f}s "
                    f"reg={phases.get('phase_registration_s')}s "
                    f"combine={phases.get('phase_combine_s')}s "
                    f"combine_write={row['combine_write_s']:.2f}s "
                    f"fallbacks={len(row['fallback_events'])}",
                    flush=True,
                )
            else:
                print(f"{device:5s} r{index}: FAILED — {row.get('error')}", flush=True)
        results["determinism"][f"{'cuda' if device == 'cuda' else 'cpu'}_match"] = (
            determinism_match(device_rows)
        )

    if not args.skip_parity and {"cpu", "cuda"} <= {
        r.get("device") for r in results["runs"] if r.get("ok")
    }:
        try:
            results["parity"] = parity_check(
                out_root / "cpu_r1" / "stack.fits", out_root / "cuda_r1" / "stack.fits"
            )
        except Exception as exc:
            results["parity"] = {"error": str(exc)}

    verdict = decide_verdict(results)
    results["verdict"] = verdict
    out_path = Path(args.out) if args.out else DEFAULT_OUT
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rotate_results(out_path)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"verdict: {verdict} -> {out_path}")
    if verdict == "PASS":
        return 0
    return 2 if verdict.startswith("SKIP") else 1


if __name__ == "__main__":
    raise SystemExit(main())
