"""AI2 ops/measure probe: in-pipeline vs direct registration cost on REAL frames.

CPU ONLY (same discipline as reports/reg_bottleneck/bench_registration.py):
  - env ASTROSTACK_GPU=0, every timed call device="cpu" / use_gpu=False,
  - cupy import blocked via meta-path finder so no GPU code runs,
  - cosmetic_correction's >=16 MB GPU fast paths monkeypatched to fail fast.

Frames: the real 50-frame Seestar set
  reports/acceptance_825/frames50  (3840x2160 uint16, BAYERPAT=GRBG)

Modes:
  direct     : fits_stack._estimate_registrations(workers=1), cold + warm pass
  decompose  : sequential per-frame component timings of the exact estimate_path
               work (read / convert / cosmetic / superpixel / prepare_phase /
               hierarchical) -- locates where the time goes
  pipeline   : stack_fits CPU run on the SAME 50 frames with the mandated
               baseline command shape (register_grbg, translation, mean,
               tile_mb=64); phase_registration_s read from telemetry

Run:  py -3.13 reports/perf_cpu_gpu/probe_registration.py   (from repo root)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[2]
SRC = REPO / "src"
PROBE_DIR = SCRIPT.parent
PIPE_DIR = PROBE_DIR / "pipeline_out"
FRAMES_DIR = REPO / "reports" / "acceptance_825" / "frames50"
RESULT_TAG = "@@RESULT@@"
SHAPE = (2160, 3840)

# --------------------------------------------------------------------------
# Child bootstrap: env must be set before numpy import.
# --------------------------------------------------------------------------
def _parse_child_argv() -> dict:
    args = sys.argv[1:]
    if "--child" not in args:
        return {}
    idx = args.index("--config")
    return json.loads(args[idx + 1])


CFG = _parse_child_argv()

if CFG:
    os.environ["PYTHONUTF8"] = "1"
    os.environ["ASTROSTACK_GPU"] = "0"
    if CFG.get("openblas") is not None:
        os.environ["OPENBLAS_NUM_THREADS"] = str(CFG["openblas"])
    else:
        os.environ.pop("OPENBLAS_NUM_THREADS", None)

    import importlib.abc

    class _BlockCuPy(importlib.abc.MetaPathFinder):
        _blocked = ("cupy", "cupyx")

        def find_spec(self, fullname, path=None, target=None):
            root = fullname.split(".")[0]
            if root in self._blocked:
                raise ModuleNotFoundError(
                    f"{fullname} blocked: CPU-only probe", name=fullname
                )
            return None

    sys.meta_path.insert(0, _BlockCuPy())


def _force_cpu_guard() -> None:
    import astrostack.cosmetic as _cosmetic

    def _no_gpu(*_a, **_k):
        raise RuntimeError("GPU disabled for CPU-only probe")

    _cosmetic._cosmetic_gpu = _no_gpu
    _cosmetic._gpu_nanmedian_axis0 = lambda *a, **k: None


def _assert_no_cupy() -> None:
    assert "cupy" not in sys.modules, "CuPy initialized in a CPU-only probe!"


def _frames() -> list[Path]:
    paths = sorted(FRAMES_DIR.glob("*.fit"))
    if len(paths) != 50:
        raise RuntimeError(f"expected 50 frames, found {len(paths)} in {FRAMES_DIR}")
    return paths


def _cfa_patterns(paths) -> dict:
    from astrostack.fits_stack import _bayer_pattern

    return {p: _bayer_pattern(p, None) for p in paths}


def run_direct(cfg: dict) -> dict:
    sys.path.insert(0, str(SRC))
    _force_cpu_guard()
    from astrostack.fits_stack import _estimate_registrations

    paths = _frames()
    cfa_patterns = _cfa_patterns(paths)
    assert all(v is not None for v in cfa_patterns.values()), cfa_patterns
    workers = int(cfg.get("workers", 1))
    runs = {}
    for pass_name in ("cold", "warm"):
        t0 = time.perf_counter()
        estimates = _estimate_registrations(
            paths,
            SHAPE,
            model="translation",
            saturation_limits={},
            cfa_patterns=cfa_patterns,
            warm_fraction=0.0,
            workers=workers,
            use_gpu=False,
            min_quality=0.25,
        )
        wall = time.perf_counter() - t0
        n_pairs = len(paths) - 1
        runs[pass_name] = {
            "wall_s": round(wall, 3),
            "per_frame_s": round(wall / n_pairs, 4),
            "n_pairs": n_pairs,
        }
        if pass_name == "warm":
            runs["dx_sensor_px"] = [round(e.dx * 2, 1) for e in estimates[1:][:7]]
            runs["dy_sensor_px"] = [round(e.dy * 2, 1) for e in estimates[1:][:7]]
    _assert_no_cupy()
    return {"mode": "direct", **runs}


def run_decompose(cfg: dict) -> dict:
    """Sequential per-component timings of the exact estimate_path work
    (read_green + estimate_translation_hierarchical) on real frames."""
    sys.path.insert(0, str(SRC))
    _force_cpu_guard()
    from astrostack.cfa import (
        convert_pattern_to_grbg,
        estimate_translation_hierarchical,
        grbg_green_superpixels,
        _prepare_phase_image,
    )
    from astrostack.cosmetic import cosmetic_correction
    from astrostack.fits_stack import _bayer_pattern, _read_image

    paths = _frames()
    cfa_patterns = _cfa_patterns(paths)
    comp = {"read": 0.0, "convert": 0.0, "cosmetic": 0.0, "superpixel": 0.0,
            "prepare_phase": 0.0, "hierarchical": 0.0}

    def read_green(path: Path) -> "np.ndarray":
        t0 = time.perf_counter()
        mosaic = _read_image(path, SHAPE)
        t1 = time.perf_counter()
        mosaic = convert_pattern_to_grbg(mosaic, cfa_patterns[path])
        t2 = time.perf_counter()
        mosaic, _ = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=0.0)
        t3 = time.perf_counter()
        green = grbg_green_superpixels(mosaic)
        t4 = time.perf_counter()
        comp["read"] += t1 - t0
        comp["convert"] += t2 - t1
        comp["cosmetic"] += t3 - t2
        comp["superpixel"] += t4 - t3
        return green

    ref_green = read_green(paths[0])
    t0 = time.perf_counter()
    ref_phase = _prepare_phase_image(ref_green)
    comp["prepare_phase"] += time.perf_counter() - t0
    for path in paths[1:]:
        moving = read_green(path)
        t0 = time.perf_counter()
        est = estimate_translation_hierarchical(ref_green, moving)
        comp["hierarchical"] += time.perf_counter() - t0
        last = est
    n_pairs = len(paths) - 1
    per = {k: round(v / n_pairs, 4) for k, v in comp.items()}
    total_seq = round(sum(comp.values()) / n_pairs, 4)
    _assert_no_cupy()
    return {
        "mode": "decompose",
        "per_frame_component_s": per,
        "per_frame_total_s": total_seq,
        "last_estimate_sensor_px": [round(last.dx * 2, 2), round(last.dy * 2, 2)],
    }


def run_pipeline(cfg: dict) -> dict:
    sys.path.insert(0, str(SRC))
    _force_cpu_guard()
    from astrostack.fits_stack import stack_fits

    paths = _frames()
    tag = cfg["tag"]
    PIPE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PIPE_DIR / f"out_{tag}.fits"

    # remove stale sidecars so the registration cache can never be reused
    for old in PIPE_DIR.glob(".astrostack-*.json"):
        old.unlink()
    for old in PIPE_DIR.glob(".astrostack-telemetry.jsonl"):
        old.unlink()
    if out_path.exists():
        out_path.unlink()

    t0 = time.perf_counter()
    stack_fits(
        paths,
        out_path,
        device="cpu",
        workers=int(cfg.get("workers", 8)),
        tile_mb=64,
        register_grbg=True,
        registration_model="translation",
        combine="mean",
        overwrite=True,
        reject_saturated=False,
    )
    wall = time.perf_counter() - t0

    phases = dispatch = None
    log_path = PIPE_DIR / ".astrostack-telemetry.jsonl"
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("event") == "phases":
                phases = ev
            elif ev.get("event") == "dispatch":
                dispatch = ev
    out_path.unlink(missing_ok=True)
    reg_s = phases.get("phase_registration_s") if phases else None
    n_frames = phases.get("n_frames") if phases else None
    dev = phases.get("device") if phases else None
    return {
        "mode": "pipeline",
        "stack_wall_s": round(wall, 3),
        "phase_registration_s": reg_s,
        "reg_per_frame_s": round(reg_s / (n_frames - 1), 4) if reg_s and n_frames else None,
        "phase_inspect_s": phases.get("phase_inspect_s") if phases else None,
        "phase_normalize_s": phases.get("phase_normalize_s") if phases else None,
        "phase_setup_s": phases.get("phase_setup_s") if phases else None,
        "telemetry_workers": dispatch.get("workers") if dispatch else None,
        "n_frames": n_frames,
        "device": dev,
    }


CHILD_MODES = {
    "direct": run_direct,
    "decompose": run_decompose,
    "pipeline": run_pipeline,
}


def run_child(cfg: dict) -> None:
    mode = cfg["mode"]
    t0 = time.perf_counter()
    result = CHILD_MODES[mode](cfg)
    result["cfg"] = {k: v for k, v in cfg.items() if k != "mode"}
    result["child_wall_s"] = round(time.perf_counter() - t0, 2)
    result["openblas_env"] = os.environ.get("OPENBLAS_NUM_THREADS", "<unset>")
    print(RESULT_TAG + json.dumps(result), flush=True)


def build_configs() -> list[dict]:
    return [
        {"mode": "decompose", "tag": "real50_decomp"},
        {"mode": "direct", "workers": 1, "tag": "real50_direct_w1"},
        {"mode": "pipeline", "workers": 8, "tag": "real50_pipe_w8"},
    ]


def run_parent() -> None:
    configs = build_configs()
    results = []
    print(f"probe parent: {len(configs)} child runs, python={sys.executable}")
    for i, cfg in enumerate(configs, 1):
        label = f"[{i}/{len(configs)}] {cfg['mode']} {cfg.get('tag')}"
        print(f"\n--- {label} ---", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--child", "--config", json.dumps(cfg)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(REPO),
            timeout=3600,
        )
        wall = time.perf_counter() - t0
        got = None
        for line in (proc.stdout or "").splitlines():
            if line.startswith(RESULT_TAG):
                got = json.loads(line[len(RESULT_TAG):])
        if got is None:
            print(f"  CHILD FAILED rc={proc.returncode} after {wall:.1f}s")
            print("  stderr tail:\n" + ((proc.stderr or "")[-2500:]))
            results.append({"cfg": cfg, "error": f"rc={proc.returncode}"})
        else:
            results.append(got)
            print(f"  ok ({wall:.1f}s): " + json.dumps(got))
    (PROBE_DIR / "probe_results_real.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print("\n=== saved reports/perf_cpu_gpu/probe_results_real.json ===")


if __name__ == "__main__":
    if CFG:
        run_child(CFG)
    else:
        run_parent()
