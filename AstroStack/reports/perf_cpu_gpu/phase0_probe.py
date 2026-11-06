"""PHASE 0 probe: registration worker sweep on the real 50-frame canary set.

CPU ONLY (same discipline as probe_registration.py):
  - env ASTROSTACK_GPU=0, every timed call device="cpu",
  - cupy import blocked via meta-path finder so no GPU code runs,
  - cosmetic_correction's >=16 MB GPU fast paths monkeypatched to fail fast.

Frames: reports/acceptance_825/frames50 (3840x2160 uint16, BAYERPAT=GRBG).

Modes:
  direct   : fits_stack._estimate_registrations(workers=N) on all 50 frames,
             warm page cache, one pass (N in 1/4/8/16)
  pipeline : stack_fits CPU run with workers=N (0 = default resolution),
             register_grbg + translation + mean + tile_mb=64;
             phase_registration_s read from telemetry

Run:  py -3.13 reports/perf_cpu_gpu/phase0_probe.py   (from repo root)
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
PIPE_DIR = PROBE_DIR / "pipeline_out0"
FRAMES_DIR = REPO / "reports" / "acceptance_825" / "frames50"
RESULT_TAG = "@@RESULT@@"
SHAPE = (2160, 3840)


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


def _frames() -> list[Path]:
    paths = sorted(FRAMES_DIR.glob("*.fit"))
    if len(paths) != 50:
        raise RuntimeError(f"expected 50 frames, found {len(paths)} in {FRAMES_DIR}")
    return paths


def run_direct(cfg: dict) -> dict:
    sys.path.insert(0, str(SRC))
    _force_cpu_guard()
    from astrostack.fits_stack import _estimate_registrations, _bayer_pattern

    paths = _frames()
    cfa_patterns = {p: _bayer_pattern(p, None) for p in paths}
    workers = int(cfg["workers"])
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
    return {
        "mode": "direct",
        "workers": workers,
        "wall_s": round(wall, 3),
        "per_frame_s": round(wall / n_pairs, 4),
        "n_pairs": n_pairs,
        "method_count": {e.method: sum(1 for x in estimates if x.method == e.method) for e in estimates},
    }


def run_pipeline(cfg: dict) -> dict:
    sys.path.insert(0, str(SRC))
    _force_cpu_guard()
    from astrostack.fits_stack import stack_fits

    paths = _frames()
    workers = int(cfg["workers"])
    tag = f"w{workers}"
    PIPE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PIPE_DIR / f"out_{tag}.fits"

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
        workers=workers,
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
    return {
        "mode": "pipeline",
        "workers": workers,
        "stack_wall_s": round(wall, 3),
        "phase_registration_s": reg_s,
        "reg_per_frame_s": round(reg_s / (n_frames - 1), 4) if reg_s and n_frames else None,
        "phase_combine_s": phases.get("phase_combine_s") if phases else None,
        "phase_normalize_s": phases.get("phase_normalize_s") if phases else None,
        "telemetry_workers": dispatch.get("workers") if dispatch else None,
        "n_frames": n_frames,
    }


CHILD_MODES = {
    "direct": run_direct,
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
    cfgs = []
    for w in (1, 4, 8, 16):
        cfgs.append({"mode": "direct", "workers": w})
    for w in (0, 4, 16):
        cfgs.append({"mode": "pipeline", "workers": w})
    return cfgs


def run_parent() -> None:
    configs = build_configs()
    results = []
    print(f"phase0 probe parent: {len(configs)} child runs, python={sys.executable}")
    for i, cfg in enumerate(configs, 1):
        label = f"[{i}/{len(configs)}] {cfg['mode']} workers={cfg['workers']}"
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
    (PROBE_DIR / "phase0_probe_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print("\n=== saved reports/perf_cpu_gpu/phase0_probe_results.json ===")


if __name__ == "__main__":
    if CFG:
        run_child(CFG)
    else:
        run_parent()
