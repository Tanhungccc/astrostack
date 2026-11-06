"""Phase 4 probe: measure CPU-vs-CUDA registration + stack parity magnitudes.

Runs on synthetic registration lights (`tests/synth/frames.py`) and prints the
measured deltas so the correctness gates in
``tests/test_firststep_gpu_registration.py`` are grounded in fact, not guess.
GPU runs happen only when nvidia-smi reports the GPU idle (util < 5 %, no
compute apps); otherwise the probe prints SKIP and exits 0.

Usage: py -3.13 reports/perf_cpu_gpu/probe_phase4_parity.py
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from astrostack.fits_stack import _estimate_registrations, stack_fits  # noqa: E402
from tests.synth import frames as fx  # noqa: E402

SHAPE = (2048, 1024)  # 2_097_152 px -> passes the >=2 MP GPU gate
N_FRAMES = 10


def gpu_idle() -> tuple[bool, str]:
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


def run_stack(lights, out: Path, device: str, rej: Path | None = None) -> Path:
    stack_fits(
        lights, out,
        device=device, workers=4, tile_mb=64,
        bias_path=None, dark_path=None, flat_path=None,
        dark_bias_subtracted=False, register_grbg=True, cfa_pattern=None,
        registration_model="translation", combine="sigma-clip",
        sigma_low=3.0, sigma_high=3.0, sigma_iterations=3,
        reject_saturated=False, warm_fraction=0.0, cfa_split=False,
        normalize="none", auto_weight=False, allow_method_fallback=False,
        rejection_map=rej, drizzle=False, overwrite=True, resume=False,
        virtual_dither=False,
    )
    return out


def data_sha256(path: Path) -> str:
    data = fits.getdata(path)
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def main() -> int:
    idle, reason = gpu_idle()
    print(f"GPU idle check: {idle} ({reason})")
    if not idle:
        print("SKIP: GPU busy — no GPU work done (CPU-only numbers still computed)")
    try:
        from astrostack.gpu.registration_gpu import (
            phase_translation_batch,
            prepare_registration_luminance,
        )
        gpu_stack_ok = True
    except Exception as exc:  # pragma: no cover
        phase_translation_batch = None
        prepare_registration_luminance = None
        gpu_stack_ok = False
        print(f"GPU stack unavailable: {exc}")

    with tempfile.TemporaryDirectory(prefix="phase4_probe_") as td:
        root = Path(td)
        truth = fx.registration_truth()
        shifts = fx.make_frame_shifts(N_FRAMES, max_drift=8.0)
        lights = fx.write_registration_lights(
            root / "lights", N_FRAMES, SHAPE, truth,
            mode="noisy", pattern="GRBG", shifts=shifts,
        )

        # 1. Registration estimate parity through the wired fast path.
        cpu_est = _estimate_registrations(
            lights, SHAPE, model="translation", saturation_limits={},
            cfa_patterns={p: "GRBG" for p in lights},
            warm_fraction=0.0, workers=2, use_gpu=False,
        )
        if idle and gpu_stack_ok:
            t0 = time.perf_counter()
            gpu_est = _estimate_registrations(
                lights, SHAPE, model="translation", saturation_limits={},
                cfa_patterns={p: "GRBG" for p in lights},
                warm_fraction=0.0, workers=2, use_gpu=True,
            )
            reg_gpu_s = time.perf_counter() - t0
            worst = 0.0
            for i, (c, g) in enumerate(zip(cpu_est[1:], gpu_est[1:]), start=1):
                d = max(abs(c.dx - g.dx), abs(c.dy - g.dy))
                worst = max(worst, d)
                if d > 0.12:
                    print(f"  frame {i} CPU ({c.dx:.4f},{c.dy:.4f}) GPU ({g.dx:.4f},{g.dy:.4f}) delta {d:.4f}")
            print(f"registration parity: worst |delta| = {worst:.4f} superpixel px (GPU phase {reg_gpu_s:.2f}s)")
            print(f"  methods: CPU={cpu_est[1].method} GPU={gpu_est[1].method}")
        else:
            print("registration parity: SKIPPED (GPU busy/unavailable)")

        # 2. End-to-end stack parity (CPU vs CUDA) with sigma-clip + rejection maps.
        cpu_out = run_stack(lights, root / "stack_cpu.fits", "cpu", rej=root / "rej_cpu.fits")
        cpu_data = np.asarray(fits.getdata(cpu_out), dtype=np.float64)
        if idle and gpu_stack_ok:
            t0 = time.perf_counter()
            gpu_out = run_stack(lights, root / "stack_gpu.fits", "cuda", rej=root / "rej_gpu.fits")
            stack_gpu_s = time.perf_counter() - t0
            gpu_data = np.asarray(fits.getdata(gpu_out), dtype=np.float64)
            nan_a, nan_b = np.isnan(gpu_data), np.isnan(cpu_data)
            a = np.where(nan_a, 0.0, gpu_data)
            b = np.where(nan_b, 0.0, cpu_data)
            absdiff = np.abs(a - b)
            denom = np.maximum(np.abs(a), np.abs(b))
            within = (absdiff <= 1e-5 * denom) | (absdiff <= 1e-9)
            bad = 1.0 - within.mean()
            print(f"stack parity: max|delta|={float(absdiff.max()):.3e} "
                  f"bad_frac(>1e-5 rel)={bad:.3e} shape={cpu_data.shape} "
                  f"(GPU stack {stack_gpu_s:.1f}s)")
            if np.array_equal(nan_a, nan_b):
                print("  NaN placement: identical")
            rej_cpu = np.asarray(fits.getdata(root / "rej_cpu.fits") if (root / "rej_cpu.fits").exists() else None)
            rej_gpu = np.asarray(fits.getdata(root / "rej_gpu.fits") if (root / "rej_gpu.fits").exists() else None)
            if rej_cpu is not None and rej_gpu is not None:
                flips = int(np.sum((rej_cpu != 0) != (rej_gpu != 0)))
                print(f"  rejection-map clip flips: {flips} of {rej_cpu.size}")
            # determinism: second GPU run
            t0 = time.perf_counter()
            gpu_out2 = run_stack(lights, root / "stack_gpu2.fits", "cuda")
            det_s = time.perf_counter() - t0
            same = data_sha256(gpu_out) == data_sha256(gpu_out2)
            print(f"  GPU determinism: two runs sha256-identical = {same} (2nd run {det_s:.1f}s)")
        else:
            print("stack parity: SKIPPED (GPU busy/unavailable)")

        # 3. CPU-only reference numbers (always computed).
        t0 = time.perf_counter()
        stack_fits(
            lights, root / "stack_cpu_time.fits", device="cpu", workers=4,
            tile_mb=64, register_grbg=True, cfa_pattern=None,
            registration_model="translation", combine="mean",
            reject_saturated=False, warm_fraction=0.0, cfa_split=False,
            normalize="none", auto_weight=False, allow_method_fallback=False,
            rejection_map=None, drizzle=False, overwrite=True, resume=False,
            virtual_dither=False,
        )
        print(f"CPU mean-combine stack (reference): {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
