"""Probe: real-canary end-to-end sigma-clip clip-decision parity at tight sigma.

Reproduces the phase-4 flagged anomaly (CPU 582 vs GPU 1 rejected samples at
sigma=1.6) on the real 30-frame Seestar canary
(reports/acceptance_825/canary_work/frames30). Runs the identical CLI stack
command for both devices at sigma=1.6 and sigma=3.0, with rejection maps so
per-sample clip decisions are counted. GPU stage runs only when the GPU is
idle (strictly sequential; self-skips otherwise). CPU stage always runs.

Run:  py -3.13 reports/perf_cpu_gpu/probe_sigma_e2e_canary.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from astrostack.fits_stack import stack_fits  # noqa: E402

FRAMES30 = Path(
    r"D:\tapcode\AstroStack\reports\acceptance_825\canary_work\frames30"
)
OUTDIR = Path(r"D:\tapcode\AstroStack\reports\perf_cpu_gpu\probe_canary_out")


def gpu_idle() -> tuple[bool, str]:
    own_pid = str(os.getpid())
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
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


def run_device(lights, out: Path, rej: Path, device: str, sigma: float) -> dict:
    stack_fits(
        lights, out,
        device=device, workers=4, tile_mb=64,
        bias_path=None, dark_path=None, flat_path=None,
        dark_bias_subtracted=False, register_grbg=True, cfa_pattern=None,
        registration_model="translation", combine="sigma-clip",
        sigma_low=sigma, sigma_high=sigma, sigma_iterations=3,
        reject_saturated=False, warm_fraction=0.0, cfa_split=False,
        normalize="none", auto_weight=False, allow_method_fallback=False,
        rejection_map=rej, drizzle=False, overwrite=True, resume=False,
        virtual_dither=False,
    )
    stack = np.asarray(fits.getdata(out), dtype=np.float64)
    # Raw per-frame sidecar mask: uint8 (N, H, W).
    raw = np.fromfile(rej, dtype=np.uint8)
    h, w = stack.shape[1:] if stack.ndim == 3 else stack.shape
    n = len(lights)
    assert raw.size == n * h * w, (
        f"raw mask size {raw.size} != {n}*{h}*{w}"
    )
    mask = raw.reshape(n, h, w).astype(bool)
    return {
        "stack": stack,
        "mask": mask,
        "rejected_total": int(mask.sum()),
        "per_frame_rejected": [int(mask[i].sum()) for i in range(n)],
        "nan_frac": float(np.isnan(stack).mean()),
    }


def run_streaming(lights, out: Path, device: str, sigma: float) -> np.ndarray:
    """Streaming TileStacker path (no rejection map) — the exact moment-loop
    surface the anomaly points at; decisions are not exposed, only the
    stack, which we use to bound whether the loop itself diverges."""
    stack_fits(
        lights, out,
        device=device, workers=4, tile_mb=64,
        bias_path=None, dark_path=None, flat_path=None,
        dark_bias_subtracted=False, register_grbg=True, cfa_pattern=None,
        registration_model="translation", combine="sigma-clip",
        sigma_low=sigma, sigma_high=sigma, sigma_iterations=3,
        reject_saturated=False, warm_fraction=0.0, cfa_split=False,
        normalize="none", auto_weight=False, allow_method_fallback=False,
        rejection_map=None, drizzle=False, overwrite=True, resume=False,
        virtual_dither=False,
    )
    return np.asarray(fits.getdata(out), dtype=np.float64)


def main() -> int:
    if not FRAMES30.is_dir():
        print(f"canary frames not found at {FRAMES30}")
        return 1
    lights = sorted(FRAMES30.glob("*.fit"))
    print(f"canary frames: {len(lights)} from {FRAMES30}")
    OUTDIR.mkdir(exist_ok=True)
    idle, reason = gpu_idle()
    print(f"GPU idle: {idle} ({reason})")
    for sigma in (1.6, 3.0):
        print("=" * 78)
        print(f"sigma={sigma}")
        cpu_out = OUTDIR / f"probe_sigma_cpu_{sigma}.fits"
        cpu_rej = OUTDIR / f"probe_sigma_cpu_{sigma}.map"
        cpu = run_device(lights, cpu_out, cpu_rej, "cpu", sigma)
        print(f"  CPU rejected total : {cpu['rejected_total']} "
              f"(per frame {cpu['per_frame_rejected']})")
        if not idle:
            print("  CUDA: SKIPPED (GPU busy)")
            continue
        cuda_out = OUTDIR / f"probe_sigma_cuda_{sigma}.fits"
        cuda_rej = OUTDIR / f"probe_sigma_cuda_{sigma}.map"
        cuda = run_device(lights, cuda_out, cuda_rej, "cuda", sigma)
        print(f"  CUDA rejected total: {cuda['rejected_total']} "
              f"(per frame {cuda['per_frame_rejected']})")
        flips = int(np.count_nonzero(cpu["mask"] != cuda["mask"]))
        print(f"  clip-decision flip samples: {flips} "
              f"({flips / cpu['mask'].size:.3e})")
        if flips:
            flip_map = cpu["mask"] != cuda["mask"]
            # Where do the flips live? NaN-border share vs interior.
            stack_nan = np.isnan(cpu["stack"])
            per_pixel_flip = flip_map.any(axis=0)
            border = np.zeros(per_pixel_flip.shape, dtype=bool)
            border[32:-32, 32:-32] = True
            flip_interior = per_pixel_flip & border
            flip_border = per_pixel_flip & ~border
            print(f"  flip pixels: {int(per_pixel_flip.sum())} total, "
                  f"{int(flip_border.sum())} in 32px border, "
                  f"{int(flip_interior.sum())} interior; "
                  f"stack-NaN at flips: "
                  f"{int((per_pixel_flip & stack_nan).sum())}")
        a, b = cpu["stack"], cuda["stack"]
        nan_eq = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        fin = np.isfinite(a) & np.isfinite(b)
        max_abs = float(np.max(np.abs(a[fin] - b[fin])))
        denom = np.maximum(np.abs(a[fin]), np.abs(b[fin]))
        within = (np.abs(a[fin] - b[fin]) <= 1e-5 * denom) | (
            np.abs(a[fin] - b[fin]) <= 1e-9
        )
        bad = 1.0 - float(within.mean())
        print(f"  NaN placement equal: {nan_eq}; max|d| stack: {max_abs:.3e}; "
              f"bad_frac(>1e-5 rel): {bad:.3e}")
        # Streaming moment-loop parity (no rejection map).
        cpu_s = run_streaming(lights, OUTDIR / f"probe_sigma_str_cpu_{sigma}.fits",
                              "cpu", sigma)
        cuda_s = run_streaming(lights, OUTDIR / f"probe_sigma_str_cuda_{sigma}.fits",
                               "cuda", sigma)
        fin = np.isfinite(cpu_s) & np.isfinite(cuda_s)
        max_str = float(np.max(np.abs(cpu_s[fin] - cuda_s[fin])))
        denom = np.maximum(np.abs(cpu_s[fin]), np.abs(cuda_s[fin]))
        within = (np.abs(cpu_s[fin] - cuda_s[fin]) <= 1e-5 * denom) | (
            np.abs(cpu_s[fin] - cuda_s[fin]) <= 1e-9
        )
        bad_str = 1.0 - float(within.mean())
        print(f"  streaming stacks: max|d| {max_str:.3e}; "
              f"bad_frac(>1e-5 rel) {bad_str:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
