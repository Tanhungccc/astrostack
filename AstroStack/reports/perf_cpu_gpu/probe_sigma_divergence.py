"""Probe: CPU vs CUDA sigma-clip global-moment clip-decision parity.

Reproduces the flagged anomaly (CPU clips hundreds, CUDA clips ~1 at
sigma=1.6 on noisy synthetic frames) with a minimal deterministic case and
records, per pass and per frame, exactly which samples each backend rejects.
Also tracks the pass-by-pass center/spread statistics on both devices to
localise where the decisions diverge (window math vs accumulation).

Run:  py -3.13 reports/perf_cpu_gpu/probe_sigma_divergence.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from astrostack.backends import CpuBackend  # noqa: E402
from astrostack.pipeline import TileStacker  # noqa: E402

os.environ.setdefault("ASTROSTACK_CUDA_BATCH", "8")

N_FRAMES = 12
SIZE = 32
SKY = 1000.0
NOISE = 20.0
SEED = 20261106


def synthetic_frames(seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frames = (SKY + rng.normal(0.0, NOISE, (N_FRAMES, SIZE, SIZE))).astype(
        np.float32
    )
    # Injected spikes: a bright trail in frames 4 and 5 (spatially
    # disjoint), a couple of hot pixels, and a moderate outlier.
    frames[4, 8:10, 4:28] += 100.0 * NOISE   # satellite trail (frame 4)
    frames[5, 20:22, 4:28] += 100.0 * NOISE   # satellite trail (frame 5)
    frames[6, 12, 12] += 50.0 * NOISE         # hot pixel
    frames[9, 27, 27] += 30.0 * NOISE         # hot pixel
    frames[2, 0, 0] += 6.0 * NOISE            # moderate outlier
    return frames


def stack_moments_with_counts(backend, frames, *, sigma_low, sigma_high,
                              iterations=3, batch_size=None):
    """Mirror TileStacker's sigma-clip pass loop; also return per-pass
    center/spread and the final accepted counts."""
    shape = frames.shape[1:]
    add_batch = getattr(backend, "add_moment_batch", None)
    if add_batch is not None and batch_size is None:
        batch_size = max(
            1,
            int(getattr(backend, "recommended_batch_size", lambda _s: 1)(shape)),
        )
    centers, spreads = [], []
    center = spread = None
    final_mean = final_count = None
    for _ in range(iterations + 1):
        accumulator = backend.create_moment_accumulator(shape)
        try:
            if add_batch is not None:
                for start in range(0, frames.shape[0], batch_size):
                    add_batch(
                        accumulator,
                        np.stack(frames[start:start + batch_size], axis=0)
                        .astype(np.float32, copy=False),
                        center=center,
                        spread=spread,
                        sigma_low=sigma_low,
                        sigma_high=sigma_high,
                    )
            else:
                for frame in frames:
                    backend.add_moment_frame(
                        accumulator, frame,
                        center=center, spread=spread,
                        sigma_low=sigma_low, sigma_high=sigma_high,
                    )
            center, spread = backend.finish_moments(accumulator)
            centers.append(center.copy())
            spreads.append(spread.copy())
            final_mean = center
            final_count = (
                accumulator[2].get()
                if hasattr(accumulator[2], "get")
                else accumulator[2].copy()
            )
        finally:
            backend.release(accumulator)
    return final_mean, final_count, centers, spreads


def rejection_counts(frames, center, spread, *, sigma_low, sigma_high):
    """Host-side replica of a pass's clip decisions (per-frame rejected
    sample counts) given the previous pass's center/spread."""
    valid = np.isfinite(frames)
    if center is None or spread is None:
        return np.zeros(frames.shape[0], dtype=int)
    can_clip = np.isfinite(center) & np.isfinite(spread)
    lower = center - sigma_low * spread
    upper = center + sigma_high * spread
    rejected = valid & can_clip & ((frames < lower) | (frames > upper))
    return rejected.reshape(frames.shape[0], -1).sum(axis=1)


def run_probe(sigma_low: float, sigma_high: float) -> dict:
    frames = synthetic_frames()
    total_samples = frames.shape[0] * int(np.prod(frames.shape[1:]))
    cpu = stack_moments_with_counts(CpuBackend(), frames, sigma_low=sigma_low,
                                    sigma_high=sigma_high)
    from astrostack.backends import CudaBackend
    cuda = stack_moments_with_counts(CudaBackend(), frames, sigma_low=sigma_low,
                                     sigma_high=sigma_high)

    (cpu_mean, cpu_counts, cpu_centers, cpu_spreads) = cpu
    (cuda_mean, cuda_counts, cuda_centers, cuda_spreads) = cuda

    cpu_rej = total_samples - int(cpu_counts.sum())
    cuda_rej = total_samples - int(cuda_counts.sum())

    flip = int(np.count_nonzero(cuda_counts != cpu_counts))
    flip_frac = flip / cpu_counts.size

    # First divergent pixel.
    diff = np.argwhere(cuda_counts != cpu_counts)
    first_div = None
    if diff.size:
        first_div = (int(diff[0][0]), int(diff[0][1]))

    per_pass_rej_cpu = [
        int(rejection_counts(frames, c, s, sigma_low=sigma_low,
                             sigma_high=sigma_high).sum())
        for c, s in zip(cpu_centers[:-1], cpu_spreads[:-1])
    ]
    per_pass_rej_cuda = [
        int(rejection_counts(frames, c, s, sigma_low=sigma_low,
                             sigma_high=sigma_high).sum())
        for c, s in zip(cuda_centers[:-1], cuda_spreads[:-1])
    ]
    per_frame_rej_cpu = rejection_counts(
        frames, cpu_centers[-1], cpu_spreads[-1],
        sigma_low=sigma_low, sigma_high=sigma_high,
    )
    per_frame_rej_cuda = rejection_counts(
        frames, cuda_centers[-1], cuda_spreads[-1],
        sigma_low=sigma_low, sigma_high=sigma_high,
    )

    # Pass-by-pass center/spread deltas.
    center_deltas = [
        float(np.nanmax(np.abs(a - b))) if np.any(np.isfinite(a - b)) else 0.0
        for a, b in zip(cpu_centers, cuda_centers)
    ]
    spread_deltas = [
        float(np.nanmax(np.abs(a - b))) if np.any(np.isfinite(a - b)) else 0.0
        for a, b in zip(cpu_spreads, cuda_spreads)
    ]

    # Final stack parity.
    nan_eq = bool(np.array_equal(np.isnan(cpu_mean), np.isnan(cuda_mean)))
    fin = np.isfinite(cpu_mean) & np.isfinite(cuda_mean)
    max_abs_delta = float(np.max(np.abs(cpu_mean[fin] - cuda_mean[fin])))

    return {
        "sigma": sigma_low,
        "total_samples": total_samples,
        "cpu_rejected_total": cpu_rej,
        "cuda_rejected_total": cuda_rej,
        "flip_pixels": flip,
        "flip_frac": flip_frac,
        "first_divergent_pixel": first_div,
        "per_pass_rej_cpu": per_pass_rej_cpu,
        "per_pass_rej_cuda": per_pass_rej_cuda,
        "per_frame_rej_cpu": per_frame_rej_cpu.tolist(),
        "per_frame_rej_cuda": per_frame_rej_cuda.tolist(),
        "center_max_delta_per_pass": center_deltas,
        "spread_max_delta_per_pass": spread_deltas,
        "nan_placement_equal": nan_eq,
        "max_abs_stack_delta": max_abs_delta,
        "cpu_mean_first8": [round(float(v), 6) for v in cpu_mean.ravel()[:8]],
        "cuda_mean_first8": [round(float(v), 6) for v in cuda_mean.ravel()[:8]],
    }


def gpu_idle() -> tuple[bool, str]:
    import subprocess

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


def run_e2e(sigma: float) -> dict:
    """Stage 2: full end-to-end repro (synth noisy CFA lights -> stack) at
    tight sigma, both devices, mirroring the phase-4 probe geometry."""
    import tempfile

    import astropy.io.fits as pyfits

    from astrostack.fits_stack import stack_fits
    from tests.synth import frames as fx

    shape = (2048, 1024)
    n = 10
    with tempfile.TemporaryDirectory(prefix="sigma_div_probe_") as td:
        root = Path(td)
        truth = fx.registration_truth()
        shifts = fx.make_frame_shifts(n, max_drift=8.0)
        lights = fx.write_registration_lights(
            root / "lights", n, shape, truth,
            mode="noisy", pattern="GRBG", shifts=shifts,
        )
        common = dict(
            device=None, workers=4, tile_mb=64,
            bias_path=None, dark_path=None, flat_path=None,
            dark_bias_subtracted=False, register_grbg=True, cfa_pattern=None,
            registration_model="translation", combine="sigma-clip",
            sigma_low=sigma, sigma_high=sigma, sigma_iterations=3,
            reject_saturated=False, warm_fraction=0.0, cfa_split=False,
            normalize="none", auto_weight=False, allow_method_fallback=False,
            rejection_map=None, drizzle=False, overwrite=True, resume=False,
            virtual_dither=False,
        )
        results = {}
        for device in ("cpu", "cuda"):
            out = root / f"stack_{device}.fits"
            rej = root / f"rej_{device}.map"
            stack_fits(lights, out, device=device, rejection_map=rej, **common)
            stack = np.asarray(pyfits.getdata(out), dtype=np.float64)
            raw = np.fromfile(rej, dtype=np.uint8)
            h, w = stack.shape[1:] if stack.ndim == 3 else stack.shape
            assert raw.size == n * h * w
            mask = raw.reshape(n, h, w).astype(bool)
            results[device] = {
                "stack": stack,
                "mask": mask,
                "rejected_total": int(mask.sum()),
                "per_frame_rejected": [int(mask[i].sum()) for i in range(n)],
                "nan_frac": float(np.isnan(stack).mean()),
            }
        cpu, cuda = results["cpu"], results["cuda"]
        a, b = cpu["stack"], cuda["stack"]
        nan_eq = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        fin = np.isfinite(a) & np.isfinite(b)
        max_abs = float(np.max(np.abs(a[fin] - b[fin])))
        denom = np.maximum(np.abs(a[fin]), np.abs(b[fin]))
        within = (np.abs(a[fin] - b[fin]) <= 1e-5 * denom) | (
            np.abs(a[fin] - b[fin]) <= 1e-9
        )
        bad_frac = 1.0 - float(within.mean())
        flip = int(np.count_nonzero(cpu["mask"] != cuda["mask"]))
        return {
            "sigma": sigma,
            "cpu_rejected_total": cpu["rejected_total"],
            "cuda_rejected_total": cuda["rejected_total"],
            "cpu_per_frame": cpu["per_frame_rejected"],
            "cuda_per_frame": cuda["per_frame_rejected"],
            "flip_samples": flip,
            "flip_frac": flip / cpu["mask"].size,
            "nan_placement_equal": nan_eq,
            "max_abs_stack_delta": max_abs,
            "bad_frac_gt_1e-5": bad_frac,
        }


def main() -> None:
    print(f"frames N={N_FRAMES} size={SIZE}x{SIZE} sky={SKY} noise={NOISE}")
    for sigma in (1.0, 1.6, 3.0):
        r = run_probe(sigma, sigma)
        print("=" * 78)
        print(f"sigma={r['sigma']}")
        print(f"  CPU rejected total : {r['cpu_rejected_total']} "
              f"(per pass {r['per_pass_rej_cpu']})")
        print(f"  CUDA rejected total: {r['cuda_rejected_total']} "
              f"(per pass {r['per_pass_rej_cuda']})")
        print(f"  flip pixels: {r['flip_pixels']} ({r['flip_frac']:.3e}) "
              f"first divergent pixel: {r['first_divergent_pixel']}")
        print(f"  per-frame rejected CPU : {r['per_frame_rej_cpu']}")
        print(f"  per-frame rejected CUDA: {r['per_frame_rej_cuda']}")
        print(f"  center max|d| per pass: {r['center_max_delta_per_pass']}")
        print(f"  spread max|d| per pass: {r['spread_max_delta_per_pass']}")
        print(f"  NaN placement equal: {r['nan_placement_equal']}; "
              f"max|d| stack: {r['max_abs_stack_delta']:.3e}")
    idle, reason = gpu_idle()
    print(f"GPU idle: {idle} ({reason})")
    if not idle:
        print("SKIP: e2e stage needs idle GPU (GPU busy)")
        return
    for sigma in (1.6, 3.0):
        r = run_e2e(sigma)
        print("=" * 78)
        print(f"E2E sigma={r['sigma']} (synth noisy CFA, 10x2048x1024)")
        print(f"  CPU rejected total : {r['cpu_rejected_total']} "
              f"(per frame {r['cpu_per_frame']})")
        print(f"  CUDA rejected total: {r['cuda_rejected_total']} "
              f"(per frame {r['cuda_per_frame']})")
        print(f"  clip-decision flip samples: {r['flip_samples']} "
              f"({r['flip_frac']:.3e})")
        print(f"  NaN placement equal: {r['nan_placement_equal']}; "
              f"max|d| stack: {r['max_abs_stack_delta']:.3e}; "
              f"bad_frac(>1e-5 rel): {r['bad_frac_gt_1e-5']:.3e}")


if __name__ == "__main__":
    main()
