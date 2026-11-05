"""Sentinel probe: sigma-clip parity after the P0 batch-local fix.

Post-fix verification (Step 1)
------------------------------
The batch-local CUDA path (former CudaBackend.add_robust_batch: per <=8-frame
batch median/MAD, single pass, ignoring --sigma-iterations) is DELETED. CUDA
sigma-clip now runs the exact CPU reference iterative global-moment loop
(add_moment_frame / add_moment_batch + finish_moments, orchestrated by
TileStacker, pipeline.py sigma-clip branch) for sigma_iterations+1 passes.

This probe re-measures the original scenario on the fixed code:
  cpu-global   : TileStacker(CpuBackend, 'sigma-clip', 3, 3, iter=3)  [reference]
  cuda-global  : TileStacker(CudaBackend, ...) -> add_moment_batch, batch<=8
  legacy-emul8 : numpy port of the DELETED add_robust_batch math, batch=8
                 (kept for before/after contrast; see
                 probe_results_before_fix.json / PROBE_RESULTS.md)

Synthetic setup: 64 frames, 256x256 float32, sky mu=1000 ADU, sigma=20 ADU,
fixed seed. A linear trail (100 px long, 2 px wide = 200 px) of amplitude A
is injected into exactly ONE frame. Cases: clean, A in {4,6,20,100} sigma.

Metrics per case/path:
  residual    : mean(stack[trail] - background) / sigma_final (sigma/sqrt(64))
  accepted    : mean accepted-sample count at trail pixels (of 64)
  false_rej   : 1 - mean(count[clean])/64  (fraction of clean samples rejected)
  max_delta   : max |stack_path - stack_cpu_global| (ADU)

Before-fix results (2026-11-06, PROBE_RESULTS.md): cuda-batch rejected 3.42%
of clean samples (12.7x Gaussian expectation), diverged from CPU by up to
5.12 ADU = 2.05 sigma_final, and at batch<=2 rejected nothing (100-sigma
trail leaked 12.5 sigma_final).

Theory (see PROBE_RESULTS.md):
  sigma_final = sigma/sqrt(64) = sigma/8
  undetected trail leak: A/64 ADU = A/(8*sigma) sigma_final
  8-sample batch MAD with one A-outlier: outlier is rank 8/8, so MAD is the
  median of the 7 remaining |N(0,sigma)| order stats (mean of 4th and 5th).
  Gaussian false rejection at known +-3 sigma: 0.26998% per sample.

Run:  PYTHONPATH=src py -3.13 reports/sentinel_probe/probe_batch_clip.py [--no-cuda]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from astrostack.backends import CpuBackend  # noqa: E402
from astrostack.pipeline import TileStacker  # noqa: E402

# ---------------------------------------------------------------- constants
N_FRAMES = 64
H = W = 256
MU = 1000.0
SIGMA = 20.0
SIGMA_LOW = 3.0
SIGMA_HIGH = 3.0
SIGMA_ITERS = 3
SEED = 42
TRAIL_ROWS = (100, 102)  # 2 px wide
TRAIL_COLS = (100, 200)  # 100 px long -> 200 px
TRAIL_FRAME = 7  # lands inside the first 8-frame batch
CASES = [0.0, 4.0, 6.0, 20.0, 100.0]  # x SIGMA
SIGMA_FINAL = SIGMA / np.sqrt(N_FRAMES)
P_KNOWN_3SIG = 0.26998  # % false rejection, known Gaussian moments, +-3 sigma


def make_stack(amp_sigma: float) -> np.ndarray:
    """64x256x256 float32, sky+noise, optional trail in TRAIL_FRAME."""
    rng = np.random.default_rng(SEED)
    frames = (MU + rng.normal(0.0, SIGMA, (N_FRAMES, H, W))).astype(np.float32)
    if amp_sigma > 0.0:
        frames[TRAIL_FRAME, TRAIL_ROWS[0] : TRAIL_ROWS[1], TRAIL_COLS[0] : TRAIL_COLS[1]] += (
            amp_sigma * SIGMA
        )
    return frames


def trail_mask() -> np.ndarray:
    m = np.zeros((H, W), dtype=bool)
    m[TRAIL_ROWS[0] : TRAIL_ROWS[1], TRAIL_COLS[0] : TRAIL_COLS[1]] = True
    return m


# ------------------------------------------------------------ stack helpers
def tiles(frames: np.ndarray):
    for i in range(frames.shape[0]):
        yield frames[i]


def stack_cuda_global(
    backend, frames: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact replica of the post-fix TileStacker.run sigma-clip CUDA branch
    (batched global-moment loop), also returning the final counts."""
    cp = backend._cp
    shape = (H, W)
    batch = max(1, int(backend.recommended_batch_size(shape)))
    center = None
    spread = None
    final_mean = None
    final_count = None
    for _ in range(SIGMA_ITERS + 1):
        acc = backend.create_moment_accumulator(shape)
        buf = []
        for frame in tiles(frames):
            buf.append(frame)
            if len(buf) >= batch:
                backend.add_moment_batch(
                    acc,
                    np.stack(buf, axis=0).astype(np.float32, copy=False),
                    center=center,
                    spread=spread,
                    sigma_low=SIGMA_LOW,
                    sigma_high=SIGMA_HIGH,
                )
                buf.clear()
        if buf:
            backend.add_moment_batch(
                acc,
                np.stack(buf, axis=0).astype(np.float32, copy=False),
                center=center,
                spread=spread,
                sigma_low=SIGMA_LOW,
                sigma_high=SIGMA_HIGH,
            )
        center, spread = backend.finish_moments(acc)
        final_mean = center
        final_count = cp.asnumpy(acc[2]).copy()
        backend.release(acc)
    return final_mean, final_count


def stack_cpu_global(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact replica of TileStacker.run sigma-clip CPU branch (counts too)."""
    be = CpuBackend()
    shape = (H, W)
    center = None
    spread = None
    final_mean = None
    final_count = None
    for _ in range(SIGMA_ITERS + 1):
        acc = be.create_moment_accumulator(shape)
        for frame in tiles(frames):
            be.add_moment_frame(
                acc,
                frame,
                center=center,
                spread=spread,
                sigma_low=SIGMA_LOW,
                sigma_high=SIGMA_HIGH,
            )
        center, spread = be.finish_moments(acc)
        final_mean = center
        total, _sq, count = acc
        final_count = count.copy()
        del total, _sq
    return final_mean, final_count


def stack_cpu_emul_batch(frames: np.ndarray, batch: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Numpy port of CudaBackend.add_robust_batch (identical math, batch=8)."""
    total = np.zeros((H, W), dtype=np.float64)
    count = np.zeros((H, W), dtype=np.uint32)
    for start in range(0, N_FRAMES, batch):
        chunk = frames[start : start + batch]
        values = chunk.astype(np.float32)
        finite = np.isfinite(values)
        safe = np.where(finite, values, np.nan)
        centre = np.nanmedian(safe, axis=0)
        deviation = np.abs(values - centre)
        spread = np.nanmedian(np.where(finite, deviation, np.nan), axis=0) * 1.4826
        scale = np.maximum(spread, np.maximum(np.abs(centre) * 1e-6, 1e-6))
        lower = centre - SIGMA_LOW * scale
        upper = centre + SIGMA_HIGH * scale
        accepted = finite & ((values >= lower) & (values <= upper))
        total += np.sum(np.where(accepted, values, 0), axis=0, dtype=np.float64)
        count += np.sum(accepted, axis=0, dtype=np.uint32)
    out = np.full((H, W), np.nan, dtype=np.float32)
    np.divide(total, count, out=out, where=count != 0, casting="unsafe")
    return out, count


def metrics(stack: np.ndarray, count: np.ndarray, tmask: np.ndarray) -> dict:
    background = float(np.median(stack[~tmask]))
    residual = float(np.mean(stack[tmask]) - background)
    clean_counts = count[~tmask].astype(np.float64)
    trail_counts = count[tmask].astype(np.float64)
    return {
        "residual_sigma_final": residual / SIGMA_FINAL,
        "residual_adu": residual,
        "accepted_trail_mean": float(np.mean(trail_counts)),
        "accepted_trail_min": float(np.min(trail_counts)),
        "false_rej_clean_pct": float(100.0 * (1.0 - np.mean(clean_counts) / N_FRAMES)),
        "clean_pixels_with_any_rej_pct": float(
            100.0 * np.mean(clean_counts < N_FRAMES)
        ),
    }


# -------------------------------------------------------- theory (analytic)
def half_normal_order_moment(k: int, n: int) -> float:
    """E[X_(k)] for n i.i.d. half-normal(1) draws, via order-stat density.

    f_(k)(x) = n!/((k-1)!(n-k)!) * f(x) * F(x)^(k-1) * (1-F(x))^(n-k)
    with half-normal pdf f(x) = 2*phi(x) (x>=0), CDF F(x) = erf(x/sqrt(2)).
    """
    from math import erf, factorial

    x = np.linspace(1e-9, 8.0, 400_000)
    pdf = 2.0 * np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)  # half-normal pdf
    erf_vec = np.vectorize(lambda v: erf(v / np.sqrt(2.0)))
    F = erf_vec(x)
    c = factorial(n) // (factorial(k - 1) * factorial(n - k))
    dens = c * pdf * F ** (k - 1) * (1.0 - F) ** (n - k)
    return float(np.trapezoid(x * dens, x))


def probability_mc(n_draws: int = 4_000_000) -> dict:
    """High-N probability Monte-Carlo for the 8-sample batch clip.

    Pure probability, independent of the stacked-data seed: one batch of
    8 samples (7 clean N(0,1) + 1 outlier of amplitude A), clip at
    median +- 3 * 1.4826 * MAD(8 deviations). Estimates keep probability
    of the outlier, clean-sample false-rejection rate, and MAD bias.
    """
    rng = np.random.default_rng(20261106)
    out = {}
    # MAD bias, clean batch (all 8 Gaussian)
    x = rng.standard_normal((n_draws, 8))
    med = np.median(x, axis=1)
    dev = np.abs(x - med[:, None])
    mad8 = np.median(dev, axis=1) * 1.4826
    out["mad8_scale_clean_over_sigma"] = float(np.mean(mad8))
    out["mad8_scale_clean_sd_over_sigma"] = float(np.std(mad8))
    out["fr_clean_batch_pct"] = float(
        100.0 * np.mean(np.abs(x - med[:, None]) > 3.0 * mad8[:, None])
    )
    for a in [4.0, 6.0, 20.0, 100.0]:
        xb = rng.standard_normal((n_draws, 8))
        xb[:, 7] += a
        medb = np.median(xb, axis=1)
        devb = np.abs(xb - medb[:, None])
        madb = np.median(devb, axis=1) * 1.4826
        keep = np.abs(xb[:, 7] - medb) <= 3.0 * madb
        out[f"keep_A={a}"] = float(np.mean(keep))
        out[f"mad8_scale_withA{a}_over_sigma"] = float(np.mean(madb))
    return out


def theory_block() -> dict:
    from math import erf, sqrt

    # 8-sample batch, one A-outlier: MAD = median of 7 half-normal draws
    e4 = half_normal_order_moment(4, 7)
    e5 = half_normal_order_moment(5, 7)
    mad_sigma = 0.5 * (e4 + e5)  # in sigma units
    scale_sigma = 1.4826 * mad_sigma
    # CPU global-moment pass-2 rejection window for one A-outlier among 64
    # var = sigma^2 * (63/64) + A^2 * 63/4096 ; mean shift = A/64
    cpu_window = {}
    for a in [4.0, 6.0, 20.0, 100.0]:
        var = (63.0 / 64.0) + a * a * 63.0 / 4096.0
        std = sqrt(var)
        window = 3.0 * std
        dev = a - a / 64.0
        cpu_window[f"A={a}"] = {
            "pass1_std_sigma": std,
            "clip_halfwindow_sigma": window,
            "outlier_deviation_sigma": dev,
            "rejected_pass2": bool(dev > window),
        }
    return {
        "sigma_final_adu": SIGMA_FINAL,
        "leak_residual_sigma_final_undetected": {
            f"A={a}": a / 8.0 for a in [4.0, 6.0, 20.0, 100.0]
        },
        "batch_mad_n7_expected_sigma": mad_sigma,
        "batch_scale_n7_expected_sigma": scale_sigma,
        "batch_reject_threshold_approx_sigma": 3.0 * scale_sigma,
        "gaussian_false_rej_known3sigma_pct": P_KNOWN_3SIG,
        "cpu_global_pass2": cpu_window,
        "probability_mc_n8": probability_mc(),
    }


# ----------------------------------------------------------------- driver
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cuda", action="store_true")
    args = ap.parse_args()

    tmask = trail_mask()
    results: dict = {
        "meta": {
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_frames": N_FRAMES,
            "shape": f"{H}x{W}",
            "mu": MU,
            "sigma": SIGMA,
            "sigma_final": SIGMA_FINAL,
            "seed": SEED,
            "trail_frame": TRAIL_FRAME,
            "trail_px": 200,
            "sigma_low": SIGMA_LOW,
            "sigma_high": SIGMA_HIGH,
            "sigma_iterations": SIGMA_ITERS,
        },
        "theory": theory_block(),
        "cases": {},
    }

    cuda_error = None
    cuda_backend = None
    if not args.no_cuda:
        try:
            from astrostack.backends import CudaBackend

            cuda_backend = CudaBackend()
            batch = cuda_backend.recommended_batch_size((H, W))
            results["meta"]["cuda_recommended_batch"] = int(batch)
        except Exception as exc:  # noqa: BLE001
            cuda_error = f"{type(exc).__name__}: {exc}"
            cuda_backend = None
            results["meta"]["cuda_status"] = f"UNTESTED ({cuda_error})"

    for a in CASES:
        key = "clean" if a == 0.0 else f"A={a}sigma"
        frames = make_stack(a)
        case: dict = {}

        # CPU global-moment reference (+ TileStacker cross-check)
        t0 = time.perf_counter()
        ref_stack, ref_count = stack_cpu_global(frames)
        dt_cpu = time.perf_counter() - t0
        ts = TileStacker(
            backend=CpuBackend(),
            method="sigma-clip",
            sigma_low=SIGMA_LOW,
            sigma_high=SIGMA_HIGH,
            sigma_iterations=SIGMA_ITERS,
        )
        ts_out = ts.run(lambda f=frames: tiles(f), shape=(H, W), frame_count=N_FRAMES)
        repl_check = float(np.max(np.abs(ts_out - ref_stack)))
        m = metrics(ref_stack, ref_count, tmask)
        m["tilestacker_replica_max_delta_adu"] = repl_check
        m["duration_s"] = round(dt_cpu, 3)
        case["cpu-global"] = m

        # Legacy batch-local emulation (deleted add_robust_batch, batch=8),
        # kept for before/after contrast.
        emul_stack, emul_count = stack_cpu_emul_batch(frames, batch=8)
        m = metrics(emul_stack, emul_count, tmask)
        m["max_delta_vs_cpu_global_adu"] = float(np.max(np.abs(emul_stack - ref_stack)))
        case["legacy-emul8"] = m

        # CUDA global-moment path (post-fix production semantics)
        if cuda_backend is not None:
            try:
                t0 = time.perf_counter()
                cuda_stack, cuda_count = stack_cuda_global(cuda_backend, frames)
                dt = time.perf_counter() - t0
                m = metrics(cuda_stack, cuda_count, tmask)
                m["max_delta_vs_cpu_global_adu"] = float(
                    np.max(np.abs(cuda_stack - ref_stack))
                )
                m["max_delta_vs_legacy_emul8_adu"] = float(
                    np.max(np.abs(cuda_stack - emul_stack))
                )
                m["duration_s"] = round(dt, 3)
                # Cross-check the replica against the production runner.
                ts = TileStacker(
                    backend=cuda_backend,
                    method="sigma-clip",
                    sigma_low=SIGMA_LOW,
                    sigma_high=SIGMA_HIGH,
                    sigma_iterations=SIGMA_ITERS,
                )
                ts_out = ts.run(
                    lambda f=frames: tiles(f), shape=(H, W), frame_count=N_FRAMES
                )
                m["tilestacker_replica_max_delta_adu"] = float(
                    np.max(np.abs(ts_out - cuda_stack))
                )
                case["cuda-global"] = m
            except Exception as exc:  # noqa: BLE001
                case["cuda-global"] = f"UNTESTED ({type(exc).__name__}: {exc})"
        else:
            case["cuda-global"] = "UNTESTED (backend unavailable)"

        results["cases"][key] = case
        print(f"case {key}: done", flush=True)

    if cuda_backend is None and cuda_error:
        results["meta"]["cuda_status"] = f"UNTESTED ({cuda_error})"

    # Trail-specific derivation: residual above the clean baseline and the
    # implied fraction of trail pixels that kept the outlier.
    derived: dict = {}
    for path in ("cpu-global", "legacy-emul8", "cuda-global"):
        clean = results["cases"]["clean"].get(path)
        if not isinstance(clean, dict):
            continue
        base = clean["residual_adu"]
        for a in [4.0, 6.0, 20.0, 100.0]:
            case = results["cases"][f"A={a}sigma"].get(path)
            if not isinstance(case, dict):
                continue
            leak_adu = case["residual_adu"] - base
            keep_rate = max(0.0, min(1.0, leak_adu * N_FRAMES / (a * SIGMA)))
            derived[f"{path} A={a}"] = {
                "leak_adu_vs_clean": round(leak_adu, 4),
                "leak_sigma_final": round(leak_adu / SIGMA_FINAL, 4),
                "theory_full_leak_sigma_final": round(a / 8.0, 4),
                "implied_keep_rate": round(keep_rate, 4),
            }
    results["trail_specific"] = derived

    # Batch-size degeneracy of the DELETED batch-local path: at batch<=2
    # its median/MAD window always contains every sample (window half-width
    # 2.22*|x1-x2| vs max deviation 0.5*|x1-x2|), so NOTHING could ever be
    # rejected. Kept (emulated) as the documented before-fix failure mode.
    frames100 = make_stack(100.0)
    b2_stack, b2_count = stack_cpu_emul_batch(frames100, batch=2)
    results["legacy_batch2_degeneracy"] = {
        "A=100sigma": {
            "min_accepted_count": int(np.min(b2_count)),
            "any_rejection": bool(np.any(b2_count < N_FRAMES)),
            "leak_adu_vs_clean": round(
                float(np.mean(b2_stack[tmask])) - float(np.median(b2_stack[~tmask]))
                - results["cases"]["clean"]["legacy-emul8"]["residual_adu"],
                4,
            ),
            "leak_sigma_final_theory_full": 12.5,
        }
    }

    out = Path(__file__).parent / "probe_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
