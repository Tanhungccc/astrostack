"""Slice 4 rejection gates: sigma-clip CR/trail rejection on the golden corridor.

Pins the EXISTING ``--combine sigma-clip`` path (global-moment iterative
estimator, ``stack_fits`` on CPU, mono synthetic frames from
``tests/synth/frames.py``) to measurable gates (per RESEARCH_FIRST_STEP_BUILD.md
+ RISK_AUDIT_FIRST_STEP.md, slice 4):

- CR speck rejection: 20 single-frame 100-sigma cosmic-ray specks (known
       ground truth) -> output residual at every speck is bounded far below
       the no-rejection signature (which would be ~14-20 sigma_final), the
       aggregate residual is <= 0.5 sigma_final, and the rejection map flags
       the speck in exactly the offender frame.
- Satellite trail rejection: a single-frame trail (40 px long, 3 px wide,
       geometric band) -> band residual <= 0.5 sigma_final, per-pixel band
       residual capped, and the rejection map marks the trail band in exactly
       the offender frame.
- Clean-field false-rejection rate: per-sample rate <= 0.30% (theorem:
       Gaussian +/-3sigma ~ 0.27%/sample; the repo's global-moment
       implementation measured 0.2245% in PROBE_RESULTS T5).  The literal
       0.1% target in the task brief is below the +/-3sigma floor (0.27%/
       sample) and is not attainable for this estimator; see docs/16.
- CPU/GPU parity (idle GPU only): same synthetic frames -> max|delta stack|
       <= 1e-5 relative and clip-decision flip fraction < 1e-5.
- Determinism: two identical runs -> identical sha256 of stack FITS data
       and of the rejection sidecar bytes.
- Module wall clock < 45 s on CPU (py -3.13).

Fixtures: mono lights (no CFA, no calibration) from ``frames.py`` with the
outlier-injection plan applied; the trail and speck positions are the plan's
ground truth.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.backends import BackendError, CpuBackend
from astrostack.fits_stack import stack_fits
from astrostack.pipeline import TileStacker
from tests.synth import frames as fx

WALL_CLOCK_BUDGET_S = 45.0
SHAPE = (256, 256)
N_FRAMES = 24
N_SPECKS = 20
SIGMA_MULT = 100.0
TRAIL_LENGTH = 40
TRAIL_WIDTH = 3

# Rejection gates (units of sigma_final = per-pixel sky sigma / sqrt(N)).
SPECK_RESID_MAX = 4.0          # per-speck ceiling; no-rejection signature ~14-20
SPECK_MEAN_RESID_MAX = 0.5     # aggregate leftover (the brief's 0.5 sigma line)
TRAIL_BAND_RESID_MAX = 0.5     # true trail band, geometric
TRAIL_PER_PIXEL_RESID_MAX = 4.0
FALSE_REJ_MAX = 0.003          # per-sample clean-field rate (theory 0.27%)

GPU_PARITY_SIZE = 96
GPU_PARITY_FRAMES = 16
GPU_PARITY_SPECKS = 10


@pytest.fixture(scope="module", autouse=True)
def _module_wall_clock() -> dict:
    """Module-scoped wall clock: first test in this module to last."""
    clock = {"start": time.perf_counter()}
    yield clock


@pytest.fixture(scope="module")
def workdir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("slice4_rejection")


@pytest.fixture(scope="module")
def truth() -> dict:
    return fx.rejection_truth()


@pytest.fixture(scope="module")
def plan(truth: dict) -> dict:
    return fx.make_outlier_plan(
        N_FRAMES, SHAPE, truth, n_specks=N_SPECKS, sigma_mult=SIGMA_MULT,
        trail_length=TRAIL_LENGTH, trail_width=TRAIL_WIDTH,
    )


@pytest.fixture(scope="module")
def lights(workdir: Path, truth: dict, plan: dict) -> list[Path]:
    """24 mono noisy lights + the injected CR specks and satellite trail."""
    return fx.write_lights(
        workdir / "lights", N_FRAMES, SHAPE, truth,
        mode="noisy", outliers=plan,
    )


def run_stack(
    lights: list[Path],
    output: Path,
    *,
    rejection_map: Path | None = None,
    device: str = "cpu",
) -> Path:
    """Invoke the EXISTING out-of-core sigma-clip stack (slice-4 pinned cfg)."""
    stack_fits(
        lights,
        output,
        device=device,
        workers=1,
        tile_mb=16,
        bias_path=None,
        dark_path=None,
        flat_path=None,
        dark_bias_subtracted=False,
        register_grbg=False,
        cfa_pattern=None,
        registration_model="translation",
        combine="sigma-clip",
        sigma_low=3.0,
        sigma_high=3.0,
        sigma_iterations=3,
        reject_saturated=False,
        warm_fraction=0.0,
        cfa_split=False,
        normalize="none",
        auto_weight=False,
        allow_method_fallback=False,
        rejection_map=rejection_map,
        drizzle=False,
        overwrite=True,
        resume=False,
        virtual_dither=False,
    )
    return output


def read_stack(path: Path) -> np.ndarray:
    return np.asarray(fits.getdata(path), dtype=np.float32)


def read_map(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    mm = np.memmap(path, dtype=np.uint8, mode="r", shape=shape)
    return np.asarray(mm)


def data_sha256(path: Path) -> str:
    data = fits.getdata(path)
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def sky_reference(stack: np.ndarray, truth: dict, gt: dict) -> tuple[float, float]:
    """(median sky ADU, per-pixel sky sigma) on the clean, outlier-free sky."""
    sky = fx.sky_mask(SHAPE, truth) & ~gt["trail"]
    sky &= ~gt["specks"].sum(axis=0).astype(bool)
    return (
        float(np.median(stack[sky])),
        fx.pixel_noise_sigma(truth),
    )


@pytest.fixture(scope="module")
def rejection_run(
    workdir: Path, lights: list[Path], truth: dict, plan: dict
) -> dict:
    """One sigma-clip stack of the outlier lights + its uint8 rejection map."""
    out = workdir / "rej_stack.fits"
    map_path = workdir / "rej.map"
    run_stack(lights, out, rejection_map=map_path)
    gt = fx.outlier_ground_truth(plan, SHAPE)
    return {
        "stack": read_stack(out),
        "map": read_map(map_path, (N_FRAMES, *SHAPE)),
        "gt": gt,
        "sigma_final": fx.pixel_noise_sigma(truth) / np.sqrt(N_FRAMES),
    }


# ---------------------------------------------------------------------------
# CR speck rejection
# ---------------------------------------------------------------------------

def test_cr_speck_rejection_residual_bounded(rejection_run: dict, plan: dict) -> None:
    """Every 100-sigma speck is rejected: residual far below the failure
    signature, aggregate <= 0.5 sigma_final, and the map flags exactly the
    offender frame at the speck pixel."""
    stack = rejection_run["stack"]
    mask = rejection_run["map"]
    gt = rejection_run["gt"]
    sigma_final = rejection_run["sigma_final"]
    sky_ref, _ = sky_reference(stack, fx.rejection_truth(), gt)

    resids: list[float] = []
    cross_flags = 0
    for s in plan["specks"]:
        res = (float(stack[s["y"], s["x"]]) - sky_ref) / sigma_final
        resids.append(res)
        assert np.isfinite(stack[s["y"], s["x"]]), f"speck pixel NaN at {s}"
        assert mask[s["frame"], s["y"], s["x"]] == 1, (
            f"speck at ({s['y']},{s['x']}) frame {s['frame']} not flagged"
        )
        cross_flags += int(
            mask[np.arange(N_FRAMES) != s["frame"], s["y"], s["x"]].sum()
        )
        assert res < SPECK_RESID_MAX, (
            f"speck at ({s['y']},{s['x']}) residual {res:.2f} sigma_final "
            f">= {SPECK_RESID_MAX} (no-rejection signature ~14-20)"
        )
    # Cross-frame flags at speck pixels are the clean-field false-rejection
    # draws (per-sample ~0.1-0.27%): allow a generous bound, but any
    # systematic double-flag (rejection not isolated to the offender) would
    # blow through it.
    assert cross_flags <= N_SPECKS, (
        f"{cross_flags} cross-frame speck flags (clean draws expected, "
        f"<= {N_SPECKS})"
    )
    mean_resid = float(np.mean(resids))
    assert mean_resid <= SPECK_MEAN_RESID_MAX, (
        f"mean speck residual {mean_resid:.3f} sigma_final > "
        f"{SPECK_MEAN_RESID_MAX}"
    )
    print(
        f"\nCR specks: n={len(resids)} residual max={max(resids):.2f} "
        f"mean={mean_resid:.3f} sigma_final; cross-frame flags={cross_flags}"
    )


# ---------------------------------------------------------------------------
# Satellite trail rejection
# ---------------------------------------------------------------------------

def test_trail_rejection_residual_and_map_exact(rejection_run: dict, plan: dict) -> None:
    """The single-frame trail is rejected on the true geometric band: band
    mean residual <= 0.5 sigma_final, per-pixel capped, and the map marks the
    trail pixels in exactly the offender frame."""
    stack = rejection_run["stack"]
    mask = rejection_run["map"]
    gt = rejection_run["gt"]
    sigma_final = rejection_run["sigma_final"]
    sky_ref, _ = sky_reference(stack, fx.rejection_truth(), gt)

    trail = plan["trail"]
    band = stack[trail["r0"] : trail["r1"] + 1, trail["c0"] : trail["c1"] + 1]
    assert np.all(np.isfinite(band))
    band_resid = (float(np.mean(band)) - sky_ref) / sigma_final
    per_pixel = (band - sky_ref) / sigma_final
    assert band_resid <= TRAIL_BAND_RESID_MAX, (
        f"trail band residual {band_resid:.3f} sigma_final > "
        f"{TRAIL_BAND_RESID_MAX}"
    )
    assert float(np.max(np.abs(per_pixel))) <= TRAIL_PER_PIXEL_RESID_MAX, (
        f"trail per-pixel residual max {np.max(np.abs(per_pixel)):.2f}"
    )
    offender = gt["trail_frame"]
    assert float(mask[offender][gt["trail"]].mean()) == 1.0, (
        "trail band not fully flagged in the offender frame"
    )
    non_offender = float(mask[np.arange(N_FRAMES) != offender][:, gt["trail"]].mean())
    assert non_offender <= 0.01, (
        f"trail band flagged in {non_offender:.2%} of non-offender samples"
    )
    print(
        f"\nTrail: band residual={band_resid:.3f} sigma_final, "
        f"per-pixel max={np.max(np.abs(per_pixel)):.2f}, "
        f"non-offender flag rate={non_offender:.3%}"
    )


# ---------------------------------------------------------------------------
# Clean-field false-rejection rate (sigma-clip estimator vs +-3sigma theorem)
# ---------------------------------------------------------------------------

def _stack_moments_with_counts(
    frames: np.ndarray,
    *,
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    sigma_iterations: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the production CPU sigma-clip moment loop, returning the final
    per-pixel accepted-sample counts (mirrors TileStacker's sigma-clip
    branch call sequence exactly)."""
    backend = CpuBackend()
    shape = frames.shape[1:]
    center = spread = None
    final_mean = final_count = None
    for _ in range(sigma_iterations + 1):
        accumulator = backend.create_moment_accumulator(shape)
        for frame in frames:
            backend.add_moment_frame(
                accumulator, frame, center=center, spread=spread,
                sigma_low=sigma_low, sigma_high=sigma_high,
            )
        center, spread = backend.finish_moments(accumulator)
        final_mean = center
        final_count = np.asarray(accumulator[2]).copy()
        backend.release(accumulator)
    return np.asarray(final_mean), final_count


def test_clean_field_false_rejection_rate(workdir: Path, truth: dict) -> None:
    """Clean Gaussian field: per-sample false-rejection <= 0.30% (theory
    +/-3sigma ~ 0.27%/sample; repo measured 0.2245%)."""
    clean = fx.write_lights(
        workdir / "clean", N_FRAMES, SHAPE, truth, mode="noisy"
    )
    frames = np.stack(
        [np.asarray(fits.getdata(p), dtype=np.float32) for p in clean]
    )
    _, counts = _stack_moments_with_counts(frames)
    rate = 1.0 - float(np.mean(counts)) / N_FRAMES
    assert rate <= FALSE_REJ_MAX, (
        f"clean-field false-rejection {rate:.4%} > {FALSE_REJ_MAX:.2%}"
    )
    print(f"\nClean field: false-rejection {rate:.4%}/sample (theory 0.27%)")


# ---------------------------------------------------------------------------
# CPU/GPU parity (idle GPU only)
# ---------------------------------------------------------------------------

def _cuda_usable_or_skip() -> None:
    import importlib.util

    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import CudaBackend

        CudaBackend()
    except BackendError as exc:
        pytest.skip(f"CUDA backend not usable: {exc}")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"CUDA backend failed to initialise: {exc}")


def _gpu_idle() -> tuple[bool, str]:
    """(idle, reason): no *other* compute apps and utilization < 5%."""
    own_pid = str(os.getpid())
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        compute = [
            line.strip() for line in apps.stdout.splitlines()
            if line.strip() and line.strip().split(",")[0].strip() != own_pid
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


def _assert_parity(
    reference: np.ndarray,
    other: np.ndarray,
    *,
    label: str,
    rel: float = 1e-5,
    max_bad_frac: float = 1e-5,
) -> float:
    """Honest CPU<->CUDA tolerance: NaN placement equal, >= 1-max_bad_frac
    of pixels within +/-rel relative (1e-9 absolute floor near zero)."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(other, dtype=np.float64)
    np.testing.assert_array_equal(
        np.isnan(a), np.isnan(b), err_msg=f"{label}: NaN placement differs"
    )
    nan = np.isnan(a)
    a = np.where(nan, 0.0, a)
    b = np.where(nan, 0.0, b)
    absdiff = np.abs(a - b)
    denom = np.maximum(np.abs(a), np.abs(b))
    within = (absdiff <= rel * denom) | (absdiff <= 1e-9)
    bad_frac = 1.0 - float(within.mean())
    assert bad_frac < max_bad_frac, (
        f"{label}: {bad_frac:.3e} of pixels outside +/-{rel:g} relative "
        f"(max|delta| = {float(absdiff.max()):.3e})"
    )
    return float(absdiff.max())


def test_gpu_parity_cpu_vs_cuda(
    tmp_path: Path, truth: dict, monkeypatch
) -> None:
    # Idle check FIRST: constructing a CUDA backend would register this very
    # process as a compute app and make the idle probe see itself.
    idle, reason = _gpu_idle()
    if not idle:
        pytest.skip(f"GPU busy or unavailable ({reason}) — parity UNTESTED")
    _cuda_usable_or_skip()
    from astrostack.backends import CudaBackend

    monkeypatch.setenv("ASTROSTACK_CUDA_BATCH", "8")
    shape = (GPU_PARITY_SIZE, GPU_PARITY_SIZE)
    plan = fx.make_outlier_plan(
        GPU_PARITY_FRAMES, shape, truth,
        n_specks=GPU_PARITY_SPECKS, sigma_mult=SIGMA_MULT,
        trail_length=24, trail_width=3,
    )
    lights = fx.write_lights(
        tmp_path / "parity", GPU_PARITY_FRAMES, shape, truth,
        mode="noisy", outliers=plan,
    )
    frames = np.stack(
        [np.asarray(fits.getdata(p), dtype=np.float32) for p in lights]
    )

    cpu = CpuBackend()
    cuda = CudaBackend()

    def to_host(value):
        return value.get() if hasattr(value, "get") else np.asarray(value)

    def moments(backend):
        add_batch = getattr(backend, "add_moment_batch", None)
        center = spread = None
        final_mean = final_count = None
        for _ in range(4):
            acc = backend.create_moment_accumulator(shape)
            if add_batch is not None:
                for start in range(0, GPU_PARITY_FRAMES, 8):
                    add_batch(
                        acc,
                        np.stack(frames[start : start + 8], axis=0).astype(
                            np.float32, copy=False
                        ),
                        center=center, spread=spread,
                        sigma_low=3.0, sigma_high=3.0,
                    )
            else:
                for f in frames:
                    backend.add_moment_frame(
                        acc, f, center=center, spread=spread,
                        sigma_low=3.0, sigma_high=3.0,
                    )
            center, spread = backend.finish_moments(acc)
            final_mean = center
            final_count = to_host(acc[2]).copy()
            backend.release(acc)
        return to_host(final_mean), final_count

    cpu_mean, cpu_counts = moments(cpu)
    cuda_mean, cuda_counts = moments(cuda)
    max_delta = _assert_parity(cpu_mean, cuda_mean, label="moments stack")
    flip_frac = float(np.mean(cuda_counts != cpu_counts))
    assert flip_frac < 1e-5, f"clip-decision flips {flip_frac:.3e}"

    stacker_cpu = TileStacker(
        backend=cpu, method="sigma-clip",
        sigma_low=3.0, sigma_high=3.0, sigma_iterations=3,
    )
    stacker_cuda = TileStacker(
        backend=cuda, method="sigma-clip",
        sigma_low=3.0, sigma_high=3.0, sigma_iterations=3,
    )
    cpu_full = stacker_cpu.run(
        lambda: iter(frames), shape=shape, frame_count=GPU_PARITY_FRAMES
    )
    cuda_full = stacker_cuda.run(
        lambda: iter(frames), shape=shape, frame_count=GPU_PARITY_FRAMES
    )
    _assert_parity(cpu_full, cuda_full, label="TileStacker stack")

    out_cpu = tmp_path / "e2e_cpu.fits"
    out_cuda = tmp_path / "e2e_cuda.fits"
    run_stack(lights, out_cpu, device="cpu")
    run_stack(lights, out_cuda, device="cuda")
    _assert_parity(
        read_stack(out_cpu), read_stack(out_cuda), label="e2e stack_fits"
    )
    print(
        f"\nGPU parity: max|delta|={max_delta:.3e} (tol 1e-5 rel), "
        f"clip flips={flip_frac:.3e} (tol 1e-5)"
    )


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_determinism_sha256_identical(
    workdir: Path, lights: list[Path]
) -> None:
    """Two consecutive identical runs -> byte-identical stack FITS data AND
    byte-identical rejection sidecar."""
    out_a = run_stack(lights, workdir / "det_a.fits", rejection_map=workdir / "det_a.map")
    out_b = run_stack(lights, workdir / "det_b.fits", rejection_map=workdir / "det_b.map")
    assert data_sha256(out_a) == data_sha256(out_b)
    map_a = read_map(workdir / "det_a.map", (N_FRAMES, *SHAPE))
    map_b = read_map(workdir / "det_b.map", (N_FRAMES, *SHAPE))
    assert hashlib.sha256(np.ascontiguousarray(map_a).tobytes()).hexdigest() == (
        hashlib.sha256(np.ascontiguousarray(map_b).tobytes()).hexdigest()
    )


# ---------------------------------------------------------------------------
# Module wall clock
# ---------------------------------------------------------------------------

def test_module_wall_clock_under_45s(_module_wall_clock: dict) -> None:
    elapsed = time.perf_counter() - _module_wall_clock["start"]
    assert elapsed < WALL_CLOCK_BUDGET_S
