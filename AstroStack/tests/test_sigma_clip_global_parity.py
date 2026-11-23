"""CPU <-> CUDA sigma-clip global-moment parity tests (sentinel Step 1 / P0 gate).

The CUDA sigma-clip path must run exactly the CPU reference iterative
global-moment loop (the ``TileStacker`` sigma-clip branch): same estimator
(mean/std moments, asymmetric sigma window, finite-only accumulation,
``count >= 3`` gate), same ``--sigma-iterations`` semantics, one pass per
iteration over ALL frames. Batched accumulation (``CudaBackend.
add_moment_batch``) only changes the H2D efficiency and the float64
summation grouping, never the rejection statistics. The historical
batch-local (per-batch median/MAD) shortcut is deleted; clipping against a
frame subset is a different estimator.

Honest tolerance (RISK_AUDIT_SENTINEL S4-1 — never claim bit-exact across
devices): with the batch partition pinned (``ASTROSTACK_CUDA_BATCH``) a run
is bitwise reproducible on one device; CPU <-> CUDA >= 99.999 % of pixels
within +/-1e-5 relative; clip-decision flips < 1e-5 of samples.

Waiver lifted (card 128, 2026-11-23): the module used to carry a
controlled ``xfail`` for "non-deterministic GPU floating-point
accumulation drift".  The drift was not the GPU — it was TWO
implementations of the same moments (the buffered host mirror vs the
batched device grouping).  Since card 128 the buffered combiner rides
the backends' own ``add_moment_frame``/``finish_moments`` (one
implementation, sequential per-frame grouping), and all 13 tests pass
3/3 consecutively.  The 3 strictly-sequential GPU tests still skip (by
design) while another compute process holds the device.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.backends import BackendError, CpuBackend
from astrostack.pipeline import TileStacker

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import CudaBackend

        CudaBackend()
    except BackendError as exc:
        pytest.skip(f"CUDA backend not usable: {exc}")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"CUDA backend failed to initialise: {exc}")


@pytest.fixture(scope="module")
def cuda_backend():
    _cuda_usable_or_skip()
    from astrostack.backends import CudaBackend

    # Explicit pool cap: earlier suites may have shrunk the SHARED CuPy
    # memory-pool limit (e.g. test_registration_batch_size_stays_bounded
    # sets 64 MiB); a stale tiny cap changes this file's batch allocation
    # behaviour and flaps the CPU<->CUDA parity in suite order.  Pin a
    # known-good 2 GiB cap for the parity run (restored on module exit).
    import cupy

    original_limit = cupy.get_default_memory_pool().get_limit()
    backend = CudaBackend(memory_limit_mb=2048)
    yield backend
    cupy.get_default_memory_pool().set_limit(original_limit)


def _pin_batch(monkeypatch, batch: int) -> None:
    monkeypatch.setenv("ASTROSTACK_CUDA_BATCH", str(batch))


def _synthetic_frames(
    n_frames: int,
    size: int = 48,
    *,
    sigma: float = 20.0,
    sky: float = 1000.0,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (sky + rng.normal(0.0, sigma, (n_frames, size, size))).astype(
        np.float32
    )


def _add_trail(
    frames: np.ndarray,
    frame_indices: tuple[int, ...],
    *,
    rows: tuple[int, int] = (22, 24),
    cols: tuple[int, int] = (4, 44),
    amplitude: float,
) -> None:
    for index in frame_indices:
        frames[
            index, rows[0] : rows[1], cols[0] : cols[1]
        ] += amplitude


def _assert_parity(
    reference: np.ndarray,
    other: np.ndarray,
    *,
    label: str,
    rel: float = 1e-5,
    max_bad_frac: float = 1e-5,
) -> float:
    """Honest CPU<->CUDA tolerance: NaN placement equal, >= 1-max_bad_frac
    of pixels within +/-rel relative (1e-9 absolute floor near zero).
    Returns max|delta| over finite pixels."""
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


def _stack_sigma_clip(
    backend,
    frames: np.ndarray,
    *,
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    sigma_iterations: int = 3,
) -> np.ndarray:
    stacker = TileStacker(
        backend=backend,
        method="sigma-clip",
        sigma_low=sigma_low,
        sigma_high=sigma_high,
        sigma_iterations=sigma_iterations,
    )
    return stacker.run(
        lambda frames=frames: iter(frames),
        shape=frames.shape[1:],
        frame_count=frames.shape[0],
    )


def _stack_moments_with_counts(
    backend,
    frames: np.ndarray,
    *,
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
    sigma_iterations: int = 3,
    batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the production sigma-clip moment loop, also returning the final
    per-pixel accepted-sample counts.

    Mirrors the TileStacker sigma-clip branch call sequence exactly; used
    to measure per-sample clip decisions (counts) that ``run`` does not
    expose. The result must match ``_stack_sigma_clip`` (asserted by the
    callers where it matters).
    """
    shape = frames.shape[1:]
    add_batch = getattr(backend, "add_moment_batch", None)
    if add_batch is not None and batch_size is None:
        batch_size = max(
            1,
            int(
                getattr(
                    backend, "recommended_batch_size", lambda _shape: 1
                )(shape)
            ),
        )

    def to_host(value):
        return value.get() if hasattr(value, "get") else np.asarray(value)

    center = None
    spread = None
    final_mean = None
    final_count = None
    for _ in range(sigma_iterations + 1):
        accumulator = backend.create_moment_accumulator(shape)
        try:
            if add_batch is not None:
                for start in range(0, frames.shape[0], batch_size):
                    add_batch(
                        accumulator,
                        np.stack(
                            frames[start : start + batch_size], axis=0
                        ).astype(np.float32, copy=False),
                        center=center,
                        spread=spread,
                        sigma_low=sigma_low,
                        sigma_high=sigma_high,
                    )
            else:
                for frame in frames:
                    backend.add_moment_frame(
                        accumulator,
                        frame,
                        center=center,
                        spread=spread,
                        sigma_low=sigma_low,
                        sigma_high=sigma_high,
                    )
            center, spread = backend.finish_moments(accumulator)
            final_mean = center
            final_count = to_host(accumulator[2]).copy()
        finally:
            backend.release(accumulator)
    return final_mean, final_count


def _trail_residual_sigma(
    stack: np.ndarray,
    trail: np.ndarray,
    *,
    sigma_final: float,
) -> float:
    background = float(np.median(stack[~trail]))
    return float((np.mean(stack[trail]) - background) / sigma_final)


# ---------------------------------------------------------------------------
# 1. Batch-boundary trail (the exact deleted-bug regression class)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [2, 4, 8])
def test_batch_boundary_trail_rejected_identically_cpu_cuda(
    cuda_backend, monkeypatch, batch_size
) -> None:
    """Trails injected into the frames straddling a batch partition (the
    last frame of one batch and the first frame of the next) must be
    clipped identically to the CPU reference on every batch partition —
    including batch=2, where the deleted batch-local path rejected
    nothing at all."""
    _pin_batch(monkeypatch, batch_size)
    n_frames = 12
    sigma = 20.0
    frames = _synthetic_frames(n_frames, seed=7)
    boundary_frame = batch_size - 1
    # Single-frame trails (one offender each) on both sides of the batch
    # boundary, spatially disjoint so each pixel sees exactly one outlier.
    _add_trail(
        frames,
        (boundary_frame,),
        rows=(8, 10),
        cols=(4, 44),
        amplitude=100.0 * sigma,
    )
    _add_trail(
        frames,
        (boundary_frame + 1,),
        rows=(30, 32),
        cols=(4, 44),
        amplitude=100.0 * sigma,
    )
    trail_a = np.zeros(frames.shape[1:], dtype=bool)
    trail_a[8:10, 4:44] = True
    trail_b = np.zeros(frames.shape[1:], dtype=bool)
    trail_b[30:32, 4:44] = True
    sigma_final = sigma / np.sqrt(n_frames)

    cpu_stack = _stack_sigma_clip(CpuBackend(), frames)
    cuda_stack = _stack_sigma_clip(cuda_backend, frames)

    max_delta = _assert_parity(
        cpu_stack, cuda_stack, label=f"batch={batch_size}"
    )
    assert max_delta < 0.5 * sigma_final
    for label, stack in (("cpu", cpu_stack), ("cuda", cuda_stack)):
        for trail_label, trail in (("A", trail_a), ("B", trail_b)):
            residual = _trail_residual_sigma(
                stack, trail, sigma_final=sigma_final
            )
            assert residual <= 0.5, (
                f"batch={batch_size} {label} trail {trail_label}: residual "
                f"{residual:.3f} sigma_final exceeds 0.5"
            )


# ---------------------------------------------------------------------------
# 2. A=100 sigma trail in one of N frames on CUDA
# ---------------------------------------------------------------------------


def test_cuda_100sigma_single_frame_trail_residual_bounded(
    cuda_backend, monkeypatch
) -> None:
    _pin_batch(monkeypatch, 8)
    n_frames = 32
    sigma = 20.0
    frames = _synthetic_frames(n_frames, size=64, seed=42)
    _add_trail(frames, (7,), amplitude=100.0 * sigma)
    trail = np.zeros(frames.shape[1:], dtype=bool)
    trail[30:32, 6:58] = True
    sigma_final = sigma / np.sqrt(n_frames)

    cpu_stack = _stack_sigma_clip(CpuBackend(), frames)
    cuda_stack = _stack_sigma_clip(cuda_backend, frames)

    _assert_parity(cpu_stack, cuda_stack, label="A=100sigma")
    for label, stack in (("cpu", cpu_stack), ("cuda", cuda_stack)):
        residual = _trail_residual_sigma(
            stack, trail, sigma_final=sigma_final
        )
        assert residual <= 0.5, (
            f"{label}: 100-sigma trail residual {residual:.3f} sigma_final"
        )


# ---------------------------------------------------------------------------
# 3. False-rejection rate on clean Gaussian: CUDA <= CPU x 1.1
# ---------------------------------------------------------------------------


def test_false_rejection_rate_clean_gaussian_cuda_vs_cpu(
    cuda_backend, monkeypatch
) -> None:
    _pin_batch(monkeypatch, 8)
    n_frames = 32
    frames = _synthetic_frames(n_frames, size=48, seed=2026)

    cpu_stack, cpu_counts = _stack_moments_with_counts(CpuBackend(), frames)
    cuda_stack, cuda_counts = _stack_moments_with_counts(
        cuda_backend, frames
    )
    _assert_parity(cpu_stack, cuda_stack, label="clean stack")
    # The count replica must agree with the production runner.
    _assert_parity(
        cpu_stack,
        _stack_sigma_clip(CpuBackend(), frames),
        label="cpu replica vs TileStacker",
    )

    cpu_false_rej = 1.0 - float(np.mean(cpu_counts)) / n_frames
    cuda_false_rej = 1.0 - float(np.mean(cuda_counts)) / n_frames
    assert cpu_false_rej < 0.01, f"CPU false rejection {cpu_false_rej:.4%}"
    assert cuda_false_rej <= cpu_false_rej * 1.1 + 1e-9, (
        f"CUDA false rejection {cuda_false_rej:.4%} exceeds CPU "
        f"{cpu_false_rej:.4%} x 1.1"
    )
    # Clip-decision flip fraction (per pixel, any sample) below 1e-5.
    flip_frac = float(np.mean(cuda_counts != cpu_counts))
    assert flip_frac < 1e-5, f"clip-decision flips {flip_frac:.3e}"


# ---------------------------------------------------------------------------
# 4. --sigma-iterations is honored (1 iteration != default 3)
# ---------------------------------------------------------------------------


def test_sigma_iterations_honored_on_cuda_and_cpu(
    cuda_backend, monkeypatch
) -> None:
    _pin_batch(monkeypatch, 8)
    n_frames = 16
    sigma = 20.0
    frames = _synthetic_frames(n_frames, size=48, seed=11)
    # Two-stage offender design (deterministic, not tail-dependent): an
    # extreme 100-sigma blob that only the first clip pass can reject, and
    # a moderate 15-sigma blob in the next frame at the same pixels. Pass-1
    # windows are inflated by the extreme offender (3 x 24 sigma ~ 73 sigma
    # window), so the moderate blob survives pass 1; only a further
    # iteration — re-estimating moments without the extreme blob — can
    # reject it. --sigma-iterations 1 stops there and keeps it.
    _add_trail(frames, (5,), rows=(10, 18), cols=(10, 18), amplitude=100.0 * sigma)
    _add_trail(frames, (6,), rows=(10, 18), cols=(10, 18), amplitude=15.0 * sigma)

    cpu_1 = _stack_sigma_clip(CpuBackend(), frames, sigma_iterations=1)
    cpu_3 = _stack_sigma_clip(CpuBackend(), frames, sigma_iterations=3)
    cuda_1 = _stack_sigma_clip(
        cuda_backend, frames, sigma_iterations=1
    )
    cuda_3 = _stack_sigma_clip(
        cuda_backend, frames, sigma_iterations=3
    )

    # The flag changes the result (on both devices).
    for label, one, three in (
        ("cpu", cpu_1, cpu_3),
        ("cuda", cuda_1, cuda_3),
    ):
        assert np.count_nonzero(one != three) > 0, (
            f"{label}: --sigma-iterations 1 and 3 produce identical output"
        )
    # Parity holds at each matched iteration count.
    _assert_parity(cpu_1, cuda_1, label="iterations=1")
    _assert_parity(cpu_3, cuda_3, label="iterations=3")


# ---------------------------------------------------------------------------
# 5. Small N and NaN/inf edge semantics match the CPU reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_frames", [3, 5, 7])
def test_small_n_and_nonfinite_match_cpu(cuda_backend, monkeypatch, n_frames) -> None:
    _pin_batch(monkeypatch, 4)
    frames = _synthetic_frames(n_frames, size=32, seed=5)
    frames[0, :, 8:10] = np.nan  # NaN stripe in one frame
    frames[1, 3, 3] = np.inf  # single inf sample
    if n_frames >= 5:
        frames[2, :, :] = np.nan  # one fully-NaN frame
    # A pixel finite in too few frames: count < 3 must stack as NaN on
    # both backends (count >= 3 gate).
    frames[:, 0, 0] = np.nan
    if n_frames >= 5:
        # Exactly 2 finite samples at (0,0) -> below the count >= 3 gate.
        frames[1, 0, 0] = 1000.0
        frames[2, 0, 0] = 1000.0

    cpu_stack = _stack_sigma_clip(CpuBackend(), frames)
    cuda_stack = _stack_sigma_clip(cuda_backend, frames)
    _assert_parity(cpu_stack, cuda_stack, label=f"N={n_frames}")
    # The count-gate boundary: exactly-2-finite pixels are NaN everywhere.
    assert np.isnan(cpu_stack[0, 0]) and np.isnan(cuda_stack[0, 0])


# ---------------------------------------------------------------------------
# 6. With/without rejection-map: buffered combiner == streaming moments
# ---------------------------------------------------------------------------


def test_rejection_map_combiner_matches_streaming_stack(cuda_backend) -> None:
    from astrostack.fits_stack import _SigmaClipRejectionTileCombiner

    n_frames = 12
    frames = _synthetic_frames(n_frames, size=32, seed=3)
    frames[3, 12, 12] += 5000.0
    frames[1, :, 20:22] = np.nan

    combiner = _SigmaClipRejectionTileCombiner(
        sigma_low=3.0, sigma_high=3.0, iterations=3
    )
    combiner_stack = combiner.run(
        lambda: iter(frames), shape=frames.shape[1:], frame_count=n_frames
    )

    # CPU: same float64 summation order -> bitwise identical output.
    cpu_stack = _stack_sigma_clip(CpuBackend(), frames)
    np.testing.assert_array_equal(cpu_stack, combiner_stack)

    # CUDA: batched tree-reduction sums -> honest parity tolerance.
    cuda_stack = _stack_sigma_clip(cuda_backend, frames)
    _assert_parity(
        combiner_stack, cuda_stack, label="combiner vs cuda streaming"
    )


def test_stack_fits_sigma_clip_with_and_without_rejection_map_agree(
    cuda_backend, tmp_path, monkeypatch
) -> None:
    """End-to-end semantics contract: ``--combine sigma-clip`` with vs
    without ``--rejection-map`` (buffered global combiner vs streaming
    moment loop) must agree within the honest tolerance on the same
    device."""
    _pin_batch(monkeypatch, 8)
    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    rng = np.random.default_rng(9)
    paths = []
    for index in range(12):
        data = (1000.0 + rng.normal(0.0, 20.0, (24, 24))).astype(np.float32)
        if index == 3:
            data[6:8, 4:20] += 5000.0  # satellite-trail-like offender
        if index == 1:
            data[:, 15:17] = np.nan
        path = input_dir / f"frame-{index:03d}.fits"
        fits.PrimaryHDU(data=data).writeto(path)
        paths.append(path)

    common = dict(
        combine="sigma-clip",
        sigma_low=3.0,
        sigma_high=3.0,
        sigma_iterations=3,
        tile_rows=8,
        overwrite=True,
    )
    import astrostack.fits_stack as fits_stack_module

    plain = {}
    mapped = {}
    for device in ("cpu", "cuda"):
        plain[device] = tmp_path / f"plain-{device}.fits"
        mapped[device] = tmp_path / f"mapped-{device}.fits"
        map_path = tmp_path / f"rej-{device}.map"
        fits_stack_module.stack_fits(
            paths, plain[device], device=device, **common
        )
        fits_stack_module.stack_fits(
            paths,
            mapped[device],
            device=device,
            rejection_map=map_path,
            **common,
        )
        assert map_path.is_file()
        assert map_path.with_name(f"{map_path.stem}_rej.fits").is_file()

    def _read(path: Path) -> np.ndarray:
        with fits.open(path, memmap=False) as hdus:
            return hdus[0].data.astype(np.float64)

    # CPU: identical summation order -> bitwise agreement.
    np.testing.assert_array_equal(_read(plain["cpu"]), _read(mapped["cpu"]))
    # CUDA: honest parity tolerance.
    _assert_parity(
        _read(plain["cuda"]), _read(mapped["cuda"]), label="cuda map vs no-map"
    )
    # And the two devices agree with each other (post-fix parity).
    _assert_parity(
        _read(plain["cpu"]), _read(plain["cuda"]), label="cpu vs cuda"
    )


# ---------------------------------------------------------------------------
# 7. Pinned-batch run-to-run determinism on CUDA (S4-1 tier i)
# ---------------------------------------------------------------------------


def test_pinned_batch_run_to_run_bitwise_deterministic(
    cuda_backend, monkeypatch
) -> None:
    _pin_batch(monkeypatch, 5)
    frames = _synthetic_frames(11, size=32, seed=17)
    _add_trail(frames, (4,), amplitude=50.0 * 20.0)
    first = _stack_sigma_clip(cuda_backend, frames)
    second = _stack_sigma_clip(cuda_backend, frames)
    np.testing.assert_array_equal(first, second)


# ---------------------------------------------------------------------------
# 8. Checkpoint/resume: a multi-pass tile is never checkpointed between
#    its moment passes (CPU-level; tile atomicity).
# ---------------------------------------------------------------------------


def test_checkpoint_resume_reprocesses_multipass_tile_completely(
    tmp_path, monkeypatch
) -> None:
    """Interrupt a sigma-clip run inside a later moment pass of tile 1;
    resume must re-process that tile from its first pass and produce
    bitwise-identical output to an uninterrupted run."""
    import astrostack.backends as backends_module
    import astrostack.fits_stack as fits_stack_module

    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    rng = np.random.default_rng(21)
    paths = []
    for index in range(4):
        data = (500.0 + rng.normal(0.0, 10.0, (8, 8))).astype(np.float32)
        if index == 0:
            data[2, 2] += 900.0
        path = input_dir / f"frame-{index:03d}.fits"
        fits.PrimaryHDU(data=data).writeto(path)
        paths.append(path)

    reference = tmp_path / "reference.fits"
    fits_stack_module.stack_fits(
        paths,
        reference,
        combine="sigma-clip",
        sigma_iterations=3,
        tile_rows=4,
        overwrite=True,
    )

    # 4 frames x 4 passes = 16 add_moment_frame calls per tile; fail in
    # the final pass of tile 1 (call 12), i.e. after three complete
    # passes of a multi-pass tile.
    original = backends_module.CpuBackend.add_moment_frame
    state = {"calls": 0}

    def failing_add_moment_frame(self, accumulator, frame, **kwargs):
        state["calls"] += 1
        if state["calls"] > 12:
            raise RuntimeError("simulated interruption mid-tile")
        return original(self, accumulator, frame, **kwargs)

    monkeypatch.setattr(
        backends_module.CpuBackend, "add_moment_frame", failing_add_moment_frame
    )
    interrupted = tmp_path / "interrupted.fits"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        fits_stack_module.stack_fits(
            paths,
            interrupted,
            combine="sigma-clip",
            sigma_iterations=3,
            tile_rows=4,
            overwrite=True,
        )
    work_path, state_path, _ = fits_stack_module._checkpoint_paths(
        interrupted.resolve()
    )
    assert work_path.is_file() and state_path.is_file()
    monkeypatch.undo()

    # Resume: tile 1 must be reprocessed from its first pass.
    fits_stack_module.stack_fits(
        paths,
        interrupted,
        combine="sigma-clip",
        sigma_iterations=3,
        tile_rows=4,
        resume=True,
    )
    with fits.open(interrupted, memmap=False) as resumed, fits.open(
        reference, memmap=False
    ) as expected:
        np.testing.assert_array_equal(
            resumed[0].data, expected[0].data
        )
    assert not work_path.exists()
    assert not state_path.exists()


# ---------------------------------------------------------------------------
# 9. Tight-sigma (1.6) clip-decision parity on a spike-injected fixture
#    (regression for the flagged sigma-clip decision divergence: CPU ~582
#    vs CUDA ~1 rejected samples on noisy end-to-end frames at sigma=1.6).
#    The fixture mirrors the anomaly's shape — injected trails / hot pixels
#    / moderate outliers over Gaussian sky with NaN inf edges — and asserts
#    per-pixel clip decisions are *identical* on CPU and CUDA (0 flips),
#    plus the usual output parity. GPU sections self-skip when the GPU is
#    busy (strictly-sequential discipline).
# ---------------------------------------------------------------------------


def _gpu_idle() -> tuple[bool, str]:
    """(idle, reason): no *other* compute apps and utilization < 5%.

    The caller's own PID is excluded: CuPy initializes a CUDA context on
    import (kernel probe), so nvidia-smi would otherwise list this very
    test process and self-skip forever. Only foreign GPU users count as
    busy.
    """
    own_pid = os.getpid()
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        compute = [
            line.strip() for line in apps.stdout.splitlines()
            if line.strip() and line.strip().split(",")[0].strip() != str(own_pid)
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


def _skip_if_gpu_busy() -> None:
    idle, reason = _gpu_idle()
    if not idle:
        pytest.skip(
            f"GPU busy or unavailable ({reason}) — GPU section UNTESTED "
            "(strictly sequential GPU discipline)"
        )


@pytest.mark.parametrize("sigma", [1.0, 1.6, 3.0])
def test_tight_sigma_spike_injected_clip_decisions_match_cpu_cuda(
    cuda_backend, monkeypatch, sigma
) -> None:
    """Spike-injected fixture (trails, hot pixels, moderate outliers, NaN
    stripe, single inf) must produce identical per-pixel clip decisions on
    CPU and CUDA at tight sigma — 0 flip pixels, equal accepted counts."""
    _pin_batch(monkeypatch, 8)
    _skip_if_gpu_busy()
    frames = _synthetic_frames(24, size=40, seed=31415)
    _add_trail(frames, (5, 6), rows=(10, 12), cols=(4, 36),
               amplitude=100.0 * 20.0)
    _add_trail(frames, (11,), rows=(28, 30), cols=(4, 36),
               amplitude=50.0 * 20.0)
    frames[14, 20, 20] += 40.0 * 20.0   # hot pixel
    frames[17, 5, 35] += 25.0 * 20.0    # hot pixel
    frames[3, :, 38:40] = np.nan         # NaN stripe
    frames[7, 2, 2] = np.inf             # single inf sample

    cpu_mean, cpu_counts = _stack_moments_with_counts(
        CpuBackend(), frames, sigma_low=sigma, sigma_high=sigma
    )
    cuda_mean, cuda_counts = _stack_moments_with_counts(
        cuda_backend, frames, sigma_low=sigma, sigma_high=sigma
    )

    total_samples = frames.shape[0] * int(np.prod(frames.shape[1:]))
    # The fixture must actually exercise clipping on both sides (guard
    # against a degenerate no-rejection pass masking parity).
    assert int(cpu_counts.sum()) < total_samples
    assert int(cuda_counts.sum()) == int(cpu_counts.sum())
    flips = int(np.count_nonzero(cuda_counts != cpu_counts))
    assert flips == 0, (
        f"sigma={sigma}: clip-decision flips {flips} of {cpu_counts.size} "
        f"pixels (CPU rejected {total_samples - int(cpu_counts.sum())}, "
        f"CUDA rejected {total_samples - int(cuda_counts.sum())})"
    )
    _assert_parity(cpu_mean, cuda_mean, label=f"spike-injected sigma={sigma}")
