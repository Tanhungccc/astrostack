"""GPU/CPU equivalence for the CuPy drizzle scatter and weighted sigma clip.

The CUDA paths must reproduce the CPU reference output (same shape, weight
semantics and NaN pattern) within a small finite tolerance; the CPU paths
stay authoritative and are the fallback when CUDA is unavailable. All GPU
tests skip gracefully when CuPy / CUDA is missing (the same pattern as
tests/test_fits_stack.py).
"""

from __future__ import annotations

import importlib.util
import time

import numpy as np
import pytest

from astrostack.backends import CpuBackend, CudaBackend
from astrostack.stacking.drizzle import DrizzleResampler, drizzle


def _cuda_usable_or_skip() -> None:
    """Skip a CUDA test when the CUDA backend cannot be constructed."""
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError

        CudaBackend()
    except BackendError as exc:
        pytest.skip(f"CUDA backend not usable: {exc}")
    except Exception as exc:
        pytest.skip(f"CUDA backend failed to initialise: {exc}")


def _synthetic_frames(
    n_frames: int = 3,
    height: int = 24,
    width: int = 24,
    seed: int = 7,
    nan_fraction: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frames = rng.normal(100.0, 5.0, (n_frames, height, width)).astype(
        np.float32
    )
    yy, xx = np.mgrid[:height, :width]
    frames += (0.05 * yy + 0.03 * xx)[None].astype(np.float32)
    if nan_fraction:
        mask = rng.random(frames.shape) < nan_fraction
        frames[mask] = np.nan
    return frames


def _assert_drizzle_equal(gpu_result, cpu_result) -> None:
    np.testing.assert_allclose(
        gpu_result.drizzled_image,
        cpu_result.drizzled_image,
        atol=1e-4,
        rtol=1e-4,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        gpu_result.weight_map,
        cpu_result.weight_map,
        atol=1e-5,
        rtol=1e-4,
    )
    np.testing.assert_allclose(
        gpu_result.coverage_map,
        cpu_result.coverage_map,
        atol=1e-5,
        rtol=1e-4,
    )
    assert np.array_equal(
        np.isnan(gpu_result.drizzled_image),
        np.isnan(cpu_result.drizzled_image),
    )
    assert np.array_equal(np.isnan(gpu_result.weight_map), np.isnan(cpu_result.weight_map))


# ---------------------------------------------------------------------------
# Drizzle: GPU kernel vs CPU reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["square", "gaussian", "point"])
def test_drizzle_gpu_kernel_matches_cpu(kernel: str) -> None:
    _cuda_usable_or_skip()
    frames = _synthetic_frames(3, 24, 24)
    shifts = [(0.0, 0.0), (0.3, -0.4), (-0.2, 0.7)]
    cpu = DrizzleResampler(pixfrac=0.8, scale=2.0, kernel=kernel)
    gpu = DrizzleResampler(
        pixfrac=0.8, scale=2.0, kernel=kernel, use_gpu=True
    )
    assert gpu._kernel is not None, "drizzle CUDA kernel failed to compile"
    _assert_drizzle_equal(gpu.drizzle(frames, shifts), cpu.drizzle(frames, shifts))


def test_drizzle_gpu_matrix_path_matches_cpu() -> None:
    _cuda_usable_or_skip()
    rng = np.random.default_rng(5)
    frames = _synthetic_frames(2, 20, 20, seed=3)
    matrices = []
    for index in range(2):
        matrices.append(
            np.array(
                [
                    [1.0, 0.02 * rng.standard_normal(), 0.4 * index],
                    [-0.02 * rng.standard_normal(), 1.0, -0.3 * index],
                ],
                dtype=np.float64,
            )
        )
    shifts = [(0.0, 0.0), (0.0, 0.0)]
    cpu = DrizzleResampler(pixfrac=0.9, scale=2.0, kernel="square")
    gpu = DrizzleResampler(pixfrac=0.9, scale=2.0, kernel="square", use_gpu=True)
    assert gpu._kernel is not None
    _assert_drizzle_equal(
        gpu.drizzle(frames, shifts, matrices=matrices),
        cpu.drizzle(frames, shifts, matrices=matrices),
    )


def test_drizzle_gpu_multichannel_matches_cpu() -> None:
    _cuda_usable_or_skip()
    frames = np.stack(
        [
            _synthetic_frames(2, 16, 16, seed=seed)
            for seed in (1, 2, 3)
        ],
        axis=-1,
    )
    shifts = [(0.0, 0.0), (0.4, -0.3)]
    cpu = DrizzleResampler(pixfrac=0.8, scale=2.0, kernel="square")
    gpu = DrizzleResampler(pixfrac=0.8, scale=2.0, kernel="square", use_gpu=True)
    assert gpu._kernel is not None
    _assert_drizzle_equal(gpu.drizzle(frames, shifts), cpu.drizzle(frames, shifts))


def test_drizzle_gpu_weights_and_zero_weight_frame_matches_cpu() -> None:
    _cuda_usable_or_skip()
    frames = _synthetic_frames(3, 16, 16, seed=4)
    shifts = [(0.0, 0.0), (0.3, -0.4), (-0.2, 0.7)]
    weights = [1.0, 0.0, 0.5]
    cpu = DrizzleResampler(pixfrac=0.8, scale=2.0, kernel="square")
    gpu = DrizzleResampler(pixfrac=0.8, scale=2.0, kernel="square", use_gpu=True)
    assert gpu._kernel is not None
    _assert_drizzle_equal(
        gpu.drizzle(frames, shifts, weights=weights),
        cpu.drizzle(frames, shifts, weights=weights),
    )


def test_drizzle_gpu_nan_pattern_matches_cpu() -> None:
    _cuda_usable_or_skip()
    frames = _synthetic_frames(3, 20, 20, seed=8, nan_fraction=0.1)
    shifts = [(0.0, 0.0), (0.3, -0.4), (-0.2, 0.7)]
    cpu = DrizzleResampler(pixfrac=0.8, scale=2.0, kernel="square")
    gpu = DrizzleResampler(pixfrac=0.8, scale=2.0, kernel="square", use_gpu=True)
    assert gpu._kernel is not None
    _assert_drizzle_equal(gpu.drizzle(frames, shifts), cpu.drizzle(frames, shifts))


def test_drizzle_gpu_explicit_output_shape_matches_cpu() -> None:
    _cuda_usable_or_skip()
    frames = _synthetic_frames(2, 16, 16, seed=9)
    shifts = [(0.0, 0.0), (0.3, -0.4)]
    output_shape = (40, 40)
    cpu = DrizzleResampler(pixfrac=0.8, scale=2.0, kernel="square")
    gpu = DrizzleResampler(pixfrac=0.8, scale=2.0, kernel="square", use_gpu=True)
    assert gpu._kernel is not None
    _assert_drizzle_equal(
        gpu.drizzle(frames, shifts, output_shape=output_shape),
        cpu.drizzle(frames, shifts, output_shape=output_shape),
    )


def test_drizzle_convenience_use_gpu_matches_cpu() -> None:
    _cuda_usable_or_skip()
    frames = _synthetic_frames(3, 20, 20, seed=11)
    shifts = [(0.0, 0.0), (0.3, -0.4), (-0.2, 0.7)]
    _assert_drizzle_equal(
        drizzle(frames, shifts, pixfrac=0.8, scale=2.0, use_gpu=True),
        drizzle(frames, shifts, pixfrac=0.8, scale=2.0),
    )


def test_drizzle_gpu_speed_smoke() -> None:
    """Rough perf smoke: GPU scatter must not be dramatically slower than
    the CPU reference, and must still match it."""
    _cuda_usable_or_skip()
    rng = np.random.default_rng(13)
    frames = rng.normal(100.0, 10.0, (8, 256, 256)).astype(np.float32)
    shifts = [(0.3 * i % 1.0, -0.2 * i % 1.0) for i in range(8)]

    # Warm up (the raw kernel JIT-compiles on first use).
    gpu = DrizzleResampler(pixfrac=0.8, scale=2.0, kernel="square", use_gpu=True)
    assert gpu._kernel is not None
    gpu.drizzle(_synthetic_frames(2, 8, 8, seed=1), [(0.0, 0.0), (0.1, 0.1)])

    start = time.perf_counter()
    cpu_result = DrizzleResampler(
        pixfrac=0.8, scale=2.0, kernel="square"
    ).drizzle(frames, shifts)
    cpu_elapsed = time.perf_counter() - start

    start = time.perf_counter()
    gpu_result = gpu.drizzle(frames, shifts)
    gpu_elapsed = time.perf_counter() - start

    _assert_drizzle_equal(gpu_result, cpu_result)
    assert gpu_elapsed < max(cpu_elapsed * 5.0, 5.0), (
        f"GPU drizzle took {gpu_elapsed:.2f}s vs CPU {cpu_elapsed:.2f}s"
    )


# ---------------------------------------------------------------------------
# Weighted sigma clip: GPU vs CPU reference
# ---------------------------------------------------------------------------


def _wsc_frames(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frames = rng.normal(50.0, 3.0, (6, 32, 32)).astype(np.float32)
    frames[0, 5, 5] = 500.0  # spike
    frames[1, 5, 5] = -300.0  # spike
    frames[2, 5, 5] = np.nan
    frames[0, 7, :] = np.nan  # one frame's whole row NaN
    frames[:, 9, 9] = np.nan  # all-NaN pixel
    return frames


def test_wsc_gpu_matches_cpu() -> None:
    _cuda_usable_or_skip()
    frames = _wsc_frames()
    weights = np.array([0.2, 1.0, 1.5, 0.8, 1.0, 0.0], dtype=np.float64)
    cpu = CpuBackend().weighted_sigma_clip(frames, weights)
    gpu = CudaBackend().weighted_sigma_clip(frames, weights)
    np.testing.assert_allclose(gpu, cpu, atol=1e-4, rtol=1e-4, equal_nan=True)
    assert np.array_equal(np.isnan(gpu), np.isnan(cpu))
    assert np.isnan(gpu[9, 9])  # all-NaN pixel stays NaN
    assert abs(gpu[5, 5] - 50.0) < 5.0  # spikes rejected, survivor mean ~50


def test_wsc_gpu_all_nan_and_zero_weight_columns_matches_cpu() -> None:
    _cuda_usable_or_skip()
    frames = _wsc_frames(seed=17)
    frames[:, 12, 12] = np.nan
    weights = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # survivor-mean fallback
    cpu = CpuBackend().weighted_sigma_clip(frames, weights)
    gpu = CudaBackend().weighted_sigma_clip(frames, weights)
    np.testing.assert_allclose(gpu, cpu, atol=1e-4, rtol=1e-4, equal_nan=True)
    assert np.array_equal(np.isnan(gpu), np.isnan(cpu))
    assert np.isfinite(gpu).any()
    assert np.isnan(gpu[12, 12])


def test_wsc_gpu_plain_synthetic_matches_cpu() -> None:
    _cuda_usable_or_skip()
    rng = np.random.default_rng(21)
    frames = rng.normal(100.0, 4.0, (8, 40, 40)).astype(np.float32)
    weights = np.linspace(0.5, 1.5, 8)
    cpu = CpuBackend().weighted_sigma_clip(frames, weights)
    gpu = CudaBackend().weighted_sigma_clip(frames, weights)
    np.testing.assert_allclose(gpu, cpu, atol=1e-4, rtol=1e-4, equal_nan=True)
    assert np.array_equal(np.isnan(gpu), np.isnan(cpu))


def test_wsc_cpu_backend_matches_tile_combiner() -> None:
    """The backend's CPU reference must reproduce the production tile
    combiner bit-for-bit (same math, same fallback rules)."""
    from astrostack.fits_stack import _WeightedSigmaClipTileCombiner

    frames = _wsc_frames(seed=23)
    weights = np.array([0.2, 1.0, 1.5, 0.8, 1.0, 0.0], dtype=np.float64)
    combiner = _WeightedSigmaClipTileCombiner(
        sigma_low=3.0, sigma_high=3.0, frame_weights=weights
    )
    combiner_output = combiner.run(
        lambda: iter(frames),
        shape=frames.shape[1:],
        frame_count=frames.shape[0],
    )
    backend_output = CpuBackend().weighted_sigma_clip(frames, weights)
    np.testing.assert_array_equal(backend_output, combiner_output)


def test_wsc_backend_validation() -> None:
    frames = _synthetic_frames(4, 8, 8)
    with pytest.raises(ValueError):
        CpuBackend().weighted_sigma_clip(frames[:2], np.ones(2))  # < 3 frames
    with pytest.raises(ValueError):
        CpuBackend().weighted_sigma_clip(frames, np.ones(3))  # weight count
    with pytest.raises(ValueError):
        CpuBackend().weighted_sigma_clip(
            frames, np.array([1.0, 1.0, 1.0, -1.0])
        )  # negative weight
