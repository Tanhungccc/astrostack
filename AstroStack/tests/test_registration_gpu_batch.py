"""GPU batch registration prepass (fast path) tests.

Covers the ``--register`` prepass GPU fast path in
``fits_stack._estimate_registrations``:

- the device prep (``registration_gpu.prepare_registration_luminance``)
  reproduces the CPU per-frame recipe (``convert_pattern_to_grbg`` ->
  ``cosmetic_correction(sigma=8)`` -> ``grbg_green_superpixels``), including
  the saturation validity mask;
- batched GPU registration recovers synthetic even shifts (applied with
  ``cv2.warpAffine`` on the scene behind a GRBG mosaic) within +/-1 sensor
  pixel of truth and agrees with the CPU fallback within +/-1 superpixel;
- forcing a GPU failure (monkeypatched prep or correlation) keeps the CPU
  fallback returning the same estimates;
- the VRAM-aware batch sizing stays bounded and degrades to 1 on small caps.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from astropy.io import fits

import astrostack.gpu.registration_gpu as registration_gpu
import astrostack.fits_stack as fits_stack_module
from astrostack.cfa import (
    convert_pattern_to_grbg,
    grbg_green_superpixels,
)
from astrostack.cosmetic import cosmetic_correction
from astrostack.fits_stack import _estimate_registrations
from astrostack.gpu import gpu_available

requires_gpu = pytest.mark.skipif(
    not gpu_available(), reason="CUDA/CuPy unavailable"
)


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def _star_scene(shape: tuple[int, int]) -> np.ndarray:
    """Deterministic sky: gradient plus a dense jittered grid of pixel-scale
    stars.  Every frame shares this sky (only the FOV shifts), like real
    dithered exposures."""
    rng = np.random.default_rng(1000)
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width]
    scene = 500.0 + 0.04 * xx + 0.02 * yy
    for gy in range(96, height - 96, 128):
        for gx in range(96, width - 96, 160):
            sx = gx + int(rng.integers(-40, 41))
            sy = gy + int(rng.integers(-40, 41))
            amp = float(rng.uniform(300.0, 1500.0))
            sigma = float(rng.uniform(2.5, 4.5))
            scene += amp * np.exp(
                -((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * sigma**2)
            )
    return scene.astype(np.float32)


def _make_grbg_mosaic(
    padded_scene: np.ndarray,
    shape: tuple[int, int],
    seed: int,
    dx: float = 0.0,
    dy: float = 0.0,
) -> np.ndarray:
    """GRBG mosaic of the shared sky shifted by (dx, dy); ``seed`` varies only
    the per-exposure read noise (the star field must be common to all
    frames)."""
    height, width = shape
    matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    shifted = cv2.warpAffine(
        padded_scene, matrix, (width + 16, height + 16), flags=cv2.INTER_LINEAR
    )
    rng = np.random.default_rng(seed + 5000)
    mosaic = shifted[8 : 8 + height, 8 : 8 + width].astype(np.float32)
    mosaic += rng.normal(0.0, 5.0, size=mosaic.shape).astype(np.float32)
    # Definite single-site hot pixels: the cosmetic stage must remove these
    # before the superpixel average, exactly like the CPU prepass does.
    mosaic[37, 51] = 60000.0
    mosaic[201, 99] = 55000.0
    return mosaic


def _make_rggb_mosaic(shape: tuple[int, int], seed: int) -> np.ndarray:
    """Raw mosaic in RGGB order (exercises the device pattern conversion)."""
    padded_scene = _star_scene((shape[0] + 16, shape[1] + 16))
    grbg = _make_grbg_mosaic(padded_scene, shape, seed)
    # Site swap GRBG -> RGGB: R moves to (0,0), B to (1,1).
    rggb = np.empty_like(grbg)
    rggb[0::2, 0::2] = grbg[0::2, 1::2]  # R
    rggb[0::2, 1::2] = grbg[0::2, 0::2]  # G
    rggb[1::2, 0::2] = grbg[1::2, 1::2]  # G
    rggb[1::2, 1::2] = grbg[1::2, 0::2]  # B
    return rggb


def _write_frame(path: Path, data: np.ndarray, bayer: str = "GRBG") -> None:
    hdu = fits.PrimaryHDU(data=np.clip(np.asarray(data), 0, 65535).astype(np.uint16))
    hdu.header["BAYERPAT"] = bayer
    hdu.writeto(path)


def _make_frames(
    directory: Path,
    shifts: list[tuple[float, float]],
    shape: tuple[int, int] = (1024, 2048),
) -> list[Path]:
    """Write one FITS set for the given shifts (sky built once)."""
    directory.mkdir(parents=True, exist_ok=True)
    padded_scene = _star_scene((shape[0] + 16, shape[1] + 16))
    paths = []
    for index, (dx, dy) in enumerate(shifts):
        path = directory / f"frame_{index}.fits"
        _write_frame(
            path, _make_grbg_mosaic(padded_scene, shape, 1000 + index, dx=dx, dy=dy)
        )
        paths.append(path)
    return paths


@pytest.fixture(scope="module")
def five_frames(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    return _make_frames(
        tmp_path_factory.mktemp("frames5"), [(0.0, 0.0)] + _SHIFTS
    )


@pytest.fixture(scope="module")
def three_frames(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    return _make_frames(
        tmp_path_factory.mktemp("frames3"),
        [(0.0, 0.0), (4.0, -2.0), (-6.0, 6.0)],
    )


def _cpu_read_green(mosaic: np.ndarray, pattern: str) -> np.ndarray:
    """The exact CPU recipe of the registration prepass read."""
    grbg = convert_pattern_to_grbg(mosaic, pattern)
    corrected, _ = cosmetic_correction(grbg, sigma=8.0)
    return grbg_green_superpixels(corrected)


# ---------------------------------------------------------------------------
# Device prep vs CPU recipe
# ---------------------------------------------------------------------------

@requires_gpu
def test_prepare_registration_luminance_matches_cpu_read_green() -> None:
    shape = (256, 512)
    mosaics = [_make_rggb_mosaic(shape, 10 + i) for i in range(3)]

    gpu_luminance = registration_gpu.prepare_registration_luminance(
        mosaics, patterns=["RGGB"] * 3
    )
    cpu_luminance = np.stack(
        [_cpu_read_green(mosaic, "RGGB") for mosaic in mosaics], axis=0
    )

    assert gpu_luminance.shape == (3, shape[0] // 2, shape[1] // 2)
    np.testing.assert_array_equal(
        np.isfinite(gpu_luminance), np.isfinite(cpu_luminance)
    )
    np.testing.assert_allclose(
        gpu_luminance, cpu_luminance, rtol=1e-4, atol=1e-2, equal_nan=True
    )


@requires_gpu
def test_prepare_registration_luminance_saturation_mask_matches_cpu() -> None:
    shape = (256, 512)
    padded_scene = _star_scene((shape[0] + 16, shape[1] + 16))
    mosaics = [_make_grbg_mosaic(padded_scene, shape, 40 + i) for i in range(2)]
    # Between the sky level and the star cores: bright cores drop out of the
    # valid mask on both paths.
    limit = 1400.0

    gpu_luminance = registration_gpu.prepare_registration_luminance(
        mosaics,
        patterns=["GRBG"] * 2,
        saturation_limits=[limit] * 2,
    )
    cpu_luminance = []
    for mosaic in mosaics:
        grbg = convert_pattern_to_grbg(mosaic, "GRBG")
        corrected, _ = cosmetic_correction(grbg, sigma=8.0)
        valid = np.isfinite(corrected) & (corrected < limit)
        cpu_luminance.append(grbg_green_superpixels(corrected, valid))

    np.testing.assert_array_equal(
        np.isfinite(gpu_luminance),
        np.isfinite(np.stack(cpu_luminance, axis=0)),
    )
    np.testing.assert_allclose(
        gpu_luminance,
        np.stack(cpu_luminance, axis=0),
        rtol=1e-4,
        atol=1e-2,
        equal_nan=True,
    )


@requires_gpu
def test_prepare_batched_luminance_chunk_independent_matches_cpu(
    monkeypatch,
) -> None:
    """Chunked batched cosmetic must be bit-identical per frame to chunk=1
    (the pre-batch per-frame loop) and to the CPU recipe."""
    shape = (256, 512)
    mosaics = [_make_grbg_mosaic(_star_scene((shape[0] + 16, shape[1] + 16)), shape, 70 + i) for i in range(5)]

    monkeypatch.setattr(registration_gpu, "_prep_chunk_size", lambda cp, s: 1)
    per_frame = registration_gpu.prepare_registration_luminance(
        mosaics, patterns=["GRBG"] * 5
    )
    monkeypatch.setattr(registration_gpu, "_prep_chunk_size", lambda cp, s: 4)
    chunked = registration_gpu.prepare_registration_luminance(
        mosaics, patterns=["GRBG"] * 5
    )

    np.testing.assert_array_equal(per_frame, chunked)
    cpu = np.stack([_cpu_read_green(m, "GRBG") for m in mosaics], axis=0)
    np.testing.assert_array_equal(np.isfinite(chunked), np.isfinite(cpu))
    np.testing.assert_allclose(chunked, cpu, rtol=1e-4, atol=1e-2, equal_nan=True)


@requires_gpu
def test_prepare_batched_luminance_chunk_independent_with_saturation(
    monkeypatch,
) -> None:
    shape = (256, 512)
    padded = _star_scene((shape[0] + 16, shape[1] + 16))
    mosaics = [_make_grbg_mosaic(padded, shape, 80 + i) for i in range(5)]
    limit = 1400.0

    monkeypatch.setattr(registration_gpu, "_prep_chunk_size", lambda cp, s: 1)
    per_frame = registration_gpu.prepare_registration_luminance(
        mosaics,
        patterns=["GRBG"] * 5,
        saturation_limits=[limit] * 5,
    )
    monkeypatch.setattr(registration_gpu, "_prep_chunk_size", lambda cp, s: 4)
    chunked = registration_gpu.prepare_registration_luminance(
        mosaics,
        patterns=["GRBG"] * 5,
        saturation_limits=[limit] * 5,
    )

    np.testing.assert_array_equal(per_frame, chunked)
    cpu = []
    for mosaic in mosaics:
        grbg = convert_pattern_to_grbg(mosaic, "GRBG")
        corrected, _ = cosmetic_correction(grbg, sigma=8.0)
        valid = np.isfinite(corrected) & (corrected < limit)
        cpu.append(grbg_green_superpixels(corrected, valid))
    np.testing.assert_array_equal(
        np.isfinite(chunked), np.isfinite(np.stack(cpu, axis=0))
    )
    np.testing.assert_allclose(
        chunked, np.stack(cpu, axis=0), rtol=1e-4, atol=1e-2, equal_nan=True
    )


@requires_gpu
def test_prepare_mixed_patterns_fall_back_to_per_frame() -> None:
    """Mixed CFA patterns must take the per-frame fallback and still match
    the CPU recipe for every frame."""
    shape = (256, 512)
    padded = _star_scene((shape[0] + 16, shape[1] + 16))
    grbg = [_make_grbg_mosaic(padded, shape, 90 + i) for i in range(3)]
    rggb = [_make_rggb_mosaic(shape, 95 + i) for i in range(3)]
    mosaics = [grbg[0], rggb[0], grbg[1], rggb[1], grbg[2], rggb[2]]
    patterns = ["GRBG", "RGGB"] * 3

    gpu = registration_gpu.prepare_registration_luminance(
        mosaics, patterns=patterns
    )
    cpu = np.stack(
        [_cpu_read_green(m, p) for m, p in zip(mosaics, patterns)], axis=0
    )
    np.testing.assert_array_equal(np.isfinite(gpu), np.isfinite(cpu))
    np.testing.assert_allclose(
        gpu, cpu, rtol=1e-4, atol=1e-2, equal_nan=True
    )


# ---------------------------------------------------------------------------
# Device cosmetic twin: batch-repartition invariance (card 42)
# ---------------------------------------------------------------------------

def _floor_binding_frames(shape: tuple[int, int]) -> list[np.ndarray]:
    """Three GRBG mosaics designed so the per-frame colour-class MAD floors
    are distinct AND bind (raise ``same_mad``) at an injected spike pixel.

    Frame f gets a different noise sigma per colour class, and each frame
    carries one spike sitting in a constant-valued 5x5 patch (zero local
    MAD, so the class floor alone sets the suspect scale).  Pre-fix, the
    class floors were scrambled across frames for B > 1 (card 42), so the
    spike decisions flipped between batched(B=3) and batched(B=1).
    """
    height, width = shape
    # Per-frame (class (0,0), (0,1), (1,0), (1,1)) noise sigmas: the spike
    # class is tiny so its true floor ~0, while the class it was scrambled
    # with pre-fix (frame 0 class 1 <- frame 1 class 0, frame 1 class 2 <-
    # frame 0 class 2, frame 2 class 1 <- frame 0 class 3) is loud.
    sigmas = [
        (60.0, 0.05, 8.0, 60.0),
        (2.0, 60.0, 0.05, 8.0),
        (8.0, 0.05, 60.0, 2.0),
    ]
    # Spike sites: class 1 (even row, odd col), class 2 (odd, even), class 1.
    spikes = [(30, 33), (31, 30), (32, 35)]
    frames = []
    for index in range(3):
        rng = np.random.default_rng(4200 + index)
        noise = rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
        scale = np.empty((height, width), dtype=np.float32)
        table = sigmas[index]
        scale[0::2, 0::2] = table[0]
        scale[0::2, 1::2] = table[1]
        scale[1::2, 0::2] = table[2]
        scale[1::2, 1::2] = table[3]
        mosaic = (100.0 + noise * scale).astype(np.float32)
        spike_y, spike_x = spikes[index]
        # Constant 5x5 patch: all 8 stride-2 same-colour neighbours and all
        # 4 cross-channel neighbours sit at exactly 100, so the local MADs
        # vanish and the class MAD floor alone gates the spike.
        mosaic[spike_y - 2:spike_y + 3, spike_x - 2:spike_x + 3] = 100.0
        mosaic[spike_y, spike_x] = 150.0  # 50 ADU over the local median
        mosaic[5, 7] = np.nan  # masked site (excluded from every statistic)
        mosaic[0, 0] = 9000.0  # border hot pixel (NaN-pad corner path)
        mosaic[height - 1, width - 1] = 8500.0  # opposite-corner hot pixel
        frames.append(mosaic)
    return frames


@requires_gpu
def test_cosmetic_mosaic_batch_bit_identity_across_batch_sizes() -> None:
    """Card 42 T1: the device cosmetic twin must be batch-repartition
    invariant — ``batched(B=3)[i] == batched(B=1)[i]`` bit for bit.

    Fix and test landed together (card 42 §2): the pre-fix code flattened
    the stacked colour-class slices class-major/frame-minor
    (``reshape(4*batch, -1)``) but read them back frame-major
    (``class_mad.reshape(batch, 4)``), so for B > 1 every frame's
    colour-class MAD floor was a cross-frame/cross-class scramble while
    B=1 stayed correct.  On pre-fix semantics this test FAILS on the
    floor-binding spike pixels (e.g. frame 0's class-1 floor came from
    frame 1's class-0 noise, suppressing its repair).
    """
    cp = registration_gpu.get_cupy()
    shape = (64, 80)
    frames = _floor_binding_frames(shape)
    batched = registration_gpu._cosmetic_mosaic_batch_device(
        cp, cp.asarray(np.stack(frames, axis=0)), 0.0
    )
    for index, mosaic in enumerate(frames):
        single = registration_gpu._cosmetic_mosaic_batch_device(
            cp, cp.asarray(mosaic[None, ...]), 0.0
        )
        np.testing.assert_array_equal(
            cp.asnumpy(batched[index]),
            cp.asnumpy(single[0]),
            err_msg=(
                f"frame {index} differs between B=3 and B=1 device cosmetic "
                "(per-frame class MAD floors are not batch-repartition "
                "invariant)"
            ),
        )


# ---------------------------------------------------------------------------
# End-to-end estimates through _estimate_registrations
# ---------------------------------------------------------------------------

_SHAPES = (1024, 2048)  # 2_097_152 pixels: passes the >=2 MP GPU gate
_SHIFTS = [(4.0, -2.0), (-6.0, 6.0), (8.0, -4.0), (2.0, 10.0)]


def _run_estimates(paths: list[Path], *, use_gpu: bool):
    return _estimate_registrations(
        paths,
        _SHAPES,
        model="translation",
        saturation_limits={},
        cfa_patterns={path: "GRBG" for path in paths},
        warm_fraction=0.0,
        workers=2,
        use_gpu=use_gpu,
    )


@requires_gpu
def test_gpu_batch_registration_recovers_known_shifts(
    five_frames: list[Path],
) -> None:
    paths = five_frames

    gpu_estimates = _run_estimates(paths, use_gpu=True)

    assert len(gpu_estimates) == len(paths)
    assert gpu_estimates[0].method == "IDENTITY"
    assert gpu_estimates[0].dx == 0.0 and gpu_estimates[0].dy == 0.0
    for estimate, (dx, dy) in zip(gpu_estimates[1:], _SHIFTS):
        assert estimate.method == "PHASE"
        assert estimate.response > 0
        # dx/dy are superpixel units: truth is (dx/2, dy/2).  +/-1 sensor
        # pixel == +/-0.5 superpixels (downsampled-peak refinement tolerance).
        assert estimate.dx * 2.0 == pytest.approx(dx, abs=1.0), estimate
        assert estimate.dy * 2.0 == pytest.approx(dy, abs=1.0), estimate


@requires_gpu
def test_gpu_batch_registration_matches_cpu_fallback(
    five_frames: list[Path],
) -> None:
    paths = five_frames

    gpu_estimates = _run_estimates(paths, use_gpu=True)
    cpu_estimates = _run_estimates(paths, use_gpu=False)

    for gpu_estimate, cpu_estimate in zip(gpu_estimates[1:], cpu_estimates[1:]):
        # GPU batch returns "PHASE"; CPU hierarchical returns "PHASE_HIER" —
        # same translation, different estimator label.
        assert abs(gpu_estimate.dx - cpu_estimate.dx) <= 1.0
        assert abs(gpu_estimate.dy - cpu_estimate.dy) <= 1.0


@requires_gpu
def test_gpu_batch_registration_handles_multiple_batches(
    five_frames: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = five_frames
    monkeypatch.setattr(
        registration_gpu, "registration_batch_size", lambda shape, **_: 2
    )

    gpu_estimates = _run_estimates(paths, use_gpu=True)

    # 4 pending frames in batches of 2 -> two correlation rounds, all results.
    assert len(gpu_estimates) == len(paths)
    for estimate, (dx, dy) in zip(gpu_estimates[1:], _SHIFTS):
        assert estimate.method == "PHASE"
        assert estimate.dx * 2.0 == pytest.approx(dx, abs=1.0), estimate
        assert estimate.dy * 2.0 == pytest.approx(dy, abs=1.0), estimate


# ---------------------------------------------------------------------------
# GPU failure -> CPU fallback
# ---------------------------------------------------------------------------

def _assert_fallback_matches_cpu(
    paths: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    gpu_estimates = _run_estimates(paths, use_gpu=True)
    cpu_estimates = _run_estimates(paths, use_gpu=False)
    assert len(gpu_estimates) == len(cpu_estimates)
    for gpu_estimate, cpu_estimate in zip(gpu_estimates, cpu_estimates):
        assert gpu_estimate.dx == cpu_estimate.dx
        assert gpu_estimate.dy == cpu_estimate.dy
        assert gpu_estimate.response == cpu_estimate.response
        assert gpu_estimate.method == cpu_estimate.method
    captured = capsys.readouterr()
    assert "falling back to CPU registration" in captured.err


def test_gpu_prep_failure_falls_back_to_cpu(
    three_frames: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def broken_prep(*args, **kwargs):
        raise RuntimeError("simulated device prep failure")

    monkeypatch.setattr(registration_gpu, "prepare_registration_luminance", broken_prep)
    _assert_fallback_matches_cpu(three_frames, capsys)


def test_gpu_correlation_failure_falls_back_to_cpu(
    three_frames: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def broken_correlation(*args, **kwargs):
        raise RuntimeError("simulated cuFFT failure")

    monkeypatch.setattr(registration_gpu, "phase_translation_batch", broken_correlation)
    _assert_fallback_matches_cpu(three_frames, capsys)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

@requires_gpu
def test_fully_masked_luminance_degrades_to_zero_shift() -> None:
    shape = (256, 512)
    padded_scene = _star_scene((shape[0] + 16, shape[1] + 16))
    mosaic = _make_grbg_mosaic(padded_scene, shape, 77)
    reference = registration_gpu.prepare_registration_luminance(
        [mosaic], patterns=["GRBG"]
    )[0]
    # A saturation limit below every pixel masks the whole frame; the
    # correlation must answer a zero shift with zero confidence instead of
    # raising or returning NaN.
    moving = registration_gpu.prepare_registration_luminance(
        [mosaic], patterns=["GRBG"], saturation_limits=[1.0]
    )[0]

    translations = registration_gpu.phase_translation_batch(reference, [moving])

    assert len(translations) == 1
    dx, dy, response = translations[0]
    assert (dx, dy, response) == (0.0, 0.0, 0.0)


@requires_gpu
def test_registration_batch_size_stays_bounded() -> None:
    cp = registration_gpu.get_cupy()
    pool = cp.get_default_memory_pool()
    original_limit = pool.get_limit()
    try:
        # Default sizing is bounded by max_batch.
        assert 1 <= registration_gpu.registration_batch_size((512, 512)) <= 8
        # A tiny pool cap forces a single frame at a time for big mosaics.
        pool.set_limit(64 * 1024 * 1024)
        assert registration_gpu.registration_batch_size((4096, 4096)) == 1
    finally:
        pool.set_limit(original_limit)
