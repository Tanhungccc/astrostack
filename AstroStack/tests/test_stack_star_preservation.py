"""Star-preservation regression tests for ``winsorized-sigma``.

Undersampled Seestar frames (FWHM ~2 px) with large dither put a star core
on a different sub-pixel phase in every frame.  A median-centred sigma clip
then classifies the bright samples as outliers and deletes the star (the
published NGC 7293 / Eagle masters collapsed from ~33,500 ADU per frame to
~1,370 ADU after stacking).  These tests pin the two fixes:

* ``sigma_high`` defaults to 6.0 for winsorized-sigma (asymmetric clip);
* bipolar pixels (``p90 - median > 5 * (median - p10)``) never reject their
  high side, because that side is a point source, not a one-sided defect.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy import ndimage

from astrostack.backends import CpuBackend, _winsorized_sigma_stack
from astrostack.fits_stack import (
    _MedianTileCombiner,
    _WinsorizedSigmaCombiner,
    stack_fits,
)

SIZE = 128
N_FRAMES = 12
BACKGROUND = 1200.0
NOISE_SIGMA = 30.0
STAR_PEAK = 15000.0
STAR_FWHM = 2.0
STAR_CENTER = (64, 64)


def _star_image(shape: tuple[int, int] = (SIZE, SIZE)) -> np.ndarray:
    sigma = STAR_FWHM / 2.3548200450309493
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    cy, cx = STAR_CENTER
    return (STAR_PEAK - BACKGROUND) * np.exp(
        -(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma * sigma))
    )


def _aligned_cube(rng: np.random.Generator) -> np.ndarray:
    """Frames already registered, with only the residual sub-pixel dither.

    The star stays on the same pixel but its sub-pixel phase varies by
    +/-0.5 px, which is what the cubic resampling leaves behind.
    """

    star = _star_image()
    frames = []
    for _ in range(N_FRAMES):
        dy, dx = rng.uniform(-0.5, 0.5, size=2)
        frame = ndimage.shift(star, (dy, dx), order=3, mode="nearest")
        frame += BACKGROUND + rng.normal(0.0, NOISE_SIGMA, star.shape)
        frames.append(frame.astype(np.float32))
    return np.stack(frames)


def _write_frames(directory: Path, cube: np.ndarray) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, frame in enumerate(cube):
        path = directory / f"frame-{index:02d}.fits"
        fits.PrimaryHDU(data=frame).writeto(path)
        paths.append(path)
    return paths


def _read_stack(path: Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path, memmap=False) as hdus:
        return np.asarray(hdus[0].data, dtype=np.float32), hdus[0].header


def test_winsorized_preserves_star_with_subpixel_dither(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(20261109)
    aligned = _aligned_cube(rng)

    # The production stack sees registered (aligned) frames.  Feed the real
    # stack_fits entry point so the actual routing/metadata is exercised.
    paths = _write_frames(tmp_path / "aligned", aligned)
    output = tmp_path / "winsor.fits"
    stack_fits(
        paths,
        output,
        combine="winsorized-sigma",
        device="cpu",
        tile_rows=SIZE,
        auto_exclude=False,
        virtual_dither=False,
        overwrite=True,
    )
    stacked, header = _read_stack(output)

    assert header["SIGLOW"] == pytest.approx(3.0)
    assert header["SIGHIGH"] == pytest.approx(6.0)
    star_peak = float(stacked.max())
    assert star_peak >= 0.8 * STAR_PEAK, (
        f"winsorized-sigma kept only {star_peak:.0f} ADU of a "
        f"{STAR_PEAK:.0f} ADU star"
    )

    # Control arm: the same frames placed on an integer dither grid, i.e.
    # before registration.  A plain per-pixel median has no way to recover
    # the star and collapses to the background level.
    raw = np.stack(
        [
            ndimage.shift(
                frame,
                tuple(rng.integers(-6, 7, size=2)),
                order=3,
                mode="nearest",
            )
            for frame in aligned
        ]
    ).astype(np.float32)
    median_stack = _MedianTileCombiner(CpuBackend()).run(
        lambda: iter(raw),
        shape=(SIZE, SIZE),
        frame_count=N_FRAMES,
    )
    assert float(median_stack.max()) <= 0.5 * STAR_PEAK

    # Background noise must still average down by ~1/sqrt(N).
    corner = (slice(0, 32), slice(0, 32))
    per_frame_noise = float(
        np.median([np.std(frame[corner], ddof=1) for frame in aligned])
    )
    stack_noise = float(np.std(stacked[corner], ddof=1))
    assert stack_noise <= 1.25 * per_frame_noise / np.sqrt(N_FRAMES)


def test_winsorized_default_sighigh_is_asymmetric(
    tmp_path: Path,
) -> None:
    """Default winsorized SIGHIGH is 6.0; an explicit value is preserved."""

    rng = np.random.default_rng(7)
    cube = (
        BACKGROUND
        + rng.normal(0.0, NOISE_SIGMA, (N_FRAMES, 32, 32))
    ).astype(np.float32)
    paths = _write_frames(tmp_path / "flat", cube)

    default_output = tmp_path / "default.fits"
    stack_fits(
        paths,
        default_output,
        combine="winsorized-sigma",
        device="cpu",
        tile_rows=32,
        auto_exclude=False,
        virtual_dither=False,
        overwrite=True,
    )
    _, default_header = _read_stack(default_output)
    assert default_header["SIGLOW"] == pytest.approx(3.0)
    assert default_header["SIGHIGH"] == pytest.approx(6.0)

    explicit_output = tmp_path / "explicit.fits"
    stack_fits(
        paths,
        explicit_output,
        combine="winsorized-sigma",
        sigma_low=3.0,
        sigma_high=3.0,
        device="cpu",
        tile_rows=32,
        auto_exclude=False,
        virtual_dither=False,
        overwrite=True,
    )
    _, explicit_header = _read_stack(explicit_output)
    assert explicit_header["SIGLOW"] == pytest.approx(3.0)
    assert explicit_header["SIGHIGH"] == pytest.approx(3.0)


def test_point_source_guard_keeps_high_samples() -> None:
    """Bipolar pixels keep their bright mode even with a symmetric 3 sigma clip.

    A real star core is bimodal: the star in the frames whose sub-pixel
    phase lands on it, background in the others.  The legacy median-centred
    clip rejects the bright mode and returns the background; the guard must
    keep it.  ``_winsorized_sigma_stack`` is the unchanged reference
    implementation and serves as the "before" arm.
    """

    rng = np.random.default_rng(11)
    cube = (
        BACKGROUND
        + rng.normal(0.0, NOISE_SIGMA, (N_FRAMES, SIZE, SIZE))
    ).astype(np.float32)
    # Star core present in 5/12 frames: median = background, p90 = star.
    cube[:5, STAR_CENTER[0], STAR_CENTER[1]] = STAR_PEAK

    guarded = _WinsorizedSigmaCombiner(sigma_low=3.0, sigma_high=3.0).run(
        lambda: iter(cube),
        shape=(SIZE, SIZE),
        frame_count=N_FRAMES,
    )
    legacy = _winsorized_sigma_stack(
        np,
        cube,
        sigma_low=3.0,
        sigma_high=3.0,
    )

    y, x = STAR_CENTER
    keep_fraction = 5.0 / N_FRAMES
    assert guarded[y, x] >= 0.8 * keep_fraction * STAR_PEAK
    assert guarded[y, x] > legacy[y, x] + 0.3 * STAR_PEAK
    assert legacy[y, x] <= 0.1 * STAR_PEAK
