"""Tests for the star-lattice registration estimator (D8).

The estimator exists because phase correlation answers (0, 0) for every real
frame: on 475 Eagle frames the app shift was < 0.05 px in 475/475 cases while
the true dither had p50 43.7 px.  These tests pin the two properties that make
the lattice path different:

* it ignores a static sensor pattern that would otherwise win the correlation
  (the pattern is injected with realistic strength and must not move the
  answer), and
* it recovers a known dither to a fraction of a pixel, and *refuses* (rather
  than guesses) when the frame carries too few stars.
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.registration.lattice import (
    LatticeShift,
    detect_sources,
    estimate_static_pattern,
    estimate_translation_lattice,
    green_plane,
    match_to_reference,
)


def _scene(
    height: int = 512,
    width: int = 512,
    n_stars: int = 60,
    seed: int = 7,
    dy: float = 0.0,
    dx: float = 0.0,
    pattern: np.ndarray | None = None,
    read_noise: float = 8.0,
) -> np.ndarray:
    """Bayer mosaic (GRBG) of a star field whose sky is shifted by (dy, dx).

    The same star list is rendered at positions offset by exactly (dy, dx), so
    the sky moves while the CFA grid and the static pattern stay on the sensor
    — the situation that defeats phase correlation.  (Shifting a finished
    mosaic instead would also move the CFA phase, which no real frame does.)
    """
    rng = np.random.default_rng(seed)
    stars = [
        (rng.uniform(40, height - 40), rng.uniform(40, width - 40),
         rng.uniform(400.0, 4000.0), rng.uniform(1.0, 1.4))
        for _ in range(n_stars)
    ]
    yy, xx = np.mgrid[0:height, 0:width]
    mosaic = np.full((height, width), 1000.0, dtype=np.float32)
    for y, x, amp, sigma in stars:
        mosaic += amp * np.exp(
            -(((yy - (y + dy)) ** 2 + (xx - (x + dx)) ** 2) / (2 * sigma ** 2))
        )
    if pattern is not None:
        mosaic = mosaic + pattern
    if read_noise > 0:
        mosaic = mosaic + rng.normal(0.0, read_noise, mosaic.shape).astype(np.float32)
    return np.asarray(mosaic, dtype=np.float32)


@pytest.mark.parametrize("truth", [(0.0, 0.0), (12.0, -7.0), (-31.0, 24.0)])
def test_recovers_known_dither(truth: tuple[float, float]) -> None:
    """A known dither is recovered to better than a quarter pixel."""
    ref = _scene(dy=0.0, dx=0.0)
    mov = _scene(dy=truth[0], dx=truth[1])
    result = match_to_reference(ref, mov, max_shift=90.0)
    assert result.usable, result.reasons
    assert result.dx == pytest.approx(truth[1], abs=0.25)
    assert result.dy == pytest.approx(truth[0], abs=0.25)


def test_static_pattern_does_not_pin_the_shift() -> None:
    """A fixed-pattern foreground must not drag the answer to zero lag.

    This is the failure mode of the correlator: zero-lag pattern correlation
    0.253 against 0.010 at the true shift, i.e. weight 0.96 to the wrong answer.
    """
    rng = np.random.default_rng(3)
    pattern = rng.normal(0.0, 40.0, (512, 512)).astype(np.float32)
    ref = _scene(seed=11, pattern=pattern)
    mov = _scene(seed=11, dy=18.0, dx=-9.0, pattern=pattern)
    result = match_to_reference(ref, mov, max_shift=90.0)
    assert result.usable, result.reasons
    assert result.dx == pytest.approx(-9.0, abs=0.3), result.as_row()
    assert result.dy == pytest.approx(18.0, abs=0.3), result.as_row()


def test_refuses_when_too_few_stars() -> None:
    """No stars means 'unmeasurable', not a made-up (0, 0)."""
    flat = np.full((256, 256), 1000.0, dtype=np.float32)
    result: LatticeShift = match_to_reference(flat, flat)
    assert not result.ok and not result.usable
    assert any("sources" in reason for reason in result.reasons)


def test_static_pattern_estimate_is_low_quantile_over_time() -> None:
    """A bright transient in a few frames must not enter the pattern."""
    frames = []
    for index in range(12):
        frame = np.full((32, 32), 1000.0 + index, dtype=np.float32)
        if index % 4 == 0:
            frame[10:14, 10:14] += 5000.0          # star / CR in a third of frames
        frames.append(frame)
    paths = []
    import tempfile
    from pathlib import Path

    from astropy.io import fits

    with tempfile.TemporaryDirectory() as folder:
        for index, frame in enumerate(frames):
            path = Path(folder) / f"f{index:03d}.fit"
            fits.PrimaryHDU(frame).writeto(path)
            paths.append(path)
        pattern = estimate_static_pattern(paths, tile=16)
    # the 20th percentile of a series that is 1000+i with 3 outliers is ~1002,
    # never the 6000 of the transient frames
    assert pattern.shape == (32, 32)
    assert float(np.median(pattern)) == pytest.approx(1002.0, abs=3.0)
    assert float(pattern.max()) < 6100.0
    assert float(np.median(pattern[10:14, 10:14])) < 1100.0


def test_green_plane_and_detection_shapes() -> None:
    """Green superpixel sampling halves the shape; detection is sub-pixel."""
    mosaic = _scene(seed=5)
    plane = green_plane(mosaic, "GRBG")
    assert plane.shape == (mosaic.shape[0] // 2, mosaic.shape[1] // 2)
    points = detect_sources(plane)
    assert points.shape[1] == 2 and points.shape[0] > 10
    # centroids must sit inside the image, not on its border
    assert np.all(points >= 0)
    assert np.all(points[:, 0] < plane.shape[0])
    assert np.all(points[:, 1] < plane.shape[1])


def test_estimate_translation_lattice_end_to_end() -> None:
    """Wrapper: mosaics in, usable shift out, pattern subtracted internally."""
    rng = np.random.default_rng(21)
    pattern = rng.normal(0.0, 25.0, (512, 512)).astype(np.float32)
    ref = _scene(seed=21, pattern=pattern)
    mov = _scene(seed=21, dy=-6.0, dx=15.0, pattern=pattern)
    result = estimate_translation_lattice(ref, mov, static_pattern=pattern)
    assert result.usable, result.reasons
    assert result.dx == pytest.approx(15.0, abs=0.35)
    assert result.dy == pytest.approx(-6.0, abs=0.35)
