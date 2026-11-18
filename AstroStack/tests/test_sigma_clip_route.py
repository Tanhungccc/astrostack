"""Card 74 / Chronos D4: the sigma-clip single-drain route.

The streaming ``TileStacker`` drains the whole per-tile stream once per
sigma-clip pass (``sigma_iterations + 1`` drains = 4x read+debayer+warp
of every frame tile at the defaults — measured as the top engine cost).
The buffered ``_SigmaClipRejectionTileCombiner`` gathers the tile cube
once; its docstring claims an EXACT arithmetic mirror of the streaming
moments.  These tests are the mirror's pin and the route's contract.
"""
from __future__ import annotations

import numpy as np

from astrostack.backends import CpuBackend
from astrostack.fits_stack import (
    SIGMA_CLIP_BUFFER_MAX_BYTES,
    _make_tile_combiner,
    _SigmaClipRejectionTileCombiner,
)
from astrostack.pipeline import TileStacker


def _outlier_stream(n_frames: int = 7, h: int = 24, w: int = 20):
    rng = np.random.default_rng(41)
    base = 1000.0 + rng.normal(0.0, 4.0, (n_frames, h, w))
    # per-pixel outliers (satellites, cosmic rays) + NaN holes + a star
    base[2, 5, 5] = 9000.0
    base[4, 11, 13] = -4000.0
    base[0, 3:6, 3:6] = np.nan
    base[6, 20, 1] = 25000.0
    yy, xx = np.mgrid[0:h, 0:w]
    for f in range(n_frames):
        base[f] += 500.0 * np.exp(-((yy - 12) ** 2 + (xx - 10) ** 2) / 8.0)
    return [b.astype(np.float32) for b in base]


def test_buffered_mirror_is_bit_exact_vs_streaming() -> None:
    frames = _outlier_stream()
    shape = frames[0].shape
    streaming = TileStacker(
        backend=CpuBackend(), method="sigma-clip",
        sigma_low=3.0, sigma_high=3.0, sigma_iterations=3,
    )
    buffered = _SigmaClipRejectionTileCombiner(
        sigma_low=3.0, sigma_high=3.0, iterations=3,
    )
    a = streaming.run(lambda: iter(frames), shape=shape, frame_count=len(frames))
    b = buffered.run(lambda: iter(frames), shape=shape, frame_count=len(frames))
    assert np.array_equal(a, b, equal_nan=True), (
        f"mirror broken: max |delta| = "
        f"{np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64)))}")


def test_buffered_mirror_stays_exact_at_1_iteration_and_asymmetric_sigmas() -> None:
    frames = _outlier_stream()
    shape = frames[0].shape
    for low, high, iters in ((3.0, 3.0, 1), (2.5, 4.0, 2), (1.5, 1.5, 5)):
        streaming = TileStacker(
            backend=CpuBackend(), method="sigma-clip",
            sigma_low=low, sigma_high=high, sigma_iterations=iters,
        )
        buffered = _SigmaClipRejectionTileCombiner(
            sigma_low=low, sigma_high=high, iterations=iters,
        )
        a = streaming.run(lambda: iter(frames), shape=shape, frame_count=len(frames))
        b = buffered.run(lambda: iter(frames), shape=shape, frame_count=len(frames))
        assert np.array_equal(a, b, equal_nan=True), (low, high, iters)


def test_route_picks_buffered_when_cube_fits_and_drains_once() -> None:
    frames = _outlier_stream()
    shape = frames[0].shape
    combiner = _make_tile_combiner(
        backend=CpuBackend(), method="sigma-clip",
        sigma_low=3.0, sigma_high=3.0, sigma_iterations=3,
        frame_weights=None, record_rejection=False,
        telemetry_path=None,
    )
    drains = []

    def counted():
        drains.append(1)
        return iter(frames)

    out = combiner.run(counted, shape=shape, frame_count=len(frames))
    assert combiner.last_route == "buffered", (
        "the buffered mirror must serve the default sigma-clip route when "
        "the cube fits SIGMA_CLIP_BUFFER_MAX_BYTES")
    assert len(drains) == 1, f"buffered route must drain ONCE, drained {len(drains)}"
    assert np.isfinite(out).any()


def test_route_keeps_streaming_when_cube_exceeds_budget() -> None:
    import astrostack.fits_stack as fs

    frames = _outlier_stream()
    shape = frames[0].shape
    saved = fs.SIGMA_CLIP_BUFFER_MAX_BYTES
    fs.SIGMA_CLIP_BUFFER_MAX_BYTES = 1024  # 1 KiB: nothing fits
    try:
        combiner = fs._make_tile_combiner(
            backend=CpuBackend(), method="sigma-clip",
            sigma_low=3.0, sigma_high=3.0, sigma_iterations=3,
            frame_weights=None, record_rejection=False,
            telemetry_path=None,
        )
        drains = []

        def counted():
            drains.append(1)
            return iter(frames)

        out = combiner.run(counted, shape=shape, frame_count=len(frames))
    finally:
        fs.SIGMA_CLIP_BUFFER_MAX_BYTES = saved
    assert combiner.last_route == "streaming", (
        "above the gate the historical streaming path must stay")
    # streaming sigma-clip drains once per pass (sigma_iterations + 1)
    assert len(drains) == 4, drains
    # and the two routes agree bit-exactly (the drain count is the ONLY
    # contract difference)
    ref = _SigmaClipRejectionTileCombiner(
        sigma_low=3.0, sigma_high=3.0, iterations=3,
    ).run(lambda: iter(frames), shape=shape, frame_count=len(frames))
    assert np.array_equal(out, ref, equal_nan=True)
