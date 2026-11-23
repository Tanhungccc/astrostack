"""Card 128 — the sigma-clip buffered combiner rides the backend's
moments (one implementation), with a named device->CPU fallback.

The oracle below is the pre-card host mirror's arithmetic, copied into
the test on purpose: the delegation must be bit-identical to it (the
parity anchor is a test fixture, not another production implementation).

All pins are CPU-runnable (S23): the device route is exercised through
the same backend API via a stub, and the CpuBackend path is the
reference.
"""
from __future__ import annotations

import numpy as np

from astrostack.backends import BackendError, CpuBackend
from astrostack.fits_stack import (
    _SigmaClipRejectionTileCombiner,
    _SIGMA_FALLBACK_NOTICES,
)


def _oracle(frames: np.ndarray, *, sigma_low: float, sigma_high: float,
            iterations: int):
    """The pre-card host mirror arithmetic (fits_stack, card 87 state)."""
    frame_count = frames.shape[0]
    shape = frames.shape[1:]
    total = np.zeros(shape, dtype=np.float64)
    square_total = np.zeros(shape, dtype=np.float64)
    count = np.zeros(shape, dtype=np.uint32)
    values64 = np.empty(shape, dtype=np.float64)
    mask = np.zeros((frame_count, *shape), dtype=bool)
    center = spread = None
    for _iteration in range(iterations + 1):
        total[...] = 0.0
        square_total[...] = 0.0
        count[...] = 0
        can_clip = lower = upper = None
        if center is not None and spread is not None:
            can_clip = np.isfinite(center) & np.isfinite(spread)
            lower = center - sigma_low * spread
            upper = center + sigma_high * spread
        for index in range(frame_count):
            frame = frames[index]
            valid = np.isfinite(frame)
            if can_clip is not None:
                mask[index] |= valid & can_clip & ((frame < lower) | (frame > upper))
                valid = valid & (~can_clip | ((frame >= lower) & (frame <= upper)))
            np.copyto(values64, frame)
            np.add(total, values64, out=total, where=valid)
            np.multiply(values64, values64, out=values64)
            np.add(square_total, values64, out=square_total, where=valid)
            np.add(count, valid, out=count, casting="unsafe")
        ok = count > 0
        safe_count = np.where(ok, count, 1)
        mean = np.full(shape, np.nan, dtype=np.float64)
        np.divide(total, safe_count, out=mean, where=ok)
        variance = np.full(shape, np.nan, dtype=np.float64)
        np.divide(square_total, safe_count, out=variance, where=ok)
        variance -= mean * mean
        np.maximum(variance, 0, out=variance, where=ok)
        spread = np.sqrt(variance)
        enough = count >= 3
        mean[~enough] = np.nan
        spread[~enough] = np.nan
        center = mean.astype(np.float32)
        spread = spread.astype(np.float32)
    return center, mask


def _cubes():
    rng = np.random.default_rng(20261123)
    base = rng.normal(1200.0, 30.0, size=(15, 24, 20)).astype(np.float32)
    with_outliers = base.copy()
    with_outliers[2, 5, 5] = 9000.0     # clipped in pass 1
    with_outliers[4, 9, 9] = -4000.0    # clipped in pass 1
    with_nan = with_outliers.copy()
    with_nan[0, 3, 3] = np.nan
    with_nan[14, 1, 1] = np.nan
    few = base.copy()
    few[2:, 7, 7] = np.nan              # only 2 finite samples at (7,7)
    return {"outliers": with_outliers, "nan": with_nan, "few": few}


def _run_new(cube, *, backend=None, rejection_mask=None, iterations=2):
    combiner = _SigmaClipRejectionTileCombiner(
        sigma_low=2.5, sigma_high=2.5, iterations=iterations, backend=backend)
    return combiner.run(
        lambda: iter(cube), shape=cube.shape[1:], frame_count=cube.shape[0],
        rejection_mask=rejection_mask)


def test_delegation_is_bit_identical_to_the_old_mirror():
    for name, cube in _cubes().items():
        expect, expect_mask = _oracle(
            cube, sigma_low=2.5, sigma_high=2.5, iterations=2)
        got = _run_new(cube)
        assert np.array_equal(np.isnan(got), np.isnan(expect)), name
        fin = ~np.isnan(got) & ~np.isnan(expect)
        assert np.array_equal(got[fin], expect[fin]), name


def test_rejection_mask_contract_is_kept():
    cube = _cubes()["outliers"]
    _, expect_mask = _oracle(cube, sigma_low=2.5, sigma_high=2.5, iterations=2)
    mask = np.zeros_like(expect_mask)
    _run_new(cube, rejection_mask=mask)
    assert np.array_equal(mask, expect_mask)
    assert mask.any(), "the fixture must clip something"


def test_bounds_hoist_is_bit_identical():
    """The card 128 hoist (precomputed bounds) changes no value."""
    from astrostack.backends import CpuBackend

    cube = _cubes()["nan"]
    backend = CpuBackend()
    shape = cube.shape[1:]
    acc_a = backend.create_moment_accumulator(shape)
    acc_b = backend.create_moment_accumulator(shape)
    center = spread = None
    for _pass in range(3):
        for frame in cube:
            backend.add_moment_frame(
                acc_a, frame, center=center, spread=spread,
                sigma_low=2.5, sigma_high=2.5)
            can_clip = lower = upper = None
            if center is not None and spread is not None:
                can_clip = np.isfinite(center) & np.isfinite(spread)
                lower = center - 2.5 * spread
                upper = center + 2.5 * spread
            backend.add_moment_frame(
                acc_b, frame, center=center, spread=spread,
                sigma_low=2.5, sigma_high=2.5,
                can_clip=can_clip, lower=lower, upper=upper)
        center, spread = backend.finish_moments(acc_a)
    got_a = center
    got_b = backend.finish_moments(acc_b)[0]
    assert np.array_equal(np.isnan(got_a), np.isnan(got_b))
    fin = ~np.isnan(got_a)
    assert np.array_equal(got_a[fin], got_b[fin])


class _ExplodingBackend(CpuBackend):
    """A backend whose device accumulate fails after the first pass."""

    def __init__(self):
        self.calls = 0

    def add_moment_frame(self, accumulator, frame, **kwargs):
        self.calls += 1
        if self.calls > 2:
            raise BackendError("forced device failure")
        return super().add_moment_frame(accumulator, frame, **kwargs)


def test_device_failure_falls_back_named_loud_and_correct():
    cube = _cubes()["outliers"]
    expect, _ = _oracle(cube, sigma_low=2.5, sigma_high=2.5, iterations=2)
    combiner = _SigmaClipRejectionTileCombiner(
        sigma_low=2.5, sigma_high=2.5, iterations=2,
        backend=_ExplodingBackend())
    _SIGMA_FALLBACK_NOTICES.clear()
    got = combiner.run(
        lambda: iter(cube), shape=cube.shape[1:], frame_count=cube.shape[0])
    # named: the reason is recorded
    assert any("forced device failure" in key for key in _SIGMA_FALLBACK_NOTICES)
    # correct: the CPU re-run is bit-identical to the oracle
    assert np.array_equal(np.isnan(got), np.isnan(expect))
    fin = ~np.isnan(got) & ~np.isnan(expect)
    assert np.array_equal(got[fin], expect[fin])
    # latched: the combiner switched to the CPU backend for good
    assert isinstance(combiner._backend, CpuBackend)
    assert not isinstance(combiner._backend, _ExplodingBackend)


def test_non_backend_errors_are_not_swallowed():
    cube = _cubes()["outliers"]

    class _BrokenBackend(CpuBackend):
        def add_moment_frame(self, accumulator, frame, **kwargs):
            raise ValueError("a real bug must surface")

    combiner = _SigmaClipRejectionTileCombiner(
        sigma_low=2.5, sigma_high=2.5, iterations=1,
        backend=_BrokenBackend())
    try:
        combiner.run(lambda: iter(cube), shape=cube.shape[1:],
                     frame_count=cube.shape[0])
    except ValueError as exc:
        assert "real bug" in str(exc)
    else:
        raise AssertionError("ValueError was swallowed")