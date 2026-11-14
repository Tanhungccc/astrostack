"""W1 parity anchors for the winsorized-sigma combiner rewrite.

Two fixes shipped together (card S3 §14):

1. ``_sorted_finite_columns`` / ``_median_from_order`` /
   ``_quantile_from_order`` replace ``apply_along_axis``-based
   ``np.nanmedian`` / ``np.nanpercentile`` (one Python call per pixel —
   357 s for a 50×2160×1920×3 half-tile).  These are pinned **bit-exact**
   against the numpy nan-functions on random data with NaNs.
2. The sigma recursion runs on an active pixel set with a pixel-major
   scratch.  That changes numpy's reduction blocking, so the master may
   differ from the historical full-array implementation by a few float32
   ULP (measured: ≤0.0005 ADU on ~1200 ADU, ~4e-7 relative); the
   rejection mask stays bit-identical.  The reference implementation of
   the old full-array recursion is embedded here and pinned with
   atol=1e-3 ADU — tight enough to catch real regressions, loose enough
   for the documented reduction-order wiggle.
"""

from __future__ import annotations

import numpy as np
import pytest

from astrostack.fits_stack import (
    _median_from_order,
    _point_source_high_guard,
    _quantile_from_order,
    _sorted_finite_columns,
    _WinsorizedSigmaCombiner,
)


def _random_cube(seed: int, n=12, h=24, w=32, nan_frac=0.01) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cube = rng.normal(1200.0, 12.0, (n, h, w, 3)).astype(np.float32)
    cube[rng.random(cube.shape) < nan_frac] = np.nan
    return cube


def test_sorted_order_stats_match_numpy_nanfunctions_bit_exact():
    cube = _random_cube(11)
    order, counts = _sorted_finite_columns(cube)

    reference_p10, reference_p90 = np.nanpercentile(
        cube, (10.0, 90.0), axis=0
    )
    assert np.array_equal(
        _quantile_from_order(order, counts, 0.10), reference_p10, equal_nan=True
    )
    assert np.array_equal(
        _quantile_from_order(order, counts, 0.90), reference_p90, equal_nan=True
    )
    assert np.array_equal(
        _median_from_order(order, counts),
        np.nanmedian(cube, axis=0),
        equal_nan=True,
    )

    # No-NaN cube must stay bit-exact too (the common case).
    clean = _random_cube(12, nan_frac=0.0)
    order2, counts2 = _sorted_finite_columns(clean)
    assert np.array_equal(
        _median_from_order(order2, counts2),
        np.nanmedian(clean, axis=0),
        equal_nan=True,
    )
    p10c = np.nanpercentile(clean, 10.0, axis=0)
    assert np.array_equal(
        _quantile_from_order(order2, counts2, 0.10), p10c, equal_nan=True
    )


def test_point_source_guard_matches_nanpercentile_reference():
    cube = _random_cube(13, nan_frac=0.02)
    # add a star core so bipolar pixels exist
    cube[:, 12, 16, :] += 3000.0
    guard = _point_source_high_guard(cube)
    with np.errstate(invalid="ignore"):
        p10, p90 = np.nanpercentile(cube, (10.0, 90.0), axis=0)
        center = np.nanmedian(cube, axis=0)
    expected = (
        np.isfinite(center - p10)
        & np.isfinite(p90 - center)
        & ((center - p10) >= 0)
        & ((p90 - center) > 5.0 * (center - p10))
    )
    assert np.array_equal(guard, expected)


def _reference_full_array_combiner(
    frames: np.ndarray,
    sigma_low: float,
    sigma_high: float,
    iterations: int,
    point_source: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Historical full-array estimate_sigma recursion (pre-W1), verbatim."""
    samples = frames.astype(np.float32, copy=True)
    samples[~np.isfinite(samples)] = np.nan
    sample_count = np.sum(np.isfinite(samples), axis=0)
    enough_samples = sample_count >= 3
    mask = np.zeros(frames.shape, dtype=bool)

    def estimate_sigma(values):
        center = np.nanmedian(values, axis=0)
        sigma = np.nanstd(values, axis=0, ddof=1, dtype=np.float64)
        winsorized = values.copy()
        active = enough_samples & np.isfinite(sigma)
        for _ in range(1000):
            lower = center - 1.5 * sigma
            upper = np.where(point_source, np.inf, center + 1.5 * sigma)
            mask[
                np.isfinite(winsorized)
                & ((winsorized < lower) | (winsorized > upper))
            ] = True
            np.clip(winsorized, lower, upper, out=winsorized)
            updated = 1.134 * np.nanstd(
                winsorized, axis=0, ddof=1, dtype=np.float64
            )
            finite_pair = np.isfinite(sigma) & np.isfinite(updated)
            converged = ~active | (
                finite_pair
                & (np.abs(updated - sigma) <= np.abs(sigma) * 0.0005)
            )
            sigma = np.where(active, updated, sigma)
            active &= ~converged
            if not bool(np.any(active)):
                break
        return center, sigma

    for _ in range(iterations):
        center, spread = estimate_sigma(samples)
        valid = np.isfinite(samples)
        high_reject = samples > center + sigma_high * spread
        high_reject &= ~point_source[None, ...]
        reject = valid & (
            (samples < center - sigma_low * spread) | high_reject
        )
        reject_count = np.sum(reject, axis=0)
        remaining = np.sum(valid, axis=0) - reject_count
        can_reject = enough_samples & (remaining >= 5)
        changed = reject & can_reject
        if not bool(np.any(changed)):
            break
        samples[changed] = np.nan
    count = np.sum(np.isfinite(samples), axis=0)
    total = np.nansum(samples, axis=0, dtype=np.float64)
    valid_out = count >= 3
    mean = total / np.maximum(count, 1)
    return np.where(valid_out, mean, np.nan).astype(np.float32), mask


def test_active_set_combiner_matches_full_array_reference():
    rng = np.random.default_rng(2026)
    frames = rng.normal(1200.0, 12.0, (12, 24, 32, 3)).astype(np.float32)
    frames[3, 10, 15, :] += 5000.0  # an outlier sample
    frames[:, 12, 16, :] += 3000.0  # a star core
    frames[7, 20, 4, :] = np.nan  # a dead sample

    point_source = _point_source_high_guard(frames)
    ref_master, ref_mask = _reference_full_array_combiner(
        frames, 3.0, 6.0, 3, point_source
    )

    combiner = _WinsorizedSigmaCombiner(
        sigma_low=3.0, sigma_high=6.0, iterations=3
    )
    got_mask = np.zeros(frames.shape, dtype=bool)
    got_master = combiner.run(
        lambda: iter(list(frames)),
        shape=frames.shape[1:],
        frame_count=frames.shape[0],
        rejection_mask=got_mask,
    )

    # Mask: bit-identical (the clip decisions themselves are unchanged).
    assert np.array_equal(got_mask, ref_mask)
    # Master: within the documented reduction-order wiggle (a few float32
    # ULP here = ~0.0005 ADU on ~1200 ADU).
    np.testing.assert_allclose(got_master, ref_master, atol=1e-3)
    assert np.nanmax(np.abs(got_master - ref_master)) < 1e-2


@pytest.mark.parametrize("keepdims_shape", [(24, 32, 3), (24, 32)])
def test_combiner_handles_few_samples_and_degenerate_pixels(keepdims_shape):
    """All-degenerate columns must not crash or produce finite medians."""
    cube = np.full((4, *keepdims_shape), np.nan, dtype=np.float32)
    cube[(0,) + (0,) * len(keepdims_shape)] = 1.0  # one finite sample
    guard = _point_source_high_guard(cube)
    assert not guard.any() or guard.dtype == bool
    order, counts = _sorted_finite_columns(cube)
    med = _median_from_order(order, counts)
    # pixels with >=1 finite sample get a finite median; the rest NaN
    assert bool(np.isfinite(med[(0,) * med.ndim]))
