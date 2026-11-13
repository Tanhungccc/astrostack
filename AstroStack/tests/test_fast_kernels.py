"""Tests for the Numba CPU kernels (fast_kernels) and statistics wrappers.

Functional tests assert parity with scipy/numpy references; the benchmark
tests print timings without asserting on wall-clock (they are for
collection, not gating).  Set ASTROSTACK_BENCH_SKIP=1 to skip the
benchmark section (keeps CI runs short).
"""

import os
import time

import numpy as np
import pytest
from scipy.ndimage import median_filter as scipy_median

from astrostack.algorithms.fast_kernels import (
    fast_median_filter,
    fast_atrous_decompose,
    fused_rejection_stats,
    fast_psf_fit,
    recommend_threads,
    fast_mad_1d,
    fast_ikss_lite_1d,
)
from astrostack.algorithms.statistics import (
    Statistics,
    fast_mad,
    fast_ikss_lite,
)
from astrostack.wavelets import atrous_decompose as wavelets_atrous


def _synthetic_frame(shape, seed=7, dtype=np.uint16, add_stars=True):
    """Astro-like frame: gradient + vignette + stars + Poisson-ish noise."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    base = 120.0 + 0.02 * xx + 0.01 * yy
    base += 200.0 * np.exp(-((xx - 0.3 * w) ** 2 + (yy - 0.3 * h) ** 2) / (2 * 80.0 ** 2))
    if add_stars:
        for _ in range(60):
            cx = rng.uniform(0, w)
            cy = rng.uniform(0, h)
            amp = rng.uniform(200, 3000)
            sig = rng.uniform(1.2, 4.0)
            base += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig ** 2))
    base += rng.normal(0, 8, shape)
    if dtype == np.uint16:
        return np.clip(base, 0, 65535).astype(np.uint16)
    return base.astype(np.float32)


# ----------------------------------------------------------------------
# Median filter parity vs scipy
# ----------------------------------------------------------------------


class TestMedianFilterParity:
    @pytest.mark.parametrize("size", [1, 3, 5, 15, 51, 2, 4, 16])
    def test_uint16_exact_parity(self, size):
        img = _synthetic_frame((96, 112), seed=11)
        ref = scipy_median(img, size=size, mode="reflect")
        out = fast_median_filter(img, size)
        assert out.dtype == img.dtype
        max_diff = int(np.max(np.abs(out.astype(np.int32) - ref.astype(np.int32))))
        assert max_diff == 0, f"size={size} max_diff={max_diff}"

    @pytest.mark.parametrize("size", [3, 15, 51, 4, 16])
    def test_float32_parity_within_1_adu(self, size):
        img = _synthetic_frame((96, 112), seed=13, dtype=np.float32)
        ref = scipy_median(img, size=size, mode="reflect")
        out = fast_median_filter(img, size)
        assert out.dtype == np.float32
        max_diff = float(np.max(np.abs(out - ref)))
        assert max_diff <= 1.0, f"size={size} max_diff={max_diff}"

    def test_float64_input_supported(self):
        img = _synthetic_frame((64, 64), seed=17, dtype=np.float64)
        ref = scipy_median(img, size=15, mode="reflect")
        out = fast_median_filter(img, 15)
        assert np.max(np.abs(out - ref)) <= 1.0

    def test_size_51_large_frame(self):
        img = _synthetic_frame((512, 512), seed=19)
        ref = scipy_median(img, size=51, mode="reflect")
        out = fast_median_filter(img, 51)
        assert int(np.max(np.abs(out.astype(np.int32) - ref.astype(np.int32)))) == 0

    def test_nan_handling_finite_window_median(self):
        img = _synthetic_frame((64, 64), seed=23, dtype=np.float32)
        img[10:20, 10:20] = np.nan
        out = fast_median_filter(img, 15)
        region = out[10:20, 10:20]
        assert np.isfinite(region).all()
        # deep inside an all-NaN block (>= r from any finite pixel) every
        # window is all-NaN -> NaN
        img[24:40, 24:40] = np.nan
        out2 = fast_median_filter(img, 15)
        assert np.isnan(out2[31:33, 31:33]).all()
        # mixed window (partially finite) still yields a finite median
        assert np.isfinite(out2[22, 30])

    def test_invalid_inputs(self):
        with pytest.raises(ValueError):
            fast_median_filter(np.zeros((4, 4), dtype=np.uint16), 0)
        with pytest.raises(ValueError):
            fast_median_filter(np.zeros(8, dtype=np.uint16), 3)
        with pytest.raises(ValueError):
            fast_median_filter(np.zeros((4, 4), dtype=np.uint16), 3, mode="nearest")


# ----------------------------------------------------------------------
# A-trous parity
# ----------------------------------------------------------------------


class TestAtrousParity:
    def test_reconstruct_exact(self):
        img = _synthetic_frame((80, 96), seed=31, dtype=np.float32)
        layers, resid = fast_atrous_decompose(img, 5)
        recon = sum(layers) + resid
        np.testing.assert_allclose(recon, img, rtol=1e-4, atol=1e-2)

    def test_matches_existing_implementation(self):
        img = _synthetic_frame((80, 96), seed=37, dtype=np.float32)
        layers, resid = fast_atrous_decompose(img, 4)
        ref_layers, ref_resid = wavelets_atrous(img, 4)
        assert len(layers) == len(ref_layers)
        for a, b in zip(layers, ref_layers):
            np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(resid, ref_resid, rtol=1e-3, atol=1e-3)

    def test_matches_on_star_field(self):
        img = _synthetic_frame((192, 160), seed=41, dtype=np.float32)
        layers, resid = fast_atrous_decompose(img, 6)
        ref_layers, ref_resid = wavelets_atrous(img, 6)
        for a, b in zip(layers, ref_layers):
            np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(resid, ref_resid, rtol=1e-3, atol=1e-3)

    def test_too_small_raises(self):
        with pytest.raises(ValueError):
            fast_atrous_decompose(np.zeros((8, 8), dtype=np.float32), 3)

    def test_invalid_scales(self):
        with pytest.raises(ValueError):
            fast_atrous_decompose(np.zeros((64, 64), dtype=np.float32), 0)
        with pytest.raises(ValueError):
            fast_atrous_decompose(np.zeros((64,), dtype=np.float32), 2)


# ----------------------------------------------------------------------
# Fused rejection stats parity vs the opt_wmean numpy arithmetic
# ----------------------------------------------------------------------


def _ref_opt_wmean(stack, kappa, gain, bias, rn):
    n = stack.shape[0]
    flat = stack.reshape(n, -1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(flat, axis=0)
        scale = 1.4826 * np.nanmedian(np.abs(flat - med), axis=0)
    finite = np.isfinite(flat)
    work = np.where(finite, flat, np.nan)
    clipped = np.clip(work, med - kappa * scale, med + kappa * scale)
    rej = (finite & ((work < med - kappa * scale) | (work > med + kappa * scale))).sum(0)
    level = np.nanmedian(clipped, axis=0)
    raw_var = rn**2 + gain * np.maximum(level + bias, 0.0)
    floor = max(rn**2, gain * 1e-6)
    var = np.maximum(raw_var, floor)
    w = np.broadcast_to((1.0 / var)[None, :], clipped.shape)
    total = np.sum(clipped * w, axis=0, dtype=np.float64, where=finite)
    wsum = np.sum(w, axis=0, dtype=np.float64, where=finite)
    combined = np.divide(
        total, wsum,
        out=np.full(flat.shape[1], np.nan, dtype=np.float64),
        where=(finite.sum(0) > 0),
    )
    shape = stack.shape[1:]
    return (
        med.reshape(shape),
        scale.reshape(shape),
        rej.reshape(shape),
        combined.reshape(shape),
    )


class TestFusedRejectionStats:
    def test_matches_numpy_reference(self):
        rng = np.random.default_rng(43)
        for n in (7, 12, 30):
            stack = rng.normal(100, 10, size=(n, 32, 40)).astype(np.float32)
            stack[rng.random(stack.shape) < 0.05] = np.nan
            stack[0, 2, 3] = 4000.0
            stack[1, 2, 3] = -3000.0
            for kappa, gain, bias, rn in (
                (4.0, 1.0, 0.0, 0.0),
                (2.5, 2.0, 50.0, 5.0),
            ):
                st = fused_rejection_stats(
                    stack, kappa=kappa, gain=gain, bias=bias, read_noise=rn
                )
                rm, rs, rr, rw = _ref_opt_wmean(stack, kappa, gain, bias, rn)
                np.testing.assert_allclose(st.median, rm, atol=1e-4, rtol=1e-5)
                np.testing.assert_allclose(st.scale, rs, atol=1e-4, rtol=1e-5)
                np.testing.assert_array_equal(st.rejected_count, rr)
                np.testing.assert_allclose(st.weighted_mean, rw, atol=1e-4, rtol=1e-5)

    def test_all_nan_pixel_returns_nan(self):
        stack = np.ones((5, 8, 8), dtype=np.float32) * np.nan
        st = fused_rejection_stats(stack)
        assert np.isnan(st.median).all()
        assert np.isnan(st.weighted_mean).all()
        assert (st.rejected_count == 0).all()

    def test_constant_stack_uniform_weights(self):
        stack = np.full((6, 4, 4), 250.0, dtype=np.float32)
        stack[1, 0, 0] = np.nan
        st = fused_rejection_stats(stack, kappa=4.0, gain=0.0, read_noise=0.0)
        np.testing.assert_allclose(st.weighted_mean, 250.0, atol=1e-5)
        np.testing.assert_allclose(st.median, 250.0, atol=1e-5)

    def test_invalid_inputs(self):
        with pytest.raises(ValueError):
            fused_rejection_stats(np.zeros((4, 4), dtype=np.float32))
        with pytest.raises(ValueError):
            fused_rejection_stats(np.zeros((0, 4, 4), dtype=np.float32))


# ----------------------------------------------------------------------
# Statistics wrappers parity
# ----------------------------------------------------------------------


class TestStatisticsNumbaWrappers:
    def test_fast_mad_matches_numpy(self):
        rng = np.random.default_rng(53)
        data = rng.normal(100, 12, 4000).astype(np.float32)
        data[::101] = 5000.0
        np.testing.assert_allclose(
            fast_mad(data), Statistics(use_numba=False).compute_mad(data),
            rtol=1e-4, atol=1e-4,
        )
        med = float(np.median(data))
        np.testing.assert_allclose(
            fast_mad(data, med), Statistics(use_numba=False).compute_mad(data, med),
            rtol=1e-4, atol=1e-4,
        )
        assert fast_mad_1d(np.array([5.0, 5, 5, 5])) == pytest.approx(0.0, abs=1e-6)

    def test_fast_ikss_lite_matches_numpy(self):
        rng = np.random.default_rng(59)
        data = np.concatenate([
            rng.normal(100, 10, 3000),
            np.array([2000.0, -1500.0, 3500.0]),
        ]).astype(np.float32)
        loc, scale, n = fast_ikss_lite(data)
        loc0, scale0, n0 = Statistics(use_numba=False).compute_ikss_lite(data)
        assert (loc, scale) == pytest.approx((loc0, scale0), rel=1e-3, abs=1e-3)
        assert n == n0
        assert n < len(data)

    def test_statistics_use_numba_flag(self):
        st = Statistics(use_native=True, use_numba=True)
        data = np.random.default_rng(61).normal(100, 8, 2000).astype(np.float32)
        np.testing.assert_allclose(
            st.compute_mad(data), Statistics(use_numba=False).compute_mad(data),
            rtol=1e-4, atol=1e-4,
        )
        np.testing.assert_allclose(
            st.compute_ikss_lite(data)[:2],
            Statistics(use_numba=False).compute_ikss_lite(data)[:2],
            rtol=1e-3, atol=1e-3,
        )


# ----------------------------------------------------------------------
# PSF fit
# ----------------------------------------------------------------------


def _moffat_field(shape, params, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    A, x0, y0, alpha, beta, bg = params
    r2 = (xx - x0) ** 2 + (yy - y0) ** 2
    m = bg + A / (1.0 + r2 / (alpha * alpha)) ** beta
    return m.astype(np.float32)


class TestPsfFit:
    def test_recovers_noiseless_moffat(self):
        true = (1200.0, 20.7, 19.3, 6.0, 2.5, 100.0)
        patch = _moffat_field((41, 41), true)
        p = fast_psf_fit(patch[None])[0]
        np.testing.assert_allclose(p, np.array(true), rtol=5e-2, atol=0.5)

    def test_recovers_noisy_moffat(self):
        rng = np.random.default_rng(71)
        true = (900.0, 15.2, 16.8, 4.5, 3.0, 80.0)
        patch = _moffat_field((33, 33), true) + rng.normal(0, 5, (33, 33))
        p = fast_psf_fit(patch[None], iterations=20)[0]
        assert abs(p[0] - true[0]) / true[0] < 0.1
        assert abs(p[1] - true[1]) < 1.0
        assert abs(p[2] - true[2]) < 1.0
        assert abs(p[3] - true[3]) / true[3] < 0.2
        assert abs(p[4] - true[4]) / true[4] < 0.2
        assert abs(p[5] - true[5]) < 5.0

    def test_returns_6_params_per_patch(self):
        patches = np.zeros((4, 21, 21), dtype=np.float32)
        out = fast_psf_fit(patches)
        assert out.shape == (4, 6)


# ----------------------------------------------------------------------
# Thread recommendation
# ----------------------------------------------------------------------


class TestRecommendThreads:
    def test_sane_value(self):
        n = recommend_threads()
        assert isinstance(n, int)
        assert n >= 1
        assert n <= os.cpu_count() or n <= 128


# ----------------------------------------------------------------------
# Benchmarks (print-only, no timing asserts)
# ----------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("ASTROSTACK_BENCH_SKIP") == "1",
    reason="benchmarks disabled via ASTROSTACK_BENCH_SKIP=1",
)
class TestBenchmarks:
    def _timeit(self, fn, repeat=3):
        best = float("inf")
        for _ in range(repeat):
            t0 = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - t0)
        return best

    def test_bench_median_51(self):
        n = 1024
        img = _synthetic_frame((n, n), seed=83)
        fast_median_filter(img, 5)  # warm the JIT cache
        t_fast = self._timeit(lambda: fast_median_filter(img, 51))
        t_scipy = self._timeit(lambda: scipy_median(img, size=51, mode="reflect"))
        print(
            f"\n[BENCH] median uint16 {n}x{n} size=51: "
            f"numba={t_fast:.3f}s  scipy={t_scipy:.3f}s  "
            f"speedup={t_scipy / t_fast:.1f}x"
        )

    def test_bench_atrous(self):
        n = 1024
        img = _synthetic_frame((n, n), seed=89, dtype=np.float32)
        fast_atrous_decompose(img, 3)  # warm
        t_fast = self._timeit(lambda: fast_atrous_decompose(img, 5))
        t_ref = self._timeit(lambda: wavelets_atrous(img, 5))
        print(
            f"\n[BENCH] atrous 5 scales {n}x{n}: "
            f"numba={t_fast:.3f}s  existing={t_ref:.3f}s  "
            f"speedup={t_ref / t_fast:.1f}x"
        )

    def test_bench_rejection_stats(self):
        n = 1024
        stack = np.random.default_rng(97).normal(100, 10, size=(30, n, n)).astype(np.float32)
        fused_rejection_stats(stack)  # warm
        t_fast = self._timeit(lambda: fused_rejection_stats(stack))
        t_ref = self._timeit(lambda: _ref_opt_wmean(stack, 4.0, 1.0, 0.0, 0.0))
        print(
            f"\n[BENCH] fused rejection stats 30x{n}x{n}: "
            f"numba={t_fast:.3f}s  numpy-ref={t_ref:.3f}s  "
            f"speedup={t_ref / t_fast:.1f}x"
        )


class TestFastNanmedianAxis0:
    """S18: heuristic (K<=16, float32) must be bit-identical and gated."""

    @staticmethod
    def _reference(stack):
        finite = np.isfinite(stack)
        work = np.where(finite, stack, np.inf).astype(np.float32, copy=False)
        work.sort(axis=0)
        counts = finite.sum(axis=0)
        idx_lo = np.maximum((counts - 1) // 2, 0)[None].astype(np.intp)
        idx_hi = (counts // 2)[None].astype(np.intp)
        lo = np.take_along_axis(work, idx_lo, axis=0)[0]
        hi = np.take_along_axis(work, idx_hi, axis=0)[0]
        out = 0.5 * (lo + hi)
        return np.where(counts > 0, out, np.nan).astype(np.float32)

    @pytest.mark.parametrize("k", [1, 2, 3, 4, 8, 15, 16])
    def test_bit_identical_for_cosmetic_ks(self, k):
        from astrostack.algorithms.fast_kernels import (
            _NUMBA_AVAILABLE,
            fast_nanmedian_axis0,
        )

        if not _NUMBA_AVAILABLE:
            pytest.skip("numba unavailable")
        rng = np.random.default_rng(41)
        stack = rng.normal(1000.0, 50.0, size=(k, 64, 48)).astype(np.float32)
        # inject NaNs (including all-NaN pixels) to exercise the nan path
        mask = rng.random(stack.shape) < 0.15
        stack[mask] = np.nan
        stack[:, 3, 5] = np.nan  # all-NaN pixel
        got = fast_nanmedian_axis0(stack)
        assert got is not None
        ref = self._reference(stack)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[finite], ref[finite])

    def test_gate_rejects_k_above_16(self):
        from astrostack.algorithms.fast_kernels import (
            _NUMBA_AVAILABLE,
            fast_nanmedian_axis0,
        )

        if not _NUMBA_AVAILABLE:
            pytest.skip("numba unavailable")
        stack = np.ones((17, 8, 8), dtype=np.float32)
        assert fast_nanmedian_axis0(stack) is None

    def test_cosmetic_neighbor_counts_are_fast_path(self):
        """Cosmetic builds K=4 (cross) and K=8 (same-colour) stacks."""
        from astrostack.algorithms.fast_kernels import (
            _NUMBA_AVAILABLE,
            fast_nanmedian_axis0,
        )

        if not _NUMBA_AVAILABLE:
            pytest.skip("numba unavailable")
        for k in (4, 8):
            stack = np.random.default_rng(k).normal(
                500.0, 10.0, (k, 32, 32)
            ).astype(np.float32)
            assert fast_nanmedian_axis0(stack) is not None
