"""Cost model golden tests (card 33 §9): exact fits, bucket boundaries,
predict monotonicity.

Every expected value is hand-derived from the model definition
(``t(n) = max(t0, m*n)`` linear, ``t0 + m*n + k*n^2`` quadratic) — synthetic
inputs, no hardware, no I/O.
"""

from __future__ import annotations

import pytest

from astrostack.perf.cost_model import (
    SIZE_CLASS_MAX,
    SIZE_CLASS_MIN,
    fit_best,
    fit_linear,
    fit_quadratic,
    predict,
    predict_quad,
    size_class,
)


class TestSizeClass:
    def test_exact_power_of_two_maps_to_itself(self):
        assert size_class(SIZE_CLASS_MIN) == SIZE_CLASS_MIN
        assert size_class(2**20) == 2**20
        assert size_class(SIZE_CLASS_MAX) == SIZE_CLASS_MAX

    def test_low_clamp(self):
        assert size_class(0) == SIZE_CLASS_MIN
        assert size_class(1) == SIZE_CLASS_MIN
        assert size_class(512 * 512 - 1) == SIZE_CLASS_MIN

    def test_high_clamp(self):
        assert size_class(2**24 + 1) == SIZE_CLASS_MAX
        assert size_class(100 * 1000 * 1000) == SIZE_CLASS_MAX

    def test_ceil_rounds_up_to_next_power(self):
        assert size_class(SIZE_CLASS_MIN + 1) == 2**19
        assert size_class(3 * 512 * 512) == 2**20  # 786432 -> 2^20
        assert size_class(2048 * 2048) == 2**22

    def test_buckets_repeat_across_a_class(self):
        # Tiles of 1024 rows x widths 3800..4095 share one class (card §4.2).
        assert size_class(1024 * 3800) == size_class(1024 * 4095)


class TestFitLinear:
    def test_two_points_exact_slope_no_intercept(self):
        # t = 2e-9 * n exactly -> t0=0, m=2e-9.
        t0, m = fit_linear({262144: 2e-9 * 262144, 4194304: 2e-9 * 4194304})
        assert t0 == pytest.approx(0.0, abs=1e-15)
        assert m == pytest.approx(2e-9, rel=1e-9)

    def test_two_points_with_fixed_overhead(self):
        # t(n) = 0.001 + 1e-9 * n on two sizes.
        n1, n2 = 262144, 4194304
        t0, m = fit_linear({n1: 0.001 + 1e-9 * n1, n2: 0.001 + 1e-9 * n2})
        assert m == pytest.approx(1e-9, rel=1e-6)
        assert t0 == pytest.approx(0.001, rel=1e-6)

    def test_single_sample_predicts_itself(self):
        t0, m = fit_linear({262144: 0.5})
        assert (t0, m) == (0.0, 0.5 / 262144)
        assert predict(t0, m, 262144) == pytest.approx(0.5)

    def test_three_points_least_squares(self):
        # t(n) = 0.002 + 1.5e-9 * n at three microbench-like sizes.
        samples = {n: 0.002 + 1.5e-9 * n for n in (262144, 1048576, 4194304)}
        t0, m = fit_linear(samples)
        assert m == pytest.approx(1.5e-9, rel=1e-6)
        assert t0 == pytest.approx(0.002, rel=1e-6)

    def test_negative_slope_clamped_to_zero(self):
        t0, m = fit_linear({262144: 0.5, 4194304: 0.1})
        assert m == 0.0
        assert t0 == pytest.approx(0.3, rel=1e-6)  # mean of the timings

    def test_invalid_samples_raise(self):
        with pytest.raises(ValueError):
            fit_linear({})
        with pytest.raises(ValueError):
            fit_linear({0: 0.1})
        with pytest.raises(ValueError):
            fit_linear({262144: -1.0})
        with pytest.raises(ValueError):
            fit_linear({262144: float("nan")})


class TestFitQuadratic:
    def test_exact_three_point_interpolation(self):
        # t(n) = 1e-4 + 1e-9*n + 2e-19*n^2 at three sizes — all recovered.
        n1, n2, n3 = 262144, 1048576, 4194304

        def t(n):
            return 1e-4 + 1e-9 * n + 2e-19 * n * n

        t0, m, k = fit_quadratic({n1: t(n1), n2: t(n2), n3: t(n3)})
        assert k == pytest.approx(2e-19, rel=1e-6)
        assert m == pytest.approx(1e-9, rel=1e-6)
        assert t0 == pytest.approx(1e-4, rel=1e-6)

    def test_needs_three_distinct_sizes(self):
        with pytest.raises(ValueError):
            fit_quadratic({262144: 0.1, 4194304: 0.2})
        with pytest.raises(ValueError):
            fit_quadratic({262144: 0.1})

    def test_predict_quad_at_sample_points(self):
        n = 1048576
        t0, m, k = 1e-4, 1e-9, 2e-19
        assert predict_quad(t0, m, k, n) == pytest.approx(t0 + m * n + k * n * n)


class TestFitBest:
    def test_linear_samples_stay_linear(self):
        samples = {n: 1e-9 * n for n in (262144, 1048576, 4194304)}
        t0, m, k = fit_best(samples)
        assert k == 0.0  # quadratic rejected: no better fit
        assert m == pytest.approx(1e-9, rel=1e-6)

    def test_superlinear_samples_prefer_quadratic(self):
        # Median-like op: strong n^2 component -> quadratic reserve wins.
        samples = {
            262144: 0.0006,
            1048576: 0.0021,
            4194304: 0.0129,  # ~6x the linear extrapolation of the first two
        }
        t0, m, k = fit_best(samples)
        assert k > 0.0

    def test_two_samples_always_linear(self):
        t0, m, k = fit_best({262144: 0.001, 4194304: 0.02})
        assert k == 0.0


class TestPredict:
    def test_floor_applies_for_small_n(self):
        assert predict(t0=0.001, m=1e-9, n=100) == pytest.approx(0.001)

    def test_monotonic_in_n(self):
        t0, m = 0.001, 1e-9
        sizes = [SIZE_CLASS_MIN // 2, SIZE_CLASS_MIN, 2**20, 2**22, SIZE_CLASS_MAX * 2]
        values = [predict(t0, m, n) for n in sizes]
        assert all(b >= a for a, b in zip(values, values[1:]))

    def test_predict_quad_monotonic_in_n(self):
        values = [predict_quad(1e-4, 1e-9, 2e-19, n) for n in (1, 2**20, 2**24)]
        assert all(b >= a for a, b in zip(values, values[1:]))
