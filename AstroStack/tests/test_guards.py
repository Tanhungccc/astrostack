"""Unit tests for astrostack.guards — the matrix-boundary checkpoint kit.

Pure in-memory: no file I/O, no GPU, no pipeline.  These tests pin the
degradation contracts (never-raise screening helpers, conservative counting
on hostile dtypes) so future refactors cannot silently turn a guarded
boundary into a crashing one.
"""
from __future__ import annotations

import logging

import numpy as np
import pytest

from astrostack.guards import (
    assert_no_nans,
    clamp_float32,
    nan_fraction,
    outlier_safe_weights,
    precheck_stack_method,
    reject_corrupt_frames,
)
from astrostack.errors import StackError


# ---------------------------------------------------------------------------
# nan_fraction
# ---------------------------------------------------------------------------

class TestNanFraction:
    def test_clean_array_is_zero(self):
        assert nan_fraction(np.ones((4, 4), np.float32)) == 0.0

    def test_empty_array_is_zero(self):
        assert nan_fraction(np.array([], dtype=np.float32)) == 0.0
        assert nan_fraction(np.zeros((0, 0))) == 0.0
        assert nan_fraction([]) == 0.0

    def test_all_nan_is_one(self):
        assert nan_fraction(np.full((3, 3), np.nan)) == 1.0

    def test_mixed_counts_fraction(self):
        a = np.array([1.0, np.nan, np.inf, -np.inf, 2.0])
        assert nan_fraction(a) == pytest.approx(3.0 / 5.0)

    def test_object_array_best_effort_cast(self):
        # Castable objects count as their value; uncastable ones are
        # conservatively counted as non-finite.
        a = np.array([1.0, 2.0, "not-a-number", None], dtype=object)
        assert nan_fraction(a) == pytest.approx(2.0 / 4.0)

    def test_object_array_all_castable_is_zero(self):
        a = np.array([1.0, 2.5, np.float32(3.0)], dtype=object)
        assert nan_fraction(a) == 0.0

    def test_object_array_nan_values_counted(self):
        a = np.array([float("nan"), 1.0], dtype=object)
        assert nan_fraction(a) == 0.5

    def test_string_array_conservatively_all_non_finite(self):
        a = np.array(["a", "b", "c"])
        assert nan_fraction(a) == 1.0

    def test_uninterpretable_input_returns_zero_not_raise(self):
        # Ragged nested lists cannot be asarray'd on numpy >= 1.24; the
        # helper must degrade to 0.0 instead of aborting the caller.
        assert nan_fraction([[1, 2], [3]]) == 0.0

    def test_int_arrays_have_no_non_finite(self):
        assert nan_fraction(np.arange(12).reshape(3, 4)) == 0.0


# ---------------------------------------------------------------------------
# assert_no_nans
# ---------------------------------------------------------------------------

class TestAssertNoNans:
    def test_clean_array_does_not_raise(self):
        assert_no_nans(np.ones((2, 2), np.float32))
        assert_no_nans(np.zeros(0))  # empty: nothing to poison

    def test_nan_raises_stack_error(self):
        with pytest.raises(StackError):
            assert_no_nans(np.array([1.0, np.nan]))

    def test_inf_raises_stack_error(self):
        with pytest.raises(StackError):
            assert_no_nans(np.array([1.0, np.inf]))

    def test_message_contains_where_and_counts(self):
        a = np.array([1.0, np.nan, np.inf, 2.0, np.nan])
        with pytest.raises(StackError) as ei:
            assert_no_nans(a, where="integration.acc")
        msg = str(ei.value)
        assert "integration.acc" in msg
        assert "3/5" in msg
        assert "60.00%" in msg

    def test_where_defaults_to_empty_string(self):
        with pytest.raises(StackError) as ei:
            assert_no_nans(np.array([np.nan]))
        assert "NaN/Inf poisoning at :" in str(ei.value)

    def test_object_array_with_garbage_raises(self):
        with pytest.raises(StackError):
            assert_no_nans(np.array(["junk"], dtype=object))


# ---------------------------------------------------------------------------
# clamp_float32
# ---------------------------------------------------------------------------

class TestClampFloat32:
    def test_output_dtype_is_float32(self):
        out = clamp_float32(np.array([1, 2, 3], dtype=np.int64))
        assert out.dtype == np.float32

    def test_lower_bound_applied(self):
        out = clamp_float32(np.array([-5.0, 0.5, 3.0]), lo=0.0)
        np.testing.assert_allclose(out, [0.0, 0.5, 3.0])

    def test_upper_bound_applied(self):
        out = clamp_float32(np.array([0.2, 0.9, 1.7]), lo=None, hi=1.0)
        np.testing.assert_allclose(out, [0.2, 0.9, 1.0])

    def test_default_has_no_upper_bound(self):
        out = clamp_float32(np.array([1e30], dtype=np.float64))
        assert out[0] == np.float32(1e30)

    def test_lo_none_skips_lower_bound(self):
        out = clamp_float32(np.array([-100.0]), lo=None)
        assert out[0] == -100.0

    def test_hi_none_is_default(self):
        out = clamp_float32(np.array([1e30]), lo=0.0, hi=None)
        assert out[0] == np.float32(1e30)

    def test_nan_passes_through_untouched(self):
        a = np.array([np.nan, -1.0, 5.0])
        out = clamp_float32(a, lo=0.0, hi=1.0)
        assert np.isnan(out[0])
        assert out[1] == 0.0 and out[2] == 1.0

    def test_input_not_modified(self):
        a = np.array([-5.0, 5.0])
        clamp_float32(a, lo=0.0, hi=1.0)
        np.testing.assert_allclose(a, [-5.0, 5.0])

    def test_float16_and_bool_inputs_accepted(self):
        assert clamp_float32(np.array([1.5], dtype=np.float16)).dtype == np.float32
        out = clamp_float32(np.array([True, False]), lo=0.0, hi=1.0)
        np.testing.assert_allclose(out, [1.0, 0.0])

    def test_float64_overflow_becomes_inf_then_clamps(self):
        out = clamp_float32(np.array([1e40]), lo=0.0, hi=1.0)
        assert out[0] == 1.0  # inf clamped into range

    def test_returns_new_array_object(self):
        a = np.array([0.5], dtype=np.float32)
        assert clamp_float32(a) is not a


# ---------------------------------------------------------------------------
# reject_corrupt_frames
# ---------------------------------------------------------------------------

class TestRejectCorruptFrames:
    @staticmethod
    def _noisy(n=1, h=64, w=64, seed=0, level=100.0, sigma=1.0):
        rng = np.random.default_rng(seed)
        return (level + rng.normal(0, sigma, (n, h, w))).astype(np.float32)

    def test_all_black_frame_detected(self):
        frames = np.zeros((3, 64, 64), dtype=np.float32)
        frames[0] = self._noisy(1, seed=1)[0]
        frames[2] = self._noisy(1, seed=2)[0]
        keep = reject_corrupt_frames(frames)
        assert keep.shape == (3,)
        assert keep.tolist() == [True, False, True]

    def test_all_black_stack_flags_everything(self):
        keep = reject_corrupt_frames(np.zeros((2, 32, 32), dtype=np.float32))
        assert keep.tolist() == [False, False]

    def test_legit_low_noise_frame_kept(self):
        # Real low-noise frames keep a nonzero sample variance/MAD; they
        # must NOT be mistaken for constant garbage.
        frames = self._noisy(4, sigma=0.01)
        keep = reject_corrupt_frames(frames)
        assert keep.all()

    def test_nan_infected_frame_above_threshold_detected(self):
        frames = self._noisy(2, seed=3)
        frame = frames[1]
        flat = frame.ravel()
        nan_idx = np.arange(0, flat.size, 10)  # 10% NaN > 5% budget
        flat[nan_idx] = np.nan
        frames[1] = frame
        keep = reject_corrupt_frames(frames, max_nan_frac=0.05)
        assert keep.tolist() == [True, False]

    def test_small_nan_fraction_below_threshold_kept(self):
        frames = self._noisy(1, seed=4)
        flat = frames[0].ravel()
        flat[::1000] = np.nan  # ~0.1% NaN
        keep = reject_corrupt_frames(frames, max_nan_frac=0.05)
        assert keep.tolist() == [True]

    def test_channels_first_stack_all_channels_required(self):
        # (N, C, H, W): a frame is corrupt only when EVERY channel plane is
        # corrupt — one healthy channel keeps the frame.
        good = self._noisy(1, h=32, w=32, seed=5)[0]
        stack = np.zeros((2, 3, 32, 32), dtype=np.float32)
        stack[0] = good[None, ...]
        stack[1] = good[None, ...]  # frame 1: black except channel 2
        stack[1, 2] = good
        keep = reject_corrupt_frames(stack)
        assert keep.tolist() == [True, True]

    def test_channels_first_stack_all_black_flagged(self):
        stack = np.zeros((2, 3, 32, 32), dtype=np.float32)
        stack[1] = 5.0  # constant but nonzero: still flat garbage
        keep = reject_corrupt_frames(stack)
        assert keep.tolist() == [False, False]

    def test_list_of_frames_behaves_like_stack(self):
        rng = np.random.default_rng(6)
        f1 = (100.0 + rng.normal(0, 1.0, (32, 32))).astype(np.float32)
        f2 = np.zeros((32, 32), dtype=np.float32)
        keep = reject_corrupt_frames([f1, f2])
        assert keep.tolist() == [True, False]

    def test_ragged_list_degrades_to_keep_all(self, caplog):
        # Malformed input must never raise: keep everything + warning.
        ragged = [np.zeros((4, 4)), np.zeros((8, 8))]
        with caplog.at_level(logging.WARNING, logger="astrostack.guards"):
            keep = reject_corrupt_frames(ragged)
        assert keep.tolist() == [True, True]
        assert any("keeping all" in r.message for r in caplog.records)

    def test_2d_input_degrades_to_keep_all(self, caplog):
        # A lone 2D plane is not a stack: the helper degrades to an all-keep
        # mask (sized by len() of the input) instead of raising.
        with caplog.at_level(logging.WARNING, logger="astrostack.guards"):
            keep = reject_corrupt_frames(np.zeros((8, 8), dtype=np.float32))
        assert keep.ndim == 1 and keep.shape[0] == 8
        assert keep.all()
        assert any("keeping all" in r.message for r in caplog.records)

    def test_empty_stack_returns_empty_mask(self):
        keep = reject_corrupt_frames(np.zeros((0, 8, 8), dtype=np.float32))
        assert keep.shape == (0,)


# ---------------------------------------------------------------------------
# precheck_stack_method
# ---------------------------------------------------------------------------

_MULTI_FRAME_METHODS = (
    "sigma_clip",
    "winsorized",
    "winsorized_sigma",
    "linear_fit",
    "weighted_sigma_clip",
)


class TestPrecheckStackMethod:
    @pytest.mark.parametrize("method", _MULTI_FRAME_METHODS)
    @pytest.mark.parametrize("n", [0, 1, 2])
    def test_multi_frame_methods_demoted_below_three(self, method, n):
        assert precheck_stack_method(n, method) == "median"

    @pytest.mark.parametrize("method", _MULTI_FRAME_METHODS)
    @pytest.mark.parametrize("n", [3, 4, 50])
    def test_multi_frame_methods_kept_at_three_or_more(self, method, n):
        assert precheck_stack_method(n, method) == method

    @pytest.mark.parametrize("n", [1, 2, 9])
    def test_unknown_method_passthrough(self, n):
        assert precheck_stack_method(n, "average") == "average"
        assert precheck_stack_method(n, "median") == "median"

    def test_non_int_frame_counts_passthrough(self):
        # int() coercion failures leave the caller's choice untouched.
        assert precheck_stack_method(None, "sigma_clip") == "sigma_clip"
        assert precheck_stack_method("many", "sigma_clip") == "sigma_clip"

    def test_numeric_string_coerced(self):
        assert precheck_stack_method("2", "sigma_clip") == "median"
        assert precheck_stack_method(2.9, "linear_fit") == "median"


# ---------------------------------------------------------------------------
# outlier_safe_weights
# ---------------------------------------------------------------------------

class TestOutlierSafeWeights:
    def test_finite_positive_scores_kept(self):
        np.testing.assert_allclose(
            outlier_safe_weights([1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]
        )

    def test_non_finite_scores_become_zero(self):
        w = outlier_safe_weights([1.0, np.nan, np.inf, -np.inf, 2.0])
        np.testing.assert_allclose(w, [1.0, 0.0, 0.0, 0.0, 2.0])

    def test_negative_scores_become_zero(self):
        w = outlier_safe_weights([1.0, -0.5, 2.0, -1e9])
        np.testing.assert_allclose(w, [1.0, 0.0, 2.0, 0.0])

    def test_zero_score_becomes_zero(self):
        np.testing.assert_allclose(
            outlier_safe_weights([0.0, 1.0]), [0.0, 1.0]
        )

    def test_all_zero_scores_get_uniform_ones(self):
        w = outlier_safe_weights([0.0, -1.0, np.nan])
        assert w.shape == (3,)
        np.testing.assert_allclose(w, [1.0, 1.0, 1.0])

    def test_all_negative_scores_get_uniform_ones(self):
        np.testing.assert_allclose(
            outlier_safe_weights([-3.0, -4.0]), [1.0, 1.0]
        )

    def test_power_applied_to_positive_scores_only(self):
        w = outlier_safe_weights([2.0, -2.0, 4.0], weight_power=2.0)
        np.testing.assert_allclose(w, [4.0, 0.0, 16.0])

    def test_fractional_power(self):
        w = outlier_safe_weights([9.0], weight_power=0.5)
        np.testing.assert_allclose(w, [3.0])

    def test_non_finite_power_falls_back_to_linear(self):
        np.testing.assert_allclose(
            outlier_safe_weights([2.0, 3.0], weight_power=float("nan")),
            [2.0, 3.0],
        )

    def test_overflowing_power_zeroes_that_weight(self):
        # 1e10 ** 1000 overflows float64 -> that weight is zeroed; a
        # representable neighbour (2 ** 1000 ~ 1.07e301) survives.
        w = outlier_safe_weights([1e10, 2.0], weight_power=1000.0)
        np.testing.assert_allclose(w, [0.0, 2.0 ** 1000.0])

    def test_single_overflowing_weight_falls_back_to_uniform(self):
        # If EVERY weight ends up zero the uniform-1s rule wins.
        np.testing.assert_allclose(
            outlier_safe_weights([1e10], weight_power=1000.0), [1.0]
        )

    def test_all_overflowing_weights_get_uniform_ones(self):
        w = outlier_safe_weights([1e10, 1e12], weight_power=1000.0)
        np.testing.assert_allclose(w, [1.0, 1.0])

    def test_empty_scores_give_empty_uniform(self):
        w = outlier_safe_weights([])
        assert w.shape == (0,)
        np.testing.assert_allclose(w, np.ones(0))

    def test_2d_scores_are_ravelled(self):
        w = outlier_safe_weights(np.array([[1.0, -1.0], [2.0, np.nan]]))
        np.testing.assert_allclose(w, [1.0, 0.0, 2.0, 0.0])

    def test_output_is_float64_and_never_negative(self):
        w = outlier_safe_weights([5.0, -5.0], weight_power=3)
        assert w.dtype == np.float64
        assert (w >= 0.0).all()
