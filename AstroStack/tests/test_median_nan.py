import numpy as np
import pytest

from astrostack.stacking.median import median_stack


def test_median_ignores_isolated_nan_samples() -> None:
    """Finding A8: one invalid sample must not poison the whole pixel."""
    frames = np.ones((5, 8, 8), dtype=np.float32)
    frames[0, 0, 0] = np.nan

    result = median_stack(frames, axis=0)

    assert result.stacked_image[0, 0] == pytest.approx(1.0)


def test_median_of_mostly_invalid_pixel_is_nan() -> None:
    frames = np.ones((5, 8, 8), dtype=np.float32)
    frames[:4, 0, 0] = np.nan

    result = median_stack(frames, axis=0)

    # One valid sample out of five is not enough to form a median.
    assert np.isnan(result.stacked_image[0, 0])


def test_median_of_two_valid_samples_stays_finite() -> None:
    frames = np.full((5, 8, 8), 4.0, dtype=np.float32)
    frames[:3, 0, 0] = np.nan

    result = median_stack(frames, axis=0)

    assert result.stacked_image[0, 0] == pytest.approx(4.0)
