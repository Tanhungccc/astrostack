"""Regression: one shared drizzle weight map must not darken RGB by `channels`.

S1 audit 2026-11-11: `drizzle_stream` scattered each channel into the same
`weight_map`, so a constant 1000 ADU frame came out at 333.33 in every
channel.  The three channels share one drop geometry, so the weight must be
normalised back to one channel before dividing.
"""

import numpy as np
import pytest

from astrostack.stacking.drizzle import DrizzleResampler


def test_drizzle_preserves_constant_level_across_three_channels():
    frame = np.full((32, 32, 3), 1000.0, dtype=np.float32)
    resampler = DrizzleResampler(pixfrac=1.0, scale=1.0, kernel="square")
    result = resampler.drizzle_stream(
        [frame], [(0.0, 0.0)], output_shape=(32, 32), weights=[1.0]
    )
    for channel in range(3):
        assert float(np.median(result.drizzled_image[channel])) == pytest.approx(
            1000.0, rel=1e-4
        )


def test_drizzle_level_is_independent_of_channel_count():
    grey = np.full((24, 24, 1), 500.0, dtype=np.float32)
    resampler = DrizzleResampler(pixfrac=1.0, scale=1.0, kernel="square")
    result = resampler.drizzle_stream(
        [grey], [(0.0, 0.0)], output_shape=(24, 24), weights=[1.0]
    )
    assert float(np.median(result.drizzled_image[0])) == pytest.approx(500.0, rel=1e-4)
