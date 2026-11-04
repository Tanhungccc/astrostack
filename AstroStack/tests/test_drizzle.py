import time

import numpy as np
import pytest

from astrostack.stacking.drizzle import drizzle


def test_drizzle_conserves_flux() -> None:
    """Finding A6: the point-source flux must survive resampling.

    Drizzle conserves *surface brightness*: a 1x1 drop at scale 2 covers
    four output pixels, so the point flux of 1000 becomes 4000 total.
    """
    frames = np.zeros((1, 32, 32), dtype=np.float32)
    frames[0, 16, 16] = 1000.0

    result = drizzle(frames, [(0.0, 0.0)], pixfrac=1.0, scale=2.0)

    assert np.nansum(result.drizzled_image) == pytest.approx(4000.0, rel=1e-3)


def test_drizzle_leaves_no_nan_on_the_output_border() -> None:
    frames = np.full((2, 32, 32), 100.0, dtype=np.float32)

    result = drizzle(frames, [(0.0, 0.0), (0.3, -0.4)], pixfrac=1.0, scale=2.0)

    assert not np.isnan(result.drizzled_image).any()
    assert not np.isnan(result.weight_map).any()


def test_drizzle_is_fast_enough_for_a_real_stack() -> None:
    """A 256x256 x 3-frame drizzle must finish in well under a second."""
    frames = np.full((3, 256, 256), 100.0, dtype=np.float32)
    shifts = [(0.0, 0.0), (0.3, -0.4), (-0.2, 0.1)]

    start = time.perf_counter()
    drizzle(frames, shifts, pixfrac=1.0, scale=1.0)
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0, f"drizzle took {elapsed:.2f}s for 196k input pixels"
