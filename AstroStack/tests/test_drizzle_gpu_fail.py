"""S6 — a GPU drizzle failure must not re-scatter the frame on the CPU."""

from __future__ import annotations

import numpy as np
import pytest

from astrostack.errors import StackError
from astrostack.stacking.drizzle import DrizzleResampler


def test_gpu_kernel_failure_raises_instead_of_cpu_rescatter() -> None:
    resampler = DrizzleResampler(pixfrac=1.0, scale=1.0, use_gpu=False)
    resampler._kernel = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))

    frame = np.zeros((8, 8), dtype=np.float32)
    output = np.zeros((8, 8), dtype=np.float64)
    weights = np.zeros((8, 8), dtype=np.float64)

    with pytest.raises(StackError, match="double the flux"):
        resampler._drizzle_frame_gpu(
            frame, 0.0, 0.0, output, weights, 1.0, 1.0
        )
