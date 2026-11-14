"""Parity gate: Numba gather kernel vs the pure CPU reference."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba")

from astrostack.stacking.drizzle_core import DrizzleParams, drizzle_stack
from astrostack.stacking.drizzle_core_numba import drizzle_stack_numba


def _affine(scale, theta=0.0, tx=0.0, ty=0.0):
    import math

    t = math.radians(theta)
    c, s = math.cos(t), math.sin(t)
    return np.array(
        [[scale * c, -scale * s, tx], [scale * s, scale * c, ty]], dtype=np.float64
    )


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("cfa", [None, "GRBG"])
def test_numba_matches_reference(scale, cfa):
    rng = np.random.default_rng(7)
    frames = [
        (1000.0 + rng.normal(0, 5, (16, 16))).astype(np.float32),
        (1010.0 + rng.normal(0, 5, (16, 16))).astype(np.float32),
    ]
    affines = [_affine(scale, tx=2.0), _affine(scale, theta=17.0, tx=2.5, ty=1.5)]
    out = int(round(16 * scale)) + 4
    params = DrizzleParams(scale=scale, pixfrac=0.9, units="counts", cfa=cfa)
    ref = drizzle_stack(frames, affines, params, (out, out))
    fast = drizzle_stack_numba(frames, affines, params, (out, out))
    np.testing.assert_allclose(fast.image, ref.image, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(fast.weight, ref.weight, rtol=1e-6, atol=1e-6)
    assert np.array_equal(fast.ncont, ref.ncont)
