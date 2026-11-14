"""GPU/CUDA parity gate for drizzle v2 (core is the oracle).

The CUDA scatter uses float64 atomics, so the summation order differs from
the sequential core; the gate is the same 1e-6 relative tolerance as the
Numba kernel, plus exact contribution counts.  A larger difference is a
bug, not a tolerance.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from astrostack.stacking.drizzle_core import DrizzleParams, drizzle_stack

pytest.importorskip("numba")

from astrostack.stacking.drizzle_core_gpu import (  # noqa: E402
    drizzle_stack_gpu,
    gpu_drizzle_available,
)


def _affine(scale, theta=0.0, tx=0.0, ty=0.0):
    t = math.radians(theta)
    c, s = math.cos(t), math.sin(t)
    return np.array(
        [[scale * c, -scale * s, tx], [scale * s, scale * c, ty]],
        dtype=np.float64,
    )


def _skip_without_gpu() -> None:
    if not gpu_drizzle_available():
        pytest.skip("CuPy/CUDA device not usable")


@pytest.mark.parametrize("scale", [1.0, 1.7])
@pytest.mark.parametrize("cfa", [None, "GRBG"])
def test_gpu_matches_core_with_rotation(scale, cfa) -> None:
    _skip_without_gpu()
    rng = np.random.default_rng(17)
    frames = [
        (1000.0 + rng.normal(0.0, 5.0, (16, 16))).astype(np.float32),
        (1010.0 + rng.normal(0.0, 5.0, (16, 16))).astype(np.float32),
    ]
    affines = [
        _affine(scale, tx=2.0),
        _affine(scale, theta=17.0, tx=2.5, ty=1.5),
    ]
    out = int(round(16 * scale)) + 4
    params = DrizzleParams(scale=scale, pixfrac=0.9, units="counts", cfa=cfa)

    reference = drizzle_stack(frames, affines, params, (out, out))
    gpu = drizzle_stack_gpu(frames, affines, params, (out, out))

    np.testing.assert_allclose(
        gpu.image, reference.image, rtol=1e-6, atol=1e-6, equal_nan=True
    )
    np.testing.assert_allclose(
        gpu.weight, reference.weight, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_array_equal(gpu.ncont, reference.ncont)


def test_gpu_rejects_weight_maps_loudly() -> None:
    _skip_without_gpu()
    params = DrizzleParams(scale=1.0, pixfrac=1.0, units="counts", cfa=None)
    frames = [np.zeros((8, 8), dtype=np.float32)]
    with pytest.raises(Exception, match="weight maps"):
        drizzle_stack_gpu(
            frames,
            [_affine(1.0)],
            params,
            (8, 8),
            weights=[np.ones((8, 8))],
        )
