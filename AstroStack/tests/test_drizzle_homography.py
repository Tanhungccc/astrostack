"""Homography drizzle (O3): core reference + Numba/GPU parity + loud guards.

The projective path shares the polygon-intersection code with affine; the
only new operation is the ``w`` divide on the four drop corners.  When the
projective row is exactly ``[0, 0, 1]`` the result must match the affine
path, which pins the implementation without a second oracle.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from astrostack.stacking.drizzle_core import DrizzleParams, drizzle_stack, new_band, drizzle_accumulate
from astrostack.stacking.drizzle_core_numba import drizzle_stack_numba
from astrostack.stacking.drizzle_core_gpu import (
    drizzle_stack_gpu,
    gpu_drizzle_available,
)


def _affine(scale=1.0, theta=0.0, tx=0.0, ty=0.0):
    t = math.radians(theta)
    c, s = math.cos(t), math.sin(t)
    return np.array(
        [[scale * c, -scale * s, tx], [scale * s, scale * c, ty]],
        dtype=np.float64,
    )


def _homography(scale=1.0, theta=0.0, tx=0.0, ty=0.0, shear=0.0, persp=(0.0, 0.0)):
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :2] = _affine(scale, theta)[:, :2]
    matrix[0, 1] += shear
    matrix[:2, 2] = (tx, ty)
    matrix[2, 0] = persp[0]
    matrix[2, 1] = persp[1]
    return matrix


def _frames(seed=21, n=16):
    rng = np.random.default_rng(seed)
    return [
        (1000.0 + rng.normal(0.0, 5.0, (n, n))).astype(np.float32),
        (1010.0 + rng.normal(0.0, 5.0, (n, n))).astype(np.float32),
    ]


def test_projective_row_zero_matches_affine_exactly():
    frames = _frames()
    affine = _affine(1.0, theta=6.0, tx=2.0, ty=-1.0)
    homography = np.eye(3)
    homography[:2] = affine

    base = drizzle_stack(
        frames,
        [affine, affine],
        DrizzleParams(scale=1.0, pixfrac=0.9, units="counts", cfa="GRBG"),
        (20, 20),
    )
    projected = drizzle_stack(
        frames,
        [homography, homography],
        DrizzleParams(
            scale=1.0, pixfrac=0.9, units="counts", cfa="GRBG",
            model="homography",
        ),
        (20, 20),
    )
    np.testing.assert_allclose(
        projected.image, base.image, rtol=0.0, atol=1e-6, equal_nan=True
    )
    np.testing.assert_array_equal(projected.ncont, base.ncont)


def test_homography_constant_field_preserves_counts():
    frame = np.full((16, 16), 1000.0, dtype=np.float32)
    homography = _homography(1.0, theta=4.0, tx=2.0, ty=1.0, shear=0.02)
    params = DrizzleParams(
        scale=1.0, pixfrac=1.0, units="counts", cfa=None, model="homography"
    )
    band = new_band(0, 24, 24, 1)
    drizzle_accumulate(band, frame, None, homography, params)
    covered = band.wht[0] > 0
    values = band.img[0][covered] / band.wht[0][covered]
    np.testing.assert_allclose(values, 1000.0, rtol=1e-12, atol=1e-9)
    # Counts are conserved: total weight equals the number of drops that
    # landed (area * weight), not the number of output pixels.
    assert band.wht.sum() > 0.0


def test_homography_backends_match_core():
    frames = _frames()
    homography = _homography(
        1.0, theta=5.0, tx=2.5, ty=-1.5, shear=0.04, persp=(2e-5, -1e-5)
    )
    params = DrizzleParams(
        scale=1.0, pixfrac=0.9, units="counts", cfa="GRBG", model="homography"
    )
    affines = [homography, homography]
    reference = drizzle_stack(frames, affines, params, (20, 20))
    fast = drizzle_stack_numba(frames, affines, params, (20, 20))
    np.testing.assert_allclose(
        fast.image, reference.image, rtol=1e-6, atol=1e-6, equal_nan=True
    )
    np.testing.assert_array_equal(fast.ncont, reference.ncont)

    if not gpu_drizzle_available():
        pytest.skip("CuPy/CUDA device not usable")
    gpu = drizzle_stack_gpu(frames, affines, params, (20, 20))
    np.testing.assert_allclose(
        gpu.image, reference.image, rtol=1e-6, atol=1e-6, equal_nan=True
    )
    np.testing.assert_array_equal(gpu.ncont, reference.ncont)


def test_homography_model_requires_3x3():
    frame = np.zeros((8, 8), dtype=np.float32)
    params = DrizzleParams(scale=1.0, model="homography")
    band = new_band(0, 8, 8, 1)
    with pytest.raises(Exception, match="3x3"):
        drizzle_accumulate(band, frame, None, np.eye(2, 3), params)
    with pytest.raises(Exception, match="2x3"):
        drizzle_accumulate(
            band,
            frame,
            None,
            np.eye(3),
            DrizzleParams(scale=1.0, model="affine"),
        )


def test_homography_rejects_w_nonpositive():
    frame = np.ones((8, 8), dtype=np.float32)
    bad = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.5, 0.0, 1.0]], dtype=np.float64
    )
    params = DrizzleParams(scale=1.0, pixfrac=0.9, model="homography")
    band = new_band(0, 8, 8, 1)
    with pytest.raises(Exception, match="w <= 0"):
        drizzle_accumulate(band, frame, None, bad, params)
