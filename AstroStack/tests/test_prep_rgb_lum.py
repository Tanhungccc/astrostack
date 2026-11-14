"""S3 P1: prep_rgb_lum returns the exact RGB + luminance products."""

from __future__ import annotations

import numpy as np
import pytest

from astrostack.backends import CudaBackend
from astrostack.gpu.registration_gpu import prepare_registration_luminance


def _cuda_or_skip():
    try:
        return CudaBackend()
    except Exception as exc:  # pragma: no cover - environment
        pytest.skip(f"CUDA backend not usable: {exc}")


def _frames(n=2, size=64):
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:size, 0:size]
    base = np.full((size, size), 1000.0, dtype=np.float32)
    base += 6000.0 * np.exp(
        -(((y - 30) ** 2 + (x - 20) ** 2) / (2 * 1.5 ** 2))
    )
    base += rng.normal(0.0, 3.0, (size, size)).astype(np.float32)
    return np.stack([base + i for i in range(n)]).astype(np.float32)


def test_prep_rgb_lum_matches_existing_products():
    backend = _cuda_or_skip()
    frames = _frames()
    rgb, lum = backend.prep_rgb_lum(
        frames,
        bias=None,
        dark=None,
        dark_bias_subtracted=False,
        flat=None,
        flat_mean=None,
        pattern="GRBG",
        warm_fraction=0.0,
    )
    rgb_ref = backend.fused_grbg_prep_batch(
        frames,
        bias=None,
        dark=None,
        dark_bias_subtracted=False,
        flat=None,
        flat_mean=None,
        pattern="GRBG",
        warm_fraction=0.0,
    )
    lum_ref = prepare_registration_luminance(
        frames,
        patterns=["GRBG"] * len(frames),
        warm_fraction=0.0,
    )
    np.testing.assert_array_equal(rgb.get(), rgb_ref.get())
    np.testing.assert_array_equal(lum.get(), lum_ref.astype(np.float32))
    assert rgb.shape == (len(frames), 64, 64, 3)
    assert lum.shape == (len(frames), 32, 32)


def test_prep_rgb_lum_carries_saturation_mask():
    backend = _cuda_or_skip()
    frames = _frames(n=1)
    frames[0, 10, 10] = 90000.0
    _rgb, lum = backend.prep_rgb_lum(
        frames,
        bias=None,
        dark=None,
        dark_bias_subtracted=False,
        flat=None,
        flat_mean=None,
        pattern="GRBG",
        warm_fraction=0.0,
        saturation_limit=65535.0,
    )
    reference = prepare_registration_luminance(
        frames,
        patterns=["GRBG"],
        saturation_limits=[65535.0],
        warm_fraction=0.0,
    )
    np.testing.assert_array_equal(lum.get(), reference.astype(np.float32))
