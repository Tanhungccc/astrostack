"""Adapter CFA planes -> RGB: counts must survive block-sum + one debayer."""

from __future__ import annotations

import numpy as np
import pytest

from astrostack.errors import StackError
from astrostack.stacking.drizzle_core import DrizzleParams, drizzle_stack
from astrostack.stacking.drizzle_rgb import cfa_planes_to_rgb


def _constant_case(scale=2.0):
    mosaic = np.full((16, 16), 1000.0, dtype=np.float32)
    params = DrizzleParams(scale=scale, pixfrac=1.0, units="counts", cfa="GRBG")
    affine = np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0]], dtype=np.float64)
    res = drizzle_stack([mosaic], [affine], params, (int(16 * scale), int(16 * scale)))
    return res.image, scale


def test_constant_cfa_round_trip_keeps_counts():
    image, scale = _constant_case(1.0)
    rgb, mosaic = cfa_planes_to_rgb(image, scale, "GRBG", units="counts")
    assert rgb.shape == (3, 16, 16)
    assert mosaic.shape == (16, 16)
    assert np.nanmedian(mosaic) == pytest.approx(1000.0, rel=1e-5)
    assert np.nanmedian(rgb) == pytest.approx(1000.0, rel=1e-5)


def test_scale_one_round_trip():
    image, scale = _constant_case(1.0)
    rgb, mosaic = cfa_planes_to_rgb(image, scale, "GRBG", units="counts")
    assert np.nanmedian(mosaic) == pytest.approx(1000.0, rel=1e-5)
    assert np.nanmedian(rgb) == pytest.approx(1000.0, rel=1e-5)


def test_supersampled_rgb_is_refused_because_box_sum_costs_resolution():
    image = np.zeros((3, 32, 32), dtype=np.float32)
    with pytest.raises(StackError, match="needs scale 1"):
        cfa_planes_to_rgb(image, 2.0, "GRBG")


def test_non_integer_scale_is_refused():
    image = np.zeros((3, 32, 32), dtype=np.float32)
    with pytest.raises(StackError, match="integer drizzle scale"):
        cfa_planes_to_rgb(image, 1.5, "GRBG")
