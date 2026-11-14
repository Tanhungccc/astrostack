"""Drizzle v2 core — F&H eq. (2)-(5) reference gates (T1-T4, T6-T7)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from astrostack.errors import StackError
from astrostack.stacking.drizzle_core import (
    DrizzleParams,
    channel_of,
    clip_area,
    drizzle_accumulate,
    drizzle_finalize,
    drizzle_stack,
    new_band,
)


def _affine(scale: float = 1.0, theta_deg: float = 0.0, tx: float = 0.0, ty: float = 0.0):
    t = math.radians(theta_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array(
        [[scale * c, -scale * s, tx], [scale * s, scale * c, ty]], dtype=np.float64
    )


def _stack(data, params, affine=None, weight=None):
    out_h = int(round(data.shape[0] * params.scale))
    out_w = int(round(data.shape[1] * params.scale))
    band = new_band(0, out_h, out_w, 3 if params.cfa else 1)
    report = drizzle_accumulate(
        band, data, weight, _affine(params.scale) if affine is None else affine, params
    )
    img, wht, ncont = drizzle_finalize(band, params)
    return img, wht, ncont, report


def test_t1_single_drop_area_is_exact():
    data = np.zeros((8, 8), dtype=np.float32)
    data[2, 2] = 1000.0
    params = DrizzleParams(scale=1.0, pixfrac=0.5, units="counts")
    img, wht, ncont, report = _stack(data, params)
    assert wht[0, 2, 2] == pytest.approx(0.25, rel=1e-12)
    assert img[0, 2, 2] == pytest.approx(1000.0, rel=1e-12)
    assert ncont[2, 2] == 1
    assert report["nhit"] == 64
    # Zero-valued input pixels are valid data (zero sky), so they add
    # zero signal with a non-zero drop weight; only the centre is 1000.
    assert img[0, 0, 0] == 0.0
    assert wht[0, 0, 0] == pytest.approx(0.25, rel=1e-12)


def test_t2_counts_scale_two_and_total_flux():
    data = np.full((4, 4), 1000.0, dtype=np.float32)
    params = DrizzleParams(scale=2.0, pixfrac=1.0, units="counts")
    band = new_band(0, 12, 12, 1)
    drizzle_accumulate(band, data, None, _affine(2.0, tx=2.0, ty=2.0), params)
    img, wht, _ = drizzle_finalize(band, params)
    # Interior output pixels are fully covered (padding avoids edge clipping).
    assert np.allclose(img[0, 2:9, 2:9], 250.0, rtol=1e-12)
    assert np.allclose(wht[0, 2:9, 2:9], 1.0, rtol=1e-12)
    # Pixel-sum of counts equals the input sum (F&H counts convention).
    assert float(np.nansum(img[0] * wht[0])) == pytest.approx(16000.0, rel=1e-7)


def test_t3_surface_brightness_mode_is_four_times_counts_at_scale_two():
    data = np.full((4, 4), 1000.0, dtype=np.float32)
    def _run(units):
        params = DrizzleParams(scale=2.0, units=units)
        band = new_band(0, 12, 12, 1)
        drizzle_accumulate(band, data, None, _affine(2.0, tx=2.0, ty=2.0), params)
        return drizzle_finalize(band, params)[0]
    counts = _run("counts")
    cps = _run("cps")
    assert np.allclose(cps[0, 2:9, 2:9], 4.0 * counts[0, 2:9, 2:9], rtol=1e-12)


def test_t4_rotation_preserves_total_flux_and_area():
    data = np.full((4, 4), 1000.0, dtype=np.float32)
    params = DrizzleParams(scale=2.0, pixfrac=1.0, units="counts")
    affine = _affine(2.0, theta_deg=30.0, tx=6.0, ty=6.0)
    band = new_band(0, 20, 20, 1)
    drizzle_accumulate(band, data, None, affine, params)
    img, wht, _ = drizzle_finalize(band, params)
    # Each input pixel has area p²·|det A| = 4 (S=2), total 16*4 = 64.
    assert float(np.nansum(wht[0])) == pytest.approx(64.0, rel=1e-7)
    # Counts-weighted sum is the input photon sum, independent of rotation.
    assert float(np.nansum(img[0] * wht[0])) == pytest.approx(16000.0, rel=1e-7)


def test_t6_empty_input_stays_nan_and_zero_weight():
    data = np.full((4, 4), np.nan, dtype=np.float32)
    params = DrizzleParams(scale=1.0, units="counts")
    img, wht, ncont, report = _stack(data, params)
    assert np.isnan(img[0]).all()
    assert np.all(wht[0] == 0.0)
    assert np.all(ncont == 0)
    assert report["nhit"] == 0
    assert report["nmiss"] == 16


def test_t7_cfa_routing_and_green_double_weight():
    data = np.zeros((4, 4), dtype=np.float32)
    values = {0: 100.0, 1: 200.0, 2: 300.0}
    for y in range(4):
        for x in range(4):
            data[y, x] = values[channel_of(y, x, "GRBG")]
    params = DrizzleParams(scale=1.0, units="counts", cfa="GRBG")
    img, wht, _, _ = _stack(data, params, affine=_affine(1.0))
    assert np.all(img[0][np.isfinite(img[0])] == pytest.approx(100.0))
    assert np.all(img[1][np.isfinite(img[1])] == pytest.approx(200.0))
    assert np.all(img[2][np.isfinite(img[2])] == pytest.approx(300.0))
    assert float(np.nansum(wht[0])) == pytest.approx(4.0)
    assert float(np.nansum(wht[1])) == pytest.approx(8.0)
    assert float(np.nansum(wht[2])) == pytest.approx(4.0)


def test_clip_area_matches_unit_square_cases():
    unit = np.array([[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5]])
    assert clip_area(unit, 0.0, 0.0, 1.0, 1.0) == pytest.approx(0.25, rel=1e-12)
    assert clip_area(unit, 0.5, 0.5, 1.5, 1.5) == pytest.approx(1.0, rel=1e-12)


def test_kernel_outside_square_is_not_silently_aliased():
    with pytest.raises(NotImplementedError, match="only"):
        DrizzleParams(kernel="lanczos3")


def test_invalid_pixfrac_rejected():
    with pytest.raises(StackError, match="pixfrac"):
        DrizzleParams(pixfrac=0.0)

def test_t5_multi_frame_dither_covers_interior_and_conserves_flux():
    base = np.full((8, 8), 1000.0, dtype=np.float32)
    frames = [base.copy() for _ in range(4)]
    affines = [
        _affine(2.0, tx=2.0 + dx * 2.0, ty=2.0 + dy * 2.0)
        for dx, dy in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5))
    ]
    params = DrizzleParams(scale=2.0, pixfrac=1.0, units="counts")
    res = drizzle_stack(frames, affines, params, (20, 20))
    covered = res.weight[0] > 0
    assert covered[2:18, 2:18].mean() >= 0.99
    assert float(np.nansum(res.image[0] * res.weight[0])) == pytest.approx(
        4 * 64 * 1000.0, rel=1e-7
    )


def test_t8_driver_is_deterministic():
    base = np.full((6, 6), 500.0, dtype=np.float32)
    frames = [base.copy(), base.copy()]
    affines = [_affine(1.0), _affine(1.0, tx=0.0, ty=0.0)]
    params = DrizzleParams(scale=1.0, units="counts")
    a = drizzle_stack(frames, affines, params, (6, 6))
    b = drizzle_stack(frames, affines, params, (6, 6))
    assert np.array_equal(a.image, b.image, equal_nan=True)
    assert np.array_equal(a.weight, b.weight)
    assert np.array_equal(a.ncont, b.ncont)
