"""Cosmetic correction: hot pixels die, stars survive (Siril semantics)."""
import math

import numpy as np

from astrostack.cosmetic import cosmetic_correction
from astrostack.cfa import convert_pattern_to_grbg, debayer_grbg_bilinear


def _frame(hot=5000.0, seed=0):
    rng = np.random.default_rng(seed)
    H = W = 256
    mosaic = (100.0 + rng.normal(0, 5, (H, W))).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    stars = [(60, 70), (150, 180), (200, 90)]
    for sy, sx in stars:
        mosaic += 800 * np.exp(-(((yy - sy) ** 2 + (xx - sx) ** 2) / 8.0))
    hot_coords = [(10, 11), (40, 41), (90, 91), (130, 131),
                  (170, 171), (210, 211), (30, 200), (250, 5)]
    for hy, hx in hot_coords:
        mosaic[hy, hx] = hotval = hot
    return convert_pattern_to_grbg(mosaic, "GRBG"), stars, hot_coords


def test_hot_pixels_removed_stars_intact():
    grbg, stars, hot = _frame()
    fixed, mask = cosmetic_correction(grbg, sigma=8.0)
    assert all(mask[hy, hx] for hy, hx in hot), "every hot pixel must be caught"
    rgb = debayer_grbg_bilinear(fixed)
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    assert float(np.nanmax(r / np.maximum(g + b, 1e-6))) < 1.0
    for sy, sx in stars:
        assert float(rgb[sy, sx].max()) > 700.0, "star cores must survive"


def test_clean_frame_untouched():
    rng = np.random.default_rng(3)
    mosaic = (100.0 + rng.normal(0, 5, (64, 64))).astype(np.float32)
    fixed, mask = cosmetic_correction(mosaic, sigma=8.0)
    assert int(mask.sum()) == 0, f"clean noise flagged {int(mask.sum())} pixels"
    np.testing.assert_array_equal(fixed, mosaic)


def test_warm_pixels_caught_stars_intact():
    """Warm pixels (elevated but not saturated) are repaired too."""
    import math

    grbg, stars, _ = _frame(hot=5000.0)
    # add warm pixels: +60 ADU over local sky (~12 sigma of read noise,
    # but far below the 5000 ADU hot spikes)
    warm_coords = [(20, 30), (100, 120), (180, 60), (50, 200), (220, 150)]
    for hy, hx in warm_coords:
        grbg[hy, hx] += 60.0
    fixed, mask = cosmetic_correction(grbg, sigma=8.0, warm_fraction=0.4)
    assert all(mask[hy, hx] for hy, hx in warm_coords), "warm pixels must be caught"
    rgb = debayer_grbg_bilinear(fixed)
    for sy, sx in stars:
        assert float(rgb[sy, sx].max()) > 700.0, "star cores must survive"


def test_rejects_bad_input():
    import pytest

    with pytest.raises(ValueError):
        cosmetic_correction(np.zeros((7, 8), dtype=np.float32))
