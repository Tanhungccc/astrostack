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


def test_cosmetic_gpu_batch_matches_fused_per_frame():
    """Batched CUDA cosmetic must equal per-frame fused GPU cosmetic."""
    import importlib.util

    if importlib.util.find_spec("cupy") is None:
        import pytest

        pytest.skip("CuPy is not installed.")
    import cupy as cp

    if not cp.cuda.is_available():
        import pytest

        pytest.skip("No CUDA device.")
    from astrostack.cosmetic import _cosmetic_gpu, _cosmetic_gpu_batch

    rng = np.random.default_rng(7)
    batch, height, width = 5, 64, 80
    values = rng.normal(100, 3, (batch, height, width)).astype(np.float32)
    for b in range(batch):
        values[b, 7, 9] = 10000.0  # hot pixel
        values[b, 33, 40] = np.nan  # masked site
        values[b, 20, 20:24] = 120.0  # star-ish blob
    per_frame = [_cosmetic_gpu(values[b], 8.0, 0.3)[0] for b in range(batch)]
    batched, _ = _cosmetic_gpu_batch(values, 8.0, 0.3)
    for b in range(batch):
        np.testing.assert_allclose(
            per_frame[b], batched[b], atol=1e-5, rtol=1e-5,
            equal_nan=True,
        )


def test_cosmetic_gpu_corner_parity_with_cpu():
    """GPU fused cosmetic must treat out-of-bounds neighbours as NaN like the
    CPU path (regression: constant pad with 0 biased border medians and made
    corner hot pixels get repaired differently)."""
    import importlib.util

    if importlib.util.find_spec("cupy") is None:
        import pytest

        pytest.skip("CuPy is not installed.")
    import cupy as cp

    if not cp.cuda.is_available():
        import pytest

        pytest.skip("No CUDA device.")
    from astrostack.cosmetic import _cosmetic_gpu

    rng = np.random.default_rng(21)
    mosaic = (100.0 + rng.normal(0, 5, (64, 64))).astype(np.float32)
    mosaic[0, 0] = 9000.0  # corner hot pixel
    mosaic[0, 63] = 8500.0  # edge hot pixel
    cpu_fixed, cpu_mask = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=0.4)
    gpu_fixed, gpu_mask = _cosmetic_gpu(mosaic, 8.0, 0.4)
    np.testing.assert_array_equal(cpu_mask, gpu_mask)
    np.testing.assert_allclose(cpu_fixed, gpu_fixed, atol=1e-5, equal_nan=True)
