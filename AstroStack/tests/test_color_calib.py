"""Tests for color calibration pipeline (color_calib + photometric_calib)."""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.color_calib import (
    color_calibrate,
    neutralize_background,
    star_white_balance,
    _gray_world_fallback,
    _detect_bright_stars,
)
from astrostack.cli import main
from astrostack.errors import StackError


def _make_rgb_with_stars(
    shape=(200, 200),
    star_positions=((50, 50), (150, 50), (100, 100), (50, 150),
                    (150, 150), (100, 30), (180, 180), (30, 100)),
    channel_gains=(0.3, 0.9, 0.4),
    sky_level=0.1,
    star_sigma=2.0,
    seed=42,
):
    """Build a synthetic RGB image with gaussian stars and channel bias."""
    np.random.seed(seed)
    h, w = shape
    img = np.ones((h, w, 3), dtype=np.float32) * sky_level
    for x, y in star_positions:
        yy, xx = np.meshgrid(
            range(max(0, y - 10), min(h, y + 10)),
            range(max(0, x - 10), min(w, x + 10)),
            indexing="ij",
        )
        star = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * star_sigma ** 2))
        for c in range(3):
            img[
                max(0, y - 10): min(h, y + 10),
                max(0, x - 10): min(w, x + 10),
                c,
            ] += star * channel_gains[c]
    return img


class TestNeutralizeBackground:
    def test_removes_pedestal(self):
        img = np.ones((50, 50, 3), dtype=np.float32) * 0.4
        img[..., 1] += 0.2  # G offset
        out, bg = neutralize_background(img)
        # Sky should sit near zero
        assert np.median(out[..., 0]) == pytest.approx(0.0, abs=1e-5)
        assert bg[1] > bg[0]  # G had higher pedestal

    def test_preserves_shape_and_dtype(self):
        img = np.random.rand(30, 30, 3).astype(np.float32)
        out, _ = neutralize_background(img)
        assert out.shape == img.shape
        assert out.dtype == np.float32

    def test_rejects_non_rgb(self):
        with pytest.raises(ValueError, match="H, W, 3"):
            neutralize_background(np.ones((10, 10), dtype=np.float32))
        with pytest.raises(ValueError, match="H, W, 3"):
            neutralize_background(np.ones((3, 10, 10), dtype=np.float32))


class TestDetectBrightStars:
    def test_finds_planted_stars(self):
        img = _make_rgb_with_stars()
        stars = _detect_bright_stars(img[..., 1])
        assert len(stars) >= 8

    def test_empty_on_uniform(self):
        stars = _detect_bright_stars(np.ones((100, 100), dtype=np.float32))
        assert stars == []

    def test_respects_sigma(self):
        np.random.seed(1)
        img = np.random.normal(0.5, 0.01, (100, 100)).astype(np.float32)
        # Very faint bumps — detected at low sigma only
        for x, y in [(30, 30), (70, 70)]:
            img[y - 2:y + 3, x - 2:x + 3] += 0.03
        strict = _detect_bright_stars(img, bg_sigma=10.0)
        relaxed = _detect_bright_stars(img, bg_sigma=2.0)
        assert len(relaxed) >= len(strict)


class TestStarWhiteBalance:
    def test_corrects_channel_bias(self):
        img = _make_rgb_with_stars(channel_gains=(0.3, 0.9, 0.4))
        calibrated, gains, n_used = star_white_balance(img)
        # G was boosted → gain_g should be 1.0, others scaled up
        assert gains[1] == pytest.approx(1.0)
        assert gains[0] > 1.0  # R was weak
        assert gains[2] > 1.0  # B was weak

    def test_fallback_on_few_stars(self):
        img = np.ones((40, 40, 3), dtype=np.float32) * 0.5
        img[..., 2] *= 2.0  # heavy B
        out, gains, n = star_white_balance(img, enable_fallback=True)
        # gray world should reduce B/R spread
        in_spread = img[..., 2].mean() - img[..., 0].mean()
        out_spread = out[..., 2].mean() - out[..., 0].mean()
        assert abs(out_spread) < abs(in_spread)

    def test_no_fallback_gives_identity(self):
        img = np.ones((40, 40, 3), dtype=np.float32) * 0.5
        out, gains, n = star_white_balance(img, enable_fallback=False)
        assert gains == (1.0, 1.0, 1.0)
        np.testing.assert_array_equal(out, img)


class TestGrayWorldFallback:
    def test_balances_positive_signal(self):
        img = np.zeros((60, 60, 3), dtype=np.float32)
        img[..., 0] = 0.3
        img[..., 1] = 0.6
        img[..., 2] = 0.9
        gains = _gray_world_fallback(img)
        assert gains[0] > gains[1] > gains[2] or (
            gains[0] == pytest.approx(3.0, rel=0.01)
        )

    def test_uniform_returns_identity(self):
        img = np.ones((30, 30, 3), dtype=np.float32)
        gains = _gray_world_fallback(img)
        assert gains == (1.0, 1.0, 1.0)


class TestColorCalibrate:
    def test_full_pipeline_with_stars(self):
        img = _make_rgb_with_stars(channel_gains=(0.3, 0.9, 0.4))
        result = color_calibrate(img)
        assert result.n_stars_used >= 8
        out = result.rgb
        # Channel means should be more balanced than input
        in_max = max(img[..., c].mean() for c in range(3))
        in_min = min(img[..., c].mean() for c in range(3))
        out_max = max(out[..., c].mean() for c in range(3))
        out_min = min(out[..., c].mean() for c in range(3))
        assert (out_max - out_min) < (in_max - in_min)

    def test_nebula_only_uses_fallback(self):
        img = np.zeros((120, 120, 3), dtype=np.float32)
        img[:, :, 0] = 0.15
        img[:, :, 1] = 0.25
        img[:, :, 2] = 0.75
        yy, xx = np.mgrid[:120, :120]
        blob = np.exp(-((xx - 60) ** 2 + (yy - 60) ** 2) / (2 * 30 ** 2))
        img[..., 0] += 0.3 * blob
        img[..., 1] += 0.2 * blob
        img[..., 2] += 0.05 * blob
        result = color_calibrate(img)
        # Fallback should engage (few/no stars)
        assert result.white_balance_gains != (1.0, 1.0, 1.0)


class TestColorCalibrateCLI:
    def test_cli_star_wb(self, tmp_path: Path):
        img = _make_rgb_with_stars()
        data = np.moveaxis(img, -1, 0)
        inp = tmp_path / "in.fits"
        out = tmp_path / "out.fits"
        fits.PrimaryHDU(data).writeto(inp)
        rc = main([
            "color-calibrate", str(inp), str(out),
            "--method", "stars", "--overwrite",
        ])
        assert rc == 0
        with fits.open(out) as hdus:
            assert hdus[0].data.shape == (3, *img.shape[:2])
            assert "COLMETH" in hdus[0].header

    def test_cli_rejects_gray_input(self, tmp_path: Path):
        inp = tmp_path / "gray.fits"
        out = tmp_path / "out.fits"
        fits.PrimaryHDU(np.ones((50, 50), dtype=np.float32)).writeto(inp)
        rc = main([
            "color-calibrate", str(inp), str(out), "--overwrite",
        ])
        assert rc == 2

    def test_cli_requires_overwrite(self, tmp_path: Path):
        img = _make_rgb_with_stars()
        data = np.moveaxis(img, -1, 0)
        inp = tmp_path / "in.fits"
        out = tmp_path / "out.fits"
        fits.PrimaryHDU(data).writeto(inp)
        out.write_bytes(b"exists")
        rc = main(["color-calibrate", str(inp), str(out)])
        assert rc == 2


class TestPhotometricModule:
    """Unit tests for photometric_calib (offline, no network)."""

    def test_bp_rp_to_temperature_range(self):
        from astrostack.photometric_calib import bp_rp_to_temperature
        assert bp_rp_to_temperature(0.65) == pytest.approx(5800, rel=0.3)  # Sun-like
        assert bp_rp_to_temperature(2.0) < bp_rp_to_temperature(0.5)  # cooler = redder

    def test_temperature_to_rgb_neutral(self):
        from astrostack.photometric_calib import temperature_to_rgb
        r, g, b = temperature_to_rgb(6500)  # near D65
        assert r == pytest.approx(1.0, abs=0.1)
        assert g == pytest.approx(1.0, abs=0.1)
        assert b == pytest.approx(1.0, abs=0.15)

    def test_temperature_to_rgb_warm_vs_cool(self):
        from astrostack.photometric_calib import temperature_to_rgb
        warm = temperature_to_rgb(3500)   # M dwarf — red
        cool = temperature_to_rgb(9000)   # A star — blue
        assert warm[0] > cool[0]          # warm has more R
        assert cool[2] >= warm[2]         # cool has more B

    def test_repeated_median_fit(self):
        from astrostack.photometric_calib import _repeated_median_fit
        np.random.seed(0)
        x = np.linspace(0, 10, 30)
        y = 2.0 + 3.0 * x + np.random.normal(0, 0.1, 30)
        # inject outliers
        y[5] = 100
        y[15] = -50
        a, b, dev, mask = _repeated_median_fit(x, y)
        assert a == pytest.approx(2.0, abs=0.5)
        assert b == pytest.approx(3.0, abs=0.3)
        assert not mask[5]   # outlier flagged
        assert not mask[15]

    def test_fit_photometric_model_too_few(self):
        from astrostack.photometric_calib import fit_photometric_model
        gains, offsets, n_out, r2 = fit_photometric_model([])
        assert gains == (1.0, 1.0, 1.0)
        assert n_out == 0
