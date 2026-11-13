"""Tilt-estimation guards (digest 48 A9): NaN must never go silent."""
import numpy as np
import pytest

from astrostack.quality.tilt import _estimate_fwhm, detect_tilt


def test_estimate_fwhm_finite_masked() -> None:
    """A NaN inside the patch must not leak into the FWHM estimate.

    One NaN used to propagate through np.std into the plane fit and report
    a silent NaN tilt (tilt_angle_deg: nan, tilted: False).
    """
    img = np.full((64, 64), 100.0, dtype=np.float32)
    yy, xx = np.mgrid[0:64, 0:64]
    img += 900.0 * np.exp(-((xx - 36.0) ** 2 + (yy - 36.0) ** 2) / 20.0)
    img[35, 35] = np.nan  # poison one pixel
    fwhm = _estimate_fwhm(img, 36.0, 36.0)
    assert np.isfinite(fwhm)
    assert fwhm > 0.0


def test_estimate_fwhm_all_nan_patch_returns_zero() -> None:
    """A patch with no finite pixels scores 0, not NaN."""
    img = np.zeros((64, 64), dtype=np.float32)
    img[30:40, 30:40] = np.nan
    assert _estimate_fwhm(img, 35.0, 35.0) == 0.0


def test_detect_tilt_survives_nan_field() -> None:
    """Full tilt detection on a field containing NaN returns finite numbers."""
    rng = np.random.default_rng(5)
    img = rng.normal(200.0, 10.0, size=(256, 256)).astype(np.float32)
    for _ in range(40):  # synthetic stars, a few with NaN pixels
        x, y = rng.integers(20, 236, size=2)
        img[y - 2 : y + 3, x - 2 : x + 3] += rng.uniform(400, 1200)
        if rng.random() < 0.3:
            img[y + rng.integers(-1, 2), x + rng.integers(-1, 2)] = np.nan
    result = detect_tilt(img, min_stars=5)
    assert np.isfinite(result["tilt_angle_deg"])
    assert np.all(np.isfinite(result["gradient"]))
    assert np.isfinite(result["r_squared"])
    assert isinstance(result["tilted"], bool)


def test_detect_tilt_few_stars_reports_zero() -> None:
    """Below min_stars the report is finite and marked not tilted."""
    img = np.full((64, 64), 100.0, dtype=np.float32)
    result = detect_tilt(img, min_stars=20)
    assert result["tilt_angle_deg"] == 0.0
    assert result["tilted"] is False
    assert result["n_stars"] < 20


def test_estimate_fwhm_gaussian_moment() -> None:
    """Background-subtracted second-moment FWHM tracks a Gaussian profile.

    Replaces the old 2.355*std(patch) which measured background spread
    (vault: formula wrong for Moffat / meaningless for stars).
    """
    sigma = 2.0
    yy, xx = np.mgrid[0:64, 0:64]
    img = 100.0 + 2000.0 * np.exp(
        -((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (2.0 * sigma ** 2)
    )
    img = img.astype(np.float32)
    fwhm = _estimate_fwhm(img, 32.0, 32.0, size=21)
    assert fwhm == pytest.approx(2.354820045 * sigma, rel=0.05)
