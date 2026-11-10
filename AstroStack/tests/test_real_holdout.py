"""Golden tests for the real-field holdout metrics (conference D3).

Anchors are analytic: a 2-D Gaussian's half-flux radius is 1.1774·σ
(Kirchhoff/PSF tables), and an identity output must give exactly
flux_ratio = hfr_ratio = noise_ratio = 1.
"""

from __future__ import annotations

import numpy as np
import pytest

from astrostack.ai.real_holdout import (aperture_flux, detect_stars,
                                        half_flux_radius, holdout_verdict,
                                        measured_aperture_noise,
                                        real_holdout_metrics, robust_sigma)


def _gauss_stamp(size=96, sigma=2.0, amp=300.0, centres=((40.0, 40.0),),
                 sky=1000.0, noise=2.8, seed=0):
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.full((size, size), sky, dtype=np.float64)
    for y, x in centres:
        img += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2)
                            / (2.0 * sigma ** 2))
    rng = np.random.default_rng(seed)
    return img + rng.normal(0.0, noise, img.shape), sigma


def test_robust_sigma_matches_gaussian_sigma():
    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 2.8, (256, 256))
    assert robust_sigma(noise) == pytest.approx(2.8, rel=0.05)


def test_hfr_golden_gaussian():
    """HFR of a 2-D Gaussian = 1.1774·σ (analytic anchor)."""
    img, sigma = _gauss_stamp(sigma=2.0, amp=5000.0)
    hfr = half_flux_radius(img, 40.0, 40.0)
    assert hfr == pytest.approx(1.1774 * sigma, rel=0.15)


def test_detect_stars_finds_planted_stars_only():
    img, _ = _gauss_stamp(centres=((30.0, 30.0), (60.0, 62.0), (25.0, 70.0)))
    stars = detect_stars(img, nsigma=5.0)
    assert stars.shape == (3, 2)
    found = sorted((round(y), round(x)) for y, x in stars)
    assert found == [(25, 70), (30, 30), (60, 62)]


def test_aperture_flux_is_background_subtracted():
    """Analytic anchor: R=7 aperture on a σ=2 Gaussian keeps 1−e^(−R²/2σ²)."""
    sigma, amp = 2.0, 300.0
    img, _ = _gauss_stamp(sigma=sigma, amp=amp, noise=0.0)
    flux = aperture_flux(img, 40.0, 40.0)
    total = 2.0 * np.pi * sigma ** 2 * amp
    enclosed = 1.0 - np.exp(-(7.0 ** 2) / (2.0 * sigma ** 2))
    assert flux == pytest.approx(total * enclosed, rel=0.02)


def test_identity_output_gives_unity_ratios():
    img, _ = _gauss_stamp(centres=((30.0, 30.0), (60.0, 62.0)))
    m = real_holdout_metrics(img, img.copy(), seed=0)
    assert m["n_stars"] == 2
    assert m["flux_ratio_median"] == pytest.approx(1.0, rel=1e-9)
    assert m["hfr_ratio_median"] == pytest.approx(1.0, rel=1e-9)
    assert m["noise_ratio"] == pytest.approx(1.0, rel=1e-9)
    assert holdout_verdict(m)["holdout_flux_ok"] is True
    assert holdout_verdict(m)["holdout_psf_ok"] is True


def test_flux_suppression_fails_flux_contract():
    img, _ = _gauss_stamp(centres=((30.0, 30.0), (60.0, 62.0)))
    after = 1000.0 + (img - 1000.0) * 0.8
    m = real_holdout_metrics(img, after, seed=0)
    assert m["flux_ratio_median"] == pytest.approx(0.8, rel=1e-6)
    assert holdout_verdict(m)["holdout_flux_ok"] is False


def test_blur_fails_psf_contract():
    from scipy.ndimage import gaussian_filter

    img, _ = _gauss_stamp(centres=((30.0, 30.0), (60.0, 62.0)))
    after = gaussian_filter(img, sigma=1.5)  # quadrature: 1.25× wider
    m = real_holdout_metrics(img, after, seed=0)
    assert m["hfr_ratio_median"] > 1.1
    assert holdout_verdict(m)["holdout_psf_ok"] is False


def test_noise_increase_fails_noise_contract():
    rng = np.random.default_rng(3)
    img, _ = _gauss_stamp(centres=((30.0, 30.0), (60.0, 62.0)), seed=2)
    after = img + rng.normal(0.0, 3.0, img.shape)
    m = real_holdout_metrics(img, after, seed=0)
    assert m["noise_ratio"] > 1.0
    assert holdout_verdict(m)["holdout_noise_ok"] is False


def test_injected_phantom_structure_is_detected():
    from scipy.ndimage import gaussian_filter

    img, _ = _gauss_stamp(centres=((30.0, 30.0),), seed=4)
    blob = np.zeros_like(img)
    blob[70:80, 20:30] = 200.0
    after = gaussian_filter(img + blob, sigma=1.5)
    m = real_holdout_metrics(img, after, seed=0)
    assert m["phantom_rate"] is not None
    assert m["phantom_rate"] > 0.01
    assert holdout_verdict(m)["holdout_phantom_ok"] is False


def test_empty_sky_gives_no_stars_and_no_phantom_claim():
    rng = np.random.default_rng(9)
    sky = 1000.0 + rng.normal(0.0, 2.8, (96, 96))
    m = real_holdout_metrics(sky, sky.copy(), seed=0)
    assert m["n_stars"] == 0
    assert m["flux_ratio_median"] is None
    assert m["hfr_ratio_median"] is None
    # No star evidence → gates stay pending, never silently True.
    verdict = holdout_verdict(m)
    assert verdict["holdout_flux_ok"] is None
    assert verdict["holdout_psf_ok"] is None


def test_shape_mismatch_is_loud():
    with pytest.raises(ValueError):
        real_holdout_metrics(np.zeros((8, 8)), np.zeros((8, 9)))


def test_aperture_noise_catches_spatial_correlation():
    """Correlated (stacked) noise violates sigma*sqrt(N_ap); measuring fixes it.

    Measured on the real v3 masters: lag-1 rho 0.72-0.84, so the white-noise
    aperture floor is 1.5-3.1x too optimistic (a "5 sigma" gate was really
    1.6-3.3 sigma).
    """
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(3)
    white = rng.normal(0.0, 2.5, (256, 256))
    correlated = gaussian_filter(white, sigma=1.5)
    # Keep the SAME per-pixel sigma: smoothing alone would shrink it by the
    # same factor the aperture correlation inflates, hiding the effect.
    correlated *= 2.5 / robust_sigma(correlated)

    white_meas = measured_aperture_noise(white, seed=0)
    corr_meas = measured_aperture_noise(correlated, seed=0)
    model = robust_sigma(white) * np.sqrt(149.0)
    assert white_meas / model == pytest.approx(1.0, abs=0.35)
    # correlation inflates the same-sigma aperture scatter well above 1
    assert corr_meas > 1.5 * robust_sigma(correlated) * np.sqrt(149.0)


def test_aperture_correlation_is_reported():
    from scipy.ndimage import gaussian_filter

    img, _ = _gauss_stamp(centres=((30.0, 30.0), (60.0, 62.0)))
    smooth = gaussian_filter(img - 1000.0, 1.5) + 1000.0
    metrics = real_holdout_metrics(smooth, smooth.copy(), seed=1)
    assert metrics["sigma_ap_measured"] is not None
    assert metrics["aperture_correlation"] is not None
    assert metrics["aperture_correlation"] > 1.5
