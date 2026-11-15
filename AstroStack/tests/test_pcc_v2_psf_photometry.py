"""Golden tests for forced PSF photometry (card 44 §6).

Synthetic stars with known amplitude + background → flux recovery, plus
the NGC 7293-class background-flood contract: a bright, sloping background
must NOT bias the flux the way a median annulus does.
"""

import numpy as np
import pytest

from astrostack.celestial.calib.psf_photometry import (
    PSFPhotParams,
    forced_psf_photometry,
)

PARAMS = PSFPhotParams(half_box=25, psf_sigma_px=1.6, min_amplitude_snr=5.0)


def _make_star_image(amp: float, bg: float, grad: float = 0.0,
                     n: int = 51, cx: float = 25.0, cy: float = 25.0,
                     sigma: float = 1.6, seed: int = 0,
                     noise_sigma: float | None = None) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n]
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    psf = amp * np.exp(-r2 / (2 * sigma**2))
    yy2, xx2 = np.mgrid[0:n, 0:n]
    bg_map = bg + grad * (xx2 - n / 2) / n
    img = psf + bg_map
    rng = np.random.default_rng(seed)
    noise = noise_sigma if noise_sigma is not None else 0.002 * max(amp, 1.0)
    img = img + rng.normal(0.0, noise, img.shape)
    return np.repeat(img[None, :, :], 3, axis=0).transpose(1, 2, 0)


def test_flux_recovery_matches_analytic_gaussian():
    amp, bg = 1000.0, 50.0
    img = _make_star_image(amp, bg)
    res = forced_psf_photometry(img, np.array([25.0]), np.array([25.0]), PARAMS)
    assert np.isfinite(res.fluxes[0]).all()
    expected = amp * 2 * np.pi * PARAMS.psf_sigma_px**2
    np.testing.assert_allclose(res.fluxes[0], expected, rtol=0.02)


def test_bright_sloping_background_does_not_bias_flux():
    """The NGC 7293 contract: bg comparable to star peak + strong gradient."""
    amp, bg, grad = 30.0, 25.0, 12.0  # peak/bg ≈ 1.2 like the Helix master
    img = _make_star_image(amp, bg, grad)
    res = forced_psf_photometry(img, np.array([25.0]), np.array([25.0]), PARAMS)
    expected = amp * 2 * np.pi * PARAMS.psf_sigma_px**2
    np.testing.assert_allclose(res.fluxes[0], expected, rtol=0.05)


def test_near_edge_and_low_snr_flags():
    img = _make_star_image(1000.0, 50.0)
    res = forced_psf_photometry(
        img, np.array([2.0, 25.0]), np.array([25.0, 25.0]), PARAMS
    )
    assert "near_edge" in res.flags[0]
    assert np.isnan(res.fluxes[0]).all()
    assert res.flags[1] == []
    # faint star below S/N gate (shot noise of the bright background)
    faint = _make_star_image(2.0, 50.0, seed=1, noise_sigma=5.0)
    res2 = forced_psf_photometry(faint, np.array([25.0]), np.array([25.0]), PARAMS)
    assert np.isnan(res2.fluxes[0]).all()
    assert any(f in ("low_snr", "nonpositive_amplitude") for f in res2.flags[0])


def test_centroid_tolerance_small_offsets():
    """A 1.5 px catalog-position offset (typical WCS error) recovers flux."""
    amp, bg = 800.0, 40.0
    img = _make_star_image(amp, bg, cx=26.5, cy=24.2)
    res = forced_psf_photometry(img, np.array([25.0]), np.array([25.0]), PARAMS)
    expected = amp * 2 * np.pi * PARAMS.psf_sigma_px**2
    np.testing.assert_allclose(res.fluxes[0], expected, rtol=0.05)
