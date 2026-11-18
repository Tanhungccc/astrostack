"""Tests for the card-61 denoise service (integration/services.py, 2026-11-18).

The service is the production door for the estimator proven in card 61.  These tests
pin the three things that can silently go wrong:

  1. the preconditions are ENFORCED (RGB, CFA-equalised, stellar signal) - a service
     that denoises an unequalised master would bake the channel cast in;
  2. the pixels really change and the noise really drops on a controlled image;
  3. the audit says what ran (S31: decided != applied).
"""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.errors import StackError
from astrostack.integration.services import (
    ServiceOptions,
    apply_services,
    denoise_local_bayes,
)


def _synthetic_rgb(seed: int = 0, size: int = 192, sigma: float = 4.0):
    """Sky + a handful of Moffat-ish stars + white noise, float32 (H, W, 3)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.full((size, size, 3), 1200.0, np.float32)
    for cy, cx, amp in ((48, 48, 400.0), (96, 140, 250.0), (150, 60, 180.0)):
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        star = amp * (1.0 + r2 / 4.0) ** -3.0
        for ch in range(3):
            img[..., ch] += star
    img += rng.normal(0.0, sigma, img.shape).astype(np.float32)
    return img


def _write_master(tmp_path, img, *, eqcfa=True):
    path = tmp_path / "master.fits"
    header = fits.Header()
    header["EXPTIME"] = 10.0
    if eqcfa:
        header["EQCFA"] = (True, "CFA classes equalised")
    fits.PrimaryHDU(np.moveaxis(img, 2, 0).astype(np.float32), header=header).writeto(path)
    return path


def _noise_ratio(before, after):
    from astrostack.ai import local_bayes as lb

    return lb.measure_noise_ratio(before, after)


def test_service_reduces_noise_and_stamps_the_audit(tmp_path):
    img = _synthetic_rgb()
    master = _write_master(tmp_path, img)
    result = apply_services(master, ServiceOptions(local_bayes=True,
                                                  local_bayes_device="cpu"))
    assert result.local_bayes is not None
    assert result.local_bayes["device"] == "cpu"
    assert result.local_bayes["noise_ratio"] < 0.6, result.local_bayes

    out = fits.getdata(master).astype(np.float32)
    out = np.moveaxis(out, 0, -1) if out.shape[0] == 3 else out
    header = fits.getheader(master)
    assert header["BAYESD"] == "cpu"
    assert 0.0 < float(header["BAYESN"]) < 0.6
    assert "local_bayes" in str(header["BAYESY"])
    assert _noise_ratio(img, out) < 0.6


def test_service_preserves_star_flux(tmp_path):
    img = _synthetic_rgb()
    master = _write_master(tmp_path, img)
    apply_services(master, ServiceOptions(local_bayes=True, local_bayes_device="cpu"))
    out = fits.getdata(master).astype(np.float32)
    out = np.moveaxis(out, 0, -1) if out.shape[0] == 3 else out
    half = 5
    core = (slice(48 - half, 48 + half), slice(48 - half, 48 + half))
    before = float(img[core + (1,)].sum())
    after = float(out[core + (1,)].sum())
    assert abs(after / before - 1.0) < 0.02, (after, before)


def test_refuses_unequalised_master(tmp_path):
    master = _write_master(tmp_path, _synthetic_rgb(), eqcfa=False)
    with pytest.raises(StackError, match="not CFA-equalised"):
        apply_services(master, ServiceOptions(local_bayes=True, local_bayes_device="cpu"))


def test_refuses_mono_master(tmp_path):
    mono = _synthetic_rgb()[..., 1]
    path = tmp_path / "mono.fits"
    header = fits.Header()
    header["EQCFA"] = True
    fits.PrimaryHDU(mono.astype(np.float32), header=header).writeto(path)
    with pytest.raises(StackError, match="not RGB"):
        apply_services(path, ServiceOptions(local_bayes=True, local_bayes_device="cpu"))


def test_refuses_master_without_stars(tmp_path):
    flat = np.full((128, 128, 3), 1200.0, np.float32)
    rng = np.random.default_rng(1)
    flat += rng.normal(0.0, 4.0, flat.shape).astype(np.float32)
    master = _write_master(tmp_path, flat)
    with pytest.raises(StackError, match="no stellar signal"):
        apply_services(master, ServiceOptions(local_bayes=True, local_bayes_device="cpu"))


def test_off_by_default(tmp_path):
    master = _write_master(tmp_path, _synthetic_rgb())
    result = apply_services(master, ServiceOptions())
    assert result.local_bayes is None
    assert "BAYESY" not in fits.getheader(master)


def test_direct_helper_reports_device_and_seconds(tmp_path):
    img = _synthetic_rgb()
    header = fits.Header()
    header["EQCFA"] = True
    out, audit = denoise_local_bayes(img, header, device="cpu")
    assert audit["device"] == "cpu"
    assert audit["seconds"] >= 0.0
    assert out.shape == img.shape


def test_autonomous_door_skips_loudly_instead_of_failing(tmp_path):
    """strict=False (the agent's setting): a bad precondition names itself, no raise."""
    master = _write_master(tmp_path, _synthetic_rgb(), eqcfa=False)
    result = apply_services(
        master,
        ServiceOptions(local_bayes=True, local_bayes_device="cpu",
                       local_bayes_strict=False),
    )
    assert result.local_bayes is not None and result.local_bayes.get("skipped") is True
    assert any("local_bayes skipped" in w for w in result.warnings), result.warnings
    # nothing changed, so the master is not rewritten at all: the skip lives in the
    # audit/warnings (a needless rewrite would touch mtime for no pixel change), and the
    # file can never claim a denoise it did not get.
    header = fits.getheader(master)
    assert "BAYESY" not in header


def test_nan_holes_are_a_state_not_a_value(tmp_path):
    """A real master carries a few hundred uncovered pixels; they must survive.

    Measured need: 372 NaN px in a real M45 master made np.median return NaN, so the
    service refused ("degenerate sky") and the noise metric collapsed to NaN.
    """
    img = _synthetic_rgb()
    holes = np.zeros(img.shape[:2], bool)
    holes[10:16, 10:16] = True                     # a patch of uncovered pixels
    img[holes] = np.nan
    master = _write_master(tmp_path, img)

    result = apply_services(master, ServiceOptions(local_bayes=True,
                                                  local_bayes_device="cpu"))
    assert result.local_bayes is not None and not result.local_bayes.get("skipped")
    assert np.isfinite(result.local_bayes["noise_ratio"])

    out = fits.getdata(master).astype(np.float32)
    out = np.moveaxis(out, 0, -1) if out.shape[0] == 3 else out
    assert np.isnan(out[holes]).all()              # the NaN pattern is preserved
    assert np.isfinite(out[~holes]).all()
