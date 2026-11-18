"""CLI SPCC tests: the calibrated RGB must actually be written, and the
SPCC header card must be honest — APPLIED only when pixels change, SKIPPED
otherwise (mono input, identity gains, or calibration failure)."""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS


def _wcs_header():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [100.0, 30.0]
    w.wcs.crpix = [50.0, 50.0]
    w.wcs.cdelt = [-0.005, 0.005]
    return w.to_header()


def _write_fits(path, data, extra_header=None):
    hdr = fits.Header(_wcs_header())
    if extra_header:
        hdr.update(extra_header)
    fits.PrimaryHDU(data=data, header=hdr).writeto(path, overwrite=True)


def _run_spcc(tmp_path, src):
    from astrostack.cli_advanced import main as adv_main

    out = tmp_path / "out.fits"
    rc = adv_main(["spcc", str(src), "-o", str(out)])
    return rc, out


def test_spcc_mono_input_skipped_and_preserved(tmp_path):
    data = np.linspace(100.0, 900.0, 32 * 32).reshape(32, 32).astype(np.float32)
    src = tmp_path / "mono.fits"
    _write_fits(src, data)

    rc, out = _run_spcc(tmp_path, src)

    assert rc == 0
    with fits.open(out) as hdul:
        assert hdul[0].header.get("SPCC") == "SKIPPED"
        np.testing.assert_array_equal(hdul[0].data, data)


def test_spcc_applies_calibrated_rgb(tmp_path, monkeypatch):
    """The command must consume PhotometricCalibrationResult.rgb (the
    calibrated image) — previously it read a non-existent .calibrated_rgb
    and wrote the input unchanged while stamping APPLIED."""
    from astrostack import photometric_calib as pcb

    rng = np.random.default_rng(0)
    rgb_hwc = rng.uniform(50.0, 800.0, (24, 32, 3)).astype(np.float32)
    src = tmp_path / "rgb.fits"
    _write_fits(src, np.transpose(rgb_hwc, (2, 0, 1)))  # channels-first

    gains = (1.2, 1.0, 0.8)
    calibrated = rgb_hwc * np.array(gains, dtype=np.float32)

    def fake_calibration(rgb, wcs, **kwargs):
        return pcb.PhotometricCalibrationResult(
            rgb=calibrated,
            gains=gains,
            offsets=(0.0, 0.0, 0.0),
            n_matches=25,
            n_outliers_removed=2,
            r_squared=(0.95, 0.93),
            method="photometric_gaia",
        )

    monkeypatch.setattr(pcb, "photometric_color_calibration", fake_calibration)

    rc, out = _run_spcc(tmp_path, src)

    assert rc == 0
    with fits.open(out) as hdul:
        assert hdul[0].header.get("SPCC") == "APPLIED"
        expected = np.transpose(calibrated, (2, 0, 1))
        np.testing.assert_allclose(hdul[0].data, expected, rtol=1e-6)


def test_spcc_identity_result_skipped_and_preserved(tmp_path, monkeypatch):
    from astrostack import photometric_calib as pcb

    rng = np.random.default_rng(1)
    rgb_hwc = rng.uniform(50.0, 800.0, (16, 16, 3)).astype(np.float32)
    src = tmp_path / "rgb_id.fits"
    _write_fits(src, np.transpose(rgb_hwc, (2, 0, 1)))

    def fake_calibration(rgb, wcs, **kwargs):
        return pcb.PhotometricCalibrationResult(
            rgb=rgb.copy(),  # no change → not truly applied
            gains=(1.0, 1.0, 1.0),
            offsets=(0.0, 0.0, 0.0),
            n_matches=12,
            n_outliers_removed=0,
            r_squared=(0.0, 0.0),
            method="gray_world",
        )

    monkeypatch.setattr(pcb, "photometric_color_calibration", fake_calibration)

    rc, out = _run_spcc(tmp_path, src)

    assert rc == 0
    with fits.open(out) as hdul:
        assert hdul[0].header.get("SPCC") == "SKIPPED"
        np.testing.assert_array_equal(
            hdul[0].data, np.transpose(rgb_hwc, (2, 0, 1))
        )


def test_spcc_calibration_failure_skipped(tmp_path, monkeypatch):
    from astrostack import photometric_calib as pcb

    rng = np.random.default_rng(2)
    rgb_hwc = rng.uniform(50.0, 800.0, (16, 16, 3)).astype(np.float32)
    src = tmp_path / "rgb_fail.fits"
    _write_fits(src, np.transpose(rgb_hwc, (2, 0, 1)))

    def boom(rgb, wcs, **kwargs):
        raise RuntimeError("Gaia query exploded")

    monkeypatch.setattr(pcb, "photometric_color_calibration", boom)

    rc, out = _run_spcc(tmp_path, src)

    assert rc == 0
    with fits.open(out) as hdul:
        assert hdul[0].header.get("SPCC") == "SKIPPED"
        np.testing.assert_array_equal(
            hdul[0].data, np.transpose(rgb_hwc, (2, 0, 1))
        )


def test_spcc_stamps_pccfallback_and_method(tmp_path):
    """Auto-PCC (card 65 / AP-5): the master records WHICH engine ran and
    why it was not a clean v2 — whatever the policy decides on this field."""
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:64, 0:64]
    img = 1200 + rng.normal(0, 30, (64, 64))
    for cy, cx in ((16, 16), (48, 40)):
        img = img + 3000 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0))
    data = np.stack([img] * 3).astype(np.float32)  # channels-first (3, H, W)
    src = tmp_path / "stars.fits"
    _write_fits(src, data)
    rc, out = _run_spcc(tmp_path, src)
    assert rc == 0
    with fits.open(out) as hd:
        hdr = hd[0].header
    assert "PCCFALLBACK" in hdr, "the decision must be stamped, whatever it was"
    assert hdr["PCCFALLBACK"] != ""
    assert "SPCCMETHOD" in hdr
    if hdr["SPCC"] == "APPLIED" and hdr["PCCFALLBACK"] == "NONE":
        assert hdr["SPCCMETHOD"] == "photometric_spcc_v2", \
            "a clean stamp may only accompany a clean v2"
