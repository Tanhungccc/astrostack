"""Auto-PCC (card 65 / AP-5): the policy, its stamps, and EVERY fallback reason.

Headless: the engines are stubs; what is pinned is the DECISION (which
engine, which ``PCCFALLBACK`` reason) and that the reason survives all the
way into the returned result.  The gates themselves use the real
``measure_star_integrity`` (star field vs flat) and a stubbed catalog
readiness, so the integrity gate is exercised end to end.
"""
from __future__ import annotations

import numpy as np
import pytest
from astropy.wcs import WCS

from astrostack.celestial.calib.auto_pcc import auto_pcc, decide_auto_pcc


# ---------------------------------------------------------------- policy


def test_policy_pins_every_fallback_reason():
    cases = (
        # (integrity_ok, readiness) -> (engine, reason-prefix)
        (False, "ok", "photometric_spcc_v1", "no_stellar_signal"),
        (True, "uncovered", "photometric_spcc_v1", "catalog_uncovered"),
        (True, "insufficient_stars", "photometric_spcc_v1",
         "catalog_insufficient_stars"),
        # a NEW readiness label must never pass the gate by accident
        (True, "something_new", "photometric_spcc_v1", "catalog_something_new"),
        (True, "ok", "spcc_v2", None),
    )
    for ok, readiness, engine, prefix in cases:
        d = decide_auto_pcc(
            integrity_ok=ok, integrity_detail="peak/sky=13.55",
            readiness=readiness, readiness_detail="42 stars within cone",
        )
        assert d.engine == engine, (ok, readiness, d)
        if prefix is None:
            assert d.reason is None
        else:
            assert d.reason.startswith(prefix), (readiness, d.reason)


# ---------------------------------------------------------------- helpers


def _wcs():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [100.0, 30.0]
    w.wcs.crpix = [64, 64]
    w.wcs.cdelt = [-0.005, 0.005]
    return w


def _star_rgb():
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:128, 0:128]
    img = 1200 + rng.normal(0, 30, (128, 128))
    for cy, cx in ((30, 30), (90, 95), (60, 25)):
        img = img + 3000 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0))
    return np.stack([img] * 3, axis=-1).astype(np.float32)


def _flat_rgb():
    rng = np.random.default_rng(8)
    return np.stack(
        [1200 + rng.normal(0, 30, (128, 128))] * 3, axis=-1
    ).astype(np.float32)


def _result(rgb, method, fallback_reason=None, white_ref=None):
    from astrostack.photometric_calib import (
        PCCProvenance,
        PhotometricCalibrationResult,
    )

    return PhotometricCalibrationResult(
        rgb=rgb, gains=(1.0, 1.0, 1.0), offsets=(0.0, 0.0, 0.0),
        n_matches=1, n_outliers_removed=0, r_squared=(0.0, 0.0),
        method=method, fallback_reason=fallback_reason,
        provenance=PCCProvenance(
            engine="spcc_v2" if method == "photometric_spcc_v2" else method,
            fallback_reason=fallback_reason, white_ref=white_ref),
    )


@pytest.fixture()
def engines(monkeypatch):
    """Stub BOTH engines; record which ran and with what parameters."""
    calls = {"v2": [], "v1": []}

    def fake_v2(rgb, wcs, **kw):
        calls["v2"].append(kw)
        return _result(rgb, "photometric_spcc_v2", white_ref="teff:6500")

    def fake_v1(rgb, wcs, **kw):
        calls["v1"].append(kw)
        return _result(rgb, "photometric_spcc_v1")

    import astrostack.celestial.calib.pcc_v2 as v2mod
    import astrostack.photometric_calib as v1mod

    monkeypatch.setattr(v2mod, "photometric_color_calibration_v2", fake_v2)
    monkeypatch.setattr(v1mod, "photometric_color_calibration", fake_v1)
    return calls


def _readiness(monkeypatch, label, detail="42 stars within cone"):
    import astrostack.celestial.catalog_provider as cp

    class Pre:
        readiness = label

    def fake(provider, ra, dec, radius, mag_limit=None, min_stars=20):
        pre = Pre()
        pre.detail = detail
        return pre

    monkeypatch.setattr(cp, "assess_catalog_readiness", fake)


# ---------------------------------------------------------------- dispatch


def test_clean_v2_dispatches_v2_with_no_stamp(engines, monkeypatch):
    _readiness(monkeypatch, "ok")
    res = auto_pcc(_star_rgb(), _wcs())
    assert engines["v2"] and not engines["v1"]
    assert res.method == "photometric_spcc_v2"
    assert res.fallback_reason is None, "a clean v2 must carry NO stamp"
    # the white reference was selected automatically and recorded
    assert res.provenance.white_ref == "teff:6500"


def test_flat_master_falls_back_to_v1_stamped_no_stellar_signal(engines, monkeypatch):
    """The real integrity gate on a star-free frame (card 47 signature)."""
    _readiness(monkeypatch, "ok")
    res = auto_pcc(_flat_rgb(), _wcs())
    assert engines["v1"] and not engines["v2"]
    assert res.fallback_reason.startswith("no_stellar_signal"), res.fallback_reason


def test_uncovered_field_falls_back_to_v1_stamped_catalog_uncovered(engines, monkeypatch):
    _readiness(monkeypatch, "uncovered", "no local Gaia coverage")
    res = auto_pcc(_star_rgb(), _wcs())
    assert engines["v1"] and not engines["v2"]
    assert res.fallback_reason.startswith("catalog_uncovered"), res.fallback_reason


def test_no_wcs_is_labelled_and_degrades_loudly(engines, monkeypatch):
    _readiness(monkeypatch, "ok")
    res = auto_pcc(_star_rgb(), None)
    assert not engines["v2"] and not engines["v1"], \
        "neither engine can run without WCS — the labelled fallback must"
    assert "wcs_unusable" in res.fallback_reason
    assert "star_wb" in res.method or "gray_world" in res.method


def test_inner_v2_fallback_reason_is_kept(engines, monkeypatch):
    """A v2 internal gate failure is more specific — the stamp must KEEP it."""
    _readiness(monkeypatch, "ok")

    import astrostack.celestial.calib.pcc_v2 as v2mod

    def fake_v2(rgb, wcs, **kw):
        return _result(rgb, "star_wb",
                       fallback_reason="too_few_phot_stars (3 < 20)")

    monkeypatch.setattr(v2mod, "photometric_color_calibration_v2", fake_v2)
    res = auto_pcc(_star_rgb(), _wcs())
    assert res.fallback_reason == "too_few_phot_stars (3 < 20)"


def test_policy_and_inner_reasons_combine(engines, monkeypatch):
    """Policy picked v1 (catalog uncovered) AND v1 fell back — both reasons."""
    _readiness(monkeypatch, "uncovered")

    import astrostack.photometric_calib as v1mod

    def fake_v1(rgb, wcs, **kw):
        return _result(rgb, "star_wb", fallback_reason="no catalog matches")

    monkeypatch.setattr(v1mod, "photometric_color_calibration", fake_v1)
    res = auto_pcc(_star_rgb(), _wcs())
    assert res.fallback_reason.startswith("catalog_uncovered"), res.fallback_reason
    assert "no catalog matches" in res.fallback_reason, \
        "the inner reason must be kept, never replaced"
