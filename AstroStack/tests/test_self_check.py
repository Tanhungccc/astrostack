"""Card 67 / AP-8: the end-of-chain self-check — broken masters refused loudly.

Pure policy pins (every refusal reason) + pilot wiring (the verdict reaches
the header, the audit, and the run outcome).  Thresholds with a provisional
source (FWHM_REGRESSION, DELTA_E_REFUSE — the AP-8 acceptance run) are
pinned here so any change has to pass through this file deliberately.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.io import fits

from astrostack.qc.self_check import (
    DELTA_E_REFUSE,
    FWHM_REGRESSION,
    NAN_MAJORITY,
    SelfCheckEvidence,
    self_check,
)


# ------------------------------------------------------------- pure policy


def test_every_refusal_reason_is_pinned():
    cases = (
        (SelfCheckEvidence(nan_fraction=NAN_MAJORITY + 0.01,
                           peak_sky_ratio=10.0), "nan_majority"),
        (SelfCheckEvidence(peak_sky_ratio=0.0), "no_stellar_signal"),
        (SelfCheckEvidence(peak_sky_ratio=1.5), "no_stellar_signal"),
        (SelfCheckEvidence(peak_sky_ratio=10.0, n_stars=0), "no_stars_detected"),
        (SelfCheckEvidence(peak_sky_ratio=10.0, sat_fraction=0.9),
         "saturation_majority"),
        (SelfCheckEvidence(peak_sky_ratio=10.0, fwhm_px=5.0, session_fwhm_px=3.0),
         "fwhm_regression"),
        (SelfCheckEvidence(peak_sky_ratio=10.0, delta_e_sky=DELTA_E_REFUSE + 0.5),
         "sky_colour_drift"),
        (SelfCheckEvidence(peak_sky_ratio=10.0, content_range=0.0),
         "degenerate_content"),
    )
    for ev, prefix in cases:
        v = self_check(ev)
        assert not v.ok, (ev,)
        assert any(r.startswith(prefix) for r in v.reasons), (prefix, v.reasons)


def test_a_healthy_measurement_passes_with_no_reasons():
    v = self_check(SelfCheckEvidence(
        nan_fraction=0.0, peak_sky_ratio=13.55, n_stars=279,
        sat_fraction=0.001, fwhm_px=3.43, session_fwhm_px=3.40,
        delta_e_sky=0.255,
    ))
    assert v.ok and not v.reasons, v


def test_checks_the_evidence_cannot_support_are_skipped_not_guessed():
    # no session anchor -> no FWHM refusal; unmeasurable values -> warnings
    v = self_check(SelfCheckEvidence(
        peak_sky_ratio=10.0, fwhm_px=99.0, session_fwhm_px=None,
        delta_e_sky=None,
    ))
    assert v.ok, "an anchor-less FWHM must never refuse"
    assert any(w.startswith("fwhm_regression_check_skipped")
               for w in v.warnings), v.warnings
    assert any(w.startswith("delta_e_unmeasured") for w in v.warnings)


def test_state_only_subset_for_post_processed_artifacts():
    """Card 70: the real Helix finish state (pedestal 0.033 ADU, stars
    visibly present but linear metrics misfire — beauty reads 0 stars,
    delta_E 78) must PASS the subset, and the all-zero artifact must still
    be caught (the day-one win)."""
    v = self_check(SelfCheckEvidence(
        nan_fraction=0.0, sat_fraction=0.0, content_range=5000.0),
        state_only=True)
    assert v.ok, v
    v2 = self_check(SelfCheckEvidence(content_range=0.0), state_only=True)
    assert not v2.ok
    assert any(r.startswith("degenerate_content") for r in v2.reasons)
    v3 = self_check(SelfCheckEvidence(nan_fraction=0.9, content_range=5000.0),
                    state_only=True)
    assert any(r.startswith("nan_majority") for r in v3.reasons)


def test_fwhm_regression_bound_is_exactly_the_pinned_value():
    v = self_check(SelfCheckEvidence(
        peak_sky_ratio=10.0, fwhm_px=3.4 * FWHM_REGRESSION * 1.001,
        session_fwhm_px=3.4))
    assert not v.ok
    v2 = self_check(SelfCheckEvidence(
        peak_sky_ratio=10.0, fwhm_px=3.4 * FWHM_REGRESSION * 0.999,
        session_fwhm_px=3.4))
    assert v2.ok


# ----------------------------------------------------------------- wiring


def _session(tmp_path, n=4, *, stars=True, seed=17):
    rng = np.random.default_rng(seed)
    session = tmp_path / "in"
    session.mkdir()
    yy, xx = np.mgrid[0:96, 0:96]
    frames = []
    for i in range(n):
        arr = 1200 + rng.normal(0, 30, (96, 96))
        if stars:
            for cy, cx in ((24, 30), (48, 60), (70, 20)):
                arr = arr + 2500 * np.exp(
                    -(((yy - cy) ** 2 + (xx - cx) ** 2) / 6.0))
        hdu = fits.PrimaryHDU(data=arr.clip(0, 65535).astype(np.uint16))
        hdu.header["BAYERPAT"] = "GRBG"
        p = session / f"f_{i:03d}.fit"
        hdu.writeto(p, overwrite=True)
        frames.append(p)
    return frames


def _analysis(paths) -> dict:
    return {
        "n_files": len(paths), "n_lights": len(paths), "mean_star_count": 5,
        "median_snr": 20.0, "mean_quality": 60.0,
        "quality_scores": [60.0] * len(paths),
        "files": [{"filter": None} for _ in paths],
        "dithered": True, "dtype": "float32", "exposures": [1.0],
        "shape": (96, 96), "has_lights": True,
    }


def _run(frames, out, **kw):
    from astrostack.ai.agent import recommend_config
    from astrostack.pilot.run import run

    rec = dict(recommend_config(_analysis(frames)))
    rec["quality_threshold"] = 0.0  # pin the M4a gate off — not under test here
    kw.setdefault("analysis", _analysis(frames))
    kw.setdefault("recommendation", rec)
    kw.setdefault("pinned", {"quality_threshold"})
    kw.setdefault("overwrite", True)
    return run(frames, out, **kw)


def test_a_good_master_is_stamped_ok_and_the_summary_says_so(tmp_path):
    frames = _session(tmp_path, stars=True)
    res = _run(frames, tmp_path / "good.fits")
    assert res.self_check["ok"], res.self_check
    with fits.open(tmp_path / "good.fits") as hd:
        assert hd[0].header["SELFCHK"] == "OK"
    assert "self-check=OK" in res.summary()


def test_a_broken_master_is_refused_loudly_with_the_reasons(tmp_path):
    frames = _session(tmp_path, stars=False)
    out = tmp_path / "broken.fits"
    with pytest.raises(Exception) as excinfo:
        _run(frames, out)
    msg = str(excinfo.value)
    assert "self-check REFUSED" in msg, msg
    assert "no_stellar_signal" in msg, msg
    # the evidence is kept: the master exists, stamped, and the audit records
    assert out.exists()
    with fits.open(out) as hd:
        assert hd[0].header["SELFCHK"] == "REFUSED"
    doc = json.loads(
        (tmp_path / "broken.plan.json").read_text(encoding="utf-8"))
    assert doc["self_check"]["ok"] is False
    assert doc["self_check"]["reasons"]


def test_record_policy_keeps_the_run_result_instead_of_raising(tmp_path):
    frames = _session(tmp_path, stars=False)
    res = _run(frames, tmp_path / "kept.fits", on_self_check="record")
    assert res.self_check["ok"] is False
    assert "self-check=REFUSED" in res.summary()
