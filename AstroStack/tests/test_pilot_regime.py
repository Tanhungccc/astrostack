"""Card 141 (AP-20 M1): the regime measurement layer.

The golden vectors are the REAL measured headers of two Seestar S30 Pro
sessions (Helix LP and M45 IRCUT, 2026-07/08) — a regime layer validated on
invented headers would be an invented regime.  The rule the card exists to
enforce: classify only where a named rule exists, and never let an
unmeasured axis read as a measurement.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from astrostack.pilot.regime import (
    FILTER_CLASSES,
    fold_outcome,
    infer_regime,
    regime_key,
)

# --- the measured real sessions (card 141 §1) ------------------------------
HELIX_LP_HEADER = {
    "BAYERPAT": "GRBG", "EXPTIME": 10.0, "FILTER": "LP",
    "TELESCOP": "S30 Pro_98338f53", "SITELAT": 13.7191, "SITELONG": 109.213,
    "GAIN": 200, "FOCALLEN": 160.0, "OBJECT": "NGC 7293", "IMAGETYP": "Light",
    "XBINNING": 1, "EQMODE": 1, "XPIXSZ": 2.9, "YPIXSZ": 2.9,
}
HELIX_LP_ANALYSIS = {
    "exposures": [10.0] * 3, "high_noise": True, "dithered": False,
    "mean_star_count": 30, "median_snr": 2.96, "median_fwhm": 2.95,
    "shape": [3840, 2160], "has_flat": False, "has_dark": False,
    "has_bias": False,
    "files": [{"filter": "LP"}, {"filter": "LP"}, {"filter": "LP"}],
}
M45_HEADER = dict(HELIX_LP_HEADER, FILTER="IRCUT", OBJECT="M 45")


def test_golden_vector_helix_lp_regime():
    r = infer_regime(HELIX_LP_HEADER, HELIX_LP_ANALYSIS)
    assert r["sensor"] == "osc_cfa"
    assert r["bayer_pattern"] == "GRBG"
    assert r["band"] == "broadband_lp"          # Seestar LP = broadband + LP cut
    assert r["filters"] == ["LP"]
    assert r["exposure_s_min"] == r["exposure_s_max"] == 10.0
    assert r["mixed_exposures"] is False
    assert r["high_noise"] is True              # agent.py:372 rule
    assert r["dither"] == "header-claim:no"     # a CLAIM, labelled as such
    assert r["has_flat"] is False               # smartscope: no flat (AP-20 §1)
    assert r["telescope"] == "S30 Pro_98338f53"
    assert r["eqmode_raw"] == 1                 # raw, deliberately unmapped
    assert r["star_density_per_mpx"] == pytest.approx(30 / 8.2944, abs=0.01)
    # the axes no measurement can decide yet stay honestly unknown
    assert r["sky_limited"] == "unknown"
    assert r["field_rotation"] == "unknown"
    # every axis names its source
    for axis in ("sensor", "band", "exposure", "high_noise", "dither",
                 "crowding"):
        assert r["sources"][axis]


M45_ANALYSIS = dict(HELIX_LP_ANALYSIS,
                    files=[{"filter": "IRCUT"}] * 3)


def test_golden_vector_m45_ircut_is_broadband():
    r = infer_regime(M45_HEADER, M45_ANALYSIS)
    assert r["band"] == "broadband"
    assert r["filters"] == ["IRCUT"]


def test_filter_classes_are_rules_as_data_and_unknown_is_never_guessed():
    # the shipped dual-narrowband filters (the lookup is uppercase-keyed)
    for name in ("L-eXtreme", "SV220", "HaOIII", "ALP-T"):
        assert FILTER_CLASSES[name.upper()] == "dual_band"
    assert FILTER_CLASSES["HA"] == "narrowband"
    assert FILTER_CLASSES["LP"] == "broadband_lp"
    # an unlisted filter is unknown — never silently "broadband"
    r = infer_regime(dict(HELIX_LP_HEADER, FILTER="SomethingElse"), {})
    assert r["band"] == "unknown"
    # two filters in one session = its own class, not one of them
    r2 = infer_regime(HELIX_LP_HEADER,
                      {"files": [{"filter": "LP"}, {"filter": "Ha"}]})
    assert r2["band"] == "mixed"


def test_mono_session_reads_mono_and_no_bayer_pattern():
    h = {k: v for k, v in HELIX_LP_HEADER.items()
         if k not in ("BAYERPAT",)}
    r = infer_regime(h, {})
    assert r["sensor"] == "mono"
    assert r["bayer_pattern"] is None
    # no header at all is "unknown", not "mono"
    assert infer_regime({}, {})["sensor"] == "unknown"


def test_dither_is_a_header_claim_not_a_measurement():
    assert infer_regime(HELIX_LP_HEADER, {"dithered": True})["dither"] == (
        "header-claim:yes")
    assert infer_regime(HELIX_LP_HEADER, {})["dither"] == "unknown"


def test_mixed_exposures_are_flagged():
    an = dict(HELIX_LP_ANALYSIS, exposures=[10.0, 10.0, 30.0])
    r = infer_regime(HELIX_LP_HEADER, an)
    assert r["mixed_exposures"] is True
    assert (r["exposure_s_min"], r["exposure_s_max"]) == (10.0, 30.0)


def test_regime_key_is_stable_and_ignores_the_camera_serial():
    a = infer_regime(HELIX_LP_HEADER, HELIX_LP_ANALYSIS)
    # same regime, different camera serial / gain -> same corpus bucket
    b = infer_regime(dict(HELIX_LP_HEADER, TELESCOP="S30 Pro_OTHER",
                          GAIN=100), HELIX_LP_ANALYSIS)
    assert regime_key(a) == regime_key(b)
    assert regime_key(a) == "osc_cfa|broadband_lp|10s|noflat|noise"
    # a different filter or exposure is a DIFFERENT regime
    c = infer_regime(M45_HEADER, M45_ANALYSIS)
    assert regime_key(c) != regime_key(a)
    d = infer_regime(HELIX_LP_HEADER, dict(HELIX_LP_ANALYSIS,
                                           exposures=[10.0, 30.0]))
    assert regime_key(d).endswith("|var|noflat|noise")


def test_fold_outcome_reads_the_measured_block_and_the_warm_map():
    self_check = {
        "ok": True,
        "measured": {"fwhm_px": 3.43, "n_stars": 279, "peak_sky_ratio": 13.13,
                     "sky_level": 1201.5, "bg_gradient_pct": 0.4,
                     "delta_e_sky": 0.0795, "hot_residue": 2},
    }
    outcome = fold_outcome(
        infer_regime(HELIX_LP_HEADER, HELIX_LP_ANALYSIS),
        {"REGMETH": "PHASE", "REGMODEL": "STAR", "STACKMTH": "SIGMA-CLIP",
         "NSTACK": 19},
        self_check, {"n_sites": 845, "density": 1.0e-4},
        {"dropped": [{"name": "x"}]},
    )
    assert outcome["fwhm_px"] == 3.43
    assert outcome["delta_e_sky"] == 0.0795
    assert outcome["warm_sites"] == 845
    assert outcome["regmodel"] == "STAR"
    assert outcome["frames_dropped"] == 1
    assert outcome["self_check_ok"] is True
    assert outcome["regime_key"] == "osc_cfa|broadband_lp|10s|noflat|noise"
    # a missing self-check is None, not a guess
    empty = fold_outcome({}, {}, None, None)
    assert empty["fwhm_px"] is None and empty["warm_sites"] is None


def test_run_writes_regime_and_outcome_into_the_audit(tmp_path: Path):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_pilot_run import _grbg_session

    from astrostack.pilot.run import run

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frames = _grbg_session(frames_dir, n=5)
    res = run(frames, tmp_path / "out.fits", overwrite=True)

    reg = res.regime
    assert reg is not None and "error" not in reg
    assert reg["sensor"] == "osc_cfa"          # the synthetic frames are GRBG
    assert reg["band"] == "unknown"            # no FILTER key -> never guessed
    assert reg["sources"]["band"]
    out = res.outcome
    assert out is not None and "error" not in out
    assert out["regime_key"].startswith("osc_cfa|unknown|")
    assert out["self_check_ok"] is True
    # the audit schema carries the corpus triple: (regime, plan, outcome)
    audit = json.loads(Path(res.audit).read_text(encoding="utf-8"))
    assert set(audit["regime"]) == set(reg)
    assert set(audit["outcome"]) == set(out)
    assert "plan" in audit


def test_m2_regime_policies_and_merge_order():
    """AP-20 M2: verify each regime + deterministic merge order + EQMODE case."""
    from astrostack.pilot.regime import (
        CROWDING_MIN_DENSITY,
        is_alt_az,
        resolve_regime_policy,
    )

    assert is_alt_az(0) is True
    assert is_alt_az("AltAz") is True
    assert is_alt_az("ALTAZ") is True
    assert is_alt_az("alt-az") is True
    assert is_alt_az(1) is False
    assert is_alt_az("EQ") is False
    assert is_alt_az(None) is False

    # broadband_lp
    lp = resolve_regime_policy(infer_regime(HELIX_LP_HEADER, HELIX_LP_ANALYSIS))
    assert "broadband_lp" in lp.active_tags
    assert lp.service_overrides["finish_scnr"] == 0.6

    # narrowband on OSC
    nb_r = infer_regime(
        dict(HELIX_LP_HEADER, FILTER="Ha"),
        dict(HELIX_LP_ANALYSIS, files=[{"filter": "Ha"}]),
    )
    nb = resolve_regime_policy(nb_r)
    assert nb.plan_overrides["cfa_split"] is True
    assert nb.plan_overrides["equalize_cfa"] is False
    assert nb.plan_overrides["quality_threshold_max"] == 0.0
    assert nb.service_overrides["finish_scnr"] == 0.0

    # dual_band + crowding + alt_az merged deterministically
    db_r = infer_regime(
        dict(HELIX_LP_HEADER, FILTER="L-eXtreme", EQMODE="AltAz"),
        dict(
            HELIX_LP_ANALYSIS,
            files=[{"filter": "L-eXtreme"}],
            mean_star_count=int(CROWDING_MIN_DENSITY * 10),
        ),
    )
    db = resolve_regime_policy(db_r)
    assert db.active_tags == ("dual_band", "crowding", "alt_az")
    assert db.plan_overrides["cfa_split"] is False
    assert db.plan_overrides["registration"] == "star"
    assert db.plan_overrides["deconv"] is None
    assert db.service_overrides["finish_scnr"] == 0.0
    assert db.service_overrides["crop_edges"] is True

    # unknown / mixed fallback
    unk = resolve_regime_policy({"sensor": "osc_cfa", "band": "unknown"})
    assert unk.active_tags == ("fallback:unknown",)
    assert unk.plan_overrides == {}
    mix = resolve_regime_policy({"sensor": "osc_cfa", "band": "mixed"})
    assert mix.active_tags == ("fallback:mixed",)
    assert mix.plan_overrides == {}


def test_m2_plan_for_respects_user_pins_and_records_regime_provenance():
    """AP-20 M2: user pin always wins; unpinned overrides record regime:<key>."""
    from astrostack.ai.agent import recommend_config
    from astrostack.pilot.run import plan_for

    nb_an = dict(
        HELIX_LP_ANALYSIS,
        n_lights=12,
        files=[{"filter": "Ha"}] * 12,
    )
    nb_reg = infer_regime(dict(HELIX_LP_HEADER, FILTER="Ha"), nb_an)
    rec = dict(recommend_config(nb_an))
    rec["registration"] = "translation"
    rec["quality_threshold"] = 50.0
    rec["cfa_split"] = False
    rec["equalize_cfa"] = True
    p_free = plan_for(nb_an, recommendation=rec, regime=nb_reg)
    assert p_free.cfa_split.value is True
    assert p_free.cfa_split.source == f"regime:{regime_key(nb_reg)}"
    assert p_free.equalize_cfa.value is False
    assert p_free.quality_threshold.value == 0.0

    # Pinned cfa_split and quality_threshold must NOT be overridden by regime
    p_pin = plan_for(
        nb_an,
        recommendation=rec,
        regime=nb_reg,
        pinned={"cfa_split", "quality_threshold"},
    )
    assert p_pin.cfa_split.value is False
    assert p_pin.cfa_split.source == "user pin"
    assert p_pin.quality_threshold.value == 50.0
    assert p_pin.quality_threshold.source == "user pin"


def test_m3_verify_regime_outcome():
    """AP-20 M3: pure verification against regime acceptance bands."""
    from astrostack.pilot.regime import verify_regime_outcome

    reg = infer_regime(HELIX_LP_HEADER, HELIX_LP_ANALYSIS)
    ok_v = verify_regime_outcome(
        reg,
        None,
        {
            "ok": True,
            "measured": {
                "nan_fraction": 0.0,
                "peak_sky_ratio": 10.0,
                "delta_e_sky": 0.2,
                "n_stars": 50,
            },
        },
    )
    assert ok_v.ok is True and ok_v.failed_axes == ()

    bad_v = verify_regime_outcome(
        reg,
        None,
        {
            "ok": True,
            "measured": {
                "nan_fraction": 0.0,
                "peak_sky_ratio": 1.1,
                "delta_e_sky": 3.5,
                "n_stars": 2,
            },
        },
    )
    assert bad_v.ok is False
    assert set(bad_v.failed_axes) == {"low_peak_sky", "delta_e_sky_high", "low_n_stars"}


def test_m4_bounded_auto_retry_respects_cap_and_pins(tmp_path, monkeypatch):
    """AP-20 M4: bounded retry runs at most max_retries, stops on pin, never loops."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_pilot_run import _grbg_session, _analysis, _rec_no_quality_gate
    from astrostack.pilot.run import run
    from astrostack.pilot.regime import VerifyVerdict

    frames = _grbg_session(tmp_path, n=4)
    an = _analysis(frames)
    rec = _rec_no_quality_gate(frames)
    rec["registration"] = "translation"

    # Case 1: M3 fails once then passes after M4 switches registration_model -> star
    calls = [0]

    def fake_verify_pass_on_second(regime, outcome, sc):
        calls[0] += 1
        if calls[0] == 1:
            return VerifyVerdict(False, ("low_peak_sky",), ("peak_sky_ratio=1.1",))
        return VerifyVerdict(True, (), ())

    monkeypatch.setattr("astrostack.pilot.regime.verify_regime_outcome", fake_verify_pass_on_second)
    res = run(
        frames,
        tmp_path / "m4_ok.fits",
        analysis=an,
        recommendation=rec,
        overwrite=True,
        on_self_check="record",
        max_retries=1,
    )
    hist = res.engine_facts.get("retry_history", [])
    assert len(hist) == 1
    assert hist[0]["action"] == "switch_reg_star"

    # Case 2: blocked by user pin -> 0 retries, retry_stopped_reason == retry_blocked_by_pin
    monkeypatch.setattr(
        "astrostack.pilot.regime.verify_regime_outcome",
        lambda r, o, s: VerifyVerdict(False, ("low_peak_sky",), ("peak_sky_ratio=1.1",)),
    )
    res_pin = run(
        frames,
        tmp_path / "m4_pin.fits",
        analysis=an,
        recommendation=rec,
        pinned={"registration_model"},
        overwrite=True,
        on_self_check="record",
        max_retries=1,
    )
    assert res_pin.engine_facts.get("retry_history") is None
    assert res_pin.engine_facts.get("retry_stopped_reason") == "retry_blocked_by_pin"

    # Case 3: always fails -> stops at max_retries_reached (cap=1), never infinite
    res_cap = run(
        frames,
        tmp_path / "m4_cap.fits",
        analysis=an,
        recommendation=rec,
        overwrite=True,
        on_self_check="record",
        max_retries=1,
    )
    assert len(res_cap.engine_facts.get("retry_history", [])) == 1
    assert res_cap.engine_facts.get("retry_stopped_reason") == "max_retries_reached"