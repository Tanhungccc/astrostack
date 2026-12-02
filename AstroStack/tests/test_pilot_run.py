"""Card 51 M2 / roadmap AP-4: ``pilot.run`` is the plan's executor, not a second
opinion.

The parity bar in card 51 §5.2 is median |Δ| = 0.000 ADU between ``pilot.run`` and
the engine it is supposed to drive.  At unit level that means: given ONE plan, the
executor must add nothing, drop nothing and reroute nothing -- so the comparison is
``run(..., plan=P)`` against ``stack_fits(**to_stack_kwargs(P))`` on the same
frames, and the masters must come out bit-identical.  Anything else means the plan
is not actually what ran (which is the two-sources-of-truth bug M2 exists to end).

The real-data leg (pilot.run vs the ``astrostack stack`` CLI over 4 fields) is a
measurement, not a unit test: see
``reports/research_20261106/51_m2_parity_*.json`` produced by
scripts/ab_pilot_parity_20261116.py, and card 51 §5.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.errors import StackError
from astrostack.fits_stack import stack_fits
from astrostack.pilot.plan import DECISION_FIELDS, build_plan, to_stack_kwargs
from astrostack.pilot.run import (
    AUDIT_SUFFIX,
    analyze,
    audit_path_for,
    format_audit,
    plan_for,
    resolve_frames,
    run,
)

EXPTIME = 10.0


def _grbg_session(tmp_path: Path, n: int = 5, shape=(96, 96),
                  dither=(0, 2, -3, 1, 4, -2, 5)) -> list[Path]:
    """GRBG frames with compact stars shifted by a known integer dither.

    96x96 mosaic -> a 48x48 registration plane, which clears the hierarchical
    estimator's 32-superpixel floor (cfa.py:358) so registration really runs
    instead of being skipped -- a plan that never reaches the code it claims to
    configure is not evidence of parity.
    """
    h, w = shape
    stars = [(24, 30), (48, 60), (70, 20), (36, 78), (60, 44)]
    paths = []
    for i in range(n):
        dy = dx = 0
        if i < len(dither):
            dy, dx = dither[i], -dither[i]
        mosaic = np.full((h, w), 120.0, dtype=np.float32)
        for (y, x) in stars:
            yy, xx = y + dy, x + dx
            if 1 <= yy < h - 1 and 1 <= xx < w - 1:
                mosaic[yy - 1:yy + 2, xx - 1:xx + 2] += 4000.0
                mosaic[yy, xx] += 12000.0
        rng = np.random.default_rng(1000 + i)
        mosaic += rng.normal(0, 3.0, size=mosaic.shape).astype(np.float32)
        p = tmp_path / f"light_{i:02d}.fit"
        hdu = fits.PrimaryHDU(data=mosaic)
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.header["EXPTIME"] = EXPTIME
        hdu.header["IMAGETYP"] = "LIGHT"
        hdu.writeto(p, overwrite=True)
        paths.append(p)
    return paths


def _analysis(paths: list[Path]) -> dict:
    return {
        "n_files": len(paths), "n_lights": len(paths), "mean_star_count": 5,
        "median_snr": 20.0, "mean_quality": 60.0,
        "quality_scores": [60.0] * len(paths),
        "files": [{"filter": None} for _ in paths],
        "dithered": True, "dtype": "float32", "exposures": [EXPTIME],
        "shape": (96, 96), "has_lights": True,
    }


# --------------------------------------------------------------------- parity

def _rec_no_quality_gate(frames):
    """Card 64 / M4a: pin quality_threshold=0 ("keep all") for tests whose
    contract is EXECUTOR TRANSPARENCY — the quality gate legitimately drops
    frames when the plan says so, and these fixtures' fabricated analysis
    (mean_quality 55-60) does not match their synthetic frames' real scores.
    """
    from astrostack.ai.agent import recommend_config

    rec = dict(recommend_config(_analysis(frames)))
    rec["quality_threshold"] = 0.0
    return rec


def test_run_and_engine_agree_bit_for_bit_on_the_same_plan(tmp_path):
    """median AND max |Δ| = 0.000 ADU for one plan through both doors (§5.2).

    Both doors get the SAME kwargs including ``tile_mb``: what is under test is
    the executor -- ``run`` must add, drop and reroute nothing -- so anything that
    legitimately changes the engine's numerics (tile geometry, card 51 §5.3) has
    to be held equal.  An earlier version of this test overrode ``tile_mb`` on one
    side only, then chased a "discrepancy" that was really the tile-invariance
    defect, and asserted on a selection expression that subtracted nothing (it
    reported the SKY LEVEL, 119.8 ADU, as if it were a difference).
    """
    frames = _grbg_session(tmp_path)
    plan = plan_for(_analysis(frames),
                    recommendation=_rec_no_quality_gate(frames),
                    pinned={"quality_threshold"})
    kw = to_stack_kwargs(plan)

    via_run = tmp_path / "via_run.fits"
    via_engine = tmp_path / "via_engine.fits"

    res = run(frames, via_run, plan=plan, overwrite=True)
    stack_fits(input_paths=[str(f) for f in frames], output_path=str(via_engine),
               overwrite=True, **kw)

    a = np.asarray(fits.getdata(via_run), dtype=np.float64)
    b = np.asarray(fits.getdata(via_engine), dtype=np.float64)
    assert a.shape == b.shape
    # NaN is a STATE, not a value (card 48b / S22): uncovered border pixels are
    # legitimately NaN in BOTH masters, so parity means the NaN pattern matches
    # and every covered pixel is equal.  Difference first, then mask.
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    assert (nan_a == nan_b).all(), "the two doors disagree about coverage"
    d = np.abs(a - b)[~(nan_a | nan_b)]
    assert d.size > 1000
    assert float(np.median(d)) == 0.0, f"median |Δ| = {np.median(d)} ADU"
    assert float(np.max(d)) == 0.0, f"max |Δ| = {np.max(d)} ADU"
    finite = ~(nan_a | nan_b)
    corr = float(np.corrcoef(a[finite].ravel()[::7],
                             b[finite].ravel()[::7])[0, 1])
    assert corr == pytest.approx(1.0, abs=1e-12)
    assert res.n_frames == len(frames)


def test_tile_geometry_changes_pixels_tripwire_for_S27(tmp_path):
    """KNOWN DEFECT, asserted so that fixing it cannot pass unnoticed (§5.3).

    Same plan, same frames, only the tile geometry different — 1 tile versus 6.
    Original measurement (card 51 §5.3, equalise off): 1503 differing pixels,
    median |Δ| = 0.000 ADU, max |Δ| = 547.9 ADU.  Partial contributors measured
    then: ``virtual_dither=False`` removes 43 % of them (1503 -> 855),
    ``auto_exclude=False`` removes none, and ``combine="mean"`` is WORSE (2386
    pixels, max 817.6) — median robustness hides part of the effect, it does not
    cause it.

    New lead from card 54 (2026-11-16, same fixture, 5 frames, tile_rows 96 vs
    16): turning ``equalize_cfa`` on collapses the magnitude ~1000x while the
    *count* of differing pixels stays the same —

        equalize_cfa=False   6 differing px   max |Δ| = 1973.61 ADU
        equalize_cfa=True    5 differing px   max |Δ| =    1.85 ADU

    so the whole-frame per-class pass that equalisation forces is entangled with
    whatever makes the tiled accumulation order-dependent.  The obvious
    explanation — that ``normalize=addscale`` estimated its statistics per tile —
    was checked and is FALSE: ``_frame_stats`` reads the whole frame strided
    (fits_stack.py:344, step=8).  AP-21 must find the real mechanism; until then
    the median stays at 0.000 while star cores move, which is precisely why the
    Chronos gate may not be written in medians.

    Why this is not academic: AP-21 turns tile size into a RAM-budget knob, so a
    gate that looks only at the median would call that "no regression".  The
    assertion is therefore deliberately the opposite of parity: when the tiled
    engine becomes tile-invariant this test fails, and the correct response is to
    invert it to max |Δ| = 0 and close lesson S27.

    **S27 CLOSED (2026-11-18, card 61 §7)** — the trigger happened and the
    inversion below is the designed response.  Mechanism (measured, not
    guessed): with cosmetic repair OFF the 96-vs-16 diff was exactly 0 —
    the defect was ``_cosmetic_tile`` running on tile source WINDOWS whose
    border rows saw clamped neighbours instead of the real ones, so repair
    decisions changed with tile geometry (star cores: max 1252 ADU in the
    round-3 probe).  Fix: ``_COSMETIC_HALO = 2`` context on every registered
    source window (the same-colour median radius of ``cosmetic.py``'s K=8
    footprint), even-snapped so the Bayer phase holds.  The golden C1b
    sessions (single-tile) are bit-unchanged by the fix — only seam-context
    pixels were ever wrong.
    """
    frames = _grbg_session(tmp_path, n=4)
    plan = plan_for(_analysis(frames))
    kw = {k: v for k, v in to_stack_kwargs(plan).items()
          if k not in ("tile_mb", "equalize_cfa")}

    def spread(equalise: bool) -> tuple[int, float]:
        out_a, out_b = tmp_path / f"one_{equalise}.fits", tmp_path / f"six_{equalise}.fits"
        for geom, dest in ((96, out_a), (16, out_b)):
            stack_fits(input_paths=[str(f) for f in frames],
                       output_path=str(dest), overwrite=True,
                       tile_rows=geom, equalize_cfa=equalise, **kw)
        a = np.asarray(fits.getdata(out_a), dtype=np.float64)
        b = np.asarray(fits.getdata(out_b), dtype=np.float64)
        d = np.abs(a - b)
        d[~np.isfinite(d)] = np.nan
        return int((np.nan_to_num(d, nan=0.0) > 0).sum()), float(np.nanmax(d))

    n_off, max_off = spread(False)
    n_on, max_on = spread(True)

    # Inverted per this test's own contract (S27 closed): tile geometry is
    # now required to be pixel-identical, with equalise on AND off.
    for equalise, (n, max_d) in ((False, (n_off, max_off)),
                                 (True, (n_on, max_on))):
        assert n == 0 and max_d == 0.0, (
            f"tile_rows 96 vs 16 moved pixels (equalise={equalise}): "
            f"{n} px, max |Δ| = {max_d} — the cosmetic-halo contract is "
            "broken again (card 61 §7); find the window whose context is "
            "truncated before touching this assertion"
        )


def test_run_records_the_plan_that_produced_the_master(tmp_path):
    """The sidecar is the audit trail: every decision field, with its reason."""
    frames = _grbg_session(tmp_path, n=4)
    out = tmp_path / "master.fits"
    res = run(frames, out, analysis=_analysis(frames), overwrite=True, tile_mb=1)

    assert res.audit == audit_path_for(out) == out.with_suffix(AUDIT_SUFFIX)
    doc = json.loads(res.audit.read_text(encoding="utf-8"))
    plan_doc = doc["plan"]
    assert set(plan_doc) - {"deferred", "pinned"} == set(DECISION_FIELDS)
    for label in DECISION_FIELDS:
        assert plan_doc[label]["reason"], f"{label} decided without a reason"
        assert plan_doc[label]["evidence"], f"{label} decided without evidence"
    assert doc["engine_kwargs"]["registration_model"] in {
        "translation", "similarity", "star", "homography"}
    assert doc["frames"] == 4
    assert doc["seconds"] > 0


def test_engine_facts_are_read_back_not_invented(tmp_path):
    """A plan that says X while the header says Y is the silent-fallback bug.

    This test is also the pin for the key names: an earlier version asserted
    ``COMBINE``/``NORMALIZ``, keys ``stack_fits`` never wrote (the engine calls it
    ``STACKMTH`` and wrote nothing for normalization).  The writer now stamps
    ``NORMALIZ`` and the codes come from the writer's own table.
    """
    from astrostack.fits_stack import COMBINE_HEADER_CODES

    frames = _grbg_session(tmp_path, n=4)
    res = run(frames, tmp_path / "m.fits", analysis=_analysis(frames),
              overwrite=True, tile_mb=1)
    facts = res.engine_facts
    if res.plan.drizzle.value:
        assert facts["STACKMTH"] == "DRIZZLE"
    else:
        assert facts["STACKMTH"] == COMBINE_HEADER_CODES[res.plan.combine.value]
    assert facts["NORMALIZ"] == str(res.plan.normalize.value)
    assert facts["REGMODEL"] == str(res.plan.registration_model.value).upper()
    assert facts["NSTACK"] == res.n_frames
    assert facts["_shape"][0] == 3          # channels-first output contract
    assert facts["REGMETH"] and facts["WARPCON"]


def test_registration_gate_is_visible_in_the_run_result(tmp_path):
    """Cards 48b/49 stamped the gate into the header; the pilot must show it."""
    frames = _grbg_session(tmp_path, n=5)
    res = run(frames, tmp_path / "m.fits", analysis=_analysis(frames),
              recommendation=_rec_no_quality_gate(frames),
              pinned={"quality_threshold"},
              overwrite=True, tile_mb=1)
    regmeth = str(res.engine_facts["REGMETH"])
    assert regmeth.startswith("PHASE")      # translation route recorded
    assert "SUPPORT" in regmeth or res.plan.registration_model.value == "star"


def test_summary_line_carries_the_engine_verdict(tmp_path):
    frames = _grbg_session(tmp_path, n=4)
    res = run(frames, tmp_path / "m.fits", analysis=_analysis(frames),
              overwrite=True, tile_mb=1)
    s = res.summary()
    assert "frames" in s and "STACKMTH=" in s
    # The gate half of the line must never claim more than the header says.
    assert res.gate_claim in s


def test_gate_claim_never_invents_a_gate_that_the_header_does_not_report():
    """`registration_model=star` on the tiled route leaves the support gate inert.

    Measured 2026-11-16: ASTROSTACK_REG_GATE=on|off|warn gave bit-identical
    masters (peak/sky 18.70, 564 NaN) with REGMETH=PHASE and no SUPPORT.  A
    summary that printed ``gate=tiled`` there would be the same species of
    over-claim as ``finish=noise2astro`` beside a master nobody denoised.
    """
    from dataclasses import replace

    from astrostack.pilot.run import RunResult

    base = RunResult(plan=None, master=__import__("pathlib").Path("m.fits"),
                     audit=__import__("pathlib").Path("m.plan.json"), kwargs={},
                     n_frames=4, seconds=1.0,
                     engine_facts={"STACKMTH": "MEDIAN", "REGMODEL": "STAR",
                                   "REGMETH": "PHASE"})
    assert base.gate_claim == "gate=NOT_APPLIED(PHASE)"

    gated = replace(base, engine_facts={**base.engine_facts,
                                        "REGMETH": "PHASE+SUPPORT"})
    assert "SUPPORT" in gated.gate_claim

    fused = replace(base, engine_facts={**base.engine_facts, "REGMETH": "PHASE",
                                        "REGGATE": "PROBE+SUPPORT", "ENGINE": "fused"})
    assert fused.gate_claim == "gate=PROBE+SUPPORT"
    assert "route=fused" in fused.summary()


# ------------------------------------------------------------- loud refusals

def test_no_frames_raises_instead_of_stacking_nothing(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(StackError, match="no FITS frames"):
        run(empty, tmp_path / "m.fits")


def test_unknown_calibration_key_raises_instead_of_being_dropped(tmp_path):
    frames = _grbg_session(tmp_path, n=3)
    with pytest.raises(StackError, match="calibration keys"):
        run(frames, tmp_path / "m.fits", analysis=_analysis(frames),
            calib={"drk_path": "x.fits"})


def test_dry_run_writes_no_pixels_and_no_audit(tmp_path):
    frames = _grbg_session(tmp_path, n=3)
    out = tmp_path / "m.fits"
    res = run(frames, out, analysis=_analysis(frames), dry_run=True)
    assert not out.exists()
    assert not audit_path_for(out).exists()
    assert res.engine_facts == {"_dry_run": True}
    assert res.kwargs["registration_model"] != "auto"


def test_dry_run_kwargs_are_a_valid_engine_call(tmp_path):
    """A dry run must be honest: those kwargs, given to the engine, work."""
    import inspect

    frames = _grbg_session(tmp_path, n=3)
    res = run(frames, tmp_path / "m.fits", analysis=_analysis(frames),
              dry_run=True)
    allowed = set(inspect.signature(stack_fits).parameters)
    assert set(res.kwargs) <= allowed, sorted(set(res.kwargs) - allowed)


def test_pinned_choice_survives_the_whole_run(tmp_path):
    frames = _grbg_session(tmp_path, n=4)
    plan = build_plan(dict(__import__("astrostack.ai.agent", fromlist=["x"])
                           .recommend_config(_analysis(frames))),
                      pinned={"combine"})
    res = run(frames, tmp_path / "m.fits", plan=plan, overwrite=True, tile_mb=1)
    assert "pinned by the user" in res.plan.combine.reason
    from astrostack.fits_stack import COMBINE_HEADER_CODES
    assert res.engine_facts["STACKMTH"] in (
        COMBINE_HEADER_CODES[res.plan.combine.value], "DRIZZLE")


def test_prepared_analysis_avoids_a_second_read(tmp_path, monkeypatch):
    """card 51 §5 debt (D4): a caller that already measured must not pay again."""
    import astrostack.pilot.run as pr

    frames = _grbg_session(tmp_path, n=3)
    calls = []
    monkeypatch.setattr(pr, "analyze",
                        lambda *a, **k: calls.append(1) or _analysis(frames))
    run(frames, tmp_path / "m.fits", analysis=_analysis(frames), overwrite=True,
        tile_mb=1)
    assert calls == []


def test_resolve_frames_matches_the_cli_discovery(tmp_path):
    frames = _grbg_session(tmp_path, n=3)
    d = frames[0].parent
    got = resolve_frames(d)
    assert [p.name for p in got] == [p.name for p in frames]
    assert resolve_frames(frames) == frames
    assert len(resolve_frames(str(d / "*.fit"))) == 3


def test_analyze_on_real_frames_returns_the_keys_recommend_config_reads(tmp_path):
    frames = _grbg_session(tmp_path, n=4)
    a = analyze(frames)
    for key in ("n_lights", "mean_star_count", "median_snr", "mean_quality",
                "quality_scores"):
        assert key in a
    plan = plan_for(a)
    assert plan.decisions()


def test_format_audit_lists_every_decision_and_deferred_key(tmp_path):
    frames = _grbg_session(tmp_path, n=3)
    plan = plan_for(_analysis(frames))
    text = format_audit(plan)
    for label in DECISION_FIELDS:
        assert f"{label:20s} =" in text
    for entry in plan.deferred:
        assert "(deferred)" in text and entry.split(" -> ")[0] in text


# --------------------------------------------------------------------------
# card 64 / M4: the decided states reach the image
# --------------------------------------------------------------------------

def _star_and_junk_session(tmp_path):
    """3 star-field frames + 1 pure-noise junk frame, GRBG-tagged."""
    rng = np.random.default_rng(21)
    session = tmp_path / "qg"
    session.mkdir()
    yy, xx = np.mgrid[0:128, 0:128]
    frames = []
    for i in range(3):
        arr = 1200 + rng.normal(0, 30, (128, 128))
        for cy, cx in ((30, 30), (90, 95), (60, 25)):
            arr = arr + 3000 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0))
        arr = arr.clip(0, 65535).astype(np.uint16)
        p = session / f"good_{i}.fit"
        hdu = fits.PrimaryHDU(data=arr)
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(p, overwrite=True)
        frames.append(p)
    junk = session / "junk_0.fit"
    hdu = fits.PrimaryHDU(
        data=(1200 + rng.normal(0, 30, (128, 128))).clip(0, 65535).astype(np.uint16))
    hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(junk, overwrite=True)
    frames.append(junk)
    return frames, junk


def test_quality_gate_drops_scored_junk_and_records(tmp_path):
    """Card 64 / M4a: plan.quality_threshold reaches pixels — the scored
    junk frame is dropped BEFORE the engine, and the audit says so."""
    from astrostack.ai.agent import recommend_config
    from astrostack.integration.pipeline import assess_image_quality

    frames, junk = _star_and_junk_session(tmp_path)
    scores = {
        p.name: float(assess_image_quality(
            np.asarray(fits.getdata(p), dtype=np.float32))["score"])
        for p in frames
    }
    good_min = min(scores[p.name] for p in frames if p is not junk)
    if not scores[junk.name] < good_min:
        pytest.skip("scores not separable on this platform")
    threshold = 0.5 * (good_min + scores[junk.name])

    from astrostack.pilot.run import run

    out = tmp_path / "qg.fits"
    rec = {**recommend_config(_analysis(frames)), "quality_threshold": threshold}
    res = run(frames, out, analysis=_analysis(frames), recommendation=rec,
              pinned={"quality_threshold"}, overwrite=True)
    assert res.quality_gate["kept"] == 3
    assert [d["name"] for d in res.quality_gate["dropped"]] == [junk.name]
    with fits.open(out) as hdus:
        assert int(hdus[0].header["NFRAMES"]) == 3
    doc = json.loads(res.audit.read_text(encoding="utf-8"))
    assert doc["plan"]["quality_threshold"]["applied"] is True
    assert doc["quality_gate"]["dropped"][0]["name"] == junk.name


def test_drizzle_v2_decision_dispatches_the_v2_engine(tmp_path, monkeypatch):
    """Card 64 / M4b: the plan's drizzle_engine=v2 DISPATCHES stack_drizzle_v2
    instead of silently running legacy (decided != applied, the pixel class)."""
    from astrostack.ai.agent import recommend_config
    from astrostack.stacking import drizzle_v2_stack as d2

    calls = []

    def fake_d2(paths, output, **kw):
        calls.append(kw)
        yy, xx = np.mgrid[0:96, 0:96]
        rng = np.random.default_rng(6)
        plane = 100.0 + rng.normal(0, 30, (96, 96))
        plane = plane + 2000.0 * np.exp(
            -(((yy - 24) ** 2 + (xx - 30) ** 2) / 8.0))
        plane = plane + 2000.0 * np.exp(
            -(((yy - 60) ** 2 + (xx - 70) ** 2) / 8.0))
        fits.PrimaryHDU(
            data=np.stack([plane] * 3).astype(np.float32)).writeto(
            output, overwrite=True)

    monkeypatch.setattr(d2, "stack_drizzle_v2", fake_d2)
    frames = _grbg_session(tmp_path, n=2)
    out = tmp_path / "m.fits"
    rec = {
        **recommend_config(_analysis(frames)),
        "drizzle": True, "stacking": "average", "registration": "translation",
    }
    res = run(frames, out, analysis=_analysis(frames), recommendation=rec,
              overwrite=True,
              on_self_check="record")  # AP-8 pin: contract = route dispatch
    assert res.route == "drizzle_v2", (
        f"the plan chose v2 but the executor ran {res.route}")
    assert calls, "drizzle-v2 decision recorded but nothing dispatched"
    doc = json.loads(res.audit.read_text(encoding="utf-8"))
    assert doc["route"] == "drizzle_v2"
    assert doc["plan"]["drizzle_engine"]["applied"] is True
    assert doc["plan"]["drizzle"]["applied"] is True


def test_fwhm_anchor_is_the_engine_output_not_the_serviced_master(tmp_path):
    """Card 77: the 'stacking must not widen stars' anchor is the engine
    master, captured BEFORE services run.  PSF-modifying master services
    (the local_bayes estimator service landed with gain 2.0 and read
    4.23 px where the engine master reads 3.46 px on the same stack)
    must not trip the check - but a genuine ENGINE regression must still
    fire.  The two measurement calls are steered to prove which one
    anchors: call 1 = before services, call 2 = after.
    """
    import astrostack.qc.self_check as sc_mod
    from astrostack.integration import services as services_mod
    from astrostack.integration.services import ServiceOptions

    frames = _grbg_session(tmp_path)
    plan = plan_for(_analysis(frames),
                    recommendation=_rec_no_quality_gate(frames),
                    pinned={"quality_threshold"})
    real = sc_mod.measure_master_evidence
    calls = {"n": 0, "services_ran": False}

    def steered(data, session_fwhm_px=None):
        ev = real(data, session_fwhm_px=session_fwhm_px)
        import dataclasses
        calls["n"] += 1
        # call 1 = pre-services anchor, call 2 = post-services measurement
        value = (3.0 if calls["n"] == 1 else 9.0) if calls.get("flip") else                 (9.0 if calls["n"] == 1 else 3.0)
        return dataclasses.replace(ev, fwhm_px=value)

    def marking_apply_services(out, services, *, stage_trace=None):
        calls["services_ran"] = True
        return None

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(sc_mod, "measure_master_evidence", steered)
        monkeypatch.setattr(services_mod, "apply_services",
                            marking_apply_services)
        # case A: engine fwhm 3.0 (call 1), post-service 9.0 (call 2)
        calls["flip"] = True
        analysis = dict(_analysis(frames))
        analysis["median_fwhm"] = 3.0        # limit = 3.9
        res = run(frames, tmp_path / "a.fits", plan=plan, analysis=analysis,
                  services=ServiceOptions(), overwrite=True, tile_mb=1)
        sc = res.self_check
        assert calls["services_ran"] is True
        assert sc is not None and sc.get("ok") is True, (
            f"the post-service fwhm anchored the check: {sc}")
        assert float(sc["measured"]["fwhm_px"]) == 3.0, (
            "the anchor must be the pre-services measurement")

        # case B: GENUINE engine regression (9.0 at call 1) must still fire
        calls["flip"] = False
        calls["n"] = 0
        calls["services_ran"] = False
        res2 = run(frames, tmp_path / "b.fits", plan=plan, analysis=analysis,
                   services=ServiceOptions(), overwrite=True, tile_mb=1,
                   on_self_check="record")
        sc2 = res2.self_check
        assert sc2 is not None and sc2.get("ok") is False, sc2
        assert any("fwhm_regression" in r for r in sc2["reasons"])
    finally:
        monkeypatch.undo()


def test_quality_gate_reuses_the_analysis_scores(monkeypatch, tmp_path):
    """Card 106: the gate must NOT re-read and re-score frames the brain
    already measured with the same scorer (Chronos D4).  The recorded
    score is used verbatim; only unsampled frames are scored now."""
    import numpy as np

    from astrostack.pilot.run import quality_gate_scores

    frames = []
    for i in range(3):
        f = tmp_path / f"light_{i}.fit"
        f.write_bytes(b"x")
        frames.append(f)

    calls = []

    def fake_assess(data):
        calls.append(1)
        return {"score": 1.0}

    import astrostack.integration.pipeline as pipe
    monkeypatch.setattr(pipe, "assess_image_quality", fake_assess)
    monkeypatch.setattr(
        "astropy.io.fits.getdata",
        lambda path, memmap=False: np.ones((8, 8), dtype=np.float32))

    analysis = {"files": [
        {"path": str(frames[0]), "name": frames[0].name, "quality": 7.5},
        {"path": str(frames[1]), "name": frames[1].name},
        {"path": str(frames[2]), "name": frames[2].name, "quality": 3.25},
    ]}
    scored = quality_gate_scores(frames, analysis)
    assert scored == [7.5, 1.0, 3.25]      # the two recorded + one fresh
    assert len(calls) == 1                 # ONLY the unsampled frame scored


def test_quality_gate_scores_without_analysis_scores_every_frame(monkeypatch, tmp_path):
    import numpy as np

    from astrostack.pilot.run import quality_gate_scores

    frames = []
    for i in range(2):
        f = tmp_path / f"light_{i}.fit"
        f.write_bytes(b"x")
        frames.append(f)
    calls = []

    def fake_assess(data):
        calls.append(1)
        return {"score": 2.0}

    import astrostack.integration.pipeline as pipe
    monkeypatch.setattr(pipe, "assess_image_quality", fake_assess)
    monkeypatch.setattr(
        "astropy.io.fits.getdata",
        lambda path, memmap=False: np.ones((8, 8), dtype=np.float32))
    assert quality_gate_scores(frames, None) == [2.0, 2.0]
    assert len(calls) == 2


def test_quality_gate_scores_parallel_matches_sequential(monkeypatch):
    """card 134: the bounded pool scores the SAME frames with the SAME
    scorer and lands each value in its own slot (order preserved)."""
    import tempfile
    from pathlib import Path

    import numpy as np
    from astropy.io import fits

    from astrostack.pilot import run as pr

    with tempfile.TemporaryDirectory() as td:
        frames = []
        for i in range(6):
            pth = Path(td) / f"f{i}.fits"
            fits.PrimaryHDU(np.full((8, 8), float(i))).writeto(pth)
            frames.append(pth)

        calls = []

        def fake_assess(data):
            calls.append(float(data.flat[0]))
            return {"score": float(data.flat[0]) * 10.0}

        monkeypatch.setattr(
            "astrostack.integration.pipeline.assess_image_quality", fake_assess)

        # the analysis scored f0..f2 only; the gate must score f3..f5
        analysis = {"files": [
            {"path": str(frames[i]), "quality": float(i) + 0.5}
            for i in range(3)
        ]}
        got = pr.quality_gate_scores(frames, analysis)
        assert got[:3] == [0.5, 1.5, 2.5]
        assert sorted(calls) == [3.0, 4.0, 5.0]      # each missing frame once
        assert got[3:] == [30.0, 40.0, 50.0]         # slots keep frame order

        # a scoring failure stays None (the gate's contract)
        def boom(data):
            raise RuntimeError("no score")

        monkeypatch.setattr(
            "astrostack.integration.pipeline.assess_image_quality", boom)
        got = pr.quality_gate_scores(frames, analysis)
        assert got[:3] == [0.5, 1.5, 2.5]
        assert got[3:] == [None, None, None]


def test_quality_gate_scores_populates_out_cache_on_same_read(tmp_path, monkeypatch):
    """Đ4: screening stats ride the quality_gate_scores read without re-reading."""
    import astrostack.pilot.run as pr
    from astropy.io import fits

    frames = []
    for i in range(4):
        p = tmp_path / f"f{i}.fits"
        fits.PrimaryHDU(np.full((16, 16), 100.0 + i, dtype=np.float32)).writeto(p)
        frames.append(p)

    monkeypatch.setattr(
        "astrostack.integration.pipeline.assess_image_quality",
        lambda data: {"score": 10.0},
    )
    analysis = {"files": [{"path": str(frames[0]), "quality": 10.0}]}
    cache: dict = {}
    got = pr.quality_gate_scores(frames, analysis, out_cache=cache)
    assert len(got) == 4
    # frames[1..3] were read and scored -> populated in out_cache on the same read;
    # frames[0] came from analysis -> not in cache yet.
    assert Path(frames[0]) not in cache
    for i in (1, 2, 3):
        assert Path(frames[i]) in cache


def test_disk_precheck_refuses_insufficient_space_loudly(tmp_path, monkeypatch):
    """AP-30: check_disk_space must raise StackError before stacking on full disk."""
    from types import SimpleNamespace
    from astrostack.pilot.estimate import check_disk_space

    monkeypatch.setattr(
        "shutil.disk_usage",
        lambda _p: SimpleNamespace(total=1000, used=999, free=1024),
    )
    with pytest.raises(StackError, match="Insufficient disk space"):
        check_disk_space(
            tmp_path / "out.fits",
            n_frames=1000,
            out_px=3840 * 2160,
            with_services=True,
        )


def test_missing_dark_flat_falls_back_loudly_with_provenance(tmp_path):
    """AP-30: missing dark/flat in pilot.run falls back with named provenance."""
    frames = _grbg_session(tmp_path, n=3)
    res = run(
        frames,
        tmp_path / "m.fits",
        analysis=_analysis(frames),
        calib={
            "dark_path": tmp_path / "missing_dark.fits",
            "flat_path": tmp_path / "missing_flat.fits",
        },
        on_self_check="record",
    )
    skipped = res.engine_facts.get("calib_skipped", [])
    assert {s["kind"] for s in skipped} == {"dark", "flat"}
    assert "dark_path" not in res.kwargs and "flat_path" not in res.kwargs


def test_corrupt_first_frame_does_not_break_header_or_pixel_probe(tmp_path):
    """AP-30: corrupt frames[0] must not zero out _first_header or _session_pixels."""
    from astrostack.pilot.run import _first_header, _session_pixels

    bad = tmp_path / "00_corrupt.fits"
    bad.write_bytes(b"NOT_A_FITS_FILE")
    good = _grbg_session(tmp_path, n=1)[0]
    hdr = _first_header([bad, good])
    px = _session_pixels([bad, good])
    assert hdr.get("BAYERPAT") == "GRBG"
    assert px[0] > 0 and px[1] > 0


def test_registration_cache_reused_on_rerun(tmp_path, capsys):
    """AP-30: re-running pilot.run reuses persisted .registration.json cache."""
    frames = _grbg_session(tmp_path, n=4)
    out = tmp_path / "m.fits"
    an = _analysis(frames)
    run(frames, out, analysis=an, overwrite=True, on_self_check="record")
    reg_files = list(tmp_path.glob(".astrostack-*.registration.json"))
    assert len(reg_files) == 1
    capsys.readouterr()

    run(frames, out, analysis=an, overwrite=True, on_self_check="record")
    captured = capsys.readouterr()
    assert "reusing persisted registration estimates" in captured.err


def test_resolve_frames_filters_stray_3d_rgb_master_from_raw_folder(tmp_path, capsys):
    """M87 regression: stray 3D stacked FITS inside raw folder is dropped cleanly with warning."""
    from astropy.io import fits

    raw_frames = _grbg_session(tmp_path, n=4)
    stray = tmp_path / "r_M87_stacked_GraXpert.fits"
    fits.PrimaryHDU(np.zeros((3, 40, 40), dtype=np.float32)).writeto(stray, overwrite=True)

    got = resolve_frames(tmp_path)
    err = capsys.readouterr().err
    assert [p.name for p in got] == [p.name for p in raw_frames]
    assert "r_M87_stacked_GraXpert.fits" in err


def test_pilot_run_fails_fast_on_heterogeneous_mixed_frames(tmp_path, monkeypatch):
    """Irreconcilable mixed frame dimensions fail before analyze/quality gate executes."""
    from astropy.io import fits

    for i, (h, w) in enumerate(((48, 48), (64, 64))):
        hdu = fits.PrimaryHDU(np.full((h, w), 900, dtype=np.uint16))
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(tmp_path / f"f{i}.fit", overwrite=True)

    called = []
    monkeypatch.setattr("astrostack.pilot.run.analyze", lambda *a, **k: called.append(1))
    with pytest.raises(StackError, match="mixed light frame dimensions"):
        run(tmp_path, tmp_path / "out.fits", overwrite=True)
    assert called == []
