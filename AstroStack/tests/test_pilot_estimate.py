"""Card 140 (AP-31a): the pre-run estimate and the local run history.

Every formula is pinned against a named measurement (the card-134 phase map
/ the ADR-21 fixed overhead); the confidence ladder is pinned against the
card-95 §6.1 spec verbatim: seed 10 %, +10 % per counted run, 100 % after 10
counted runs **with the last 5 within 10 %**, runs cancelled/failed/under 5 s
never count, and only the newest 200 runs are kept — in one small local file
that is never sent anywhere.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from astrostack.pilot.estimate import (
    FULL_CONFIDENCE_MIN_RUNS,
    HISTORY_LIMIT,
    MIN_COUNTED_WALL_S,
    Estimate,
    RunHistory,
    RunSample,
    disk_bytes,
    estimate_run,
    load_history,
    model_wall_s,
    need_ram_bytes,
    save_history,
)


def _sample(pred: float, actual: float, *, ok: bool = True,
            n_frames: int = 20, out_px: int = 8_294_400) -> RunSample:
    return RunSample(n_frames=n_frames, frame_px=out_px, out_px=out_px,
                     predicted_wall_s=pred, actual_wall_s=actual, ok=ok)


# ---------------------------------------------------------------------------
# the seed model — every constant carries its source (doctrine #9)
# ---------------------------------------------------------------------------

def test_seed_wall_model_matches_the_measured_20_frame_ledger():
    """The card-134 ledger: 20-frame Helix LP ``process`` = 41.7 s wall."""
    wall = model_wall_s(20, 8_294_400)
    assert wall == pytest.approx(41.7, abs=0.05)
    # and it is a real model, not a constant: the terms move with the inputs
    assert model_wall_s(40, 8_294_400) > wall
    assert model_wall_s(20, 16_588_800) > wall
    assert model_wall_s(0, 8_294_400) == 0.0


def test_ram_model_is_the_measured_chain_inflight_footprint():
    """Card 132: one full-frame service call = 28x the frame's float32 size;
    card 154: the finish chain holds CHAIN_INFLIGHT=5 of them at once
    (measured peak 4767.6 MB on the 8.29-Mpx session); the resident master
    is a float32 (3,H,W) = 12 B/output px.  The number drives the streamed
    flag, so an underestimate is operational (measured: 1028 MB predicted vs
    4767 MB peak on 3908 MB free -- the planner said "no streaming needed"
    while the run was already past the machine's free RAM).
    """
    from astrostack.pilot.estimate import CHAIN_INFLIGHT

    need = need_ram_bytes(8_294_400, 8_294_400)
    assert need == 8_294_400 * (28 * 4 * CHAIN_INFLIGHT + 12)
    assert abs(need / 1e6 - 4767.6) / 4767.6 < 0.05   # within 5 % of measured


def test_disk_model_names_its_two_variants():
    masters = disk_bytes(8_294_400, with_services=False)
    both = disk_bytes(8_294_400, with_services=True)
    assert both > masters
    # master alone = one float32 (3,H,W) + the named pad
    from astrostack.pilot.estimate import DISK_PAD_BYTES
    assert masters == 8_294_400 * 12 + DISK_PAD_BYTES
    assert (both - masters) == 8_294_400 * 12   # the finish copy is the delta


# ---------------------------------------------------------------------------
# the confidence ladder — card 95 §6.1 verbatim
# ---------------------------------------------------------------------------

def test_confidence_ladder_matches_the_card95_spec():
    empty = RunHistory()
    assert empty.confidence() == pytest.approx(0.10)          # seed 10 %

    five = RunHistory(samples=tuple(_sample(40.0, 40.0) for _ in range(5)))
    assert five.confidence() == pytest.approx(0.60)           # +10 % per run

    nine = RunHistory(samples=tuple(_sample(40.0, 40.0) for _ in range(9)))
    assert nine.confidence() == pytest.approx(0.90)           # held before 10

    ten = RunHistory(samples=tuple(_sample(40.0, 40.0)
                                   for _ in range(FULL_CONFIDENCE_MIN_RUNS)))
    assert ten.confidence() == pytest.approx(1.00)            # 100 % sau 10 run


def test_full_confidence_needs_the_last_five_within_ten_percent():
    samples = [_sample(40.0, 40.0) for _ in range(7)]
    samples += [_sample(40.0, 80.0)] * 3                      # 2x off = 100 % off
    hist = RunHistory(samples=tuple(samples))
    assert hist.confidence() == pytest.approx(0.90)           # not the 100 % level

    # one more GOOD run cannot fix it: the last 5 are what count
    hist2 = hist.record(_sample(40.0, 40.0))
    assert hist2.confidence() == pytest.approx(0.90)
    # but five good runs do
    for _ in range(5):
        hist2 = hist2.record(_sample(40.0, 40.0))
    assert hist2.confidence() == pytest.approx(1.00)


def test_cancelled_failed_and_tiny_runs_never_count():
    assert not _sample(40.0, 40.0, ok=False).counts()          # cancel/fail
    assert not _sample(40.0, MIN_COUNTED_WALL_S - 0.01).counts()  # "<5 s"
    assert _sample(40.0, MIN_COUNTED_WALL_S).counts()
    hist = RunHistory(samples=(_sample(40.0, 40.0, ok=False),
                               _sample(40.0, 2.0)))
    assert hist.counted() == []
    assert hist.confidence() == pytest.approx(0.10)            # still the seed
    assert hist.scale() == 1.0


def test_scale_is_the_median_actual_over_predicted_and_clamped():
    hist = RunHistory(samples=(_sample(40.0, 20.0),    # 0.5x
                               _sample(40.0, 60.0),    # 1.5x
                               _sample(40.0, 80.0)))   # 2.0x
    assert hist.scale() == pytest.approx(1.5)
    wild = RunHistory(samples=(_sample(10.0, 400.0),))  # 40x machine, not scale
    assert wild.scale() == pytest.approx(4.0)
    # a counted run must last >= 5 s (card 95 §6.1) — ratio 5/200 = 0.025x
    slow = RunHistory(samples=(_sample(200.0, 5.0),))
    assert slow.scale() == pytest.approx(0.25)


def test_history_keeps_only_the_newest_200_runs():
    hist = RunHistory()
    for i in range(HISTORY_LIMIT + 50):
        hist = hist.record(_sample(40.0, 40.0 + i * 0.001))
    assert len(hist.samples) == HISTORY_LIMIT
    assert hist.samples[-1].actual_wall_s == pytest.approx(
        40.0 + (HISTORY_LIMIT + 49) * 0.001)                  # newest kept


# ---------------------------------------------------------------------------
# the local file: round-trip, atomic, and it can never kill the run
# ---------------------------------------------------------------------------

def test_history_file_round_trip(tmp_path: Path):
    p = tmp_path / "hist.json"
    hist = RunHistory(samples=(_sample(41.7, 44.0),))
    assert save_history(hist, p) == "ok"
    back = load_history(p)
    assert len(back.samples) == 1
    assert back.samples[0].predicted_wall_s == pytest.approx(41.7, abs=1e-3)
    assert back.samples[0].actual_ram_mb is None
    # a missing file is an EMPTY history, not an error
    assert load_history(tmp_path / "nope.json").samples == ()
    # a corrupt file is an empty history too (never raises)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert load_history(bad).samples == ()


def test_save_never_raises_and_names_the_failure(tmp_path: Path):
    # a directory where the file should be is unwritable -> named token
    blocked = tmp_path / "as_dir"
    blocked.mkdir()
    note = save_history(RunHistory(samples=(_sample(40.0, 40.0),)), blocked)
    assert note.startswith("HISTORY-SKIP(")
    # and the atomic write leaves no .tmp behind on success
    ok_path = tmp_path / "ok.json"
    assert save_history(RunHistory(), ok_path) == "ok"
    assert not list(tmp_path.glob("*.tmp"))


def test_env_var_overrides_the_history_path(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ASTROSTACK_RUN_HISTORY", str(tmp_path / "h.json"))
    from astrostack.pilot.estimate import history_path

    assert history_path() == tmp_path / "h.json"


# ---------------------------------------------------------------------------
# the estimate block itself
# ---------------------------------------------------------------------------

def test_estimate_learns_the_machine_and_reports_the_streamed_rule(monkeypatch):
    import astrostack.pilot.estimate as est_mod

    # a machine whose runs take 2x the seed: the estimate rescales (clamped 4x)
    hist = RunHistory(samples=tuple(_sample(40.0, 80.0) for _ in range(3)))
    monkeypatch.setattr(est_mod, "_free_ram_bytes", lambda: 1 << 30)  # 1 GB free
    est = estimate_run(20, 8_294_400, 8_294_400, history=hist)
    assert est.scale == pytest.approx(2.0)
    assert est.wall_s == pytest.approx(model_wall_s(20, 8_294_400) * 2.0)
    assert est.confidence == pytest.approx(0.40)               # 3 counted runs
    assert est.streamed is True                                # needs > 3/4 free
    line = est.status_line()
    assert "Estimate: 20 frames" in line and "confident" in line
    assert "STREAMED" in line
    d = est.as_dict()
    # schema pin (the plan.json block) — add a key only with a reason
    assert set(d) == {"n_frames", "frame_px", "out_px", "wall_s", "need_ram_mb",
                      "disk_mb_masters", "disk_mb_with_services", "confidence",
                      "scale", "n_counted", "free_ram_mb", "streamed", "basis"}
    assert "local history" in d["basis"]

    # a roomy machine reports no STREAMED tag
    monkeypatch.setattr(est_mod, "_free_ram_bytes", lambda: 1 << 40)
    roomy = estimate_run(20, 8_294_400, 8_294_400, history=hist)
    assert roomy.streamed is False
    assert "STREAMED" not in roomy.status_line()


# ---------------------------------------------------------------------------
# the product hook: estimate before, actuals after, both in the audit
# ---------------------------------------------------------------------------

def test_run_records_estimate_and_actuals_in_the_audit(tmp_path: Path,
                                                        monkeypatch):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_pilot_run import _grbg_session

    from astrostack.pilot.run import run

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frames = _grbg_session(frames_dir, n=5)
    hist_file = tmp_path / "hist.json"
    monkeypatch.setenv("ASTROSTACK_RUN_HISTORY", str(hist_file))
    res = run(frames, tmp_path / "out.fits", overwrite=True)

    est = res.estimate
    assert est is not None and "error" not in est
    assert set(est) == {"n_frames", "frame_px", "out_px", "wall_s",
                        "need_ram_mb", "disk_mb_masters",
                        "disk_mb_with_services", "confidence", "scale",
                        "n_counted", "free_ram_mb", "streamed", "basis"}
    assert est["n_frames"] == 5
    assert est["confidence"] == pytest.approx(0.10)      # nothing counted yet
    # actuals are always recorded (even for a <5 s run, which does not count)
    act = res.actuals
    assert act is not None and "error" not in act
    assert act["wall_s"] >= 0.0
    # the peak-RAM reader must actually measure (S23 pin: the psapi/argtypes
    # fix broke silently as a None before this assertion existed)
    assert act["peak_ram_mb"] is not None and act["peak_ram_mb"] > 0
    assert act["history"] in {"ok", "not-counted(<5s)"}
    # the audit schema carries BOTH blocks (estimate + actuals)
    audit = json.loads(Path(res.audit).read_text(encoding="utf-8"))
    assert set(audit["estimate"]) == set(est)
    assert set(audit["actuals"]) == set(act)
    # a run under 5 s teaches nothing and writes no history entry
    if act["history"] == "not-counted(<5s)":
        assert not hist_file.exists() or not json.loads(
            hist_file.read_text(encoding="utf-8"))["samples"]