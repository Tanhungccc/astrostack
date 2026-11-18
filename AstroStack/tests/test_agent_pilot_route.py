"""Card 51 M3a — the autonomous door drives the gated engine, never the RAM pipe.

Before this step `AstroStackAgent.auto_process` built a `ProcessingConfig` and ran
`IntegratedPipeline.process` (lesson S24): the brain was wiring the weaker of the
two engines, the one without the star-support registration gate (cards 48b/49),
without sentinel repair, and without drizzle v2 — while the roadmap claimed the
autopilot produced the gated result.  Nothing tested this door at all.

These tests are end-to-end on tiny synthetic frames rather than mocks of the
engine, because the whole point is *which engine runs*; a mock of stack_fits would
pass on the old code too.  What is faked is only the engine's answer (its header),
to pin that the counts are read back rather than guessed.
"""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.ai.agent import AstroStackAgent
from astrostack.errors import StackError
from astrostack.pilot.run import audit_path_for

EXPTIME = 10.0
STARS = [(24, 30), (48, 60), (70, 20), (36, 78), (60, 44)]
DITHER = (0, 2, -3, 1, 4)


def _session(tmp_path, n: int = 5, shape=(96, 96)):
    """GRBG frames with compact stars on a known integer dither.

    96x96 mosaic -> 48x48 registration plane, above the hierarchical estimator's
    32-superpixel floor, so registration actually runs.
    """
    h, w = shape
    paths = []
    for i in range(n):
        dy = dx = 0
        if i < len(DITHER):
            dy, dx = DITHER[i], -DITHER[i]
        mosaic = np.full((h, w), 120.0, dtype=np.float32)
        for (y, x) in STARS:
            yy, xx = y + dy, x + dx
            if 1 <= yy < h - 1 and 1 <= xx < w - 1:
                mosaic[yy - 1:yy + 2, xx - 1:xx + 2] += 4000.0
                mosaic[yy, xx] += 12000.0
        rng = np.random.default_rng(1000 + i)
        mosaic += rng.normal(0, 3.0, size=mosaic.shape).astype(np.float32)
        p = tmp_path / f"light_{i:02d}.fit"
        fits.PrimaryHDU(data=mosaic).writeto(p, overwrite=True)
        with fits.open(p, mode="update") as hd:
            hd[0].header["BAYERPAT"] = "GRBG"
            hd[0].header["EXPTIME"] = EXPTIME
            hd[0].header["IMAGETYP"] = "LIGHT"
        paths.append(p)
    return paths


@pytest.fixture()
def ram_pipe_must_not_run(monkeypatch):
    """Any trip into the in-memory engine is a test failure, not a warning."""
    import astrostack.integration.pipeline as pipe

    def _boom(self, *a, **k):
        raise AssertionError(
            "IntegratedPipeline.process was reached — the autonomous door must "
            "run the gated engine (card 51 M3a, lesson S24)"
        )

    monkeypatch.setattr(pipe.IntegratedPipeline, "process", _boom, raising=True)
    return pipe


def test_auto_process_writes_master_and_audit_through_the_engine(tmp_path, ram_pipe_must_not_run):
    frames = tmp_path / "in"
    frames.mkdir()
    out = tmp_path / "out"
    _session(frames)

    summary = AstroStackAgent().auto_process(frames, out, on_self_check="record")

    assert summary["status"] == "ok", summary.get("error")
    assert summary["engine"] == "stack_fits"
    master = summary["output"]
    assert (tmp_path / master).is_file()
    # Provenance came from the header, so the audit must carry real engine facts.
    facts = summary["decisions"]
    assert facts, "no decisions reported"
    audit = audit_path_for(__import__("pathlib").Path(master))
    assert audit.is_file(), "the auditable decision trail is the deliverable"
    import json

    payload = json.loads(audit.read_text(encoding="utf-8"))
    assert payload["engine_facts"].get("STACKMTH"), payload["engine_facts"]
    assert payload["plan"]["warm_fraction"]["value"] in (0, 0.0), (
        "card 53: the plan must not turn warm repair on by itself"
    )


def test_counts_are_read_from_the_engine_header_not_guessed(tmp_path, monkeypatch,
                                                            ram_pipe_must_not_run):
    """processed/rejected counts must be what the engine recorded (F50)."""
    frames = tmp_path / "in"
    frames.mkdir()
    out = tmp_path / "out"
    _session(frames, n=5)

    import astrostack.pilot.run as pr

    real_stack = None

    def fake_stack(**kwargs):
        path = kwargs["output_path"]
        # a physically plausible master (sky + stars): the AP-8 self-check
        # refuses star-free output, and this test's contract is count
        # provenance — the fake must not be broken in unrelated ways.
        yy, xx = np.mgrid[0:96, 0:96]
        rng = np.random.default_rng(5)
        plane = 100.0 + rng.normal(0, 30, (96, 96))
        plane = plane + 2000.0 * np.exp(
            -(((yy - 24) ** 2 + (xx - 30) ** 2) / 8.0))
        plane = plane + 2000.0 * np.exp(
            -(((yy - 60) ** 2 + (xx - 70) ** 2) / 8.0))
        data = np.stack([plane] * 3).astype(np.float32)
        fits.PrimaryHDU(data=data).writeto(path, overwrite=True)
        with fits.open(path, mode="update") as hd:
            hd[0].header["STACKMTH"] = "MEDIAN"
            hd[0].header["NFRAMES"] = 5
            hd[0].header["NSTACK"] = 3     # two frames never made it in
            hd[0].header["NEXCL"] = 1      # one of them was auto-excluded

    import astrostack.fits_stack as fs

    monkeypatch.setattr(fs, "stack_fits", fake_stack)
    # Card 64 / M4a: pin the quality gate off — this test's contract is count
    # PROVENANCE (NSTACK vs guessed), and the brain's unsourced threshold rule
    # (quality*0.8) legitimately drops frames of a synthetic fixture whose
    # fabricated analysis and real scores disagree.
    import astrostack.ai.agent as agent_mod

    real_rec = agent_mod.recommend_config

    def rec_no_gate(analysis):
        rec = dict(real_rec(analysis))
        rec["quality_threshold"] = 0.0
        return rec

    monkeypatch.setattr(agent_mod, "recommend_config", rec_no_gate)
    summary = AstroStackAgent().auto_process(frames, out, on_self_check="record")

    assert summary["status"] == "ok", summary.get("error")
    assert summary["processed_count"] == 3, "must be NSTACK, not the frame count"
    assert summary["rejected_count"] == 2
    assert summary["frames_excluded"] == 1
    del real_stack


def test_engine_failure_is_reported_and_never_retried_on_the_ram_pipe(
        tmp_path, monkeypatch, ram_pipe_must_not_run):
    frames = tmp_path / "in"
    frames.mkdir()
    out = tmp_path / "out"
    _session(frames)

    import astrostack.fits_stack as fs

    def explode(**kwargs):
        raise StackError("synthetic engine failure")

    monkeypatch.setattr(fs, "stack_fits", explode)
    summary = AstroStackAgent().auto_process(frames, out, on_self_check="record")

    assert summary["status"] == "error"
    assert "synthetic engine failure" in summary["error"]
    assert not (out / "stacked_result.fits").exists()


def test_prepared_analysis_is_reused_no_second_read_pass(tmp_path, monkeypatch,
                                                         ram_pipe_must_not_run):
    """Chronos D4: one frame is read once — the agent already measured them."""
    frames = tmp_path / "in"
    frames.mkdir()
    out = tmp_path / "out"
    _session(frames)

    import astrostack.pilot.run as pr

    def no_reanalysis(*a, **k):
        raise AssertionError("pilot.run re-analyzed the frames (violates D4)")

    monkeypatch.setattr(pr, "analyze", no_reanalysis)
    summary = AstroStackAgent().auto_process(frames, out, on_self_check="record")
    assert summary["status"] == "ok", summary.get("error")


def test_progress_from_the_pilot_reaches_the_caller(tmp_path, ram_pipe_must_not_run):
    frames = tmp_path / "in"
    frames.mkdir()
    out = tmp_path / "out"
    _session(frames)

    seen: list[tuple[str, float, str]] = []
    summary = AstroStackAgent().auto_process(
        frames, out, progress_callback=lambda s, f, d: seen.append((s, f, d)),
        on_self_check="record")
    assert summary["status"] == "ok", summary.get("error")
    details = " | ".join(d for _s, _f, d in seen)
    assert "stack_fits" in details, details[:200]
    assert "frames ->" in details, "the engine's own summary line must be reported"
    assert max(f for _s, f, _d in seen) == pytest.approx(1.0)
