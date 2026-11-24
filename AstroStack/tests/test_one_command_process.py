"""AP-9 / card 69: THE one command — 0 processing knobs, every choice reasoned.

`astrostack process <dir> -o out.fits` runs the whole chain (plan → gated
engine → file-level services → end-of-chain self-check) through the single
pilot door and prints the "chose X because Y" report.  This test pins the
wiring and the report; the 3-field × 20-frame acceptance run is the field
measurement on top of it.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.io import fits


def _pin_self_check(monkeypatch):
    """Contract = the door wiring, not image quality (the micro-fixture's
    finish chain legitimately degrades stars — BE on a 128x128 field)."""
    import astrostack.qc.self_check as sc

    monkeypatch.setattr(
        sc, "measure_master_evidence",
        lambda *a, **k: sc.SelfCheckEvidence(
            nan_fraction=0.0, peak_sky_ratio=10.0, sky_level=100.0,
            n_stars=10, sat_fraction=0.0, fwhm_px=3.0,
            session_fwhm_px=None, delta_e_sky=0.1))


def _session(tmp_path, n=4):
    rng = np.random.default_rng(29)
    session = tmp_path / "in"
    session.mkdir()
    yy, xx = np.mgrid[0:96, 0:96]
    for i in range(n):
        arr = 1200 + rng.normal(0, 30, (96, 96))
        for cy, cx in ((24, 30), (48, 60), (70, 20)):
            arr = arr + 2500 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 6.0))
        hdu = fits.PrimaryHDU(data=arr.clip(0, 65535).astype(np.uint16))
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(session / f"f_{i:03d}.fit", overwrite=True)
    return session


def test_process_runs_the_chain_and_reports_every_choice(tmp_path, monkeypatch,
                                                         capsys):
    _pin_self_check(monkeypatch)
    session = _session(tmp_path)
    out = tmp_path / "out.fits"

    from astrostack.cli import main

    rc = main(["process", str(session), "-o", str(out), "--quiet"])
    assert rc == 0
    assert out.is_file()
    audit = json.loads((tmp_path / "out.plan.json").read_text(encoding="utf-8"))
    assert audit["plan"], "the audit must carry the decisions"

    text = capsys.readouterr().out
    assert "Decisions (chosen because):" in text
    for label in ("combine", "registration", "quality_threshold",
                  "deconv", "colour", "finish"):
        assert label in text, f"{label} missing from the decision report"
    assert "Self-check: OK" in text
    # the report must carry reasons, not just values
    assert "—" in text


def test_process_exposes_no_processing_knobs():
    """The acceptance says 0 parameters: the parser must not grow any
    PROCESSING knob.

    Diagnostics are allowed BY NAME and change no pixel and no decision
    (the 2026-11-23 user request "test từng giai đoạn" needs the stage
    trace from the one command); the processing set below must stay
    EMPTY and the allowlist must not silently grow either.
    """
    from astrostack.cli import _build_parser

    parser = _build_parser()
    # find the process subparser and its options
    process_actions = None
    for action in parser._subparsers._group_actions:
        choices = getattr(action, "choices", None) or {}
        if "process" in choices:
            process_actions = choices["process"]
    assert process_actions is not None
    opts = {a for a in process_actions._actions if a.dest != "help"}
    dests = {a.dest for a in opts}
    diagnostics = {"stage_trace"}      # named, pixel-neutral (card 136)
    assert dests <= {"input_dir", "output", "quiet"} | diagnostics, dests
    processing = dests - diagnostics
    assert processing == {"input_dir", "output", "quiet"}, processing


def test_process_is_idempotent_in_one_directory(tmp_path, monkeypatch):
    """Card 70: a second run in the same directory must not ingest the first
    run's outputs as lights (they are RGB with no CFA metadata — the second
    run used to die on --register)."""
    _pin_self_check(monkeypatch)
    session = _session(tmp_path)
    out = session / "out.fits"

    from astrostack.cli import main

    rc1 = main(["process", str(session), "-o", str(out), "--quiet"])
    rc2 = main(["process", str(session), "-o", str(out), "--quiet"])
    assert rc1 == 0, "first run"
    assert rc2 == 0, "second run must exclude this command's own outputs"
