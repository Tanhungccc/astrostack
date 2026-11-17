"""The auto-weight and full-image normalization pre-passes run concurrently.

Regression: both are independent CPU/I-O passes over the same frame set;
if they run sequentially, a full read of the set happens twice.  The
barrier stubs below deadlock on sequential execution (first stub waits for
the second, which never starts) — so the test only passes when the two
passes genuinely overlap.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main

PASS_TIMEOUT_S = 5.0


def _write_mono(path, rng) -> None:
    # 16x16 keeps this fixture below the E25 gate's 32x32 statistics floor
    # (_FRAME_REJECTION_MIN_PIXELS), so the classic normalize pre-pass
    # dispatch path stays under test; the gate-era overlap is covered by
    # test_auto_weight_and_ramp_gate_stats_run_concurrently below.
    data = (100.0 + rng.normal(0, 5, (16, 16))).astype(np.float32)
    fits.PrimaryHDU(data=data).writeto(path)


def _write_mono32(path, rng) -> None:
    # 32x32 == the gate's statistics floor -> gate active (E25 era path).
    data = (100.0 + rng.normal(0, 5, (32, 32))).astype(np.float32)
    fits.PrimaryHDU(data=data).writeto(path)


def test_auto_weight_and_normalize_prepasses_run_concurrently(tmp_path, monkeypatch):
    import astrostack.fits_stack as fs

    rng = np.random.default_rng(4)
    indir = tmp_path / "in"
    indir.mkdir()
    paths = []
    for i in range(4):
        p = indir / f"f{i}.fit"
        _write_mono(p, rng)
        paths.append(p)

    ev_weight = threading.Event()
    ev_norm = threading.Event()

    def fake_auto_weights(paths_, shape_, clip_percentile=0.02, telemetry_path=None):
        ev_weight.set()
        assert ev_norm.wait(PASS_TIMEOUT_S), "normalize pass did not start concurrently"
        n = len(paths_)
        return np.ones(n, dtype=np.float64), np.ones(n, dtype=np.float64)

    def fake_estimate_normalization(paths_, shape_, workers=1):
        ev_norm.set()
        assert ev_weight.wait(PASS_TIMEOUT_S), "auto-weight pass did not start concurrently"
        n = len(paths_)
        return np.zeros((n, 1)), np.ones((n, 1))

    monkeypatch.setattr(fs, "_compute_auto_weights", fake_auto_weights)
    monkeypatch.setattr(fs, "_estimate_frame_normalization", fake_estimate_normalization)

    out = tmp_path / "stack.fits"
    main(
        [
            "stack", str(indir), str(out),
            "--combine", "weighted", "--weight", "auto",
            "--normalize", "addscale", "--workers", "2", "--overwrite",
        ]
    )
    assert out.exists()
    assert ev_weight.is_set() and ev_norm.is_set()
    hdr = fits.getheader(out)
    assert hdr["NSTACK"] == 4


def test_gate_stats_ride_the_screening_pass_before_auto_weight(tmp_path, monkeypatch):
    """C1b (card 56): the P1.4 gate/auto-weight OVERLAP became a MERGE.

    The overlap existed only because the E25 gate re-read every frame and
    had something to hide behind auto-weight; the fold DELETED that read —
    the gate/normalize statistics now ride the black/corrupt guard's single
    contiguous read, which must finish before --filter-*, the E25 rule and
    the auto-weight pre-pass see the frame list (screening-before-registration
    invariant).  Pinned here as strict ordering: every gate stat call
    precedes the auto-weight pass, both still run, the series is stable
    (zero exclusions).  The read count itself is pinned by
    tests/test_frame_stats_pass.py::test_gate_reader_is_never_called_on_the_merged_pass."""
    import astrostack.fits_stack as fs
    import astrostack.quality.auto_exclusion as ax

    rng = np.random.default_rng(7)
    indir = tmp_path / "in"
    indir.mkdir()
    paths = []
    for i in range(4):
        p = indir / f"f{i}.fit"
        _write_mono32(p, rng)
        paths.append(p)

    events: list[str] = []
    real_frame_stats = ax.frame_stats_from_data

    def recording_frame_stats(path, data, policy):
        events.append("gate-stat")
        return real_frame_stats(path, data, policy)

    def fake_auto_weights(paths_, shape_, clip_percentile=0.02, telemetry_path=None):
        events.append("auto-weight")
        n = len(paths_)
        return np.ones(n, dtype=np.float64), np.ones(n, dtype=np.float64)

    monkeypatch.setattr(ax, "frame_stats_from_data", recording_frame_stats)
    monkeypatch.setattr(fs, "_compute_auto_weights", fake_auto_weights)

    out = tmp_path / "stack.fits"
    main(
        [
            "stack", str(indir), str(out),
            "--combine", "weighted", "--weight", "auto",
            "--normalize", "addscale", "--workers", "2", "--overwrite",
        ]
    )
    assert out.exists()
    assert events.count("gate-stat") == len(paths), events
    assert events.index("auto-weight") == len(paths), (
        f"gate stats and auto-weight interleaved: {events} — the stats ride "
        "the screening pass and must all precede the auto-weight pre-pass"
    )
    hdr = fits.getheader(out)
    assert hdr["NSTACK"] == 4
    assert "NEXCL" not in hdr  # stable series -> zero exclusions
