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

    def fake_auto_weights(paths_, shape_, clip_percentile=0.02):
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
