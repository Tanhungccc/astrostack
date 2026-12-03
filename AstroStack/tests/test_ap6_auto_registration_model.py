"""AP-6 (card 66): the registration model auto-switches on unreliable translation.

When the star-support gate marks more than ``AUTO_STAR_SWITCH_FRACTION`` of
the moving frames unreliable, the translation model is wrong for the session
(card 48's session-scale zero-lag collapse) — the pre-pass re-estimates with
the STAR model instead of culling the session down or raising below two
frames ("không raise đột ngột"), and the master says so::

    REGMODEL = AUTO->STAR

Policy pins (this file): the switch HAPPENS, nothing is culled, the header
is honest.  The star engine itself is stubbed at its documented boundary
(``register_images`` -> 3x3 mov->ref correction), because what is under test
is the DECISION, not the star ladder (that has its own suite).
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits


def _session(tmp_path, n=6):
    """n GRBG-tagged synthetic frames with a few stars each."""
    rng = np.random.default_rng(31)
    session = tmp_path / "in"
    session.mkdir()
    yy, xx = np.mgrid[0:96, 0:96]
    frames = []
    for i in range(n):
        arr = 1200 + rng.normal(0, 30, (96, 96))
        for cy, cx in ((24, 24), (70, 72), (48, 20)):
            arr = arr + 2500 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 6.0))
        hdu = fits.PrimaryHDU(
            data=arr.clip(0, 65535).astype(np.uint16))
        hdu.header["BAYERPAT"] = "GRBG"
        p = session / f"f_{i:03d}.fit"
        hdu.writeto(p, overwrite=True)
        frames.append(p)
    return frames


def _force_unreliable(monkeypatch):
    """Stub the support gate at its documented seam: every estimate unreliable."""
    import astrostack.registration.support as support

    def fake_gate(reference, moving, estimate, *, scale, name, tally,
                  on_unreliable):
        # the real gate returns (estimate, verdict) — the caller unpacks both
        if tally is not None:
            tally["unreliable"] = int(tally.get("unreliable", 0)) + 1
        return dataclasses.replace(estimate, reg_state="unreliable"), None

    monkeypatch.setattr(support, "gate_translation_estimate", fake_gate)


def _stub_star_engine(monkeypatch):
    """Stub the star ladder at its documented boundary (identity correction)."""
    import astrostack.registration.pipeline as pipeline

    def fake_register(reference, moving, **kw):
        return SimpleNamespace(transform_matrix=np.eye(3), confidence=0.9)

    monkeypatch.setattr(pipeline, "register_images", fake_register)


def _stack(tmp_path, frames, monkeypatch, *, star_stub=True):
    from astrostack import fits_stack

    if star_stub:
        _stub_star_engine(monkeypatch)
    out = tmp_path / "master.fits"
    fits_stack.stack_fits(
        input_paths=[str(f) for f in frames],
        output_path=str(out),
        overwrite=True,
        registration_model="translation",
        register_grbg=True,
        tile_mb=64,
    )
    return out


def test_unreliable_session_switches_to_star_and_keeps_every_frame(
        tmp_path, monkeypatch, capsys):
    """100 % unreliable translation must NOT cull the session or raise —
    it switches the model and the master records AUTO->STAR."""
    from astrostack import fits_stack

    _force_unreliable(monkeypatch)
    frames = _session(tmp_path, n=6)
    out = _stack(tmp_path, frames, monkeypatch)
    with fits.open(out) as hd:
        hdr = hd[0].header
    assert hdr["REGMODEL"] == "AUTO->STAR", hdr["REGMODEL"]
    assert int(hdr["NFRAMES"]) == 6, "the switch must keep the whole session"
    assert int(hdr.get("NSTACK", 6)) == 6, "no frame may be culled after a switch"
    err = capsys.readouterr().err
    assert "auto-switching the session to the star model" in err
    assert fits_stack.AUTO_STAR_SWITCH_FRACTION == 0.05, \
        "the retention budget of the AP-6 acceptance criterion"


def test_healthy_session_stays_on_the_translation_model(tmp_path, monkeypatch):
    """Control: with a healthy gate the model must NOT switch (REGMODEL plain)."""
    frames = _session(tmp_path, n=6)
    out = _stack(tmp_path, frames, monkeypatch)
    with fits.open(out) as hd:
        hdr = hd[0].header
    assert hdr["REGMODEL"] == "TRANSLATION", \
        "a healthy translation session must not claim a star model"
    assert int(hdr["NFRAMES"]) == 6
