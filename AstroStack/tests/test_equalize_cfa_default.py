"""Regression test for the CFA-equalisation DEFAULT (card 61 §21, 2026-11-18).

Background, measured on 20 M45 10 s frames (repro: alcyone_lab/repro_cfa_gain.py):

    source                     R/G      B/G      delta_e_sky
    raw frame (FITS GRBG)      1.0080   1.0112   -
    stack, equalise OFF        1.0079   1.0137   1.875     <- shipped before this change
    stack, equalise ON         0.9997   1.0006   0.220     <- Siril 1.2.6 is 0.196

So the default must equalise; the two guards below keep it from double-correcting.
The earlier "default over-corrects" claim was a BAYERPAT misreading in that repro
('GRBG' means (0,0)=G, (0,1)=R, (1,0)=B, (1,1)=G) and never described the code.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from astrostack.cli import _build_parser, _resolve_equalize_cfa


def _args(**kw):
    base = dict(equalize_cfa=None, flat=None, cfa_split=False, register_grbg=True)
    base.update(kw)
    return SimpleNamespace(**base)


def test_parser_default_is_auto():
    parser = _build_parser()
    assert parser.parse_args(["stack", "in", "out"]).equalize_cfa is None


def test_parser_no_equalize_switch():
    parser = _build_parser()
    assert parser.parse_args(["stack", "in", "out", "--no-equalize-cfa"]).equalize_cfa is False


def test_equalise_runs_by_default_on_the_debayer_path():
    assert _resolve_equalize_cfa(_args()) is True


def test_auto_is_quiet_without_a_debayer_path():
    assert _resolve_equalize_cfa(_args(register_grbg=False)) is False


def test_explicit_request_without_debayer_path_stays_loud():
    # True must reach the existing validation error instead of silently doing nothing
    assert _resolve_equalize_cfa(_args(equalize_cfa=True, register_grbg=False)) is True


def test_disabled_stays_disabled():
    assert _resolve_equalize_cfa(_args(equalize_cfa=False)) is False


def test_suppressed_when_flat_supplied():
    assert _resolve_equalize_cfa(_args(flat="master_flat.fits")) is False


def test_suppressed_in_cfa_split_mode():
    assert _resolve_equalize_cfa(_args(cfa_split=True)) is False


def test_gains_neutralise_a_synthetic_cast():
    """The mechanism the default relies on: class gains bring a cast to neutral."""
    from astrostack.cfa import debayer_any_pattern
    from astrostack.fits_stack import _equalize_cfa_gains

    mosaic = np.zeros((64, 64), np.float32)
    mosaic[0::2, 0::2] = 100.0   # G  (FITS GRBG row0 = G,R)
    mosaic[0::2, 1::2] = 102.0   # R  -> +2 % cast
    mosaic[1::2, 0::2] = 101.5   # B
    mosaic[1::2, 1::2] = 100.0   # G
    before = debayer_any_pattern(mosaic, "GRBG")
    after = debayer_any_pattern(_equalize_cfa_gains(mosaic, "GRBG"), "GRBG")
    # debayer output order is R, G, B
    ratio_before = float(np.median(before[..., 0]) / np.median(before[..., 1]))
    ratio_after = float(np.median(after[..., 0]) / np.median(after[..., 1]))
    assert ratio_before > 1.01, ratio_before
    assert abs(ratio_after - 1.0) < 0.005, ratio_after
