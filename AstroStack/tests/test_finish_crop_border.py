"""Card 148 — auto-crop of the dither border (user decision 2026-11-24).

The border where fewer than all frames contribute is 1.4-1.65x noisier and
it dragged the QUAD background fit into a central "dome" (user audit).  The
border is computed EXACTLY from the engine's own REG transforms in HISTORY
(no pixel pass, no guessing) and cropped BEFORE the background fit.
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.integration.services import coverage_border_from_history


def _header_with_shifts(shifts):
    """A HISTORY carrying the engine's REG map lines (fixed format)."""
    import astropy.io.fits as fits

    h = fits.Header()
    h["NAXIS1"] = 100
    h["NAXIS2"] = 100
    for i, (tx, ty) in enumerate(shifts):
        h.add_history(f"REG {i:04d} method=STAR dx={tx} dy={ty} response=1.00000")
        h.add_history(f"REG {i:04d} map0=1.0000000,0.0000000,{tx}")
        h.add_history(f"REG {i:04d} map1=0.0000000,1.0000000,{ty}")
    return h


def test_border_is_the_intersection_of_the_warped_footprints():
    h = _header_with_shifts([(0.0, 0.0), (-20.0, -10.0), (5.0, 8.0)])
    border = coverage_border_from_history(h, (100, 100))
    # left = ceil(20) from the -20 px frame; right = ceil(5); top = ceil(10);
    # bottom = ceil(8)
    assert border == (20, 5, 10, 8)


def test_no_shifts_means_no_border_not_a_zero_border():
    import astropy.io.fits as fits

    h = fits.Header()
    assert coverage_border_from_history(h, (100, 100)) is None
    # a header whose lines cannot be parsed is also None (never guessed)
    h2 = fits.Header()
    h2.add_history("REG 0000 something else entirely")
    assert coverage_border_from_history(h2, (100, 100)) is None


def test_identity_only_session_crops_nothing():
    h = _header_with_shifts([(0.0, 0.0), (0.0, 0.0)])
    assert coverage_border_from_history(h, (100, 100)) == (0, 0, 0, 0)


def test_degenerate_border_is_refused():
    # every frame pushed outside: the intersection is empty -> None (loud)
    h = _header_with_shifts([(60.0, 0.0), (-60.0, 0.0)])
    assert coverage_border_from_history(h, (100, 100)) is None


def test_the_finish_chain_crops_and_stamps_the_border(tmp_path):
    from astropy.io import fits

    from astrostack.integration.services import run_auto_finish

    rng = np.random.default_rng(21)
    H, W = 256, 256
    data = (np.full((3, H, W), 1000.0, dtype=np.float32)
            + rng.normal(0, 5.0, size=(3, H, W)).astype(np.float32))
    master = tmp_path / "master.fits"
    h = _header_with_shifts([(0.0, 0.0), (-30.0, -12.0)])
    hdu = fits.PrimaryHDU(data, header=h)
    hdu.writeto(master)

    out = run_auto_finish(master, data.shape)
    with fits.open(out) as hdul:
        hh = hdul[0].header
        assert (hh["CROPX0"], hh["CROPX1"], hh["CROPY0"], hh["CROPY1"]) == (
            30, 0, 12, 0)
        assert hh["COVBORDER"].startswith("100%")
        # the finish artifact is CROPPED (30 px left, 12 px top)
        assert hdul[0].data.shape[-2:] == (H - 12, W - 30)


def test_the_crop_can_be_turned_off(tmp_path):
    from astropy.io import fits

    from astrostack.integration.services import run_auto_finish

    rng = np.random.default_rng(22)
    data = (np.full((3, 256, 256), 1000.0, dtype=np.float32)
            + rng.normal(0, 5.0, size=(3, 256, 256)).astype(np.float32))
    master = tmp_path / "master.fits"
    fits.PrimaryHDU(data, header=_header_with_shifts([(0.0, 0.0), (-30.0, 0.0)])
                    ).writeto(master)

    out = run_auto_finish(master, data.shape, crop_edges=False)
    with fits.open(out) as hdul:
        assert hdul[0].data.shape[-2:] == (256, 256)   # uncropped
        assert "CROPX0" not in hdul[0].header
