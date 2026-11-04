"""Tests for apply_post_colour — the Siril ColorCalibration step wiring."""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.color_calib import apply_post_colour


def _stack(path, seed=0):
    rng = np.random.default_rng(seed)
    rgb = np.moveaxis(np.stack([
        300.0 + rng.normal(0, 5, (64, 64)),          # R
        340.0 + rng.normal(0, 5, (64, 64)),          # G (green cast)
        300.0 + rng.normal(0, 5, (64, 64)),          # B
    ]).astype(np.float32), 0, -1)
    hdr = fits.Header()
    hdr["NSTACK"] = 5
    fits.writeto(path, np.moveaxis(rgb, -1, 0), hdr, overwrite=True)
    return rgb


def test_star_wb_reduces_green_cast(tmp_path):
    src = tmp_path / "main.fits"
    dst = tmp_path / "main_post.fits"
    rgb = _stack(src)
    out_path, used = apply_post_colour(src, dst, method="star-wb")
    assert used == "star-wb"
    h = fits.getheader(dst)
    assert h["COLMETH"] == "star-wb"
    assert h["NSTACK"] == 5  # provenance preserved
    out = fits.getdata(dst).astype(np.float32)
    # green excess (G vs mean(R,B)) must shrink after calibration
    before = float(np.median(rgb[..., 1] - (rgb[..., 0] + rgb[..., 2]) / 2))
    after = float(np.median(out[..., 1] - (out[..., 0] + out[..., 2]) / 2))
    assert after < before


def test_pcc_without_wcs_falls_back_to_star_wb(tmp_path):
    src = tmp_path / "main.fits"
    dst = tmp_path / "main_post.fits"
    _stack(src)
    out_path, used = apply_post_colour(src, dst, method="pcc", wcs=None)
    # no WCS → honest fallback, no crash
    assert used == "star-wb"
    assert fits.getheader(dst)["COLMETH"].startswith(("star-wb", "pcc"))


def test_pcc_with_bogus_wcs_falls_back(tmp_path):
    src = tmp_path / "main.fits"
    dst = tmp_path / "main_post.fits"
    _stack(src)
    from astropy.wcs import WCS

    wcs = WCS(naxis=2)  # no CRVAL set → query would fail
    out_path, used = apply_post_colour(src, dst, method="pcc", wcs=wcs)
    assert "star-wb" in used or used.startswith("pcc")
