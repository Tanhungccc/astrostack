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


def test_excessive_history_border_never_crashes_or_overcrops(tmp_path):
    """NGC7023 regression: history border +28 margin > width must never produce 0-px slice / ZeroDivisionError."""
    from astropy.io import fits

    from astrostack.fits_meta import clamp_crop_border
    from astrostack.integration.services import run_auto_finish

    # Check hard safety clamp explicitly
    assert clamp_crop_border(566, 568, 722, 613, 1920, 1080) == (270, 270, 480, 480)
    assert clamp_crop_border(20, 20, 20, 20, 60, 60) == (0, 0, 0, 0)

    rng = np.random.default_rng(101)
    H, W = 256, 256
    data = (
        np.full((3, H, W), 1200.0, dtype=np.float32)
        + rng.normal(0, 4.0, size=(3, H, W)).astype(np.float32)
    )
    # Shifts (-126, 0) and (126, 0): 126 + 126 = 252 -> +28 margin would exceed W=256!
    h = _header_with_shifts([(0.0, 0.0), (-126.0, -40.0), (126.0, 40.0)])
    h["NAXIS1"] = W
    h["NAXIS2"] = H
    master = tmp_path / "ngc7023_extreme.fits"
    fits.PrimaryHDU(data, header=h).writeto(master, overwrite=True)

    out = run_auto_finish(master, data.shape, finish_denoiser="nlmeans", crop_edges=True)
    with fits.open(out) as hdul:
        oh, ow = hdul[0].data.shape[-2:]
        assert oh >= H // 2 and ow >= W // 2
        assert oh >= 64 and ow >= 64


def test_explicit_crop_headers_and_85pct_inscribed_altaz_rotation(tmp_path):
    """CROPTOP/CROPBOT/CROPLEFT/CROPRIGHT take precedence; rotated maps exclude wedges."""
    import math
    from astropy.io import fits

    from astrostack.fits_meta import inscribed_coverage_border_from_maps
    from astrostack.integration.services import run_auto_finish

    H, W = 300, 300
    # Build 20 frames with half rotated by 25 deg around center (creates triangular low-cov wedges)
    cx, cy = W * 0.5, H * 0.5
    maps = []
    for i in range(20):
        th = math.radians(25.0 if i >= 10 else 0.0)
        ca, sa = math.cos(th), math.sin(th)
        tx = cx - ca * cx + sa * cy
        ty = cy - sa * cx - ca * cy
        maps.append(((ca, -sa, tx), (sa, ca, ty)))
    l, r, t, b = inscribed_coverage_border_from_maps(maps, H, W, min_cov_frac=0.85)
    assert max(l, r, t, b) > 0
    assert (W - l - r) >= W // 2 and (H - t - b) >= H // 2

    rng = np.random.default_rng(102)
    data = (
        np.full((3, H, W), 1000.0, dtype=np.float32)
        + rng.normal(0, 3.0, size=(3, H, W)).astype(np.float32)
    )
    h = fits.Header()
    h["CROPLEFT"], h["CROPRIGHT"], h["CROPTOP"], h["CROPBOT"] = 18, 22, 14, 30
    master = tmp_path / "rot_master.fits"
    fits.PrimaryHDU(data, header=h).writeto(master, overwrite=True)
    out = run_auto_finish(master, data.shape, finish_denoiser="nlmeans", crop_edges=True)
    with fits.open(out) as hdul:
        assert hdul[0].data.shape[-2:] == (H - 44, W - 40)


def test_legacy_edge_trim_cleans_noisy_and_empty_sky_chromatic_wedges():
    """Legacy detector trims high-MAD or empty-sky chromatic borders, never real nebulae."""
    from astrostack.integration.services import _detect_legacy_edge_trim

    rng = np.random.default_rng(103)
    H, W = 512, 512
    clean = np.full((H, W, 3), 1500.0, dtype=np.float32) + rng.normal(
        0, 5.0, size=(H, W, 3)
    ).astype(np.float32)
    # 1. Inject high-MAD partial coverage wedge in top 32 px + empty-sky B-excess wedge in bottom 32 px
    noisy_wedge = clean.copy()
    noisy_wedge[:32] += rng.normal(0, 10.0, size=(32, W, 3)).astype(np.float32)
    noisy_wedge[-32:, :, 2] += 18.0
    l, r, t, b = _detect_legacy_edge_trim(noisy_wedge)
    assert t >= 32 and b >= 32
    assert l == 0 and r == 0

    # 2. Bright H-alpha nebula filling the bottom 64 px (G also rises > 2*mad) -> must NOT trim!
    neb = clean.copy()
    neb[-64:, :, 0] += 80.0
    neb[-64:, :, 1] += 35.0
    assert _detect_legacy_edge_trim(neb) == (0, 0, 0, 0)
