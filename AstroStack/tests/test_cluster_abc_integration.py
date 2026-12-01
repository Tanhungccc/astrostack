"""Integration and golden tests for Clusters A, B, and C.

Covers:
- Cluster C: Drizzle v2 2x homography scaling parity (banded & in-memory) and
  ``equalize_cfa=True`` on the in-memory non-band path.
- Cluster A (B2_PreFlat2D_BestWB): Pre-BE 2-D chromatic sky flat gating on
  strictly positive pedestals and ``WBMETH`` / ``FINPED`` provenance.
- Cluster B (AutoGHS3): 6% border exclusion, low-DR grey-fog guard,
  compact-nebula D1 floor, 3x3 despiked P99.85 smooth HDR ``HP`` ramp,
  flat/partial-NaN safety, and full E2E ``apply_services`` preview export.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.export import save_jpg_preview, save_png_preview, stretch_to_8bit
from astrostack.fits_stack import RegistrationEstimate
from astrostack.integration.services import ServiceOptions, apply_services, run_auto_finish
from astrostack.stacking.drizzle_io import DrizzleParams, drizzle_fits_reference
import astrostack.stacking.drizzle_v2_stack as dvs
from astrostack.stretch import auto_ghs_params, auto_ghs_stretch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _add_gaussian_star(img: np.ndarray, cy: float, cx: float, amp: float, sigma: float = 1.6) -> None:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    spot = amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma ** 2))
    if img.ndim == 2:
        img += spot.astype(img.dtype)
    else:
        img += spot[..., None].astype(img.dtype)


def _write_cfa_fits(path: Path, data_2d: np.ndarray, *, pattern: str = "RGGB") -> Path:
    hdu = fits.PrimaryHDU(data_2d.astype(np.float32))
    hdu.header["BAYERPAT"] = pattern
    hdu.header["XBAYROFF"] = 0
    hdu.header["YBAYROFF"] = 0
    hdu.writeto(path, overwrite=True)
    return path


def _write_rgb_master(path: Path, rgb_hwc: np.ndarray, *, extra_header: dict | None = None) -> Path:
    chw = np.moveaxis(rgb_hwc.astype(np.float32), -1, 0)
    hdu = fits.PrimaryHDU(chw)
    hdu.header["CTYPE1"] = "RA---TAN"
    hdu.header["CTYPE2"] = "DEC--TAN"
    if extra_header:
        for k, v in extra_header.items():
            hdu.header[k] = v
    hdu.writeto(path, overwrite=True)
    return path


def _make_rg_bayer_star_field(h: int, w: int, stars: list[tuple[float, float, float]]) -> np.ndarray:
    canvas = np.full((h, w), 100.0, dtype=np.float32)
    for cy, cx, amp in stars:
        _add_gaussian_star(canvas, cy, cx, amp, sigma=1.4)
    return canvas


# ---------------------------------------------------------------------------
# Cluster C: Drizzle v2 2x homography + equalize_cfa
# ---------------------------------------------------------------------------

def test_drizzle_v2_scale2_homography_band_and_inmemory_parity(tmp_path, monkeypatch):
    """Both banded ``drizzle_fits_reference`` and in-memory ``stack_drizzle_v2``
    scale ``est.homography`` by ``diag(2, 2, 1)`` when ``scale=2.0``.
    """
    h, w = 32, 32
    ref_y, ref_x = 14.0, 16.0
    dx, dy = 2.0, -1.0  # frame1 star sits at (ref_x - dx, ref_y - dy) -> shifted to ref

    f0 = _make_rg_bayer_star_field(h, w, [(ref_y, ref_x, 2000.0)])
    f1 = _make_rg_bayer_star_field(h, w, [(ref_y - dy, ref_x - dx, 2000.0)])
    p0 = _write_cfa_fits(tmp_path / "f0.fits", f0, pattern="RGGB")
    p1 = _write_cfa_fits(tmp_path / "f1.fits", f1, pattern="RGGB")

    h0 = np.eye(3, dtype=np.float64)
    # Forward homography src -> ref: x_ref = x_src + dx, y_ref = y_src + dy
    h1 = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64)
    identity_map = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    est0 = RegistrationEstimate(source_map=identity_map, response=0.95, method="homography", dx=0.0, dy=0.0, homography=h0)
    est1 = RegistrationEstimate(source_map=identity_map, response=0.95, method="homography", dx=dx, dy=dy, homography=h1)

    band_out = tmp_path / "band_2x.fits"
    drizzle_fits_reference(
        [p0, p1],
        [est0, est1],
        band_out,
        (h, w),
        DrizzleParams(scale=2.0, pixfrac=0.9, cfa="RGGB", model="homography"),
        band_rows=16,
        overwrite=True,
    )

    monkeypatch.setattr(
        dvs,
        "_estimate_registrations",
        lambda paths, *, model, min_quality: ([est0, est1], "homography"),
    )
    mem_out = tmp_path / "mem_2x.fits"
    dvs.stack_drizzle_v2(
        [p0, p1],
        mem_out,
        scale=2.0,
        pixfrac=0.9,
        cfa_pattern="RGGB",
        registration_model="homography",
        output_mode="cfa",
        device="cpu",
        overwrite=True,
    )

    with fits.open(band_out) as hb, fits.open(mem_out) as hm:
        img_band = hb[0].data.astype(np.float32)
        img_mem = hm[0].data.astype(np.float32)

    assert img_band.shape == (3, 64, 64)
    assert img_mem.shape == (3, 64, 64)
    # Peak in 2x coordinates must sit near (2*ref_y, 2*ref_x) = (28, 32), not blurred/shifted
    py_b, px_b = np.unravel_index(np.nanargmax(img_band[1]), img_band[1].shape)
    py_m, px_m = np.unravel_index(np.nanargmax(img_mem[1]), img_mem[1].shape)
    assert abs(py_b - 2 * ref_y) <= 1.5 and abs(px_b - 2 * ref_x) <= 1.5
    assert abs(py_m - 2 * ref_y) <= 1.5 and abs(px_m - 2 * ref_x) <= 1.5
    np.testing.assert_allclose(img_band, img_mem, rtol=1e-4, atol=1e-2)


def test_drizzle_v2_inmemory_equalize_cfa_levels_channel_imbalance(tmp_path, monkeypatch):
    """``stack_drizzle_v2(..., equalize_cfa=True)`` on the <=128-row in-memory
    path runs per-frame CFA gain equalisation before normalizing & stacking.
    """
    h, w = 32, 32
    cfa = np.zeros((h, w), dtype=np.float32)
    # RGGB: R at (even, even) deficient by 25%, G=1000, B=1000
    cfa[0::2, 0::2] = 750.0
    cfa[0::2, 1::2] = 1000.0
    cfa[1::2, 0::2] = 1000.0
    cfa[1::2, 1::2] = 1000.0
    p0 = _write_cfa_fits(tmp_path / "eq0.fits", cfa, pattern="RGGB")
    p1 = _write_cfa_fits(tmp_path / "eq1.fits", cfa, pattern="RGGB")

    identity_map = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    est = RegistrationEstimate(source_map=identity_map, response=0.95, method="phase", dx=0.0, dy=0.0)
    monkeypatch.setattr(dvs, "_estimate_registrations", lambda paths, *, model, min_quality: ([est, est], "translation"))

    out = tmp_path / "eq_out.fits"
    dvs.stack_drizzle_v2(
        [p0, p1],
        out,
        scale=1.0,
        cfa_pattern="RGGB",
        output_mode="rgb",
        equalize_cfa=True,
        device="cpu",
        overwrite=True,
    )
    with fits.open(out) as hdul:
        rgb = hdul[0].data.astype(np.float32)
    assert rgb.shape == (3, h, w)
    r_med = float(np.median(rgb[0, 4:-4, 4:-4]))
    g_med = float(np.median(rgb[1, 4:-4, 4:-4]))
    assert abs(r_med / max(g_med, 1e-6) - 1.0) < 0.03


# ---------------------------------------------------------------------------
# Cluster A (B2_PreFlat2D_BestWB): Pre-BE Flat2D + provenance
# ---------------------------------------------------------------------------

def test_run_auto_finish_preflat_positive_vs_nonpositive_pedestal(tmp_path):
    """``run_auto_finish`` applies ``Flat2D+BE`` when sky medians are strictly
    positive (reducing smooth R/B chromatic gradient) and skips cleanly when
    the pedestal is non-positive.
    """
    h, w = 192, 192
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / (w - 1)
    ny = yy / (h - 1)

    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 100.0 + 4.5 * (nx - 0.5) - 3.5 * (ny - 0.5)
    base[..., 1] = 100.0
    base[..., 2] = 100.0 - 4.0 * (nx - 0.5) + 4.0 * (ny - 0.5)
    base += rng.normal(0.0, 0.3, size=base.shape).astype(np.float32)
    for sy, sx in [(40, 40), (50, 150), (140, 60), (150, 145), (96, 96)]:
        _add_gaussian_star(base, sy, sx, 250.0, sigma=1.8)

    pos_path = _write_rgb_master(tmp_path / "pos.fits", base)
    fin_pos = run_auto_finish(pos_path, (h, w), finish_denoiser="nlmeans", crop_edges=False)
    with fits.open(fin_pos) as hp:
        hdr_pos = hp[0].header
        assert hdr_pos["PREFLAT"] is True
        assert "Flat2D+BE(" in hdr_pos["FINCHAIN"]
        assert "WBMETH" in hdr_pos
        assert "FINPED" in hdr_pos

    neg_base = base - 102.0  # negative sky median
    neg_path = _write_rgb_master(tmp_path / "neg.fits", neg_base)
    fin_neg = run_auto_finish(neg_path, (h, w), finish_denoiser="nlmeans", crop_edges=False)
    with fits.open(fin_neg) as hn:
        hdr_neg = hn[0].header
        assert hdr_neg["PREFLAT"] is False
        assert "Flat2D+" not in hdr_neg["FINCHAIN"]


# ---------------------------------------------------------------------------
# Cluster B: AutoGHS3 golden curves, edge guards, and full E2E export
# ---------------------------------------------------------------------------

def test_auto_ghs_border_exclusion_ignores_purple_dither_rim():
    """Bright edge artifacts in the outer 6% border must not inflate ``hi``."""
    rng = np.random.default_rng(11)
    img = np.full((200, 200, 3), 0.05, dtype=np.float32)
    img += rng.normal(0.0, 0.002, size=img.shape).astype(np.float32)
    _add_gaussian_star(img, 100, 100, 0.4, sigma=8.0)
    # 4 px (< 6% of 200) purple dither rim
    img[:4, :, 0] = 100.0
    img[:4, :, 2] = 100.0

    p = auto_ghs_params(img)
    assert p.hi < 2.0


def test_auto_ghs_low_dr_guard_prevents_grey_fog():
    """A low-DR noisy stack (e.g. Drizzle 2x CFA with dr_hi ~ 12.5) must NOT
    leave stretched sky near ~0.18 (~46/255 grey fog); gamma toe keeps sky
    anchored close to ``target_sky`` (<= 0.05).
    """
    rng = np.random.default_rng(19)
    sky = rng.normal(0.10, 0.02, size=(128, 128, 3)).astype(np.float32)
    _add_gaussian_star(sky, 64, 64, 0.28, sigma=3.5)

    out, p = auto_ghs_stretch(sky, return_params=True)
    assert p.dr_hi < 20.0
    assert p.gamma > 1.0
    assert p.sp1 <= 0.45 * p.target_sky + 1e-4

    sky_med_stretched = float(np.median(out[:40, :40]))
    assert sky_med_stretched <= 0.055


def test_auto_ghs_compact_nebula_gets_healthy_d1_stretch():
    """Compact nebulae with moderate DR must get a healthy ``d1`` stretch and
    visible nebula-over-sky lift rather than collapsing near ``d1=0.1``.
    """
    rng = np.random.default_rng(23)
    img = rng.normal(1.0, 0.02, size=(192, 192, 3)).astype(np.float32)
    # Small compact bright ring (~4% area), dr_hi ~ 75
    yy, xx = np.mgrid[0:192, 0:192].astype(np.float32)
    r = np.hypot(yy - 96, xx - 96)
    ring = 1.6 * np.exp(-((r - 18.0) ** 2) / (2.0 * 4.0 ** 2))
    img[..., 0] += ring
    img[..., 1] += 0.6 * ring
    img[..., 2] += 0.5 * ring

    out, p = auto_ghs_stretch(img, return_params=True)
    assert p.k_black < 2.8
    assert p.d1 >= 0.8
    sky_med = float(np.median(out[:40, :40]))
    ring_mask = (r >= 15.0) & (r <= 21.0)
    neb_med = float(np.median(out[ring_mask]))
    assert 0.02 <= sky_med <= 0.055
    assert neb_med - sky_med >= 0.15


def test_auto_ghs_extended_core_smooth_hdr_hp_ramp():
    """Extended high-SNR cores lower ``hp`` smoothly toward 0.76 while single
    1-pixel spikes are rejected by the 3x3 despike filter.
    """
    rng = np.random.default_rng(29)
    diffuse = rng.normal(0.05, 0.002, size=(160, 160, 3)).astype(np.float32)
    _add_gaussian_star(diffuse, 80, 80, 0.05, sigma=14.0)
    # Inject isolated 1-pixel hot spikes that must NOT falsely trigger HDR
    diffuse[30, 30] = 5.0
    diffuse[120, 110] = 5.0

    hdr_core = rng.normal(0.05, 0.002, size=(160, 160, 3)).astype(np.float32)
    _add_gaussian_star(hdr_core, 80, 80, 1.2, sigma=14.0)

    p_diff = auto_ghs_params(diffuse)
    out_hdr, p_hdr = auto_ghs_stretch(hdr_core, return_params=True)
    assert p_diff.hp >= 0.90
    assert 0.75 <= p_hdr.hp <= 0.80
    # Extended HDR core gradient survives near radius 10 without clipping to 1.0
    assert float(out_hdr[80, 70].mean()) < 0.99


def test_auto_ghs_degenerate_flat_and_partial_nan_safe():
    """Flat constant frames and sparse NaNs work cleanly without raising or
    turning the full image black/NaN.
    """
    flat = np.full((64, 64, 3), 0.2, dtype=np.float32)
    out_flat, p_flat = auto_ghs_stretch(flat, return_params=True)
    assert p_flat.degenerate is True
    assert np.isfinite(out_flat).all()
    u8_flat = stretch_to_8bit(flat, method="auto_ghs")
    assert u8_flat.dtype == np.uint8 and u8_flat.max() <= 15

    partial_nan = np.random.default_rng(31).normal(0.1, 0.01, size=(64, 64, 3)).astype(np.float32)
    _add_gaussian_star(partial_nan, 32, 32, 0.5, sigma=3.0)
    partial_nan[:4, :4, :] = np.nan
    out_nan = auto_ghs_stretch(partial_nan)
    assert np.isnan(out_nan[:4, :4]).all()
    assert np.isfinite(out_nan[8:, 8:]).all()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        u8_nan = stretch_to_8bit(partial_nan, method="auto_ghs")
        assert u8_nan.shape == (64, 64, 3)
        assert any("non-finite" in str(item.message) for item in w)


def test_export_previews_use_auto_ghs_and_e2e_apply_services(tmp_path):
    """``save_jpg_preview``, ``save_png_preview``, and E2E ``apply_services``
    produce clean dark-sky stretched previews alongside stamped ``_finish.fits``.
    """
    rng = np.random.default_rng(41)
    img = rng.normal(100.0, 0.4, size=(192, 192, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:192, 0:192].astype(np.float32)
    nx = xx / 191.0
    img[..., 0] += 3.0 * (nx - 0.5)
    img[..., 2] -= 3.0 * (nx - 0.5)
    for cy, cx in [
        (30, 30), (35, 140), (70, 70), (110, 45), (145, 150), (160, 60),
        (50, 100), (96, 96), (120, 130), (80, 150), (155, 110), (60, 30),
        (130, 35), (40, 165), (165, 165), (25, 90), (85, 50), (140, 95),
    ]:
        _add_gaussian_star(img, cy, cx, 80.0, sigma=2.2)

    jpg_direct = save_jpg_preview(img, tmp_path / "direct.jpg")
    png_direct = save_png_preview(img, tmp_path / "direct.png")
    assert jpg_direct.exists() and jpg_direct.stat().st_size > 0
    assert png_direct.exists() and png_direct.stat().st_size > 0

    master = _write_rgb_master(tmp_path / "master.fits", img)
    res = apply_services(
        master,
        ServiceOptions(auto_finish=True, export_format="both", finish_denoiser="nlmeans"),
    )
    assert res.finish_path is not None and res.finish_path.exists()
    with fits.open(res.finish_path) as hdul:
        assert hdul[0].header["PREFLAT"] is True
        assert "NLmeans" in hdul[0].header["FINCHAIN"]
    assert len(res.export_paths) == 2
    assert all(p.exists() and p.stat().st_size > 0 for p in res.export_paths)


def test_preview_auto_ghs_matches_export_and_gui_selects_for_master(tmp_path):
    """``render_display_uint8(..., stretch='auto_ghs')`` / ``_load_fits_preview``
    use the same AutoGHS3 curve as ``export.py`` (deep sky ~10/255 vs ASIF 38/255),
    and ``PreviewPanel.show_fits`` auto-selects ``'auto_ghs'`` for stacked/finish masters.
    """
    from astrostack.preview import DEFAULT_STRETCH, _load_fits_preview, create_preview, render_display_uint8

    assert DEFAULT_STRETCH == "auto"

    rng = np.random.default_rng(51)
    img = rng.normal(100.0, 0.4, size=(128, 128, 3)).astype(np.float32)
    _add_gaussian_star(img, 64, 64, 150.0, sigma=4.0)

    disp = render_display_uint8(img, stretch="auto_ghs")
    exp = stretch_to_8bit(img, method="auto_ghs")
    assert disp.shape == (128, 128, 3) and disp.dtype == np.uint8
    assert float(np.median(disp[:30, :30])) <= 15.0
    assert float(np.median(np.abs(disp.astype(np.int16) - exp.astype(np.int16)))) <= 2.0

    master = _write_rgb_master(tmp_path / "stack_finish.fits", img, extra_header={"PREFLAT": True})
    loaded = _load_fits_preview(master, stretch="auto_ghs")
    assert float(np.median(loaded[:30, :30])) <= 15.0
    cli_png = tmp_path / "cli_auto_ghs.png"
    create_preview(master, cli_png, stretch="auto_ghs")
    assert cli_png.exists() and cli_png.stat().st_size > 0

    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from astrostack.gui.main_window import PreviewPanel

    app = QApplication.instance() or QApplication([])
    panel = PreviewPanel()
    assert panel.stretch_combo.currentText() == "auto"
    assert panel.stretch_combo.findText("auto_ghs") >= 0
    panel.show_fits(master)
    assert panel.stretch_combo.currentText() == "auto_ghs"
    assert panel._current_array is not None
    assert float(np.median(panel._current_array[:30, :30])) <= 15.0
    panel.close()
    _ = app


def test_auto_ghs_preserves_negative_sky_tail_and_resists_zero_clipped_sky():
    """``stretch_to_8bit(..., method='auto_ghs', neutralize=True)`` must keep the
    negative sky tail unclipped so sky sigma does not collapse to 0 (which used
    to push d1=10 and produce rainbow sky confetti), and pre-zero-clipped inputs
    must still recover sky sigma from the positive tail.
    """
    rng = np.random.default_rng(83)
    img = rng.normal(95.0, 1.5, size=(160, 160, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:160, 0:160].astype(np.float32)
    r = np.hypot(yy - 80, xx - 80)
    ring = 28.0 * np.exp(-((r - 16.0) ** 2) / (2.0 * 3.5 ** 2))
    img[..., 0] += ring
    img[..., 1] += 0.5 * ring
    for sy, sx in [(30, 120), (125, 35), (40, 40), (120, 120)]:
        _add_gaussian_star(img, sy, sx, 120.0, sigma=2.0)

    u8 = stretch_to_8bit(img, method="auto_ghs", neutralize=True)
    sky_u8 = u8[:35, :35].astype(np.float32)
    chroma_sd = float(np.std(sky_u8 - sky_u8.mean(axis=2, keepdims=True)))
    assert float(np.median(sky_u8)) <= 16.0
    assert chroma_sd <= 6.0

    # Even if an upstream step already zero-clipped half the background at 0:
    clipped = np.clip(img - 95.0, 0.0, None)
    p = auto_ghs_params(clipped)
    assert p.sky_sig > 0.3
    assert p.d1 < 5.0


def test_run_auto_finish_stamps_spcc_v2_and_spcc_neutral(tmp_path, monkeypatch):
    """``_run_auto_finish_inner`` must read ``PhotometricCalibrationResult`` fields
    correctly, fall back to ``SPCC-FALLBACK-STARWB`` via ``star_white_balance``
    when ``gain_not_significant`` fires on a star field, and only land on
    ``SPCC-NEUTRAL`` when fewer than 3 stars are available.
    """
    from astropy.wcs import WCS
    import astrostack.finish_guided as fg
    import astrostack.integration.services as svc
    from astrostack.photometric_calib import PCCProvenance, PhotometricCalibrationResult

    h, w = 128, 128
    img = np.random.default_rng(71).normal(100.0, 0.4, size=(h, w, 3)).astype(np.float32)
    _add_gaussian_star(img, 64, 64, 200.0, sigma=2.0)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [10.0, 20.0]
    wcs.wcs.crpix = [64.0, 64.0]
    wcs.wcs.cdelt = [-0.0005, 0.0005]

    monkeypatch.setattr(fg, "solve_stack_wcs", lambda *a, **k: (wcs, 0.5, tmp_path / "dummy.cat"))
    monkeypatch.setattr(fg, "build_protect_mask", lambda *a, **k: (np.zeros((h, w), np.float32), {}))
    monkeypatch.setattr(fg, "guided_finish_pass", lambda rgb, mask: rgb)
    monkeypatch.setattr(svc, "_spcc_assets_for_header", lambda hdr: (tmp_path, "seestar", []))

    import astrostack.celestial.calib.pcc_v2 as pcc2

    def fake_pcc_ok(rgb, w, **kwargs):
        prov = PCCProvenance(
            catalog_source="siril_xp_pack", n_detected=0, n_catalog=50,
            n_pairs=25, n_usable=22, flags_rejected={}, outlier_ratio=0.0,
            r_squared=0.99, gains=(1.05, 1.0, 0.96), fallback_reason=None,
            linear_input=True, engine="v2",
        )
        return PhotometricCalibrationResult(
            rgb=rgb, gains=(1.05, 1.0, 0.96), offsets=(0.0, 0.0, 0.0),
            n_matches=22, n_outliers_removed=3, r_squared=0.99,
            method="v2", fallback_reason=None, provenance=prov,
        )

    monkeypatch.setattr(pcc2, "photometric_color_calibration_v2", fake_pcc_ok)
    m1 = _write_rgb_master(tmp_path / "m_spcc.fits", img)
    f1 = run_auto_finish(m1, (h, w), finish_denoiser="nlmeans", crop_edges=False)
    with fits.open(f1) as hd1:
        assert hd1[0].header["WBMETH"] == "SPCC-V2"
        assert "SPCC-V2" in hd1[0].header["FINCHAIN"]

    def fake_pcc_neutral(rgb, w, **kwargs):
        from astrostack.errors import StackError
        raise StackError("gain_not_significant (B 1.000 +/- 0.005)")

    monkeypatch.setattr(pcc2, "photometric_color_calibration_v2", fake_pcc_neutral)
    # 1 star in img -> star_white_balance finds < 3 stars -> honest SPCC-NEUTRAL
    m2 = _write_rgb_master(tmp_path / "m_neutral.fits", img)
    f2 = run_auto_finish(m2, (h, w), finish_denoiser="nlmeans", crop_edges=False)
    with fits.open(f2) as hd2:
        assert hd2[0].header["WBMETH"] == "SPCC-NEUTRAL"
        assert "SPCC-NEUTRAL" in hd2[0].header["FINCHAIN"]

    # Rich star field + gain_not_significant -> must fall back to SPCC-FALLBACK-STARWB
    import astrostack.color_calib as cc
    monkeypatch.setattr(
        cc,
        "star_white_balance",
        lambda rgb, enable_fallback=False, **kw: (
            rgb.astype(np.float32) * np.array([0.75, 1.0, 1.25], dtype=np.float32),
            (0.75, 1.0, 1.25),
            18,
        ),
    )
    m3 = _write_rgb_master(tmp_path / "m_starwb.fits", img)
    f3 = run_auto_finish(m3, (h, w), finish_denoiser="nlmeans", crop_edges=False)
    with fits.open(f3) as hd3:
        assert hd3[0].header["WBMETH"] == "SPCC-FALLBACK-STARWB"
        assert "SPCC-FALLBACK-STARWB" in hd3[0].header["FINCHAIN"]
        assert abs(float(hd3[0].header["WBGAINR"]) - 0.75) < 1e-3
        assert abs(float(hd3[0].header["WBGAINB"]) - 1.25) < 1e-3
        assert int(hd3[0].header["WBSTARS"]) == 18


def test_apply_services_color_calibrate_preserves_preflat_for_auto_finish(tmp_path):
    """Enabling both ``color_calibrate`` and ``auto_finish`` must keep ``PREFLAT=True``
    and unclipped sky input for ``run_auto_finish`` (regression for Lỗi A/B)."""
    rng = np.random.default_rng(101)
    h, w = 192, 192
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / (w - 1)) * 2.0 - 1.0
    ny = (yy / (h - 1)) * 2.0 - 1.0
    r2 = nx * nx + ny * ny

    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 1200.0 + 10.0 * r2 + rng.normal(0.0, 2.0, (h, w)).astype(np.float32)
    base[..., 1] = 1200.0 + 6.0 * r2 + rng.normal(0.0, 2.0, (h, w)).astype(np.float32)
    base[..., 2] = 1200.0 + 11.0 * r2 + rng.normal(0.0, 2.0, (h, w)).astype(np.float32)
    for cy, cx in [(40, 40), (50, 150), (140, 60), (150, 145), (96, 96), (70, 120), (120, 75), (30, 100), (160, 100), (100, 30), (100, 160)]:
        _add_gaussian_star(base, cy, cx, 300.0, sigma=1.8)

    master = _write_rgb_master(tmp_path / "master.fits", base)
    res = apply_services(
        master,
        ServiceOptions(
            color_calibrate=True,
            auto_finish=True,
            finish_denoiser="nlmeans",
            finish_bg_tile=48,
            finish_crop=False,
        ),
    )
    assert res.finish_path is not None and res.finish_path.exists()
    with fits.open(res.finish_path) as hdul:
        hdr = hdul[0].header
        fin = np.moveaxis(hdul[0].data.astype(np.float32), 0, -1)
    assert hdr["PREFLAT"] is True
    assert "Flat2D+BE(" in hdr["FINCHAIN"]
    # Quadratic vignetting corners must stay flat and neutral relative to interior
    mid_med = np.median(fin[50:80, 50:80], axis=(0, 1))
    tr_med = np.median(fin[8:28, w - 28:w - 8], axis=(0, 1))
    assert float(np.max(np.abs(tr_med - mid_med))) < 1.5
    assert float(abs((tr_med[0] - tr_med[2]) - (mid_med[0] - mid_med[2]))) < 0.25


def test_extended_object_mask_ignores_steep_corner_vignetting():
    """Steep radial vignetting (+10 ADU at corners) must not be masked as nebula."""
    from astrostack.postprocess import extended_object_mask

    rng = np.random.default_rng(202)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / (w - 1)) * 2.0 - 1.0
    ny = (yy / (h - 1)) * 2.0 - 1.0
    r2 = nx * nx + ny * ny
    img = (1200.0 + 5.5 * (r2 ** 1.5) + rng.normal(0.0, 2.5, (h, w))).astype(np.float32)
    neb = ((yy - 128) ** 2 + (xx - 128) ** 2) < 28 ** 2
    img[neb] += 25.0

    mask = extended_object_mask(img)
    assert mask[neb].mean() > 0.95
    assert mask[:32, -32:].mean() < 0.05
    assert mask[-32:, :32].mean() < 0.05

