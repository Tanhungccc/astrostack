"""AP-41 tests: Spatially-Varying Poly2+Ridge PSF Field + OLA Target-PSF Wavelet-RL."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from astrostack.ai import spatial_deconv as sd


def _make_moffat_field(
    *,
    h: int = 320,
    w: int = 320,
    center_fwhm: float = 3.6,
    corner_fwhm: float = 4.6,
    corner_ab: float = 1.45,
    beta: float = 4.5,
    amp: float = 14000.0,
    bright_star_amp: float | None = None,
    seed: int = 11,
    add_nan_border: bool = True,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 1200.0, dtype=np.float32) + rng.normal(0.0, 12.0, (h, w, 3)).astype(np.float32)
    yy, xx = np.mgrid[:h, :w]

    # Grid of 5x5 stars so all 3x3 cells have multiple clean isolated stars
    coords_y = np.linspace(38, h - 38, 5)
    coords_x = np.linspace(38, w - 38, 5)
    for cy in coords_y:
        for cx in coords_x:
            u = 2.0 * cx / w - 1.0
            v = 2.0 * cy / h - 1.0
            r2_uv = min(1.0, 0.5 * (u * u + v * v))
            fwhm = center_fwhm + (corner_fwhm - center_fwhm) * r2_uv
            ab = 1.0 + (corner_ab - 1.0) * r2_uv
            theta = float(np.arctan2(v, u))
            f_maj = fwhm * np.sqrt(ab)
            f_min = fwhm / np.sqrt(ab)
            den = 2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0)
            amaj = f_maj / den
            amin = f_min / den
            dx = xx - cx
            dy = yy - cy
            ct, st = np.cos(theta), np.sin(theta)
            xr = dx * ct + dy * st
            yr = -dx * st + dy * ct
            star = amp * (1.0 + (xr / amaj) ** 2 + (yr / amin) ** 2) ** (-beta)
            img += star[..., None].astype(np.float32)

    if bright_star_amp is not None:
        cy_b, cx_b = h * 0.52, w * 0.48
        den = 2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0)
        alpha_b = center_fwhm / den
        r2_b = (xx - cx_b) ** 2 + (yy - cy_b) ** 2
        img += (bright_star_amp * (1.0 + r2_b / (alpha_b * alpha_b)) ** (-beta))[..., None].astype(np.float32)

    if add_nan_border:
        img[:4, :12, :] = np.nan
        img[14:17, 20:24, 1] = np.nan
    return img


def test_rust_vs_python_psf_and_ola_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rust and Python paths must stay <= 1e-4 peak-normalized parity and preserve NaNs."""
    img = _make_moffat_field(h=280, w=280, center_fwhm=3.4, corner_fwhm=3.4, corner_ab=1.0, beta=5.0, seed=0)

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    fld_rs = sd.estimate_psf_field_poly2(img)
    _, rgb_rs = sd.estimate_rgb_psf_fields(img)
    assert fld_rs.backend == "rust"

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    fld_py = sd.estimate_psf_field_poly2(img)
    assert fld_py.backend == "python"
    assert abs(fld_rs.fwhm_center - fld_py.fwhm_center) < 0.01

    cfg = sd.OLAConfig(
        mode="target_psf", target_c=0.80, fwhm_floor=2.02, tile=384, overlap=48, pad=24,
        iterations=14, iters_per_ch=(14, 12, 11), reg_lambda=1.0 / 900.0,
        stop_criterion=0.0005, snr_gate_lo=2.0, snr_gate_hi=6.0,
        snr_dilate_ksize=11, snr_blur_sigma=2.3, sat_frac_ref=0.85,
        bright_damp=True, wavelet_grain_snr_hi=14.0,
    )
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    out_rs, _, b_rs = sd._deconvolve_spatial_ola(img, fld_rs, cfg, per_channel_fields=rgb_rs)
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    out_py, _, b_py = sd._deconvolve_spatial_ola(img, fld_rs, cfg, per_channel_fields=rgb_rs)

    assert b_rs == "rust" and b_py == "python"
    assert np.array_equal(np.isnan(out_rs), np.isnan(out_py))
    expected_nan = np.any(np.isnan(img), axis=-1, keepdims=True).repeat(3, axis=-1)
    assert np.array_equal(np.isnan(out_rs), expected_nan)
    pk = float(np.nanmax(img))
    max_rel = float(np.nanmax(np.abs(out_rs - out_py))) / pk
    assert max_rel <= 1e-4, f"Rust/Python OLA parity drifted: {max_rel:.3e}"


def test_skip_guards_nyquist_uncertain_no_psf_and_high_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    """All safety gates return unchanged bit-identical pixels + proper SKIP modes."""
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")

    # 1) UNCERTAIN regime guard
    img = _make_moffat_field()
    r_unc = sd.deconvolve_spatially_varying(img, scene_class="UNCERTAIN")
    assert r_unc.ap41_mode == "SKIP_UNCERTAIN"
    np.testing.assert_array_equal(r_unc.image, img)

    # 2) Nyquist undersampled guard (FWHM ~ 1.7 px <= 1.85 / 2.15)
    img_nyq = _make_moffat_field(center_fwhm=1.70, corner_fwhm=1.75, corner_ab=1.02)
    r_nyq = sd.deconvolve_spatially_varying(img_nyq, scene_class="COMPACT_GALAXY_STARFIELD")
    assert r_nyq.ap41_mode == "SKIP_NYQUIST"
    np.testing.assert_array_equal(r_nyq.image, img_nyq)

    # 3) No stars / blank noise -> SKIP_NO_PSF
    rng = np.random.default_rng(5)
    blank = (1200.0 + rng.normal(0.0, 12.0, (256, 256, 3))).astype(np.float32)
    r_empty = sd.deconvolve_spatially_varying(blank, scene_class="FAINT_EMISSION_LP")
    assert r_empty.ap41_mode == "SKIP_NO_PSF"
    np.testing.assert_array_equal(r_empty.image, blank)

    # 4) >50% NaN guard
    img_nan = img.copy()
    img_nan[:200, :, :] = np.nan
    r_nan = sd.deconvolve_spatially_varying(img_nan, scene_class="HDR_CORE")
    assert r_nan.ap41_mode == "SKIP_UNCERTAIN"
    np.testing.assert_array_equal(r_nan.image, img_nan)


def test_sparse_corner_poly2_clamp_and_zero_disk_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dropping corner cells triggers poly2_ridge_sparse clamp; PSF+OLA does 0 disk reads."""
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    img = _make_moffat_field(h=360, w=360, center_fwhm=3.2, corner_fwhm=4.8, corner_ab=1.40)

    fld_full = sd.estimate_psf_field_poly2(img)
    fld_sparse = sd.estimate_psf_field_poly2(img, drop_cells=((0, 0), (2, 2)))
    assert fld_full.backend == "rust"
    assert fld_sparse.fallback_mode == "poly2_ridge_sparse"
    assert fld_sparse.fwhm_corners_mean <= fld_sparse.fwhm_bounds[1] + 1e-6

    # Chronos D4 == 0 extra disk reads
    def _forbid_io(*_a, **_kw):
        raise AssertionError("Chronos D4 violation: disk read during AP-41!")

    monkeypatch.setattr(fits, "open", _forbid_io)
    monkeypatch.setattr(fits, "getdata", _forbid_io)

    chw = np.moveaxis(img, -1, 0)
    r_chw = sd.deconvolve_spatially_varying(chw, scene_class="COMPACT_GALAXY_STARFIELD", measure_after=False)
    assert r_chw.ap41_mode == "SINGLE_LAYER"
    assert r_chw.image.shape == chw.shape
    expected_chw_nan = np.any(np.isnan(chw), axis=0, keepdims=True).repeat(3, axis=0)
    assert np.array_equal(np.isnan(r_chw.image), expected_chw_nan)


def test_bright_star_antiringing_and_corner_rounding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Corner elongation shrinks cleanly, FWHM >= 1.80 floor, bright star has zero dark moat."""
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    # 1152x1152 spans 3x3 OLA tiles (tile=384) across 3x3 cells so each corner tile
    # evaluates the actual corner PSF; normal unsaturated stars sit at ~100*sig (amp=1200),
    # plus one bright star at ~350*sig (amp=4200) inside BrightDamp 100..900x sig.
    img = _make_moffat_field(
        h=1152, w=1152, center_fwhm=3.6, corner_fwhm=5.0, corner_ab=1.55,
        amp=1200.0, bright_star_amp=4200.0, seed=19, add_nan_border=False,
    )
    res = sd.deconvolve_spatially_varying(img, scene_class="COMPACT_GALAXY_STARFIELD", measure_after=True)
    assert res.ap41_mode == "SINGLE_LAYER"
    assert res.ab_out_corners < res.ab_in_corners
    assert res.ab_reduction_pct > 10.0
    assert res.fwhm_out_corners < res.fwhm_in_corners
    assert res.fwhm_out_center >= 1.80
    assert res.fwhm_out_corners >= 1.80

    # Check BrightDamp prevents negative moat around the central moderately bright star
    cy_b, cx_b = int(round(1152 * 0.52)), int(round(1152 * 0.48))
    yy, xx = np.mgrid[:1152, :1152]
    rr = np.hypot(xx - cx_b, yy - cy_b)
    ring_ann = res.image[(rr >= 3.0) & (rr <= 9.0), :]
    sky_ann = res.image[(rr >= 14.0) & (rr <= 20.0), :]
    sky_med = float(np.median(sky_ann))
    sky_sig = max(1.4826 * float(np.median(np.abs(sky_ann - sky_med))), 1e-6)
    worst_dip_sigma = float((np.min(ring_ann) - sky_med) / sky_sig)
    assert worst_dip_sigma >= -4.0, f"Gibbs dark moat detected around bright star: {worst_dip_sigma:.2f} sigma"


def test_services_and_pilot_run_wiring_headers_and_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AP-41 respects scene_regime_auto=False, UNCERTAIN, user pin, SPLIT/SINGLE layers, and stamps AP41* headers."""
    from astrostack.integration.services import ServiceOptions, apply_services
    import astrostack.pilot.scene_classifier as sc_mod
    import astrostack.ai.nafnet_starless as ns_mod
    from astrostack.pilot.scene_classifier import CLASSES

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    hwc = _make_moffat_field(h=320, w=320, center_fwhm=3.4, corner_fwhm=4.6, corner_ab=1.45, add_nan_border=False)
    master = tmp_path / "m_ap41.fits"
    fits.PrimaryHDU(np.moveaxis(hwc, -1, 0).astype(np.float32)).writeto(master, overwrite=True)

    # 1) Default (scene_regime_auto=False, spatial_deconv=False) -> AP-41 OFF
    res_off = apply_services(master, ServiceOptions(auto_finish=False, export_format="jpg"))
    assert res_off.spatial_deconv_applied is False
    assert res_off.spatial_deconv is None
    jpg_default = (tmp_path / "m_ap41.jpg").read_bytes()

    # 2) UNCERTAIN regime with scene_regime_auto=True -> pixel output identical to default
    monkeypatch.setattr(
        sc_mod,
        "classify_scene",
        lambda *_a, **_kw: sc_mod.SceneClassification(
            scene_class="UNCERTAIN", raw_class="COMPACT_GALAXY_STARFIELD",
            probs={c: 0.25 for c in CLASSES}, confidence=0.25, d_ood=4.1,
            integrity_ok=True, uncertain_reasons=("ood",), backend="rust", elapsed_ms=1.0,
            features=tuple([0.0] * 26), enable_nafnet_starless=False, wavelet_hdr_mode="off",
            deep_stretch_delta_d_max=0.5, decided_by="ap40:UNCERTAIN@ood", model_version="ap40_mlp16_v1",
        ),
    )
    res_unc = apply_services(master, ServiceOptions(auto_finish=False, scene_regime_auto=True, export_format="jpg"))
    assert res_unc.spatial_deconv_applied is False
    assert (tmp_path / "m_ap41.jpg").read_bytes() == jpg_default

    # 3) Known regime (COMPACT_GALAXY_STARFIELD) + user pin OFF -> respects pin
    monkeypatch.setattr(
        sc_mod,
        "classify_scene",
        lambda *_a, **_kw: sc_mod.SceneClassification(
            scene_class="COMPACT_GALAXY_STARFIELD", raw_class="COMPACT_GALAXY_STARFIELD",
            probs={c: (0.90 if c == "COMPACT_GALAXY_STARFIELD" else 0.03) for c in CLASSES},
            confidence=0.90, d_ood=0.6, integrity_ok=True, uncertain_reasons=(),
            backend="rust", elapsed_ms=1.0, features=tuple([0.0] * 26),
            enable_nafnet_starless=False, wavelet_hdr_mode="auto", deep_stretch_delta_d_max=1.5,
            decided_by="ap40:COMPACT_GALAXY_STARFIELD@conf=0.90", model_version="ap40_mlp16_v1",
        ),
    )
    res_pin_off = apply_services(
        master,
        ServiceOptions(
            auto_finish=False, scene_regime_auto=True,
            spatial_deconv=False, spatial_deconv_pinned=True, export_format="jpg",
        ),
    )
    assert res_pin_off.spatial_deconv_applied is False
    assert res_pin_off.spatial_deconv["decided_by"] == "user pin"
    assert (tmp_path / "m_ap41.jpg").read_bytes() == jpg_default

    # 4) Known regime unpinned -> AP-41 SINGLE_LAYER runs and stamps AP41* headers
    res_single = apply_services(
        master,
        ServiceOptions(auto_finish=False, scene_regime_auto=True, export_format="jpg"),
    )
    assert res_single.spatial_deconv_applied is True
    assert res_single.spatial_deconv["ap41_mode"] == "SINGLE_LAYER"
    hdr_s = fits.getheader(master)
    assert hdr_s["AP41MODE"] == "SINGLE_LAYER"
    assert hdr_s["AP41FWHO"] < hdr_s["AP41FWHI"]
    assert np.isfinite(hdr_s["AP41ABRN"])
    assert "AP41FWHI" in hdr_s and "AP41FWHO" in hdr_s and "AP41SKIP" in hdr_s

    # 5) NAFNet ON + spatial_deconv=True -> runs post_separation_fn (SPLIT_LAYER)
    called = []

    class _MockSep:
        def __init__(self, *a, **kw):
            self.device = "cpu"
            self.last_meta = {}

        def separate_dual_range(self, lin_rgb, *, post_separation_fn=None, **_kw):
            arr = np.moveaxis(lin_rgb, 0, -1) if lin_rgb.shape[0] == 3 else lin_rgb
            sl = np.full_like(arr, 1200.0)
            st = arr - sl
            if post_separation_fn is not None:
                hwc_d, sl_d, st_d, meta = post_separation_fn(arr, sl, st)
                called.append(meta["ap41_mode"])
            else:
                hwc_d, sl_d, st_d = arr, sl, st
            out01 = np.clip(hwc_d / max(float(np.max(hwc_d)), 1.0), 0.0, 1.0).astype(np.float32)
            return SimpleNamespace(
                starless_lin=sl_d, stars_lin=st_d, starless_01=out01,
                recomposed_01=out01, deep_result=None, repass_count=0, used=True,
                device="cpu", timings_s={"total_s": 0.1}, repaired_stars=0,
            )

    monkeypatch.setattr(ns_mod, "NAFNetStarlessSeparator", _MockSep)
    res_split = apply_services(
        master,
        ServiceOptions(
            auto_finish=False, scene_regime_auto=False,
            nafnet_starless=True, nafnet_starless_pinned=True,
            spatial_deconv=True, spatial_deconv_pinned=True,
            export_format="jpg",
        ),
    )
    assert called == ["SPLIT_LAYER"]
    assert res_split.spatial_deconv_applied is True
    assert res_split.spatial_deconv["ap41_mode"] == "SPLIT_LAYER"
    assert fits.getheader(master)["AP41MODE"] == "SPLIT_LAYER"


def test_cli_and_gui_session_wiring(tmp_path: Path, qtbot, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI --spatial-deconv / --no-spatial-deconv & GUI checkbox sync SessionDocument + ProcessWorker."""
    from astrostack.cli_advanced import build_parser
    from astrostack.gui.session_state import DEFAULT_PANEL_CHOICES

    assert DEFAULT_PANEL_CHOICES["spatial_deconv"] is False

    parser = build_parser()
    ns_default = parser.parse_args(["stack", "in_dir", "-o", "out.fits"])
    ns_on = parser.parse_args(["stack", "in_dir", "-o", "out.fits", "--spatial-deconv"])
    ns_off = parser.parse_args(["stack", "in_dir", "-o", "out.fits", "--no-spatial-deconv"])
    assert ns_default.spatial_deconv is None
    assert ns_on.spatial_deconv is True
    assert ns_off.spatial_deconv is False

    pytest.importorskip("PySide6")
    import astrostack.gui.main_window as mw
    import astrostack.pilot.run as pilot_run_mod

    win = mw.AstroStackMainWindow()
    qtbot.addWidget(win)
    panel = win.processing
    assert panel.spatial_deconv_check.text() == "Khử chập PSF 4 góc (AP-41)"
    assert not panel.spatial_deconv_check.isChecked()

    panel.spatial_deconv_check.setChecked(True)
    assert win.session_doc.choices["spatial_deconv"] is True
    assert "spatial_deconv" in win.session_doc.pinned

    seen_services = {}

    def _fake_pilot_run(*args, services=None, **kwargs):
        seen_services["services"] = services
        return SimpleNamespace(
            frames_kept=2, n_frames=2, seconds=0.1, audit=tmp_path / "out.plan.json",
            summary=lambda: "ok", plan_audit={}, plan=None, regime={},
            quality_gate=None, outcome=None, self_check=None,
            services=SimpleNamespace(finish_path=None, export_paths=(), starless_export_paths=()),
        )

    monkeypatch.setattr(pilot_run_mod, "run", _fake_pilot_run)
    worker = mw.ProcessWorker(
        files=[tmp_path / "f1.fits", tmp_path / "f2.fits"],
        output=tmp_path / "out.fits",
        mode="balanced",
        quality_threshold=0.0,
        stacking_method="mean",
        registration_method="auto",
        spatial_deconv=True,
        pinned={"spatial_deconv"},
    )
    ok_res = []
    worker.finished_ok.connect(ok_res.append)
    worker.run()
    assert ok_res
    assert seen_services["services"].spatial_deconv is True
    assert seen_services["services"].spatial_deconv_pinned is True


def test_gpu_vs_rust_parity_single_and_split_with_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    """AP-41b CuPy GPU matches Rust CPU within <= 1e-4 peak-norm & bit-identical NaN mask."""
    from astrostack.ai.spatial_deconv_gpu import gpu_deconv_available

    ok_gpu, reason = gpu_deconv_available(use_gpu=True)
    if not ok_gpu:
        pytest.skip(f"CUDA GPU unavailable: {reason}")

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    monkeypatch.delenv("ASTROSTACK_DISABLE_GPU", raising=False)

    img = _make_moffat_field(
        h=320, w=320, center_fwhm=3.6, corner_fwhm=4.8, corner_ab=1.45,
        amp=14000.0, bright_star_amp=22000.0, seed=31, add_nan_border=True,
    )
    # 1) SINGLE_LAYER parity
    r_cpu = sd.deconvolve_spatially_varying(img, scene_class="COMPACT_GALAXY_STARFIELD", measure_after=True, use_gpu=False)
    r_gpu = sd.deconvolve_spatially_varying(img, scene_class="COMPACT_GALAXY_STARFIELD", measure_after=True, use_gpu=True)
    assert r_cpu.backend == "rust" and r_cpu.ap41_mode == "SINGLE_LAYER"
    assert r_gpu.backend == "cupy" and r_gpu.ap41_mode == "SINGLE_LAYER"
    assert r_gpu.peak_vram_mb <= 1536.0
    assert np.array_equal(np.isnan(r_cpu.image), np.isnan(r_gpu.image))
    pk = max(float(np.nanmax(r_cpu.image)), 1.0)
    max_rel = float(np.nanmax(np.abs(r_gpu.image - r_cpu.image))) / pk
    assert max_rel <= 1e-4, f"AP-41b GPU SINGLE_LAYER parity drift: {max_rel:.3e}"

    # 2) SPLIT_LAYER parity (with NaN mask + synthetic starless/stars separation)
    sl = np.full_like(img, 1200.0)
    sl[:4, :12, :] = np.nan
    sl[14:17, 20:24, 1] = np.nan
    st = np.where(np.isfinite(img) & np.isfinite(sl), img - sl, np.nan)
    rs_cpu = sd.deconvolve_spatially_varying(
        img, scene_class="HDR_CORE", starless_lin=sl, stars_lin=st, measure_after=True, use_gpu=False,
    )
    rs_gpu = sd.deconvolve_spatially_varying(
        img, scene_class="HDR_CORE", starless_lin=sl, stars_lin=st, measure_after=True, use_gpu=True,
    )
    assert rs_cpu.backend == "rust" and rs_cpu.ap41_mode == "SPLIT_LAYER"
    assert rs_gpu.backend == "cupy" and rs_gpu.ap41_mode == "SPLIT_LAYER"
    assert rs_gpu.peak_vram_mb <= 1536.0
    assert np.array_equal(np.isnan(rs_cpu.image), np.isnan(rs_gpu.image))
    assert np.array_equal(np.isnan(rs_cpu.starless_image), np.isnan(rs_gpu.starless_image))
    rel_lin = float(np.nanmax(np.abs(rs_gpu.image - rs_cpu.image))) / pk
    rel_sl = float(np.nanmax(np.abs(rs_gpu.starless_image - rs_cpu.starless_image))) / pk
    assert rel_lin <= 1e-4, f"AP-41b GPU SPLIT_LAYER parity drift: {rel_lin:.3e}"
    assert rel_sl <= 1e-4, f"AP-41b GPU SPLIT_LAYER starless parity drift: {rel_sl:.3e}"


def test_gpu_disable_flag_and_oom_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """use_gpu=False, ASTROSTACK_DISABLE_GPU=1, and CUDA OutOfMemoryError fall back loudly to Rust CPU."""
    import astrostack.ai.spatial_deconv_gpu as sg

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    img = _make_moffat_field(h=280, w=280, center_fwhm=3.6, corner_fwhm=4.6, corner_ab=1.40, add_nan_border=False)
    ref_cpu = sd.deconvolve_spatially_varying(img, scene_class="COMPACT_GALAXY_STARFIELD", use_gpu=False)
    assert ref_cpu.backend == "rust"

    # 1) ASTROSTACK_DISABLE_GPU=1
    monkeypatch.setenv("ASTROSTACK_DISABLE_GPU", "1")
    r_env = sd.deconvolve_spatially_varying(img, scene_class="COMPACT_GALAXY_STARFIELD", use_gpu=True)
    assert r_env.backend == "rust"
    assert "ASTROSTACK_DISABLE_GPU" in r_env.fallback_reason
    np.testing.assert_allclose(r_env.image, ref_cpu.image, rtol=1e-5, atol=1e-3)

    # 2) Simulated CuPy OutOfMemoryError during SINGLE_LAYER & SPLIT_LAYER -> loud fallback to Rust CPU
    monkeypatch.delenv("ASTROSTACK_DISABLE_GPU", raising=False)
    cupy = pytest.importorskip("cupy")
    monkeypatch.setattr(sg, "gpu_deconv_available", lambda use_gpu=True: (True, ""))

    def _raise_oom(*_a, **_kw):
        raise cupy.cuda.memory.OutOfMemoryError(1024, 1024)

    monkeypatch.setattr(sg, "deconvolve_single_layer_gpu", _raise_oom)
    r_oom = sd.deconvolve_spatially_varying(img, scene_class="COMPACT_GALAXY_STARFIELD", use_gpu=True)
    assert r_oom.backend == "rust"
    assert "OutOfMemoryError" in r_oom.fallback_reason
    np.testing.assert_allclose(r_oom.image, ref_cpu.image, rtol=1e-5, atol=1e-3)

    sl = np.full_like(img, 1200.0)
    st = img - sl
    ref_split = sd.deconvolve_spatially_varying(img, scene_class="REFLECTION_CLUSTER", starless_lin=sl, stars_lin=st, use_gpu=False)
    monkeypatch.setattr(sg, "deconvolve_split_layer_gpu", _raise_oom)
    r_oom_sp = sd.deconvolve_spatially_varying(
        img, scene_class="REFLECTION_CLUSTER", starless_lin=sl, stars_lin=st, use_gpu=True,
    )
    assert r_oom_sp.backend == "rust"
    assert "OutOfMemoryError" in r_oom_sp.fallback_reason
    np.testing.assert_allclose(r_oom_sp.image, ref_split.image, rtol=1e-5, atol=1e-3)


def test_sequential_nafnet_cuda_and_ap41_cupy_vram_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sequential NAFNet CUDA EP -> AP-41b CuPy -> second run releases CuPy pools without VRAM leak."""
    from astrostack.ai.nafnet_starless import NAFNetStarlessSeparator
    from astrostack.ai.spatial_deconv_gpu import gpu_deconv_available

    ok_gpu, reason = gpu_deconv_available(use_gpu=True)
    if not ok_gpu:
        pytest.skip(f"CUDA GPU unavailable: {reason}")

    import cupy as cp

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    monkeypatch.delenv("ASTROSTACK_DISABLE_GPU", raising=False)

    img = _make_moffat_field(h=320, w=320, center_fwhm=3.6, corner_fwhm=4.6, corner_ab=1.40, add_nan_border=False)
    try:
        sep = NAFNetStarlessSeparator(use_gpu=True)
    except Exception as exc:
        pytest.skip(f"NAFNet ONNX model unavailable: {exc}")
    if not str(sep.device).lower().startswith("cuda"):
        pytest.skip(f"NAFNet ONNX CUDA EP inactive (device={sep.device})")

    # Pass 1: NAFNet CUDA EP -> AP-41b CuPy
    sr1 = sep.separate_dual_range(img)
    free_after_naf, _ = cp.cuda.runtime.memGetInfo()
    r1 = sd.deconvolve_spatially_varying(
        img, scene_class="FAINT_EMISSION_LP", starless_lin=sr1.starless_lin, stars_lin=sr1.stars_lin, use_gpu=True,
    )
    pool = cp.get_default_memory_pool()
    assert pool.used_bytes() == 0
    assert r1.backend == "cupy"
    assert r1.peak_vram_mb <= 1536.0

    # Pass 2: verify no leak / stability on subsequent GPU invocation
    free_before_2, _ = cp.cuda.runtime.memGetInfo()
    r2 = sd.deconvolve_spatially_varying(
        img, scene_class="FAINT_EMISSION_LP", starless_lin=sr1.starless_lin, stars_lin=sr1.stars_lin, use_gpu=True,
    )
    free_after_2, _ = cp.cuda.runtime.memGetInfo()
    assert r2.backend == "cupy"
    assert pool.used_bytes() == 0
    assert (free_before_2 - free_after_2) <= 64 * 1024 * 1024

