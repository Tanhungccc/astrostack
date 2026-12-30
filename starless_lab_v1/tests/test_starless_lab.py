"""Unit tests for independent AP-36b Starless Lab (starless_lab_v1)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

LAB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = LAB_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
ASTROSTACK_SRC = REPO_ROOT / "AstroStack" / "src"
if str(ASTROSTACK_SRC) not in sys.path:
    sys.path.insert(0, str(ASTROSTACK_SRC))

from starless_lab_v1.domain import (
    AsinhDomainParams,
    DEFAULT_ASINH_SOFTNESS,
    asinh_unit_to_linear,
    calibrate_asinh_domain,
    calibrate_hdr_asinh_domain,
    ensure_adu_scale,
    exact_unscreen_star_stretch,
    ghs_matched_star_stretch,
    linear_to_asinh_unit,
    make_dual_range_input,
    reconstruct_linear_conservation,
    stretch_starless_deep,
    suppress_stars_fringe_warm_safe,
)
from starless_lab_v1.eval_starless_gate import (
    DualRangeONNXSeparator,
    evaluate_nine_gates,
    measure_onnx_cuda_fp32_parity,
)
from starless_lab_v1.losses_starless import StarlessFourLoss
from starless_lab_v1.model_starless import NAFNetLight
from starless_lab_v1.psf_library import HOLDOUT_OBJECT_IDS, build_psf_and_hard_negative_bank
from starless_lab_v1.synth_dataset import generate_synthetic_sample


def test_asinh_domain_invertibility_and_conservation() -> None:
    rng = np.random.default_rng(7)
    lin = np.exp(rng.uniform(np.log(1.0), np.log(5000.0), size=(64, 64, 3))).astype(np.float32) + 100.0
    lin[0, 0, :] = np.nan
    dom = calibrate_asinh_domain(lin, softness=12.0, min_scale=10.0)
    y = linear_to_asinh_unit(lin, dom, clip_unit=False)
    lin_rec = asinh_unit_to_linear(y, dom)
    fin = np.isfinite(lin)
    assert np.all(np.isnan(lin_rec[0, 0, :]))
    expected_floor = np.broadcast_to(np.asarray(dom.black, dtype=np.float32)[None, None, :], lin.shape)
    np.testing.assert_allclose(lin_rec[fin], np.maximum(lin[fin], expected_floor[fin]), rtol=1e-4, atol=2e-2)

    sl_a = np.clip(y * 0.7, 0.0, 1.0)
    sl_lin, st_lin = reconstruct_linear_conservation(lin, sl_a, dom)
    assert np.all(np.isnan(sl_lin[0, 0, :]))
    np.testing.assert_allclose(sl_lin[fin] + st_lin[fin], lin[fin], rtol=1e-6, atol=1e-5)

    unit_norm = np.full((64, 64, 3), 0.0025, dtype=np.float32) + np.float32(rng.normal(0.0, 0.00005, (64, 64, 3)))
    unit_norm[10, 10, :] = 0.88
    adu_lifted = ensure_adu_scale(unit_norm)
    assert float(np.max(adu_lifted)) > 50000.0
    dom_u = calibrate_hdr_asinh_domain(unit_norm, softness=DEFAULT_ASINH_SOFTNESS, min_scale=200.0)
    assert 0.03 <= float(np.median(linear_to_asinh_unit(unit_norm, dom_u))) <= 0.12


def test_psf_library_blocks_holdout_leakage(tmp_path: Path) -> None:
    for h_obj in ("M42", "M45", "NGC7293", "C34_LP", "NGC6960", "C33"):
        with pytest.raises(ValueError, match="Holdout leakage blocked"):
            build_psf_and_hard_negative_bank(
                tmp_path,
                sources=((h_obj, "nebula", "nonexistent.fits"),),
            )
    assert {"M42", "M45", "NGC7293", "C34", "C33"}.issubset(HOLDOUT_OBJECT_IDS)


def test_hdr_asinh_domain_separates_trapezium_core_from_saturated_stars() -> None:
    rng = np.random.default_rng(36)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Simulate linear pre-starless master: sky ~60 ADU, sig ~1.35 ADU, extended 200-1000 sig HDR plateau + 50k star
    img = np.full((h, w, 3), 60.0, dtype=np.float32) + rng.normal(0.0, 1.35, (h, w, 3)).astype(np.float32)
    rr_neb = np.hypot(yy - 128.0, xx - 128.0)
    neb = np.exp(-(rr_neb ** 2) / (2.0 * 28.0 ** 2)).astype(np.float32)
    img += (950.0 * neb)[..., None] * np.array([1.2, 0.8, 0.9], dtype=np.float32)[None, None, :]
    # 2 saturated stars (49000 ADU) on top of core
    for sy, sx in ((124.0, 124.0), (132.0, 134.0)):
        r2 = (yy - sy) ** 2 + (xx - sx) ** 2
        img += (49000.0 * np.exp(-r2 / (2.0 * 2.0 ** 2)))[..., None]

    dom = calibrate_hdr_asinh_domain(img, softness=DEFAULT_ASINH_SOFTNESS, min_scale=50.0)
    y = linear_to_asinh_unit(img, dom, clip_unit=True)
    lum_y = 0.2126 * y[..., 0] + 0.7152 * y[..., 1] + 0.0722 * y[..., 2]
    sky_y = float(np.median(lum_y[rr_neb > 90.0]))
    neb_mid_y = float(np.median(lum_y[(rr_neb >= 10.0) & (rr_neb <= 18.0)]))
    star_pk_y = float(np.max(lum_y))
    assert 0.03 <= sky_y <= 0.10, f"sky_y={sky_y}"
    assert neb_mid_y < 0.85, f"HDR nebula core compressed too close to 1.0: {neb_mid_y}"
    assert star_pk_y >= 0.93 and (star_pk_y - neb_mid_y) >= 0.12
    sl_lin, st_lin = reconstruct_linear_conservation(img, np.clip(y * 0.75, 0.0, 1.0), dom)
    np.testing.assert_allclose(sl_lin + st_lin, img, rtol=1e-6, atol=1e-5)


def test_synth_generator_noise_invariance_and_stars() -> None:
    rng = np.random.default_rng(99)
    yy, xx = np.mgrid[-20:21, -20:21].astype(np.float32)
    rr2 = yy * yy + xx * xx
    stamp = np.repeat(np.exp(-rr2 / (2.0 * 1.8 ** 2))[..., None], 3, axis=2).astype(np.float32)
    psf_bank = np.stack([stamp] * 4, axis=0)
    hn_bank = np.zeros((0, 256, 256, 3), dtype=np.float32)

    sample = generate_synthetic_sample(rng, psf_bank, hn_bank, patch_size=128)
    assert sample.input_asinh.shape == (6, 128, 128)
    assert sample.target_asinh.shape == (3, 128, 128)
    assert sample.sat_donut_mask.shape == (1, 128, 128)
    assert 0.0 <= float(sample.input_asinh.min()) and float(sample.input_asinh.max()) <= 1.0
    assert 0.0 <= float(sample.target_asinh.min()) and float(sample.target_asinh.max()) <= 1.0
    assert float(sample.star_mask.sum()) > 10.0

    # Strictly outside star masks, Input base 3-ch and Target share identical noise realization
    non_star = sample.star_mask[0] < 0.01
    diff_sky = np.abs(sample.input_asinh[:3, non_star] - sample.target_asinh[:, non_star])
    assert float(np.percentile(diff_sky, 25.0)) < 1e-6
    assert float(np.median(diff_sky)) < 1e-4

    # v2b modes: Pleiades Racine + 52 Cygni filament + Trapezium O/B on H-a
    s_trap = generate_synthetic_sample(
        np.random.default_rng(101), psf_bank, hn_bank, patch_size=128, force_extreme_mode="trapezium"
    )
    assert float(s_trap.hard_neg_mask.sum()) > 100.0
    assert float(s_trap.star_apron_mask.sum()) > 50.0

    s_plei = generate_synthetic_sample(
        np.random.default_rng(102), psf_bank, hn_bank, patch_size=128, force_extreme_mode="pleiades"
    )
    assert float(s_plei.sat_donut_mask.sum()) > 50.0
    s_cyg = generate_synthetic_sample(
        np.random.default_rng(103), psf_bank, hn_bank, patch_size=128, force_extreme_mode="cyg52"
    )
    assert float(s_cyg.sat_donut_mask.sum()) > 50.0


def test_ghs_matched_star_stretch_identity_on_faint_stars() -> None:
    from astrostack.ai.nafnet_starless import recompose_sparkling_stars
    from astrostack.stretch import auto_ghs_params, auto_ghs_stretch

    rng = np.random.default_rng(123)
    h, w = 96, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky_val = 120.0
    bg = np.full((h, w, 3), sky_val, dtype=np.float32) + rng.normal(0.0, 2.0, (h, w, 3)).astype(np.float32)
    stars = np.zeros((h, w, 3), dtype=np.float32)
    # Place faint 4-sigma..40-sigma stars
    for sy, sx, amp in ((24.0, 24.0, 12.0), (48.0, 48.0, 45.0), (72.0, 72.0, 120.0)):
        stars += (amp * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 1.6 ** 2)))[..., None]
    orig = bg + stars
    params = auto_ghs_params(orig, snr_adaptive=True)
    o_st = auto_ghs_stretch(orig, params=params, snr_adaptive=True)
    s_st = auto_ghs_stretch(bg, params=params, snr_adaptive=True)
    t_star = ghs_matched_star_stretch(
        stars,
        (sky_val, sky_val, sky_val),
        lambda im: auto_ghs_stretch(im, params=params, snr_adaptive=True),
        star_gamma=1.0,
    )
    recomp = recompose_sparkling_stars(
        s_st, t_star, star_stretch=1.0, core_tightness=1.0, screen_mix=1.0, saturation_boost=1.0
    )
    # Faint star peak flux above sky matches single-layer O_st closely (no floor cutoff!)
    assert float(np.max(t_star[22:27, 22:27])) > 0.02
    assert float(np.mean(np.abs(recomp - o_st))) < 0.025


def test_nafnet_light_onnx_export_and_loss_gradients(tmp_path: Path) -> None:
    model = NAFNetLight(in_channels=6, out_channels=3, width=16)
    model.eval()
    x = torch.rand(1, 6, 64, 64, dtype=torch.float32)
    with torch.no_grad():
        y_pt = model(x)
    assert y_pt.shape == (1, 3, 64, 64)
    assert bool(torch.all(y_pt >= 0.0)) and bool(torch.all(y_pt <= x[:, :3] + 1e-6))

    onnx_path = tmp_path / "nafnet_light_6ch_test.onnx"
    torch.onnx.export(
        model,
        x,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "b", 2: "h", 3: "w"}, "output": {0: "b", 2: "h", 3: "w"}},
        opset_version=17,
        dynamo=False,
    )
    sep = DualRangeONNXSeparator(onnx_path, use_gpu=False)
    x_hwc = np.moveaxis(x[0].numpy(), 0, -1)
    res = sep.separate_tiled(x_hwc, tile=64, overlap=16)
    np.testing.assert_allclose(res.starless + res.stars, x_hwc[..., :3], atol=1e-5)

    # Loss & backward pass sanity with 6-ch input & BT.601 CbCr Chroma-Continuity Loss
    model.train()
    crit = StarlessFourLoss()
    x_tr = torch.rand(2, 6, 64, 64, dtype=torch.float32)
    tgt_tr = torch.clamp(x_tr[:, :3] * 0.85, 0.0, 1.0)
    st_m = torch.zeros(2, 1, 64, 64)
    st_m[:, :, 20:30, 20:30] = 1.0
    ap_m = torch.zeros(2, 1, 64, 64)
    ap_m[:, :, 18:32, 18:32] = 1.0
    ap_m[:, :, 22:28, 22:28] = 0.0
    hn_m = torch.zeros(2, 1, 64, 64)
    hn_m[:, :, 40:56, 40:56] = 1.0
    pred_tr = model(x_tr)
    loss, terms = crit(pred_tr, tgt_tr, x_tr, st_m, hn_m, star_apron_mask=ap_m)
    assert "chroma" in terms and np.isfinite(terms["chroma"])
    assert "display" in terms and np.isfinite(terms["display"]) and terms["display"] >= 0.0
    assert np.isfinite(terms["total"]) and terms["total"] > 0.0
    loss.backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert has_grad


def test_g8_onnx_cuda_fp32_parity_below_1e4(tmp_path: Path) -> None:
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CUDAExecutionProvider unavailable")
    model = NAFNetLight(in_channels=6, out_channels=3, width=20).eval()
    x = torch.rand(1, 6, 256, 256, dtype=torch.float32)
    onnx_path = tmp_path / "g8_parity_6ch_test.onnx"
    torch.onnx.export(
        model,
        x,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "b", 2: "h", 3: "w"}, "output": {0: "b", 2: "h", 3: "w"}},
        opset_version=17,
        dynamo=False,
    )
    hwc = np.moveaxis(x[0].numpy(), 0, -1)
    err = measure_onnx_cuda_fp32_parity(onnx_path, hwc, tile=256, overlap=32)
    assert err <= 1e-4, f"G8 FP32 CUDA vs CPU ONNX parity exceeded 1e-4: {err:.3e}"


def test_eval_nine_gates_contract() -> None:
    inp = np.full((3, 64, 64), 0.15, dtype=np.float32)
    tgt = inp.copy()
    st_m = np.zeros((1, 64, 64), dtype=np.float32)
    hn_m = np.zeros((1, 64, 64), dtype=np.float32)
    st_m[:, 12:18, 12:18] = 1.0
    inp[:, 12:18, 12:18] += 0.65
    hn_m[:, 36:52, 36:52] = 1.0
    tgt[:, 36:52, 36:52] += 0.35
    inp[:, 36:52, 36:52] += 0.35

    samples = [(inp, tgt, st_m, hn_m)]
    oracle_res = evaluate_nine_gates(
        samples,
        lambda _x: tgt.copy(),
        onnx_parity_err=5e-5,
        throughput_4k_s=1.2,
        seam_512_adu=0.02,
    )
    assert oracle_res.passed is True
    assert oracle_res.non_star_psnr_db >= 45.0

    # Tighten check: onnx_parity=5e-4 (> 1e-4) and seam=0.25 (> 0.10) must fail
    tight_fail = evaluate_nine_gates(
        samples,
        lambda _x: tgt.copy(),
        onnx_parity_err=5e-4,
        throughput_4k_s=1.2,
        seam_512_adu=0.25,
    )
    assert tight_fail.passed is False
    assert any("onnx_parity" in f for f in tight_fail.failures)
    assert any("seam_512" in f for f in tight_fail.failures)

    identity_res = evaluate_nine_gates(samples, lambda x: x.copy(), onnx_parity_err=5e-5, throughput_4k_s=1.2)
    assert identity_res.passed is False
    assert any("star_suppression" in f for f in identity_res.failures)

    # Verify G4_sat_donut check on 5-tuple input
    dm = np.zeros((1, 64, 64), dtype=np.float32)
    dm[:, 8:22, 8:22] = 1.0
    s5 = [(inp, tgt, st_m, hn_m, dm)]
    d_fail = evaluate_nine_gates(s5, lambda x: x.copy(), onnx_parity_err=5e-5, throughput_4k_s=1.2)
    assert any("G4_sat_donut" in f for f in d_fail.failures)


def test_bright_star_centered_repass_eliminates_tile_seam(tmp_path: Path) -> None:
    model = NAFNetLight(in_channels=6, out_channels=3, width=20).eval()
    x_dummy = torch.zeros((1, 6, 128, 128), dtype=torch.float32)
    onnx_path = tmp_path / "repass_seam_test.onnx"
    torch.onnx.export(
        model,
        x_dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "b", 2: "h", 3: "w"}, "output": {0: "b", 2: "h", 3: "w"}},
        opset_version=17,
        dynamo=False,
    )
    sep = DualRangeONNXSeparator(onnx_path, use_gpu=False)

    h, w = 288, 288
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w, 6), 0.05, dtype=np.float32)
    # Bright saturated star at (y=192, x=192), directly on a tile=192 seam boundary
    r2 = (yy - 192.0) ** 2 + (xx - 192.0) ** 2
    prof = 0.92 * np.exp(-r2 / (2.0 * 5.0 ** 2))
    img[..., :3] += prof[..., None]
    img[..., 3:6] += (0.85 * prof)[..., None]
    img = np.clip(img, 0.0, 1.0).astype(np.float32)

    single = sep.separate_tiled(img, tile=288, overlap=0, bright_repass=False)
    repass = sep.separate_tiled(
        img,
        tile=192,
        overlap=16,
        bright_repass=True,
        repass_crop=128,
    )
    assert repass.repass_count >= 1
    core_diff = float(np.max(np.abs(repass.starless[172:212, 172:212, :] - single.starless[172:212, 172:212, :])))
    assert core_diff < 1e-5
    np.testing.assert_allclose(repass.starless + repass.stars, img[..., :3], atol=1e-5)


def test_post_screen_ap36a_and_warm_star_fringe_protection() -> None:
    from astrostack.ai.nafnet_starless import recompose_sparkling_stars
    from astrostack.hdr_wavelet import gamut_ceiling_wavelet_hdr

    # Post-Screen AP-36a suppresses Screen-induced Trapezium saturation (> 0.99)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    neb = np.full((h, w, 3), 0.15, dtype=np.float32)
    r2 = (yy - 128.0) ** 2 + (xx - 128.0) ** 2
    neb += 0.72 * np.exp(-r2 / (2.0 * 28.0 ** 2))[..., None]  # peak = 0.87 < HDR threshold
    stars = np.zeros((h, w, 3), dtype=np.float32)
    sr2 = (yy - 128.0) ** 2 + (xx - 128.0) ** 2
    stars += 0.96 * np.exp(-sr2 / (2.0 * 20.0 ** 2))[..., None]
    sl_01 = np.clip(neb, 0.0, 1.0)
    st_01 = np.clip(stars, 0.0, 1.0)
    pre_hdr = gamut_ceiling_wavelet_hdr(sl_01, auto_only=True)
    assert pre_hdr.engaged is False  # nebula alone < threshold

    recomp = recompose_sparkling_stars(sl_01, st_01, star_stretch=1.0, core_tightness=1.0, screen_mix=1.0, saturation_boost=1.0)
    clip_before = float(np.mean(recomp[116:140, 116:140].max(axis=2) >= 0.985))
    post_hdr = gamut_ceiling_wavelet_hdr(recomp, auto_only=True)
    clip_after = float(np.mean(post_hdr.image[116:140, 116:140].max(axis=2) >= 0.985))
    assert clip_before > 0.20
    assert post_hdr.engaged is True
    assert clip_after < 0.25 * clip_before

    # Warm K/M star B channel preservation in suppress_stars_fringe_warm_safe
    st_lin = np.full((64, 64, 3), 0.5, dtype=np.float32)
    sy, sx = np.mgrid[0:64, 0:64].astype(np.float32)
    wr2 = (sy - 32.0) ** 2 + (sx - 32.0) ** 2
    warm_prof = 12000.0 * np.exp(-wr2 / (2.0 * 3.0 ** 2))
    st_lin[..., 0] += warm_prof * 1.38
    st_lin[..., 1] += warm_prof * 0.95
    st_lin[..., 2] += warm_prof * 0.45
    st_safe, _ = suppress_stars_fringe_warm_safe(st_lin)
    ring = (wr2 >= 25.0) & (wr2 <= 100.0)
    np.testing.assert_allclose(st_safe[ring, 2], st_lin[ring, 2], atol=1e-4)


def test_starless_deep_snr_adaptive_noise_budget() -> None:
    from astrostack.stretch import auto_ghs_params

    rng = np.random.default_rng(19)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Case 1: Deep clean high-DR nebula + extended faint veil -> opens delta_D > 0 within noise budget <= 0.020
    r2 = (yy - 128.0) ** 2 + (xx - 128.0) ** 2
    neb_hi = np.full((h, w, 3), 80.0, dtype=np.float32)
    neb_hi += (25.0 * np.exp(-r2 / (2.0 * 52.0 ** 2)))[..., None]
    neb_hi += (220.0 * np.exp(-r2 / (2.0 * 16.0 ** 2)))[..., None]
    neb_hi += rng.normal(0.0, 0.9, size=(h, w, 3)).astype(np.float32)
    anchor_hi = auto_ghs_params(neb_hi, snr_adaptive=True)
    res_hi = stretch_starless_deep(neb_hi, anchor_hi)
    assert res_hi.snr_faint > 3.5
    assert res_hi.delta_d > 0.10
    assert res_hi.sigma_out <= 0.0225
    assert res_hi.params.hp <= anchor_hi.hp
    assert res_hi.image.shape == (h, w, 3)

    # Case 2: Low-SNR noisy few-frame background -> automatically restrains delta_D == 0.0
    neb_lo = np.full((h, w, 3), 120.0, dtype=np.float32)
    neb_lo += rng.normal(0.0, 18.0, size=(h, w, 3)).astype(np.float32)
    anchor_lo = auto_ghs_params(neb_lo, snr_adaptive=True)
    res_lo = stretch_starless_deep(neb_lo, anchor_lo)
    assert res_lo.delta_d <= 1e-4


def test_exact_unscreen_and_compact_nebula_deep_unlock() -> None:
    from astrostack.stretch import auto_ghs_params

    # Even on 50/50 leaked nebula/star split, Screen(sl, ExactUnscreen(orig, sl)) == orig exactly
    rng = np.random.default_rng(31)
    orig_st = rng.uniform(0.05, 0.92, size=(64, 64, 3)).astype(np.float32)
    sl_st = np.clip(orig_st * 0.55, 0.0, 1.0).astype(np.float32)
    stars_st = exact_unscreen_star_stretch(orig_st, sl_st, denom_floor=0.05)
    recomp = 1.0 - (1.0 - sl_st) * (1.0 - stars_st)
    np.testing.assert_allclose(recomp, orig_st, atol=1e-5)

    # Compact nebula covering ~2% FOV (< 5% -> P95 blind, P99.5 detects!) unlocks g_smooth > 0.5 & delta_d > 0.05
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = (yy - 128.0) ** 2 + (xx - 128.0) ** 2
    compact = np.full((h, w, 3), 70.0, dtype=np.float32)
    compact += (25.0 * np.exp(-r2 / (2.0 * 14.0 ** 2)))[..., None]  # ~2% active area > 3 sigma
    compact += (180.0 * np.exp(-r2 / (2.0 * 10.0 ** 2)))[..., None]  # smooth core (survives 3x3 despike)
    compact += rng.normal(0.0, 0.7, size=(h, w, 3)).astype(np.float32)
    anchor_c = auto_ghs_params(compact, snr_adaptive=True)
    res_c = stretch_starless_deep(compact, anchor_c)
    assert res_c.g_smooth > 0.5
    assert res_c.delta_d > 0.05
    assert res_c.sigma_out <= 0.0225


def test_starless_deep_mottle_cap_and_asymmetric_saturation_sim() -> None:
    from astrostack.stretch import auto_ghs_params
    from starless_lab_v1.synth_dataset import generate_synthetic_sample, SENSOR_CEIL_ADU

    # 1. Mottle-cap: adding a 30-120 px background wave (amp=1.8 ADU) increases sig_eff and cuts delta_d cleanly
    rng = np.random.default_rng(77)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = (yy - 128.0) ** 2 + (xx - 128.0) ** 2
    base = np.full((h, w, 3), 75.0, dtype=np.float32)
    base += (35.0 * np.exp(-r2 / (2.0 * 44.0 ** 2)))[..., None]
    base += (190.0 * np.exp(-r2 / (2.0 * 14.0 ** 2)))[..., None]
    base += rng.normal(0.0, 0.8, size=(h, w, 3)).astype(np.float32)

    anchor_b = auto_ghs_params(base, snr_adaptive=True)
    res_clean = stretch_starless_deep(base, anchor_b)

    wave = (1.8 * np.sin(2.0 * np.pi * yy / 64.0) * np.cos(2.0 * np.pi * xx / 72.0))[..., None].astype(np.float32)
    mottled = base + wave
    anchor_m = auto_ghs_params(mottled, snr_adaptive=True)
    res_mottle = stretch_starless_deep(mottled, anchor_m)

    assert res_mottle.sig_mottle > 0.8
    assert res_mottle.sig_eff > np.hypot(res_mottle.sig_sky, 2.0)
    assert res_mottle.delta_d < res_clean.delta_d
    assert res_mottle.sigma_out <= 0.0225

    # 2. Synthetic cyg52 asymmetric saturation simulation: core inverted (R < G < B) while wings stay warm (R > G > B)
    psf_bank = np.zeros((2, 33, 33, 3), dtype=np.float32)
    py, px = np.mgrid[0:33, 0:33].astype(np.float32) - 16.0
    g_p = np.exp(-(py * py + px * px) / (2.0 * 2.1 ** 2)).astype(np.float32)
    g_p /= g_p.sum()
    psf_bank[0] = g_p[..., None]
    psf_bank[1] = g_p[..., None]
    hn_bank = np.full((2, 384, 384, 3), 25.0, dtype=np.float32)
    s_rng = np.random.default_rng(123)
    sample = generate_synthetic_sample(
        s_rng, psf_bank, hn_bank, patch_size=384, force_extreme_mode="cyg52"
    )
    assert sample.input_asinh.shape == (6, 384, 384)
    # Check HDR range channels [3:6] at peak star core vs wings: core must show R_ceil < G_ceil < B_ceil (< 1.0)
    hdr_c = sample.input_asinh[3:6]
    max_rgb = np.max(hdr_c, axis=(1, 2))
    assert max_rgb[0] < max_rgb[1] < max_rgb[2]
    assert np.all(np.isfinite(sample.input_asinh))


def test_v3c_chroma_core_floor_loss_and_signal_gated_hdr_protection() -> None:
    import torch
    from astrostack.stretch import auto_ghs_params, auto_ghs_stretch
    from starless_lab_v1.losses_starless import StarlessFourLoss

    # 1. Chroma-Consistency & Core-Floor loss: finite gradients, pushes core floor up and donut R-G down
    crit = StarlessFourLoss()
    bx = torch.full((1, 6, 96, 96), 0.08, dtype=torch.float32)
    bt = torch.full((1, 3, 96, 96), 0.08, dtype=torch.float32)
    bs = torch.zeros((1, 1, 96, 96), dtype=torch.float32)
    bh = torch.zeros((1, 1, 96, 96), dtype=torch.float32)
    ba = torch.zeros((1, 1, 96, 96), dtype=torch.float32)
    bd = torch.zeros((1, 1, 96, 96), dtype=torch.float32)
    yy_t, xx_t = np.mgrid[0:96, 0:96].astype(np.float32)
    rr_t = np.hypot(yy_t - 48.0, xx_t - 48.0)
    bs[0, 0, torch.from_numpy(rr_t <= 16.0)] = 1.0
    ba[0, 0, torch.from_numpy((rr_t >= 7.0) & (rr_t <= 22.0))] = 1.0
    bd[0, 0, torch.from_numpy((rr_t >= 7.0) & (rr_t <= 22.0))] = 1.0
    pred = bt.clone().detach()
    # Plant dark core dip + red ring in donut
    pred[0, :, torch.from_numpy(rr_t <= 6.0)] = 0.03
    pred[0, 0, torch.from_numpy((rr_t >= 9.0) & (rr_t <= 15.0))] += 0.08
    pred.requires_grad_(True)
    loss, terms = crit(pred, bt, bx, bs, bh, star_apron_mask=ba, sat_donut_mask=bd)
    assert torch.isfinite(loss)
    assert terms["core_floor"] > 0.0
    loss.backward()
    assert pred.grad is not None and torch.all(torch.isfinite(pred.grad))
    # Core gradient should be negative (pushing pred UP toward target), red ring grad positive (pushing R DOWN)
    assert float(pred.grad[0, 1, 48, 48].item()) < 0.0
    assert float(pred.grad[0, 0, 48, 60].item()) > 0.0

    # 2. Signal-gated local deep stretch on mottled low-global-delta_d scene: corners invariant <= 3%, nebula boosted
    rng = np.random.default_rng(101)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = (yy - 128.0) ** 2 + (xx - 128.0) ** 2
    neb_m = np.full((h, w, 3), 75.0, dtype=np.float32)
    neb_m += (90.0 * np.exp(-r2 / (2.0 * 24.0 ** 2)))[..., None]
    neb_m += rng.normal(0.0, 0.85, size=(h, w, 3)).astype(np.float32)
    neb_m += (1.9 * np.sin(2.0 * np.pi * yy / 64.0) * np.cos(2.0 * np.pi * xx / 72.0))[..., None].astype(np.float32)
    anc_m = auto_ghs_params(neb_m, snr_adaptive=True)
    anc_01 = np.clip(auto_ghs_stretch(neb_m, params=anc_m, snr_adaptive=True), 0.0, 1.0)
    res_sg = stretch_starless_deep(neb_m, anc_m)
    assert res_sg.delta_d < 0.25
    assert res_sg.delta_d_local >= 0.35
    std_anc_c = float(np.std(anc_01[:40, :40]))
    std_sg_c = float(np.std(res_sg.image[:40, :40]))
    assert abs(std_sg_c - std_anc_c) / max(std_anc_c, 1e-6) <= 0.03
    skirt = (r2 >= 20.0 ** 2) & (r2 <= 44.0 ** 2)
    assert float(np.mean(res_sg.image[skirt])) > float(np.mean(anc_01[skirt])) + 0.015

    # 3. HDR Core Protection: high-DR core preserves local gradient & 0% clip >= 0.99
    hh, ww = 512, 512
    yh, xh = np.mgrid[0:hh, 0:ww].astype(np.float32)
    r2h = (yh - 256.0) ** 2 + (xh - 256.0) ** 2
    hdr_neb = np.full((hh, ww, 3), 65.0, dtype=np.float32)
    hdr_neb += (55.0 * np.exp(-r2h / (2.0 * 44.0 ** 2)))[..., None]
    hdr_neb += (2800.0 * np.exp(-r2h / (2.0 * 18.0 ** 2)))[..., None]
    hdr_neb += (400.0 * np.sin(2.0 * np.pi * xh / 9.0) * np.exp(-r2h / (2.0 * 18.0 ** 2)))[..., None]
    hdr_neb += rng.normal(0.0, 0.9, size=(hh, ww, 3)).astype(np.float32)
    anc_h = auto_ghs_params(hdr_neb, snr_adaptive=True)
    anc_h_01 = np.clip(auto_ghs_stretch(hdr_neb, params=anc_h, snr_adaptive=True), 0.0, 1.0)
    res_hdr = stretch_starless_deep(hdr_neb, anc_h)
    assert res_hdr.delta_d > 1.0
    assert float(np.mean(res_hdr.image[236:276, 236:276].max(axis=2) >= 0.99)) == 0.0
    gx_a = float(np.std(np.diff(anc_h_01[240:272, 240:272, 1], axis=1)))
    gx_d = float(np.std(np.diff(res_hdr.image[240:272, 240:272, 1], axis=1)))
    assert gx_d >= 0.92 * gx_a


def test_radial_chroma_clamped_core_repair_protects_nebula_and_fixes_bullseye() -> None:
    from starless_lab_v1.domain import radial_chroma_clamped_core_repair

    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    rr = np.hypot(xx - 64.0, yy - 64.0)

    # 1. Extended M42/M87-like core (wide PSF, steepness < 12) must NEVER be touched
    bg_ext = np.stack([90.0 + 18.0 * np.sin(xx * 0.03), 85.0 + 15.0 * np.cos(yy * 0.03), 80.0 + 10.0 * np.sin((xx + yy) * 0.02)], axis=-1)
    ext_core = 65000.0 * np.exp(-0.5 * (rr / 14.0) ** 2)
    pre_ext = bg_ext + ext_core[..., None]
    sl_ext = bg_ext + np.stack([45.0 * np.exp(-0.5 * ((rr - 12.0) / 3.0) ** 2), np.zeros_like(rr), np.zeros_like(rr)], axis=-1)
    repaired_ext, n_ext = radial_chroma_clamped_core_repair(sl_ext, pre_ext)
    assert n_ext == 0
    assert np.allclose(repaired_ext, sl_ext, atol=1e-5)

    # 2. Saturated steep point-source (steepness >= 12) with 52-Cygni-like red bull's-eye scar IS repaired
    star_psf = np.minimum(180000.0 * np.power(1.0 + (rr / 2.8) ** 2, -2.5), 65535.0)
    pre_star = np.minimum(bg_ext + star_psf[..., None], 65535.0)
    # Add asymmetric red scar at r = 10..16 px and slight core dip at r <= 6 px
    scar_ring = np.exp(-0.5 * ((rr - 12.5) / 2.2) ** 2)
    core_dip = np.exp(-0.5 * (rr / 4.0) ** 2)
    sl_scar = bg_ext.copy()
    sl_scar[..., 0] += 36.0 * scar_ring - 16.0 * core_dip
    sl_scar[..., 1] += 14.0 * scar_ring - 12.0 * core_dip
    sl_scar[..., 2] += 8.0 * scar_ring - 10.0 * core_dip

    repaired_star, n_star = radial_chroma_clamped_core_repair(sl_scar, pre_star)
    assert n_star == 1
    m_outer = (rr >= 30.0) & (rr <= 46.0)
    m_ridge = (rr >= 10.0) & (rr <= 16.0)
    m_core = rr <= 8.0
    d_ridge = np.median(repaired_star[m_ridge], axis=0) - np.median(repaired_star[m_outer], axis=0)
    d_core = np.median(repaired_star[m_core], axis=0) - np.median(repaired_star[m_outer], axis=0)
    assert float(d_ridge[0]) <= 14.0
    assert float(np.max(d_ridge) - np.min(d_ridge)) <= 8.0
    assert float(np.mean(d_core)) >= -8.0

    # 3. AP-36c.1 Wide-halo (R=45) + straight 14 px filament crossing center + red scar:
    #    off-filament r=16..36 returns near sky (<= 3 ADU) while on-filament r=0..16 retains >= 85%
    yy2, xx2 = np.mgrid[0:180, 0:180].astype(np.float32)
    rr2 = np.hypot(xx2 - 90.0, yy2 - 90.0)
    ang_f = np.radians(28.0)
    v_f = -(xx2 - 90.0) * np.sin(ang_f) + (yy2 - 90.0) * np.cos(ang_f)
    fil = 40.0 * np.exp(-0.5 * (v_f / 6.0) ** 2)
    halo = 35.0 * np.power(1.0 + (rr2 / 18.0) ** 2, -1.5)
    scar_r = np.exp(-0.5 * ((rr2 - 12.5) / 2.2) ** 2)
    sky2 = np.full((180, 180, 3), 70.0, dtype=np.float32)
    pre_fil = np.minimum(
        sky2
        + np.stack([fil * 1.1, fil * 0.9, fil * 0.8], axis=-1)
        + np.minimum(180000.0 * np.power(1.0 + (rr2 / 2.8) ** 2, -2.5), 65535.0)[..., None],
        65535.0,
    )
    sl_fil_scar = sky2 + np.stack(
        [
            fil * 1.1 + halo * 1.3 + 30.0 * scar_r,
            fil * 0.9 + halo * 0.95 + 10.0 * scar_r,
            fil * 0.8 + halo * 0.85 + 6.0 * scar_r,
        ],
        axis=-1,
    )
    sl_fil_gt = sky2 + np.stack([fil * 1.1, fil * 0.9, fil * 0.8], axis=-1)

    fixed_fil, n_fil = radial_chroma_clamped_core_repair(sl_fil_scar, pre_fil)
    assert n_fil == 1
    d_ang = np.abs(np.sin(np.arctan2(yy2 - 90.0, xx2 - 90.0) - ang_f))
    off_med = float(np.median(fixed_fil[(rr2 >= 16.0) & (rr2 <= 36.0) & (d_ang >= np.sin(np.radians(65.0)))].mean(axis=1) - 70.0))
    on_mask = (rr2 <= 16.0) & (np.abs(v_f) <= 5.0)
    on_rec = float(np.mean(fixed_fil[on_mask].mean(axis=1) - 70.0))
    on_gt = float(np.mean(sl_fil_gt[on_mask].mean(axis=1) - 70.0))
    assert abs(off_med) <= 3.0
    assert on_rec >= 0.85 * on_gt
