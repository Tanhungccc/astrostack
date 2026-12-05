"""AP-36: Gamut-Ceiling Wavelet HDR (AP-36a) + NAFNet Starless ONNX Runtime (AP-36b) Tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from astrostack.ai.nafnet_starless import (
    NAFNetStarlessSeparator,
    recompose_sparkling_stars,
    separate_stars_nafnet,
)
from astrostack.hdr_wavelet import (
    atrous_b3_decompose,
    gamut_ceiling_wavelet_hdr,
    should_engage_wavelet_hdr,
)


def test_ap36a_gamut_ceiling_wavelet_hdr_zero_oob_and_preserves_nan() -> None:
    rng = np.random.default_rng(36)
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = (xx - 64.0) ** 2 + (yy - 64.0) ** 2
    # Bright saturated pink/orange M42-like Trapezium core (>=1% core area) + dim background
    core = 0.96 * np.exp(-r2 / 340.0)
    outer = 0.08 * np.exp(-r2 / 1800.0)
    img = np.zeros((3, h, w), dtype=np.float32)
    img[0] = np.clip(0.03 + core * 1.0 + outer * 0.9 + rng.normal(0.0, 0.003, (h, w)), 0.0, 1.0)
    img[1] = np.clip(0.03 + core * 0.55 + outer * 0.45 + rng.normal(0.0, 0.003, (h, w)), 0.0, 1.0)
    img[2] = np.clip(0.04 + core * 0.72 + outer * 0.60 + rng.normal(0.0, 0.003, (h, w)), 0.0, 1.0)
    img[:, 0, 0] = np.nan

    # Verify à-trous B3 perfect reconstruction property
    details, residual = atrous_b3_decompose(img[0, 1:, 1:], n_scales=4)
    reconstructed = residual + np.sum(details, axis=0)
    np.testing.assert_allclose(reconstructed, img[0, 1:, 1:], atol=1e-5, rtol=1e-5)

    engage, _ = should_engage_wavelet_hdr(np.moveaxis(img, 0, -1))
    assert engage is True

    res = gamut_ceiling_wavelet_hdr(img, strength=0.8, auto_only=True)
    assert res.engaged is True
    assert res.image.shape == img.shape
    assert res.out_of_gamut_fraction == 0.0
    assert np.all(np.isnan(res.image[:, 0, 0]))
    fin = np.isfinite(res.image)
    assert float(np.min(res.image[fin])) >= 0.0
    assert float(np.max(res.image[fin])) <= 1.0

    # Flat / dim planetary nebula scene (e.g. NGC 7293 without saturated HDR core) must NOT auto-engage
    flat = np.full((64, 64, 3), 0.12, dtype=np.float32)
    res_skip = gamut_ceiling_wavelet_hdr(flat, auto_only=True)
    assert res_skip.engaged is False
    assert res_skip.reason == "hdr_not_needed"

    neb_dim = np.full((128, 128, 3), 0.04, dtype=np.float32)
    neb_dim[50:78, 50:78, 0] = 0.45
    neb_dim[54:74, 54:74, 1] = 0.30
    neb_dim[0:4, 0:4, :] = 0.90  # tiny bright stars (<0.001 area)
    res_neb = gamut_ceiling_wavelet_hdr(neb_dim, auto_only=True)
    assert res_neb.engaged is False

    # Open cluster of many disconnected bright stars (total core_frac >= 0.01, e.g. M45)
    # must NOT falsely engage Wavelet HDR because no single connected core reaches threshold.
    cluster = np.full((160, 160, 3), 0.04, dtype=np.float32)
    for y_s in range(16, 150, 22):
        for x_s in range(16, 150, 22):
            cluster[y_s - 2 : y_s + 3, x_s - 2 : x_s + 3, :] = 0.94
    res_cluster = gamut_ceiling_wavelet_hdr(cluster, auto_only=True)
    assert res_cluster.engaged is False


def test_ap36b_nafnet_starless_toggle_and_cuda_cpu_onnx_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(360)
    rgb = rng.uniform(0.05, 0.35, size=(3, 96, 112)).astype(np.float32)
    rgb[:, 0, 0] = np.nan

    # Disabled toggle is a zero-cost pass-through
    off_res = separate_stars_nafnet(rgb, enabled=False)
    assert off_res.used is False
    assert off_res.reason == "disabled"
    np.testing.assert_allclose(off_res.starless, rgb, equal_nan=True)

    # Export a tiny deterministic Conv2d ONNX graph sharing runtime with Alcyone v10
    torch = pytest.importorskip("torch")
    import onnxruntime as ort

    class TinyStarlessNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, kernel_size=3, padding=1, bias=False)
            with torch.no_grad():
                self.conv.weight.zero_()
                for c in range(3):
                    self.conv.weight[c, c] = 1.0 / 9.0

        def forward(self, x):
            return self.conv(x)

    onnx_path = tmp_path / "nafnet_starless_tiny.onnx"
    dummy = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    torch.onnx.export(
        TinyStarlessNet().eval(),
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "b", 2: "h", 3: "w"}, "output": {0: "b", 2: "h", 3: "w"}},
        opset_version=17,
        dynamo=False,
    )

    cpu_sep = NAFNetStarlessSeparator(onnx_path, use_gpu=False)
    res_cpu = cpu_sep.separate_tiled(rgb, tile=64, overlap=16)
    assert res_cpu.used is True
    assert np.all(np.isnan(res_cpu.starless[:, 0, 0]))
    assert np.all(np.isnan(res_cpu.stars[:, 0, 0]))
    fin = np.isfinite(rgb)
    np.testing.assert_allclose(res_cpu.starless[fin] + res_cpu.stars[fin], rgb[fin], atol=1e-5)

    if "CUDAExecutionProvider" in ort.get_available_providers():
        res_gpu = separate_stars_nafnet(rgb, enabled=True, model_path=onnx_path, use_gpu=True)
        assert res_gpu.device == "cuda"
        np.testing.assert_allclose(res_gpu.starless[fin], res_cpu.starless[fin], atol=5e-3, rtol=2e-2)


def test_ap36b_recompose_sparkling_stars_bounds_and_nans() -> None:
    rng = np.random.default_rng(77)
    starless = rng.uniform(0.05, 0.45, size=(64, 64, 3)).astype(np.float32)
    stars = np.zeros_like(starless)
    stars[30:35, 30:35, :] = 0.85
    starless[0, 0, :] = np.nan
    out = recompose_sparkling_stars(starless, stars)
    assert out.shape == starless.shape
    assert np.all(np.isnan(out[0, 0, :]))
    fin = np.isfinite(out)
    assert float(np.min(out[fin])) >= 0.0 and float(np.max(out[fin])) <= 1.0
    assert float(out[32, 32, 1]) > float(starless[32, 32, 1]) + 0.30


def test_ap36b_rust_dual_range_and_exact_unscreen_parity(monkeypatch) -> None:
    from astrostack.ai.nafnet_starless import (
        build_6ch_dual_range_chw,
        calibrate_hdr_asinh_domain,
        exact_unscreen_recompose,
        stretch_starless_deep,
    )
    from astrostack.stretch import auto_ghs_params

    rng = np.random.default_rng(42)
    h, w = 160, 192
    lin = np.full((h, w, 3), 120.0, dtype=np.float32) + rng.normal(0.0, 2.5, size=(h, w, 3)).astype(np.float32)
    lin[40:56, 60:76, :] += 18000.0
    lin[2, 3, :] = np.nan

    dom = calibrate_hdr_asinh_domain(lin, min_scale=200.0)
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    ch6_rs = build_6ch_dual_range_chw(lin, dom)
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    ch6_py = build_6ch_dual_range_chw(lin, dom)

    assert ch6_rs.shape == (6, h, w)
    assert np.all(np.isnan(ch6_rs[:, 2, 3]))
    fin6 = np.isfinite(ch6_py)
    np.testing.assert_allclose(ch6_rs[fin6], ch6_py[fin6], atol=1e-5, rtol=0.0)

    orig_st = rng.uniform(0.05, 0.96, size=(h, w, 3)).astype(np.float32)
    sl_anc = np.clip(orig_st * 0.60, 0.0, 1.0).astype(np.float32)
    sl_deep = np.clip(orig_st * 0.72, 0.0, 1.0).astype(np.float32)
    sl_deep[1, 5, :] = np.nan

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    rec_rs = exact_unscreen_recompose(orig_st, sl_anc, sl_deep, denom_floor=0.05)
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    rec_py = exact_unscreen_recompose(orig_st, sl_anc, sl_deep, denom_floor=0.05)

    assert rec_rs.shape == (h, w, 3)
    assert np.all(np.isnan(rec_rs[1, 5, :]))
    fin3 = np.isfinite(rec_py)
    np.testing.assert_allclose(rec_rs[fin3], rec_py[fin3], atol=1e-5, rtol=0.0)

    # Verify Rust masked_lerp_01_rs parity <= 1e-5 + NaN preservation
    from astrostack.ai.nafnet_starless import _get_rust_finish, masked_lerp_01, radial_chroma_clamped_core_repair

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    rs_mod = _get_rust_finish()
    assert rs_mod is not None and hasattr(rs_mod, "masked_lerp_01_rs")

    mask2d = rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)
    lerp_rs = masked_lerp_01(sl_anc, sl_deep, mask2d)
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    lerp_py = masked_lerp_01(sl_anc, sl_deep, mask2d)
    assert np.all(np.isnan(lerp_rs[1, 5, :]))
    np.testing.assert_allclose(lerp_rs[fin3], lerp_py[fin3], atol=1e-5, rtol=0.0)

    # Verify bundled v3c mottle-cap constrains delta_d when 30-120 px waves exist
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    r2 = (yy - 128.0) ** 2 + (xx - 128.0) ** 2
    clean_neb = np.full((256, 256, 3), 80.0, dtype=np.float32) + (180.0 * np.exp(-r2 / (2.0 * 18.0 ** 2)))[..., None]
    clean_neb += rng.normal(0.0, 0.8, size=(256, 256, 3)).astype(np.float32)
    wave_neb = clean_neb + (1.8 * np.sin(2.0 * np.pi * yy / 64.0) * np.cos(2.0 * np.pi * xx / 72.0))[..., None].astype(np.float32)
    r_clean = stretch_starless_deep(clean_neb, auto_ghs_params(clean_neb, snr_adaptive=True))
    r_wave = stretch_starless_deep(wave_neb, auto_ghs_params(wave_neb, snr_adaptive=True))
    assert r_wave.sig_mottle > 0.5
    assert r_wave.delta_d < r_clean.delta_d

    # Verify radial_chroma_clamped_core_repair leaves extended nebula untouched and repairs saturated steep bullseye
    rr = np.hypot(xx - 128.0, yy - 128.0)
    pre_neb = clean_neb + (65000.0 * np.exp(-0.5 * (rr / 14.0) ** 2))[..., None]
    sl_untouched, n_neb = radial_chroma_clamped_core_repair(clean_neb, pre_neb)
    assert n_neb == 0
    np.testing.assert_allclose(sl_untouched, clean_neb, atol=1e-5)

    bg_veil = np.stack(
        [85.0 + 0.08 * (xx - 128.0), 82.0 + 0.06 * (yy - 128.0), 80.0 + 0.05 * (xx - 128.0)],
        axis=-1,
    ).astype(np.float32)
    pre_star = np.minimum(bg_veil + np.minimum(180000.0 * np.power(1.0 + (rr / 2.8) ** 2, -2.5), 65535.0)[..., None], 65535.0)
    scar_ring = np.exp(-0.5 * ((rr - 12.5) / 2.2) ** 2)
    sl_scar = bg_veil.copy()
    sl_scar[..., 0] += 36.0 * scar_ring
    sl_scar[..., 1] += 12.0 * scar_ring
    sl_scar[..., 2] += 8.0 * scar_ring
    sl_fixed, n_star = radial_chroma_clamped_core_repair(sl_scar, pre_star)
    assert n_star == 1
    d_ridge = np.median(sl_fixed[(rr >= 10.0) & (rr <= 16.0)], axis=0) - np.median(sl_fixed[(rr >= 35.0) & (rr <= 48.0)], axis=0)
    assert float(d_ridge[0]) <= 14.0
    assert float(np.max(d_ridge) - np.min(d_ridge)) <= 8.0

    # Verify AP-36c.1 wide-halo (R=45) + 14 px filament crossing center + red scar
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


def test_ap36c_bundled_v3c_dual_range_smoke(monkeypatch) -> None:
    import onnxruntime as ort
    from astrostack.ai.nafnet_starless import NAFNetStarlessSeparator, resolve_nafnet_starless_model_path

    onnx_p = resolve_nafnet_starless_model_path()
    assert onnx_p is not None and onnx_p.name == "nafnet_starless_v3c.onnx"

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    use_gpu = "CUDAExecutionProvider" in ort.get_available_providers()
    sep = NAFNetStarlessSeparator(onnx_p, use_gpu=use_gpu, use_tf32=0)
    assert sep.in_channels == 6

    rng = np.random.default_rng(7)
    img = np.full((192, 224, 3), 85.0, dtype=np.float32) + rng.normal(0.0, 1.5, size=(192, 224, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:192, 0:224].astype(np.float32)
    img += (42000.0 * np.exp(-((yy - 96.0) ** 2 + (xx - 112.0) ** 2) / (2.0 * 2.2 ** 2)))[..., None]
    res = sep.separate_dual_range(img, tile=192, overlap=32, starless_deep=True)
    assert res.used is True
    assert float(np.max(res.starless_lin[86:106, 102:122])) < 0.25 * float(np.max(img[86:106, 102:122]))
    np.testing.assert_allclose(res.starless_lin + res.stars_lin, img, atol=1e-2)
