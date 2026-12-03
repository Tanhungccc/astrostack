"""Pha B regression tests: RGB DAR sub-pixel align, 1-px despike, highlight color
rolloff, 2-5 sigma chroma transition bridge, and tiled BE boundary anchors."""

from __future__ import annotations

import math
import numpy as np
import pytest


def _add_star(img: np.ndarray, cy: float, cx: float, amp: float, sigma: float = 1.8) -> None:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = amp * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma ** 2)))
    if img.ndim == 3:
        img += g[..., None]
    else:
        img += g


def test_despike_isolated_impulses_removes_single_px_and_keeps_stars() -> None:
    from astrostack.color_calib import despike_isolated_impulses

    rng = np.random.default_rng(7)
    img = rng.normal(60.0, 0.5, size=(128, 128, 3)).astype(np.float32)
    _add_star(img, 64.0, 64.0, 500.0, sigma=1.8)
    star_peak_before = float(img[64, 64, 1])

    # Inject 8 isolated hot & cold single-pixel spikes outside the star
    spikes = [(20, 25, 600.0), (25, 90, -300.0), (100, 30, 800.0), (95, 95, -450.0)]
    for y, x, dv in spikes:
        img[y, x, 0] += dv
        img[y, x, 1] += dv
    img[:3, :3, :] = np.nan

    out, repaired = despike_isolated_impulses(img, sigma_thr=12.0)
    assert repaired >= len(spikes) * 2
    assert np.isnan(out[:3, :3, :]).all()
    assert abs(float(out[64, 64, 1]) - star_peak_before) < 1e-4
    for y, x, _ in spikes:
        assert abs(float(out[y, x, 0]) - 60.0) < 3.0


def test_align_rgb_channels_subpixel_fixes_dar_without_widening_fwhm() -> None:
    from astrostack.color_calib import _measure_rgb_channel_centroids, align_rgb_channels_subpixel

    rng = np.random.default_rng(19)
    h, w = 256, 256
    img = rng.normal(60.0, 0.4, size=(h, w, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Place 25 well-spaced field stars with systematic DAR shift: R shifted (-0.42, +0.21) px
    coords = [(32 + 45 * r, 32 + 45 * c) for r in range(5) for c in range(5)]
    for cy, cx in coords:
        amp = 450.0
        img[..., 0] += amp * np.exp(-(((yy - (cy + 0.21)) ** 2 + (xx - (cx - 0.42)) ** 2) / (2.0 * 1.8 ** 2)))
        img[..., 1] += amp * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 1.8 ** 2)))
        img[..., 2] += amp * np.exp(-(((yy - (cy - 0.01)) ** 2 + (xx - (cx + 0.02)) ** 2) / (2.0 * 1.8 ** 2)))
    img[:2, :2, :] = np.nan

    aligned, info = align_rgb_channels_subpixel(img)
    assert info["applied"] is True
    assert info["n_stars"] >= 18
    assert np.isnan(aligned[:2, :2, :]).all()
    assert info.get("fwhm_ratio", 1.0) <= 1.02

    rg_aft, bg_aft, n_aft = _measure_rgb_channel_centroids(aligned)
    assert n_aft >= 18
    rg_med = np.median(rg_aft, axis=0)
    assert math.hypot(float(rg_med[0]), float(rg_med[1])) < 0.08, f"Residual R-G shift too high: {rg_med}"
    assert math.hypot(float(np.median(bg_aft[:, 0])), float(np.median(bg_aft[:, 1]))) < 0.08


def test_auto_ghs_highlight_color_preserving_rolloff_keeps_hue_ratio() -> None:
    from astrostack.stretch import auto_ghs_stretch

    rng = np.random.default_rng(42)
    h, w = 192, 192
    img = rng.normal(60.0, 0.8, size=(h, w, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.hypot(yy - 96.0, xx - 96.0)
    shell = (rr >= 24.0) & (rr <= 46.0)
    # Strong red H-alpha shell (R/G ~ 2.53) that used to clip R >= 0.98 and wash out
    img[shell, 0] += 22.0
    img[shell, 1] += 8.7
    img[shell, 2] += 8.2
    for sy, sx in [(30, 30), (30, 160), (160, 30), (160, 160)]:
        _add_star(img, sy, sx, 200.0, sigma=1.8)

    out = auto_ghs_stretch(img)
    # Zero saturated clipping >= 0.98 on H-alpha shell
    assert float((out[shell, 0] >= 0.98).mean()) < 0.01
    # Red-to-green contrast over stretched sky retains rich crimson/orange hue (not salmon-pink)
    sky_out = np.median(out[:25, :25], axis=(0, 1))
    shell_sub = np.median(out[shell], axis=0) - sky_out
    rg_ratio = float(shell_sub[0] / max(shell_sub[1], 1e-4))
    assert rg_ratio > 2.25, f"H-alpha R/G collapsed to {rg_ratio:.3f}"


def test_chroma_transition_bridge_and_tiled_bg_edge_anchor() -> None:
    from astrostack.background import tiled_background
    from astrostack.stretch import denoise_nebula_chroma_fine

    # Part A: 2-5 sigma transition chroma bridge preserves Y and smooths 8-10 px chroma waves
    rng = np.random.default_rng(55)
    h, w = 160, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = rng.normal(60.0, 0.5, size=(h, w, 3)).astype(np.float32)
    rr = np.hypot(yy - 80.0, xx - 80.0)
    halo = np.exp(-((rr - 32.0) ** 2) / (2.0 * 10.0 ** 2))
    img += (1.7 * halo)[..., None]  # ~3.4 sigma outer halo band
    band = (rr >= 24.0) & (rr <= 40.0)
    wave = 1.6 * np.sin(yy / 1.5) * np.cos(xx / 1.5)
    img[..., 0] += (wave * halo).astype(np.float32)
    img[..., 2] -= (wave * halo).astype(np.float32)

    y_before = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)
    out = denoise_nebula_chroma_fine(img, star_protect=np.zeros((h, w), np.float32))
    y_after = (0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]).astype(np.float32)
    assert float(np.max(np.abs(y_after - y_before))) < 1e-3
    rb_0 = float(np.std((img[..., 0] - img[..., 2])[band]))
    rb_1 = float(np.std((out[..., 0] - out[..., 2])[band]))
    assert rb_1 < 0.55 * rb_0, (rb_0, rb_1)

    # Part B: Boundary strip anchors on 1280x1280 image with tile_size=256 capture outer 40-px rise
    H2, W2 = 1280, 1280
    yg, xg = np.mgrid[0:H2, 0:W2].astype(np.float32)
    edge_ramp = 4.0 * np.exp(-yg / 28.0) + 4.0 * np.exp(-(H2 - 1 - yg) / 28.0)
    bg_img = (1200.0 + edge_ramp + rng.normal(0.0, 0.8, (H2, W2))).astype(np.float32)
    surf = tiled_background(bg_img, tile_size=256, sigma_clip=3.0)
    res = bg_img - (surf - float(np.median(surf)))
    mid_level = float(np.median(res[500:700, 500:700]))
    top_rim = float(np.median(res[8:36, 400:880]))
    assert abs(top_rim - mid_level) < 0.6, f"Outer rim residual too large: {top_rim - mid_level:+.3f}"


def test_snr_adaptive_alcyone_strength_keeps_noisy_invariant_and_protects_deep_filaments() -> None:
    from astrostack.ai.alcyone_v10 import adaptive_alcyone_strength, try_create_alcyone_v10_denoiser

    s_50, rel_50 = adaptive_alcyone_strength(3.66, 0.85)
    assert s_50 == pytest.approx(0.85, abs=1e-6)
    assert rel_50 == pytest.approx(0.0, abs=1e-6)

    s_825, rel_825 = adaptive_alcyone_strength(1.30, 0.85)
    assert 0.52 <= s_825 <= 0.65, (s_825, rel_825)
    assert rel_825 >= 0.20

    den = try_create_alcyone_v10_denoiser(use_gpu=False)
    if den is None:
        return
    rng = np.random.default_rng(77)
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Noisy 50f-like input (per-channel sigma=6.0 -> sigma_luma ~ 3.6 >= 2.6): bit-identical.
    noisy = rng.normal(60.0, 6.0, (h, w, 3)).astype(np.float32)
    noisy += (18.0 * np.exp(-((yy - 64.0) ** 2 + (xx - 64.0) ** 2) / 18.0))[..., None]
    out_adapt = den.denoise_tiled(noisy, tile=128, overlap=32, halo=24, strength=0.85, adaptive_snr=True)
    assert float(den.last_meta["effective_strength"]) == pytest.approx(0.85, abs=1e-6)
    assert float(den.last_meta["spatial_relief"]) == pytest.approx(0.0, abs=1e-6)
    out_fixed = den.denoise_tiled(noisy, tile=128, overlap=32, halo=24, strength=0.85, adaptive_snr=False)
    assert float(np.max(np.abs(out_adapt - out_fixed))) < 1e-5

    # Clean deep-stack input (sigma=1.2) with sharp 22-sigma filament: adaptive retains closer filament amplitude.
    deep = rng.normal(60.0, 1.2, (h, w, 3)).astype(np.float32)
    fil = 26.0 * np.exp(-((yy - 64.0) ** 2) / 3.2) * np.exp(-((xx - 64.0) ** 2) / 300.0)
    deep += fil[..., None]
    d_adapt = den.denoise_tiled(deep, tile=128, overlap=32, halo=24, strength=0.85, adaptive_snr=True)
    assert float(den.last_meta["effective_strength"]) < 0.65
    assert float(den.last_meta["spatial_relief"]) > 0.25
    d_fixed = den.denoise_tiled(deep, tile=128, overlap=32, halo=24, strength=0.85, adaptive_snr=False)
    ridge = (np.abs(yy - 64.0) <= 1.5) & (np.abs(xx - 64.0) <= 12.0)
    err_adapt = float(np.mean(np.abs(d_adapt[ridge] - deep[ridge])))
    err_fixed = float(np.mean(np.abs(d_fixed[ridge] - deep[ridge])))
    assert err_adapt < err_fixed


def test_snr_adaptive_auto_ghs_invariant_at_50f_and_tames_825f_sky_mottle() -> None:
    from scipy.ndimage import gaussian_filter
    from astrostack.stretch import auto_ghs_stretch

    rng = np.random.default_rng(88)
    h, w = 320, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.hypot(yy - 160.0, xx - 160.0)

    # Low/moderate DR (~30, like 50f): high_snr_damp must be 0 and output bit-exact.
    mod = rng.normal(60.0, 0.85, (h, w, 3)).astype(np.float32)
    ring = np.exp(-((rr - 32.0) ** 2) / 60.0)
    mod[..., 0] += 24.0 * ring
    mod[..., 1] += 12.0 * ring
    mod[..., 2] += 11.0 * ring
    o_mod_a, p_mod_a = auto_ghs_stretch(mod, return_params=True, snr_adaptive=True)
    o_mod_f, p_mod_f = auto_ghs_stretch(mod, return_params=True, snr_adaptive=False)
    assert p_mod_a.high_snr_damp == 0.0
    assert float(np.max(np.abs(o_mod_a - o_mod_f))) < 1e-6

    # Deep high-SNR stack (dr_hi ~ 60) with subtle 0.75 ADU sky mottle + bright core.
    deep = rng.normal(60.0, 0.50, (h, w, 3)).astype(np.float32)
    mottle = 0.75 * np.sin(yy / 18.0) * np.cos(xx / 18.0)
    deep += mottle[..., None]
    deep[..., 0] += 55.0 * ring
    deep[..., 1] += 30.0 * ring
    deep[..., 2] += 28.0 * ring
    core_disk = 7.5 * np.exp(-(rr ** 2) / 140.0)
    deep[..., 0] += 0.9 * core_disk
    deep[..., 1] += core_disk
    deep[..., 2] += 1.05 * core_disk

    o_deep_a, p_deep_a = auto_ghs_stretch(deep, return_params=True, snr_adaptive=True)
    o_deep_f, _ = auto_ghs_stretch(deep, return_params=True, snr_adaptive=False)
    assert p_deep_a.high_snr_damp > 0.75

    sky_roi = (rr > 105.0) & (yy >= 24) & (yy < h - 24) & (xx >= 24) & (xx < w - 24)
    la = gaussian_filter(o_deep_a.mean(axis=2), 12.0) - gaussian_filter(o_deep_a.mean(axis=2), 36.0)
    lf = gaussian_filter(o_deep_f.mean(axis=2), 12.0) - gaussian_filter(o_deep_f.mean(axis=2), 36.0)
    assert float(np.std(la[sky_roi])) < 0.75 * float(np.std(lf[sky_roi]))
    # Core stays deeper (not washed-out pale grey) while still clearly above sky.
    assert float(np.median(o_deep_a[rr <= 10.0])) < float(np.median(o_deep_f[rr <= 10.0]))
    assert float(np.median(o_deep_a[rr <= 10.0])) - float(np.median(o_deep_a[sky_roi])) > 0.15


def test_auto_ghs_saturated_star_no_hollow_donut_core() -> None:
    from astrostack.stretch import auto_ghs_stretch, luminance

    rng = np.random.default_rng(101)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.hypot(yy - 128.0, xx - 128.0)

    # Synthetic Pleiades-like 55k ADU sensor-clipped star with smooth optical wing
    # (R/G clamped below B in saturated core, blue halo across r=4..10 px).
    img = rng.normal(120.0, 1.1, (h, w, 3)).astype(np.float32)
    wing = 1.0 / (1.0 + (rr / 2.2) ** 3.6)
    prof_b = 72000.0 * wing
    prof_g = np.minimum(50500.0, 52000.0 * wing * 0.78)
    prof_r = np.minimum(49000.0, 50000.0 * wing * 0.85)
    img[..., 0] += prof_r
    img[..., 1] += prof_g
    img[..., 2] += prof_b
    # Add blue reflection nebula halo around star (~15..45 px)
    img[..., 2] += (18.0 * np.exp(-((rr - 24.0) ** 2) / (2.0 * 14.0 ** 2))).astype(np.float32)

    out, p = auto_ghs_stretch(img, return_params=True)
    assert p.high_snr_damp == 0.0
    lum = luminance(out)
    core_lum = float(np.mean(lum[rr <= 1.5]))
    ring3_lum = float(np.mean(lum[(rr >= 2.5) & (rr <= 3.5)]))
    ring10_lum = float(np.mean(lum[(rr >= 9.5) & (rr <= 10.5)]))
    assert core_lum >= 0.96, f"Saturated star core depressed to {core_lum:.3f}"
    assert core_lum >= ring3_lum - 1e-4, f"Donut inversion: core={core_lum:.3f} < r=3:{ring3_lum:.3f}"
    assert ring3_lum > ring10_lum + 0.15
    # Verify smooth radial shoulder roll-off without steep bullseye shelves (> 0.25/px)
    r_means = [
        float(np.mean(lum[(rr >= max(0.0, r - 0.5)) & (rr < r + 0.5)] if r > 0 else lum[rr < 0.6]))
        for r in range(11)
    ]
    shoulder_drops = [
        r_means[i] - r_means[i + 1]
        for i in range(10)
        if 0.45 <= r_means[i + 1] <= 0.985 or 0.45 <= r_means[i] <= 0.985
    ]
    assert max(shoulder_drops, default=0.0) <= 0.25, f"Bullseye cliff in shoulder: {shoulder_drops}"


def test_auto_ghs_bright_cluster_does_not_crush_reflection_nebula() -> None:
    from astrostack.stretch import auto_ghs_stretch, luminance

    rng = np.random.default_rng(102)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = rng.normal(60.0, 1.15, (h, w, 3)).astype(np.float32)
    # 5 very bright saturated open-cluster stars pushing p9985/p999 high (<0.4% area)
    for cy_s, cx_s in [(80, 80), (95, 130), (140, 110), (160, 170), (70, 180)]:
        r_s = np.hypot(yy - cy_s, xx - cx_s)
        img += (50000.0 * np.exp(-(r_s ** 2) / (2.0 * 1.9 ** 2)))[..., None]
    # Faint extended blue reflection nebulosity (+14 ADU = ~12 sigma)
    r_neb = np.hypot(yy - 128.0, xx - 128.0)
    neb = np.exp(-((r_neb - 35.0) ** 2) / (2.0 * 18.0 ** 2))
    img[..., 0] += 5.0 * neb
    img[..., 1] += 10.0 * neb
    img[..., 2] += 18.0 * neb

    out, p = auto_ghs_stretch(img, return_params=True)
    assert p.high_snr_damp == 0.0
    lum = luminance(out)
    sky_med = float(np.median(lum[r_neb > 95.0]))
    neb_med = float(np.median(out[(r_neb >= 25.0) & (r_neb <= 45.0), 2]))
    assert neb_med - sky_med >= 0.08, f"Reflection halo too faint: neb_B={neb_med:.3f}, sky={sky_med:.3f}"


def test_align_rgb_channels_affine_corrects_corner_lateral_ca_below_008px() -> None:
    from astrostack.color_calib import _measure_rgb_channel_centroids, align_rgb_channels_subpixel

    rng = np.random.default_rng(111)
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = rng.normal(60.0, 1.0, size=(h, w, 3)).astype(np.float32)

    # Plant 49 well-distributed stars with 0.0 px shift at center and 0.35 px radial lateral CA at corners
    for sy in range(40, h - 35, 70):
        for sx in range(40, w - 35, 70):
            nx = (sx - w / 2.0) / (w / 2.0)
            ny = (sy - h / 2.0) / (h / 2.0)
            dx_r, dy_r = 0.28 * nx + 0.08, 0.28 * ny - 0.05
            dx_b, dy_b = -0.22 * nx - 0.04, -0.22 * ny + 0.06
            amp = float(rng.uniform(400.0, 900.0))
            img[..., 1] += amp * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / 3.2)
            img[..., 0] += amp * np.exp(-((yy - (sy + dy_r)) ** 2 + (xx - (sx + dx_r)) ** 2) / 3.2)
            img[..., 2] += amp * np.exp(-((yy - (sy + dy_b)) ** 2 + (xx - (sx + dx_b)) ** 2) / 3.2)

    out, info = align_rgb_channels_subpixel(img)
    assert info["applied"] is True
    assert info.get("model") == "affine2d"
    rg_pts, bg_pts, n_s, xy_pts = _measure_rgb_channel_centroids(out, return_xy=True)
    assert n_s >= 30
    for cond_name, mask in [
        ("TL", (xy_pts[:, 0] < 0.3 * w) & (xy_pts[:, 1] < 0.3 * h)),
        ("TR", (xy_pts[:, 0] > 0.7 * w) & (xy_pts[:, 1] < 0.3 * h)),
        ("BL", (xy_pts[:, 0] < 0.3 * w) & (xy_pts[:, 1] > 0.7 * h)),
        ("BR", (xy_pts[:, 0] > 0.7 * w) & (xy_pts[:, 1] > 0.7 * h)),
    ]:
        assert float(np.hypot(*np.median(rg_pts[mask], axis=0))) < 0.08, f"{cond_name} R-G failed"
        assert float(np.hypot(*np.median(bg_pts[mask], axis=0))) < 0.08, f"{cond_name} B-G failed"


def test_suppress_star_chromatic_fringe_fixes_red_blue_bloat_keeps_red_stars_and_nebula() -> None:
    from astrostack.color_calib import suppress_star_chromatic_fringe

    rng = np.random.default_rng(112)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = rng.normal(60.0, 0.8, size=(h, w, 3)).astype(np.float32)

    # 1. Blue/white Pleiades star at (80, 80) suffering severe Red bloat in apron (r=4..9 px)
    r1 = np.hypot(yy - 80.0, xx - 80.0)
    g1 = 2500.0 * np.exp(-(r1 ** 2) / (2.0 * 1.4 ** 2)) + 150.0 * np.exp(-(r1 ** 2) / (2.0 * 2.5 ** 2))
    b1 = 3000.0 * np.exp(-(r1 ** 2) / (2.0 * 1.5 ** 2)) + 230.0 * np.exp(-(r1 ** 2) / (2.0 * 3.0 ** 2))
    r_bloat = 2200.0 * np.exp(-(r1 ** 2) / (2.0 * 1.4 ** 2)) + 360.0 * np.exp(-(r1 ** 2) / (2.0 * 3.9 ** 2))
    img[..., 0] += r_bloat
    img[..., 1] += g1
    img[..., 2] += b1

    # 2. Genuine red K/M star at (180, 80) with core R/G ~ 2.0 (must stay warm red!)
    r2 = np.hypot(yy - 180.0, xx - 80.0)
    g2 = 1200.0 * np.exp(-(r2 ** 2) / (2.0 * 1.6 ** 2))
    img[..., 0] += 2.0 * g2
    img[..., 1] += g2
    img[..., 2] += 0.6 * g2

    # 3. Smooth extended H-alpha nebula at (130, 185) (must remain bit-exact untouched!)
    r3 = np.hypot(yy - 130.0, xx - 185.0)
    neb = 40.0 * np.exp(-(r3 ** 2) / (2.0 * 22.0 ** 2))
    img[..., 0] += 2.5 * neb
    img[..., 1] += neb
    img[..., 2] += 1.05 * neb

    out, n_adj = suppress_star_chromatic_fringe(img)
    assert n_adj > 0

    # Apron around blue/white star (r=5..8 px): R clamped down so B >= G and R <= 1.12 * G
    apron = (r1 >= 5.0) & (r1 <= 8.0)
    sg = out[..., 1] - 60.0
    sr = out[..., 0] - 60.0
    sb = out[..., 2] - 60.0
    assert float(np.median(sb[apron])) >= float(np.median(sg[apron])) * 0.95
    assert float(np.median(sr[apron] / np.maximum(sg[apron], 1.0))) <= 1.12

    # Genuine red star body + inner apron preserves warm red ratio
    red_body = r2 <= 3.5
    assert float(np.median(sr[red_body] / np.maximum(sg[red_body], 1.0))) >= 1.75

    # Smooth H-alpha nebula patch stays bit-exact untouched
    neb_roi = r3 <= 20.0
    assert float(np.max(np.abs(out[neb_roi] - img[neb_roi]))) < 1e-4

    # 4. White/blue star sitting directly ON a steep bright H-alpha ridge (M42 Trapezium scenario):
    # must suppress fringe without cutting R below local H-alpha or pulling apron R/G below 0.95
    img2 = rng.normal(60.0, 0.8, size=(h, w, 3)).astype(np.float32)
    neb_halpha = 800.0 * np.exp(-(((yy - 128.0) / 22.0) ** 2 + ((xx - 128.0) / 34.0) ** 2))
    img2[..., 0] += 2.4 * neb_halpha
    img2[..., 1] += 1.0 * neb_halpha
    img2[..., 2] += 1.05 * neb_halpha
    r4 = np.hypot(yy - 128.0, xx - 128.0)
    # Cool/blueish LP-neutral star (core R/G ~ 0.78) with red bloat in apron
    g4 = 3000.0 * np.exp(-(r4 ** 2) / (2.0 * 1.4 ** 2)) + 160.0 * np.exp(-(r4 ** 2) / (2.0 * 2.5 ** 2))
    b4 = 3600.0 * np.exp(-(r4 ** 2) / (2.0 * 1.4 ** 2)) + 210.0 * np.exp(-(r4 ** 2) / (2.0 * 2.7 ** 2))
    r4_bloat = 2300.0 * np.exp(-(r4 ** 2) / (2.0 * 1.4 ** 2)) + 320.0 * np.exp(-(r4 ** 2) / (2.0 * 3.8 ** 2))
    img2[..., 0] += r4_bloat
    img2[..., 1] += g4
    img2[..., 2] += b4

    out2, _ = suppress_star_chromatic_fringe(img2)
    ap4 = (r4 >= 5.0) & (r4 <= 10.0)
    # Local nebula beneath apron: must preserve >= 99% of underlying H-alpha ridge (zero moat)
    neb_r_floor = 60.0 + 2.4 * neb_halpha
    assert float(np.min(out2[..., 0][ap4] / neb_r_floor[ap4])) >= 0.99
    # Star-excess R/G where star apron signal is clear (r=4..7 px) & total R/G preserve H-alpha
    ap4_sig = (r4 >= 4.5) & (r4 <= 7.0) & ((img2[..., 1] - (60.0 + neb_halpha)) > 8.0)
    sub_r4 = out2[..., 0] - neb_r_floor
    sub_g4 = out2[..., 1] - (60.0 + 1.0 * neb_halpha)
    assert 0.90 <= float(np.median(sub_r4[ap4_sig] / np.maximum(sub_g4[ap4_sig], 1.0))) <= 1.25
    assert float(np.median(out2[..., 0][ap4] / np.maximum(out2[..., 1][ap4], 1.0))) >= 1.85


def test_fringe_counter_ignores_subpixel_rounding_noise() -> None:
    """FRINGESU counts meaningful fringe adjustments, not 1e-6 rounding dust on 65k ADU pixels."""
    from astrostack.color_calib import suppress_star_chromatic_fringe

    rng = np.random.default_rng(113)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = rng.normal(2000.0, 0.5, size=(h, w, 3)).astype(np.float32)
    r = np.hypot(yy - 128.0, xx - 128.0)
    # Neutral star with negligible <0.05 ADU dispersion: FRINGESU count must be 0
    g = 8000.0 * np.exp(-(r ** 2) / (2.0 * 1.8 ** 2))
    img[..., 0] += g
    img[..., 1] += g
    img[..., 2] += g
    _, n_adj = suppress_star_chromatic_fringe(img)
    assert n_adj == 0


def test_auto_ghs_isolated_ultra_bright_star_tail_exempts_high_snr_damp() -> None:
    """One ultra-bright field star (52 Cygni / C34_LP) must not trigger high_snr_damp on faint filaments."""
    from astrostack.stretch import auto_ghs_params

    rng = np.random.default_rng(114)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = rng.normal(65.0, 1.0, size=(h, w, 3)).astype(np.float32)
    # Faint extended nebula filament (+10 ADU ~ 10 sigma)
    neb = 10.0 * np.exp(-((xx - 128.0) ** 2) / (2.0 * 14.0 ** 2))
    img[..., 0] += neb
    img[..., 1] += 0.5 * neb
    img[..., 2] += 0.4 * neb
    # Moderate background stars (~200-400 ADU, keeping p99 moderate)
    for cy_s, cx_s in [(40, 40), (40, 210), (210, 40), (210, 210), (128, 30), (128, 220)]:
        r_s = np.hypot(yy - cy_s, xx - cx_s)
        img += (350.0 * np.exp(-(r_s ** 2) / (2.0 * 1.6 ** 2)))[..., None]
    # Single ultra-bright >60 sigma star (e.g. 52 Cygni) whose halo pushes p9985/p99 > 1.8
    r_bright = np.hypot(yy - 128.0, xx - 128.0)
    img += (45000.0 * np.exp(-(r_bright ** 2) / (2.0 * 4.5 ** 2)))[..., None]

    p = auto_ghs_params(img)
    assert p.high_snr_damp == 0.0, f"Expected isolated ultra-bright star tail to exempt damp, got {p.high_snr_damp}"

