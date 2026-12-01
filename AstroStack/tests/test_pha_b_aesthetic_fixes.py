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
