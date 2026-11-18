"""Card 71 / AP-18b: the per-channel 2-D sky-flat (chromatic vignetting cure).

Measured defect (card 54 §7): after global equalisation the mean ratios are
neutral, but tile-to-tile scatter concentrates at the frame edges (B/G sd
0.00246 edge vs 0.00176 centre; worst tile 3.6x the sd) — vignetting/dust,
which no per-frame scalar gain can touch.  The cure is multiplicative
(vignetting multiplies the signal): a per-channel sky-flat fitted on sky
tiles only, keeping the global colour.
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.color_calib import flatten_chromatic_sky


def _vignetted(n=384, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    r2 = ((yy - n / 2) ** 2 + (xx - n / 2) ** 2) / (n / 2) ** 2
    base = 1000 + rng.normal(0, 12, (n, n))
    for cy, cx in ((90, 90), (200, 250), (300, 120)):
        base = base + 4000 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 30))
    rgb = np.stack([base] * 3, axis=-1).astype(np.float32)
    rgb[..., 0] *= (1.0 - 0.04 * r2)[..., None][..., 0] if False else (1 - 0.04 * r2)
    rgb[..., 2] *= (1 + 0.03 * r2)
    return rgb


def _ratio_scatter(rgb, tiles=8):
    H, W = rgb.shape[:2]
    ys = np.linspace(0, H, tiles + 1).astype(int)
    xs = np.linspace(0, W, tiles + 1).astype(int)
    vals = []
    for i in range(tiles):
        for j in range(tiles):
            b = rgb[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].reshape(-1, 3)
            f = np.isfinite(b).all(axis=1) & (b > 0).all(axis=1)
            if f.sum() >= 32:
                m = np.median(b[f], axis=0)
                vals.append(m[2] / m[1])
    return float(np.std(vals)), vals


def test_vignetting_field_is_removed_and_global_colour_kept():
    rgb = _vignetted()
    sd_before, vals_before = _ratio_scatter(rgb)
    out, info = flatten_chromatic_sky(rgb)
    sd_after, vals_after = _ratio_scatter(out)
    assert info["status"] == "applied"
    assert sd_after < sd_before / 3, (sd_before, sd_after)
    # the global colour is preserved: the median B/G must not move much
    assert abs(np.median(vals_after) - np.median(vals_before)) < 0.005
    assert info["max_abs_gain"] < 0.12


def test_nebulosity_is_not_fitted_away():
    rgb = _vignetted()
    yy, xx = np.mgrid[0:384, 0:384]
    neb = 3000 * np.exp(-(((yy - 250) ** 2 + (xx - 250) ** 2) / 4000))
    rgb[..., 0] = rgb[..., 0] + neb   # an H-alpha-ish blob in R
    out, _info = flatten_chromatic_sky(rgb)
    before = float(rgb[240:260, 240:260, 0].mean())
    after = float(out[240:260, 240:260, 0].mean())
    # MEASURED bound (card 71): a pathological 3x-sky blob covering ~25 of
    # 144 tiles costs 4.5 % of its own flux through the bisquare fit (the
    # hard cap is max_gain=1.10 -> <= 10 % worst case).  Real nebulosity
    # touches fewer tiles and loses less; the dark-half tile medians plus
    # the Tukey weights are what keep the number here at all.
    assert abs(after - before) / before < 0.05, (
        f"nebula flux changed {abs(after - before) / before:.3f}")
    # and the vignetting field must still be corrected with the nebula in
    sd_before, _ = _ratio_scatter(rgb)
    sd_after, _ = _ratio_scatter(out)
    assert sd_after < sd_before / 2, (sd_before, sd_after)


def test_degenerate_cases_return_unchanged_with_a_reason():
    tiny = np.ones((16, 16, 3), np.float32)
    out, info = flatten_chromatic_sky(tiny)
    assert info["status"].startswith("skipped")
    assert np.allclose(out, tiny)


def test_nan_state_is_preserved():
    rgb = _vignetted()
    rgb[:2, :, :] = np.nan
    out, info = flatten_chromatic_sky(rgb)
    assert np.isnan(out[:2]).all(), "the coverage state must survive"
    assert np.isfinite(out[2:]).all()
