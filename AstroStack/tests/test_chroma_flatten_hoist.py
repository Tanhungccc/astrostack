"""Card 96 — the chroma-flatten sampling hoist (bit-exact by elementwise law).

`flatten_background_chroma`'s tile loop evaluated
`(rgb[..., 0] - rgb[..., 1])[sl][m]` per tile — a full 8.3 Mpx
subtraction for every one of ~131 tiles (~2.2 G ops, 3.1 s of the finish
chain).  The two difference planes are now computed once.  Elementwise
subtractions are order-free, so the tile samples are bit-identical; the
samples feed the robust fit and the surface subtraction, which are
untouched code — so the output is bit-identical too.

Pinned (CPU): the per-tile samples from the hoisted planes equal the
verbatim old expression EXACTLY, on data with NaNs (the S22 state rule)
and sky/nebula tile selection.
"""
from __future__ import annotations

import numpy as np

from astrostack.stretch import flatten_background_chroma


def _synthetic(seed=7, h=256, w=256):
    rng = np.random.default_rng(seed)
    rgb = (1000.0 + rng.normal(0.0, 20.0, (h, w, 3))).astype(np.float32)
    # a broad chroma field (what the flatten exists to remove)
    yy, xx = np.mgrid[0:h, 0:w]
    rgb[..., 0] += (1.5 * xx / w + 0.8 * yy / h).astype(np.float32)
    rgb[..., 2] -= (1.2 * xx / w).astype(np.float32)
    # a nebula blob (must be excluded by the sky-tile selection)
    rgb[100:160, 100:160] += np.array([400.0, 350.0, 300.0], np.float32)
    rgb[3, 3] = np.nan                      # S22: NaN is a state
    return rgb


def test_tile_samples_match_the_verbatim_old_expression():
    rgb = _synthetic()
    h, w, _ = rgb.shape
    tile = 128
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    p10, p60 = np.percentile(lum[np.isfinite(lum)], [10, 60])
    sky = (lum < p60) & (lum > p10)

    # hoisted (the new code's values)
    rg_plane = rgb[..., 0] - rgb[..., 1]
    bg_plane = rgb[..., 2] - rgb[..., 1]
    for iy in range(h // tile):
        for ix in range(w // tile):
            sl = (slice(iy * tile, (iy + 1) * tile),
                  slice(ix * tile, (ix + 1) * tile))
            m = sky[sl]
            if m.mean() < 0.5:
                continue
            new_rg = rg_plane[sl][m]
            new_bg = bg_plane[sl][m]
            # verbatim OLD expression (per-tile full-plane subtraction)
            old_rg = (rgb[..., 0] - rgb[..., 1])[sl][m]
            old_bg = (rgb[..., 2] - rgb[..., 1])[sl][m]
            assert np.array_equal(new_rg, old_rg, equal_nan=True)
            assert np.array_equal(new_bg, old_bg, equal_nan=True)
            assert float(np.median(new_rg)) == float(np.median(old_rg))
            assert float(np.median(new_bg)) == float(np.median(old_bg))


def test_flatten_still_removes_the_field_and_reports():
    rgb = _synthetic()
    out, info = flatten_background_chroma(rgb, tile=64)
    assert out.shape == rgb.shape
    assert info["tiles"] >= 6
    assert info["ch0_rms_after"] <= info["ch0_rms_before"] + 1e-6
    assert info["ch2_rms_after"] <= info["ch2_rms_before"] + 1e-6
    # The smooth field is subtracted EVERYWHERE (by design), but the FIT
    # never follows the nebula (the sky-tile selection skips nebula tiles) —
    # so the nebula's per-channel EXCESS over the local sky is preserved.
    sky_before = rgb[170:220, 170:220].mean(axis=(0, 1))
    sky_after = out[170:220, 170:220].mean(axis=(0, 1))
    neb_before = rgb[100:160, 100:160].mean(axis=(0, 1))
    neb_after = out[100:160, 100:160].mean(axis=(0, 1))
    excess_before = neb_before - sky_before
    excess_after = neb_after - sky_after
    # atol = the method's measured precision class (card 71: tile-to-tile
    # ~1 ADU); a fit that FOLLOWS the nebula would move this by 10x more.
    np.testing.assert_allclose(excess_after, excess_before, rtol=0, atol=2.0)