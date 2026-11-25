"""Card 149 — mid-scale chroma denoise (the user's three hard constraints).

1. linear opponent split (CIE Lab's cube root breaks on signed linear data);
2. the luminance is invariant (only Cb/Cr are filtered) -> FWHM 0.0 %;
3. the protect ramp is luminance-SNR based with a feather, so the nebula's
   colour boundaries (H-alpha shell around the [O III] core) never bleed.
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.stretch import chroma_denoise_mid


def _luma(img):
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def _with_stars(img):
    """A few gaussian stars so the pinned FWHM instrument has subjects."""
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    # >= 8 stars, >= 32 px apart: the beauty detector's MIN_SEPARATION_PX is
    # 30 (card 138), and _pinned_fwhm_ratio refuses fewer than 8 subjects
    for (cy, cx, amp) in ((48, 48, 800.0), (48, 112, 600.0), (48, 176, 700.0),
                          (112, 48, 650.0), (112, 112, 500.0),
                          (112, 176, 550.0), (176, 48, 480.0),
                          (176, 112, 520.0), (176, 176, 460.0)):
        g = amp * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 2.0 ** 2)))
        img += g[..., None].astype(np.float32)
    return img


def test_luminance_is_invariant_to_float32_rounding():
    rng = np.random.default_rng(5)
    img = rng.normal(0, 5.0, size=(224, 224, 3)).astype(np.float32)  # signed!
    img = _with_stars(img)
    out = chroma_denoise_mid(img, sigma_px=8.0)
    y0, y1 = _luma(img), _luma(out)
    assert float(np.max(np.abs(y1 - y0))) < 1e-3          # ADU-scale rounding
    # and the noise of Y is untouched (the FWHM cannot move)
    from astrostack.integration.services import _pinned_fwhm_ratio
    assert _pinned_fwhm_ratio(img, out) == pytest.approx(1.0, abs=0.01)


def test_works_on_signed_data_without_clipping():
    rng = np.random.default_rng(6)
    img = rng.normal(-2.0, 5.0, size=(48, 48, 3)).astype(np.float32)
    out = chroma_denoise_mid(img, sigma_px=6.0)
    assert np.isfinite(out).all()
    assert float(out.min()) < 0.0            # the negative tail survives


def test_sky_chroma_mottle_is_halved_and_nebula_colours_survive():
    """Acceptance (c): >=50 % mid-scale mottle cut, nebula ratios < 2 %."""
    rng = np.random.default_rng(7)
    H = W = 128
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[...] = 10.0 + rng.normal(0, 4.0, size=(H, W, 3)).astype(np.float32)
    # mid-scale chroma mottle on the sky: 32-px patches of R/B excess
    yy, xx = np.mgrid[0:H, 0:W]
    mottle = 3.0 * np.sin(yy / 16.0) * np.cos(xx / 16.0)
    img[..., 0] += mottle
    img[..., 2] -= mottle
    # a nebula: red shell ring + teal core (bright in Y)
    neb = ((yy - 64) ** 2 + (xx - 64) ** 2) < 22 ** 2
    shell = neb & (((yy - 64) ** 2 + (xx - 64) ** 2) > 14 ** 2)
    img[neb] += 60.0
    img[shell, 0] += 40.0                      # H-alpha red shell
    img[neb & ~shell, 2] += 30.0               # [O III] teal core

    out = chroma_denoise_mid(img, sigma_px=8.0)

    def mottle_rms(a, mask):
        return (float(np.std((a[..., 0] - a[..., 1])[mask])),
                float(np.std((a[..., 2] - a[..., 1])[mask])))
    sky = ~neb
    before, after = mottle_rms(img, sky), mottle_rms(out, sky)
    assert after[0] < 0.5 * before[0] and after[1] < 0.5 * before[1]

    def ratio(a, mask, i, j):
        return float(np.mean(a[..., i][mask]) / np.mean(a[..., j][mask]))
    core, sh = (neb & ~shell), shell
    for mask, name in ((core, "core"), (sh, "shell")):
        for i, j in ((0, 2), (2, 0)):
            r0, r1 = ratio(img, mask, i, j), ratio(out, mask, i, j)
            assert abs(r1 / r0 - 1.0) < 0.02, (name, i, j, r0, r1)


def test_strength_zero_returns_input_bit_identical():
    rng = np.random.default_rng(8)
    img = rng.normal(0, 1, size=(16, 16, 3)).astype(np.float32)
    assert np.array_equal(chroma_denoise_mid(img, strength=0.0), img)
    with pytest.raises(ValueError):
        chroma_denoise_mid(img, strength=1.5)
    with pytest.raises(ValueError):
        chroma_denoise_mid(img[..., :2])
