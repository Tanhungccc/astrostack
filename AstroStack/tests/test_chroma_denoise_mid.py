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


def test_background_rbf_works_on_non_square_images(tmp_path):
    """The RBF background model crashed on every non-square image.

    scipy's Rbf does not broadcast: the old call passed (1, W) and (H, 1)
    sample grids and raised "Array lengths must be equal" whenever H != W
    (the square test images hid it until the real 3723x2080 frame).
    """
    from astropy.io import fits

    from astrostack.postprocess import process_background_and_noise

    rng = np.random.default_rng(11)
    # 480x320: the sampler needs a >= 3x3 lattice of 64-px patches for the
    # thin-plate RBF to be well-posed (below 9 samples it falls back to a
    # plane -- see _rbf_surface)
    img = (np.full((3, 480, 320), 1000.0, dtype=np.float32)
           + rng.normal(0, 3.0, size=(3, 480, 320)).astype(np.float32))
    # a real gradient the model must follow
    yy, xx = np.mgrid[0:480, 0:320]
    img += (0.02 * yy + 0.01 * xx).astype(np.float32)
    src = tmp_path / "in.fits"
    fits.PrimaryHDU(img).writeto(src)
    out = tmp_path / "out.fits"
    process_background_and_noise(src, out, tile_mb=32, denoise=False,
                                 background_model="rbf", overwrite=True)
    res = np.asarray(fits.getdata(out), dtype=np.float32)
    assert res.shape == img.shape
    h = fits.getheader(out)
    assert "RBF" in str(h.get("BGPROC", ""))
    # the sky LEVEL is kept (contract A4) and the 12.8-ADU corner-to-corner
    # gradient is gone
    def corners(a):
        return [float(np.median(a[y:y+64, x:x+64])) for (y, x) in
                ((0, 0), (0, a.shape[1]-64), (a.shape[0]-64, 0),
                 (a.shape[0]-64, a.shape[1]-64))]
    c_in, c_out = corners(img[1]), corners(res[1])
    assert max(c_in) - min(c_in) > 10.0              # the input HAS the tilt
    assert max(c_out) - min(c_out) < 1.5             # the fit removed it
    assert float(np.mean(res[1])) == pytest.approx(1000.0, abs=10.0)


def test_extended_object_mask_protects_a_nebula_from_the_tiled_be():
    """card 151: the tile BE must not eat an object bigger than a tile.

    Acceptance the user set: the [O III]-core and H-alpha-shell flux stay
    within 2-3 % while the sky field flattens below 0.2 ADU.
    """
    from astrostack.background import tiled_background
    from astrostack.postprocess import extended_object_mask

    rng = np.random.default_rng(13)
    H, W = 512, 512
    yy, xx = np.mgrid[0:H, 0:W]
    img = 1000.0 + rng.normal(0, 3.0, size=(H, W)).astype(np.float32)
    img += (0.01 * yy).astype(np.float32)                    # a real gradient
    r2 = (yy - 256) ** 2 + (xx - 256) ** 2
    neb = r2 < 90 ** 2
    img[neb] += 60.0                                         # extended object
    mask = extended_object_mask(img)
    assert mask[neb].mean() > 0.99           # the object is fully masked
    bg = tiled_background(img, tile_size=64, sigma_clip=3.0, mask=mask)
    out = img - (bg - np.median(bg))
    # the object survives (no hollow core)
    assert float(np.mean(out[neb])) == pytest.approx(1060.0, rel=0.03)
    # and the gradient is gone on the sky
    sky = ~ndimage_dilate(neb)
    corners = [float(np.median(out[y:y+64, x:x+64][sky[y:y+64, x:x+64]]))
               for (y, x) in ((0, 0), (0, W - 64), (H - 64, 0), (H - 64, W - 64))]
    assert max(corners) - min(corners) < 2.0


def ndimage_dilate(m):
    from scipy import ndimage

    return ndimage.binary_dilation(m, structure=np.ones((9, 9), bool))


def test_wcs_pc_matrix_is_isotropic_at_nonzero_dec():
    """card 153: the FITS TAN convention has NO cos(dec) in the CD matrix.

    The old _make_wcs divided the first CD row by cos(dec_field): every
    conforming reader then divided cos(dec) a second time (a +7 % RA scale
    error).  Measured tell: PC22/PC11 == cos(dec) to six digits.  The ground
    truth here is astropy's own TAN projection: the solver must reproduce it.
    """
    from astropy.wcs import WCS

    from astrostack.celestial.plate_solving.triangle import (
        _fit_similarity, _make_wcs, _tangent,
    )

    rng = np.random.default_rng(17)
    for dec0 in (-20.0, -60.0):
        ra0 = 337.4
        scale = 0.001021                       # deg/px (~3.68 "/px)
        ref = WCS(naxis=2)
        ref.wcs.crpix = [1000.0, 1000.0]
        ref.wcs.crval = [ra0, dec0]
        ref.wcs.cd = [[-scale, 0.0], [0.0, scale]]
        ref.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        pix = rng.uniform(100, 1900, size=(40, 2))
        ra, dec = ref.wcs_pix2world(pix[:, 0], pix[:, 1], 0)

        tan_xy, r0, d_ = _tangent(np.column_stack((ra, dec)))
        coef = _fit_similarity(pix, tan_xy)
        w = _make_wcs(coef, ra0=r0, dec0=d_, image_shape=(2000, 2000))
        cd = w.wcs.cd
        # (1) isotropy: no cos(dec) anywhere in the matrix
        assert abs(abs(cd[1, 1]) / abs(cd[0, 0]) - 1.0) < 1e-3, dec0
        assert abs(abs(cd[1, 0]) / abs(cd[0, 1]) - 1.0) < 1e-3, dec0
        # (2) the scale is the physical one, not scaled by cos(dec)
        assert abs(abs(cd[0, 0]) - scale) / scale < 1e-2, dec0
        # (3) astropy's own TAN round trip recovers the pixels
        x2, y2 = w.all_world2pix(ra, dec, 0)
        assert float(np.max(np.hypot(x2 - pix[:, 0], y2 - pix[:, 1]))) < 0.5, dec0


def test_gaia_wb_uses_sky_subtracted_flux_not_pedestal_diluted():
    """card 153: a 10 % colour signal on a 1200-ADU pedestal must be seen."""
    from astrostack.finish_guided import white_balance_from_catalog

    H = W = 96
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[...] = 1200.0                            # the pedestal
    # three "white" stars whose R is 10 % fainter than G and B
    for (y, x) in ((30, 30), (30, 66), (66, 48)):
        yy, xx = np.mgrid[y - 6:y + 7, x - 6:x + 7]
        g = 300.0 * np.exp(-(((yy - y) ** 2 + (xx - x) ** 2) / (2 * 2.0 ** 2)))
        img[y - 6:y + 7, x - 6:x + 7, 0] += 0.90 * g     # R: 10 % low
        img[y - 6:y + 7, x - 6:x + 7, 1] += g
        img[y - 6:y + 7, x - 6:x + 7, 2] += g

    class _FakeWCS:                                  # the positions are exact
        def all_world2pix(self, ra, dec, origin):
            return np.asarray(ra), np.asarray(dec)

    import pandas as pd
    rows = [{"ra": 30.0, "dec": 30.0, "phot_g_mean_mag": 10.0, "bp_rp": 0.7},
            {"ra": 30.0, "dec": 66.0, "phot_g_mean_mag": 10.0, "bp_rp": 0.7},
            {"ra": 66.0, "dec": 48.0, "phot_g_mean_mag": 10.0, "bp_rp": 0.7}]
    # project_catalog reads ra/dec as pixels through the fake WCS
    import astrostack.finish_guided as fg
    import pytest as _pytest

    def _fake_project(wcs, shape, cache_path, mag_limit=18.0):
        return (np.array([30.0, 30.0, 66.0]),
                np.array([30.0, 66.0, 48.0]),
                np.array([10.0, 10.0, 10.0]),
                np.array([0.7, 0.7, 0.7]))

    orig = fg.project_catalog
    fg.project_catalog = _fake_project
    try:
        out, gains, n = white_balance_from_catalog(img, _FakeWCS(), "x.csv")
    finally:
        fg.project_catalog = orig
    assert n == 3
    # the measured colour is R 10 % low -> gains must fix it (~1/0.9)
    assert gains[0] == _pytest.approx(1.0 / 0.90, rel=0.05)
    assert gains[1] == 1.0
    assert gains[2] == _pytest.approx(1.0, abs=0.05)


def test_chroma_denoise_mid_does_not_bleed_saturated_core_into_halo():
    """2026-11-27 NGC 7023 fix: a bright magenta-clipped star core (R,B >> G)
    must not bleed its chroma into the surrounding faint blue reflection halo."""
    rng = np.random.default_rng(21)
    H = W = 128
    img = rng.normal(0.0, 2.0, size=(H, W, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.hypot(yy - 64.0, xx - 64.0)
    # Faint blue reflection halo (+20 R, +22 G, +28 B)
    halo = (rr >= 10.0) & (rr <= 35.0)
    img[halo, 0] += 20.0
    img[halo, 1] += 22.0
    img[halo, 2] += 28.0
    # Saturated central star with clipped Green -> magenta core
    core = rr < 8.0
    img[core, 0] += 60000.0
    img[core, 1] += 40000.0
    img[core, 2] += 60000.0

    out = chroma_denoise_mid(img, sigma_px=16.0)
    ring = (rr >= 14.0) & (rr <= 26.0)
    g_before = float(np.mean(img[..., 1][ring]))
    g_after = float(np.mean(out[..., 1][ring]))
    # Halo G must not be collapsed downward by bleeding core Cb/Cr
    assert g_after >= g_before - 1.5, (g_before, g_after)


def test_denoise_nebula_chroma_fine_cleans_interior_blotches_preserving_luma_and_stars():
    """Fine 3.5-px chroma smooth inside nebula cleans 4-px color speckles
    while keeping luminance exact, OIII/H-alpha color ratio intact, and star cores isolated.
    """
    from astrostack.stretch import denoise_nebula_chroma_fine

    rng = np.random.default_rng(31)
    H = W = 128
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.hypot(yy - 64.0, xx - 64.0)
    img = rng.normal(60.0, 0.4, size=(H, W, 3)).astype(np.float32)
    shell = (rr >= 16.0) & (rr <= 38.0)
    core = rr < 16.0
    img[shell, 0] += 18.0
    img[core, 1] += 8.0
    img[core, 2] += 10.0

    # Inject 4-px mid-fine chroma noise (purple/yellow speckles) inside nebula ONLY
    raw_c = rng.normal(0.0, 2.5, size=(H, W)).astype(np.float32)
    import cv2 as _cv2
    blotch = _cv2.GaussianBlur(raw_c, (0, 0), 1.6)
    img[shell | core, 0] += 3.0 * blotch[shell | core]
    img[shell | core, 2] -= 3.0 * blotch[shell | core]
    # Re-center Y so luminance stays close while Cb/Cr fluctuates strongly
    y0 = _luma(img)
    # Also embed a bright blue star at (64, 64) protected by star_protect
    star_prot = np.exp(-((yy - 64.0) ** 2 + (xx - 64.0) ** 2) / (2.0 * 2.5 ** 2)).astype(np.float32)
    img += (400.0 * np.exp(-((yy - 64.0) ** 2 + (xx - 64.0) ** 2) / (2.0 * 1.6 ** 2)))[..., None]
    img[63:66, 63:66, 2] += 120.0

    out = denoise_nebula_chroma_fine(img, star_prot, sigma_px=3.5, strength=0.72)
    y1 = _luma(out)
    assert float(np.max(np.abs(y1 - _luma(img)))) < 1e-3

    # Chroma speckle std (R - B inside H-alpha shell) drops substantially (~40%+ at strength=0.72)
    ann = shell & (rr >= 20) & (rr <= 34)
    rb_before = float(np.std((img[..., 0] - img[..., 2])[ann]))
    rb_after = float(np.std((out[..., 0] - out[..., 2])[ann]))
    assert rb_after < 0.65 * rb_before, (rb_before, rb_after)

    # Protected blue star center retains its blue excess
    assert float((out[64, 64, 2] - out[64, 64, 0])) > 80.0
    # Shell mean color stays within 2%
    assert abs(float(np.mean(out[..., 0][shell])) / float(np.mean(img[..., 0][shell])) - 1.0) < 0.02
    _ = y0


