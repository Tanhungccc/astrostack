"""Tests for scientific palette conventions: Foraxx math, map_planes layouts,
multi-session combine, and the palette preview guard."""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.narrowband import (
    combine_filter_stacks,
    foraxx_palette,
    map_planes,
)


class TestForaxxFormula:
    """Bill Blanshan's dynamic combination (documented on CloudyNights)."""

    @staticmethod
    def _planes(shape=(32, 32)):
        rng = np.random.default_rng(0)
        sii = rng.uniform(0, 1000, shape).astype(np.float32)
        ha = rng.uniform(0, 1000, shape).astype(np.float32)
        oiii = rng.uniform(0, 1000, shape).astype(np.float32)
        return sii, ha, oiii

    def test_blue_channel_is_oiii(self):
        sii, ha, oiii = self._planes()
        rgb = foraxx_palette(sii, ha, oiii)
        np.testing.assert_allclose(rgb[..., 2], oiii)

    def test_red_is_sii_where_oiii_dominates(self):
        sii, ha, oiii = self._planes()
        oiii[:] = 1000.0  # OIII everywhere → red slot comes from SII
        rgb = foraxx_palette(sii, ha, oiii)
        np.testing.assert_allclose(rgb[..., 0], sii, rtol=1e-4)

    def test_red_is_ha_where_oiii_absent(self):
        sii, ha, oiii = self._planes()
        oiii[:] = 0.0
        rgb = foraxx_palette(sii, ha, oiii)
        np.testing.assert_allclose(rgb[..., 0], ha, rtol=1e-4)

    def test_output_stays_linear_flux(self):
        # Blending happens in flux units: scaling all inputs by k scales
        # every output channel by k (masks are scale-invariant).
        sii, ha, oiii = self._planes()
        rgb1 = foraxx_palette(sii, ha, oiii)
        rgb2 = foraxx_palette(2.0 * sii, 2.0 * ha, 2.0 * oiii)
        for c in range(3):
            np.testing.assert_allclose(
                rgb2[..., c], 2.0 * rgb1[..., c], rtol=1e-3
            )


class TestMapPlanes:
    def test_hoo_channels_last_merges_oiii(self):
        rgb = np.stack([
            np.full((8, 8), 10.0, np.float32),   # Ha
            np.full((8, 8), 20.0, np.float32),   # OIII plane 1
            np.full((8, 8), 40.0, np.float32),   # OIII plane 2
        ], axis=-1)
        out = map_planes(rgb, "HOO")
        np.testing.assert_allclose(out[..., 0], 10.0)
        np.testing.assert_allclose(out[..., 1], 30.0)  # mean(20, 40)
        np.testing.assert_allclose(out[..., 2], 30.0)

    def test_channels_first_round_trip(self):
        rgb_last = np.random.default_rng(1).uniform(0, 100, (8, 8, 3)).astype(np.float32)
        out_last = map_planes(rgb_last, "SHO")
        out_first = map_planes(np.moveaxis(rgb_last, -1, 0), "SHO")
        np.testing.assert_allclose(out_last, out_last)  # sanity
        np.testing.assert_allclose(
            np.moveaxis(out_first, 0, -1), out_last, rtol=1e-6
        )

    def test_foraxx_via_map_planes(self):
        rgb = np.random.default_rng(2).uniform(0, 100, (8, 8, 3)).astype(np.float32)
        out = map_planes(rgb, "FORAXX")
        assert out.shape == (8, 8, 3)
        # B == OIII
        np.testing.assert_allclose(out[..., 2], rgb[..., 2])

    def test_rejects_non_3channel(self):
        with pytest.raises(ValueError):
            map_planes(np.zeros((8, 8), np.float32), "SHO")


class TestCombineFilterStacks:
    @pytest.fixture
    def sessions(self, tmp_path):
        rng = np.random.default_rng(3)
        shape = (32, 32)
        paths = {}
        for key, level in (("sii", 50.0), ("ha", 500.0), ("oiii", 200.0)):
            p = tmp_path / f"{key}_stack.fits"
            fits.writeto(
                p,
                (level + rng.normal(0, 2, shape)).astype(np.float32),
                overwrite=True,
            )
            paths[key] = p
        return paths, shape

    def test_sho_combine(self, sessions, tmp_path):
        paths, shape = sessions
        out = tmp_path / "sho.fits"
        result = combine_filter_stacks(paths, "SHO", out)
        assert result == out
        data = fits.getdata(out)
        header = fits.getheader(out)
        assert data.shape == (3, *shape)  # channels-first
        np.testing.assert_allclose(data[0], fits.getdata(paths["sii"]))
        np.testing.assert_allclose(data[1], fits.getdata(paths["ha"]))
        np.testing.assert_allclose(data[2], fits.getdata(paths["oiii"]))
        assert header["PALETTE"] == "SHO"
        assert "SRC1" in header and "SRC3" in header

    def test_hoo_combine_merges_oiii(self, tmp_path):
        rng = np.random.default_rng(4)
        ha_p = tmp_path / "ha.fits"
        oiii_p = tmp_path / "oiii.fits"
        fits.writeto(ha_p, np.full((16, 16), 100.0, np.float32), overwrite=True)
        # OIII split across two half-flux planes would not happen for a mono
        # session stack — HOO here just uses the single OIII stack twice.
        fits.writeto(oiii_p, np.full((16, 16), 70.0, np.float32), overwrite=True)
        out = tmp_path / "hoo.fits"
        combine_filter_stacks({"ha": ha_p, "oiii": oiii_p}, "HOO", out)
        data = fits.getdata(out)
        np.testing.assert_allclose(data[1], 70.0)
        np.testing.assert_allclose(data[2], 70.0)
        assert fits.getheader(out)["PALETTE"] == "HOO"

    def test_shape_mismatch_rejected(self, sessions, tmp_path):
        paths, shape = sessions
        wrong = tmp_path / "wrong_shape.fits"
        fits.writeto(
            wrong,
            np.zeros((shape[0] - 4, shape[1]), np.float32),
            overwrite=True,
        )
        bad = dict(paths, ha=wrong)
        with pytest.raises(ValueError, match="does not match"):
            combine_filter_stacks(bad, "SHO", tmp_path / "x.fits")

    def test_missing_plane_rejected(self, sessions, tmp_path):
        paths, _ = sessions
        with pytest.raises(ValueError, match="missing"):
            combine_filter_stacks({"ha": paths["ha"]}, "HOO", tmp_path / "x.fits")

    def test_refuses_overwrite(self, sessions, tmp_path):
        paths, _ = sessions
        out = tmp_path / "exists.fits"
        out.write_text("x")
        with pytest.raises(ValueError, match="Output exists"):
            combine_filter_stacks(paths, "SHO", out)


class TestPalettePreviewGuard:
    def test_fits_palette_reads_card(self, tmp_path):
        from astrostack.preview import fits_palette

        p = tmp_path / "a.fits"
        fits.writeto(p, np.zeros((4, 4), np.float32), overwrite=True)
        assert fits_palette(p) is None
        h = fits.getheader(p)
        h["PALETTE"] = "HOO"
        fits.writeto(p, np.zeros((4, 4), np.float32), h, overwrite=True)
        assert fits_palette(p) == "HOO"

    def test_render_guard_changes_strong_cast(self):
        """calibrate_color=False must skip background neutralization: on a
        strongly Ha-dominant image the two render paths must differ."""
        from astrostack.preview import render_display_uint8

        h, w = 64, 64
        yy, xx = np.mgrid[0:h, 0:w]
        gradient = (xx / w) * 50.0
        blob = 4000.0 * np.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / 80.0)
        rgb = np.stack([
            300.0 + gradient + blob,  # Ha-dominant
            100.0 + gradient,
            100.0 + gradient,
        ], axis=-1).astype(np.float32)

        neutralized = render_display_uint8(
            rgb, stretch="linear", calibrate_color=True
        )
        preserved = render_display_uint8(
            rgb, stretch="linear", calibrate_color=False
        )
        assert not np.array_equal(neutralized, preserved)

    def test_load_fits_preview_guard_activates_from_header(self, tmp_path):
        """The PALETTE header card must switch the preview to the
        no-neutralization path: identical pixels, different renders."""
        # Qt-free home: the helper lives in astrostack.preview (re-exported by
        # gui.main_window for the GUI) so this runs without PySide6.
        from astrostack.preview import _load_fits_preview

        h, w = 64, 64
        yy, xx = np.mgrid[0:h, 0:w]
        rng = np.random.default_rng(5)
        gradient = (xx / w) * 50.0
        # noise gives the sky a proper hump so neutralization has a target
        noise = rng.normal(0, 3.0, (h, w)).astype(np.float32)
        rgb = np.stack([
            300.0 + gradient + noise,  # Ha-dominant background
            100.0 + gradient + noise,
            100.0 + gradient + noise,
        ], axis=-1).astype(np.float32)

        plain = tmp_path / "plain.fits"
        mapped = tmp_path / "mapped.fits"
        fits.writeto(plain, np.moveaxis(rgb, -1, 0), overwrite=True)
        hdr = fits.getheader(plain)
        hdr["PALETTE"] = "HOO"
        fits.writeto(mapped, np.moveaxis(rgb, -1, 0), hdr, overwrite=True)

        plain_img = _load_fits_preview(plain, max_dim=64, stretch="linear")
        mapped_img = _load_fits_preview(mapped, max_dim=64, stretch="linear")
        # Plain: neutralized. Palette-mapped: guard path — must differ.
        assert not np.array_equal(plain_img, mapped_img)
