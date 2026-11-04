"""Tests for the self-contained algorithmic star removal (star_removal.py)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main as cli_main
from astrostack.star_removal import remove_stars


def _make_scene(height: int = 128, width: int = 128, stars: bool = True):
    """Smooth nebula-ish gradient with optionally 3 Gaussian stars on top.

    Returns ``(image, nebula, centers)`` as float32 / float64 / list of
    ``(y, x)`` tuples.  The nebula is deliberately low-frequency so the
    local background under each star is nearly flat.
    """
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    nebula = (
        100.0
        + 8.0 * np.sin(0.02 * x) * np.cos(0.015 * y)
        + 10.0 * np.exp(-(((x - 60.0) ** 2 + (y - 50.0) ** 2) / 3000.0))
    )
    image = nebula.astype(np.float32)
    centers: list[tuple[int, int]] = []
    if stars:
        centers = [(34, 40), (70, 90), (95, 30)]
        sigmas = [1.8, 2.2, 1.5]
        amps = [60.0, 45.0, 35.0]
        for (yc, xc), sigma, amp in zip(centers, sigmas, amps):
            image += (
                amp
                * np.exp(-(((x - xc) ** 2 + (y - yc) ** 2) / (2.0 * sigma ** 2)))
            ).astype(np.float32)
    return image, nebula, centers


def _outside_star_mask(shape, centers, radius: float = 5.0):
    height, width = shape
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    mask = np.zeros((height, width), dtype=bool)
    for yc, xc in centers:
        mask |= ((y - yc) ** 2 + (x - xc) ** 2) <= radius ** 2
    return ~mask


def _assert_stars_removed(image, out, nebula, centers, tolerance: float = 0.05):
    for yc, xc in centers:
        win_y = slice(yc - 3, yc + 4)
        win_x = slice(xc - 3, xc + 4)
        bg0 = float(nebula[yc, xc])
        before_star = float(image[win_y, win_x].max()) - bg0
        after_star = float(out[win_y, win_x].max()) - bg0
        assert before_star > 0.0
        assert after_star < tolerance * before_star, (
            f"star at ({yc}, {xc}) peak flux not removed: "
            f"{after_star:.4g} vs {before_star:.4g}"
        )


def test_rgb_stars_removed_psf_subtraction():
    mono, nebula, centers = _make_scene()
    scales = [1.0, 1.05, 0.97]
    rgb = np.repeat(mono[None, :, :], 3, axis=0).copy()
    for channel, scale in enumerate(scales):
        rgb[channel] = (rgb[channel].astype(np.float64) * scale).astype(
            np.float32
        )
    nebula_rgb = np.stack([nebula * scale for scale in scales])

    out, star_map = remove_stars(rgb, return_star_map=True)

    assert out.shape == rgb.shape
    assert out.dtype == np.float32
    assert star_map.shape == rgb.shape
    assert star_map.dtype == np.float32
    # output non-negative
    assert (out >= 0.0).all()
    # star centroids' peak flux (above local background) drops > 95%
    for channel in range(3):
        _assert_stars_removed(
            rgb[channel], out[channel], nebula_rgb[channel], centers
        )
    # star map has ones exactly at the star locations
    for yc, xc in centers:
        assert star_map[0, yc, xc] == 1.0
        assert star_map[1, yc, xc] == 1.0
        assert star_map[2, yc, xc] == 1.0
    # nebula/background structure preserved outside the star patches
    outside = _outside_star_mask(mono.shape, centers)
    corr = float(
        np.corrcoef(mono[outside], out[0][outside])[0, 1]
    )
    assert corr > 0.99, f"nebula correlation {corr:.4f}"


def test_mono_stars_removed():
    mono, nebula, centers = _make_scene()
    out, star_map = remove_stars(mono, return_star_map=True)

    assert out.shape == mono.shape
    assert out.dtype == np.float32
    assert (out >= 0.0).all()
    _assert_stars_removed(mono, out, nebula, centers)
    for yc, xc in centers:
        assert star_map[yc, xc] == 1.0
    outside = _outside_star_mask(mono.shape, centers)
    corr = float(np.corrcoef(mono[outside], out[outside])[0, 1])
    assert corr > 0.99, f"nebula correlation {corr:.4f}"


def test_remove_stars_does_not_modify_input():
    mono, _nebula, centers = _make_scene()
    snapshot = mono.copy()
    remove_stars(mono, return_star_map=True)
    assert np.array_equal(mono, snapshot)


def test_empty_starless_field_is_bit_identical_noop():
    mono, _nebula, _centers = _make_scene(stars=False)

    out = remove_stars(mono)
    assert np.array_equal(out, mono)
    out2, star_map = remove_stars(mono, return_star_map=True)
    assert np.array_equal(out2, mono)
    assert star_map.shape == mono.shape
    assert not star_map.any()

    rgb = np.repeat(mono[None, :, :], 3, axis=0)
    out3, star_map3 = remove_stars(rgb, return_star_map=True)
    assert np.array_equal(out3, rgb)
    assert not star_map3.any()


def test_all_nan_input_never_raises():
    mono = np.full((64, 64), np.nan, dtype=np.float32)
    out = remove_stars(mono)
    assert np.isnan(out).all()
    out2, star_map = remove_stars(mono, return_star_map=True)
    assert np.isnan(out2).all()
    assert not star_map.any()

    rgb = np.full((3, 64, 64), np.nan, dtype=np.float32)
    out3 = remove_stars(rgb)
    assert np.isnan(out3).all()
    out4, star_map4 = remove_stars(rgb, return_star_map=True)
    assert np.isnan(out4).all()
    assert not star_map4.any()


def test_rgb_stars_removed_gaussian_model():
    mono, nebula, centers = _make_scene()
    rgb = np.repeat(mono[None, :, :], 3, axis=0).copy()
    out, star_map = remove_stars(
        rgb, psf_model="gaussian", return_star_map=True
    )
    assert (out >= 0.0).all()
    _assert_stars_removed(rgb[0], out[0], nebula, centers)
    for yc, xc in centers:
        assert star_map[0, yc, xc] == 1.0


def _write_synthetic_fits(path, rgb):
    fits.PrimaryHDU(data=rgb).writeto(path)


def test_cli_postprocess_star_removal_smoke(tmp_path):
    mono, _nebula, _centers = _make_scene(height=128, width=128)
    rgb = np.repeat(mono[None, :, :], 3, axis=0).copy()
    src = tmp_path / "in.fits"
    _write_synthetic_fits(src, rgb)

    # mode stars-map: STARREM=1 header + sidecar star map
    out = tmp_path / "out.fits"
    rc = cli_main(
        ["postprocess", str(src), str(out), "--overwrite",
         "--star-removal", "stars-map"]
    )
    assert rc == 0
    assert out.exists()
    with fits.open(out) as hdul:
        assert hdul[0].data.shape == rgb.shape
        assert str(hdul[0].header.get("STARREM")) == "1"
    sidecar = tmp_path / "out_stars.fits"
    assert sidecar.exists()
    with fits.open(sidecar) as hdul:
        assert hdul[0].data.shape == rgb.shape
        # FITS scalars come back big-endian; check values, not byte order.
        assert (
            (hdul[0].data == 0.0) | (hdul[0].data == 1.0)
        ).all()

    # mode stars: STARREM=1, no sidecar
    out2 = tmp_path / "out2.fits"
    rc = cli_main(
        ["postprocess", str(src), str(out2), "--overwrite",
         "--star-removal", "stars"]
    )
    assert rc == 0
    with fits.open(out2) as hdul:
        assert str(hdul[0].header.get("STARREM")) == "1"
    assert not (tmp_path / "out2_stars.fits").exists()

    # default (off): no STARREM card at all
    out3 = tmp_path / "out3.fits"
    rc = cli_main(
        ["postprocess", str(src), str(out3), "--overwrite"]
    )
    assert rc == 0
    with fits.open(out3) as hdul:
        assert "STARREM" not in hdul[0].header


def test_cli_stack_star_removal_smoke(tmp_path):
    """--star-removal on the stack subcommand (mono stack output)."""
    mono, _nebula, _centers = _make_scene(height=64, width=64)
    frame_dir = tmp_path / "frames"
    frame_dir.mkdir()
    for i in range(3):
        _write_synthetic_fits(frame_dir / f"f{i}.fits", mono)

    out = tmp_path / "stack.fits"
    rc = cli_main(
        ["stack", str(frame_dir), str(out), "--overwrite",
         "--star-removal", "stars-map"]
    )
    assert rc == 0
    assert out.exists()
    with fits.open(out) as hdul:
        assert str(hdul[0].header.get("STARREM")) == "1"
        assert hdul[0].data.ndim == 2
    sidecar = tmp_path / "stack_stars.fits"
    assert sidecar.exists()
    with fits.open(sidecar) as hdul:
        assert hdul[0].data.ndim == 2
        assert (hdul[0].data >= 0.0).all()
