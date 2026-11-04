"""Star-recovery tests: suppressed-star frames must not lose their stars.

Scenario (mirrors the measured Seestar behaviour): a star pixel is bright in
only ~12% of frames; a mean/sigma stack erases it; the recovery pass blends
the max-projection excess back in.  A single-frame hot pixel must NOT be
blended (despike).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.star_recovery import recover_suppressed_stars


def _mosaic(value_r, value_g, value_b, star_val=0.0, hot=False):
    """GRBG mosaic (32x32) with one red-site star at (8, 9)."""
    m = np.full((32, 32), float(value_g), dtype=np.float32)
    m[0::2, 1::2] = value_r  # R sites
    m[1::2, 0::2] = value_b  # B sites
    m[8, 9] = star_val       # R site
    if hot:
        m[20, 4] = 50000.0   # single-frame hot pixel (R site)
    return m


def _grbg_fits(path: Path, mosaic: np.ndarray) -> None:
    hdu = fits.PrimaryHDU(data=mosaic)
    hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(path)


def test_recovery_restores_suppressed_star(tmp_path):
    rng = np.random.default_rng(7)
    n_suppressed, n_intact = 35, 5
    paths = []
    for i in range(n_suppressed + n_intact):
        if i < n_suppressed:
            # suppressed frame: star eaten, only noise remains
            m = _mosaic(1200, 1200, 1200) + rng.normal(0, 5, (32, 32)).astype(np.float32)
        else:
            # intact frame: star at 4000 ADU
            m = _mosaic(1200, 1200, 1200, star_val=4000.0) + rng.normal(0, 5, (32, 32)).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m.astype(np.float32))
        paths.append(p)

    # mean stack = the "erased" master the way sigma-clip leaves it,
    # converted to the same (3,H/2,W/2) plane layout as the recovery input
    from astrostack.cfa import split_cfa_planes

    cube = np.stack([fits.getdata(p).astype(np.float32) for p in paths])
    mean_mosaic = cube.mean(axis=0)
    planes = split_cfa_planes(mean_mosaic, "GRBG")
    mean = np.stack([planes["R"], planes["G"], planes["B"]], axis=0)
    mean_path = tmp_path / "master.fits"
    fits.PrimaryHDU(data=mean).writeto(mean_path)

    # star flux before: near background
    py, px = 4, 4  # plane coords of mosaic (8, 9)
    before = float(mean[0, py, px])
    assert before < 1400, f"precondition: mean stack should be star-less, got {before}"

    stats = recover_suppressed_stars(mean_path, paths, cfa_pattern="GRBG", workers=4)
    after = fits.getdata(mean_path).astype(np.float32)

    recovered = float(after[0, py, px])
    assert recovered > 3000, f"star not recovered: {recovered:.0f}"
    # background pixels untouched (outside mask)
    assert abs(float(after[0, 2, 2]) - float(mean[0, 2, 2])) < 1e-3
    assert stats["sources"] > 0
    hdr = fits.getheader(mean_path)
    assert hdr["STARREC"] is True
    assert hdr["STARNSRC"] == stats["sources"]


def test_despike_single_hot_pixel_not_blended(tmp_path):
    rng = np.random.default_rng(11)
    paths = []
    for i in range(12):
        m = _mosaic(1200, 1200, 1200)
        if i == 0:
            m = m + 0  # hot pixel only in frame 0
            m[20, 4] = 50000.0
        m = m + rng.normal(0, 5, (32, 32)).astype(np.float32)
        p = tmp_path / f"f{i}.fit"
        _grbg_fits(p, m.astype(np.float32))
        paths.append(p)

    from astrostack.cfa import split_cfa_planes

    cube = np.stack([fits.getdata(p).astype(np.float32) for p in paths])
    planes = split_cfa_planes(cube.mean(axis=0), "GRBG")
    mean = np.stack([planes["R"], planes["G"], planes["B"]], axis=0)
    mean_path = tmp_path / "master.fits"
    fits.PrimaryHDU(data=mean).writeto(mean_path)

    recover_suppressed_stars(mean_path, paths, cfa_pattern="GRBG", workers=2)
    after = fits.getdata(mean_path).astype(np.float32)
    py, px = 10, 2  # plane coords of mosaic (20, 4)
    hot_after = float(after[0, py, px])
    # a one-frame spike must be despiked: recovery must not lift it far
    assert hot_after < 1200 + 100, f"hot pixel was blended in: {hot_after:.0f}"


def test_cli_stack_with_star_recovery(tmp_path, capsys):
    """End-to-end: stack --cfa-split --star-recovery blends suppressed stars
    and stamps STARREC."""
    from astrostack.cli import main

    rng = np.random.default_rng(3)
    indir = tmp_path / "in"
    indir.mkdir()
    paths = []
    for i in range(12):
        if i < 9:
            m = _mosaic(1200, 1200, 1200)
        else:
            m = _mosaic(1200, 1200, 1200, star_val=4000.0)
        m = (m + rng.normal(0, 5, (32, 32))).astype(np.float32)
        p = indir / f"f{i}.fit"
        _grbg_fits(p, m)
        paths.append(p)

    out = tmp_path / "stack.fits"
    rc = main([
        "stack", str(indir), str(out),
        "--cfa-split", "--star-recovery", "--device", "cpu", "--overwrite",
    ])
    assert rc == 0
    hdr = fits.getheader(out)
    assert hdr.get("STARREC") is True
    data = fits.getdata(out).astype(np.float32)
    # star site (mosaic 8,9 -> plane 4,4 in R plane) must be lifted above bg
    assert float(data[0, 4, 4]) > float(np.median(data[0])) + 500
