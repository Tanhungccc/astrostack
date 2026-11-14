"""Graceful no-calibration flow: `stack` WITHOUT --dark/--flat/--bias.

Hardening contract for the owner's no-calibration workflow (raw lights only,
no masters):

* the stack completes and never NaNs out,
* the output header keeps ``BIASCOR=F`` / ``DARKCOR=F`` / ``FLATCOR=F``
  (presence-based flags, fits_stack.py:3754-3756),
* cosmetic correction still runs even though calibration is a no-op —
  the hot-pixel deviation detector plus the ``warm_fraction`` warm-pixel
  path repair a 50000 ADU hot pixel pre-debayer, so the defect never
  reaches the master at full amplitude.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.fits_stack import stack_fits

SKY_ADU = 500.0
HOT_ADU = 50_000.0
HOT_SITE = (10, 10)  # GRBG: row even + col even -> a green (G1) site


def _write_grbg_frame(path: Path, data: np.ndarray) -> None:
    hdu = fits.PrimaryHDU(data=np.asarray(data, dtype=np.float32))
    hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(path)


def _synthetic_lights(
    directory: Path,
    count: int,
    size: int = 32,
    hot_pixel: bool = False,
    stars: bool = False,
    seed: int = 20261104,
) -> list[Path]:
    """Write ``count`` GRBG lights: sky + read noise (+ optional defects)."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths: list[Path] = []
    yy, xx = np.mgrid[0:size, 0:size]
    for index in range(count):
        frame = SKY_ADU + rng.normal(0.0, 8.0, size=(size, size))
        if stars:
            # Fixed star field so phase correlation locks to zero shift.
            for cy, cx in ((size // 2, size // 2), (size // 4, 3 * size // 4)):
                frame += 400.0 * np.exp(
                    -((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 1.5**2)
                )
        frame = frame.astype(np.float32)
        if hot_pixel:
            row, col = HOT_SITE
            frame[row, col] = HOT_ADU
        path = directory / f"light_{index:02d}.fit"
        _write_grbg_frame(path, frame)
        paths.append(path)
    return paths


def _stack_no_masters(paths: list[Path], output: Path, **kwargs) -> fits.Header:
    """Run stack_fits exactly as the CLI does with no --bias/--dark/--flat."""
    kwargs.setdefault("device", "cpu")
    kwargs.setdefault("overwrite", True)
    stack_fits(paths, output, bias_path=None, dark_path=None, flat_path=None, **kwargs)
    assert output.is_file()
    with fits.open(output, memmap=False) as hdus:
        return hdus[0].header.copy(), np.asarray(hdus[0].data)


def test_stack_without_masters_keeps_false_flags_and_finite_output(tmp_path: Path) -> None:
    """No masters -> F/F/F headers, finite pixels, warm path exercised."""
    lights = _synthetic_lights(tmp_path / "lights", count=6, size=32)
    output = tmp_path / "stack.fits"
    header, data = _stack_no_masters(
        lights,
        output,
        cfa_split=True,  # 32x32 mosaic: super-pixel path, no registration needed
        warm_fraction=0.3,
        combine="mean",
    )

    # Calibration flags must stay False when no master was supplied.
    assert bool(header["BIASCOR"]) is False
    assert bool(header["DARKCOR"]) is False
    assert bool(header["FLATCOR"]) is False
    assert int(header["NSTACK"]) == 6
    assert str(header["STACKMTH"]).upper() == "MEAN"
    assert float(header["COSMWARM"]) == pytest.approx(0.3)

    # cfa-split output: channels-first (3, H/2, W/2) float32, no NaN anywhere.
    assert data.shape == (3, 16, 16)
    # FITS stores big-endian floats; itemsize 4 = float32 payload.
    assert data.dtype.kind == "f" and data.dtype.itemsize == 4
    assert np.isfinite(data).all(), "no-calibration stack produced NaN pixels"
    # Sky level survives a no-op calibration (no colour cast, no signal loss).
    assert 100.0 < float(np.median(data)) < 1000.0


def test_hot_pixel_repaired_or_bounded_without_masters(tmp_path: Path) -> None:
    """A 50000 ADU hot pixel at one fixed site in EVERY frame must be
    repaired by cosmetic correction (or at least clearly bounded); it may
    never leak into the master near its raw amplitude."""
    lights = _synthetic_lights(
        tmp_path / "lights", count=6, size=32, hot_pixel=True
    )
    output = tmp_path / "stack_hot.fits"
    header, data = _stack_no_masters(
        lights,
        output,
        cfa_split=True,
        warm_fraction=0.3,
        combine="mean",
    )
    assert bool(header["BIASCOR"]) is False
    assert np.isfinite(data).all()

    row, col = HOT_SITE
    # cfa-split G plane averages the two green parities: cell (row//2, col//2)
    # mixes mosaic (10,10) with the clean (11,11) site.
    plane = data[1]
    site_value = float(plane[row // 2, col // 2])
    plane_median = float(np.median(plane))
    assert plane_median > 0
    assert site_value < 10.0 * plane_median, (
        "hot pixel leaked into the no-calibration stack: "
        f"site={site_value:.1f} vs plane median={plane_median:.1f}"
    )
    # Repaired, not merely diluted: the site sits near the sky level.
    assert site_value < SKY_ADU * 2.0


def test_register_flow_without_masters_repairs_hot_pixel(tmp_path: Path) -> None:
    """The user-facing --register-grbg flow without masters: cosmetic
    correction runs inside the tile pipeline (pre-debayer) and the debayered
    master never carries the raw hot-pixel amplitude."""
    lights = _synthetic_lights(
        tmp_path / "lights", count=6, size=64, hot_pixel=True, stars=True
    )
    output = tmp_path / "stack_reg.fits"
    header, data = _stack_no_masters(
        lights,
        output,
        register_grbg=True,  # 64x64 -> 32x32 green superpixels: legal
        registration_model="translation",
        warm_fraction=0.3,
        combine="mean",
        # Fixed hot site: virtual dither would move the sampled site.
        virtual_dither=False,
    )

    assert bool(header["BIASCOR"]) is False
    assert bool(header["DARKCOR"]) is False
    assert bool(header["FLATCOR"]) is False
    assert data.shape == (3, 64, 64)
    # Identity registration + full coverage: every output pixel is finite.
    assert np.isfinite(data).all(), "registered no-calibration stack had NaNs"

    row, col = HOT_SITE
    green = data[1]
    site_value = float(green[row, col])
    plane_median = float(np.median(green))
    assert plane_median > 0
    assert site_value < 10.0 * plane_median, (
        "hot pixel leaked through the registered no-calibration flow: "
        f"site={site_value:.1f} vs green median={plane_median:.1f}"
    )
