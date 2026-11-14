"""P0.3c: `--drizzle-engine auto` routes CFA to v2 and RGB to legacy."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack.cli import main

H = W = 64


def _write_cfa(path: Path, index: int) -> None:
    y, x = np.mgrid[0:H, 0:W]
    data = np.full((H, W), 1000.0, dtype=np.float32)
    data += (5000.0 + 20.0 * index) * np.exp(
        -(((x - 32.0 - 0.3 * index) ** 2 + (y - 32.0) ** 2) / (2.0 * 1.8 ** 2))
    )
    header = fits.Header()
    header["BAYERPAT"] = "GRBG"
    fits.writeto(path, data, header, overwrite=True)


def _write_rgb(path: Path, index: int) -> None:
    y, x = np.mgrid[0:H, 0:W]
    data = np.empty((3, H, W), dtype=np.float32)
    for channel, sky in enumerate((1000.0, 1100.0, 1200.0)):
        data[channel] = sky
        data[channel] += (4000.0 + 20.0 * index) * np.exp(
            -(((x - 32.0) ** 2 + (y - 32.0) ** 2) / (2.0 * 1.8 ** 2))
        )
    fits.writeto(path, data, overwrite=True)


def test_auto_cfa_routes_to_v2(tmp_path: Path) -> None:
    frames = tmp_path / "cfa"
    frames.mkdir()
    for index in range(3):
        _write_cfa(frames / f"f{index}.fit", index)
    out = tmp_path / "v2.fits"
    rc = main(
        [
            "stack",
            str(frames),
            str(out),
            "--drizzle",
            "--drizzle-engine",
            "auto",
            "--register-grbg",
            "--device",
            "cpu",
            "--overwrite",
        ]
    )
    assert rc == 0
    header = fits.getheader(out)
    assert header["DRZUNIT"] == "counts"
    assert "DRZBACK" in header


def test_auto_rgb_routes_to_legacy(tmp_path: Path) -> None:
    frames = tmp_path / "rgb"
    frames.mkdir()
    for index in range(3):
        _write_rgb(frames / f"f{index}.fit", index)
    out = tmp_path / "legacy.fits"
    rc = main(
        [
            "stack",
            str(frames),
            str(out),
            "--drizzle",
            "--drizzle-engine",
            "auto",
            "--drizzle-scale",
            "2",
            "--device",
            "cpu",
            "--overwrite",
        ]
    )
    assert rc == 0
    data = np.asarray(fits.getdata(out), dtype=np.float32)
    assert data.shape == (3, 2 * H, 2 * W)
    assert fits.getheader(out)["DRIZZLE"] is True
