"""P0.3c: legacy `--drizzle-kernel` is wired end-to-end."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.fits_stack import stack_fits

H = W = 64


def _frame(index: int) -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W]
    data = np.full((H, W), 1000.0, dtype=np.float32)
    data += (5000.0 + 10.0 * index) * np.exp(
        -(((x - 32.0) ** 2 + (y - 32.0) ** 2) / (2.0 * 1.8 ** 2))
    )
    return data


def _write_set(tmp_path: Path, count: int = 3) -> list[Path]:
    paths = []
    for index in range(count):
        path = tmp_path / f"f{index}.fit"
        header = fits.Header()
        header["BAYERPAT"] = "GRBG"
        fits.writeto(path, _frame(index), header, overwrite=True)
        paths.append(path)
    return paths


@pytest.mark.parametrize(
    "kernel",
    ["square", "point", "gaussian", "lanczos2", "lanczos3", "turbo"],
)
def test_legacy_drizzle_kernel_is_wired(tmp_path: Path, kernel: str) -> None:
    paths = _write_set(tmp_path)
    out = tmp_path / f"{kernel}.fits"
    stack_fits(
        paths,
        out,
        device="cpu",
        workers=1,
        tile_mb=16,
        register_grbg=True,
        registration_model="translation",
        combine="mean",
        drizzle=True,
        drizzle_scale=1.0,
        drizzle_pixfrac=1.0,
        drizzle_kernel=kernel,
        auto_exclude=False,
        overwrite=True,
        resume=False,
    )
    data = np.asarray(fits.getdata(out), dtype=np.float32)
    header = fits.getheader(out)
    assert data.shape == (3, H, W)
    assert float(np.isfinite(data).mean()) > 0.9
    assert header["DRZKRN"] == kernel
