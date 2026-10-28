from pathlib import Path
import numpy as np
import pytest
from astropy.io import fits

from astrostack.calibration_library import (
    CalibrationLibrary,
    FrameMetadata,
    inspect_frame_metadata,
)


def _make_dummy_fits(path: Path, header_dict: dict) -> None:
    data = np.zeros((100, 100), dtype=np.uint16)
    hdu = fits.PrimaryHDU(data=data)
    for k, v in header_dict.items():
        hdu.header[k] = v
    hdu.writeto(path)


def test_inspect_and_match_calibration(tmp_path: Path):
    dark_path = tmp_path / "master_dark_10s.fits"
    _make_dummy_fits(
        dark_path,
        {
            "CALTYPE": "DARK",
            "EXPTIME": 10.0,
            "BAYERPAT": "GRBG",
            "CCD-TEMP": -10.0,
            "GAIN": 100,
        },
    )

    flat_path = tmp_path / "master_flat_lp.fits"
    _make_dummy_fits(
        flat_path,
        {
            "CALTYPE": "FLAT",
            "FILTER": "LP",
            "BAYERPAT": "GRBG",
        },
    )

    light_path = tmp_path / "light_001.fits"
    _make_dummy_fits(
        light_path,
        {
            "EXPTIME": 10.0,
            "BAYERPAT": "GRBG",
            "CCD-TEMP": -9.5,
            "FILTER": "LP",
            "GAIN": 100,
        },
    )

    lib = CalibrationLibrary(tmp_path)
    assert len(lib.masters) == 2

    light_meta = inspect_frame_metadata(light_path)
    matched_dark = lib.find_best_dark(light_meta)
    matched_flat = lib.find_best_flat(light_meta)

    assert matched_dark == dark_path
    assert matched_flat == flat_path
