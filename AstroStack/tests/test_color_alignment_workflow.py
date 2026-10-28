from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack.cfa import debayer_any_pattern
from astrostack.fits_io import detect_cfa_pattern
from astrostack.fits_stack import stack_fits
from astrostack.integration.pipeline import (
    IntegratedPipeline,
    ProcessingConfig,
    RegistrationMethod,
)
from astrostack.stacking.drizzle import drizzle


def _bayer_scene(pattern: str, size: int = 32) -> np.ndarray:
    values = {
        "R": 100.0,
        "G": 50.0,
        "B": 10.0,
    }
    positions = {
        "RGGB": {"R": (0, 0), "G": (0, 1), "B": (1, 1)},
        "GRBG": {"R": (0, 1), "G": (0, 0), "B": (1, 0)},
        "BGGR": {"R": (1, 1), "G": (0, 1), "B": (0, 0)},
        "GBRG": {"R": (1, 0), "G": (0, 0), "B": (0, 1)},
    }
    image = np.zeros((size, size), dtype=np.float32)
    for channel, (row, col) in positions[pattern].items():
        image[row::2, col::2] = values[channel]
    return image


def test_missing_cfa_metadata_is_not_guessed_from_camera_name():
    header = fits.Header()
    header["INSTRUME"] = "Generic Color Camera"
    assert detect_cfa_pattern(header) is None
    assert detect_cfa_pattern(header, override="RGGB") == "RGGB"


def test_all_supported_cfa_patterns_preserve_channel_order():
    for pattern in ("RGGB", "GRBG", "BGGR", "GBRG"):
        rgb = debayer_any_pattern(_bayer_scene(pattern), pattern)
        means = np.nanmean(rgb, axis=(0, 1))
        assert means[0] > means[1] > means[2], (pattern, means)


def test_rgb_drizzle_preserves_channels_and_upsamples():
    frames = np.zeros((2, 8, 8, 3), dtype=np.float32)
    frames[..., 0] = 100.0
    frames[..., 1] = 50.0
    frames[..., 2] = 10.0
    result = drizzle(frames, [(0.0, 0.0), (0.25, 0.5)], pixfrac=0.9, scale=2.0)
    assert result.drizzled_image.shape == (16, 16, 3)
    assert result.drizzled_image.dtype == np.float32
    assert np.nanmean(result.drizzled_image[..., 0]) > np.nanmean(
        result.drizzled_image[..., 1]
    )
    assert np.nanmean(result.drizzled_image[..., 1]) > np.nanmean(
        result.drizzled_image[..., 2]
    )


def test_auto_registration_requests_star_ransac():
    from astrostack.registration.pipeline import _select_registration_method

    assert _select_registration_method(np.zeros((32, 32), dtype=np.float32)).value == "star"


def test_float32_output_and_cfa_override(tmp_path: Path):
    source = tmp_path / "frame.fits"
    output = tmp_path / "stacked.fits"
    fits.PrimaryHDU(_bayer_scene("RGGB", 32)).writeto(source)

    pipeline = IntegratedPipeline(
        ProcessingConfig(
            registration_method=RegistrationMethod.STAR_BASED,
            cfa_pattern_override="RGGB",
            use_cuda=False,
            quality_threshold=0.0,
            export_format="none",
        )
    )
    result = pipeline.process([source], output_path=output)
    assert result.stacked_image.dtype == np.float32
    with fits.open(output) as hdul:
        assert hdul[0].data.dtype.kind == "f"
        assert hdul[0].data.dtype.itemsize == 4
        assert hdul[0].header["OUTTYPE"] == "FLOAT32"


def test_out_of_core_stack_accepts_explicit_rggb_override(tmp_path: Path):
    source = tmp_path / "rggb.fits"
    output = tmp_path / "rggb-stacked.fits"
    fits.PrimaryHDU(_bayer_scene("RGGB", 64)).writeto(source)
    stack_fits(
        [source],
        output,
        register_grbg=True,
        cfa_pattern="RGGB",
        overwrite=True,
    )
    with fits.open(output) as hdul:
        assert hdul[0].data.shape == (3, 64, 64)
        assert hdul[0].data.dtype.kind == "f"
        assert hdul[0].data.dtype.itemsize == 4
