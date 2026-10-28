import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from astrostack.cli import main
from astrostack.errors import StackError
from astrostack.quality import analyze_fits_quality


def _write_star_field(path: Path, *, with_wcs: bool = True) -> None:
    rng = np.random.default_rng(24)
    height = width = 160
    y, x = np.mgrid[:height, :width]
    image = 100 + rng.normal(0, 0.5, (height, width))
    for center_x, center_y, amplitude in (
        (35, 38, 40),
        (110, 42, 35),
        (62, 112, 50),
    ):
        image += amplitude * np.exp(
            -((x - center_x) ** 2 + (y - center_y) ** 2) / (2 * 1.8**2)
        )
    hdu = fits.PrimaryHDU(image.astype(np.float32))
    if with_wcs:
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [83.8221, -5.3911]
        wcs.wcs.crpix = [(width + 1) / 2, (height + 1) / 2]
        wcs.wcs.cdelt = [-0.0003, 0.0003]
        hdu.header.update(wcs.to_header())
    hdu.writeto(path)


def test_quality_analysis_measures_stars_noise_and_existing_wcs(
    tmp_path: Path,
) -> None:
    source = tmp_path / "star-field.fits"
    _write_star_field(source)

    report = analyze_fits_quality(source)

    assert report.image_shape == (160, 160)
    assert report.sampled_patch_count == 1
    assert report.sampled_finite_fraction == 1
    assert report.background_median == pytest.approx(100, abs=1)
    assert report.noise_sigma == pytest.approx(0.5, rel=0.5)
    assert report.detected_sources == 3
    assert report.median_fwhm_px == pytest.approx(4.2, abs=0.8)
    assert report.median_ellipticity is not None
    assert report.center_ra_deg == pytest.approx(83.8221, abs=0.001)
    assert report.center_dec_deg == pytest.approx(-5.3911, abs=0.001)


def test_quality_analysis_samples_large_images_in_bounded_patches(
    tmp_path: Path,
) -> None:
    source = tmp_path / "large-sampled.fits"
    data = np.full((1024, 1200), 12, dtype=np.float32)
    fits.PrimaryHDU(data).writeto(source)

    report = analyze_fits_quality(source)

    assert report.image_shape == (1024, 1200)
    assert report.sampled_patch_count == 9
    assert report.sampled_finite_fraction == 1
    assert report.detected_sources == 0
    assert report.median_fwhm_px is None
    assert report.center_ra_deg is None


def test_quality_finite_fraction_includes_all_invalid_sampled_patches(
    tmp_path: Path,
) -> None:
    source = tmp_path / "partially-invalid.fits"
    data = np.full((1024, 1024), np.nan, dtype=np.float32)
    data[:256, :256] = 12
    fits.PrimaryHDU(data).writeto(source)

    report = analyze_fits_quality(source)

    assert report.sampled_patch_count == 9
    assert report.sampled_finite_fraction == pytest.approx(1 / 9)


def test_quality_analysis_rejects_unsupported_image_shapes(tmp_path: Path) -> None:
    source = tmp_path / "cube.fits"
    fits.PrimaryHDU(np.zeros((2, 8, 8, 8), dtype=np.float32)).writeto(source)

    with pytest.raises(StackError, match="2D monochrome or 3-plane RGB"):
        analyze_fits_quality(source)


def test_quality_analysis_keeps_sample_size_bounded(tmp_path: Path) -> None:
    source = tmp_path / "star-field.fits"
    _write_star_field(source, with_wcs=False)

    with pytest.raises(StackError, match="between 24 and 1024"):
        analyze_fits_quality(source, sample_size=1025)


def test_quality_cli_outputs_json_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "star-field.fits"
    _write_star_field(source, with_wcs=False)

    assert main(["quality", str(source)]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["detected_sources"] == 3
    assert report["center_ra_deg"] is None
    assert report["center_dec_deg"] is None
