from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack.cli import main
from astrostack.postprocess import process_background_and_noise


def test_postprocess_removes_linear_gradient_reduces_noise_and_preserves_stars(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(71)
    height = width = 128
    y, x = np.mgrid[:height, :width]
    xn = x / (width - 1) * 2 - 1
    yn = y / (height - 1) * 2 - 1
    source_data = np.empty((3, height, width), dtype=np.float32)
    for channel in range(3):
        plane = 100 + 8 * xn - 5 * yn
        noise = rng.normal(0, 2, (height, width)).astype(np.float32)
        stars = 50 * np.exp(-((x - 43) ** 2 + (y - 67) ** 2) / (2 * 1.5**2))
        source_data[channel] = plane + noise + stars

    source = tmp_path / "stack.fits"
    output = tmp_path / "processed.fits"
    hdu = fits.PrimaryHDU(source_data)
    hdu.header["STACKMTH"] = "WINSOR"
    hdu.writeto(source)

    process_background_and_noise(source, output, tile_mb=1, denoise=True)

    with fits.open(source, memmap=False) as source_hdus:
        with fits.open(output, memmap=False) as output_hdus:
            result = output_hdus[0].data
            left_background = np.median(result[:, :, :12], axis=(1, 2))
            right_background = np.median(result[:, :, -12:], axis=(1, 2))
            np.testing.assert_allclose(
                left_background,
                right_background,
                atol=0.5,
            )
            expected_star = source_hdus[0].data[1, 67, 43] - (
                8 * xn[67, 43] - 5 * yn[67, 43]
            )
            assert abs(float(result[1, 67, 43] - expected_star)) < 1.0
            background_noise = result[1, 10:30, 10:30]
            original_noise = source_hdus[0].data[1, 10:30, 10:30]
            assert np.std(background_noise) < np.std(original_noise)
            assert output_hdus[0].header["BGPROC"] == "PLANE"
            assert output_hdus[0].header["NOISEMTH"] == "SOFTSHRK"
            assert output_hdus[0].header["STACKMTH"] == "WINSOR"


def test_postprocess_cli_reports_background_processing(tmp_path: Path) -> None:
    source = tmp_path / "stack.fits"
    output = tmp_path / "processed.fits"
    rng = np.random.default_rng(4)
    data = 100 + rng.normal(0, 2, (3, 128, 128)).astype(np.float32)
    fits.PrimaryHDU(data).writeto(source)

    assert main(
        ["postprocess", str(source), str(output), "--tile-mb", "1", "--denoise"]
    ) == 0
    assert output.is_file()


def test_postprocess_removes_quadratic_gradient_and_preserves_extended_signal(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(91)
    height = width = 256
    y, x = np.mgrid[:height, :width]
    xn = x / (width - 1) * 2 - 1
    yn = y / (height - 1) * 2 - 1
    background = (
        100
        + 3 * xn
        - 2 * yn
        + 12 * xn**2
        + 4 * xn * yn
        + 8 * yn**2
    )
    extended_signal = 9 * np.exp(-((x - 128) ** 2 + (y - 128) ** 2) / (2 * 20**2))
    noise = rng.normal(0, 0.2, (height, width)).astype(np.float32)
    data = np.stack(
        [background + extended_signal + noise for _ in range(3)]
    ).astype(np.float32)

    source = tmp_path / "quadratic-stack.fits"
    output = tmp_path / "quadratic-processed.fits"
    fits.PrimaryHDU(data).writeto(source)

    process_background_and_noise(source, output, tile_mb=1)

    with fits.open(output, memmap=False) as hdus:
        result = hdus[0].data
        assert hdus[0].header["BGPROC"] == "QUAD"
        center = float(np.median(result[1, 123:134, 123:134]))
        background_sample = float(np.median(result[1, 32:48, 32:48]))
        assert abs(center - 109) < 1.0
        assert abs(background_sample - 100) < 1.0


def test_epf_denoise_rgb_with_protect_stars() -> None:
    """epf_denoise must broadcast 2-D protect_mask across (H, W, 3) RGB."""
    from astrostack.postprocess import epf_denoise

    rng = np.random.default_rng(17)
    y, x = np.mgrid[:64, :64]
    star = 500.0 * np.exp(-((x - 32.0) ** 2 + (y - 32.0) ** 2) / (2 * 1.4**2))
    rgb = np.stack([100.0 + star + rng.normal(0, 2.0, (64, 64)) for _ in range(3)], axis=-1).astype(np.float32)

    out = epf_denoise(rgb, sigma_color=0.1, sigma_spatial=3.0, protect_stars=True)
    assert out.shape == rgb.shape
    assert np.all(np.isfinite(out))
    assert float(out[32, 32, 1]) == float(rgb[32, 32, 1])
