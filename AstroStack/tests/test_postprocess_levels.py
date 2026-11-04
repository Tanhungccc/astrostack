import numpy as np
import pytest

from astrostack.postprocess import process_background_and_noise


def _write(tmp_path, data: np.ndarray):
    from astropy.io import fits

    path = tmp_path / "in.fits"
    fits.PrimaryHDU(np.asarray(data, dtype=np.float32)).writeto(path)
    return path


def _read(path):
    from astropy.io import fits

    with fits.open(path) as hdus:
        return np.asarray(hdus[0].data, dtype=np.float32)


def test_background_removal_keeps_the_input_level(tmp_path) -> None:
    """Finding A4: the fitted constant was never subtracted."""
    height = width = 256
    y, x = np.mgrid[0:height, 0:width]
    gradient = 1000.0 + 500.0 * (x / width) + 200.0 * (y / height)
    data = np.stack([gradient] * 3)

    source = _write(tmp_path, data)
    output = tmp_path / "out.fits"
    process_background_and_noise(source, output, overwrite=True)
    result = _read(output)

    assert result.mean() == pytest.approx(data.mean(), rel=0.02)
    assert result[0].std() < 0.1 * data[0].std(), "gradient was not removed"


def test_background_removal_flattens_the_gradient(tmp_path) -> None:
    height = width = 256
    y, x = np.mgrid[0:height, 0:width]
    gradient = 1000.0 + 500.0 * (x / width)
    data = np.stack([gradient] * 3)

    source = _write(tmp_path, data)
    output = tmp_path / "out.fits"
    process_background_and_noise(source, output, overwrite=True)
    result = _read(output)

    left = result[0, 20:60, 10:60].mean()
    right = result[0, 20:60, 200:250].mean()
    assert abs(left - right) < 5.0


def test_noise_estimate_is_not_biased_low(tmp_path) -> None:
    """The reported sigma must match the injected noise within 5 %."""
    from astropy.io import fits
    from astrostack.postprocess import _fit_background_surface

    height = width = 256
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:height, 0:width]
    gradient = 1000.0 + 400.0 * (x / width) + 200.0 * (y / height)
    data = np.stack([gradient + rng.normal(0.0, 5.0, (height, width))] * 3)

    path = tmp_path / "noise.fits"
    fits.PrimaryHDU(data.astype(np.float32)).writeto(path)

    with fits.open(path, memmap=True) as hdus:
        _, sigma = _fit_background_surface(hdus[0], 0, (height, width))

    assert sigma == pytest.approx(5.0, rel=0.05)
