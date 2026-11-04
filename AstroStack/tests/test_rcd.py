import numpy as np
import pytest

from astrostack.rcd import debayer_grbg_rcd
from astrostack.cfa import debayer_grbg_bilinear


def _analytic_mosaic(height: int = 64, width: int = 64):
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    red = 100.0 + 30.0 * np.sin(x / 7.0)
    green = 100.0 + 30.0 * np.cos(y / 9.0)
    blue = 100.0 + 20.0 * np.sin((x + y) / 11.0)
    mosaic = np.empty((height, width), dtype=np.float32)
    mosaic[0::2, 0::2] = green[0::2, 0::2]
    mosaic[1::2, 1::2] = green[1::2, 1::2]
    mosaic[0::2, 1::2] = red[0::2, 1::2]
    mosaic[1::2, 0::2] = blue[1::2, 0::2]
    truth = np.stack([red, green, blue], axis=-1)
    return mosaic, truth


def _mean_error(result: np.ndarray, truth: np.ndarray, margin: int = 4) -> float:
    return float(
        np.abs(result[margin:-margin, margin:-margin] - truth[margin:-margin, margin:-margin]).mean()
    )


def test_rcd_is_at_least_as_accurate_as_bilinear() -> None:
    """Finding A9: the shipped 'RCD' path was 3.5x worse than bilinear."""
    mosaic, truth = _analytic_mosaic()

    bilinear_error = _mean_error(debayer_grbg_bilinear(mosaic.copy()), truth)
    rcd_error = _mean_error(debayer_grbg_rcd(mosaic.copy()), truth)

    assert rcd_error <= bilinear_error * 1.2, (
        f"RCD error {rcd_error:.4f} exceeds bilinear {bilinear_error:.4f}"
    )


def test_rcd_preserves_measured_sites() -> None:
    mosaic, truth = _analytic_mosaic()

    result = debayer_grbg_rcd(mosaic.copy())

    np.testing.assert_allclose(result[4:-4, 4:-4, 1], truth[4:-4, 4:-4, 1], atol=1e-5)


def test_rcd_rejects_odd_shapes() -> None:
    from astrostack.errors import StackError

    with pytest.raises(StackError):
        debayer_grbg_rcd(np.zeros((7, 8), dtype=np.float32))
