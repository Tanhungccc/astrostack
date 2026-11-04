import numpy as np
import pytest

from astrostack.cfa import estimate_translation, grbg_green_superpixels


def _star_scene(height: int, width: int, dx: float, dy: float = 0.0) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.full((height, width), 100.0, dtype=np.float32)
    for sx, sy, amplitude in ((25.0, 20.0, 1200.0), (70.0, 35.0, 1800.0), (100.0, 75.0, 900.0)):
        image += amplitude * np.exp(
            -(((x - dx - sx) ** 2 + (y - dy - sy) ** 2) / (2 * 1.6**2))
        )
    return image


@pytest.mark.parametrize("shift", [1.0, 2.0, 3.5, 5.0, 8.0])
def test_estimate_translation_returns_sensor_pixel_shift(shift: float) -> None:
    """estimate_translation must report the shift in sensor pixels (finding A2)."""
    reference = _star_scene(96, 128, 0.0)
    moving = _star_scene(96, 128, shift)

    estimate = estimate_translation(reference, moving)

    assert estimate.dx == pytest.approx(shift, abs=0.25)
    assert abs(estimate.dy) < 0.25


def test_estimate_translation_handles_negative_shift() -> None:
    reference = _star_scene(96, 128, 0.0)
    moving = _star_scene(96, 128, -3.0, 2.0)

    estimate = estimate_translation(reference, moving)

    assert estimate.dx == pytest.approx(-3.0, abs=0.25)
    assert estimate.dy == pytest.approx(2.0, abs=0.25)


def test_estimate_translation_on_green_superpixels_is_in_superpixel_units() -> None:
    """A half-size (superpixel) input reports the shift in its own pixels."""
    reference = _star_scene(96, 128, 0.0)
    moving = _star_scene(96, 128, 2.0)

    def mosaic(image: np.ndarray) -> np.ndarray:
        result = np.zeros_like(image)
        result[0::2, 0::2] = image[0::2, 0::2]
        result[1::2, 1::2] = image[1::2, 1::2]
        return result

    reference_green = grbg_green_superpixels(mosaic(reference))
    moving_green = grbg_green_superpixels(mosaic(moving))

    estimate = estimate_translation(reference_green, moving_green)

    # 2 sensor pixels == 1 superpixel.
    assert estimate.dx == pytest.approx(1.0, abs=0.15)
