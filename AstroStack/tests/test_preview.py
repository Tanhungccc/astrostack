from pathlib import Path

import cv2
import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main
from astrostack.errors import StackError
from astrostack.preview import create_preview
from astrostack.preview import prepare_display_image, render_display_uint8


def test_rgb_preview_is_bounded_and_does_not_modify_fits_pixels(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "stack.fits"
    output_path = tmp_path / "preview.png"
    y, x = np.indices((96, 64), dtype=np.float32)
    rgb = np.stack(
        (
            100 + 0.5 * y + 20 * np.exp(-((x - 20) ** 2 + (y - 35) ** 2) / 8),
            150 + 0.4 * y + 30 * np.exp(-((x - 35) ** 2 + (y - 50) ** 2) / 8),
            200 + 0.3 * y + 40 * np.exp(-((x - 45) ** 2 + (y - 70) ** 2) / 8),
        )
    ).astype(np.float32)
    fits.PrimaryHDU(data=rgb).writeto(input_path)

    create_preview(input_path, output_path, max_size=64)

    rendered = cv2.imread(str(output_path), cv2.IMREAD_COLOR)
    assert rendered is not None
    assert max(rendered.shape[:2]) <= 64
    assert rendered.std() > 0
    with fits.open(input_path, memmap=False) as hdus:
        np.testing.assert_array_equal(hdus[0].data, rgb)


def test_grayscale_preview_can_be_created_through_cli(tmp_path: Path) -> None:
    input_path = tmp_path / "gray.fits"
    output_path = tmp_path / "gray-preview.png"
    y, x = np.indices((80, 48), dtype=np.float32)
    fits.PrimaryHDU(data=10 + y + np.exp(-((x - 24) ** 2 + (y - 40) ** 2) / 12)).writeto(
        input_path
    )

    assert main(
        [
            "preview",
            str(input_path),
            str(output_path),
            "--max-size",
            "64",
        ]
    ) == 0
    rendered = cv2.imread(str(output_path), cv2.IMREAD_COLOR)
    assert rendered is not None
    assert max(rendered.shape[:2]) <= 64


def test_preview_defaults_to_linear_stretch(tmp_path: Path) -> None:
    input_path = tmp_path / "stack.fits"
    default_path = tmp_path / "default.png"
    linear_path = tmp_path / "linear.png"
    y, x = np.indices((96, 64), dtype=np.float32)
    image = 100 + 0.5 * y + 20 * np.exp(-((x - 20) ** 2 + (y - 35) ** 2) / 8)
    fits.PrimaryHDU(data=image).writeto(input_path)

    create_preview(input_path, default_path, max_size=64)
    create_preview(input_path, linear_path, max_size=64, stretch="linear")

    default = cv2.imread(str(default_path), cv2.IMREAD_COLOR)
    linear = cv2.imread(str(linear_path), cv2.IMREAD_COLOR)
    assert default is not None
    assert linear is not None
    np.testing.assert_array_equal(default, linear)


def test_preview_rejects_output_overwrite_without_permission(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "stack.fits"
    output_path = tmp_path / "preview.png"
    fits.PrimaryHDU(data=np.arange(16, dtype=np.float32).reshape(4, 4)).writeto(
        input_path
    )
    output_path.write_bytes(b"existing preview")

    with pytest.raises(StackError, match="Use --overwrite"):
        create_preview(input_path, output_path)


def test_singleton_mono_planes_are_not_rendered_as_one_column() -> None:
    image = np.arange(48, dtype=np.float32).reshape(1, 6, 8)
    normalized = prepare_display_image(image)
    assert normalized.shape == (6, 8)
    rendered = render_display_uint8(normalized)
    assert rendered.shape == (6, 8)


@pytest.mark.parametrize(
    ("shape", "layout"),
    [
        ((3, 6, 8), "channels-first"),
        ((6, 8, 3), "channels-last"),
        ((1, 6, 8), "auto"),
        ((6, 8, 1), "auto"),
    ],
)
def test_preview_layouts_are_explicit_and_spatially_preserved(shape, layout) -> None:
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    from astrostack.representation import normalize_image_layout

    normalized, _ = normalize_image_layout(data, layout=layout)
    assert normalized.shape in {(6, 8), (6, 8, 3)}
