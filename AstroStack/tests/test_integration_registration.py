from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack.integration.pipeline import (
    IntegratedPipeline,
    ProcessingConfig,
    RegistrationMethod,
    StackingMethod,
)


def _write_star_frame(path: Path, dx: int = 0, dy: int = 0) -> None:
    y, x = np.indices((96, 96), dtype=np.float32)
    image = np.full((96, 96), 100.0, dtype=np.float32)
    for cx, cy, amplitude in ((24, 28, 500), (60, 42, 300), (75, 76, 220)):
        image += amplitude * np.exp(
            -(((x - (cx + dx)) ** 2 + (y - (cy + dy)) ** 2) / 5.0)
        )
    fits.PrimaryHDU(image).writeto(path)


def test_auto_registration_accepts_star_registration_result(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.fits"
    second = tmp_path / "second.fits"
    output = tmp_path / "stack.fits"
    _write_star_frame(first)
    _write_star_frame(second, dx=2, dy=-1)

    result = IntegratedPipeline(
        ProcessingConfig(
            registration_method=RegistrationMethod.AUTO,
            stacking_method=StackingMethod.AVERAGE,
            use_cuda=False,
            export_format="none",
        )
    ).process([first, second], output_path=output)

    assert result.processed_count == 2
    assert result.rejected_count == 0
    # Canvas clipping: the shifted frame's warp leaves a 2 px no-data
    # border, so the stack is cropped to the common overlap (94, 94).
    assert result.stacked_image.shape == (94, 94)
    header = fits.getheader(output)
    assert "CLIPX" in header and header["CLIPW"] == 94
    assert output.exists()
