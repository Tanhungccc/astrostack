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
    # Canvas clipping: the shifted frame's warp (dx=2, dy=-1) leaves a 2 px
    # horizontal and 1 px vertical no-data border -> exact overlap (95, 94).
    assert result.stacked_image.shape == (95, 94)
    header = fits.getheader(output)
    assert "CLIPX" in header and header["CLIPW"] == 94
    assert output.exists()


def test_integrated_pipeline_dft_not_silently_rewritten(tmp_path: Path) -> None:
    """V1 regression lock (card 41): DFT config reaches the PC rung.

    Historically ``_ensure_supported_registration`` silently rewrote
    DFT -> STAR_BASED (mutating the config) and ``_estimate_shift``
    hardcoded ``method="star"``.  Now the configured method reaches the
    registration backend: DFT selects the phase-correlation last-resort
    rung of the ladder.  The 3-star frames below are beneath the star
    rung's inlier floor, so a rewrite would fail registration and drop
    the frame — the processed count is the behavioral lock.
    """
    first = tmp_path / "first.fits"
    second = tmp_path / "second.fits"
    output = tmp_path / "stack.fits"
    _write_star_frame(first)
    _write_star_frame(second, dx=2, dy=-1)

    config = ProcessingConfig(
        registration_method=RegistrationMethod.DFT,
        stacking_method=StackingMethod.AVERAGE,
        use_cuda=False,
        export_format="none",
    )
    pipeline = IntegratedPipeline(config)
    result = pipeline.process([first, second], output_path=output)

    assert result.processed_count == 2
    assert result.rejected_count == 0
    # The silent rewrite used to MUTATE the config; it must stay DFT.
    assert config.registration_method == RegistrationMethod.DFT
    reasons = list(pipeline._fallback_reasons)
    assert all("DFT method is not implemented" not in r for r in reasons)
    # The PC rung logged its loud last-resort telemetry.
    assert any("phase correlation" in r for r in reasons)
    assert output.exists()
