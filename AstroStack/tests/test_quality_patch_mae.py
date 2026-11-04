"""Wave-3 wiring tests: patch-MAE block in the quality report.

Verifies that ``analyze_fits_quality`` and the ``quality`` CLI subcommand
include a ``patch_mae`` block (per-patch MAE mean / p95 / mask coverage)
computed from the patch-MAE scorer against the Gaussian reconstruction
fallback.  CPU-only.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main
from astrostack.quality import analyze_fits_quality


def _write_defaced_field(path: Path) -> None:
    rng = np.random.default_rng(17)
    y, x = np.mgrid[:128, :128]
    image = 100 + rng.normal(0, 1.0, (128, 128)).astype(np.float32)
    # A compact bright defect concentrates reconstruction error in one area.
    image[(x - 95) ** 2 + (y - 100) ** 2 <= 15**2] += 300.0
    fits.PrimaryHDU(image.astype(np.float32)).writeto(path)


def test_quality_report_includes_patch_mae_stats(tmp_path: Path) -> None:
    source = tmp_path / "defaced.fits"
    _write_defaced_field(source)

    report = analyze_fits_quality(source)

    assert isinstance(report.patch_mae, dict)
    block = report.patch_mae
    assert set(block) == {"mean", "p95", "mask_coverage", "map_shape"}
    assert block["mean"] > 0.0
    assert block["p95"] >= block["mean"]
    assert 0.0 < block["mask_coverage"] < 1.0
    assert block["map_shape"] == [8, 8]


def test_quality_cli_json_includes_patch_mae_block(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "defaced-cli.fits"
    _write_defaced_field(source)

    assert main(["quality", str(source)]) == 0

    report = json.loads(capsys.readouterr().out)
    assert "patch_mae" in report
    block = report["patch_mae"]
    assert block["mean"] >= 0.0
    assert block["p95"] >= block["mean"]
    assert 0.0 <= block["mask_coverage"] <= 1.0


def test_patch_mae_empty_map_on_tiny_image(tmp_path: Path) -> None:
    source = tmp_path / "tiny.fits"
    fits.PrimaryHDU(np.full((8, 8), 100.0, dtype=np.float32)).writeto(source)

    report = analyze_fits_quality(source)

    assert report.patch_mae["map_shape"] == [0, 0]
    assert report.patch_mae["mean"] is None
    assert report.patch_mae["mask_coverage"] == 0.0


def test_patch_mae_nan_robust(tmp_path: Path) -> None:
    rng = np.random.default_rng(29)
    image = 100 + rng.normal(0, 1.0, (64, 64)).astype(np.float32)
    image[:, 32:] = np.nan  # right half missing; left half finite
    source = tmp_path / "half-nan.fits"
    fits.PrimaryHDU(image).writeto(source)

    report = analyze_fits_quality(source)

    assert report.patch_mae is not None
    assert np.isfinite(report.patch_mae["mean"])
    assert 0.0 <= report.patch_mae["mask_coverage"] <= 1.0
