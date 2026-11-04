"""Wave-3 wiring tests: artifact masking and denoise modes for postprocess.

Covers the CLI flags ``--ghost-mask``, ``--transient-mask`` and
``--denoise-mode {nlm,epf,wavelet}`` wired in postprocess.py.  Synthetic
frames carry a bright ray-traced ghost, injected cosmic-ray pixels and a
trail; tests assert the artifact masks are detected, filled with a robust
local background, and that the input FITS is never modified.  CPU-only.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main
from astrostack.postprocess import process_background_and_noise

_BACKGROUND = 100.0


def _write_rgb(path: Path, data: np.ndarray, extra: dict | None = None) -> None:
    hdu = fits.PrimaryHDU(data)
    if extra:
        hdu.header.update(extra)
    hdu.writeto(path)


def _luminance(data: np.ndarray) -> np.ndarray:
    if data.ndim == 3:
        return (
            0.2126 * data[0] + 0.7152 * data[1] + 0.0722 * data[2]
        ).astype(np.float32)
    return np.asarray(data, dtype=np.float32)


def test_ghost_mask_cli_fallback_fills_ghost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = np.random.default_rng(11)
    height = width = 256
    y, x = np.mgrid[:height, :width]
    data = np.stack(
        [_BACKGROUND + rng.normal(0, 1.5, (height, width)) for _ in range(3)]
    ).astype(np.float32)
    disk = (x - 128) ** 2 + (y - 128) ** 2 <= 12**2
    data[:, disk] += 900.0
    source = tmp_path / "ghost-stack.fits"
    output = tmp_path / "ghost-processed.fits"
    _write_rgb(source, data, {"STACKMTH": "WINSOR"})
    original = data.copy()

    assert main(["postprocess", str(source), str(output),
                 "--tile-mb", "1", "--ghost-mask"]) == 0

    # Model weights are never present in CI: the analytic ray-trace fallback
    # must run and print a notice instead of crashing.
    stderr = capsys.readouterr().err
    assert "notice" in stderr
    assert "RAYTRACE" in stderr

    lum = _luminance(data)
    from astrostack.artifacts.deepghost import ray_tracing_mask
    from astrostack.postprocess import _grow_ghost_mask

    ray_mask = _grow_ghost_mask(ray_tracing_mask(lum).astype(bool), lum)
    assert ray_mask[disk].sum() / disk.sum() > 0.5  # ghost covered

    with fits.open(output, memmap=False) as hdus:
        result = hdus[0].data
        assert hdus[0].header["GHSTMASK"] == "RAYTRACE"
        assert hdus[0].header["TRNSMASK"] == "NONE"
        assert hdus[0].header["STACKMTH"] == "WINSOR"
        assert np.all(np.isfinite(result))
        # The ghost core was ~1000 pre-processing; after masking+fill it must
        # be back within a few tens of the local background.
        assert abs(float(result[1, 128, 128]) - _BACKGROUND) < 100.0

    # The source FITS must be bit-for-bit untouched.
    with fits.open(source, memmap=False) as hdus:
        np.testing.assert_array_equal(hdus[0].data, original)

    telemetry = tmp_path / ".astrostack-telemetry.jsonl"
    assert telemetry.is_file()
    lines = telemetry.read_text(encoding="utf-8").strip().splitlines()
    assert any('"ghost_mask"' in line and '"method": "RAYTRACE"' in line
               for line in lines)


def test_transient_mask_cli_masks_cosmic_and_trail(tmp_path: Path) -> None:
    rng = np.random.default_rng(23)
    height = width = 256
    data = np.stack(
        [_BACKGROUND + rng.normal(0, 2.0, (height, width)) for _ in range(3)]
    ).astype(np.float32)
    cosmic = [(60, 70), (140, 50), (200, 190)]
    for cy, cx in cosmic:
        data[:, cy, cx] += 1500.0
    # Single-pixel-thick high-contrast trail (must survive the 99.7-pct
    # threshold — it occupies well under 0.3% of the frame).
    cv2.line(data[0], (40, 50), (200, 120), _BACKGROUND + 1000.0, 1)
    cv2.line(data[1], (40, 50), (200, 120), _BACKGROUND + 1000.0, 1)
    cv2.line(data[2], (40, 50), (200, 120), _BACKGROUND + 1000.0, 1)
    source = tmp_path / "transient-stack.fits"
    output = tmp_path / "transient-processed.fits"
    _write_rgb(source, data)
    original = data.copy()

    assert main(["postprocess", str(source), str(output),
                 "--tile-mb", "1", "--transient-mask"]) == 0

    with fits.open(output, memmap=False) as hdus:
        result = hdus[0].data
        assert hdus[0].header["TRNSMASK"] == "YES"
        assert hdus[0].header["GHSTMASK"] == "NONE"
        assert np.all(np.isfinite(result))
        for cy, cx in cosmic:
            assert abs(float(result[1, cy, cx]) - _BACKGROUND) < 80.0
        # A point along the trail, filled back to background.
        assert abs(float(result[1, 85, 120]) - _BACKGROUND) < 100.0

    # The detector must actually see the trail (proves the wiring path).
    from astrostack.artifacts.transient import detect_transient_artifacts

    union, _ = detect_transient_artifacts(_luminance(original))
    assert union[85, 120]

    with fits.open(source, memmap=False) as hdus:
        np.testing.assert_array_equal(hdus[0].data, original)

    telemetry = tmp_path / ".astrostack-telemetry.jsonl"
    assert telemetry.is_file()
    lines = telemetry.read_text(encoding="utf-8").strip().splitlines()
    assert any('"cosmic_ray_candidates": 3' in line for line in lines)
    assert any('"trail_candidates"' in line and '"trail_candidates": 0"' not in line
               for line in lines)


def test_denoise_wavelet_mode_reduces_noise(tmp_path: Path) -> None:
    rng = np.random.default_rng(31)
    height = width = 128
    data = np.stack(
        [_BACKGROUND + rng.normal(0, 4.0, (height, width)) for _ in range(3)]
    ).astype(np.float32)
    source = tmp_path / "noisy-stack.fits"
    output = tmp_path / "noisy-wavelet.fits"
    _write_rgb(source, data)

    assert main(["postprocess", str(source), str(output),
                 "--tile-mb", "1", "--denoise", "--denoise-mode", "wavelet"]) == 0

    with fits.open(output, memmap=False) as hdus:
        result = hdus[0].data
        assert hdus[0].header["NOISEMTH"] == "WAVELET"
        assert np.all(np.isfinite(result))
        region_out = result[1, 32:64, 32:64]
        region_in = data[1, 32:64, 32:64]
        assert np.std(region_out) < np.std(region_in) / 2.0


def test_denoise_nlm_mode_sets_header_and_stays_finite(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    height = width = 128
    data = np.stack(
        [_BACKGROUND + rng.normal(0, 2.0, (height, width)) for _ in range(3)]
    ).astype(np.float32)
    source = tmp_path / "noisy-stack-nlm.fits"
    output = tmp_path / "noisy-nlm.fits"
    _write_rgb(source, data)

    process_background_and_noise(
        source, output, tile_mb=1, denoise=True, denoise_mode="nlm"
    )

    with fits.open(output, memmap=False) as hdus:
        assert hdus[0].header["NOISEMTH"] == "NLM"
        assert np.all(np.isfinite(hdus[0].data))


def test_denoise_mode_requires_denoise_flag(tmp_path: Path) -> None:
    source = tmp_path / "plain.fits"
    output = tmp_path / "plain-out.fits"
    data = np.full((3, 64, 64), _BACKGROUND, dtype=np.float32)
    _write_rgb(source, data)

    assert main(["postprocess", str(source), str(output),
                 "--denoise-mode", "wavelet"]) == 2
    assert not output.exists()


def test_artifact_masking_runs_with_both_flags_and_tiled_path(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(41)
    height = width = 192
    data = np.stack(
        [_BACKGROUND + rng.normal(0, 2.0, (height, width)) for _ in range(3)]
    ).astype(np.float32)
    y, x = np.mgrid[:height, :width]
    data[:, (x - 96) ** 2 + (y - 96) ** 2 <= 10**2] += 800.0
    data[:, 40, 40] += 1200.0
    source = tmp_path / "combined-stack.fits"
    output = tmp_path / "combined-processed.fits"
    _write_rgb(source, data)

    process_background_and_noise(
        source, output, tile_mb=1, ghost_mask=True, transient_mask=True
    )

    with fits.open(output, memmap=False) as hdus:
        header = hdus[0].header
        assert header["GHSTMASK"] == "RAYTRACE"
        assert header["TRNSMASK"] == "YES"
        assert np.all(np.isfinite(hdus[0].data))
