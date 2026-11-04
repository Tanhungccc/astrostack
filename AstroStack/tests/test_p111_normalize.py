"""Tests for P1.1 global full-image normalization (--normalize addscale).

Verifies the IKSS-style per-frame estimate + application replace the
per-tile stats, so a sky gradient cannot produce grid seams, and that the
normalization combines safely with rejection stacking (sigma-clip /
weighted_sigma_clip) without cancelling signal.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main
from astrostack.fits_stack import (
    _apply_frame_normalization,
    _estimate_frame_normalization,
)

BASE = 100.0


def _write_frames(
    directory,
    *,
    n=3,
    offsets=(0.0, 20.0, 0.0),
    gains=(1.0, 1.0, 1.5),
    seed=0,
):
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        img = BASE + offsets[i] + rng.normal(0, 2.0, (128, 128))
        img = (img * gains[i]).astype(np.float32)
        p = directory / f"f{i}.fits"
        fits.PrimaryHDU(img).writeto(p)
        paths.append(p)
    return paths


def test_estimate_recovers_offsets_and_gains(tmp_path) -> None:
    paths = _write_frames(tmp_path)
    result = _estimate_frame_normalization(paths, (128, 128))
    assert result is not None
    locations, scales = result
    assert locations.shape == (3,)
    assert scales.shape == (3,)
    # offsets (0, 20, 0) with gains (1, 1, 1.5): locations are raw medians
    assert locations[0] == pytest.approx(BASE, abs=3.0)
    assert locations[1] == pytest.approx(BASE + 20.0, abs=3.0)
    assert locations[2] == pytest.approx(BASE * 1.5, abs=3.0)
    assert scales[1] / scales[0] == pytest.approx(1.0, rel=0.15)
    assert scales[2] / scales[0] == pytest.approx(1.5, rel=0.15)


def test_apply_normalization_normalizes_all_frames(tmp_path) -> None:
    paths = _write_frames(tmp_path)
    locations, scales = _estimate_frame_normalization(paths, (128, 128))
    assert locations is not None
    tiles = [np.asarray(fits.getdata(p), dtype=np.float32) for p in paths]
    corrected = list(
        _apply_frame_normalization(tiles, locations, scales, "addscale")
    )
    for arr in corrected:
        assert float(np.nanmedian(arr)) == pytest.approx(BASE, abs=3.0)


def test_apply_normalization_modes(tmp_path) -> None:
    paths = _write_frames(tmp_path)
    locations, scales = _estimate_frame_normalization(paths, (128, 128))
    assert locations is not None
    tiles = [np.asarray(fits.getdata(p), dtype=np.float32) for p in paths]
    # add: offset-only -> frame 1 median becomes ~BASE
    add = list(_apply_frame_normalization(tiles, locations, scales, "add"))
    assert float(np.nanmedian(add[1])) == pytest.approx(BASE, abs=3.0)
    # mulscale: scale-only -> frame 2 median becomes ~BASE
    mul = list(_apply_frame_normalization(tiles, locations, scales, "mulscale"))
    assert float(np.nanmedian(mul[2])) == pytest.approx(BASE, abs=3.0)


def test_estimate_none_when_reference_degenerate(tmp_path) -> None:
    rng = np.random.default_rng(1)
    for i in range(3):
        fits.PrimaryHDU(
            np.full((64, 64), np.nan, dtype=np.float32)
        ).writeto(tmp_path / f"g{i}.fits")
    result = _estimate_frame_normalization(
        [tmp_path / f"g{i}.fits" for i in range(3)], (64, 64)
    )
    assert result is None


def test_cli_normalize_addscale_with_sigma_clip(tmp_path) -> None:
    paths = _write_frames(tmp_path, n=5, offsets=(0, 20, 0, 20, 0),
                           gains=(1, 1, 1.5, 1.5, 1))
    out = tmp_path / "stack.fits"
    rc = main(
        [
            "stack",
            str(tmp_path),
            str(out),
            "--device",
            "cpu",
            "--combine",
            "sigma-clip",
            "--normalize",
            "addscale",
            "--tile-rows",
            "8",
        ]
    )
    assert rc == 0
    data = fits.getdata(out)
    assert np.isfinite(data).all()
    # Backgrounds normalized toward BASE; a plain mean without normalize
    # would sit around 127 (avg of 100/120/150/170/100).
    assert float(np.nanmedian(data)) == pytest.approx(BASE, abs=5.0)


def test_cli_normalize_with_wsc_no_cancellation(tmp_path) -> None:
    paths = _write_frames(tmp_path, n=6, offsets=(0, 20, 0, 20, 0, 0),
                           gains=(1, 1, 1.5, 1.5, 1, 1))
    # inject a hot spike in one frame
    with fits.open(paths[5]) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32).copy()
    data[40, 40] = 5000.0
    fits.PrimaryHDU(data).writeto(paths[5], overwrite=True)
    out = tmp_path / "wsc.fits"
    rc = main(
        [
            "stack",
            str(tmp_path),
            str(out),
            "--device",
            "cpu",
            "--combine",
            "weighted_sigma_clip",
            "--normalize",
            "addscale",
            "--weight",
            "auto",
            "--tile-rows",
            "8",
        ]
    )
    assert rc == 0
    data = fits.getdata(out)
    assert np.isfinite(data).all()
    assert float(data[40, 40]) < 200.0  # spike rejected, not cancelled
