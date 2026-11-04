"""Rejection-map FITS image: sidecar + FITS writing, semantics, drizzle.

Covers:
- ``--rejection-map`` writes the uint8 per-frame sidecar AND a float32
  FITS rejection image at ``<stem>_rej.fits`` with provenance header cards
  (``REJMAP``, ``REJN``, ``REJPCT``, ``MODE``).
- FITS semantics: 1.0 = ≥1 rejected sample, 0.0 = sampled without
  rejection, NaN = never sampled; channels-first ``(3, H, W)`` for
  RGB/CFA-split stacks, ``(H, W)`` for mono; counts match the sidecar.
- ``--drizzle`` generating a fresh map also emits the FITS image (no NaN
  coverage in supersampled output space).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main

BASE = 10.0


def _write_frame(path: Path, data: np.ndarray, *, grbg: bool = False) -> None:
    hdu = fits.PrimaryHDU(data=np.asarray(data, dtype=np.float32))
    if grbg:
        hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(path)


def _write_flat_frames(
    directory: Path,
    count: int,
    *,
    spikes: dict[int, dict[tuple[int, int], float]] | None = None,
    nan_block: tuple[slice, slice] | None = None,
    grbg: bool = False,
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    spikes = spikes or {}
    paths: list[Path] = []
    for index in range(count):
        data = np.full((64, 64), BASE, dtype=np.float32)
        for (y, x), value in spikes.get(index, {}).items():
            data[y, x] = value
        if nan_block is not None:
            data[nan_block] = np.nan
        path = directory / f"frame-{index:02d}.fits"
        _write_frame(path, data, grbg=grbg)
        paths.append(path)
    return paths


def _write_starfield_grbg(directory: Path) -> list[Path]:
    """Four 64x64 GRBG mosaics with a 3-star field and a satellite streak."""
    directory.mkdir(parents=True, exist_ok=True)
    height = width = 64
    y, x = np.indices((height, width), dtype=np.float32)
    reference = np.full((height, width), 0.1, dtype=np.float32)
    rng = np.random.default_rng(11)
    for sx, sy, amplitude in ((30, 30, 50.0), (14, 48, 25.0), (50, 12, 18.0)):
        reference += amplitude * np.exp(
            -((x - sx) ** 2 + (y - sy) ** 2) / (2 * 2.0**2)
        )
    reference += rng.normal(0, 0.02, reference.shape).astype(np.float32)

    shifts = [(0.0, 0.0), (1.3, -0.7), (-0.9, 0.6), (0.4, 1.2)]
    paths: list[Path] = []
    for index, (dx, dy) in enumerate(shifts):
        data = reference
        if dx or dy:
            data = cv2.warpAffine(
                reference,
                np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32),
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.1,
            ).astype(np.float32)
        if index == 2:
            data[41, 36:47] = 10000.0  # satellite streak (row 41, cols 36-46)
        path = directory / f"frame-{index:02d}.fits"
        _write_frame(path, data, grbg=True)
        paths.append(path)
    return paths


def _stack(input_dir: Path, output: Path, *extra: str) -> int:
    return main(
        [
            "stack",
            str(input_dir),
            str(output),
            "--device",
            "cpu",
            "--tile-rows",
            "3",
            *extra,
        ]
    )


def _read_output(path: Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path, memmap=False) as hdus:
        return np.asarray(hdus[0].data, dtype=np.float32), hdus[0].header


def _read_rejection_map(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    mm = np.memmap(path, dtype=np.uint8, mode="r", shape=shape)
    return np.asarray(mm)


def _fits_for(mask_path: Path) -> Path:
    return mask_path.with_name(f"{mask_path.stem}_rej.fits")


def test_rejection_map_fits_mono_sigma_clip_sidecar_and_fits(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "frames"
    nan_block = (slice(50, 56), slice(40, 48))
    _write_flat_frames(
        input_dir,
        16,
        spikes={0: {(5, 5): 1000.0}},
        nan_block=nan_block,
    )
    output = tmp_path / "out.fits"
    rejection_map = tmp_path / "rj.map"
    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "sigma-clip",
            "--rejection-map",
            str(rejection_map),
        )
        == 0
    )

    # Both artifacts exist: the uint8 sidecar and the FITS rejection image.
    assert rejection_map.is_file()
    fits_path = _fits_for(rejection_map)
    assert fits_path.is_file()

    mask = _read_rejection_map(rejection_map, (16, 64, 64))
    rej, header = _read_output(fits_path)

    # FITS layout: mono stack -> (H, W) float32.
    assert rej.dtype == np.float32
    assert rej.shape == (64, 64)
    assert header["REJMAP"] == "1"
    assert header["MODE"] == "sigma-clip"
    assert header["REJN"] == int(mask.sum())
    assert header["REJPCT"] == pytest.approx(
        100.0 * int(mask.sum()) / mask.size, abs=1e-3
    )

    # Semantics: 1.0 = rejected sample, 0.0 = accepted, NaN = never sampled.
    finite = rej[np.isfinite(rej)]
    assert set(np.unique(finite)) <= {0.0, 1.0}
    assert rej[5, 5] == 1.0
    assert np.isnan(rej[nan_block]).all()
    # Rejected-pixel count matches the sidecar's per-pixel reduction.
    assert np.count_nonzero(rej == 1.0) == int(mask.any(axis=0).sum())
    # The stack output itself has no data in the never-sampled block.
    output_data, _ = _read_output(output)
    assert np.isnan(output_data[nan_block]).all()
    assert np.isnan(rej).sum() == np.isnan(output_data).sum()


def test_rejection_map_fits_rgb_cfa_split_channels_first(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(
        input_dir,
        4,
        spikes={0: {(5, 5): 1000.0}},
        grbg=True,
    )
    output = tmp_path / "out-cfa.fits"
    rejection_map = tmp_path / "cfa.map"
    assert (
        _stack(
            input_dir,
            output,
            "--cfa-split",
            "--combine",
            "sigma-clip",
            "--rejection-map",
            str(rejection_map),
        )
        == 0
    )

    fits_path = _fits_for(rejection_map)
    assert fits_path.is_file()
    mask = _read_rejection_map(rejection_map, (4, 32, 32))
    rej, header = _read_output(fits_path)

    # CFA-split stack output is (3, 32, 32); the rejection image matches it.
    output_data, _ = _read_output(output)
    assert output_data.shape == (3, 32, 32)
    assert rej.shape == (3, 32, 32)
    assert rej.dtype == np.float32
    assert header["REJN"] == int(mask.sum())
    assert header["MODE"] == "sigma-clip"
    # The per-pixel mask is shared by all three channels (identical planes).
    assert np.array_equal(rej[0], rej[1])
    assert np.array_equal(rej[1], rej[2])
    assert np.count_nonzero(rej[0] == 1.0) == int(mask.any(axis=0).sum())
    assert set(np.unique(rej[0][np.isfinite(rej[0])])) <= {0.0, 1.0}


def test_rejection_map_fits_mean_is_all_false(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 4)
    output = tmp_path / "out-mean.fits"
    rejection_map = tmp_path / "mean.map"
    assert (
        _stack(input_dir, output, "--combine", "mean",
               "--rejection-map", str(rejection_map))
        == 0
    )

    fits_path = _fits_for(rejection_map)
    assert fits_path.is_file()
    rej, header = _read_output(fits_path)
    assert rej.shape == (64, 64)
    assert header["REJMAP"] == "1"
    assert header["REJN"] == 0
    assert header["REJPCT"] == 0.0
    assert header["MODE"] == "mean"
    assert np.count_nonzero(rej) == 0
    assert np.isfinite(rej).all()


def test_rejection_map_fits_drizzle_generating_run(tmp_path: Path) -> None:
    frames = tmp_path / "frames"
    _write_starfield_grbg(frames)
    output = tmp_path / "drizzle-gen.fits"
    rejection_map = tmp_path / "gen.map"
    assert (
        _stack(
            frames,
            output,
            "--register-grbg",
            "--combine",
            "weighted_sigma_clip",
            "--drizzle",
            "--drizzle-scale",
            "2.0",
            "--drizzle-pixfrac",
            "0.9",
            "--rejection-map",
            str(rejection_map),
        )
        == 0
    )

    # The sidecar and the FITS rejection image are both written.
    assert rejection_map.is_file()
    fits_path = _fits_for(rejection_map)
    assert fits_path.is_file()
    mask = _read_rejection_map(rejection_map, (4, 64, 64))
    rej, header = _read_output(fits_path)

    # The mask is at input/stack resolution (pre-drizzle), channels-first.
    assert rej.shape == (3, 64, 64)
    assert rej.dtype == np.float32
    assert header["REJN"] == int(mask.sum())
    assert header["MODE"] == "weighted_sigma_clip"
    assert header["REJN"] > 0
    # Drizzle output grid is supersampled, so no NaN coverage is recorded.
    assert np.isfinite(rej).all()
    assert set(np.unique(rej)) <= {0.0, 1.0}


def test_cli_smoke_rejection_map_fits(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 16, spikes={0: {(5, 5): 1000.0}})
    output = tmp_path / "smoke.fits"
    rejection_map = tmp_path / "smoke.map"
    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "sigma-clip",
            "--rejection-map",
            str(rejection_map),
        )
        == 0
    )
    mask = _read_rejection_map(rejection_map, (16, 64, 64))
    assert mask[0, 5, 5] == 1
    rej, header = _read_output(_fits_for(rejection_map))
    assert rej[5, 5] == 1.0
    assert header["REJN"] == int(mask.sum())
