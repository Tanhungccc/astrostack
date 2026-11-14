"""P0.2b gate: 50-frame 3-degree rotation, fused vs tiled similarity parity."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy import ndimage

from astrostack.fits_stack import stack_fits

H = W = 96
N_FRAMES = 50
SKY = 1000.0


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:  # pragma: no cover - machine dependent
        pytest.skip(f"CUDA backend unavailable: {exc}")


def _base_texture() -> np.ndarray:
    rng = np.random.default_rng(23)
    return (
        SKY + ndimage.gaussian_filter(rng.normal(0.0, 60.0, (H, W)), 2.0)
    ).astype(np.float32)


def _write(path: Path, data: np.ndarray) -> None:
    header = fits.Header()
    header["BAYERPAT"] = "GRBG"
    header["DATE-OBS"] = "2026-11-12T00:00:00"
    fits.writeto(path, data.astype(np.float32), header, overwrite=True)


def _frames(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    base = _base_texture()
    paths = []
    for index in range(N_FRAMES):
        rotated = ndimage.rotate(
            base, 3.0, reshape=False, order=3, mode="constant", cval=SKY
        )
        shifted = ndimage.shift(
            rotated,
            shift=(0.2 * np.sin(index), 0.2 * np.cos(index)),
            order=3,
            mode="nearest",
        )
        path = directory / f"f{index:03d}.fit"
        _write(path, shifted)
        paths.append(path)
    return paths


def test_fifty_frame_three_degree_fused_tiled_parity(tmp_path: Path) -> None:
    _cuda_usable_or_skip()
    from astrostack.cli import main

    frames = _frames(tmp_path / "frames")
    fused = tmp_path / "fused.fits"
    rc = main(
        [
            "stack",
            str(tmp_path / "frames"),
            str(fused),
            "--engine",
            "fused",
            "--registration-model",
            "similarity",
            "--no-auto-exclude",
            "--device",
            "cuda",
            "--combine",
            "mean",
            "--overwrite",
        ]
    )
    assert rc == 0

    tiled = tmp_path / "tiled.fits"
    stack_fits(
        frames,
        tiled,
        device="cpu",
        workers=1,
        tile_mb=16,
        register_grbg=True,
        registration_model="similarity",
        combine="mean",
        auto_exclude=False,
        overwrite=True,
        resume=False,
    )

    a = np.asarray(fits.getdata(fused), dtype=np.float32)
    b = np.asarray(fits.getdata(tiled), dtype=np.float32)
    assert a.shape == b.shape == (3, H, W)
    mask = np.isfinite(a) & np.isfinite(b)
    assert float(mask.mean()) > 0.9
    # Compare where all 50 rotated frames actually contribute; the outer
    # ring is coverage/interpolation boundary, not a stacking difference.
    crop = (slice(None), slice(20, -20), slice(20, -20))
    a = a[crop]
    b = b[crop]
    mask = mask[crop]
    diff = np.abs(a[mask] - b[mask])
    assert float(np.median(diff)) < 0.5
    assert float(np.percentile(diff, 99)) < 5.0
