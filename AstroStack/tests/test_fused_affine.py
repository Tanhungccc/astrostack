"""P0.2b: fused engine consumes external similarity maps (affine cache)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy import ndimage

from astrostack.stacking.fused_gpu import (
    _affine_rows_from_maps,
    load_affine_cache,
)

H = W = 128
SKY = 1000.0
STARS = [
    (24.0, 26.0, 7000.0),
    (64.0, 24.0, 6000.0),
    (104.0, 28.0, 8000.0),
    (28.0, 66.0, 6500.0),
    (66.0, 62.0, 9000.0),
    (104.0, 66.0, 5500.0),
    (26.0, 102.0, 7500.0),
    (66.0, 104.0, 6000.0),
    (102.0, 100.0, 7000.0),
]


def _field() -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W]
    image = np.full((H, W), SKY, dtype=np.float32)
    for sx, sy, flux in STARS:
        image += flux * np.exp(
            -(((x - sx) ** 2 + (y - sy) ** 2) / (2.0 * 1.6 ** 2))
        )
    return image


def _texture_field() -> np.ndarray:
    rng = np.random.default_rng(11)
    return (
        1000.0
        + ndimage.gaussian_filter(rng.normal(0.0, 50.0, (H, W)), 2.0)
    ).astype(np.float32)


def _write(path: Path, data: np.ndarray) -> None:
    header = fits.Header()
    header["BAYERPAT"] = "GRBG"
    header["DATE-OBS"] = "2026-11-12T00:00:00"
    header["OBJECT"] = "SYNTH"
    fits.writeto(path, data.astype(np.float32), header, overwrite=True)


def _centroid(image: np.ndarray, cx: float, cy: float, radius: int = 9):
    patch = image[
        int(cy) - radius : int(cy) + radius + 1,
        int(cx) - radius : int(cx) + radius + 1,
    ].astype(np.float64)
    threshold = float(np.median(patch) + 5.0 * np.std(patch))
    ys, xs = np.nonzero(patch > threshold)
    assert xs.size > 0
    return float(xs.mean() + int(cx) - radius), float(ys.mean() + int(cy) - radius)


def _similarity_map(ref_a, ref_b, moved_a, moved_b) -> np.ndarray:
    p0 = np.asarray(ref_a, dtype=np.float64)
    p1 = np.asarray(ref_b, dtype=np.float64)
    q0 = np.asarray(moved_a, dtype=np.float64)
    q1 = np.asarray(moved_b, dtype=np.float64)
    d_ref = p1 - p0
    d_moved = q1 - q0
    scale = float(np.linalg.norm(d_moved) / np.linalg.norm(d_ref))
    theta = math.atan2(
        float(d_ref[0] * d_moved[1] - d_ref[1] * d_moved[0]),
        float(d_ref @ d_moved),
    )
    linear = scale * np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    offset = q0 - linear @ p0
    return np.column_stack((linear, offset))


def _angle(a, b) -> float:
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def test_affine_rows_from_maps_identity_and_rotation() -> None:
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rows = _affine_rows_from_maps([identity], 0, virtual_dither=False)
    np.testing.assert_allclose(
        rows[0, :6], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], atol=1e-6
    )

    theta = math.radians(3.0)
    rotation = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
        ]
    )
    rows = _affine_rows_from_maps([rotation], 0, virtual_dither=False)
    backward = rows[0, :6].reshape(2, 3)
    # source_map is output->source; the fused warp consumes it verbatim.
    np.testing.assert_allclose(backward, rotation, atol=1e-6)


def test_load_affine_cache_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "cache.json"
    path.write_text(
        json.dumps(
            {
                "estimates": [
                    {"source_map": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
                    {"source_map": [[1.0, 0.0, 2.5], [0.0, 1.0, -1.5]]},
                ]
            }
        ),
        encoding="utf-8",
    )
    maps = load_affine_cache(path, 2)
    assert len(maps) == 2
    np.testing.assert_allclose(maps[1], [[1.0, 0.0, 2.5], [0.0, 1.0, -1.5]])


def _cuda_usable_or_skip() -> None:
    try:
        import cupy  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"CuPy unavailable: {exc}")
    from astrostack.gpu import gpu_available

    if not gpu_available():
        pytest.skip("CUDA backend unavailable")


def test_cli_fused_affine_cache_smoke(tmp_path: Path) -> None:
    _cuda_usable_or_skip()
    from astrostack.cli import main

    base = _field()
    rotated = ndimage.rotate(
        base, 3.0, reshape=False, order=3, mode="constant", cval=SKY
    )
    frames = tmp_path / "in"
    frames.mkdir()
    _write(frames / "f0.fit", base)
    _write(frames / "f1.fit", rotated)

    ref_a = _centroid(base, 28.0, 66.0)
    ref_b = _centroid(base, 104.0, 66.0)
    moved_a = _centroid(rotated, 28.0, 66.0)
    moved_b = _centroid(rotated, 104.0, 66.0)
    cache = tmp_path / "affine.json"
    cache.write_text(
        json.dumps(
            {
                "estimates": [
                    {"source_map": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
                    {
                        "source_map": _similarity_map(
                            ref_a, ref_b, moved_a, moved_b
                        ).tolist()
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "cli-fused.fits"
    rc = main(
        [
            "stack",
            str(frames),
            str(out),
            "--engine",
            "fused",
            "--fused-affine-cache",
            str(cache),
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
    assert np.asarray(fits.getdata(out)).shape == (3, H, W)


def test_cli_fused_auto_similarity_without_cache(tmp_path: Path) -> None:
    _cuda_usable_or_skip()
    from astrostack.cli import main

    base = _texture_field()
    rotated = ndimage.rotate(
        base, 3.0, reshape=False, order=3, mode="constant", cval=SKY
    )
    frames = tmp_path / "in"
    frames.mkdir()
    _write(frames / "f0.fit", base)
    _write(frames / "f1.fit", rotated)
    out = tmp_path / "auto.fits"
    rc = main(
        [
            "stack",
            str(frames),
            str(out),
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
    assert np.asarray(fits.getdata(out)).shape == (3, H, W)


def test_fused_similarity_maps_align_a_rotated_frame(tmp_path: Path) -> None:
    _cuda_usable_or_skip()
    from astrostack.stacking.fused_gpu import stack_fused_gpu

    base = _field()
    rotated = ndimage.rotate(
        base, 3.0, reshape=False, order=3, mode="constant", cval=SKY
    )
    p0 = tmp_path / "f0.fit"
    p1 = tmp_path / "f1.fit"
    _write(p0, base)
    _write(p1, rotated)

    ref_a = _centroid(base, 28.0, 66.0)
    ref_b = _centroid(base, 104.0, 66.0)
    moved_a = _centroid(rotated, 28.0, 66.0)
    moved_b = _centroid(rotated, 104.0, 66.0)
    maps = [
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        _similarity_map(ref_a, ref_b, moved_a, moved_b),
    ]

    out = tmp_path / "fused.fits"
    stack_fused_gpu(
        [p0, p1],
        out,
        pattern="GRBG",
        affine_maps=maps,
        auto_exclude=False,
        virtual_dither=False,
        batch=2,
        combine="mean",
        normalize="none",
        overwrite=True,
        resume=False,
    )
    data = np.asarray(fits.getdata(out), dtype=np.float32)
    assert data.shape == (3, H, W)
    luminance = data.mean(axis=0)
    out_a = _centroid(luminance, ref_a[0], ref_a[1])
    out_b = _centroid(luminance, ref_b[0], ref_b[1])
    delta = _angle(out_a, out_b) - _angle(ref_a, ref_b)
    assert abs(delta) < 0.75, f"fused affine warp rotated by {delta:.3f} deg"
