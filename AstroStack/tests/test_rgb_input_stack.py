"""P0.1/P0.2: out-of-core stack accepts and registers a 3-layer RGB cube.

P0.1 covers ingest + identity registration (pre-registered frames); P0.2
adds green-channel phase registration and the RGB warp.  Unsupported options
fail loudly instead of silently taking a 2D/CFA path.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy import ndimage

from astrostack.backends import CpuBackend
from astrostack.cfa import RegistrationEstimate
from astrostack.errors import StackError
from astrostack.fits_stack import (
    _estimate_registrations,
    _prepare_aligned_tile,
    stack_fits,
)

H = W = 96
SKY = (1000.0, 1100.0, 1200.0)
STAR = (48.0, 48.0)
RICH_STARS = [
    (20.0, 20.0, 6000.0),
    (50.0, 22.0, 5000.0),
    (78.0, 24.0, 7000.0),
    (24.0, 52.0, 5500.0),
    (52.0, 54.0, 8000.0),
    (80.0, 50.0, 4500.0),
    (20.0, 80.0, 6500.0),
    (50.0, 82.0, 5000.0),
    (76.0, 78.0, 6000.0),
]


def _frame(index: int) -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W]
    data = np.empty((3, H, W), dtype=np.float32)
    for channel, sky in enumerate(SKY):
        data[channel] = sky
        data[channel] += (4000.0 + 25.0 * index) * np.exp(
            -(((x - STAR[0]) ** 2 + (y - STAR[1]) ** 2) / (2.0 * 1.8 ** 2))
        )
    return data


def _rich_frame() -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W]
    base = np.full((H, W), 1000.0, dtype=np.float32)
    for sx, sy, flux in RICH_STARS:
        base += flux * np.exp(
            -(((x - sx) ** 2 + (y - sy) ** 2) / (2.0 * 1.5 ** 2))
        )
    return np.repeat(base[None, :, :], 3, axis=0)


def _offset_frame(index: int) -> np.ndarray:
    data = _frame(index)
    data += np.asarray([100.0, -120.0, 150.0], dtype=np.float32)[
        :, None, None
    ] * index
    return data


def _write_set(tmp_path: Path, count: int = 5) -> list[Path]:
    paths = []
    for index in range(count):
        path = tmp_path / f"rgb-{index:02d}.fit"
        fits.writeto(path, _frame(index), overwrite=True)
        paths.append(path)
    return paths


def _stack(paths: list[Path], out: Path, **kwargs) -> None:
    combine = kwargs.pop("combine", "mean")
    stack_fits(
        paths,
        out,
        device="cpu",
        workers=1,
        tile_mb=16,
        combine=combine,
        overwrite=True,
        resume=False,
        **kwargs,
    )


def _star_centroid(image: np.ndarray, cx: float, cy: float, radius: int = 8):
    patch = image[
        int(cy) - radius : int(cy) + radius + 1,
        int(cx) - radius : int(cx) + radius + 1,
    ].astype(np.float64)
    threshold = float(np.median(patch) + 5.0 * np.std(patch))
    ys, xs = np.nonzero(patch > threshold)
    assert xs.size > 0
    return float(xs.mean() + int(cx) - radius), float(ys.mean() + int(cy) - radius)


def test_rgb_cube_stacks_end_to_end(tmp_path: Path) -> None:
    paths = _write_set(tmp_path)
    out = tmp_path / "master.fits"
    _stack(paths, out)
    data = np.asarray(fits.getdata(out), dtype=np.float32)
    assert data.shape == (3, H, W)
    assert float(np.isfinite(data).mean()) > 0.95  # warp border may be NaN
    for channel, sky in enumerate(SKY):
        assert abs(float(np.nanmean(data[channel])) - sky) < 40.0
    assert float(np.nanmax(data)) > 4500.0


@pytest.mark.parametrize("combine", ["median", "sigma-clip"])
def test_rgb_cube_other_combiners(tmp_path: Path, combine: str) -> None:
    paths = _write_set(tmp_path)
    out = tmp_path / f"{combine}.fits"
    stack_fits(
        paths,
        out,
        device="cpu",
        workers=1,
        tile_mb=16,
        combine=combine,
        overwrite=True,
        resume=False,
    )
    data = np.asarray(fits.getdata(out), dtype=np.float32)
    assert data.shape == (3, H, W)
    for channel, sky in enumerate(SKY):
        assert abs(float(np.nanmean(data[channel])) - sky) < 40.0


def test_rgb_normalize_addscale_aligns_per_channel_sky(tmp_path: Path) -> None:
    paths = []
    for index in range(5):
        path = tmp_path / f"rgb-{index:02d}.fit"
        fits.writeto(path, _offset_frame(index), overwrite=True)
        paths.append(path)
    out = tmp_path / "normalized.fits"
    _stack(paths, out, normalize="addscale")
    data = np.asarray(fits.getdata(out), dtype=np.float32)
    for channel, sky in enumerate(SKY):
        assert abs(float(np.nanmean(data[channel])) - sky) < 15.0


def test_rgb_auto_weight_smoke(tmp_path: Path) -> None:
    paths = _write_set(tmp_path)
    out = tmp_path / "weighted.fits"
    _stack(
        paths,
        out,
        combine="weighted",
        auto_weight=True,
    )
    data = np.asarray(fits.getdata(out), dtype=np.float32)
    assert data.shape == (3, H, W)
    for channel, sky in enumerate(SKY):
        assert abs(float(np.nanmean(data[channel])) - sky) < 60.0


def test_rgb_quality_json_smoke(tmp_path: Path) -> None:
    paths = _write_set(tmp_path)
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps([1.0] * len(paths)), encoding="utf-8")
    out = tmp_path / "weighted-json.fits"
    _stack(
        paths,
        out,
        combine="weighted",
        quality_from=scores,
    )
    assert np.asarray(fits.getdata(out)).shape == (3, H, W)


def test_rgb_filter_smoke(tmp_path: Path) -> None:
    paths = _write_set(tmp_path)
    out = tmp_path / "filtered.fits"
    _stack(
        paths,
        out,
        filter_bkg_max=1e9,
    )
    assert np.asarray(fits.getdata(out)).shape == (3, H, W)


def test_rgb_drizzle_legacy_smoke(tmp_path: Path) -> None:
    paths = _write_set(tmp_path)
    out = tmp_path / "drizzle.fits"
    _stack(paths, out, drizzle=True, drizzle_scale=2.0, drizzle_pixfrac=1.0)
    data = np.asarray(fits.getdata(out), dtype=np.float32)
    header = fits.getheader(out)
    assert data.shape == (3, 2 * H, 2 * W)
    assert float(np.isfinite(data).mean()) > 0.9
    assert bool(header["DRIZZLE"]) is True
    assert float(header["DRIZSC"]) == pytest.approx(2.0)
    for channel, sky in enumerate(SKY):
        assert abs(float(np.nanmean(data[channel])) - sky) < 60.0


def test_rgb_cube_20_frames(tmp_path: Path) -> None:
    paths = _write_set(tmp_path, count=20)
    out = tmp_path / "twenty.fits"
    _stack(paths, out)
    data = np.asarray(fits.getdata(out), dtype=np.float32)
    assert data.shape == (3, H, W)
    assert float(np.isfinite(data).mean()) > 0.95
    for channel, sky in enumerate(SKY):
        assert abs(float(np.nanmean(data[channel])) - sky) < 40.0


def test_rgb_translation_estimate_uses_green_full_resolution(tmp_path: Path) -> None:
    base = _rich_frame()
    moved = np.stack(
        [
            ndimage.shift(
                base[channel], shift=(2.4, -3.2), order=3, mode="nearest"
            )
            for channel in range(3)
        ]
    )
    p0 = tmp_path / "f0.fit"
    p1 = tmp_path / "f1.fit"
    fits.writeto(p0, base, overwrite=True)
    fits.writeto(p1, moved, overwrite=True)
    estimates = _estimate_registrations(
        [p0, p1],
        (H, W),
        rgb_input=True,
        model="translation",
        saturation_limits={},
        cfa_patterns={},
        workers=1,
    )
    assert len(estimates) == 2
    assert abs(estimates[1].dx - (-3.2)) < 0.5
    assert abs(estimates[1].dy - 2.4) < 0.5


def test_rgb_aligned_tile_warps_all_three_channels(tmp_path: Path) -> None:
    base = _rich_frame()
    moved = np.stack(
        [
            ndimage.shift(
                base[channel], shift=(2.4, -3.2), order=3, mode="nearest"
            )
            for channel in range(3)
        ]
    )
    path = tmp_path / "moved.fit"
    fits.writeto(path, moved, overwrite=True)
    estimate = RegistrationEstimate(
        source_map=((1.0, 0.0, -3.2), (0.0, 1.0, 2.4)),
        response=0.99,
        method="PHASE",
        dx=-3.2,
        dy=2.4,
    )
    tile = _prepare_aligned_tile(
        path,
        estimate,
        0,
        H,
        0,
        W,
        (H, W),
        backend=CpuBackend(),
        masters={"bias": None, "dark": None, "flat": None},
        dark_bias_subtracted=False,
        flat_mean=None,
        reject_saturated=False,
        saturation_limit=None,
        saturation_counts=None,
        register_grbg=False,
        cfa_pattern=None,
        rgb_input=True,
        warm_fraction=0.0,
        dark_scale=1.0,
    )
    assert tile.shape == (H, W, 3)
    x, y = _star_centroid(tile.mean(axis=2), 52.0, 54.0)
    assert abs(x - 52.0) < 0.75
    assert abs(y - 54.0) < 0.75


def _similarity_map(ref_points, moved_points) -> tuple[np.ndarray, np.ndarray]:
    p0 = np.asarray(ref_points[0], dtype=np.float64)
    p1 = np.asarray(ref_points[1], dtype=np.float64)
    q0 = np.asarray(moved_points[0], dtype=np.float64)
    q1 = np.asarray(moved_points[1], dtype=np.float64)
    d_ref = p1 - p0
    d_moved = q1 - q0
    scale = float(np.linalg.norm(d_moved) / np.linalg.norm(d_ref))
    theta = np.arctan2(
        float(d_ref[0] * d_moved[1] - d_ref[1] * d_moved[0]),
        float(d_ref @ d_moved),
    )
    linear = scale * np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    return linear, q0 - linear @ p0


def _angle(a, b) -> float:
    return float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))


def test_rgb_aligned_tile_handles_similarity(tmp_path: Path) -> None:
    base = _rich_frame()
    rotated = np.stack(
        [
            ndimage.rotate(
                base[channel],
                3.0,
                reshape=False,
                order=3,
                mode="constant",
                cval=1000.0,
            )
            for channel in range(3)
        ]
    )
    path = tmp_path / "rot.fit"
    fits.writeto(path, rotated, overwrite=True)

    ref_a = _star_centroid(base.mean(axis=0), 24.0, 52.0)
    ref_b = _star_centroid(base.mean(axis=0), 80.0, 50.0)
    moved_a = _star_centroid(rotated.mean(axis=0), 24.0, 52.0)
    moved_b = _star_centroid(rotated.mean(axis=0), 80.0, 50.0)
    linear, offset = _similarity_map((ref_a, ref_b), (moved_a, moved_b))
    estimate = RegistrationEstimate(
        source_map=(
            (float(linear[0, 0]), float(linear[0, 1]), float(offset[0])),
            (float(linear[1, 0]), float(linear[1, 1]), float(offset[1])),
        ),
        response=0.99,
        method="ECC",
        dx=0.0,
        dy=0.0,
    )
    tile = _prepare_aligned_tile(
        path,
        estimate,
        0,
        H,
        0,
        W,
        (H, W),
        backend=CpuBackend(),
        masters={"bias": None, "dark": None, "flat": None},
        dark_bias_subtracted=False,
        flat_mean=None,
        reject_saturated=False,
        saturation_limit=None,
        saturation_counts=None,
        register_grbg=False,
        cfa_pattern=None,
        rgb_input=True,
        warm_fraction=0.0,
        dark_scale=1.0,
    )
    out_a = _star_centroid(tile.mean(axis=2), ref_a[0], ref_a[1])
    out_b = _star_centroid(tile.mean(axis=2), ref_b[0], ref_b[1])
    delta = _angle(out_a, out_b) - _angle(ref_a, ref_b)
    assert abs(delta) < 0.75, f"RGB similarity warp rotated by {delta:.3f} deg"


def test_rgb_cube_cli_smoke(tmp_path: Path) -> None:
    from astrostack.cli import main

    _write_set(tmp_path)
    out = tmp_path / "cli.fits"
    rc = main(
        [
            "stack",
            str(tmp_path),
            str(out),
            "--device",
            "cpu",
            "--tile-mb",
            "16",
        ]
    )
    assert rc == 0
    assert np.asarray(fits.getdata(out)).shape == (3, H, W)


def test_rgb_cube_rejects_rejection_map(tmp_path: Path) -> None:
    paths = _write_set(tmp_path)
    with pytest.raises(StackError, match="rejection-map"):
        _stack(paths, tmp_path / "bad.fits", rejection_map=tmp_path / "r.map")


def test_inspect_inputs_rejects_rgb_without_allow(tmp_path: Path) -> None:
    from astrostack.fits_io import inspect_inputs

    paths = _write_set(tmp_path, count=1)
    with pytest.raises(StackError, match="2D image or a 3-layer RGB"):
        inspect_inputs(paths)


def test_rgb_cube_rejects_cfa_registration(tmp_path: Path) -> None:
    paths = _write_set(tmp_path)
    with pytest.raises(StackError, match="already debayered"):
        _stack(paths, tmp_path / "bad.fits", register_grbg=True)


def test_rgb_cube_shape_mismatch_is_loud(tmp_path: Path) -> None:
    paths = _write_set(tmp_path, count=2)
    fits.writeto(
        tmp_path / "rgb-99.fit",
        np.zeros((3, 32, 32), dtype=np.float32),
        overwrite=True,
    )
    with pytest.raises(StackError, match="dimensions do not match"):
        _stack(paths + [tmp_path / "rgb-99.fit"], tmp_path / "bad.fits")
