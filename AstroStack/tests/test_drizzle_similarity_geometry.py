"""Regression: legacy drizzle must not re-apply the similarity affine.

The out-of-core drizzle path warps each tile into the output frame in
``_prepare_aligned_tile`` and then scatters it.  Before 2026-11-12 the
scatter received ``source_map``'s linear part a second time, so a
rotation/scale was applied twice; translation (identity linear part) was
unaffected, which is why every existing out-of-core test missed it.

This test builds a synthetic CFA pair, fits the exact output->source
similarity from the two star centroids, drizzles the rotated frame, and
asserts that the two stars land on the reference geometry.  With the old
double-warp the angle between them changes by the rotation angle.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy import ndimage

from astrostack.backends import CpuBackend
from astrostack.cfa import RegistrationEstimate
from astrostack.fits_stack import _drizzle_tile

H = W = 128
SKY = 1000.0
SIGMA = 1.8
STARS = [(40.0, 64.0, 20000.0), (88.0, 64.0, 20000.0)]
ANGLE_TOL_DEG = 0.6
POSITION_TOL_PX = 0.75


def _field(theta_deg: float) -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W]
    image = np.full((H, W), SKY, dtype=np.float32)
    for sx, sy, flux in STARS:
        image += flux * np.exp(
            -(((x - sx) ** 2 + (y - sy) ** 2) / (2.0 * SIGMA ** 2))
        )
    if theta_deg:
        image = ndimage.rotate(
            image, theta_deg, reshape=False, order=3, mode="constant", cval=SKY
        )
    return image.astype(np.float32)


def _write(path: Path, data: np.ndarray) -> None:
    header = fits.Header()
    header["BAYERPAT"] = "GRBG"
    header["DATE-OBS"] = "2026-11-12T00:00:00"
    header["OBJECT"] = "SYNTH"
    fits.writeto(path, data, header, overwrite=True)


def _centroids(data: np.ndarray) -> list[tuple[float, float, float]]:
    if data.ndim == 3:
        data = data.mean(axis=0)
    threshold = float(np.median(data) + 8.0 * np.std(data))
    labels, count = ndimage.label(data > threshold)
    found: list[tuple[float, float, float]] = []
    for label in range(1, count + 1):
        ys, xs = np.where(labels == label)
        if xs.size < 5:
            continue
        found.append((float(xs.mean()), float(ys.mean()), float(data[ys, xs].sum())))
    found.sort(key=lambda item: item[0])
    return found


def _angle(points: list[tuple[float, float, float]]) -> float:
    (x0, y0, _), (x1, y1, _) = points
    return math.degrees(math.atan2(y1 - y0, x1 - x0))


def _similarity_from_pairs(
    ref: list[tuple[float, float, float]],
    moved: list[tuple[float, float, float]],
) -> np.ndarray:
    """Fit output->source ``[A|t]`` from ref (output) to moved (source)."""
    p0 = np.array(ref[0][:2], dtype=np.float64)
    p1 = np.array(ref[1][:2], dtype=np.float64)
    q0 = np.array(moved[0][:2], dtype=np.float64)
    q1 = np.array(moved[1][:2], dtype=np.float64)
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


def test_legacy_drizzle_does_not_reapply_similarity_affine(tmp_path: Path) -> None:
    ref_data = _field(0.0)
    rot_data = _field(3.0)
    ref = tmp_path / "ref.fit"
    rot = tmp_path / "rot.fit"
    _write(ref, ref_data)
    _write(rot, rot_data)

    ref_points = _centroids(ref_data)
    rot_points = _centroids(rot_data)
    assert len(ref_points) == 2
    assert len(rot_points) == 2

    source_map = _similarity_from_pairs(ref_points, rot_points)
    estimate = RegistrationEstimate(
        source_map=(
            (float(source_map[0, 0]), float(source_map[0, 1]), float(source_map[0, 2])),
            (float(source_map[1, 0]), float(source_map[1, 1]), float(source_map[1, 2])),
        ),
        response=0.99,
        method="ECC",
        dx=0.0,
        dy=0.0,
    )

    out = _drizzle_tile(
        region=(0, H, 0, W),
        jobs=[(rot, estimate, "GRBG")],
        shape=(H, W),
        backend=CpuBackend(),
        masters={"bias": None, "dark": None, "flat": None},
        dark_bias_subtracted=False,
        flat_mean=None,
        reject_saturated=False,
        saturation_limits={},
        warm_fraction=0.0,
        dark_scale=1.0,
        frame_weights=None,
        rejection_map=None,
        scale=1.0,
        pixfrac=1.0,
    )

    out_points = _centroids(out)
    assert len(out_points) == 2
    delta = _angle(out_points) - _angle(ref_points)
    assert abs(delta) < ANGLE_TOL_DEG, (
        f"drizzle output rotated by {delta:.3f} deg vs reference; "
        "the similarity affine was applied twice"
    )
    distances = [
        math.hypot(out[0] - ref[0], out[1] - ref[1])
        for out, ref in zip(out_points, ref_points)
    ]
    assert max(distances) < POSITION_TOL_PX, (
        f"drizzle output star moved by {max(distances):.3f} px vs reference; "
        "the tile geometry is wrong"
    )
