"""Homography estimator (O3): DLT + triangle-RANSAC."""

from __future__ import annotations

import numpy as np
import pytest

from astrostack.registration.homography import (
    apply_homography,
    estimate_homography_from_triangles,
    fit_homography_dlt,
)
from astrostack.registration.star_alignment import (
    StarCandidate,
    build_triangle_patterns,
    match_triangles,
)


def _homography():
    return np.array(
        [[1.02, 0.03, 5.0], [-0.02, 0.98, 3.0], [1e-5, -8e-6, 1.0]],
        dtype=np.float64,
    )


def _stars(points):
    return [StarCandidate(float(x), float(y), 1000.0) for x, y in points]


def _field(seed=4, n=14):
    rng = np.random.default_rng(seed)
    return np.column_stack(
        (rng.uniform(20, 236, n), rng.uniform(20, 236, n))
    )


def test_dlt_recovers_known_homography():
    points = _field()
    matrix = _homography()
    mapped = apply_homography(points, matrix)
    fitted = fit_homography_dlt(points, mapped)
    assert fitted is not None
    np.testing.assert_allclose(fitted, matrix, rtol=0, atol=1e-9)


def test_triangle_ransac_recovers_homography_under_noise():
    ref_points = _field(seed=7)
    matrix = _homography()
    mov_points = apply_homography(ref_points, np.linalg.inv(matrix))
    rng = np.random.default_rng(3)
    mov_points = mov_points + rng.normal(0.0, 0.05, mov_points.shape)

    ref_stars = _stars(ref_points)
    mov_stars = _stars(mov_points)
    matches = match_triangles(
        build_triangle_patterns(ref_stars), build_triangle_patterns(mov_stars)
    )
    assert matches, "synthetic field should produce triangle matches"

    estimate, confidence, stats = estimate_homography_from_triangles(
        ref_stars, mov_stars, matches, (256, 256)
    )
    assert estimate is not None, stats
    residual = np.linalg.norm(
        apply_homography(mov_points, estimate) - ref_points, axis=1
    )
    assert float(np.median(residual)) < 0.3
    # Confidence uses the affine path's unique-pair scale: triangle
    # permutations inflate the denominator, so a correct fit is ~0.1–0.3.
    assert confidence > 0.1
    assert stats["unique_inliers"] >= 8


def test_ransac_survives_outlier_stars():
    ref_points = _field(seed=11)
    matrix = _homography()
    mov_points = apply_homography(ref_points, np.linalg.inv(matrix))
    mov_points[2] += np.array([30.0, -25.0])   # wrong correspondence
    mov_points[9] += np.array([-28.0, 22.0])

    ref_stars = _stars(ref_points)
    mov_stars = _stars(mov_points)
    matches = match_triangles(
        build_triangle_patterns(ref_stars), build_triangle_patterns(mov_stars)
    )
    estimate, _confidence, stats = estimate_homography_from_triangles(
        ref_stars, mov_stars, matches, (256, 256)
    )
    assert estimate is not None, stats
    inliers = np.linalg.norm(
        apply_homography(mov_points, estimate) - ref_points, axis=1
    ) < 2.0
    assert inliers.sum() >= 10


def test_too_few_matches_returns_none():
    ref_stars = _stars(_field(seed=2, n=6))
    mov_stars = _stars(_field(seed=3, n=6))
    estimate, confidence, stats = estimate_homography_from_triangles(
        ref_stars, mov_stars, [], (128, 128)
    )
    assert estimate is None
    assert confidence == 0.0
    assert stats["reason"] == "too_few_matches"


def test_invalid_projective_map_is_rejected():
    points = _field(seed=5)
    bad = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.01, 0.0, 1.0]],
        dtype=np.float64,
    )
    moved = apply_homography(points, bad)
    fitted = fit_homography_dlt(points, moved)
    assert fitted is not None
    # The estimator's plausibility gate must reject a w<=0 corner map.
    ref_stars = _stars(points)
    mov_stars = _stars(moved)
    matches = match_triangles(
        build_triangle_patterns(ref_stars), build_triangle_patterns(mov_stars)
    )
    if matches:
        estimate, _confidence, _stats = estimate_homography_from_triangles(
            ref_stars, mov_stars, matches, (256, 256)
        )
        assert estimate is None
    else:
        pytest.skip("matcher found no triangles for the invalid map")
