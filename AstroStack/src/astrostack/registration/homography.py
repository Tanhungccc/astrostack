"""Homography estimation from matched star triangles (O3 estimator).

The triangle matcher in :mod:`astrostack.registration.star_alignment` already
produces correspondences (its affine RANSAC samples triangle vertex
permutations).  This module reuses the same correspondences and fits a full
projective map instead of an affine one:

    3×3 DLT (normalised, Hartley & Zisserman §4.1) on two triangle groups
    (6 points — a single triangle gives only 3, a homography needs 4),
    RANSAC over the triangle-group hypotheses, then a DLT refit on every
    inlier.

The estimate maps **moving** star coordinates to **reference** coordinates
(forward input→output), matching ``compute_affine_transform``.  Degenerate
or non-physical maps return ``None``; the caller decides how to fail loudly
(no silent affine downgrade).
"""

from __future__ import annotations

import math
from itertools import permutations

import numpy as np

from astrostack.errors import StackError
from .star_alignment import (
    StarCandidate,
    TriangleMatch,
    build_triangle_patterns,
    detect_stars,
    match_triangles,
)

__all__ = [
    "fit_homography_dlt",
    "apply_homography",
    "estimate_homography_from_triangles",
    "estimate_homography_from_images",
]


def apply_homography(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Map Nx2 points through a 3x3 homography (w-divide)."""
    pts = np.asarray(points, dtype=np.float64)
    m = np.asarray(matrix, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise StackError(f"points must be Nx2, got {pts.shape}")
    if m.shape != (3, 3):
        raise StackError(f"homography must be 3x3, got {m.shape}")
    homogeneous = np.column_stack((pts, np.ones(len(pts), dtype=np.float64)))
    mapped = homogeneous @ m.T
    w = mapped[:, 2]
    if np.any(w == 0.0):
        raise StackError("homography maps a point to w=0")
    return mapped[:, :2] / w[:, None]


def _normalise(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation: centroid 0, mean distance sqrt(2)."""
    centroid = points.mean(axis=0)
    shifted = points - centroid
    mean_distance = float(np.mean(np.linalg.norm(shifted, axis=1)))
    if not np.isfinite(mean_distance) or mean_distance <= 0.0:
        raise StackError("cannot normalise degenerate point set")
    scale = math.sqrt(2.0) / mean_distance
    transform = np.array(
        [[scale, 0.0, -scale * centroid[0]],
         [0.0, scale, -scale * centroid[1]],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return shifted * scale, transform


def fit_homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Normalised DLT mapping ``src`` -> ``dst`` (both Nx2, N >= 4)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise StackError("src/dst must be same-shape Nx2 arrays")
    if len(src) < 4:
        raise StackError("a homography needs at least 4 correspondences")
    src_n, t_src = _normalise(src)
    dst_n, t_dst = _normalise(dst)
    rows = []
    for (x, y), (u, v) in zip(src_n, dst_n):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    try:
        _, singular, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    except np.linalg.LinAlgError:
        return None
    if singular[-2] <= 1e-12 * max(singular[0], 1.0):
        return None
    h = vt[-1].reshape(3, 3)
    matrix = np.linalg.inv(t_dst) @ h @ t_src
    if not np.all(np.isfinite(matrix)):
        return None
    if abs(matrix[2, 2]) < 1e-12:
        return None
    return matrix / matrix[2, 2]


def _inlier_mask(
    src: np.ndarray, dst: np.ndarray, matrix: np.ndarray, threshold: float
) -> np.ndarray:
    mapped = apply_homography(src, matrix)
    return np.linalg.norm(mapped - dst, axis=1) < float(threshold)


def _plausible(matrix: np.ndarray, image_shape: tuple[int, int]) -> bool:
    """Reject non-physical maps: w<=0 on a corner, extreme scale/rotation."""
    h, w = int(image_shape[0]), int(image_shape[1])
    corners = np.array(
        [[0.0, 0.0, 1.0], [w - 1.0, 0.0, 1.0],
         [0.0, h - 1.0, 1.0], [w - 1.0, h - 1.0, 1.0]]
    )
    weights = corners @ matrix[2]
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        return False
    centre = np.array([(w - 1.0) / 2.0, (h - 1.0) / 2.0, 1.0])
    base = matrix @ centre
    if abs(base[2]) < 1e-12:
        return False
    # Local Jacobian at the centre (projective derivative).
    linear = (matrix[:2, :2] * base[2] - np.outer(base[:2], matrix[2, :2])) / (
        base[2] * base[2]
    )
    det = float(np.linalg.det(linear))
    if not np.isfinite(det) or not 0.5 <= det <= 2.0:
        return False
    return True


def _correspondences(
    ref_stars: list[StarCandidate],
    mov_stars: list[StarCandidate],
    matches: list[TriangleMatch],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Same correspondence construction as the affine RANSAC (top 20)."""
    ref_pts: list[list[float]] = []
    mov_pts: list[list[float]] = []
    pair_ids: list[tuple[int, int]] = []
    groups: list[tuple[int, int]] = []
    start = 0
    for match in matches[:20]:
        ref_ids = match.ref_triangle.star_indices
        mov_ids = match.mov_triangle.star_indices
        for mov_perm in permutations(mov_ids):
            for ri, mi in zip(ref_ids, mov_perm):
                ref_pts.append([ref_stars[ri].x, ref_stars[ri].y])
                mov_pts.append([mov_stars[mi].x, mov_stars[mi].y])
                pair_ids.append((ri, mi))
            groups.append((start, start + 3))
            start += 3
    return (
        np.asarray(ref_pts, dtype=np.float64),
        np.asarray(mov_pts, dtype=np.float64),
        np.asarray(pair_ids, dtype=np.int64).reshape(-1, 2),
        groups,
    )


def estimate_homography_from_triangles(
    ref_stars: list[StarCandidate],
    mov_stars: list[StarCandidate],
    matches: list[TriangleMatch],
    image_shape: tuple[int, int],
    *,
    min_inliers: int = 6,
    ransac_iterations: int = 800,
    ransac_threshold: float = 2.0,
) -> tuple[np.ndarray | None, float, dict]:
    """RANSAC homography mapping moving stars -> reference stars.

    Returns ``(matrix_or_None, confidence, stats)``.  ``confidence`` is the
    fraction of unique star pairs that are inliers (same scale as
    ``compute_affine_transform``).
    """
    if len(matches) < 2:
        return None, 0.0, {"reason": "too_few_matches"}
    ref_pts, mov_pts, pair_ids, groups = _correspondences(
        ref_stars, mov_stars, matches
    )
    if len(groups) < 2:
        return None, 0.0, {"reason": "too_few_groups"}
    rng = np.random.default_rng(12345)
    best_inliers = 0
    best_unique = 0
    best_matrix = None
    for _ in range(int(ransac_iterations)):
        first, second = rng.integers(len(groups), size=2)
        if first == second:
            continue
        g0, g1 = groups[first]
        g2, g3 = groups[second]
        sample_ref = np.vstack((ref_pts[g0:g1], ref_pts[g2:g3]))
        sample_mov = np.vstack((mov_pts[g0:g1], mov_pts[g2:g3]))
        try:
            matrix = fit_homography_dlt(sample_mov, sample_ref)
        except StackError:
            continue
        if matrix is None or not _plausible(matrix, image_shape):
            continue
        mask = _inlier_mask(mov_pts, ref_pts, matrix, ransac_threshold)
        count = int(mask.sum())
        if count > best_inliers:
            best_inliers = count
            best_matrix = matrix
            best_unique = len(
                {(int(pair_ids[i, 0]), int(pair_ids[i, 1]))
                 for i in range(len(pair_ids)) if mask[i]}
            )
    if best_matrix is None or best_inliers < int(min_inliers):
        return None, 0.0, {"reason": "no_consensus", "inliers": best_inliers}
    mask = _inlier_mask(mov_pts, ref_pts, best_matrix, ransac_threshold)
    try:
        refined = fit_homography_dlt(mov_pts[mask], ref_pts[mask])
    except StackError:
        return None, 0.0, {"reason": "degenerate_inliers", "inliers": best_inliers}
    if refined is not None and _plausible(refined, image_shape):
        best_matrix = refined
    unique_total = len({(int(r), int(m)) for r, m in pair_ids}) or 1
    confidence = float(best_unique) / float(unique_total)
    return best_matrix, confidence, {
        "inliers": best_inliers,
        "unique_inliers": best_unique,
        "unique_total": unique_total,
    }


def estimate_homography_from_images(
    reference: np.ndarray,
    moving: np.ndarray,
    *,
    sigma: float = 2.0,
    threshold_factor: float = 5.0,
    min_separation: float = 10.0,
    max_stars: int = 100,
) -> tuple[np.ndarray | None, float, dict]:
    """Detect + triangle-match two 2-D images, then fit a homography."""
    ref_stars = detect_stars(
        reference, sigma=sigma, threshold_factor=threshold_factor,
        min_separation=min_separation, max_stars=max_stars,
    )
    mov_stars = detect_stars(
        moving, sigma=sigma, threshold_factor=threshold_factor,
        min_separation=min_separation, max_stars=max_stars,
    )
    if len(ref_stars) < 4 or len(mov_stars) < 4:
        return None, 0.0, {"reason": "too_few_stars",
                           "ref": len(ref_stars), "mov": len(mov_stars)}
    ref_tris = build_triangle_patterns(ref_stars)
    mov_tris = build_triangle_patterns(mov_stars)
    matches = match_triangles(ref_tris, mov_tris)
    matrix, confidence, stats = estimate_homography_from_triangles(
        ref_stars, mov_stars, matches, np.asarray(reference).shape[:2]
    )
    stats = {**stats, "ref_stars": len(ref_stars), "mov_stars": len(mov_stars),
             "matches": len(matches)}
    return matrix, confidence, stats
