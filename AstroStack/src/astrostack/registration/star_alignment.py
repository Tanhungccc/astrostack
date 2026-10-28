"""Star-based registration using triangle pattern matching.

Rotation/scale/shear invariant alignment by detecting bright stars,
building triangle patterns from triplets, matching triangles between
images, and computing affine transformations. Based on the approach
used in Siril's registration.c for complex transformations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import KDTree


@dataclass
class StarCandidate:
    """Detected star position and brightness."""

    x: float
    y: float
    intensity: float


@dataclass
class TrianglePattern:
    """Triangle built from three star positions."""

    star_indices: Tuple[int, int, int]
    side_ratios: Tuple[float, float]  # ratio of sorted sides (s1/s0, s2/s0)
    largest_angle: float
    centroid: Tuple[float, float]


@dataclass
class TriangleMatch:
    """Match between two triangle patterns in ref and mov images."""

    ref_triangle: TrianglePattern
    mov_triangle: TrianglePattern
    score: float


def detect_stars(
    img: np.ndarray,
    sigma: float = 2.0,
    threshold_factor: float = 5.0,
    min_separation: float = 10.0,
    max_stars: int = 100,
) -> List[StarCandidate]:
    """Detect bright stars in the image using local maxima above a threshold.

    Parameters
    ----------
    img : np.ndarray
        Input image (2D or 3D; luminance extracted from RGB).
    sigma : float
        Gaussian smoothing sigma to suppress noise.
    threshold_factor : float
        Stars are local maxima above mean + threshold_factor * std.
    min_separation : float
        Minimum pixel distance between detected stars.
    max_stars : int
        Retain at most this many brightest stars.

    Returns
    -------
    List[StarCandidate]
        Detected stars sorted by descending intensity.
    """
    img = np.asarray(img)
    if img.ndim == 3:
        # luminance
        img = img[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    img = img.astype(np.float64, copy=False)

    # Smooth image
    smoothed = ndimage.gaussian_filter(img, sigma=sigma)

    # Threshold above background
    mean_val = np.mean(smoothed)
    std_val = np.std(smoothed)
    threshold = mean_val + threshold_factor * std_val

    # Find local maxima above threshold
    local_max = ndimage.maximum_filter(smoothed, size=int(min_separation)) == smoothed
    above_threshold = smoothed > threshold
    mask = local_max & above_threshold

    y_coords, x_coords = np.nonzero(mask)
    intensities = smoothed[y_coords, x_coords]

    candidates = [
        StarCandidate(x=float(x), y=float(y), intensity=float(i))
        for x, y, i in zip(x_coords, y_coords, intensities)
    ]

    # Sort by brightness, keep top N
    candidates.sort(key=lambda s: s.intensity, reverse=True)
    return candidates[:max_stars]


def build_triangle_patterns(stars: List[StarCandidate], max_triangles: int = 500) -> List[TrianglePattern]:
    """Build triangle patterns from triplets of stars.

    Each triangle is characterized by side-length ratios and the largest
    angle, which are invariant to rotation/scale/translation.

    Parameters
    ----------
    stars : List[StarCandidate]
        Detected stars.
    max_triangles : int
        Limit the number of triangles built.

    Returns
    -------
    List[TrianglePattern]
        Triangle patterns, each referencing three star indices.
    """
    if len(stars) < 3:
        return []

    triangles = []
    n = len(stars)

    # Build triangles from brightest stars first
    # Siril typically uses triangles from the brightest 20-50 stars
    max_stars_for_triangles = min(n, 50)

    for i in range(max_stars_for_triangles):
        for j in range(i + 1, max_stars_for_triangles):
            for k in range(j + 1, max_stars_for_triangles):
                if len(triangles) >= max_triangles:
                    return triangles

                si, sj, sk = stars[i], stars[j], stars[k]

                # Compute side lengths
                d01 = np.hypot(si.x - sj.x, si.y - sj.y)
                d02 = np.hypot(si.x - sk.x, si.y - sk.y)
                d12 = np.hypot(sj.x - sk.x, sj.y - sk.y)

                sides = np.array([d01, d02, d12])
                sides_sorted = np.sort(sides)

                if sides_sorted[0] < 5.0:
                    # Degenerate triangle, skip
                    continue

                # Side ratios (invariant)
                ratio1 = sides_sorted[1] / sides_sorted[0]
                ratio2 = sides_sorted[2] / sides_sorted[0]

                # Compute largest angle using law of cosines
                a, b, c = sides_sorted
                cos_angle = (a ** 2 + b ** 2 - c ** 2) / (2 * a * b + 1e-12)
                cos_angle = np.clip(cos_angle, -1, 1)
                largest_angle = np.arccos(cos_angle)

                # Centroid
                cx = (si.x + sj.x + sk.x) / 3.0
                cy = (si.y + sj.y + sk.y) / 3.0

                triangles.append(
                    TrianglePattern(
                        star_indices=(i, j, k),
                        side_ratios=(ratio1, ratio2),
                        largest_angle=largest_angle,
                        centroid=(cx, cy),
                    )
                )

    return triangles


def match_triangles(
    ref_triangles: List[TrianglePattern],
    mov_triangles: List[TrianglePattern],
    ratio_tolerance: float = 0.05,
    angle_tolerance: float = 0.1,
) -> List[TriangleMatch]:
    """Match triangle patterns between reference and moving images.

    Parameters
    ----------
    ref_triangles : List[TrianglePattern]
        Triangles from the reference image.
    mov_triangles : List[TrianglePattern]
        Triangles from the moving image.
    ratio_tolerance : float
        Maximum fractional difference for side ratios to match.
    angle_tolerance : float
        Maximum angle difference (radians) for the largest angle to match.

    Returns
    -------
    List[TriangleMatch]
        List of matched triangle pairs, sorted by descending match score.
    """
    matches = []

    for ref_tri in ref_triangles:
        ref_r1, ref_r2 = ref_tri.side_ratios
        ref_angle = ref_tri.largest_angle

        for mov_tri in mov_triangles:
            mov_r1, mov_r2 = mov_tri.side_ratios
            mov_angle = mov_tri.largest_angle

            # Check side ratio similarity
            dr1 = abs(ref_r1 - mov_r1) / (ref_r1 + 1e-6)
            dr2 = abs(ref_r2 - mov_r2) / (ref_r2 + 1e-6)

            if dr1 > ratio_tolerance or dr2 > ratio_tolerance:
                continue

            # Check angle similarity
            dangle = abs(ref_angle - mov_angle)
            if dangle > angle_tolerance:
                continue

            # Score based on how closely they match
            score = 1.0 / (1.0 + dr1 + dr2 + dangle)
            matches.append(
                TriangleMatch(ref_triangle=ref_tri, mov_triangle=mov_tri, score=score)
            )

    matches.sort(key=lambda m: m.score, reverse=True)
    return matches


def compute_affine_transform(
    ref_stars: List[StarCandidate],
    mov_stars: List[StarCandidate],
    matches: List[TriangleMatch],
    min_inliers: int = 4,
    ransac_iterations: int = 500,
    ransac_threshold: float = 2.0,
) -> Tuple[np.ndarray | None, float]:
    """Compute affine transformation from matched triangles using RANSAC.

    Parameters
    ----------
    ref_stars : List[StarCandidate]
        Stars in the reference image.
    mov_stars : List[StarCandidate]
        Stars in the moving image.
    matches : List[TriangleMatch]
        Triangle matches from ``match_triangles``.
    min_inliers : int
        Minimum inliers required for a valid transform.
    ransac_iterations : int
        Number of RANSAC iterations.
    ransac_threshold : float
        Inlier distance threshold (pixels).

    Returns
    -------
    transformation_matrix : np.ndarray or None
        3x3 affine transformation matrix in homogeneous coordinates, or
        None if no robust transform could be found.
    confidence : float
        Fraction of inlier matches [0, 1].
    """
    if len(matches) < min_inliers:
        return None, 0.0

    # Build correspondences from triangle vertices
    ref_pts = []
    mov_pts = []

    for match in matches[:50]:  # use top 50 matches to avoid combinatorial explosion
        ref_tri = match.ref_triangle
        mov_tri = match.mov_triangle

        for ri, mi in zip(ref_tri.star_indices, mov_tri.star_indices):
            ref_star = ref_stars[ri]
            mov_star = mov_stars[mi]
            ref_pts.append([ref_star.x, ref_star.y])
            mov_pts.append([mov_star.x, mov_star.y])

    ref_pts = np.array(ref_pts, dtype=np.float64)
    mov_pts = np.array(mov_pts, dtype=np.float64)

    # RANSAC to find best affine transform
    best_inliers = 0
    best_matrix = None

    for _ in range(ransac_iterations):
        # Sample 3 correspondences (minimum for affine)
        if len(ref_pts) < 3:
            break
        sample_idx = np.random.choice(len(ref_pts), size=3, replace=False)
        ref_sample = ref_pts[sample_idx]
        mov_sample = mov_pts[sample_idx]

        # Solve for affine transform
        matrix = _estimate_affine_from_points(ref_sample, mov_sample)
        if matrix is None:
            continue

        # Count inliers
        mov_transformed = _apply_affine_to_points(mov_pts, matrix)
        distances = np.linalg.norm(mov_transformed - ref_pts, axis=1)
        inliers = distances < ransac_threshold
        num_inliers = np.sum(inliers)

        if num_inliers > best_inliers:
            best_inliers = num_inliers
            best_matrix = matrix

    if best_matrix is None or best_inliers < min_inliers:
        return None, 0.0

    # Refine with all inliers
    mov_transformed = _apply_affine_to_points(mov_pts, best_matrix)
    distances = np.linalg.norm(mov_transformed - ref_pts, axis=1)
    inlier_mask = distances < ransac_threshold

    ref_inliers = ref_pts[inlier_mask]
    mov_inliers = mov_pts[inlier_mask]

    refined_matrix = _estimate_affine_from_points(ref_inliers, mov_inliers)
    if refined_matrix is None:
        refined_matrix = best_matrix

    confidence = float(best_inliers) / len(ref_pts)
    return refined_matrix, confidence


def _estimate_affine_from_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Estimate 2D affine transformation that maps src points to dst points.

    Returns a 3x3 homogeneous matrix:
        [a  b  tx]
        [c  d  ty]
        [0  0   1]

    src and dst should have shape (N, 2) with N >= 3.
    """
    if len(src) < 3:
        return None

    # Build linear system: [x y 1] @ A = [x' y']
    # A = [a c tx; b d ty]' (2x3)
    ones = np.ones((len(src), 1), dtype=np.float64)
    A = np.hstack([src, ones])

    # Solve for each output dimension
    try:
        params_x, *_ = np.linalg.lstsq(A, dst[:, 0], rcond=None)
        params_y, *_ = np.linalg.lstsq(A, dst[:, 1], rcond=None)
    except np.linalg.LinAlgError:
        return None

    # Build 3x3 matrix
    matrix = np.array(
        [
            [params_x[0], params_x[1], params_x[2]],
            [params_y[0], params_y[1], params_y[2]],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    return matrix


def _apply_affine_to_points(pts: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 3x3 affine transform to (N, 2) points."""
    ones = np.ones((len(pts), 1), dtype=pts.dtype)
    pts_hom = np.hstack([pts, ones])
    transformed = pts_hom @ matrix.T
    return transformed[:, :2]
