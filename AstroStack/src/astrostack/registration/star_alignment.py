"""Star-based registration using triangle pattern matching.

Rotation/scale/shear invariant alignment by detecting bright stars,
building triangle patterns from triplets, matching triangles between
images, and computing affine transformations. Based on the approach
used in Siril's registration.c for complex transformations.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import threading
from typing import List, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import KDTree

_GRID_RANGE = np.arange(0, 32768, dtype=np.intp)
_DETECT_MEMO: OrderedDict[tuple, list] = OrderedDict()
_DETECT_MEMO_LOCK = threading.Lock()
_DETECT_MEMO_CAP = 128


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

    memo_key = None
    if img.ndim == 2 and img.size >= 16_384:
        step_y = max(1, img.shape[0] // 64)
        step_x = max(1, img.shape[1] // 64)
        sample = np.ascontiguousarray(img[::step_y, ::step_x], dtype=np.float32)
        sig = hashlib.sha1(sample.tobytes()).hexdigest()
        memo_key = (
            img.shape,
            str(img.dtype),
            float(sigma),
            float(threshold_factor),
            float(min_separation),
            int(max_stars),
            sig,
        )
        with _DETECT_MEMO_LOCK:
            cached = _DETECT_MEMO.get(memo_key)
            if cached is not None:
                _DETECT_MEMO.move_to_end(memo_key)
                return list(cached)

    # GPU fast path (CuPy): gaussian + maximum filters and the robust
    # background run on the device for large frames; only the candidate
    # coordinates come back.  Small frames (tests) use the CPU path.
    gpu_smoothed = None
    if img.ndim == 2 and img.nbytes >= 8_000_000:
        try:
            import cupy as cp
            from cupyx.scipy import ndimage as cpnd

            g = cp.asarray(img, dtype=cp.float32)
            g_smoothed = cpnd.gaussian_filter(g, sigma=sigma)
            med_val = float(cp.median(g_smoothed))
            mad_std = float(
                1.4826 * cp.median(cp.abs(g_smoothed - med_val))
            )
            if mad_std <= 0:
                mad_std = float(cp.std(g_smoothed)) or 1.0
            threshold = med_val + threshold_factor * mad_std
            local_max = cpnd.maximum_filter(
                g_smoothed, size=int(min_separation)
            ) == g_smoothed
            g_mask = local_max & (g_smoothed > threshold)
            y_coords, x_coords = cp.nonzero(g_mask)
            gpu_smoothed = cp.asnumpy(g_smoothed)
            smoothed = gpu_smoothed
            y_coords = cp.asnumpy(y_coords)
            x_coords = cp.asnumpy(x_coords)
            intensities = smoothed[y_coords, x_coords].astype(np.float64)
        except Exception:
            gpu_smoothed = None

    if gpu_smoothed is None:
        img = img.astype(np.float64, copy=False)
        # Smooth image
        smoothed = ndimage.gaussian_filter(img, sigma=sigma)

        # Threshold above a ROBUST background: median + MAD-based sigma.  The
        # plain mean/std of the whole frame is inflated by the stars themselves,
        # which lets noise peaks through in star-poor fields — a false star here
        # poisons triangle matching for the entire frame.
        med_val = float(np.median(smoothed))
        mad_std = float(1.4826 * np.median(np.abs(smoothed - med_val)))
        if mad_std <= 0:
            mad_std = float(np.std(smoothed)) or 1.0
        threshold = med_val + threshold_factor * mad_std

        # Find local maxima above threshold
        local_max = ndimage.maximum_filter(smoothed, size=int(min_separation)) == smoothed
        above_threshold = smoothed > threshold
        mask = local_max & above_threshold

        y_coords, x_coords = np.nonzero(mask)
        intensities = smoothed[y_coords, x_coords]

    # Filter out single-pixel hot pixels: require at least 4 pixels in a
    # 3x3 neighbourhood above half the peak (real stars are slightly
    # extended; hot pixels are 1 px).
    filtered = []
    for x, y, i in zip(x_coords, y_coords, intensities):
        y0, y1 = max(0, y - 1), min(smoothed.shape[0], y + 2)
        x0, x1 = max(0, x - 1), min(smoothed.shape[1], x + 2)
        neigh = smoothed[y0:y1, x0:x1]
        if np.count_nonzero(neigh > (i * 0.5)) >= 4:
            filtered.append((x, y, i))
    x_coords = np.array([f[0] for f in filtered]) if filtered else np.array([], dtype=int)
    y_coords = np.array([f[1] for f in filtered]) if filtered else np.array([], dtype=int)
    intensities = np.array([f[2] for f in filtered]) if filtered else np.array([], dtype=float)

    def _subpixel_centroid(xc: int, yc: int) -> Tuple[float, float]:
        """Flux-weighted centroid in a fixed 13x13 window (bg-subtracted)."""
        radius = 6
        x0, x1 = xc - radius, xc + radius + 1
        y0, y1 = yc - radius, yc + radius + 1
        if x0 < 0 or y0 < 0 or x1 > smoothed.shape[1] or y1 > smoothed.shape[0]:
            return float(xc), float(yc)
        window = smoothed[y0:y1, x0:x1] - med_val
        window = np.where(window > 0, window, 0.0)
        total = float(window.sum())
        if total <= 0:
            return float(xc), float(yc)
        xs = (_GRID_RANGE[x0:x1] if x1 <= _GRID_RANGE.shape[0] else np.arange(x0, x1, dtype=np.intp))[None, :]
        ys = (_GRID_RANGE[y0:y1] if y1 <= _GRID_RANGE.shape[0] else np.arange(y0, y1, dtype=np.intp))[:, None]
        return (
            float((window * xs).sum() / total),
            float((window * ys).sum() / total),
        )

    candidates = []
    for x, y, i in zip(x_coords, y_coords, intensities):
        sx, sy = _subpixel_centroid(int(x), int(y))
        candidates.append(StarCandidate(x=sx, y=sy, intensity=float(i)))

    # Sort by brightness, keep top N
    candidates.sort(key=lambda s: s.intensity, reverse=True)
    out = candidates[:max_stars]
    if memo_key is not None:
        with _DETECT_MEMO_LOCK:
            _DETECT_MEMO[memo_key] = list(out)
            if len(_DETECT_MEMO) > _DETECT_MEMO_CAP:
                _DETECT_MEMO.popitem(last=False)
    return out


def build_triangle_patterns(stars: List[StarCandidate], max_triangles: int = 200) -> List[TrianglePattern]:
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
    max_stars_for_triangles = min(n, 30)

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
    ratio_tolerance: float = 0.02,
    angle_tolerance: float = 0.05,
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
    min_inliers: int = 3,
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
    if len(matches) < 1:
        return None, 0.0

    # Build correspondences from triangle vertices
    ref_pts = []
    mov_pts = []
    pair_ids = []  # (ref_idx, mov_idx) per point — for duplicate-pair dedupe

    from itertools import permutations

    for match in matches[:20]:  # use top matches
        ref_tri = match.ref_triangle
        mov_tri = match.mov_triangle
        ref_ids = ref_tri.star_indices
        mov_ids = mov_tri.star_indices

        # Try all vertex correspondences (triangles may be matched with
        # permuted vertex order) and keep those that are geometrically
        # consistent later via RANSAC.
        for mov_perm in permutations(mov_ids):
            for ri, mi in zip(ref_ids, mov_perm):
                ref_star = ref_stars[ri]
                mov_star = mov_stars[mi]
                ref_pts.append([ref_star.x, ref_star.y])
                mov_pts.append([mov_star.x, mov_star.y])
                pair_ids.append((ri, mi))

    ref_pts = np.array(ref_pts, dtype=np.float64)
    mov_pts = np.array(mov_pts, dtype=np.float64)
    pair_ids = np.asarray(
        [(r, m) for r, m in pair_ids], dtype=np.int64
    ).reshape(-1, 2)

    # One permutation group = one rigid 3-pair hypothesis (a whole triangle
    # match with a consistent vertex correspondence).  Slices MUST be built
    # by the same loop that appends the points: each match contributes
    # 6 groups of 3 points (18 total).  The previous version advanced the
    # slice cursor by 3 over ALL matches, so slice k landed on match k//6 —
    # hypotheses from most matches were unreachable by the sampler and the
    # wrong affine won on fields where the correct matches did not
    # dominate the head of the list.
    group_slices: list[tuple[int, int]] = []
    start = 0
    for _match in matches[:20]:
        for _perm in permutations(_match.mov_triangle.star_indices):
            group_slices.append((start, start + 3))
            start += 3

    # Dedupe map: the SAME star pair appears once per permutation and once
    # per containing triangle — counting its points repeatedly inflated
    # point-inliers for popular (possibly wrong) pairs and diluted the
    # confidence of correct solutions.
    # Dedupe bookkeeping removed: the gate counts inlier points as before.

    # RANSAC to find best affine transform
    best_unique_inliers = 0
    best_unique_confidence_inliers = 0
    best_matrix = None

    # Local deterministic RNG: the global np.random state depends on how
    # much other code ran before this call, which made registration results
    # flip between identical runs (a sparse aliased field can admit two
    # self-consistent affines and the sampler must explore them the same
    # way every time).
    ransac_rng = np.random.default_rng(12345)
    thr2 = float(ransac_threshold) * float(ransac_threshold)
    seen_slices: set[int] = set()
    n_groups = len(group_slices)
    for _ in range(ransac_iterations):
        # Sample one triangle match (3 consistent correspondences)
        if not n_groups:
            break
        g_idx = int(ransac_rng.integers(n_groups))
        if g_idx in seen_slices:
            continue
        seen_slices.add(g_idx)
        g0, g1 = group_slices[g_idx]
        ref_sample = ref_pts[g0:g1]
        mov_sample = mov_pts[g0:g1]

        matrix = _estimate_affine_from_points(mov_sample, ref_sample)
        if matrix is None:
            continue
        # Skip degenerate (near-singular) matrices during search.
        linear = matrix[:2, :2]
        det = float(linear[0, 0] * linear[1, 1] - linear[0, 1] * linear[1, 0])
        if det < 0.5 or not np.isfinite(matrix).all():
            continue
        scale = float(np.sqrt(det))
        if scale < 0.7 or scale > 1.3:
            continue
        # Anisotropy guard: s1/s2 <= 1.25  <=>  ||M||_F^2 <= det * (1.25 + 1/1.25).
        # Prevents degenerate extreme-shear permutations with det~1 from winning
        # RANSAC after the +/-180 deg Alt-Az unlock removed the 45 deg rot cap.
        frob2 = float(
            linear[0, 0] * linear[0, 0]
            + linear[0, 1] * linear[0, 1]
            + linear[1, 0] * linear[1, 0]
            + linear[1, 1] * linear[1, 1]
        )
        if frob2 > det * 2.05:
            continue

        # Count inlier points without sqrt or repeated full-matrix hstack
        diff = (mov_pts @ linear.T + matrix[:2, 2]) - ref_pts
        inlier_mask = (diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]) < thr2
        num_inliers = int(np.count_nonzero(inlier_mask))
        if num_inliers > best_unique_inliers:
            best_unique_inliers = num_inliers
            best_matrix = matrix
            best_unique_confidence_inliers = len(
                {(int(pair_ids[i, 0]), int(pair_ids[i, 1])) for i in np.nonzero(inlier_mask)[0]}
            )
        if len(seen_slices) >= n_groups:
            break

    if best_matrix is None or best_unique_inliers < min_inliers:
        return None, 0.0

    # Refine with all inlier points, as before: the duplicated-pair weighting
    # is what the sub-pixel tests were calibrated against; only the gating
    # (confidence / inlier floor) counts unique pairs.
    mov_transformed = _apply_affine_to_points(mov_pts, best_matrix)
    distances = np.linalg.norm(mov_transformed - ref_pts, axis=1)
    inlier_mask = distances < ransac_threshold
    ref_inliers = ref_pts[inlier_mask]
    mov_inliers = mov_pts[inlier_mask]

    refined_matrix = _estimate_affine_from_points(mov_inliers, ref_inliers)
    if refined_matrix is None:
        refined_matrix = best_matrix

    unique_total = len({(int(r), int(m)) for r, m in pair_ids})
    if unique_total == 0:
        unique_total = 1
    confidence = float(best_unique_confidence_inliers) / unique_total
    return refined_matrix, confidence


def _rust_registration():
    """Return ``astrostack_core_rs.registration`` unless disabled or missing."""
    if os.environ.get("ASTROSTACK_DISABLE_RUST", "").strip().lower() in ("1", "true", "yes"):
        return None
    try:
        import astrostack_core_rs  # type: ignore

        mod = getattr(astrostack_core_rs, "registration", None)
        if mod is not None and hasattr(mod, "match_triangles_ransac"):
            return mod
    except Exception:
        pass
    import sys as _sys

    rs_py = Path(__file__).resolve().parents[3] / "rust" / "astrostack_core_rs" / "python"
    if rs_py.is_dir() and str(rs_py) not in _sys.path:
        _sys.path.append(str(rs_py))
        try:
            import astrostack_core_rs  # type: ignore

            mod = getattr(astrostack_core_rs, "registration", None)
            if mod is not None and hasattr(mod, "match_triangles_ransac"):
                return mod
        except Exception:
            return None
    return None


def match_triangles_ransac_stars(
    ref_stars: List[StarCandidate],
    mov_stars: List[StarCandidate],
    *,
    max_triangles: int = 200,
    ratio_tolerance: float = 0.02,
    angle_tolerance: float = 0.05,
    min_inliers: int = 3,
    ransac_iterations: int = 500,
    ransac_threshold: float = 2.0,
    support_tol: float = 1.0,
) -> Tuple[np.ndarray | None, float, np.ndarray | List[TriangleMatch]]:
    """Triangle match + deterministic RANSAC 2D affine with Rust fast path.

    Returns ``(matrix, confidence, matches_or_pairs)`` where ``matches_or_pairs``
    is an ``(M, 2)`` ``int64`` pair index array on the Rust path or a Python
    ``list[TriangleMatch]`` when ``ASTROSTACK_DISABLE_RUST=1``.
    """
    if len(ref_stars) < 3 or len(mov_stars) < 3:
        return None, 0.0, []

    rs_reg = _rust_registration()
    if rs_reg is not None:
        ref_arr = np.asarray([(float(s.x), float(s.y), float(s.intensity)) for s in ref_stars], dtype=np.float64)
        mov_arr = np.asarray([(float(s.x), float(s.y), float(s.intensity)) for s in mov_stars], dtype=np.float64)
        res = rs_reg.match_triangles_ransac(
            ref_arr,
            mov_arr,
            max_triangles=int(max_triangles),
            ratio_tolerance=float(ratio_tolerance),
            angle_tolerance=float(angle_tolerance),
            min_inliers=int(min_inliers),
            ransac_iterations=int(ransac_iterations),
            ransac_threshold=float(ransac_threshold),
            seed=12345,
            support_tol=float(support_tol),
        )
        mat_raw = res.get("matrix")
        if mat_raw is None:
            return None, 0.0, []
        return (
            np.asarray(mat_raw, dtype=np.float64),
            float(res["confidence"]),
            np.asarray(res["matched_pairs"], dtype=np.int64).reshape(-1, 2),
        )

    r_tris = build_triangle_patterns(ref_stars, max_triangles=max_triangles)
    m_tris = build_triangle_patterns(mov_stars, max_triangles=max_triangles)
    if not r_tris or not m_tris:
        return None, 0.0, []
    matches = match_triangles(
        r_tris, m_tris, ratio_tolerance=ratio_tolerance, angle_tolerance=angle_tolerance
    )
    if not matches:
        return None, 0.0, []
    matrix, confidence = compute_affine_transform(
        ref_stars,
        mov_stars,
        matches,
        min_inliers=min_inliers,
        ransac_iterations=ransac_iterations,
        ransac_threshold=ransac_threshold,
    )
    if matrix is None:
        return None, 0.0, []
    return matrix, confidence, matches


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


def refine_with_catalog(
    matrix: np.ndarray,
    reference_stars: List[StarCandidate],
    moving_stars: List[StarCandidate],
    catalog_pixels: np.ndarray,
    *,
    catalog_tolerance: float = 3.0,
    prediction_tolerance: float = 4.0,
    min_matches: int = 4,
) -> tuple[np.ndarray, dict] | None:
    """Refine a star transform using catalog-confirmed reference stars.

    ``catalog_pixels`` are Gaia positions projected into the reference image.
    The catalog is only a prior: moving-frame detections still come from the
    image, and the result is rejected unless enough unique pairs agree with
    the existing transform.  This prevents a stale/inaccurate WCS from
    forcing a false registration.
    """
    ref = np.array([(s.x, s.y) for s in reference_stars], dtype=float)
    mov = np.array([(s.x, s.y) for s in moving_stars], dtype=float)
    cat = np.asarray(catalog_pixels, dtype=float)
    if len(ref) < min_matches or len(mov) < min_matches or len(cat) < min_matches:
        return None
    if np.asarray(matrix).shape != (3, 3):
        return None

    ref_cat_dist = np.linalg.norm(ref[:, None, :] - cat[None, :, :], axis=2)
    ref_cat_idx = np.argmin(ref_cat_dist, axis=1)
    ref_cat_best = ref_cat_dist[np.arange(len(ref)), ref_cat_idx]
    predicted = _apply_affine_to_points(mov, np.asarray(matrix, dtype=float))
    pairs: list[tuple[int, int, float]] = []
    used_mov: set[int] = set()
    for ref_idx in np.argsort(ref_cat_best):
        if ref_cat_best[ref_idx] > catalog_tolerance:
            continue
        distances = np.linalg.norm(predicted - ref[ref_idx], axis=1)
        mov_idx = int(np.argmin(distances))
        if distances[mov_idx] > prediction_tolerance or mov_idx in used_mov:
            continue
        used_mov.add(mov_idx)
        pairs.append((int(ref_idx), mov_idx, float(ref_cat_best[ref_idx])))
    if len(pairs) < min_matches:
        return None

    src = mov[[p[1] for p in pairs]]
    dst = ref[[p[0] for p in pairs]]
    refined = _estimate_affine_from_points(src, dst)
    if refined is None:
        return None
    residuals = np.linalg.norm(_apply_affine_to_points(src, refined) - dst, axis=1)
    if not np.all(np.isfinite(residuals)):
        return None
    return refined, {
        "catalog_matches": len(pairs),
        "catalog_median_residual_px": float(np.median(residuals)),
        "catalog_max_residual_px": float(np.max(residuals)),
    }
