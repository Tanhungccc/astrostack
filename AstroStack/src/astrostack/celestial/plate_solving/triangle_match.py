"""Bounded similar-triangle matcher — tolerant plate solve (card 43).

Clean reimplementation of the Groth-1986-style triangle pattern match that
Siril drives through Michael Richmond's ``match`` package
(``registration/matching/match.c``, GPL — referenced for behaviour only, no
code copied; card 41 §2.2).  Where the quad-hash matcher needs matching
neighbourhood depth on density-matched anchor boxes (and therefore a good
seed/framing), this matcher is translation-invariant from the start:

- top-N brightest on each side (no anchor scan, no density ladder),
- mirror-invariant side-ratio triangle signatures (flip needs no separate
  scan branch — the similarity fit decides handedness),
- hypothesis = similarity transform (translation + rotation + uniform scale
  + optional reflection) fitted exactly by centered Procrustes,
- mandatory cross-check gate over the FULL detected list and FULL cone
  catalog before any solution is trusted (the NGC 7023 false 24"/px
  solution passed with 3/3176 matches — this gate makes that impossible),
- scale gate against the seed scale (±20 %, card 34 contract),
- bounded iterative recentering (Siril astrometry_solver.c:1478).

Offline: the catalog is caller-injected (L0/L1/L2 sources); no network.
Every failure raises :class:`~astrostack.errors.WCSBootstrapError` with a
typed reason — no silent fallback (doctrine 26 §5).

References: Groth 1986 PASP 98 (triangle pattern matching); Valdes et al.
1995; Richmond match.c via Siril (card 41); research card
``reports/research_20261106/43_research_card_b2_triangle_matcher.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import math

import numpy as np
from astropy.wcs import WCS

from astrostack.errors import WCSBootstrapError
from .triangle import PlateMatch, PlateSolution

__all__ = ["TriangleMatchParams", "solve_from_pixels_triangle", "solve_plate_triangle"]


@dataclass(frozen=True)
class TriangleMatchParams:
    """Frozen parameter bundle (card 43 §2 — every default has a source)."""

    n_bright: int = 60  # AT_MATCH_CATALOG_NBRIGHT, astrometry_solver.h:10
    tri_tolerance: float = 0.03  # ratio-space tolerance (card §2, test-swept)
    min_hypothesis_matches: int = 6  # AT_MATCH_STARTN_LINEAR=6, atpmatch.h:97
    match_radius_arcsec: float = 12.0  # legacy triangle-solver tolerance
    min_cross_matches: int = 8  # NGC 7023 false solution had 3 — must be blocked
    cross_min_ratio: float = 0.10  # false-solution ratio was 3/3176 ≈ 0.001
    median_residual_factor: float = 2.0  # × solved scale (centroid budget)
    scale_tolerance: float = 0.20  # seed scale ±20 % (card 34 task item 2)
    scale_abs_bounds: tuple[float, float] = (0.2, 20.0)  # "/px, no-seed optics range
    recenter_max: int = 5  # Siril max_trials, astrometry_solver.c:1478
    conv_tolerance_arcsec: float = 2.0  # Siril CONV_TOLERANCE equivalent
    refine_iters: int = 3  # LSQ + re-match rounds on the inlier set
    max_candidates: int = 200  # cap on grid-hash candidate pairs (card §6)
    min_side_frac: float = 0.05  # drop triangles with shortest side < frac×diag
    pool_order: str = "brightest"  # or "raw" (pack rows = spatial level-8 tiles)
    max_stars: int = 500  # detection budget for solve_plate_triangle


def _triangles_with_sides(
    points: np.ndarray, min_side_frac: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Triangle signatures with their vertex ids, fully vectorised.

    Returns ``(ids (T,3), sigs (T,2))`` where sig = (b/a, c/a) for sorted
    sides a<=b<=c — mirror-invariant (card 43 §1.2).  Same vectorised trick
    as ``triangle.py::_triangles`` (~60 ms for 34k triangles).

    ``min_side_frac`` drops triangles whose shortest side is below that
    fraction of the point-set diagonal: with 60 random points the sub-5 %
    triangles dominate C(60,3) = 34k and flood the tolerance bins with
    degenerate near-similar signatures (measured: 9.1 M candidate pairs at
    tolerance 0.03 — card 43 §6).  Global hypotheses live on large
    triangles, so the filter keeps the discriminative subset.
    """
    from itertools import combinations

    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return np.empty((0, 3), np.int64), np.empty((0, 2), np.float64)
    tri = np.fromiter(
        (t for t in combinations(range(len(pts)), 3)),
        dtype=np.dtype((np.int64, 3)),
    )
    verts = pts[tri]  # (T,3,2)
    seg = np.roll(verts, -1, axis=1) - verts  # edge v_j -> v_{j+1}
    dist = np.sqrt((seg**2).sum(axis=2))  # (T,3) edge lengths
    sides = np.sort(dist, axis=1)
    ok = sides[:, 0] > 0
    if min_side_frac > 0:
        extent = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        ok &= sides[:, 0] >= min_side_frac * extent
    sigs = np.stack([sides[ok, 1] / sides[ok, 0], sides[ok, 2] / sides[ok, 0]], axis=1)
    return tri[ok], sigs


def _candidate_triangle_pairs(
    img_sigs: np.ndarray, cat_sigs: np.ndarray, tolerance: float, max_candidates: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # CAP-EXCEED(function>80): the chunked searchsorted join keeps the
    # 3x3 bin probe, the ragged gather and the running top-K bookkeeping in
    # ONE loop so the memory bound (O(chunk pairs + 4x max_candidates)) is
    # auditable against the measured OOM at dense signature bins (card 43
    # §6: unbounded gather OOM'd at ~78 G potential pairs).
    """Vectorised grid-hash signature match (bin keys + searchsorted join).

    Both signature sets are binned at ``tolerance``; a candidate pair needs
    bin distance ≤1 on both signature axes (3×3 probe).  The join runs in
    bounded-memory chunks with a running top-K, so dense signature bins
    (e.g. a 100-star catalog at tolerance 0.03) cannot OOM.  Returns
    ``(img_idx, cat_idx, error)`` arrays, best-error-first, capped at
    ``max_candidates``.
    """
    bin_size = max(tolerance, 1e-3)
    if len(img_sigs) == 0 or len(cat_sigs) == 0:
        empty = np.empty(0, np.int64)
        return empty, empty, np.empty(0, np.float64)
    ib = np.floor(img_sigs / bin_size).astype(np.int64)
    cb = np.floor(cat_sigs / bin_size).astype(np.int64)
    # Linear bin key with a shared offset so keys are non-negative.
    lo = min(int(ib.min()), int(cb.min())) - 1
    span = max(int(ib.max()), int(cb.max())) - lo + 2

    def key(bx: np.ndarray, by: np.ndarray) -> np.ndarray:
        return (bx - lo) * span + (by - lo)

    cat_key = key(cb[:, 0], cb[:, 1])
    order = np.argsort(cat_key, kind="stable")
    sorted_cat_key = cat_key[order]

    offsets = [(dbx, dby) for dbx in (-1, 0, 1) for dby in (-1, 0, 1)]
    chunk = 4096
    img_acc: list[np.ndarray] = []
    cat_acc: list[np.ndarray] = []
    err_acc: list[np.ndarray] = []
    acc_limit = 4 * max(1, max_candidates)

    def _gather(img_lo: int, img_hi: int) -> None:
        ib_c = ib[img_lo:img_hi]
        c_parts: list[np.ndarray] = []
        i_parts: list[np.ndarray] = []
        for dbx, dby in offsets:
            target = key(ib_c[:, 0] + dbx, ib_c[:, 1] + dby)
            lo_i = np.searchsorted(sorted_cat_key, target, side="left")
            hi_i = np.searchsorted(sorted_cat_key, target, side="right")
            counts = hi_i - lo_i
            total = int(counts.sum())
            if total == 0:
                continue
            img_rep = np.repeat(np.arange(img_lo, img_hi, dtype=np.int64), counts)
            starts = np.cumsum(counts) - counts
            within = np.arange(total, dtype=np.int64) - np.repeat(starts, counts)
            cat_rep = order[np.repeat(lo_i, counts) + within]
            i_parts.append(img_rep)
            c_parts.append(cat_rep)
        if not i_parts:
            return
        img_idx_c = np.concatenate(i_parts)
        cat_idx_c = np.concatenate(c_parts)
        denom = np.maximum(np.abs(cat_sigs[cat_idx_c]).max(axis=1), 1e-9)
        error_c = np.abs(img_sigs[img_idx_c] - cat_sigs[cat_idx_c]).max(axis=1) / denom
        keep = error_c <= tolerance
        if not np.any(keep):
            return
        img_acc.append(img_idx_c[keep])
        cat_acc.append(cat_idx_c[keep])
        err_acc.append(error_c[keep])

    for start in range(0, len(ib), chunk):
        _gather(start, min(start + chunk, len(ib)))
        if img_acc:
            n_acc = sum(len(a) for a in img_acc)
            if n_acc > acc_limit:
                # Running top-K: merge and truncate to the global best-so-far.
                img_all = np.concatenate(img_acc)
                cat_all = np.concatenate(cat_acc)
                err_all = np.concatenate(err_acc)
                top = np.argpartition(err_all, max_candidates)[: max_candidates]
                img_acc, cat_acc, err_acc = (
                    [img_all[top]], [cat_all[top]], [err_all[top]]
                )
    if not img_acc:
        empty = np.empty(0, np.int64)
        return empty, empty, np.empty(0, np.float64)
    img_idx = np.concatenate(img_acc)
    cat_idx = np.concatenate(cat_acc)
    error = np.concatenate(err_acc)
    if len(error) > max_candidates:
        top = np.argpartition(error, max_candidates)[:max_candidates]
        img_idx, cat_idx, error = img_idx[top], cat_idx[top], error[top]
    sort_idx = np.argsort(error, kind="stable")
    return img_idx[sort_idx], cat_idx[sort_idx], error[sort_idx]


def fit_similarity(src_xy: np.ndarray, dst_xy: np.ndarray) -> np.ndarray:
    """Best similarity transform src->dst (translation+rotation+scale+flip).

    Centered Procrustes: solve ``dst ≈ s·R·src + t`` with R orthogonal
    (det ±1 allowed — reflection is a legitimate plate model, card 43 §1.4).
    Returns the 2x3 matrix ``[[a, b, tx], [c, d, ty]]``.
    """
    src = np.asarray(src_xy, dtype=np.float64)
    dst = np.asarray(dst_xy, dtype=np.float64)
    if len(src) < 2:
        raise ValueError("similarity fit needs at least 2 point pairs")
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src0 = src - src_mean
    dst0 = dst - dst_mean
    cov = dst0.T @ src0  # 2x2
    u, _s, vt = np.linalg.svd(cov)
    rot = u @ vt
    denom = max(float((src0**2).sum()), 1e-12)
    scale = float((dst0 * (src0 @ rot.T)).sum() / denom)
    if not np.isfinite(scale) or abs(scale) < 1e-12:
        raise ValueError("degenerate similarity fit (zero scale)")
    t = dst_mean - scale * (rot @ src_mean)
    return np.array(
        [[scale * rot[0, 0], scale * rot[0, 1], t[0]],
         [scale * rot[1, 0], scale * rot[1, 1], t[1]]],
        dtype=np.float64,
    )


def _apply_similarity(transform: np.ndarray, xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    return xy @ transform[:, :2].T + transform[:, 2]


def _inlier_matches(
    transform: np.ndarray,
    img_xy: np.ndarray,
    cat_xy: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-catalog correspondences within ``radius`` (tangent units).

    Returns ``(img_idx, cat_idx)`` for the matched subset (each image star
    matches at most its nearest catalog star; ambiguous duplicates are
    re-resolved by the LSQ refit rounds, card 43 §1.6).
    """
    predicted = _apply_similarity(transform, img_xy)
    dists = np.linalg.norm(predicted[:, None, :] - cat_xy[None, :, :], axis=2)
    nearest = np.argmin(dists, axis=1)
    residuals = dists[np.arange(len(img_xy)), nearest]
    keep = residuals <= radius
    return np.nonzero(keep)[0], nearest[keep]


def _refine(
    transform: np.ndarray,
    img_xy: np.ndarray,
    cat_xy: np.ndarray,
    radius: float,
    iters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """LSQ similarity on the inlier set, re-matched up to ``iters`` rounds.

    Returns ``(transform, img_idx, cat_idx, rms)`` of the final fit.
    """
    img_idx, cat_idx = _inlier_matches(transform, img_xy, cat_xy, radius)
    if len(img_idx) < 2:
        return transform, img_idx, cat_idx, float("inf")
    rms = float("inf")
    for _ in range(max(1, iters)):
        try:
            transform = fit_similarity(img_xy[img_idx], cat_xy[cat_idx])
        except ValueError:
            break
        img_idx, cat_idx = _inlier_matches(transform, img_xy, cat_xy, radius)
        if len(img_idx) < 2:
            break
        residuals = np.linalg.norm(
            _apply_similarity(transform, img_xy[img_idx]) - cat_xy[cat_idx], axis=1
        )
        rms = float(np.sqrt(np.mean(residuals**2)))
    return transform, img_idx, cat_idx, rms


def _tangent_arcsec(
    ra: np.ndarray, dec: np.ndarray, ra0: float, dec0: float
) -> np.ndarray:
    """Linear tangent-plane standard coordinates around the seed (arcsec)."""
    dra = (np.asarray(ra, dtype=np.float64) - ra0 + 180.0) % 360.0 - 180.0
    cos_dec = max(math.cos(math.radians(dec0)), 1e-6)
    return np.column_stack(
        (dra * cos_dec * 3600.0, (np.asarray(dec, dtype=np.float64) - dec0) * 3600.0)
    )


def _unproject(
    x_arcsec: float, y_arcsec: float, ra0: float, dec0: float
) -> tuple[float, float]:
    """Inverse of :func:`_tangent_arcsec` for a single point."""
    cos_dec = max(math.cos(math.radians(dec0)), 1e-6)
    ra = (ra0 + (x_arcsec / 3600.0) / cos_dec) % 360.0
    dec = dec0 + y_arcsec / 3600.0
    return ra, dec


def _scale_of(transform: np.ndarray) -> float:
    """Uniform scale magnitude of the similarity transform (arcsec/px)."""
    row_x = float(transform[0, 0] ** 2 + transform[0, 1] ** 2)
    row_y = float(transform[1, 0] ** 2 + transform[1, 1] ** 2)
    return math.sqrt((row_x + row_y) / 2.0)


def _scale_gate(
    scale_arcsec_px: float, *, params: TriangleMatchParams, seed_scale: float | None
) -> None:
    """Typed scale gate (card 43 §1.8) — raises ``wcs_scale_out_of_range``."""
    if seed_scale is not None:
        ref = float(seed_scale)
        if abs(scale_arcsec_px - ref) > params.scale_tolerance * ref:
            raise WCSBootstrapError(
                "wcs_scale_out_of_range",
                f"triangle: solved scale {scale_arcsec_px:.3f} arcsec/px outside "
                f"{ref:.3f} ± {params.scale_tolerance * 100:.0f}%",
            )
        return
    lo, hi = params.scale_abs_bounds
    if not (lo <= scale_arcsec_px <= hi):
        raise WCSBootstrapError(
            "wcs_scale_out_of_range",
            f"triangle: solved scale {scale_arcsec_px:.3f} arcsec/px outside "
            f"absolute optics bounds [{lo}, {hi}]",
        )


def _cross_check(
    transform: np.ndarray,
    all_img_xy: np.ndarray,
    cat_xy: np.ndarray,
    radius: float,
    scale_arcsec_px: float,
    *,
    params: TriangleMatchParams,
) -> tuple[int, float]:
    # CAP-EXCEED(function>80): the gate keeps full-list counting, the
    # bright-subset median and the three-way decision in ONE function so
    # the anti-false-solution contract (card 43 §1.7) stays auditable.
    """Mandatory full-list cross-check gate (card 43 §1.7).

    Count/ratio gates run over ALL detected stars (a chance cluster cannot
    reach them); the median-residual gate runs over the TOP ``n_bright``
    detections only — measured 2026-11-15: the full-list median on a
    nebula master is inflated by the noisy faint tail (NGC 7023: median
    8.05" with 121 TRUE matches at ~3.4 px centroid error) and would
    reject correct solutions, while the bright subset that defined the
    fit is where centroids are trustworthy.  The count/ratio gates stay
    on the full list, so a false solution with a clean bright subset
    still cannot pass (it needs >= 8 full-list matches at ratio >= 0.10).
    """
    img_idx, cat_idx = _inlier_matches(transform, all_img_xy, cat_xy, radius)
    n_cross = int(len(img_idx))
    ratio = n_cross / max(len(all_img_xy), 1)
    median_subset = min(params.n_bright, len(all_img_xy))
    sub_idx = img_idx[img_idx < median_subset] if len(img_idx) else img_idx
    if len(sub_idx) > 0:
        # map subset indices back to their catalog partners
        mask = np.isin(img_idx, sub_idx)
        sub_res = np.linalg.norm(
            _apply_similarity(transform, all_img_xy[img_idx[mask]])
            - cat_xy[cat_idx[mask]],
            axis=1,
        )
        median_res = float(np.median(sub_res))
    else:
        median_res = float("inf")
    if (
        n_cross < params.min_cross_matches
        or ratio < params.cross_min_ratio
        or median_res > params.median_residual_factor * max(scale_arcsec_px, 1e-6)
    ):
        raise WCSBootstrapError(
            "wcs_cross_check_failed",
            f"triangle: full-list cross-check failed (n_cross={n_cross} < "
            f"{params.min_cross_matches} or ratio={ratio:.3f} < "
            f"{params.cross_min_ratio:.2f} or median residual {median_res:.2f}\" > "
            f"{params.median_residual_factor:g}x scale)",
        )
    return n_cross, median_res


def _make_wcs(
    transform: np.ndarray,
    *,
    ra0: float,
    dec0: float,
    image_shape: tuple[int, int],
) -> WCS:
    """TAN WCS from the similarity plate constants (solver.py contract).

    CRPIX at the exact frame centre, CRVAL = the transform-mapped centre
    unprojected from the seed tangent plane; CD = the linear part / 3600.
    """
    height, width = int(image_shape[0]), int(image_shape[1])
    crpix0 = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    centre = transform @ np.array([crpix0[0], crpix0[1], 1.0])
    crval_ra, crval_dec = _unproject(float(centre[0]), float(centre[1]), ra0, dec0)
    cd = np.asarray(transform[:, :2] / 3600.0, dtype=float)
    det = float(cd[0, 0] * cd[1, 1] - cd[0, 1] * cd[1, 0])
    if det == 0.0 or not np.isfinite(det):
        raise WCSBootstrapError(
            "wcs_sanity_failed",
            "triangle: degenerate plate solution (zero determinant)",
        )
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [float(crpix0[0] + 1.0), float(crpix0[1] + 1.0)]
    wcs.wcs.crval = [crval_ra, crval_dec]
    wcs.wcs.cd = cd
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.cunit = ["deg", "deg"]
    return wcs


def _recenter(
    transform: np.ndarray,
    img_xy: np.ndarray,
    catalog: np.ndarray,
    anchor: tuple[float, float],
    radius: float,
    *,
    params: TriangleMatchParams,
    image_shape: tuple[int, int],
    seed_scale: float | None,
    img_idx: np.ndarray | None = None,
    cat_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[float, float], float]:
    # CAP-EXCEED(function≈80): the recenter loop keeps anchor re-projection,
    # exact inlier-pair re-expression, refit, scale gate and convergence
    # bookkeeping in ONE loop so the convergence semantics match Siril's
    # ≤max_trials contract exactly (card 43 §1.9).
    """Bounded iterative recentering (card 43 §1.9).

    Re-anchors the tangent plane at the current frame centre, refits the
    similarity against the re-projected full cone catalog, and stops when
    the anchor moves < ``conv_tolerance_arcsec`` or after ``recenter_max``
    rounds.  The scale gate runs on every round (typed, no silent pass).

    Re-anchoring is NOT a pure translation: tangent frames with different
    anchor declinations differ by a cos(dec) stretch on the RA axis plus
    tilt (measured: 4.8 % over a 1 deg anchor move).  A corner-based
    3-point re-expression amplifies the seed transform's extrapolation
    error (measured: 48-87" residuals, card 43 §6), so the transform is
    re-expressed through the CURRENT INLIER PAIRS instead — each pair maps
    exactly (pixel -> unproject@old -> tangent@new) and the fit averages
    the frame distortion without extrapolation.
    """
    anchor_ra, anchor_dec = float(anchor[0]), float(anchor[1])
    height, width = int(image_shape[0]), int(image_shape[1])
    for _ in range(max(1, params.recenter_max)):
        crpix0 = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
        centre = transform @ np.array([crpix0[0], crpix0[1], 1.0])
        new_ra, new_dec = _unproject(
            float(centre[0]), float(centre[1]), anchor_ra, anchor_dec
        )
        anchor_shift = _tangent_arcsec(
            np.array([new_ra]), np.array([new_dec]), anchor_ra, anchor_dec
        )
        moved = float(np.hypot(anchor_shift[0, 0], anchor_shift[0, 1]))
        if (new_ra, new_dec) != (anchor_ra, anchor_dec):
            new_cat_full = _tangent_arcsec(
                catalog[:, 0], catalog[:, 1], new_ra, new_dec
            )
            if img_idx is not None and len(img_idx) >= 3:
                # Exact per-pair re-expression (no extrapolation).
                pred_new = new_cat_full[cat_idx]
                try:
                    transform = fit_similarity(img_xy[img_idx], pred_new)
                except ValueError:
                    pass
        anchor_ra, anchor_dec = new_ra, new_dec
        cat_xy = _tangent_arcsec(catalog[:, 0], catalog[:, 1], anchor_ra, anchor_dec)
        transform, img_idx, cat_idx, rms = _refine(
            transform, img_xy, cat_xy, radius, params.refine_iters
        )
        _scale_gate(_scale_of(transform), params=params, seed_scale=seed_scale)
        if rms == float("inf") or len(img_idx) < 3:
            break  # no usable correspondence — do not wander further
        if moved < params.conv_tolerance_arcsec:
            break
    return transform, (anchor_ra, anchor_dec), rms


def _best_hypothesis(
    img_xy: np.ndarray,
    cat_xy: np.ndarray,
    *,
    params: TriangleMatchParams,
    radius: float,
) -> tuple[np.ndarray, int, float]:
    # CAP-EXCEED(function>80): the hypothesis scan keeps candidate ordering,
    # the 6-permutation vertex search, inlier ranking and the best-so-far
    # semantics in ONE loop so the acceptance order (first strong hit, else
    # best by count/rms) stays auditable against card 43 §1.5.
    """Scan triangle-pair candidates for the best similarity hypothesis.

    Returns ``(transform, inlier_count, rms)`` of the best hypothesis, or
    raises ``wcs_no_match`` when no candidate clears the hypothesis floor.
    Both sides are defensively sliced to ``n_bright`` — callers pre-slice,
    but C(n,3) triangle building on an unsliced dense catalog (1892 rows →
    1.1e9 combinations) would OOM instead of failing typed (card 43 §6).
    """
    img_xy = np.asarray(img_xy)[: params.n_bright]
    cat_xy = np.asarray(cat_xy)[: params.n_bright]
    img_tri, img_sigs = _triangles_with_sides(img_xy, params.min_side_frac)
    cat_tri, cat_sigs = _triangles_with_sides(cat_xy, params.min_side_frac)
    if len(img_tri) == 0 or len(cat_tri) == 0:
        raise WCSBootstrapError(
            "wcs_no_match", "triangle: fewer than 3 stars on one side — no triangle"
        )
    cand_i, cand_c, _errors = _candidate_triangle_pairs(
        img_sigs, cat_sigs, params.tri_tolerance, params.max_candidates
    )
    best: tuple[int, float, np.ndarray] | None = None
    for img_i, cat_i in zip(cand_i, cand_c):
        for img_perm in permutations(range(3)):
            img_pts = img_xy[img_tri[img_i, list(img_perm)]]
            for cat_perm in permutations(range(3)):
                cat_pts = cat_xy[cat_tri[cat_i, list(cat_perm)]]
                try:
                    transform = fit_similarity(img_pts, cat_pts)
                except ValueError:
                    continue
                img_idx, cat_idx = _inlier_matches(
                    transform, img_xy, cat_xy, radius
                )
                count = int(len(img_idx))
                if count < params.min_hypothesis_matches:
                    continue
                residuals = np.linalg.norm(
                    _apply_similarity(transform, img_xy[img_idx]) - cat_xy[cat_idx],
                    axis=1,
                )
                rms = float(np.sqrt(np.mean(residuals**2)))
                score = (count, -rms)
                if best is None or score > (best[0], -best[1]):
                    best = (count, rms, transform)
                if count >= 4 * params.min_hypothesis_matches:
                    return transform, count, rms  # strong hit: stop scanning
    if best is None:
        raise WCSBootstrapError(
            "wcs_no_match",
            f"triangle: no triangle-pair hypothesis reached "
            f"{params.min_hypothesis_matches} matches "
            f"({len(cand_i)} candidate pairs, {len(img_tri)} image / "
            f"{len(cat_tri)} catalog triangles)",
        )
    _count, rms, transform = best
    return transform, _count, rms


def solve_from_pixels_triangle(
    pixels: np.ndarray,
    catalog: np.ndarray,
    *,
    seed: tuple[float, float] | None = None,
    image_shape: tuple[int, int],
    params: TriangleMatchParams | None = None,
    catalog_id: str = "",
    pixel_scale_arcsec: float | None = None,
) -> PlateSolution:
    # CAP-EXCEED(function>80): the top-level solve keeps the tangent
    # projection, brightest subsets, hypothesis scan, cross-check gate,
    # recentering and match bookkeeping in ONE flow so the gate ordering
    # (hypothesis → cross-check → scale → recenter) stays the contract of
    # card 43 §1 — reordering any gate would change what can be trusted.
    """Restricted triangle solve from detected star pixels (pure core).

    ``pixels``: (N, >=2) detected star x/y (brightest first); ``catalog``:
    (M, >=2) ra/dec degrees (optional 3rd column = magnitude, ascending =
    brightest first); ``seed``: (ra, dec) tangent anchor — when omitted the
    catalog centroid anchors the tangent plane; ``image_shape``: (H, W).
    ``pixel_scale_arcsec``: seed scale for the ±20 % gate (None = absolute
    bounds).  Raises :class:`WCSBootstrapError` on every failure.

    Catalog brightest-first ordering: when a magnitude column exists the
    top ``n_bright`` subset is taken by that column; otherwise the catalog
    is assumed pre-sorted (pack/provider output is magnitude-sorted).
    """
    params = params or TriangleMatchParams()
    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.ndim == 1:
        pixels = pixels.reshape(-1, 2)
    pixels = pixels[:, :2]
    catalog = np.asarray(catalog, dtype=np.float64)
    if catalog.ndim != 2 or catalog.shape[1] < 2 or len(catalog) == 0:
        raise WCSBootstrapError(
            "wcs_no_catalog",
            f"triangle: no catalog stars for the cone (n={len(catalog)})",
        )
    if len(pixels) < 3:
        raise WCSBootstrapError(
            "wcs_few_stars",
            f"triangle: fewer than 3 image stars (n={len(pixels)}) — no triangle",
        )
    if seed is None:
        seed = (float(np.mean(catalog[:, 0])), float(np.mean(catalog[:, 1])))

    radius = float(params.match_radius_arcsec)
    img_xy = pixels
    cat_xy = _tangent_arcsec(catalog[:, 0], catalog[:, 1], seed[0], seed[1])

    # Top-N hypothesis pool (card 43 §1.1; AT_MATCH_CATALOG_NBRIGHT).
    n_img = min(len(img_xy), params.n_bright)
    if params.pool_order == "raw":
        # Pack rows are level-8 pixel-grouped: consecutive rows are spatial
        # tiles.  When the frame is SMALLER than the cone (e.g. a 1.1°×2.0°
        # Seestar frame inside a r=1.3° cone), the brightest-N pool is mostly
        # outside the frame and every hypothesis starves (measured: NGC
        # 7023, card 43 §7) — a spatial pool keeps the tiles the frame can
        # actually contain.  The cross-check still sees the FULL cone list.
        cat_top = np.arange(min(len(catalog), params.n_bright))
    elif catalog.shape[1] >= 3:
        order = np.argsort(catalog[:, 2])  # ascending mag = brightest first
        cat_top = order[: min(len(catalog), params.n_bright)]
    else:
        cat_top = np.arange(min(len(catalog), params.n_bright))

    transform, hyp_count, hyp_rms = _best_hypothesis(
        img_xy[:n_img], cat_xy[cat_top], params=params, radius=radius
    )

    # Cross-check gate over the FULL lists (card 43 §1.7, mandatory).
    transform, hyp_img_idx, hyp_cat_idx, rms = _refine(
        transform, img_xy, cat_xy, radius, params.refine_iters
    )
    scale_arcsec_px = _scale_of(transform)
    n_cross, median_res = _cross_check(
        transform, img_xy, cat_xy, radius, scale_arcsec_px, params=params
    )
    _scale_gate(scale_arcsec_px, params=params, seed_scale=pixel_scale_arcsec)

    # Iterative recentering (card 43 §1.9) — re-anchors the tangent plane.
    transform, anchor, rms = _recenter(
        transform,
        img_xy,
        catalog,
        seed,
        radius,
        params=params,
        image_shape=image_shape,
        seed_scale=pixel_scale_arcsec,
        img_idx=hyp_img_idx,
        cat_idx=hyp_cat_idx,
    )
    scale_arcsec_px = _scale_of(transform)

    # Re-project into the FINAL anchor frame (the transform was refit there).
    cat_xy = _tangent_arcsec(catalog[:, 0], catalog[:, 1], anchor[0], anchor[1])
    wcs = _make_wcs(
        transform, ra0=anchor[0], dec0=anchor[1], image_shape=image_shape
    )

    # Final star-level matches from the solved WCS (PlateMatch semantics).
    img_idx, cat_idx = _inlier_matches(transform, img_xy, cat_xy, radius)
    residuals = np.linalg.norm(
        _apply_similarity(transform, img_xy[img_idx]) - cat_xy[cat_idx], axis=1
    )  # already arcsec (tangent-plane units)
    matches = tuple(
        PlateMatch(
            image_index=int(i),
            catalog_index=int(cat_idx[k]),
            pixel=(float(img_xy[i, 0]), float(img_xy[i, 1])),
            sky=(float(catalog[cat_idx[k], 0]), float(catalog[cat_idx[k], 1])),
            residual_arcsec=float(residuals[k]),
        )
        for k, i in enumerate(img_idx)
        if residuals[k] <= radius
    )
    rms_arcsec = float(np.sqrt(np.mean(residuals**2))) if len(residuals) else float(rms)
    confidence = min(1.0, len(matches) / max(len(img_xy), 1)) * math.exp(
        -rms_arcsec / 10.0
    )
    return PlateSolution(
        wcs=wcs,
        matches=matches,
        rms_arcsec=rms_arcsec,
        confidence=float(confidence),
        method="triangle-bounded",
        quads_matched=int(n_cross),
        catalog_id=catalog_id,
    )


def solve_plate_triangle(
    image: np.ndarray,
    catalog: np.ndarray,
    *,
    seed: tuple[float, float] | None = None,
    params: TriangleMatchParams | None = None,
    catalog_id: str = "",
    pixel_scale_arcsec: float | None = None,
) -> PlateSolution:
    """Detect stars and solve one frame with the bounded triangle matcher.

    ``image``: 2-D luminance frame (3-plane input is averaged like the other
    solvers); ``catalog``: (M, >=2) ra/dec degrees (optional mag column).
    Raises :class:`WCSBootstrapError` (a ``StackError``) on every failure.
    """
    params = params or TriangleMatchParams()
    image = np.asarray(image)
    if image.ndim == 3:
        image = np.mean(image[..., :3], axis=-1)
    if image.ndim != 2:
        raise ValueError("solve_plate_triangle expects a 2D image.")
    catalog = np.asarray(catalog, dtype=float)

    from astrostack.registration.star_alignment import detect_stars

    detected = detect_stars(
        image, threshold_factor=3.0, max_stars=params.max_stars
    )
    pixels = np.array([(star.x, star.y) for star in detected], dtype=float)
    if pixels.size == 0:
        pixels = pixels.reshape(0, 2)
    return solve_from_pixels_triangle(
        pixels,
        catalog,
        seed=seed,
        image_shape=image.shape,
        params=params,
        catalog_id=catalog_id,
        pixel_scale_arcsec=pixel_scale_arcsec,
    )
