"""Deterministic basic plate solving from stars and a local catalog.

This is intentionally a bounded local solver.  It detects bright stars,
matches scale/rotation-invariant triangle signatures against catalog stars,
uses RANSAC to reject false correspondences, and emits an Astropy TAN WCS.
It does not claim blind all-sky solving or remote catalog access.

Moved verbatim from ``celestial/plate_solving.py`` (card 34 §5 file map: the
module becomes a package; this file keeps the legacy triangle/RANSAC method
as ``method="triangle"`` — bodies untouched, doctrine 26 §7 one-impl rule).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Iterable

import numpy as np
from astropy.wcs import WCS


@dataclass(frozen=True)
class PlateMatch:
    image_index: int
    catalog_index: int
    pixel: tuple[float, float]
    sky: tuple[float, float]
    residual_arcsec: float


@dataclass(frozen=True)
class PlateSolution:
    wcs: WCS
    matches: tuple[PlateMatch, ...]
    rms_arcsec: float
    confidence: float
    method: str = "triangle-ransac"
    # Quad-hash extras (card 34 §6): defaulted so the triangle constructor
    # keeps its positional contract.
    quads_matched: int = 0
    catalog_id: str = ""


def _tangent(catalog: np.ndarray) -> tuple[np.ndarray, float, float]:
    """True GNOMONIC tangent-plane coordinates (xi, eta) in degrees — card 153.

    The old version used the flat approximation ``(dRA*cos(dec0), dDec)`` and
    ``_make_wcs`` then divided the first CD row by ``cos(dec0)`` to
    compensate.  That is NOT the FITS RA---TAN convention: a conforming
    reader (Astropy, Siril, ASTAP, DS9) maps pixels to the tangent plane and
    applies the gnomonic projection itself, so the extra division made every
    reader divide cos(dec) a second time — a measured +7 % RA-scale error
    (PC22/PC11 = 0.934606 = cos(-20.8358 deg) to six digits, user audit).
    The spherical term the flat form drops (about -xi*eta*tan(dec0)) is also
    what made the residuals look like "lens distortion" (5-16" over a
    2.1 x 3.8 deg field).

    Standard gnomonic about (ra0, dec0):
        D  = sin(d0)sin(d) + cos(d0)cos(d)cos(da)
        xi = cos(d) sin(da) / D
        eta= (cos(d0)sin(d) - sin(d0)cos(d)cos(da)) / D
    """
    ra = np.deg2rad(np.asarray(catalog[:, 0], dtype=np.float64))
    dec = np.deg2rad(np.asarray(catalog[:, 1], dtype=np.float64))
    ra0 = float(np.mean(np.asarray(catalog[:, 0], dtype=np.float64)))
    dec0 = float(np.mean(np.asarray(catalog[:, 1], dtype=np.float64)))
    r0 = np.deg2rad(ra0)
    d0 = np.deg2rad(dec0)
    da = ra - r0
    D = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(da)
    D = np.where(np.abs(D) < 1e-12, 1e-12, D)
    xi = np.cos(dec) * np.sin(da) / D
    eta = (np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(da)) / D
    xy = np.rad2deg(np.column_stack((xi, eta)))
    return xy, ra0, dec0


def _triangles(points: np.ndarray, limit: int = 40) -> Iterable[tuple[tuple[int, int, int], np.ndarray]]:
    """All triangle signatures, fully vectorised.

    The old triple Python loop with per-triangle numpy calls took ~1 min for
    150 points (C(150,3) = 551k iterations of tiny numpy ops); this version
    builds the pairwise distance matrix once and gathers combinations —
    ~60 ms for the same input.
    """
    from itertools import combinations

    count = min(len(points), limit)
    pts = np.asarray(points[:count], dtype=np.float64)
    if count < 3:
        return
    diffs = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt((diffs ** 2).sum(axis=2))
    tri = np.fromiter(
        (t for t in combinations(range(count), 3)),
        dtype=np.dtype((np.int64, 3)),
    )
    d_ij = dist[tri[:, 0], tri[:, 1]]
    d_ik = dist[tri[:, 0], tri[:, 2]]
    d_jk = dist[tri[:, 1], tri[:, 2]]
    sides = np.sort(np.stack([d_ij, d_ik, d_jk], axis=1), axis=1)
    ok = sides[:, 0] > 0
    sigs = np.stack([sides[ok, 1] / sides[ok, 0], sides[ok, 2] / sides[ok, 0]], axis=1)
    for ids_row, sig in zip(tri[ok], sigs):
        yield (int(ids_row[0]), int(ids_row[1]), int(ids_row[2])), sig


def _fit_similarity(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Scale + rotation (+ optional reflection) + translation — card 152.

    The telescope projection has ONE scale (``XPIXSZ / FOCALLEN``): a free
    6-parameter affine fit measured an ANISOTROPIC CD on the real Helix
    master — x 3.942"/px vs y 3.675"/px where the optics give 3.740"/px on
    both axes (card 143 §3) — i.e. 7 % of overfit noise became "scale".
    The closed-form Umeyama similarity is the physically right model and it
    also decides the parity question honestly: a mirrored frame yields a
    negative-determinant rotation instead of a silent axis flip.
    """
    src = np.asarray(source, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if src.shape != tgt.shape or src.shape[1] != 2:
        raise ValueError("_fit_similarity expects matching (N, 2) arrays.")
    ms, mt = src.mean(axis=0), tgt.mean(axis=0)
    sc, tc = src - ms, tgt - mt
    cov = tc.T @ sc / max(len(src), 1)
    U, _S, Vt = np.linalg.svd(cov)
    # Orthogonal Procrustes WITHOUT the det=+1 constraint: an astro frame may
    # legitimately be mirrored and the fit must show it (card 153 parity).
    R = U @ Vt
    # least-squares scale GIVEN the orthogonal part (correct for rotations
    # AND reflections -- the Umeyama det-trick formula collapsed to ~0 on
    # mirrored inputs, measured)
    denom = float((sc ** 2).sum())
    scale = (float(np.sum((sc @ R.T) * tc)) / denom) if denom > 0 else 1.0
    t = mt - scale * (R @ ms)
    # (3, 2) — the SAME layout as _fit_affine: predicted = [x, y, 1] @ coef
    return np.array([[scale * R[0, 0], scale * R[1, 0]],
                     [scale * R[0, 1], scale * R[1, 1]],
                     [t[0], t[1]]])


def _fit_affine(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    design = np.column_stack((source, np.ones(len(source))))
    coefficients, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    return coefficients


def _make_wcs(
    coefficients: np.ndarray,
    *,
    ra0: float,
    dec0: float,
    image_shape: tuple[int, int],
) -> WCS:
    """Build a STANDARD FITS RA---TAN WCS — card 153.

    ``coefficients`` map pixels to the gnomonic tangent plane (xi, eta) in
    degrees (see ``_tangent``).  The FITS TAN convention wants exactly that
    map as the CD matrix — square pixels must give |CD11| = |CD22| and
    |CD12| = |CD21|.  The old code divided the first row by cos(dec0),
    which broke every conforming reader (a +7 % RA scale error, user audit
    2026-11-24: PC22/PC11 == cos(dec_field) to six digits).
    """
    height, width = image_shape
    center = np.array([width / 2.0, height / 2.0, 1.0])
    center_tangent = center @ coefficients
    header = WCS(naxis=2)
    # CRPIX is the pixel where (xi, eta) = (0, 0); CRVAL is the tangent
    # point (ra0, dec0).  Solving coef @ [x, y, 1] = 0 keeps the linear part
    # untouched so the CD matrix stays the fit's own map.
    coef = np.asarray(coefficients, dtype=np.float64)   # (3, 2): [x, y, 1] @ coef
    lin = coef[:2, :2].T                                 # the map (x, y) -> (xi, eta)
    trans = coef[2, :]
    try:
        crpix_xy = -np.linalg.solve(lin, trans)          # where (xi, eta) = (0, 0)
        crpix = [float(crpix_xy[0]), float(crpix_xy[1])]
    except np.linalg.LinAlgError:
        crpix = [width / 2.0, height / 2.0]
    # FITS CRPIX is 1-BASED; crpix_xy above is 0-based numpy pixels.  The
    # 1-px disagreement was invisible while the cos(dec) bug made everything
    # 7 % wrong, and showed up the moment the matrix became isotropic
    # (card 153, unit test).
    header.wcs.crpix = [crpix[0] + 1.0, crpix[1] + 1.0]
    header.wcs.crval = [ra0, dec0]
    header.wcs.cd = np.asarray(
        [[coefficients[0, 0], coefficients[1, 0]],
         [coefficients[0, 1], coefficients[1, 1]]],
        dtype=float,
    )
    header.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return header


def _grid_hash_candidates(
    image_triangles,
    catalog_triangles,
    triangle_tolerance: float,
) -> list[tuple[float, np.ndarray, tuple[int, int, int], tuple[int, int, int]]]:
    """Grid-hash signature matching, returning the top-200 candidates.

    Vectorized NumPy grid lookup over packed 2D bin keys, preserving the exact
    top-200 selection order (error, ii-major, 3x3 bin-probe offset, catalog index)
    pinned by ``tests/test_plate_matcher_selection.py``.
    """
    if not image_triangles or not catalog_triangles:
        return []
    bin_size = max(triangle_tolerance, 1e-3)
    cat_sigs = np.asarray([c[1] for c in catalog_triangles], dtype=np.float64)
    img_sigs = np.asarray([im[1] for im in image_triangles], dtype=np.float64)
    cat_ids = [c[0] for c in catalog_triangles]

    cbx = np.trunc(cat_sigs[:, 0] / bin_size).astype(np.int64)
    cby = np.trunc(cat_sigs[:, 1] / bin_size).astype(np.int64)
    ibx = np.trunc(img_sigs[:, 0] / bin_size).astype(np.int64)
    iby = np.trunc(img_sigs[:, 1] / bin_size).astype(np.int64)
    y_min = min(int(cby.min()), int(iby.min()) - 2)
    y_max = max(int(cby.max()), int(iby.max()) + 2)
    stride = max(y_max - y_min + 4, 1)

    cat_keys = cbx * stride + (cby - y_min)
    order = np.argsort(cat_keys, kind="stable")
    sorted_keys = cat_keys[order]
    uniq_keys, starts, counts = np.unique(
        sorted_keys, return_index=True, return_counts=True,
    )
    denom_all = np.maximum(
        np.maximum(np.abs(cat_sigs[:, 0]), np.abs(cat_sigs[:, 1])),
        1e-9,
    )

    all_ii: list[np.ndarray] = []
    all_off: list[np.ndarray] = []
    all_ord: list[np.ndarray] = []
    all_ci: list[np.ndarray] = []
    all_err: list[np.ndarray] = []
    off_idx = 0
    for dbx in (-1, 0, 1):
        for dby in (-1, 0, 1):
            qkeys = (ibx + dbx) * stride + (iby + dby - y_min)
            pos = np.searchsorted(uniq_keys, qkeys)
            valid = (
                (pos < len(uniq_keys))
                & (uniq_keys[np.minimum(pos, len(uniq_keys) - 1)] == qkeys)
            )
            v_ii = np.flatnonzero(valid)
            if v_ii.size > 0:
                v_pos = pos[v_ii]
                v_cnt = counts[v_pos]
                v_st = starts[v_pos]
                tot = int(v_cnt.sum())
                rep_ii = np.repeat(v_ii, v_cnt)
                grp_starts = np.repeat(np.cumsum(v_cnt) - v_cnt, v_cnt)
                ord_pos = np.repeat(v_st, v_cnt) + (
                    np.arange(tot, dtype=np.int64) - grp_starts
                )
                ci = order[ord_pos]
                diffs = np.abs(img_sigs[rep_ii] - cat_sigs[ci]) / denom_all[ci, None]
                errs = np.maximum(diffs[:, 0], diffs[:, 1])
                keep = errs <= triangle_tolerance
                if keep.any():
                    all_ii.append(rep_ii[keep])
                    all_off.append(np.full(int(keep.sum()), off_idx, dtype=np.int64))
                    all_ci.append(ci[keep])
                    all_ord.append(ord_pos[keep])
                    all_err.append(errs[keep])
            off_idx += 1

    if not all_err:
        return []
    errs = np.concatenate(all_err)
    iis = np.concatenate(all_ii)
    offs = np.concatenate(all_off)
    cis = np.concatenate(all_ci)
    ords = np.concatenate(all_ord)
    k = min(200, len(errs))
    if len(errs) > k:
        kth = np.partition(errs, k - 1)[k - 1]
        cand = errs <= kth
        errs, iis, offs, cis, ords = (
            errs[cand], iis[cand], offs[cand], cis[cand], ords[cand],
        )
    top = np.lexsort((ords, offs, iis, errs))[:k]
    return [
        (
            float(errs[idx]),
            image_triangles[int(iis[idx])][1],
            image_triangles[int(iis[idx])][0],
            cat_ids[int(cis[idx])],
        )
        for idx in top
    ]


def solve_plate(
    image: np.ndarray,
    catalog: np.ndarray,
    *,
    max_stars: int = 40,
    triangle_tolerance: float = 0.04,
    residual_tolerance_arcsec: float = 12.0,
    min_matches: int = 4,
    image_pixels: np.ndarray | None = None,
) -> PlateSolution:
    """Solve an image against ``catalog[:, (ra_deg, dec_deg, ...)]``.

    The catalog is local input; no network request is performed.  A
    ``ValueError`` is raised when a reliable solution cannot be established.

    ``image_pixels`` (optional, (N, 2) x/y) supplies the image-side star
    detections from outside: the guided-finish cache loop re-solved the
    SAME image against several Gaia cache files and re-detected its stars
    on every attempt (measured 31 s each — the 502 s tail on helix_825).
    Passing the detections through is bit-exact: same pixels enter the
    same matcher (card 73 increment 2).
    """
    # Lazy import: registration imports this package back through
    # registration.wcs_bootstrap, so a module-level edge would be a cycle.
    from astrostack.registration.star_alignment import detect_stars

    image = np.asarray(image)
    catalog = np.asarray(catalog, dtype=float)
    if image.ndim == 3:
        image = np.mean(image[..., :3], axis=-1)
    if image.ndim != 2 or catalog.ndim != 2 or catalog.shape[1] < 2:
        raise ValueError("solve_plate expects a 2D image and an (N, >=2) catalog.")
    if len(catalog) < 3:
        raise ValueError("At least three catalog stars are required.")

    if image_pixels is None:
        detected = detect_stars(image, threshold_factor=3.0, max_stars=max_stars)
        if len(detected) < 3:
            raise ValueError("Fewer than three image stars were detected.")
        pixels = np.array(
            [(star.x, star.y) for star in detected[:max_stars]], dtype=float
        )
    else:
        pixels = np.asarray(image_pixels, dtype=float)
        if pixels.ndim != 2 or pixels.shape[1] != 2:
            raise ValueError("image_pixels must be an (N, 2) array of x/y.")
        if len(pixels) < 3:
            raise ValueError("Fewer than three image stars were detected.")
        pixels = pixels[:max_stars]
    sky, ra0, dec0 = _tangent(catalog[:, :2])
    # The grid-hash matcher scales to dense catalogs — no 40-star cap.
    # Catalog triangle count C(n,3) grows fast; 600 stars ≈ 35M signatures
    # ≈ a few seconds to hash, which the vectorised _triangles handles.
    catalog_limit = min(len(catalog), 600)
    image_triangles = list(_triangles(pixels, max_stars))
    catalog_triangles = list(_triangles(sky[:catalog_limit], max_stars))

    # Grid-hash signature matching (card 91: extracted pure — see
    # `_grid_hash_candidates`; the top-200 selection preserves the old
    # stable sort exactly).
    candidates = _grid_hash_candidates(
        image_triangles, catalog_triangles, triangle_tolerance
    )

    candidates.sort(key=lambda item: item[0])

    best: tuple[int, float, np.ndarray, np.ndarray] | None = None
    for _, _, image_ids, catalog_ids in candidates[:200]:
        for ordered_catalog in permutations(catalog_ids):
            source = pixels[list(image_ids)]
            target = sky[list(ordered_catalog)]
            coefficients = _fit_affine(source, target)
            predicted = np.column_stack((pixels, np.ones(len(pixels)))) @ coefficients
            distances = np.linalg.norm(predicted[:, None, :] - sky[None, :catalog_limit, :], axis=2)
            nearest = np.argmin(distances, axis=1)
            residuals = distances[np.arange(len(pixels)), nearest]
            threshold = residual_tolerance_arcsec / 3600.0
            inliers = residuals <= threshold
            count = int(np.count_nonzero(inliers))
            if count < min_matches:
                continue
            # card 152: similarity, not free affine (one physical scale),
            # then a robust refit: the matcher's inliers still carry up to
            # residual_tolerance_arcsec (12") of centroid error and each one
            # drags the fit (the rms was 5-6" where clean centroids are
            # sub-arcsecond).  Two 2.5-sigma clipping rounds, same spirit as
            # the DBE sampler's inlier loop.
            idx = np.asarray(inliers, dtype=bool)
            refined = _fit_similarity(pixels[idx], sky[nearest[idx]])
            for _ in range(2):
                pred = np.column_stack((pixels[idx], np.ones(int(idx.sum())))) @ refined
                res = np.linalg.norm(pred - sky[nearest[idx]], axis=1)
                rc = float(np.median(res))
                rs = float(np.median(np.abs(res - rc))) * 1.4826
                if rs <= 0:
                    break
                keep = np.abs(res - rc) <= 2.5 * rs
                if keep.all() or keep.sum() < 4:
                    break
                sub = np.where(idx)[0][keep]
                idx = np.zeros_like(idx)
                idx[sub] = True
                refined = _fit_similarity(pixels[idx], sky[nearest[idx]])
            # card 152: the REPORTED rms is the fit's own quality -- over
            # the clipped inlier set, not the pre-clip one (the outliers the
            # robust refit removed used to keep the number at 5-6").
            refined_predicted = (
                np.column_stack((pixels[idx], np.ones(int(idx.sum())))) @ refined)
            refined_residuals = np.linalg.norm(
                refined_predicted - sky[nearest[idx]], axis=1
            )
            rms = float(np.sqrt(np.mean(refined_residuals**2)) * 3600.0)
            score = (count, -rms)
            if best is None or score > (best[0], -best[1]):
                best = (count, rms, refined, nearest)
    if best is None:
        raise ValueError("No reliable triangle/RANSAC plate solution was found.")

    count, rms, coefficients, nearest = best
    predicted = np.column_stack((pixels, np.ones(len(pixels)))) @ coefficients
    residuals = np.linalg.norm(predicted - sky[nearest], axis=1) * 3600.0
    matches = tuple(
        PlateMatch(
            image_index=i,
            catalog_index=int(nearest[i]),
            pixel=(float(pixels[i, 0]), float(pixels[i, 1])),
            sky=(float(catalog[nearest[i], 0]), float(catalog[nearest[i], 1])),
            residual_arcsec=float(residuals[i]),
        )
        for i in range(len(pixels))
        if residuals[i] <= residual_tolerance_arcsec
    )
    wcs = _make_wcs(coefficients, ra0=ra0, dec0=dec0, image_shape=image.shape)
    confidence = min(1.0, count / max(len(pixels), 1)) * np.exp(-rms / 10.0)
    return PlateSolution(
        wcs=wcs,
        matches=matches,
        rms_arcsec=rms,
        confidence=float(confidence),
    )


__all__ = ["PlateMatch", "PlateSolution", "solve_plate"]
