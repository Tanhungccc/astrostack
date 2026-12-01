"""Restricted quad-hash plate solver (card 34 §2.4-§2.5, §6, §11).

Orchestrates detect -> quads -> hash match -> Givens LSQ -> clip-and-refit
-> goniometric sanity -> TAN WCS (CD matrix) for ONE reference frame, seeded
from the header RA/DEC and the nominal pixel scale (Seestar 3.74"/px, ±20 %,
task item 2).  Offline: the catalog is injected by the caller
(:class:`astrostack.celestial.catalogs.gaia_patch.StarCatalog`), never
fetched here.

Every failure raises :class:`~astrostack.errors.WCSBootstrapError` with a
typed reason (card 34 §11 — no silent fallback):

- ``wcs_seed_missing``       no seed RA/DEC and an empty catalog
- ``wcs_no_catalog``         empty catalog / no catalog stars in the cone
- ``wcs_few_stars``          fewer than 4 image stars (no quad possible)
- ``wcs_few_quads``          fewer than ``min_quads`` quads on either side
- ``wcs_no_match``           hash match found fewer than 3 quad pairs
- ``wcs_clip_exhausted``     the 20 px clip dropped below the match floor
- ``wcs_sanity_failed``      goniometric sanity (squareness/skew) failed
- ``wcs_scale_out_of_range`` solved scale outside seed scale ± scale_tolerance

WCS output (card §2.5.7, ASTAP unit_astrometric_solving.pas:1900-1952):
CRPIX at the exact frame centre, CRVAL = the affine-mapped centre unprojected
from the seed tangent plane, CD from the CDELT/CROTA/flip polar decomposition
of the affine rows (:1934-1937 — algebraically identical to the affine linear
part / 3600, pinned by the golden test).  SIP (order 2..3) is OFF by default
and only fitted through the card §12.3 gate: affine rms > 1 px AND >= 40
matches.

References: ASTAP (Han Kleijn, MPL-2.0) — algorithm re-implemented from the
card's source study of ``unit_star_align.pas`` / ``unit_astrometric_solving.pas``;
research card ``reports/research_20261107/34_research_card_platesolve_quadhash.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
from astropy.wcs import WCS

from astrostack.errors import WCSBootstrapError
from .quads import SPARSE_STAR_COUNT, build_quads, hash_match, lsq_fit
from .triangle import PlateMatch, PlateSolution

# CAP-EXCEED(file>400): card 34 §5 file map keeps the whole restricted solve
# (restricted catalog + anchor scan + fit/clip/sanity + WCS/SIP output) in
# one solver module — the scan loop, the typed-failure contract and the
# frozen params are one algorithm; splitting it would fork
# one-algorithm-one-implementation (doctrine 26 §7).

__all__ = ["QuadHashParams", "solve_from_pixels", "solve_plate_quadhash"]

# Best-of-scan early-exit bar (card report deviation): a hypothesis keeping
# at least this many clipped quad matches is accepted immediately — a false
# cluster of this size at tol=0.007 is implausible, and the true dense-field
# solve always clears it.
_STRONG_MATCH_COUNT = 10


@dataclass(frozen=True)
class QuadHashParams:
    """Frozen parameter bundle (card 34 §7 sources; doctrine 26 §4 caps)."""

    tolerance: float = 0.007  # ASTAP CLI default (unit_command_line_general.pas:52)
    max_stars: int = 500  # solve_image :1545
    min_quads: int = 3  # minimum_quads :1730
    clip_px: float = 20.0  # find_offset_and_rotation :1842
    xy_ratio_gate: tuple[float, float] = (0.9, 1.1)  # :1862 (square-pixel gate)
    max_skew: float = 0.04  # :1857 (sine ~2.2 deg)
    neighbor_bins: int = 1  # find_fit_using_hash :1017
    skip_sanity: bool = False  # test-only escape (card §6)
    sip_order: int = 0  # OFF by default (card §12.3); 2..3 enables the gate
    sip_min_rms_px: float = 1.0  # card §12.3: fit SIP only when affine rms > 1 px
    sip_min_matches: int = 40  # card §12.3: and at least 40 matches
    search_radius_deg: float = 3.0  # restricted cone: Seestar half-diag ~2.3 deg + 0.5 deg seed margin
    pixel_scale_arcsec: float | None = None  # seed scale 3.74 (Seestar); None disables the gate
    scale_tolerance: float = 0.20  # ±20 % (task item 2)
    catalog_max_stars: int = 1000  # skim N brightest from the cone
    deadline_ms: float | None = 1500.0  # AP-33 hard timeout (ms) before raising wcs_deadline_exceeded


def _cone_mask(
    catalog: np.ndarray, ra0: float, dec0: float, radius_deg: float
) -> np.ndarray:
    """Boolean mask of catalog rows within ``radius_deg`` of the seed.

    Haversine separation (RA-wrap safe, card §8 pole/wrap edge cases).
    """
    ra = np.radians(np.asarray(catalog[:, 0], dtype=np.float64))
    dec = np.radians(np.asarray(catalog[:, 1], dtype=np.float64))
    ra0r, dec0r = math.radians(ra0), math.radians(dec0)
    sin_ddec = np.sin((dec - dec0r) / 2.0)
    sin_dra = np.sin((ra - ra0r) / 2.0)
    a = sin_ddec**2 + math.cos(dec0r) * np.cos(dec) * sin_dra**2
    sep = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return sep <= math.radians(radius_deg)


def _tangent_arcsec(
    ra: np.ndarray, dec: np.ndarray, ra0: float, dec0: float
) -> np.ndarray:
    """Linear tangent-plane standard coordinates around the seed, in arcsec.

    x = (ra − ra0)·cos(dec0)·3600, y = (dec − dec0)·3600 (card §4 data flow;
    the RA delta is wrapped to ±180 deg first so seeds near the 0/360
    boundary behave).  The cos(dec0) floor 1e-6 guards the pole (card §8).
    """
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


def _fit_affine_givens(
    img_xy: np.ndarray, db_xy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Affine plate constants per axis via Givens LSQ (card §2.3).

    Returns ``(solution (2,3), residuals (n,2) arcsec, design (n,3))``.
    """
    design = np.column_stack((img_xy, np.ones(len(img_xy))))
    try:
        sol_x = lsq_fit(design, db_xy[:, 0])
        sol_y = lsq_fit(design, db_xy[:, 1])
    except ValueError as exc:
        # Givens solver rank deficiency (collinear quad centres) is a typed
        # solver failure, never a raw ValueError through the ladder.
        raise WCSBootstrapError("wcs_sanity_failed", f"quadhash: {exc}") from exc
    solution = np.vstack((sol_x, sol_y))
    residuals = design @ solution.T - db_xy
    return solution, residuals, design


def _clip_and_refit(
    solution: np.ndarray,
    residuals: np.ndarray,
    img_xy: np.ndarray,
    db_xy: np.ndarray,
    *,
    clip_px: float,
    min_keep: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """ASTAP clip-and-refit (card §2.4.3, unit_star_align.pas:1758).

    Drops quad matches whose residual radius exceeds ``clip_px`` scaled by
    the X-row linear size (``(20 px)^2 × (sx0^2 + sx1^2)`` in arcsec^2 —
    ASTAP converts the pixel radius to the tangent units this way), refits
    ONCE when anything was dropped, and fails typed when the kept count
    falls below ``min_keep``.  Returns the refit solution, the kept image/db
    coordinates and the final residuals.
    """
    keep_mask = np.ones(len(img_xy), dtype=bool)
    for _ in range(2):
        sq_radius = (residuals**2).sum(axis=1)
        x_scale_sq = float(solution[0, 0] ** 2 + solution[0, 1] ** 2)
        limit = float(clip_px) ** 2 * max(x_scale_sq, 1e-12)
        keep_mask = sq_radius <= limit
        n_keep = int(np.count_nonzero(keep_mask))
        if n_keep == len(img_xy) or n_keep < min_keep:
            break
        solution, residuals, _design = _fit_affine_givens(
            img_xy[keep_mask], db_xy[keep_mask]
        )
        break  # single refit (card §2.4.3)
    n_keep = int(np.count_nonzero(keep_mask))
    if n_keep < min_keep:
        raise WCSBootstrapError(
            "wcs_clip_exhausted",
            f"quadhash: clip dropped matches below the floor "
            f"(kept {n_keep} < {min_keep})",
        )
    return (
        solution,
        img_xy[keep_mask],
        db_xy[keep_mask],
        residuals[keep_mask],
        n_keep,
    )


def _goniometric_sanity(
    solution: np.ndarray, *, params: QuadHashParams
) -> tuple[float, float]:
    """ASTAP squareness/skew gate (card §2.4.4, :1862-1874).

    Returns ``(xy_sqr_ratio, skew)``; raises ``wcs_sanity_failed`` outside
    the frozen gates (unless ``skip_sanity``).
    """
    sx0, sx1 = float(solution[0, 0]), float(solution[0, 1])
    sy0, sy1 = float(solution[1, 0]), float(solution[1, 1])
    len_x2 = sx0 * sx0 + sx1 * sx1
    len_y2 = sy0 * sy0 + sy1 * sy1
    xy_sqr_ratio = len_x2 / (1e-8 + len_y2)
    skew = abs(sx0 * sy0 + sx1 * sy1) / math.sqrt(max(len_x2 * len_y2, 1e-12))
    low, high = params.xy_ratio_gate
    if params.skip_sanity:
        return xy_sqr_ratio, skew
    if not (low <= xy_sqr_ratio <= high) or skew > params.max_skew:
        raise WCSBootstrapError(
            "wcs_sanity_failed",
            f"quadhash: goniometric sanity failed "
            f"(xy_ratio={xy_sqr_ratio:.3f}, skew={skew:.3f})",
        )
    return xy_sqr_ratio, skew


def _make_wcs_cd(
    solution: np.ndarray,
    *,
    ra0: float,
    dec0: float,
    image_shape: tuple[int, int],
) -> tuple[WCS, np.ndarray]:
    """TAN WCS from the plate constants (card §2.5.7, ASTAP :1900-1952).

    ``solution`` rows map image px -> tangent arcsec around the seed anchor
    ``(ra0, dec0)``.  CD comes from the ASTAP polar decomposition:
    ``flipped = sign(det)``, ``CDELT = (sqrt(lenX2), sqrt(lenY2))`` arcsec/px,
    ``CROTA1 = atan2(sx1·flipped, sx0)``, ``CROTA2 = atan2(sy0·flipped, sy1)``
    and the cd* formulas of :1934-1937 (algebraically the affine rows / 3600 —
    pinned by the golden test).  CRPIX sits on the exact 0-based frame
    centre (``(W-1)/2, (H-1)/2``; FITS 1-based ``+1``) and CRVAL unprojects
    the affine-mapped centre — zero intermediate-world offset at CRPIX by
    construction (the legacy ``_make_wcs`` half-pixel drift is not copied).
    """
    height, width = int(image_shape[0]), int(image_shape[1])
    sx0, sx1, _sx2 = (float(v) for v in solution[0])
    sy0, sy1, _sy2 = (float(v) for v in solution[1])
    det = sx0 * sy1 - sx1 * sy0
    if det == 0.0 or not math.isfinite(det):
        raise WCSBootstrapError(
            "wcs_sanity_failed",
            "quadhash: degenerate plate solution (zero determinant)",
        )
    flipped = 1.0 if det > 0 else -1.0
    len_x2 = sx0 * sx0 + sx1 * sx1
    len_y2 = sy0 * sy0 + sy1 * sy1
    cdelt1 = abs(flipped) * math.sqrt(len_x2)  # arcsec/px (|flipped| == 1)
    cdelt2 = math.sqrt(len_y2)
    # Polar decomposition pinned to reproduce the affine rows EXACTLY:
    # cd1_1 = cdelt1·cos(crota1) = sx0  and  cd1_2 = -cdelt1·sin(crota1)·flipped = sx1
    #   -> crota1 = atan2(-sx1·flipped, sx0);
    # cd2_1 = cdelt2·sin(crota2)·flipped = sy0 and cd2_2 = cdelt2·cos(crota2) = sy1
    #   -> crota2 = atan2(sy0·flipped, sy1).  (ASTAP :1934-1937 forms; the
    #   golden test pins cd == affine_rows / 3600 including the flip.)
    crota1 = math.atan2(-sx1 * flipped, sx0)
    crota2 = math.atan2(sy0 * flipped, sy1)
    cd = np.asarray(
        [
            [
                cdelt1 * math.cos(crota1) / 3600.0,
                -cdelt1 * math.sin(crota1) * flipped / 3600.0,
            ],
            [
                cdelt2 * math.sin(crota2) * flipped / 3600.0,
                cdelt2 * math.cos(crota2) / 3600.0,
            ],
        ],
        dtype=float,
    )
    crpix0 = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    centre_arcsec = solution @ np.array([crpix0[0], crpix0[1], 1.0])
    crval_ra, crval_dec = _unproject(
        float(centre_arcsec[0]), float(centre_arcsec[1]), ra0, dec0
    )
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [float(crpix0[0] + 1.0), float(crpix0[1] + 1.0)]
    wcs.wcs.crval = [crval_ra, crval_dec]
    wcs.wcs.cd = cd
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.cunit = ["deg", "deg"]
    return wcs, cd


def _sip_polynomial(
    u: np.ndarray,
    v: np.ndarray,
    delta_arcsec: np.ndarray,
    *,
    order: int,
) -> np.ndarray:
    """Fit a SIP correction polynomial (total degrees 2..order) in arcsec.

    Returns the (order+1, order+1) coefficient matrix in DEGREES (SIP
    coefficients act on intermediate world coordinates, astropy convention).
    """
    terms = [
        (i, j)
        for i in range(order + 1)
        for j in range(order + 1)
        if 2 <= i + j <= order
    ]
    design = np.column_stack([u**i * v**j for i, j in terms])
    coeffs, *_ = np.linalg.lstsq(design, delta_arcsec, rcond=None)
    matrix = np.zeros((order + 1, order + 1), dtype=float)
    for (i, j), value in zip(terms, coeffs):
        matrix[i, j] = value / 3600.0
    return matrix


def _star_matches(
    wcs: WCS,
    pixels: np.ndarray,
    catalog: np.ndarray,
    cone_idx: np.ndarray,
    *,
    rms_arcsec: float,
    match_radius_arcsec: float,
) -> tuple[PlateMatch, ...]:
    """Star-level matches from the solved WCS (nearest catalog star).

    Quad signatures do not carry point correspondences, so the solved WCS
    projects every detected star onto the sky and the nearest catalog star
    within ``max(2×rms, match_radius)`` becomes the match (PlateMatch
    semantics of the triangle solver preserved for pcc/finish_guided
    consumers).  ``match_radius`` defaults to 3x the pixel scale (~1 px of
    centroid/warp error per axis at Seestar sampling) or the legacy 12"
    when no scale is known.
    """
    if len(pixels) == 0 or len(cone_idx) == 0:
        return ()
    radius = max(2.0 * float(rms_arcsec), float(match_radius_arcsec))
    xs, ys = wcs.all_pix2world(pixels[:, 0], pixels[:, 1], 0)
    cat = catalog[cone_idx]
    matches: list[PlateMatch] = []
    for i in range(len(pixels)):
        # Nearest-neighbour scan in the linear tangent approximation around
        # the star (radius << 1 deg, card §8).
        dra = (cat[:, 0] - xs[i] + 180.0) % 360.0 - 180.0
        ddec = cat[:, 1] - ys[i]
        cos_dec = max(math.cos(math.radians(float(ys[i]))), 1e-6)
        dist_arcsec = np.hypot(dra * cos_dec, ddec) * 3600.0
        j = int(np.argmin(dist_arcsec))
        if dist_arcsec[j] <= radius:
            matches.append(
                PlateMatch(
                    image_index=i,
                    catalog_index=int(cone_idx[j]),
                    pixel=(float(pixels[i, 0]), float(pixels[i, 1])),
                    sky=(float(cat[j, 0]), float(cat[j, 1])),
                    residual_arcsec=float(dist_arcsec[j]),
                )
            )
    return tuple(matches)


def _anchor_candidates(
    seed: tuple[float, float],
    *,
    frame_min_side_deg: float,
    search_radius_deg: float,
    max_candidates: int = 400,
) -> list[tuple[float, float]]:
    """Spiral search anchors around the seed (card §2.5.5).

    The seed itself first, then a square grid with ASTAP's ``step = FOV``
    spacing out to ``search_radius_deg``, ordered by distance from the seed.
    A candidate anchor centres the density-matched database box (task T2:
    a 0.5 deg header-seed error must still solve).
    """
    candidates = [seed]
    if frame_min_side_deg <= 0 or search_radius_deg <= 0:
        return candidates
    step = max(frame_min_side_deg, 1e-4)
    rings = int(math.floor(search_radius_deg / step))
    offsets: list[tuple[float, float]] = []
    for i in range(-rings, rings + 1):
        for j in range(-rings, rings + 1):
            if i == 0 and j == 0:
                continue
            dx, dy = i * step, j * step
            if math.hypot(dx, dy) <= search_radius_deg:
                offsets.append((seed[0] + dx, seed[1] + dy))
    offsets.sort(key=lambda p: math.hypot(p[0] - seed[0], p[1] - seed[1]))
    candidates.extend(offsets[: max(0, max_candidates - 1)])
    return candidates


def solve_from_pixels(
    pixels: np.ndarray,
    catalog: np.ndarray,
    *,
    seed: tuple[float, float],
    image_shape: tuple[int, int],
    params: QuadHashParams | None = None,
    catalog_id: str = "",
) -> PlateSolution:
    # CAP-EXCEED(function>80): the anchor scan keeps candidate ordering, the
    # density-matched subset ladder and the best-of-scan ranking in ONE loop
    # so the acceptance semantics (first strong hit, else best by count/rms)
    # stay auditable against the card 34 §2.5 flow.
    """Restricted quad-hash solve from detected star pixels (pure core).

    ``pixels``: (N, >=2) detected star x/y (brightest first);
    ``catalog``: (M, >=2) ra/dec degrees (optional 3rd column = magnitude,
    ascending = brightest first when present); ``seed``: (ra, dec) degrees
    of the tangent anchor; ``image_shape``: (H, W) of the frame the pixels
    came from.  Raises :class:`WCSBootstrapError` on every failure
    (card §11).

    Database density is matched to the image star density (card §2.5.4:
    the quad sets only overlap when the mutual-neighbourhood depth agrees
    on both sides) and the anchor spirals out to ``search_radius_deg`` for
    seed errors beyond the frame (card §2.5.5).  Both sides share the same
    neighbour count K so the same 4-star quads exist in both lists.
    """
    params = params or QuadHashParams()
    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.ndim == 1:
        pixels = pixels.reshape(-1, 2)
    pixels = pixels[:, :2]
    catalog = np.asarray(catalog, dtype=np.float64)
    if catalog.ndim != 2 or catalog.shape[1] < 2 or len(catalog) == 0:
        raise WCSBootstrapError(
            "wcs_no_catalog",
            f"quadhash: no catalog patch for ({seed[0]:.4f},{seed[1]:.4f}) — "
            "run gaia_patch.build",
        )
    if len(pixels) < 4:
        raise WCSBootstrapError(
            "wcs_few_stars",
            f"quadhash: fewer than 4 image stars (n={len(pixels)}) — no quad possible",
        )

    n_img = min(len(pixels), int(params.max_stars))
    height, width = int(image_shape[0]), int(image_shape[1])
    scale = params.pixel_scale_arcsec
    k_shared = (
        7 if n_img < SPARSE_STAR_COUNT else 3
    )  # card §2.1.6 rule, keyed on the IMAGE count; shared with the DB side

    img_quads, _img_ids = build_quads(
        pixels, max_stars=params.max_stars, neighbors=k_shared
    )
    if len(img_quads) < params.min_quads:
        raise WCSBootstrapError(
            "wcs_few_quads",
            f"quadhash: <{params.min_quads} quads (image={len(img_quads)})",
        )

    # Cone prefilter around the seed: every candidate anchor's box must be
    # inside it (anchor offset <= search_radius + box half-diagonal).
    if scale is not None:
        half_diag_deg = (
            math.hypot(width / 2.0, height / 2.0) * float(scale) / 3600.0
        )
    else:
        half_diag_deg = 0.0
    cone_idx = np.nonzero(
        _cone_mask(
            catalog, seed[0], seed[1], params.search_radius_deg + half_diag_deg
        )
    )[0]
    if len(cone_idx) == 0:
        raise WCSBootstrapError(
            "wcs_no_catalog",
            f"quadhash: no catalog patch for ({seed[0]:.4f},{seed[1]:.4f}) — "
            "run gaia_patch.build",
        )
    cone_cat = catalog[cone_idx]
    if scale is None:
        # No seed scale -> no field size -> no density matching.  The full
        # cone subset is used as-is: only valid for small pre-matched local
        # catalogs (the dispatch path), documented in the card report.
        candidates = [seed]
        anchor_deg = 0.0
    else:
        frame_min_side_deg = min(width, height) * float(scale) / 3600.0
        candidates = _anchor_candidates(
            seed,
            frame_min_side_deg=frame_min_side_deg,
            search_radius_deg=params.search_radius_deg,
        )
        anchor_deg = math.hypot(width / 2.0, height / 2.0) * float(scale)

    best: tuple[int, float, np.ndarray, np.ndarray, np.ndarray, tuple[float, float]] | None = None
    attempts = 0
    _t_solve_start = time.perf_counter()
    _dl_ms = params.deadline_ms
    if _dl_ms is not None and float(_dl_ms) <= 0.0:
        raise WCSBootstrapError(
            "wcs_deadline_exceeded",
            f"quadhash: exceeded deadline_ms={_dl_ms}ms before candidate scan",
        )
    for anchor in candidates:
        if _dl_ms is not None and (time.perf_counter() - _t_solve_start) * 1000.0 >= float(_dl_ms):
            raise WCSBootstrapError(
                "wcs_deadline_exceeded",
                f"quadhash: exceeded deadline_ms={_dl_ms}ms after {attempts} candidates",
            )
        attempts += 1
        cat_xy = _tangent_arcsec(cone_cat[:, 0], cone_cat[:, 1], anchor[0], anchor[1])
        # Per-anchor database size ladder (ASTAP oversize, card §2.5.4): 2x
        # n_img density-matches the frame; 4x covers sparse frames whose
        # effective detection limit is much brighter than the frame-wide
        # population (the box's bright end then sits outside the footprint).
        n_ladder = (2, 4) if scale is not None else (None,)
        for n_mult in n_ladder:
            if scale is not None:
                # Density-matched database box (card §2.5.4): the box side is
                # the frame diagonal (covers any camera rotation) and the
                # brightest N stars approximate the image's detection limit
                # over the same field.
                margin = 2.0 * float(scale)
                box = (np.abs(cat_xy[:, 0]) <= anchor_deg + margin) & (
                    np.abs(cat_xy[:, 1]) <= anchor_deg + margin
                )
                sel = np.nonzero(box)[0]
                n_db = min(int(params.catalog_max_stars), int(n_mult) * n_img)
                if cone_cat.shape[1] >= 3 and len(sel) > n_db:
                    sel = sel[np.argsort(cone_cat[sel, 2])][:n_db]  # brightest first
            else:
                sel = np.arange(len(cone_cat))
                if cone_cat.shape[1] >= 3 and len(sel) > int(params.catalog_max_stars):
                    sel = sel[np.argsort(cone_cat[sel, 2])][
                        : int(params.catalog_max_stars)
                    ]
            if len(sel) < 4:
                continue
            db_quads, _db_ids = build_quads(
                cat_xy[sel], max_stars=params.max_stars, neighbors=k_shared
            )
            if len(db_quads) < params.min_quads:
                continue
            db_idx, img_idx = hash_match(
                db_quads,
                img_quads,
                tolerance=params.tolerance,
                min_matches=params.min_quads,
                neighbor_bins=params.neighbor_bins,
            )
            if len(db_idx) < params.min_quads:
                continue
            img_match_xy = img_quads[img_idx, 6:8]
            db_match_xy = db_quads[db_idx, 6:8]
            try:
                solution, residuals, _design = _fit_affine_givens(
                    img_match_xy, db_match_xy
                )
                solution, img_kept, db_kept, residuals, n_kept = _clip_and_refit(
                    solution,
                    residuals,
                    img_match_xy,
                    db_match_xy,
                    clip_px=params.clip_px,
                    min_keep=max(3, params.min_quads),
                )
                _goniometric_sanity(solution, params=params)
            except WCSBootstrapError:
                continue  # this anchor/N failed its gates — try the next
            # Best-of-scan (deviation from ASTAP's first-hit, card report):
            # the spiral x oversize scan multiplies the false-positive
            # exposure, and a first hit of a few quads can beat the true
            # solution to the early exit.  Rank by kept matches, then rms.
            kept_res = residuals
            rms_try = float(np.sqrt(np.mean((kept_res**2).sum(axis=1))))
            score = (int(n_kept), -rms_try)
            if best is None or score > (best[0], -best[1]):
                best = (int(n_kept), rms_try, solution, img_kept, db_kept, anchor)
            if n_kept >= _STRONG_MATCH_COUNT:
                break  # strong hit: no better hypothesis is plausible
        if best is not None and best[0] >= _STRONG_MATCH_COUNT:
            break

    if best is None:
        raise WCSBootstrapError(
            "wcs_no_match",
            f"quadhash: no anchor candidate matched "
            f"({attempts} spiral positions, {len(img_quads)} image quads)",
        )
    n_kept, rms_arcsec, solution, img_kept, db_kept, anchor = best
    residuals = db_kept - (img_kept @ solution[:, :2].T + solution[:, 2])

    len_x2 = float(solution[0, 0] ** 2 + solution[0, 1] ** 2)
    len_y2 = float(solution[1, 0] ** 2 + solution[1, 1] ** 2)
    scale_arcsec_px = math.sqrt((len_x2 + len_y2) / 2.0)
    if params.pixel_scale_arcsec is not None:
        ref_scale = float(params.pixel_scale_arcsec)
        if abs(scale_arcsec_px - ref_scale) > params.scale_tolerance * ref_scale:
            raise WCSBootstrapError(
                "wcs_scale_out_of_range",
                f"quadhash: solved scale {scale_arcsec_px:.3f} arcsec/px outside "
                f"{ref_scale:.3f} ± {params.scale_tolerance * 100:.0f}%",
            )

    wcs, _cd = _make_wcs_cd(
        solution, ra0=anchor[0], dec0=anchor[1], image_shape=image_shape
    )

    # SIP through the card §12.3 gate (off by default; rms > 1 px, >= 40 matches).
    rms_px = rms_arcsec / max(scale_arcsec_px, 1e-9)
    if (
        params.sip_order >= 2
        and rms_px > params.sip_min_rms_px
        and n_kept >= params.sip_min_matches
    ):
        crpix0 = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
        # The affine leaves quad-centre residuals delta; SIP models them as a
        # polynomial in the pixel offsets (u, v) from CRPIX (card §12.3).
        delta = db_kept - (img_kept @ solution[:, :2].T + solution[:, 2])
        u = img_kept[:, 0] - crpix0[0]
        v = img_kept[:, 1] - crpix0[1]
        a_matrix = _sip_polynomial(u, v, delta[:, 0], order=params.sip_order)
        b_matrix = _sip_polynomial(u, v, delta[:, 1], order=params.sip_order)
        from astropy.wcs import Sip

        wcs.sip = Sip(
            a_matrix, b_matrix, None, None, np.asarray(wcs.wcs.crpix, dtype=float)
        )

    match_radius = (
        3.0 * scale_arcsec_px
        if np.isfinite(scale_arcsec_px)
        else 12.0  # legacy triangle-solver tolerance
    )
    matches = _star_matches(
        wcs, pixels, catalog, cone_idx, rms_arcsec=rms_arcsec,
        match_radius_arcsec=match_radius,
    )
    confidence = min(1.0, len(matches) / max(len(pixels), 1)) * math.exp(
        -rms_arcsec / 10.0
    )
    return PlateSolution(
        wcs=wcs,
        matches=matches,
        rms_arcsec=rms_arcsec,
        confidence=float(confidence),
        method="quadhash",
        quads_matched=int(n_kept),
        catalog_id=catalog_id,
    )


def solve_plate_quadhash(
    image: np.ndarray,
    catalog: np.ndarray,
    *,
    seed: tuple[float, float] | None = None,
    params: QuadHashParams | None = None,
    catalog_id: str = "",
) -> PlateSolution:
    """Detect stars and solve one frame against a local catalog (card §6).

    ``image``: 2-D luminance frame (3-plane input is averaged like the
    triangle solver); ``catalog``: (M, >=2) ra/dec degrees; ``seed``:
    (ra, dec) tangent anchor — when omitted the catalog centroid anchors the
    tangent plane (local-catalog use; the header-seeded restricted solve is
    the bootstrap path, task item 2).  Raises :class:`WCSBootstrapError`
    (a ``StackError``) on every failure.
    """
    params = params or QuadHashParams()
    image = np.asarray(image)
    if image.ndim == 3:
        image = np.mean(image[..., :3], axis=-1)
    if image.ndim != 2:
        raise ValueError("solve_plate_quadhash expects a 2D image.")
    catalog = np.asarray(catalog, dtype=float)
    if seed is None:
        if catalog.ndim != 2 or catalog.shape[1] < 2 or len(catalog) == 0:
            raise WCSBootstrapError(
                "wcs_seed_missing",
                "quadhash: no seed RA/DEC and an empty catalog cannot anchor "
                "the tangent plane",
            )
        seed = (float(np.mean(catalog[:, 0])), float(np.mean(catalog[:, 1])))

    from astrostack.registration.star_alignment import detect_stars

    detected = detect_stars(image, threshold_factor=3.0, max_stars=params.max_stars)
    pixels = np.array([(star.x, star.y) for star in detected], dtype=float)
    if pixels.size == 0:
        pixels = pixels.reshape(0, 2)
    return solve_from_pixels(
        pixels,
        catalog,
        seed=seed,
        image_shape=image.shape,
        params=params,
        catalog_id=catalog_id,
    )
