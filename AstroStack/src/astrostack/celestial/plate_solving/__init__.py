"""Plate solving package (card 34 §5 file map, card 43 §8 dispatcher).

The former single-module solver becomes a package; ``solve_plate`` keeps its
import contract for every existing caller (``pcc.py``, ``finish_guided.py``,
``main_window.py``, ``tests/test_plate_solving.py``) and dispatches on
``method``:

- ``"triangle"`` (default) — the legacy triangle/RANSAC solver moved
  verbatim to :mod:`.triangle` (doctrine 26 §7: kept until parity proves
  the quad-hash replacement).
- ``"quadhash"`` — the new ASTAP-style restricted quad-hash solver
  (:mod:`.solver`, card 34).
- ``"triangle-bounded"`` — the tolerant bounded similar-triangle matcher
  (:mod:`.triangle_match`, card 43).
- ``"auto"`` — quad-hash first (fast), triangle-bounded fallback on any
  typed failure; combined typed error when both fail (card 43 §8).
"""

from __future__ import annotations

import logging

from astrostack.errors import WCSBootstrapError

from .memmap_index import (
    DEFAULT_SOLVE_DEADLINE_MS,
    build_star_index,
    build_star_index_from_csv,
    build_star_index_from_siril_astro,
    clear_star_index_cache,
    ensure_allsky_siril_astidx,
    open_star_index_mmap,
    query_star_index_cone,
    query_star_index_cone_color,
    select_dominance_stars,
    solve_plate_memmap,
)
from .triangle import PlateMatch, PlateSolution, solve_plate as _solve_plate_triangle
from .quads import build_quads, hash_match, lsq_fit
from .solver import QuadHashParams, solve_from_pixels, solve_plate_quadhash
from .triangle_match import TriangleMatchParams, solve_plate_triangle

__all__ = [
    "DEFAULT_SOLVE_DEADLINE_MS",
    "PlateMatch",
    "PlateSolution",
    "QuadHashParams",
    "TriangleMatchParams",
    "build_quads",
    "build_star_index",
    "build_star_index_from_csv",
    "build_star_index_from_siril_astro",
    "clear_star_index_cache",
    "ensure_allsky_siril_astidx",
    "hash_match",
    "lsq_fit",
    "open_star_index_mmap",
    "query_star_index_cone",
    "query_star_index_cone_color",
    "select_dominance_stars",
    "solve_from_pixels",
    "solve_plate",
    "solve_plate_auto",
    "solve_plate_memmap",
    "solve_plate_quadhash",
    "solve_plate_triangle",
]

logger = logging.getLogger(__name__)


def solve_plate(image, catalog, *, method: str = "triangle", **kwargs):
    """Dispatch plate solving on ``method`` (card 34 §5, card 43 §8).

    ``"triangle"`` (default) keeps the legacy signature/behaviour for every
    existing caller; ``"quadhash"`` routes to :func:`solve_plate_quadhash`,
    ``"triangle-bounded"`` to :func:`solve_plate_triangle`, and ``"auto"``
    to :func:`solve_plate_auto` (all accept ``seed``/``params``/
    ``catalog_id`` through ``kwargs``).  Unknown methods raise ``ValueError``.
    """
    if method == "triangle":
        return _solve_plate_triangle(image, catalog, **kwargs)
    if method == "quadhash":
        return solve_plate_quadhash(image, catalog, **kwargs)
    if method == "triangle-bounded":
        return solve_plate_triangle(image, catalog, **kwargs)
    if method == "auto":
        return solve_plate_auto(image, catalog, **kwargs)
    raise ValueError(f"Unknown plate-solving method: {method!r}")


_MATCHER_FAILURE_REASONS = frozenset(
    {
        "wcs_no_match",
        "wcs_no_catalog",  # a bad seed empties the cone; triangle is seed-tolerant
        "wcs_clip_exhausted",
        "wcs_sanity_failed",
        "wcs_scale_out_of_range",
        "wcs_cross_check_failed",
    }
)


def solve_plate_auto(
    image,
    catalog,
    *,
    seed=None,
    quad_params: QuadHashParams | None = None,
    tri_params: TriangleMatchParams | None = None,
    catalog_id: str = "",
):
    """Quad-hash first (fast), triangle-bounded tolerant fallback (card 43 §8).

    The quad-hash restricted solve answers the common well-seeded case in
    its sub-second scan; when it fails a MATCHER-capability gate (anchor
    scan, clip, sanity, scale, cross-check) the bounded similar-triangle
    matcher retries with the same seed scale (translation-invariant,
    mirror-tolerant — card 43).  Input-level failures (``wcs_few_stars``,
    ``wcs_seed_missing``, ``wcs_no_catalog``) are matcher-independent and
    propagate directly — no retry, no reason laundering (doctrine 26 §5).
    Both matcher failures combine into ONE typed ``wcs_no_match`` carrying
    both reasons — the fallback is loud, never silent.
    """
    try:
        return solve_plate_quadhash(
            image, catalog, seed=seed, params=quad_params, catalog_id=catalog_id
        )
    except WCSBootstrapError as quad_exc:
        if quad_exc.reason not in _MATCHER_FAILURE_REASONS:
            raise
        seed_scale = (
            float(quad_params.pixel_scale_arcsec)
            if quad_params is not None and quad_params.pixel_scale_arcsec is not None
            else None
        )
        logger.info(
            "plate-solve: quadhash failed (%s) — trying triangle-bounded fallback",
            quad_exc.reason,
        )
        try:
            return solve_plate_triangle(
                image,
                catalog,
                seed=seed,
                params=tri_params or TriangleMatchParams(),
                catalog_id=catalog_id,
                pixel_scale_arcsec=seed_scale,
            )
        except WCSBootstrapError as tri_exc:
            raise WCSBootstrapError(
                "wcs_no_match",
                f"auto: quadhash [{quad_exc.reason}] + triangle-bounded "
                f"[{tri_exc.reason}] both failed",
            ) from tri_exc
