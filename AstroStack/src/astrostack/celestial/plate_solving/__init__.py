"""Plate solving package (card 34 §5 file map).

The former single-module solver becomes a package; ``solve_plate`` keeps its
import contract for every existing caller (``pcc.py``, ``finish_guided.py``,
``main_window.py``, ``tests/test_plate_solving.py``) and dispatches on
``method``:

- ``"triangle"`` (default) — the legacy triangle/RANSAC solver moved
  verbatim to :mod:`.triangle` (doctrine 26 §7: kept until parity proves
  the quad-hash replacement).
- ``"quadhash"`` — the new ASTAP-style restricted quad-hash solver
  (:mod:`.solver`, card 34).
"""

from __future__ import annotations

from .triangle import PlateMatch, PlateSolution, solve_plate as _solve_plate_triangle
from .quads import build_quads, hash_match, lsq_fit
from .solver import QuadHashParams, solve_from_pixels, solve_plate_quadhash

__all__ = [
    "PlateMatch",
    "PlateSolution",
    "QuadHashParams",
    "build_quads",
    "hash_match",
    "lsq_fit",
    "solve_from_pixels",
    "solve_plate",
    "solve_plate_quadhash",
]


def solve_plate(image, catalog, *, method: str = "triangle", **kwargs):
    """Dispatch plate solving on ``method`` (card 34 §5).

    ``"triangle"`` (default) keeps the legacy signature/behaviour for every
    existing caller; ``"quadhash"`` routes to
    :func:`solve_plate_quadhash` (accepts ``seed``/``params``/``catalog_id``
    through ``kwargs``).  Unknown methods raise ``ValueError``.
    """
    if method == "triangle":
        return _solve_plate_triangle(image, catalog, **kwargs)
    if method == "quadhash":
        return solve_plate_quadhash(image, catalog, **kwargs)
    raise ValueError(f"Unknown plate-solving method: {method!r}")
