"""Exact drop/pixel overlap geometry — the one place polygon math lives.

Shared by :mod:`zephyr.drizzle` (fast gather) and
:mod:`zephyr.competitors` (the reference drizzle), so the rival and the engine
cannot disagree about what "area of overlap" means.

Reference: Fruchter & Hook 2002, PASP 114, 144 (drizzle, square kernel);
Sutherland & Hodgman 1974, CACM 17(2), 66-71 (convex clipping); the same closed
form Siril uses in ``src/drizzle/cdrizzlebox.c`` (``sgarea``/``boxer``).
"""

from __future__ import annotations

import numpy as np

from zephyr.types import ZephyrError

__all__ = ["drop_quad", "clip_area", "map_corners", "unit_square", "channel_of_matrix"]


def unit_square() -> np.ndarray:
    """The input pixel square in its own coordinates, CCW, closed-safe order."""
    return np.array(
        [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], dtype=np.float64
    )


def channel_of_matrix(cfa: str | None, height: int, width: int):
    """``(H, W)`` int8 map of channel index per *detector* pixel, or ``None``.

    Channel identity is decided in detector coordinates and never inferred from
    the output grid: that is the difference between CFA drizzle (each photosite
    keeps its own colour, Fruchter & Hook 2002 §3) and interpolating a mosaic
    (which mixes colours and is what Siril warns about in
    ``applyreg.c:355``).
    """
    if cfa is None:
        return None
    from zephyr.types import CFA_LAYOUT, validate_cfa

    layout = np.array([c for _, _, c in CFA_LAYOUT[validate_cfa(cfa)]],
                      dtype=np.int8).reshape(2, 2)
    yy, xx = np.indices((height, width))
    return layout[yy & 1, xx & 1]


def drop_quad(cx: float, cy: float, side: float) -> np.ndarray:
    r"""Axis-aligned square of full side ``side`` centred at ``(cx, cy)``.

    ``side`` is expressed in the units of the centre.  For drizzle that means
    input units (``p``) when the centre is an input pixel and **output** units
    (``p*S``) when the centre is an output pixel — the two conventions meet in
    ``competitors.square_drizzle``, whose first version passed ``p`` in output
    units and disagreed with the engine at ``S != 1`` (audit M6).  A drop of
    side ``p`` in input units covers area ``p^2`` of one input pixel; ``p = 1``
    is shift-and-add (F&H 2002 §2).
    """
    if not np.isfinite(cx) or not np.isfinite(cy):
        raise ZephyrError(f"drop centre must be finite, got ({cx}, {cy})")
    if not np.isfinite(side) or side <= 0.0:
        raise ZephyrError(f"drop side must be finite and > 0, got {side}")
    h = 0.5 * float(side)
    return np.array(
        [
            [cx - h, cy - h],
            [cx + h, cy - h],
            [cx + h, cy + h],
            [cx - h, cy + h],
        ],
        dtype=np.float64,
    )


def map_corners(corners: np.ndarray, matrix: np.ndarray, model: str) -> np.ndarray:
    """Map drop corners into output space with an affine (2x3) or 3x3 map.

    ``model="affine"`` reproduces the historical ``x @ A.T + t`` bit-for-bit;
    ``model="homography"`` divides by ``w`` and refuses ``w <= 0`` — a drop
    flipped behind the camera is a bad transform, never a pixel to skip.
    """
    pts = np.asarray(corners, dtype=np.float64)
    m = np.asarray(matrix, dtype=np.float64)
    if model == "affine":
        if m.shape != (2, 3):
            raise ZephyrError(f"affine needs 2x3, got {m.shape}")
        return pts @ m[:, :2].T + m[:, 2]
    if model != "homography":
        raise ZephyrError(f"unknown model {model!r}")
    if m.shape != (3, 3):
        raise ZephyrError(f"homography needs 3x3, got {m.shape}")
    hom = np.column_stack((pts, np.ones(len(pts))))
    mapped = hom @ m.T
    w = mapped[:, 2]
    if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        raise ZephyrError(
            "transform maps a drop corner to w <= 0 or non-finite; refusing to "
            "drizzle an invalid projective map"
        )
    return mapped[:, :2] / w[:, None]


def _clip_half(pts: list, axis: int, bound: float, keep_ge: bool) -> list:
    out: list = []
    n = len(pts)
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        ina = a[axis] >= bound if keep_ge else a[axis] <= bound
        inb = b[axis] >= bound if keep_ge else b[axis] <= bound
        if ina:
            out.append(a)
        if ina != inb:
            denom = b[axis] - a[axis]
            if denom != 0.0:
                t = (bound - a[axis]) / denom
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def clip_area(poly: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> float:
    """Exact area of a convex polygon clipped to the box ``[x0,x1] x [y0,y1]``.

    Four half-plane clips (Sutherland-Hodgman), then the shoelace formula.
    Exact for any convex overlap (triangle, quad, pentagon, hexagon), so the
    drizzle weight is the true geometric coverage, not a sampled proxy.
    """
    pts = [(float(px), float(py)) for px, py in np.asarray(poly, dtype=np.float64)]
    for axis, bound, keep_ge in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        pts = _clip_half(pts, axis, bound, keep_ge)
        if len(pts) < 3:
            return 0.0
    area = 0.0
    for i in range(len(pts)):
        xa, ya = pts[i]
        xb, yb = pts[(i + 1) % len(pts)]
        area += xa * yb - xb * ya
    return abs(area) * 0.5
