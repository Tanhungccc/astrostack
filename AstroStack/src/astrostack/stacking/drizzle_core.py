"""Drizzle v2 core — pure CPU reference (no I/O, no FITS).

Implements Fruchter & Hook (2002) eq. (2)–(5) on raw input pixels:

    W_o = Σ_i a_io · w_i · W_f
    I_o = [Σ_i d_i · a_io · w_i · W_f] / W_o / S²      (units="counts")

``a_io`` is the exact area of the intersection between the mapped input
pixel (a quadrilateral, after shrinking by ``pixfrac`` in INPUT space) and
the output pixel square.  The affine maps INPUT pixel centres to OUTPUT
pixel centres and already includes the drizzle scale (``S``); ``S`` itself
is used only for the final counts-per-output-pixel normalisation.

The core is deliberately a slow, transparent reference: callers that need
speed use a Numba/CuPy kernel with the same contract and are gated on
parity against this module (doctrine 26 rules 2, 3, 10).

References
----------
Fruchter & Hook 2002, PASP 114, 144, eq. (2)–(5)
    https://arxiv.org/abs/astro-ph/9808087
Siril ``src/drizzle/cdrizzlebox.c`` — ``boxer`` / ``sgarea`` closed form
    (independent oracle for the polygon area).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from astrostack.errors import StackError

__all__ = [
    "DrizzleParams",
    "DrizzleBand",
    "new_band",
    "drizzle_accumulate",
    "forward_affine_from_source_map",
    "drizzle_finalize",
    "DrizzleStackResult",
    "drizzle_stack",
    "channel_of",
    "clip_area",
]

_CFA_LAYOUT = {
    "RGGB": ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2)),
    "GRBG": ((0, 0, 1), (0, 1, 0), (1, 0, 2), (1, 1, 1)),
    "BGGR": ((0, 0, 2), (0, 1, 1), (1, 0, 1), (1, 1, 0)),
    "GBRG": ((0, 0, 1), (0, 1, 2), (1, 0, 0), (1, 1, 1)),
}


def forward_affine_from_source_map(
    source_map: np.ndarray, scale: float, *, y0: int = 0
) -> np.ndarray:
    r"""Convert an output->source registration map into the core's affine.

    ``RegistrationEstimate.source_map`` maps *output* sensor coordinates to
    *source* sensor coordinates,

        x_src = A @ x_out + t          (A = 2x2 linear part, t = offset)

    while the drizzle core consumes the forward map *input pixel centre ->
    output pixel centre* with the drizzle scale already folded in:

        x_out_px = S * (A^{-1} @ (x_src - t))
                 = (S * A^{-1}) @ x_src - S * A^{-1} @ t

    so ``M = S * A^{-1}`` and ``b = -S * A^{-1} @ t``.  ``y0`` subtracts a
    band's global output-row origin from the local output row (band
    streaming).  A singular ``A`` is a registration bug, never a reason to
    fall back to translation-only.

    References: Fruchter & Hook 2002, PASP 114, 144, §2 (output scale);
    the same closed form is used by Siril ``cdrizzlebox.c`` for its
    per-frame pixel maps.
    """
    m = np.asarray(source_map, dtype=np.float64)
    if m.shape != (2, 3):
        raise StackError(f"source_map must be 2x3, got {m.shape}")
    linear = m[:, :2]
    try:
        inv = np.linalg.inv(linear)
    except np.linalg.LinAlgError as exc:
        raise StackError(
            "registration source_map is singular; refusing to drizzle "
            "frames with a degenerate transform."
        ) from exc
    a = inv * float(scale)
    b = -float(scale) * (inv @ m[:, 2])
    return np.array(
        [
            [a[0, 0], a[0, 1], b[0]],
            [a[1, 0], a[1, 1], b[1] - float(y0)],
        ]
    )


@dataclass(frozen=True)
class DrizzleParams:
    """Frozen drizzle contract.  ``kernel`` is square-only by design."""

    scale: float = 1.0
    pixfrac: float = 1.0
    kernel: str = "square"
    units: str = "counts"          # "counts" (F&H) | "cps" (surface brightness)
    cfa: str | None = None         # "RGGB" | "GRBG" | "BGGR" | "GBRG" | None
    model: str = "affine"          # "affine" (2x3) | "homography" (3x3)

    def __post_init__(self) -> None:
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise StackError(f"drizzle scale must be > 0, got {self.scale!r}")
        if not 0.0 < self.pixfrac <= 1.0:
            raise StackError(f"drizzle pixfrac must be in (0, 1], got {self.pixfrac!r}")
        if self.model not in {"affine", "homography"}:
            raise StackError(
                f"drizzle model must be 'affine' or 'homography', got {self.model!r}"
            )
        if self.kernel != "square":
            raise NotImplementedError(
                f"drizzle kernel {self.kernel!r} is not implemented; only "
                "'square' preserves flux by construction. gaussian/lanczos/"
                "turbo need their own card and gate."
            )
        if self.units not in {"counts", "cps"}:
            raise StackError(f"drizzle units must be 'counts' or 'cps', got {self.units!r}")
        if self.cfa is not None:
            cfa = str(self.cfa).upper()
            if cfa not in _CFA_LAYOUT:
                raise StackError(f"unknown CFA pattern {self.cfa!r}")
            object.__setattr__(self, "cfa", cfa)


@dataclass(frozen=True)
class DrizzleStackResult:
    """Result of :func:`drizzle_stack` (counts/cps per params.units)."""

    image: np.ndarray          # (C, H_out, W_out) float32, NaN = no coverage
    weight: np.ndarray         # (C, H_out, W_out) float32, 0 = no coverage
    ncont: np.ndarray          # (H_out, W_out) uint16 contributions
    stats: dict


def drizzle_stack(
    frames,
    affines,
    params: DrizzleParams,
    output_shape: tuple[int, int],
    *,
    weights=None,
    frame_weights=None,
) -> DrizzleStackResult:
    """Accumulate N in-memory raw frames through the pure core.

    ``frames[i]`` is a 2-D raw mosaic; ``affines[i]`` is the forward
    map (input pixel centre -> output pixel centre, scale included).
    This is the reference driver used by tests and by the out-of-core
    band driver: it deliberately holds all input frames, so callers
    with a large dataset must chunk them.
    """
    frames = list(frames)
    affines = list(affines)
    if len(frames) != len(affines):
        raise StackError(
            f"frames/affines length mismatch: {len(frames)} vs {len(affines)}"
        )
    out_h, out_w = int(output_shape[0]), int(output_shape[1])
    if out_h <= 0 or out_w <= 0:
        raise StackError(f"output_shape must be positive, got {output_shape}")
    channels = 3 if params.cfa else 1
    band = new_band(0, out_h, out_w, channels)
    n_hit = n_miss = 0
    for index, (frame, affine) in enumerate(zip(frames, affines)):
        w_frame = None if weights is None else weights[index]
        fw = 1.0 if frame_weights is None else float(frame_weights[index])
        report = drizzle_accumulate(band, frame, w_frame, affine, params, fw)
        n_hit += int(report["nhit"])
        n_miss += int(report["nmiss"])
    image, weight, ncont = drizzle_finalize(band, params)
    stats = {
        "n_frames": len(frames),
        "output_shape": (out_h, out_w),
        "channels": channels,
        "scale": params.scale,
        "pixfrac": params.pixfrac,
        "units": params.units,
        "kernel": params.kernel,
        "cfa": params.cfa,
        "nhit": n_hit,
        "nmiss": n_miss,
        "covered_pixels": int((weight > 0).any(axis=0).sum()),
    }
    return DrizzleStackResult(image, weight, ncont, stats)


@dataclass
class DrizzleBand:
    """Accumulator for output rows ``[y0, y0 + height)``.

    Arrays are float64: the final ``1/S²`` division is applied once in
    :func:`drizzle_finalize`, keeping ``img`` as ``Σ d·a·w`` so tests can
    compare directly with F&H eq. (5).
    """

    y0: int
    height: int
    width: int
    channels: int
    img: np.ndarray
    wht: np.ndarray
    ncont: np.ndarray


def new_band(y0: int, height: int, width: int, channels: int) -> DrizzleBand:
    if height <= 0 or width <= 0 or channels <= 0:
        raise StackError("drizzle band dimensions must be positive")
    return DrizzleBand(
        y0=int(y0),
        height=int(height),
        width=int(width),
        channels=int(channels),
        img=np.zeros((channels, height, width), dtype=np.float64),
        wht=np.zeros((channels, height, width), dtype=np.float64),
        ncont=np.zeros((height, width), dtype=np.uint16),
    )


def channel_of(y: int, x: int, cfa: str | None) -> int:
    """CFA colour index for sensor pixel ``(y, x)``; mono -> 0."""
    if cfa is None:
        return 0
    layout = _CFA_LAYOUT[str(cfa).upper()]
    return layout[(y & 1) * 2 + (x & 1)][2]


def _clip_half(poly: list[tuple[float, float]], axis: int, bound: float, keep_ge: bool) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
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
    """Exact area of a convex quadrilateral clipped to an axis-aligned box.

    Sutherland–Hodgman against the four half-planes, then the shoelace
    formula.  The box is a pixel square ``[x0,x1] × [y0,y1]``.
    """
    pts = [(float(px), float(py)) for px, py in np.asarray(poly, dtype=np.float64)]
    for axis, bound, keep_ge in (
        (0, x0, True),
        (0, x1, False),
        (1, y0, True),
        (1, y1, False),
    ):
        pts = _clip_half(pts, axis, bound, keep_ge)
        if len(pts) < 3:
            return 0.0
    area = 0.0
    for i in range(len(pts)):
        xa, ya = pts[i]
        xb, yb = pts[(i + 1) % len(pts)]
        area += xa * yb - xb * ya
    return abs(area) * 0.5


def _map_quad(
    corners: np.ndarray, matrix: np.ndarray, model: str
) -> np.ndarray:
    """Map four input-square corners into output space.

    ``model="affine"`` is the historical ``x @ A.T + t`` path (bit-identical
    to the pre-homography code).  ``model="homography"`` applies the full
    3x3 projective map and divides by ``w = H[2] @ [x, y, 1]``; a non-
    positive or non-finite ``w`` is a bad transform, not a pixel to skip.
    """
    pts = np.asarray(corners, dtype=np.float64)
    if model == "affine":
        return pts @ matrix[:, :2].T + matrix[:, 2]
    if model != "homography":
        raise StackError(f"unknown drizzle model {model!r}")
    homogeneous = np.column_stack((pts, np.ones(len(pts), dtype=np.float64)))
    mapped = homogeneous @ np.asarray(matrix, dtype=np.float64).T
    w = mapped[:, 2]
    if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        raise StackError(
            "homography maps a drop corner to w <= 0 (or non-finite); "
            "refusing to drizzle an invalid projective transform."
        )
    return mapped[:, :2] / w[:, None]


def drizzle_accumulate(
    band: DrizzleBand,
    data: np.ndarray,
    weight: np.ndarray | None,
    affine: np.ndarray,
    params: DrizzleParams,
    frame_weight: float = 1.0,
) -> dict:
    """Accumulate one raw input frame (2-D mosaic) into ``band`` in place.

    ``affine`` is the FORWARD map (input pixel centre -> output pixel
    centre) and must already contain ``params.scale``.  Non-finite input
    pixels are skipped (``nmiss``); output pixels with no contribution stay
    at weight 0 and finalise as NaN.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise StackError(f"drizzle_accumulate expects a 2-D raw frame, got {arr.shape}")
    matrix = np.asarray(affine, dtype=np.float64)
    expected = (3, 3) if params.model == "homography" else (2, 3)
    if matrix.shape != expected:
        raise StackError(
            f"{params.model} drizzle needs a {expected[0]}x{expected[1]} "
            f"matrix, got {matrix.shape}"
        )
    h, w = arr.shape
    if weight is None:
        wt_frame = np.ones((h, w), dtype=np.float64)
    else:
        wt_frame = np.asarray(weight, dtype=np.float64)
        if wt_frame.shape != (h, w):
            raise StackError(
                f"weight shape {wt_frame.shape} does not match data {arr.shape}"
            )
    fw = float(frame_weight)
    if not np.isfinite(fw) or fw < 0:
        raise StackError(f"frame_weight must be finite and >= 0, got {frame_weight!r}")

    half = 0.5 * float(params.pixfrac)
    channels = band.channels
    nhit = 0
    nmiss = 0
    for y in range(h):
        for x in range(w):
            value = arr[y, x]
            wt = wt_frame[y, x] * fw
            if not np.isfinite(value) or not np.isfinite(wt) or wt <= 0.0:
                nmiss += 1
                continue
            corners = np.array(
                [
                    [x - half, y - half],
                    [x + half, y - half],
                    [x + half, y + half],
                    [x - half, y + half],
                ],
                dtype=np.float64,
            )
            mapped = _map_quad(corners, matrix, params.model)
            xmin = int(np.floor(mapped[:, 0].min()))
            xmax = int(np.ceil(mapped[:, 0].max()))
            ymin = int(np.floor(mapped[:, 1].min()))
            ymax = int(np.ceil(mapped[:, 1].max()))
            xmin = max(xmin, 0)
            xmax = min(xmax, band.width - 1)
            ymin = max(ymin, band.y0)
            ymax = min(ymax, band.y0 + band.height - 1)
            hit = False
            for oy in range(ymin, ymax + 1):
                ly = oy - band.y0
                for ox in range(xmin, xmax + 1):
                    area = clip_area(mapped, ox - 0.5, oy - 0.5, ox + 0.5, oy + 0.5)
                    if area <= 0.0:
                        continue
                    c = channel_of(y, x, params.cfa)
                    if c >= channels:
                        raise StackError(f"channel {c} outside band channels {channels}")
                    band.img[c, ly, ox] += value * area * wt
                    band.wht[c, ly, ox] += area * wt
                    if band.ncont[ly, ox] < np.iinfo(np.uint16).max:
                        band.ncont[ly, ox] += 1
                    hit = True
                    nhit += 1
            if not hit:
                nmiss += 1
    return {"nhit": nhit, "nmiss": nmiss}


def drizzle_finalize(band: DrizzleBand, params: DrizzleParams):
    """Return ``(img, weight, ncont)`` float32, with NaN where weight is 0.

    ``counts`` divides by ``S²`` (F&H eq. 5); ``cps`` keeps surface
    brightness.  Empty pixels are NaN with weight 0 — they are never filled.
    """
    img = np.full_like(band.img, np.nan, dtype=np.float64)
    mask = band.wht > 0.0
    img[mask] = band.img[mask] / band.wht[mask]
    if params.units == "counts":
        img[mask] = img[mask] / (params.scale * params.scale)
    wht = np.where(mask, band.wht, 0.0).astype(np.float32)
    return img.astype(np.float32), wht, band.ncont.copy()
