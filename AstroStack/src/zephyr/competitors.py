"""The rivals, reproduced faithfully — so a win is a win against what Siril
actually ships, not against a straw man.

Why this module exists
----------------------
Card 50 (``reports/research_20261106/50_...``) made the same mistake twice:
every internal A/B beat an *idea* of the competitor instead of the competitor.
Here the Lanczos-4 path is copied from Siril's own C++ (`siril-master`), which
is what `seqapplyreg` runs by default:

* ``src/core/command.c:11273-11274`` — ``regargs->interpolation =
  OPENCV_LANCZOS4; regargs->clamp = TRUE;`` for ``seqapplyreg`` (the step the
  benchmark script ``seqapplyreg -> stack`` executes).
* ``src/registration/applyreg.c:651`` — the interpolation branch, and
  ``:355`` — ``"Applying interpolation on a sequence opened as CFA is a bad
  idea"`` (a warning, not a refusal).
* ``src/opencv/opencv.cpp:533-546`` — the clamp itself: a **second** warp with
  ``OPENCV_AREA`` (the guide), then ``out < guide * CLAMPING_FACTOR`` with
  ``CLAMPING_FACTOR = 0.98`` (``opencv.cpp:56``), a 3x3 **elliptic dilation** of
  that mask, and ``copyTo(guide, out, mask)`` — i.e. a *blurred* patch replaces
  the ringing, in a 3x3 neighbourhood, and it is **not** the "clip negatives to
  zero" the source report assumed (card 04 §1.1).
* ``src/opencv/opencv.cpp:135-143`` — the destination is ``calloc``'d and the
  warp uses ``BORDER_TRANSPARENT``, so uncovered pixels are exactly ``0``.

Everything is float32, the way Siril hands data to OpenCV.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
    _CV2 = True
except Exception:  # pragma: no cover - cv2 is a declared project dependency
    _CV2 = False

from zephyr.types import ZephyrError, ZephyrConfig, channel_of

__all__ = [
    "CLAMPING_FACTOR",
    "cv2_available",
    "lanczos4_warp",
    "siril_clamped_lanczos4",
    "square_drizzle",
    "interpolate_lanczos4_numpy",
]

#: ``#define CLAMPING_FACTOR 0.98`` — siril-master/src/opencv/opencv.cpp:56
CLAMPING_FACTOR = 0.98

# 3x3 MORPH_ELLIPSE with anchor Point(-1,-1) (opencv.cpp:539-541).
_ELLIPSE3 = None if not _CV2 else cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def cv2_available() -> bool:
    return _CV2


def _require_cv2() -> None:
    if not _CV2:
        raise ZephyrError(
            "the Siril competitor needs OpenCV (import cv2 failed); refusing to "
            "benchmark against an approximation of Lanczos-4."
        )


def _forward(dx: float, dy: float) -> np.ndarray:
    """2x3 src->dst matrix (OpenCV inverts it internally for sampling)."""
    return np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float64)


def _warp(img: np.ndarray, dx: float, dy: float, flags: int) -> np.ndarray:
    h, w = img.shape
    src = np.ascontiguousarray(img, dtype=np.float32)
    dst = np.zeros((h, w), dtype=np.float32)          # calloc'd, like Siril
    return cv2.warpAffine(
        src, _forward(dx, dy), (w, h), flags=flags,
        borderMode=cv2.BORDER_TRANSPARENT, dst=dst,
    )


def lanczos4_warp(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Plain ``cv2.INTER_LANCZOS4`` affine warp — Siril with clamping off."""
    _require_cv2()
    return _warp(img, dx, dy, cv2.INTER_LANCZOS4).astype(np.float64)


def siril_clamped_lanczos4(
    img: np.ndarray, dx: float, dy: float, clamp: bool = True,
    factor: float = CLAMPING_FACTOR,
) -> np.ndarray:
    r"""Siril's **default** resample: Lanczos-4 + AREA guide + 0.98 mask + dilate.

    Direct transcription of ``cvTransformImage`` (opencv.cpp:533-546).  Returns
    float64 for comparison with the ZEPHYR path.
    """
    _require_cv2()
    out = _warp(img, dx, dy, cv2.INTER_LANCZOS4)
    if not clamp:
        return out.astype(np.float64)
    guide = _warp(img, dx, dy, cv2.INTER_AREA)
    mask = out < guide * factor
    mask = cv2.dilate(mask.astype(np.uint8), _ELLIPSE3).astype(bool)
    out[mask] = guide[mask]
    return out.astype(np.float64)


def interpolate_lanczos4_numpy(row: np.ndarray, t: float, taps: int = 4) -> np.ndarray:
    r"""Self-consistent Lanczos-4 translation of a 1-D row (no cv2 needed).

    ``out[i] = sum_{|d| < taps} L_a(t - d) f[i + d] / sum_d L_a(t - d)``, i.e. the
    standard separable kernel with **content displaced by ``+t``** — the sign is
    fixed here by construction and asserted in the test suite against
    :func:`lanczos4_warp` (which is the number that matters, because that is
    what Siril runs).  This function exists so the ringing/halo *properties* of
    the rival can be tested on machines without OpenCV; it is never used as the
    benchmark itself.
    """
    f = np.asarray(row, dtype=np.float64)
    k = np.arange(-(taps - 1), taps + 1, dtype=np.float64)
    off = t - k
    wt = np.where(np.abs(off) < float(taps), _sinc(off) * _sinc(off / float(taps)), 0.0)
    wt = wt / wt.sum()
    idx = np.arange(f.size)[:, None] + k[None, :].astype(int)
    np.clip(idx, 0, f.size - 1, out=idx)
    return f[idx] @ wt


def _sinc(x: np.ndarray) -> np.ndarray:
    """``sinc(pi x)`` with the Lanczos window already applied by the caller."""
    ax = np.abs(np.asarray(x, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.pi * ax
        val = np.where(ax < 1e-12, 1.0, np.sin(z) / z)
    return val


def square_drizzle(
    frames, shifts, params: ZephyrConfig, out_shape: tuple[int, int] | None = None,
    weights=None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Reference square-kernel drizzle (Fruchter & Hook 2002 eq. 2-5), loop form.

    This is the stage-2 rival: the algorithm ZEPHYR's drizzle reduces to at
    ``pixfrac = 1``, and the one Siril selects by default for
    ``seqapplyreg -drizzle`` (``command.c:11246-11249``: ``kernel_square``,
    ``pixel_fraction = 1.f``, ``scale = 1.f``).  Deliberately the slow,
    transparent version — input-pixel loop, ``float64`` accumulators, exact
    polygon clipping — so it can serve as the oracle every fast path is gated
    against.

    ``shifts[i] = (dx, dy)`` in **input** pixel units (content displacement);
    ``weights[i]`` is a scalar frame weight or a per-pixel weight array.
    Returns ``(image, weight)`` with NaN where the weight is zero.
    """
    from zephyr.geometry import clip_area, drop_quad

    scale = float(params.scale)
    p = 1.0 if params.pixfrac is None else float(params.pixfrac)
    frames = list(frames)
    shifts = list(shifts)
    if len(frames) != len(shifts):
        raise ZephyrError(f"frames/shifts mismatch: {len(frames)} vs {len(shifts)}")
    first = np.asarray(frames[0])
    out_h, out_w = out_shape or (
        int(round(first.shape[0] * scale)),
        int(round(first.shape[1] * scale)),
    )
    channels = 3 if params.cfa else 1
    img = np.zeros((channels, out_h, out_w), dtype=np.float64)
    wht = np.zeros((channels, out_h, out_w), dtype=np.float64)
    # UNITS (audit M6): the engine shrinks the INPUT square by p, so the drop
    # side is p*S in OUTPUT units. The first version used p in output units,
    # which made this oracle disagree with the engine in both weight and
    # coverage at S != 1 (NaN patterns differed) — every S>1 parity gate built
    # on it was measuring the oracle's bug.
    half = 0.5 * p * scale
    for fi, (frame, (dx, dy)) in enumerate(zip(frames, shifts)):
        arr = np.asarray(frame, dtype=np.float64)
        if weights is None:
            wt_map = np.ones(arr.shape, dtype=np.float64)
        else:
            w_item = np.asarray(weights[fi], dtype=np.float64)
            wt_map = w_item if w_item.ndim == 2 else np.full(arr.shape, float(w_item))
        sx, sy = float(dx), float(dy)
        for y in range(arr.shape[0]):
            for x in range(arr.shape[1]):
                val = arr[y, x]
                w = wt_map[y, x]
                if not (np.isfinite(val) and np.isfinite(w)) or w <= 0.0:
                    continue
                cx = (x + sx) * scale
                cy = (y + sy) * scale
                ox0 = max(int(np.floor(cx - half - 0.5)), 0)
                ox1 = min(int(np.ceil(cx + half + 0.5)), out_w)
                oy0 = max(int(np.floor(cy - half - 0.5)), 0)
                oy1 = min(int(np.ceil(cy + half + 0.5)), out_h)
                if ox1 <= ox0 or oy1 <= oy0:
                    continue
                quad = drop_quad(cx, cy, p * scale)
                ch = channel_of(y, x, params.cfa)
                for oy in range(oy0, oy1):
                    for ox in range(ox0, ox1):
                        area = clip_area(quad, ox - 0.5, oy - 0.5, ox + 0.5, oy + 0.5)
                        if area <= 0.0:
                            continue
                        img[ch, oy, ox] += val * area * w
                        wht[ch, oy, ox] += area * w
    out = np.full(img.shape, np.nan, dtype=np.float64)
    ok = wht > 0.0
    out[ok] = img[ok] / wht[ok]
    if params.units == "counts":
        out[ok] = out[ok] / (scale * scale)
    return out, wht
