"""Defensive guard helpers for AstroStack.

This module is the shared "matrix boundary checkpoint" toolkit.

AstroStack's processing can be modeled as three matrices flowing through the
pipeline:

* **Data matrix** -- raw frames as loaded (per-frame pixels, headers, quality
  scores).  Guard checkpoint: NaN/Inf fraction screening and corrupt-frame
  rejection (``nan_fraction``, ``assert_no_nans``, ``reject_corrupt_frames``).
* **Compute matrix** -- the stacking engine state (accumulators, weights,
  registered buffers).  Guard checkpoint: degenerate-parameter demotion
  (``precheck_stack_method``) and weight sanitation (``outlier_safe_weights``).
* **Render matrix** -- the final image handed to postprocess/export/preview.
  Guard checkpoint: range clamping (``clamp_float32``) and a last-line
  NaN/Inf assertion before any divide, log, or 8-bit conversion.

The rule of thumb: every time data crosses a matrix boundary, run the
corresponding checkpoint.  A failure caught at a boundary is cheap and
actionable ("frame 3 of 12 is 40% NaN"); the same failure caught downstream
is a mysterious black image, a color cast, or a crash deep inside numpy.

Design constraints:

* Self-contained: only ``numpy``, ``logging`` and ``math`` are imported at
  module scope.  ``astrostack.errors.StackError`` is imported lazily inside
  the functions that raise it, to avoid circular imports.
* Never-raising helpers: screening functions (``nan_fraction``,
  ``reject_corrupt_frames``) degrade gracefully (best-effort casts,
  keep-all + warning) instead of aborting the pipeline on malformed input.
"""

from __future__ import annotations

import logging
import math
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "nan_fraction",
    "assert_no_nans",
    "clamp_float32",
    "reject_corrupt_frames",
    "precheck_stack_method",
    "outlier_safe_weights",
]

logger = logging.getLogger(__name__)

# Stack methods that are statistically meaningless below 3 frames
# (sigma clipping needs enough samples for a robust mean/std).
_MULTI_FRAME_STACK_METHODS = frozenset(
    {
        "sigma_clip",
        "winsorized",
        "winsorized_sigma",
        "linear_fit",
        "weighted_sigma_clip",
    }
)


def nan_fraction(arr) -> float:
    """Return the fraction of non-finite (NaN/Inf) elements in *arr*.

    Best-effort and never raises:

    * empty input -> ``0.0``
    * input is converted with ``np.asarray`` first
    * object / non-numeric arrays get a best-effort ``float`` cast; elements
      that cannot be cast are counted as non-finite (conservative)

    Returns 0.0 for anything that cannot be interpreted at all rather than
    raising, so callers can use it directly as a gate.
    """
    try:
        a = np.asarray(arr)
    except Exception:  # pragma: no cover - extremely defensive
        logger.debug("nan_fraction: np.asarray failed; treating as 0.0")
        return 0.0

    if a.dtype == object:
        # Best-effort float cast; uncastable elements count as non-finite.
        flat = np.asarray(a, dtype=object).ravel()
        if flat.size == 0:
            return 0.0
        non_finite = 0
        for item in flat:
            try:
                v = float(item)
                if not math.isfinite(v):
                    non_finite += 1
            except (TypeError, ValueError):
                non_finite += 1
        return non_finite / flat.size

    try:
        if a.size == 0:
            return 0.0
        isfinite = np.isfinite(a)
    except TypeError:
        # Non-numeric dtype (e.g. strings): conservatively treat every
        # element as non-finite so callers reject the buffer.
        return 1.0 if a.size else 0.0
    except Exception:  # pragma: no cover - extremely defensive
        logger.debug("nan_fraction: isfinite failed; treating as 0.0")
        return 0.0

    total = isfinite.size
    if total == 0:
        return 0.0
    return float(np.count_nonzero(~isfinite)) / float(total)


def assert_no_nans(arr, where: str = "") -> None:
    """Raise :class:`StackError` if *arr* contains any NaN/Inf element.

    This is the hard gate used at Render-matrix boundaries; NaN screening is
    the job of :func:`nan_fraction`, this is the "stop the line" assertion.

    Raises
    ------
    astrostack.errors.StackError
        With a message of the form
        ``"NaN/Inf poisoning at {where}: {n}/{total} non-finite ({frac:.2%})"``.
    """
    frac = nan_fraction(arr)
    if frac > 0.0:
        from astrostack.errors import StackError  # lazy: avoid circulars

        try:
            a = np.asarray(arr)
            total = a.size
            n = int(round(frac * total))
        except Exception:  # pragma: no cover
            total, n = 0, 0
        raise StackError(
            f"NaN/Inf poisoning at {where}: {n}/{total} non-finite ({frac:.2%})"
        )


def clamp_float32(
    arr,
    lo: float | None = 0.0,
    hi: float | None = None,
) -> np.ndarray:
    """Return a **new** float32 array clamped to ``[lo, hi]``.

    * ``None`` skips a bound (default: ``lo=0.0``, no upper bound).
    * NaNs pass through untouched -- :func:`assert_no_nans` is the NaN gate;
      this function only sanitises range.
    * Accepts any input dtype (float16/32/64, int, bool, uint...).
    """
    a = np.asarray(arr, dtype=np.float32)
    if lo is not None:
        a = np.maximum(a, np.float32(lo))
    if hi is not None:
        a = np.minimum(a, np.float32(hi))
    return a


def _strided_sample(plane: np.ndarray) -> np.ndarray:
    """Return a strided sample of a 2-D plane (cheap proxy statistics)."""
    h, w = plane.shape
    step_y = max(1, h // 32)
    step_x = max(1, w // 32)
    return plane[::step_y, ::step_x]


def _plane_is_corrupt(plane: np.ndarray, min_finite_frac: float) -> bool:
    """Decide whether one (H, W) plane is corrupt.

    Corrupt means: fewer than *min_finite_frac* finite values, OR a flat
    all-black garbage buffer (strided-sample variance == 0 AND MAD == 0).
    """
    sample = _strided_sample(plane).astype(np.float64, copy=False)

    finite = np.isfinite(sample)
    finite_frac = float(np.count_nonzero(finite)) / float(sample.size)
    if finite_frac < min_finite_frac:
        return True

    vals = sample[finite]
    if vals.size == 0:
        return True

    var = float(np.var(vals))
    if var > 0.0:
        return False

    # variance == 0 on the sample: only corrupt if it is also flat under MAD
    # (guards against pathological var rounding on near-constant data).
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    return mad == 0.0


def reject_corrupt_frames(
    frames,
    max_nan_frac: float = 0.05,
) -> np.ndarray:
    """Return a boolean keep-mask of shape ``(N,)`` for a stack of frames.

    A frame is corrupt (mask False) when any of:

    * its finite fraction is below ``1 - max_nan_frac``;
    * its strided sample has ``variance == 0`` **and** ``MAD == 0``
      (all-black / constant garbage; legit low-noise frames keep a nonzero
      MAD almost always, but the cheap guard uses both statistics so a
      perfectly flat calibration-like frame is still caught).

    Accepted inputs: ``(N, H, W)`` arrays, ``(N, C, H, W)`` arrays, or any
    iterable of 2-D / 3-D frames.  Never raises: on malformed input it
    degrades to "keep all" and logs a warning.
    """
    try:
        stack = np.asarray(frames)
        if stack.ndim < 3 or stack.shape[0] == 0:
            raise ValueError
    except Exception:
        # List of frames with mismatched shapes etc. -- keep everything.
        n = len(frames) if isinstance(frames, (list, tuple)) or hasattr(frames, "__len__") else 0
        if n == 0:
            try:
                n = len(list(frames))  # type: ignore[arg-type]
            except Exception:
                n = 0
        logger.warning(
            "reject_corrupt_frames: unexpected frame layout; keeping all %d frames",
            n,
        )
        return np.ones(max(int(n), 0), dtype=bool)

    min_finite_frac = max(0.0, 1.0 - float(max_nan_frac))
    n = stack.shape[0]
    keep = np.ones(n, dtype=bool)

    if stack.ndim == 3:  # (N, H, W)
        planes_per_frame = ((stack[i],) for i in range(n))
    elif stack.ndim == 4:  # (N, C, H, W)
        planes_per_frame = (
            (stack[i, c] for c in range(stack.shape[1])) for i in range(n)
        )
    else:
        logger.warning(
            "reject_corrupt_frames: ndim=%d not understood; keeping all frames",
            stack.ndim,
        )
        return keep

    for i, planes in enumerate(planes_per_frame):
        try:
            corrupt = all(
                _plane_is_corrupt(np.asarray(p), min_finite_frac) for p in planes
            )
        except Exception:
            logger.warning(
                "reject_corrupt_frames: frame %d inspection failed; keeping it", i
            )
            continue
        if corrupt:
            keep[i] = False
            logger.warning("reject_corrupt_frames: frame %d flagged corrupt", i)

    return keep


def precheck_stack_method(n_frames: int, method: str) -> str:
    """Demote statistically-meaningless stack methods for tiny stacks.

    Methods in ``{"sigma_clip", "winsorized", "winsorized_sigma",
    "linear_fit", "weighted_sigma_clip"}`` need at least 3 frames; below
    that they silently degrade to median-like behaviour or divide by zero.
    Returns ``"median"`` (with a logged warning) when demotion applies,
    otherwise *method* unchanged.
    """
    try:
        n = int(n_frames)
    except (TypeError, ValueError):
        return method
    if method in _MULTI_FRAME_STACK_METHODS and n < 3:
        logger.warning(
            "precheck_stack_method: only %d frame(s) for '%s'; falling back to 'median'",
            n,
            method,
        )
        return "median"
    return method


def outlier_safe_weights(
    scores,
    weight_power: float = 1.0,
) -> np.ndarray:
    """Convert per-frame quality scores to non-negative, finite weights.

    * non-finite scores -> weight 0
    * negative scores -> weight 0
    * ``score ** weight_power`` otherwise
    * if **all** weights end up zero, return uniform 1s so weighted sums
      never divide by zero.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    if s.size == 0:
        return np.ones(0, dtype=np.float64)

    finite = np.isfinite(s)
    positive = finite & (s > 0.0)

    w = np.zeros(s.shape, dtype=np.float64)
    if positive.any():
        power = float(weight_power)
        if not math.isfinite(power):
            power = 1.0
        safe = np.clip(s[positive], 0.0, None) ** power
        w[positive] = np.where(np.isfinite(safe), safe, 0.0)
        w[~np.isfinite(w)] = 0.0
        w[w < 0.0] = 0.0

    if not w.any():
        logger.debug(
            "outlier_safe_weights: all weights zero; using uniform weights"
        )
        return np.ones(s.shape, dtype=np.float64)
    return w
