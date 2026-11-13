"""Cosmetic correction: hot/cold pixel removal on the raw CFA mosaic.

Runs BEFORE debayer (Siril ``cosmetic_correction`` semantics): a hot pixel
collapses to one mosaic site, so it can be replaced by the median of the
same-colour neighbours.  After debayer the defect has already been smeared
into an RGB blob and is no longer separable from real signal.

Two detectors are combined (either one triggers replacement):

- deviation: pixel deviates from its same-colour neighbourhood median AND
  from the local cross-channel median by more than ``sigma`` local MADs.
  A real star is bright in all channels and extended; a hot pixel is a
  single-site spike in one channel class.
- absolute: pixel exceeds ``hot_threshold`` ADU outright (saturated dark
  current).  Disabled by default (None) — with a master dark the deviation
  test is enough.

Only replaced pixels change; everything else is bit-identical.
"""

from __future__ import annotations

import logging

import numpy as np


def _gpu_nanmedian_axis0(work: np.ndarray, finite: np.ndarray):
    """GPU path for :func:`_nanmedian_axis0` (CuPy).  Returns None on any
    failure so the caller keeps the CPU result."""
    try:
        import cupy as cp

        gw = cp.where(cp.asarray(finite), cp.asarray(work), cp.inf)
        gw.sort(axis=0)
        counts = cp.asarray(finite).sum(axis=0)
        idx_lo = cp.maximum((counts - 1) // 2, 0)[None].astype(cp.intp)
        idx_hi = (counts // 2)[None].astype(cp.intp)
        lo = cp.take_along_axis(gw, idx_lo, axis=0)[0]
        hi = cp.take_along_axis(gw, idx_hi, axis=0)[0]
        out = cp.where(counts > 0, 0.5 * (lo + hi), cp.nan)
        return cp.asnumpy(out).astype(np.float32)
    except Exception:
        return None


_FAST_MEDIAN: object | None = None


def _fast_nanmedian_axis0(stack: np.ndarray) -> np.ndarray | None:
    """Numba fast path for :func:`_nanmedian_axis0` (bit-identical).

    Returns None on any failure so the caller keeps the numpy result.
    The import is lazy: numba is an optional dependency.
    """
    global _FAST_MEDIAN
    if _FAST_MEDIAN is None:
        try:
            from astrostack.algorithms.fast_kernels import (
                fast_nanmedian_axis0 as _FAST_MEDIAN,
            )
        except Exception:
            _FAST_MEDIAN = False
    if _FAST_MEDIAN is False:
        return None
    try:
        return _FAST_MEDIAN(stack)
    except Exception:
        return None


def _gpu_path_available() -> bool:
    """True when a CUDA device is active per the app's GPU policy.

    Consults ``astrostack.gpu.gpu_available()`` so the CuPy route only
    fires when the device is actually cuda AND the policy has not forced
    CPU (``ASTROSTACK_GPU=0``) — ``_gpu_nanmedian_axis0`` itself imports
    cupy directly and would otherwise run on a GPU even in CPU-forced
    runs, silently changing reduction order.  The probe is cached by
    ``astrostack.gpu`` after the first call, so this is cheap.
    """
    try:
        from astrostack.gpu import gpu_available

        return gpu_available()
    except Exception:
        return False


def _nanmedian_axis0(stack: np.ndarray) -> np.ndarray:
    """Median along axis 0 ignoring NaN — sort-based, no masked arrays.

    ``np.nanmedian`` on an (8, H, W) stack routes through numpy's
    masked-array path (``np.ma.extras._median``), which builds float64
    masked copies and sorts them — this was the dominant cost of cosmetic
    correction (~12 s/frame on 8 MP, 84 % of the whole pipeline).  The
    equivalent below sorts once in-place (NaN→+inf lands at the end) and
    gathers the middle order statistics.  The cosmetic neighbour stacks
    take the Numba kernel path: cosmetic builds K=4 (cross) and K=8
    (same-colour) float32 stacks, the kernel is buffered/verified to
    K<=16 and bit-identical to this sort-based reduction (S18, pinned
    in ``test_fast_kernels.TestFastNanmedianAxis0``); the wrapper
    rejects K>16 so widening the gate requires a kernel buffer
    change.  Large stacks go through CuPy when cuda; the CPU fallback
    is bit-identical.
    """
    if stack.ndim == 3 and stack.shape[0] <= 16 and stack.dtype == np.float32:
        fast = _fast_nanmedian_axis0(stack)
        if fast is not None:
            return fast
    finite = np.isfinite(stack)
    work = np.where(finite, stack, np.inf).astype(np.float32, copy=False)
    if work.nbytes >= 16_000_000 and _gpu_path_available():
        gpu = _gpu_nanmedian_axis0(work, finite)
        if gpu is not None:
            return gpu
    work.sort(axis=0)
    counts = finite.sum(axis=0)
    idx_lo = np.maximum((counts - 1) // 2, 0)[None].astype(np.intp)
    idx_hi = (counts // 2)[None].astype(np.intp)
    lo = np.take_along_axis(work, idx_lo, axis=0)[0]
    hi = np.take_along_axis(work, idx_hi, axis=0)[0]
    out = 0.5 * (lo + hi)
    return np.where(counts > 0, out, np.nan).astype(np.float32)


def _nanmax_axis0(stack: np.ndarray) -> np.ndarray:
    """Max along axis 0 ignoring NaN (NaN→-inf before the reduction)."""
    work = np.where(np.isfinite(stack), stack, -np.inf).astype(np.float32, copy=False)
    return work.max(axis=0)


def _gpu_nanmedian_cp(stack, finite=None):
    """CuPy median along axis 0 ignoring NaN — 10× faster than numpy's
    masked-array path and bit-identical to ``np.nanmedian``."""
    import cupy as cp

    return cp.nanmedian(stack, axis=0)


def _gpu_nanmedian_axis0_device(stack2d):
    """Sort-based median along axis 0 ignoring NaN, staying on device.

    Like :func:`_gpu_nanmedian_axis0` but returns a CuPy array (the caller
    is mid-GPU-pipeline and must not round-trip through host memory).
    """
    import cupy as cp

    finite = cp.isfinite(stack2d)
    work = cp.where(finite, stack2d, cp.inf).astype(cp.float32, copy=False)
    work.sort(axis=0)
    counts = finite.sum(axis=0, dtype=cp.intp)
    idx_lo = cp.maximum((counts - 1) // 2, 0)[None].astype(cp.intp)
    idx_hi = (counts // 2)[None].astype(cp.intp)
    lo = cp.take_along_axis(work, idx_lo, axis=0)[0]
    hi = cp.take_along_axis(work, idx_hi, axis=0)[0]
    out = 0.5 * (lo + hi)
    return cp.where(counts > 0, out, cp.nan).astype(cp.float32)


def _gpu_nanmedian_lastaxis_sorted(stack):
    """Sorted reference median (parity oracle only; CUB costs 3.4 s/call 1).

    Rows of ``stack`` (shape ``(B, N)``) are sorted with NaN→+inf landing at
    the end; the middle order statistics of the finite runs are gathered.
    Kept verbatim as the independent anchor for the radix-select path
    (``tests/test_select_parity.py`` pins the two bit-for-bit); production
    must not call it — ``ndarray.sort`` builds CUB device code at run time
    on every process (measured 3.4 s for an (8, 2073600) batch).
    """
    import cupy as cp

    finite = cp.isfinite(stack)
    work = cp.where(finite, stack, cp.inf).astype(cp.float32, copy=False)
    work.sort(axis=-1)
    counts = finite.sum(axis=-1, dtype=cp.intp)
    idx_lo = cp.maximum((counts - 1) // 2, 0)
    idx_hi = counts // 2
    rows = cp.arange(stack.shape[0])
    lo = work[rows, idx_lo]
    hi = work[rows, idx_hi]
    out = 0.5 * (lo + hi)
    return cp.where(counts > 0, out, cp.nan).astype(cp.float32)


def _gpu_nanmedian_lastaxis(stack):
    """Median along the last axis ignoring NaN (CuPy), for batched subgrids.

    P6: radix select instead of ``ndarray.sort``.  Same two order
    statistics and the same float32 ``0.5 * (lo + hi)``, so the result is
    bit-identical to :func:`_gpu_nanmedian_lastaxis_sorted` (pinned by
    ``tests/test_select_parity.py``), but O(N) and without the CUB runtime
    build that dominated the fused cold run (P5 card §8).
    """
    import cupy as cp

    from astrostack.gpu.select_kernels import median_lastaxis_device

    return median_lastaxis_device(cp, stack)


def _cosmetic_gpu_batch_core(v, sigma: float, warm_fraction: float):
    """Device-resident fused cosmetic for a CuPy batch ``(B, H, W)``.

    All neighbour medians / gates / warm repair stay on the device; the
    caller decides when to download once.  Logic-identical to
    :func:`_cosmetic_gpu` per frame (itself bit-identical to
    :func:`cosmetic_correction` on the CPU path).
    """
    import cupy as cp

    batch, height, width = v.shape
    finite = cp.isfinite(v)

    ys, xs = cp.mgrid[-2:3, -2:3]
    keep = ((cp.abs(ys) + cp.abs(xs)) > 0) & ((ys % 2 == 0) & (xs % 2 == 0))
    offsets = list(zip(ys[keep].tolist(), xs[keep].tolist()))

    padded = cp.pad(
        cp.where(finite, v, cp.nan), ((0, 0), (2, 2), (2, 2)),
        mode="constant", constant_values=cp.nan,
    )
    neigh = cp.stack(
        [
            padded[:, 2 + dy: 2 + dy + height, 2 + dx: 2 + dx + width]
            for dy, dx in offsets
        ],
        axis=0,
    )  # (8, B, H, W)
    neigh_flat = neigh.reshape(8, -1)
    same_median = _gpu_nanmedian_axis0_device(neigh_flat).reshape(
        batch, height, width
    )
    same_mad = _gpu_nanmedian_axis0_device(
        cp.abs(neigh - same_median[None]).reshape(8, -1)
    ).reshape(batch, height, width)

    class_mads = cp.empty((batch, 2, 2), dtype=cp.float32)
    for row in (0, 1):
        for col in (0, 1):
            sub = v[:, row::2, col::2].reshape(batch, -1)
            class_median = _gpu_nanmedian_lastaxis(sub)
            mad = _gpu_nanmedian_lastaxis(cp.abs(sub - class_median[:, None]))
            class_mads[:, row, col] = mad * 1.4826
    class_mads = cp.nan_to_num(class_mads, nan=0.0)
    rr, cc = cp.mgrid[0:height, 0:width]
    class_floor = class_mads[:, rr % 2, cc % 2]
    same_mad = cp.where(cp.isfinite(same_mad), same_mad * 1.4826, cp.inf)
    same_mad = cp.maximum(same_mad, class_floor)

    cross = cp.stack(
        [
            padded[:, 1: 1 + height, 2: 2 + width],
            padded[:, 3: 3 + height, 2: 2 + width],
            padded[:, 2: 2 + height, 1: 1 + width],
            padded[:, 2: 2 + height, 3: 3 + width],
        ],
        axis=0,
    )  # (4, B, H, W)
    cross_median = _gpu_nanmedian_axis0_device(
        cross.reshape(4, -1)
    ).reshape(batch, height, width)

    scale = cp.maximum(same_mad, cp.float32(1e-6))
    same_max = cp.where(finite, neigh, -cp.inf).max(axis=0)
    suspect = (
        finite
        & cp.isfinite(same_median)
        & cp.isfinite(cross_median)
        & (cp.abs(v - same_median) > sigma * scale)
        & (cp.abs(v - cross_median) > sigma * scale)
        & (v > same_median)
        & (v > cross_median)
        & (v > cp.where(cp.isfinite(same_max), same_max, -cp.inf))
    )
    if warm_fraction > 0:
        hot_level = same_median + sigma * scale
        warm_level = same_median + warm_fraction * cp.maximum(
            hot_level - same_median, cp.float32(0.0)
        )
        warm = (
            finite
            & ~suspect
            & cp.isfinite(same_median)
            & cp.isfinite(cross_median)
            & cp.isfinite(warm_level)
            & (v > warm_level)
            & (v > cross_median + scale)
        )
        suspect = suspect | warm

    out = cp.where(
        suspect,
        cp.where(cp.isfinite(same_median), same_median, v),
        v,
    )
    return out, suspect


def _cosmetic_gpu_batch(values: np.ndarray, sigma: float, warm_fraction: float):
    """Fused full-GPU cosmetic for a batch of mosaics: ``(B, H, W)``.

    One upload, all neighbour medians / gates / warm repair on device for
    every frame of the batch, one download.  Mirrors
    :func:`_cosmetic_gpu` per frame (which is itself logic-identical to
    :func:`cosmetic_correction`); use it when many frames flow through the
    same tile so per-frame transfer and launch overhead is amortised.
    """
    import cupy as cp

    v = cp.asarray(values, dtype=cp.float32)
    out, suspect = _cosmetic_gpu_batch_core(v, sigma, warm_fraction)
    return cp.asnumpy(out.astype(cp.float32)), cp.asnumpy(suspect)


def _cosmetic_gpu(values: np.ndarray, sigma: float, warm_fraction: float):
    """Full-GPU cosmetic correction (CuPy): one upload of the mosaic, all
    neighbour medians / gates / warm repair on device, one download.

    Mirrors :func:`cosmetic_correction` exactly in logic; float rounding
    differs from the CPU path (different reduction order), which is fine —
    the CPU path stays authoritative for tests and small frames.
    """
    import cupy as cp

    v = cp.asarray(values, dtype=cp.float32)
    height, width = v.shape
    finite = cp.isfinite(v)

    ys, xs = cp.mgrid[-2:3, -2:3]
    keep = ((cp.abs(ys) + cp.abs(xs)) > 0) & ((ys % 2 == 0) & (xs % 2 == 0))
    offsets = list(zip(ys[keep].tolist(), xs[keep].tolist()))

    padded = cp.pad(
        cp.where(finite, v, cp.nan), 2,
        mode="constant", constant_values=cp.nan,
    )
    neigh = cp.stack(
        [padded[2 + dy: 2 + dy + height, 2 + dx: 2 + dx + width] for dy, dx in offsets],
        axis=0,
    )
    same_median = _gpu_nanmedian_cp(neigh)
    same_mad = _gpu_nanmedian_cp(cp.abs(neigh - same_median))

    # colour-class MAD floor (stride-2 subgrids, on device)
    class_mads = cp.empty((2, 2), dtype=cp.float32)
    for row in (0, 1):
        for col in (0, 1):
            sub = v[row::2, col::2].ravel()
            class_median = _gpu_nanmedian_cp(sub)
            mad = _gpu_nanmedian_cp(cp.abs(sub - class_median))
            class_mads[row, col] = mad * 1.4826
    class_mads = cp.nan_to_num(class_mads, nan=0.0)
    rr, cc = cp.mgrid[0:height, 0:width]
    class_floor = class_mads[rr % 2, cc % 2]
    same_mad = cp.where(cp.isfinite(same_mad), same_mad * 1.4826, cp.inf)
    same_mad = cp.maximum(same_mad, class_floor)

    cross = cp.stack(
        [
            padded[1: 1 + height, 2: 2 + width],
            padded[3: 3 + height, 2: 2 + width],
            padded[2: 2 + height, 1: 1 + width],
            padded[2: 2 + height, 3: 3 + width],
        ],
        axis=0,
    )
    cross_median = _gpu_nanmedian_cp(cross)

    scale = cp.maximum(same_mad, cp.float32(1e-6))
    same_max = cp.where(finite, neigh, -cp.inf).max(axis=0)
    suspect = (
            finite
            & cp.isfinite(same_median)
            & cp.isfinite(cross_median)
            & (cp.abs(v - same_median) > sigma * scale)
            & (cp.abs(v - cross_median) > sigma * scale)
            & (v > same_median)
            & (v > cross_median)
            & (v > cp.where(cp.isfinite(same_max), same_max, -cp.inf))
        )
    if warm_fraction > 0:
        hot_level = same_median + sigma * scale
        warm_level = same_median + warm_fraction * cp.maximum(
            hot_level - same_median, cp.float32(0.0)
        )
        warm = (
            finite
            & ~suspect
            & cp.isfinite(same_median)
            & cp.isfinite(cross_median)
            & cp.isfinite(warm_level)
            & (v > warm_level)
            & (v > cross_median + scale)
        )
        suspect = suspect | warm

    out = cp.where(
        suspect,
        cp.where(cp.isfinite(same_median), same_median, v),
        v,
    )
    return cp.asnumpy(out.astype(cp.float32)), cp.asnumpy(suspect)


def cosmetic_correction(
    mosaic: np.ndarray,
    *,
    sigma: float = 5.0,
    hot_threshold: float | None = None,
    cold_threshold: float | None = None,
    warm_fraction: float = 0.0,
    use_gpu: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Despeckle a 2D Bayer mosaic (returns new array).

    Returns ``(corrected, mask)`` where ``mask`` marks replaced pixels.

    ``use_gpu`` forces the fused all-on-device path regardless of the size
    gate (the caller knows it is already working on a CUDA backend; the
    per-window CPU path would otherwise bounce 30+ arrays through the GPU
    per frame).  ``None`` keeps the historical size-based heuristic.

    ``sigma`` gates true single-pixel spikes (hot pixels).  ``warm_fraction``
    (0..1) additionally repairs *warm* pixels — thermally elevated sites
    that are not the local maximum but sit far above the noise floor.
    Warm candidates must exceed ``median + warm_fraction * (hot - median)``
    where ``hot`` is the sigma-gated hot level, AND pass the same
    cross-channel isolation test, so stars (bright in every channel) and
    nebulosity (spatially extended) are never touched.  ``0.0`` disables.

    Typical deep-sky frames need ``warm_fraction ~ 0.3-0.5`` to catch
    thousands of warm pixels; pure spikes need only ``sigma``.
    """
    values = np.asarray(mosaic, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] % 2 or values.shape[1] % 2:
        raise ValueError("cosmetic_correction requires an even-sized 2D mosaic.")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be finite and > 0, got {sigma!r}.")
    if not 0.0 <= warm_fraction <= 1.0:
        raise ValueError(f"warm_fraction must be in [0, 1], got {warm_fraction!r}.")
    if values.nbytes >= 16_000_000 or use_gpu:
        try:
            return _cosmetic_gpu(values, sigma, warm_fraction)
        except Exception:
            logging.getLogger(__name__).debug(
                "GPU cosmetic failed; falling back to CPU", exc_info=True
            )

    height, width = values.shape
    finite = np.isfinite(values)
    out = values.copy()
    mask = np.zeros((height, width), dtype=bool)

    # Same-colour neighbourhood: stride-2 offsets reach the 8 same-colour
    # neighbours of every site (parity preserved).
    ys, xs = np.mgrid[-2:3, -2:3]
    keep = ((np.abs(ys) + np.abs(xs)) > 0) & ((ys % 2 == 0) & (xs % 2 == 0))
    offsets = list(zip(ys[keep].tolist(), xs[keep].tolist()))

    # NaN (not reflect) padding: reflection folds a border pixel into its own
    # neighbourhood (offset (0,-2) of column 1 mirrors back to column 1), so a
    # hot pixel at the frame edge would sit inside its own same-max gate and
    # escape repair.  Out-of-bounds neighbours simply drop out of the medians.
    padded = np.pad(np.where(finite, values, np.nan), 2, mode="constant", constant_values=np.nan)
    neighbours = np.stack(
        [padded[2 + dy: 2 + dy + height, 2 + dx: 2 + dx + width] for dy, dx in offsets],
        axis=0,
    )
    with np.errstate(all="ignore"):
        same_median = _nanmedian_axis0(neighbours)
        same_mad = _nanmedian_axis0(np.abs(neighbours - same_median))
    # MAD of 8 neighbours is noisy: floor the scale at the centre's own
    # colour-class MAD (stride-2 subgrid) so flat-field noise spikes are not
    # flagged.  A whole-frame MAD is inflated by the colour-level spread of a
    # CFA mosaic (R/G/B sky levels differ, e.g. H-alpha data) and would push
    # the warm threshold far above real warm pixels.
    grid = np.where(finite, values, np.nan)
    class_mads = np.empty((2, 2), dtype=np.float32)
    with np.errstate(all="ignore"):
        for row in (0, 1):
            for col in (0, 1):
                sub = grid[row::2, col::2]
                class_median = float(_nanmedian_axis0(sub.reshape(-1, 1)).flat[0])
                class_mads[row, col] = (
                    float(_nanmedian_axis0(np.abs(sub - class_median).reshape(-1, 1)).flat[0]) * 1.4826
                )
    class_mads = np.nan_to_num(class_mads, nan=0.0).astype(np.float32)
    row_index, col_index = np.mgrid[0:height, 0:width]
    class_floor = class_mads[row_index % 2, col_index % 2]
    same_mad = np.where(np.isfinite(same_mad), same_mad * 1.4826, np.inf).astype(np.float32)
    same_mad = np.maximum(same_mad, class_floor)

    cross = np.stack(
        [
            padded[1: 1 + height, 2: 2 + width],  # up (dy=-1)
            padded[3: 3 + height, 2: 2 + width],  # down (dy=+1)
            padded[2: 2 + height, 1: 1 + width],  # left (dx=-1)
            padded[2: 2 + height, 3: 3 + width],  # right (dx=+1)
        ],
        axis=0,
    )
    with np.errstate(all="ignore"):
        cross_median = _nanmedian_axis0(cross)

    centre = np.where(finite, values, np.nan)
    dev_same = np.abs(centre - same_median)
    dev_cross = np.abs(centre - cross_median)
    scale = np.maximum(same_mad, 1e-6)
    # A hot pixel is BOTH an outlier vs its own colour AND vs the local
    # cross-channel level (a real star fails the second test: it is bright
    # in every channel, so cross_median is high too).  Sharpness gate: the
    # centre must exceed the BRIGHTEST same-colour neighbour — a star core
    # has bright same-colour neighbours nearby, a 1-px spike does not.  This
    # is what keeps the 341-flag overreach down to the true spikes.
    with np.errstate(all="ignore"):
        same_max = _nanmax_axis0(neighbours)
    suspect = (
        finite
        & np.isfinite(same_median)
        & np.isfinite(cross_median)
        & (dev_same > sigma * scale)
        & (dev_cross > sigma * scale)
        & (centre > same_median)
        & (centre > cross_median)
        & (centre > np.where(np.isfinite(same_max), same_max, -np.inf))
    )
    if hot_threshold is not None:
        suspect |= finite & (values >= hot_threshold)
    if cold_threshold is not None:
        suspect |= finite & (values <= cold_threshold)

    if warm_fraction > 0:
        # WARM pixels: thermally elevated but not the local maximum.
        # Threshold is relative: median + warm_fraction * (hot_level - median)
        # so it tracks the frame instead of a magic ADU number.  Same
        # cross-channel isolation test — stars fail it (bright everywhere),
        # warm pixels pass it (hot in one channel class only).
        hot_level = same_median + sigma * scale
        warm_level = same_median + warm_fraction * np.maximum(hot_level - same_median, 0.0)
        warm = (
            finite
            & ~suspect
            & np.isfinite(same_median)
            & np.isfinite(cross_median)
            & np.isfinite(warm_level)
            & (centre > warm_level)
            & (centre > cross_median + scale)
        )
        suspect |= warm

    out[suspect] = np.where(
        np.isfinite(same_median[suspect]), same_median[suspect], values[suspect]
    )
    mask[suspect] = True
    return out.astype(np.float32, copy=False), mask


__all__ = ["cosmetic_correction"]
