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

from astrostack.errors import StackError

# --- card 53 / AP-23 guards -------------------------------------------------
# Both constants are measured, not tuned.  Probes:
#   scripts/probe_cosmetic_isolation_ratio_20261116.py
#   scripts/probe_cosmetic_guard_calibration_20261116.py  (8 Helix LP frames)
#
# WARM_MIN_EXCESS_SIGMA -- absolute floor on the excess over the same-colour
# neighbourhood median, in local MADs.  The warm level used to be
# ``fraction * sigma * scale`` = 2.4 MADs at fraction=0.3: pure noise tail.
# 99.6 % of the 147 281 flags/frame it produced had an excess below 5 MADs,
# and only 845 sites repeated across 75 % of the frames.  Flooring at 4 MADs
# leaves 4.5e-5 of a pure-noise frame flagged, which matches the analytic tail
# P(z > 4 / 1.13) ~ 3.2e-5 (the excess centre-minus-median-of-8 carries 1.13x
# the pixel sigma, and the MAD of 8 neighbours reads slightly low).  Flooring
# higher buys nothing real: the genuine repeating sites on this camera measure
# ~4 MADs, i.e. inside that same tail, and no per-frame statistic separates
# them (measured 4:1 false:true) — which is why warm detection now defaults to
# 0.0 and why the real detector is the multi-frame repeat-site map (AP-24).
# 4.0 is also the value the real-data A/B was measured with (residual damage
# <= 0.6 % of detections), so it is kept rather than tightened unverified.
WARM_MIN_EXCESS_SIGMA = 4.0

# SPIKE_ISOLATION_RATIO -- dimensionless spike shape, rho =
# (centre - cross_median) / (centre - same_median).
# Stars on this mount are UNDERSAMPLED: mosaic-space FWHM ~2 px (annulus peak /
# core = 0.93 at 1 px, 0.40 at 2 px, measured on a real LP sub).  No absolute
# deviation threshold can protect a core — a 1000-sigma core differs from its
# 1-px neighbours by ~100 sigma, far above any MAD gate — which is why 74 of
# the 75 pixels repaired at warm_fraction=0 sat inside star footprints.  rho is
# ~1.0 for a single-site defect (its cross neighbours are at background) and
# ~0.17 for a star core (its cross neighbours are at 0.93 of the core).  rho
# alone is not sufficient either (a noise spike is spike-like too), so the two
# guards are orthogonal and both are required.  0.75 sits in the measured gap
# and costs ~10 % of the already-tiny genuine population; a wide artefact is
# deliberately NOT repaired here — a 2-3 px trail is not a single-site defect
# (see tests/test_sentinel_repair.py, which used to be satisfied by exactly
# that over-reach: it left a -1.2 ADU over-subtracted scar).
SPIKE_ISOLATION_RATIO = 0.75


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


def _cosmetic_gpu_batch_core(
    v, sigma: float, warm_fraction: float, class_mads=None
):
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

    if class_mads is not None:
        # Card 89: per-frame colour-class floors (whole-frame statistics —
        # the window-local computation made the thresholds tile-dependent).
        class_mads = cp.nan_to_num(
            cp.asarray(class_mads, dtype=cp.float32), nan=0.0)
    else:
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
    # card 53 / AP-23 guards — batch twin of the same rule (fused prep path).
    spike_rho = (v - cross_median) / cp.maximum(v - same_median, cp.float32(1e-6))
    spike_like = cp.isfinite(spike_rho) & (spike_rho >= SPIKE_ISOLATION_RATIO)
    suspect = (
        finite
        & cp.isfinite(same_median)
        & cp.isfinite(cross_median)
        & (cp.abs(v - same_median) > sigma * scale)
        & (cp.abs(v - cross_median) > sigma * scale)
        & (v > same_median)
        & (v > cross_median)
        & (v > cp.where(cp.isfinite(same_max), same_max, -cp.inf))
        & spike_like
    )
    if warm_fraction > 0:
        level = max(warm_fraction * sigma, WARM_MIN_EXCESS_SIGMA)
        warm_level = same_median + level * scale
        warm = (
            finite
            & ~suspect
            & cp.isfinite(same_median)
            & cp.isfinite(cross_median)
            & cp.isfinite(warm_level)
            & (v > warm_level)
            & (v > cross_median + scale)
            & spike_like
        )
        suspect = suspect | warm

    out = cp.where(
        suspect,
        cp.where(cp.isfinite(same_median), same_median, v),
        v,
    )
    return out, suspect


def _cosmetic_gpu_batch(
    values: np.ndarray, sigma: float, warm_fraction: float, class_mads=None
):
    """Fused full-GPU cosmetic for a batch of mosaics: ``(B, H, W)``.

    One upload, all neighbour medians / gates / warm repair on device for
    every frame of the batch, one download.  Mirrors
    :func:`_cosmetic_gpu` per frame (which is itself logic-identical to
    :func:`cosmetic_correction`); use it when many frames flow through the
    same tile so per-frame transfer and launch overhead is amortised.
    """
    import cupy as cp

    v = cp.asarray(values, dtype=cp.float32)
    out, suspect = _cosmetic_gpu_batch_core(v, sigma, warm_fraction, class_mads)
    return cp.asnumpy(out.astype(cp.float32)), cp.asnumpy(suspect)


def _cosmetic_gpu(
    values, sigma, warm_fraction, class_mads=None, *, mask_only=False,
    class_mads_out=None,
):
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
    # Card 132 (footprint): ``same_max`` is taken BEFORE the deviation
    # pass below reuses ``neigh`` in place — the (8,H,W) stack is the
    # largest device allocation in this pass (265 MB at 4K) and the abs
    # used to cost a second one of the same size.  Values are the same
    # element-wise differences the old ``cp.abs(neigh - same_median)``
    # computed (bit-exact).
    same_max = cp.where(finite, neigh, -cp.inf).max(axis=0)
    neigh -= same_median
    cp.abs(neigh, out=neigh)
    same_mad = _gpu_nanmedian_cp(neigh)
    del neigh

    # colour-class MAD floor (stride-2 subgrids, on device) — card 89:
    # per-frame floors when supplied (whole-frame statistics), the
    # window-local computation is the fallback.
    if class_mads is not None:
        class_mads = cp.nan_to_num(
            cp.asarray(class_mads, dtype=cp.float32), nan=0.0)
    else:
        # Card 129: the floors ride THIS pass — one device pass computes
        # both the flags and the whole-frame floors (Chronos Đ4), so the
        # screening's separate serialised class-MAD call is gone.  The
        # shared pure core is what :func:`_class_mads_from` runs, so the
        # values are the same whole-frame floors card 89 pins.
        computed = _class_mads_values(v, cp=cp)
        class_mads = cp.asarray(computed, dtype=cp.float32)
        if class_mads_out is not None:
            class_mads_out["class_mads"] = computed
    # Card 132: the parity-class floor plane is 4 strided fills — the old
    # ``cp.mgrid[0:h, 0:w]`` index pair alone was 132 MB of int64 at 4K.
    class_floor = cp.empty((height, width), dtype=class_mads.dtype)
    for _row in (0, 1):
        for _col in (0, 1):
            class_floor[_row::2, _col::2] = class_mads[_row, _col]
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
    del padded
    cross_median = _gpu_nanmedian_cp(cross)

    scale = cp.maximum(same_mad, cp.float32(1e-6))
    # card 53 / AP-23 guards — twin of the CPU path, kept identical by
    # tests/test_cosmetic_kernel_parity.py and the star-protection contract.
    spike_rho = (v - cross_median) / cp.maximum(v - same_median, cp.float32(1e-6))
    spike_like = cp.isfinite(spike_rho) & (spike_rho >= SPIKE_ISOLATION_RATIO)
    suspect = (
            finite
            & cp.isfinite(same_median)
            & cp.isfinite(cross_median)
            & (cp.abs(v - same_median) > sigma * scale)
            & (cp.abs(v - cross_median) > sigma * scale)
            & (v > same_median)
            & (v > cross_median)
            & (v > cp.where(cp.isfinite(same_max), same_max, -cp.inf))
            & spike_like
        )
    if warm_fraction > 0:
        level = max(warm_fraction * sigma, WARM_MIN_EXCESS_SIGMA)
        warm_level = same_median + level * scale
        warm = (
            finite
            & ~suspect
            & cp.isfinite(same_median)
            & cp.isfinite(cross_median)
            & cp.isfinite(warm_level)
            & (v > warm_level)
            & (v > cross_median + scale)
            & spike_like
        )
        suspect = suspect | warm

    out = cp.where(
        suspect,
        cp.where(cp.isfinite(same_median), same_median, v),
        v,
    )
    mask_host = cp.asnumpy(suspect)
    if mask_only:
        # Card 118: the flag pass only needs the MASK — downloading the
        # 33 MB corrected image was 52 % of the frame's wall (measured
        # by py-spy on the warm-site-map path).
        return None, mask_host
    return cp.asnumpy(out.astype(cp.float32)), mask_host


# Serialises the class-MAD device work (card 105b): the screening runs
# one provider call per frame in parallel workers, and unbounded
# concurrent device allocations exhausted the GPU pool in the product.
_CLASS_MADS_DEVICE_LOCK = __import__("threading").Lock()


def _rust_class_mads():
    """Return ``astrostack_core_rs.quality`` with ``class_mads_cfa_*`` unless disabled."""
    import os
    import sys as _sys
    from pathlib import Path

    if os.environ.get("ASTROSTACK_DISABLE_RUST", "").strip().lower() in (
        "1", "true", "yes",
    ):
        return None
    try:
        import astrostack_core_rs  # type: ignore

        mod = getattr(astrostack_core_rs, "quality", None)
        if mod is not None and hasattr(mod, "class_mads_cfa_u16"):
            return mod
    except Exception:
        pass
    rs_py = Path(__file__).resolve().parents[2] / "rust" / "astrostack_core_rs" / "python"
    if rs_py.is_dir() and str(rs_py) not in _sys.path:
        _sys.path.append(str(rs_py))
        try:
            import astrostack_core_rs  # type: ignore

            mod = getattr(astrostack_core_rs, "quality", None)
            if mod is not None and hasattr(mod, "class_mads_cfa_u16"):
                return mod
        except Exception:
            return None
    return None


def _class_mads_values(grid, cp=None) -> np.ndarray:
    """Per-colour-class noise floors ``(2, 2)`` of a mosaic — the PURE core.

    ``class_mads[row % 2, col % 2] = median(|sub - median(sub)|) * 1.4826``
    over each parity-class subgrid of the finite samples; NaN -> 0.  ONE
    implementation (doctrine #7) shared by :func:`_class_mads_from` (the
    lock-guarded standalone entry) and the full-frame cosmetic pass
    (card 129: the screening's flag pass computes the floors and the
    flags in ONE device pass).  ``grid`` is a host array when ``cp`` is
    None, else a device array carrying the same values.

    Card 105: the median VALUE is algorithm-independent (the true order
    statistic — the even-count case averages the same two middle values),
    so host and device paths are bit-identical: pinned in
    ``tests/test_cosmetic_class_mads.py`` against real mosaics and NaN
    cases.
    """
    out = np.zeros((2, 2), dtype=np.float32)
    if cp is not None:
        # the finite filter removes NaN/inf first, so no invalid op can
        # warn (and cupy has no errstate — silent by construction).
        for row in (0, 1):
            for col in (0, 1):
                sub = grid[row::2, col::2]
                if sub.size == 0:
                    continue
                finite_sub = sub[cp.isfinite(sub)]
                if finite_sub.size == 0:
                    continue
                class_median = float(cp.median(finite_sub))
                out[row, col] = float(cp.median(
                    cp.abs(finite_sub - class_median))) * 1.4826
                del finite_sub
        return np.nan_to_num(out, nan=0.0).astype(np.float32)
    if isinstance(grid, np.ndarray) and grid.ndim == 2 and grid.size > 0:
        rs_mod = _rust_class_mads()
        if rs_mod is not None:
            if grid.dtype == np.uint16:
                vals = rs_mod.class_mads_cfa_u16(np.ascontiguousarray(grid))
                return np.asarray(vals, dtype=np.float32).reshape(2, 2)
            if grid.dtype == np.float32:
                vals = rs_mod.class_mads_cfa_f32(np.ascontiguousarray(grid))
                return np.asarray(vals, dtype=np.float32).reshape(2, 2)
    host = np.where(np.isfinite(grid), grid, np.nan)
    out = np.zeros((2, 2), dtype=np.float32)
    with np.errstate(all="ignore"):
        for row in (0, 1):
            for col in (0, 1):
                sub = host[row::2, col::2]
                if sub.size == 0:
                    continue
                # Card 90: scalar medians go through np.median (introselect
                # partition) on the finite subset — the old
                # `_nanmedian_axis0(x.reshape(-1, 1))` route was the (K<=16,
                # H, W) STACK reducer used with K=1 and an (N, 1) shape,
                # missing its own fast path and paying where/astype/sort/
                # take for a single order statistic (it owned ~19 % of the
                # product's thread time).  Values are bit-identical: the
                # reducer's `0.5 * (lo + hi)` over the sorted finite values
                # is IEEE-identical to numpy's `(a + b) / 2` median, and
                # NaN -> +inf tailing in the reducer is exactly the finite
                # subset here.
                finite_sub = sub[np.isfinite(sub)]
                if finite_sub.size == 0:
                    continue
                class_median = float(np.median(finite_sub))
                out[row, col] = float(np.median(
                    np.abs(finite_sub - class_median))) * 1.4826
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def _class_mads_from(values: np.ndarray, *, cp=None) -> np.ndarray:
    """Per-colour-class noise floors ``(2, 2)`` of a mosaic (card 89).

    The lock-guarded standalone entry over :func:`_class_mads_values` —
    whole-frame statistics (the old per-window statistic made the
    hot/warm thresholds depend on the tile geometry: the S27-remainder
    root cause, card 88 s2c: 39.7k px of 24.9 M flipping between tile_mb
    64 and 16).

    Card 105: ``cp`` (a cupy-like module) evaluates the same medians on
    the device.  Why it exists: ``np.median`` is GIL-HELD (measured: two
    host threads serialise 0.27 + 0.29 s), and the class floors are 8
    median partitions per frame — the largest serialised statistic in
    the engine (25 % of its thread time, card 104).
    """
    if cp is None:
        arr = np.asarray(values)
        if arr.dtype != np.uint16:
            arr = np.asarray(arr, dtype=np.float32)
        return _class_mads_values(arr)
    values = np.asarray(values, dtype=np.float32)
    # Card 105b (the S23/S24 lesson, replayed): the device path
    # exhausted the GPU pool when the SCREENING's parallel workers
    # called it concurrently (the product OOM'd at 534/512 MB on the
    # 8.3 MB finite copy).  The calls are serialised by this lock —
    # the peak device footprint is ONE call (the 33 MB mosaic + one
    # class's intermediates), and the lock holder still releases the
    # GIL while the device works, so the host workers keep running.
    # Card 129: the full-frame cosmetic pass computes the floors WITHOUT
    # this lock (it holds the card-127 device gate instead, which bounds
    # the same memory) — that is where the screening's floors come from.
    with _CLASS_MADS_DEVICE_LOCK:
        grid = cp.asarray(values)
        out = _class_mads_values(grid, cp=cp)
        del grid
    return out


def class_mads_device_module():
    """The cupy module for :func:`_class_mads_from`'s device path, or
    ``None`` (the host path).  Kill switch: ``ASTROSTACK_CLASSMAD_DEVICE=0``
    forces the host — the A/B arm for measuring this card and the
    fallback for a GPU that misbehaves mid-run (doctrine #5: the host
    reference path is never removed)."""
    import os

    if os.environ.get("ASTROSTACK_CLASSMAD_DEVICE", "").strip().lower() in {
        "0", "off", "false", "cpu",
    }:
        return None
    try:
        import cupy as cp

        # touching the driver once here keeps a broken GPU from raising
        # inside the parallel screening workers
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        return None
    return cp


# ------------------------------------------------------------- card 127
# Full-frame cosmetic work is a RAM/VRAM bomb when it runs unbounded in the
# screening's 31-thread pool.  Measured on a 3840x2160 mosaic (33.2 MB):
# the device path peaks at 28.3x the mosaic (938 MB: v + padded + the
# (8,H,W) same-colour stack reused in place + the (4,H,W) cross stack) and
# the CPU reference at 27.9x (926 MB traced peak: the same stacks).  Card
# 132 cut both from 39x/37x (the mgrid index pair is gone and the abs is
# in place).  19 concurrent calls of the OLD footprint demanded ~24 GB of
# VRAM (device OOM -> CPU fallback) or ~23 GB of RAM (thrash); both were
# observed in the product 2026-11-23.  The gates below size the
# concurrency from THIS machine's free memory.
_FULLFRAME_BYTES = 16_000_000
_FULLFRAME_DEVICE_X = 28.5  # x mosaic, measured 28.3 (card 132; 39 before)
_FULLFRAME_CPU_X = 28.5     # x mosaic, measured 27.9 (card 132; 37 before)
#: share of the free memory one run may claim for this work (the rest is
#: the engine's cube, the staging pools and the OS)
_FULLFRAME_SAFETY = 0.5
_FULLFRAME_MAX_SLOTS = 8
#: no-gate context for the small-frame path (reusable, stateless)
_NULL_GATE = __import__("contextlib").nullcontext()

_GATE_LOCK = __import__("threading").Lock()
#: (device_sem | None, cpu_sem) — sized once per process from the first
#: full-frame call (sessions are frame-uniform); tests reset this.
_GATES = None
#: route -> times seen; the notice prints once per distinct reason
FALLBACK_NOTICES: dict = {}


def _lift_pool_cap_mb(needed_mb: float, *, cp=None) -> float:
    """Ensure the CuPy pool cap can hold ``needed_mb`` of device work.

    The import-time pool cap (``gpu/__init__.py``, ~512 MiB at a 256 MiB
    tile estimate) starves ONE full-frame cosmetic call (measured 39x the
    mosaic = 1303 MB at 33.2 MB): the product OOM'd 19/19 calls AT THE
    CAP and silently became the 37x-mosaic CPU path (card 130, measured
    by the route counter).  LIFTS only — registration_gpu's documented
    rule: never shrink a caller-set larger cap — and never above
    ``0.9 x free VRAM``.  Returns the effective cap in MB (0.0 without a
    usable device).  ``cp`` is injectable so the rule is CPU-runnable in
    tests (S23).
    """
    try:
        if cp is None:
            import cupy as cp  # noqa: PLC0415

        pool = cp.get_default_memory_pool()
        free_bytes, _total = cp.cuda.runtime.memGetInfo()
        ceiling = int(free_bytes * 0.9)
        used_bytes = int(getattr(pool, "used_bytes", lambda: 0)())
        wanted = used_bytes + int(needed_mb * 1e6 * 1.1)      # 10 % headroom over the peak
        current = int(pool.get_limit() or 0)
        if current == 0:
            return 0.0          # unlimited: nothing to lift, never cap it
        if current >= wanted:
            return float(current / 1e6)         # already holds the work
        pool.set_limit(size=min(wanted, ceiling + used_bytes))
        return float((pool.get_limit() or 0) / 1e6)
    except Exception:
        return 0.0


def _fullframe_cosmetic_gates(frame_bytes: int):
    """``(device_sem | None, cpu_sem)`` for one full-frame cosmetic call.

    Sizing (card 127, user directive: fallbacks must fit the machine and
    never overflow RAM/VRAM): each route gets slots = safety share of the
    free memory divided by that route's measured per-call footprint.  A
    machine with no usable GPU gets ``device_sem = None`` and the GPU
    route is never attempted; a small-RAM machine gets one CPU slot (the
    work runs, just serialised).  Everything is clamped to
    ``[1, _FULLFRAME_MAX_SLOTS]`` per route (0 device slots is allowed).
    """
    global _GATES
    with _GATE_LOCK:
        if _GATES is None:
            from astrostack.device import _free_ram_mb, _free_vram_mb

            dev_mb = float(_free_vram_mb() or 0.0)
            ram_mb = float(_free_ram_mb() or 0.0)
            dev_call_mb = _FULLFRAME_DEVICE_X * frame_bytes / 1e6
            cpu_call_mb = _FULLFRAME_CPU_X * frame_bytes / 1e6
            dev_slots = (
                int(dev_mb * _FULLFRAME_SAFETY // dev_call_mb)
                if dev_call_mb > 0 else 0
            )
            dev_slots = max(0, min(_FULLFRAME_MAX_SLOTS, dev_slots))
            if frame_bytes >= _FULLFRAME_BYTES and dev_slots > 2:
                # 2 concurrent GPU calls saturate memory bandwidth without
                # spiking CuPy pool usage past ~2 GB alongside caller buffers.
                dev_slots = 2
            # The pool cap must hold ALL slots, or the 2nd concurrent call
            # OOMs at the cap (card 130: one call alone exceeded the
            # import-time 512 MiB cap).  Bounded by 0.9 x free VRAM and
            # never shrunk — this is what keeps the run inside the
            # machine's device budget (user directive 2026-11-23).
            if dev_slots > 0:
                sort_headroom_mb = (
                    (16.0 * frame_bytes / 1e6) * dev_slots
                    if frame_bytes >= _FULLFRAME_BYTES
                    else 0.0
                )
                cap_mb = _lift_pool_cap_mb(dev_slots * dev_call_mb + sort_headroom_mb)
                if cap_mb > 0 and cap_mb + 1 < dev_slots * dev_call_mb:
                    dev_slots = max(0, int(cap_mb // dev_call_mb))
            cpu_slots = (
                int(ram_mb * _FULLFRAME_SAFETY // cpu_call_mb)
                if ram_mb > 0 and cpu_call_mb > 0 else 1
            )
            cpu_slots = max(1, min(_FULLFRAME_MAX_SLOTS, cpu_slots))
            import threading as _threading

            _GATES = (
                _threading.BoundedSemaphore(dev_slots) if dev_slots > 0 else None,
                _threading.BoundedSemaphore(cpu_slots),
            )
        return _GATES


def _cosmetic_fallback_notice(route: str, exc: BaseException) -> None:
    """GPU -> CPU fallback is NAMED and loud (doctrine #5, S25 recipe).

    The old code logged at DEBUG and moved on, which is how an OOM'ed
    device route turned into a silent 37x-mosaic CPU allocation per
    thread.  Prints once per distinct reason, records every occurrence in
    :data:`FALLBACK_NOTICES` for tests and telemetry.
    """
    import sys as _sys

    key = f"{route}:{type(exc).__name__}: {exc}"
    FALLBACK_NOTICES[key] = FALLBACK_NOTICES.get(key, 0) + 1
    if FALLBACK_NOTICES[key] == 1:
        logging.getLogger(__name__).warning(
            "cosmetic %s route unavailable (%s); falling back to the CPU "
            "reference path", route, key, exc_info=True,
        )
        print(
            f"astrostack: notice: cosmetic {route} route unavailable "
            f"({type(exc).__name__}: {exc}); falling back to the CPU "
            f"reference path (gated: {_FULLFRAME_CPU_X}x mosaic per call)",
            file=_sys.stderr, flush=True,
        )


def cosmetic_correction(
    mosaic: np.ndarray,
    *,
    sigma: float = 5.0,
    hot_threshold: float | None = None,
    cold_threshold: float | None = None,
    warm_fraction: float = 0.0,
    site_map: np.ndarray | None = None,
    use_gpu: bool | None = None,
    class_mads: np.ndarray | None = None,
    class_mads_out: dict | None = None,
    mask_only: bool = False,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Despeckle a 2D Bayer mosaic (returns new array).

    Param count over the cap (pre-existing public API):
    ``# CAP-EXCEED(params=10)``.

    ``class_mads_out`` (card 129): when the floors are computed by THIS
    pass (``class_mads`` is None), the dict receives ``{'class_mads':
    ndarray}`` — the screening's warm-flag pass then produces the flags
    and the whole-frame floors in ONE device pass (Chronos Đ4) instead
    of a second serialised call.

    Returns ``(corrected, mask)`` where ``mask`` marks replaced pixels.

    ``use_gpu`` forces the fused all-on-device path regardless of the size
    gate (the caller knows it is already working on a CUDA backend; the
    per-window CPU path would otherwise bounce 30+ arrays through the GPU
    per frame).  ``None`` keeps the historical size-based heuristic.

    ``sigma`` gates true single-pixel spikes (hot pixels).  ``warm_fraction``
    (0..1) additionally repairs *warm* pixels — sites elevated above their own
    colour background but below the hot level.  Since card 53 both detectors
    require (a) an absolute excess floor (``WARM_MIN_EXCESS_SIGMA`` local MADs)
    and (b) spike shape (``SPIKE_ISOLATION_RATIO``), so neither stars (which
    are undersampled here, and therefore look like spikes to any absolute
    threshold) nor the sky-noise tail can be repaired.  ``0.0`` disables warm
    detection and is the default: on real 10 s subs the genuine warm population
    sits at ~4 MADs, inside the noise tail, so a per-frame statistic cannot
    find it without collateral damage — see roadmap AP-24 for the multi-frame
    repeat-site detector that can.

    Historical note (why the previous paragraph changed): the old text advised
    ``warm_fraction ~ 0.3-0.5`` "to catch thousands of warm pixels".  Those
    thousands were the upper tail of sky noise — 1.78 % of the frame at 0.3 —
    and the damage was measured at fwhm +14.6 %, detections −50 %, peak/sky
    −39 % (card 53, lesson S28).
    """
    values = np.asarray(mosaic, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] % 2 or values.shape[1] % 2:
        raise ValueError("cosmetic_correction requires an even-sized 2D mosaic.")
    if site_map is not None:
        site_map = np.asarray(site_map, dtype=bool)
        if site_map.shape != values.shape:
            raise ValueError(
                f"site_map shape {site_map.shape} != mosaic {values.shape}")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be finite and > 0, got {sigma!r}.")
    if not 0.0 <= warm_fraction <= 1.0:
        raise ValueError(f"warm_fraction must be in [0, 1], got {warm_fraction!r}.")
    # The site map is INPUT DATA, not a detection rule: it rides the CPU
    # reference path only, so the four kernel copies of the DETECTION rule
    # (numpy / CuPy single / CuPy batch / NVRTC) stay untouched — doctrine
    # #10: CPU first, GPU fast paths must not grow new semantics.
    fullframe = values.nbytes >= _FULLFRAME_BYTES
    gates = _fullframe_cosmetic_gates(values.nbytes) if fullframe else None
    if site_map is None and (fullframe or use_gpu):
        # ``gates is None`` (small frame with an explicit ``use_gpu``) =
        # unbounded; ``gates[0] is None`` = this machine's free VRAM
        # cannot hold one call, so the device route is NEVER attempted
        # (the sizing decision is documented in _fullframe_cosmetic_gates).
        device_gate = gates[0] if gates is not None else _NULL_GATE
        if device_gate is not None:
            with device_gate:
                try:
                    return _cosmetic_gpu(
                        values, sigma, warm_fraction, class_mads,
                        mask_only=mask_only, class_mads_out=class_mads_out,
                    )
                except Exception as exc:
                    msg = str(exc)
                    is_oom = isinstance(exc, MemoryError) or (
                        "MemoryError" in type(exc).__name__
                        or "MemoryAllocation" in msg
                        or "OutOfMemory" in msg
                        or "bad allocation" in msg
                    )
                    if is_oom:
                        try:
                            import gc
                            import cupy as _cp

                            gc.collect()
                            _cp.get_default_memory_pool().free_all_blocks()
                            _cp.get_default_pinned_memory_pool().free_all_blocks()
                            return _cosmetic_gpu(
                                values, sigma, warm_fraction, class_mads,
                                mask_only=mask_only, class_mads_out=class_mads_out,
                            )
                        except Exception as retry_exc:
                            exc = retry_exc
                    _cosmetic_fallback_notice("gpu", exc)
    cpu_gate = gates[1] if gates is not None else _NULL_GATE
    with cpu_gate:
        return _cosmetic_cpu_reference(
            values, sigma=sigma, hot_threshold=hot_threshold,
            cold_threshold=cold_threshold, warm_fraction=warm_fraction,
            site_map=site_map, class_mads=class_mads, mask_only=mask_only,
            class_mads_out=class_mads_out,
        )


def _cosmetic_cpu_reference(
    values: np.ndarray,
    *,
    sigma: float,
    hot_threshold: float | None = None,
    cold_threshold: float | None = None,
    warm_fraction: float = 0.0,
    site_map: np.ndarray | None = None,
    class_mads: np.ndarray | None = None,
    class_mads_out: dict | None = None,
    mask_only: bool = False,
):
    """CPU reference recipe of :func:`cosmetic_correction` (card 127).

    Moved out verbatim so the full-frame call can be RAM-gated; the body
    is byte-identical to the historical one and stays authoritative for
    tests and small frames (doctrine #10: CPU first).  Footprint ~37x the
    mosaic (measured 1218 MB RSS delta at 33.2 MB) — the caller sizes the
    concurrency gate from that number.
    """
    height, width = values.shape
    finite = np.isfinite(values)
    out = None if mask_only else values.copy()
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
        # Card 132 (footprint): ``same_max`` is taken BEFORE the deviation
        # pass below reuses ``neighbours`` in place — the (8,H,W) stack is
        # the largest host allocation in this pass (265 MB at 4K) and the
        # abs used to cost a second one of the same size.  Same
        # element-wise values as ``np.abs(neighbours - same_median)``
        # (bit-exact).
        same_max = _nanmax_axis0(neighbours)
        neighbours -= same_median
        np.abs(neighbours, out=neighbours)
        same_mad = _nanmedian_axis0(neighbours)
    # MAD of 8 neighbours is noisy: floor the scale at the centre's own
    # colour-class MAD (stride-2 subgrid) so flat-field noise spikes are not
    # flagged.  A whole-frame MAD is inflated by the colour-level spread of a
    # CFA mosaic (R/G/B sky levels differ, e.g. H-alpha data) and would push
    # the warm threshold far above real warm pixels.
    # Card 89: the colour-class floors are per-FRAME statistics when the
    # caller supplies them (whole-frame, tile-geometry invariant); the
    # window-local computation remains the fallback for callers that have
    # no whole-frame view.
    if class_mads is not None:
        class_mads = np.nan_to_num(
            np.asarray(class_mads, dtype=np.float32), nan=0.0
        ).astype(np.float32)
    else:
        # Card 119 measured and REVERTED a device class-MAD path here:
        # neutral in a sequential loop (7.68 s vs 7.41 s for the whole
        # warm-site map — inside noise).  Card 105's win was the GIL
        # release under the engine's CONCURRENT screening; a sequential
        # per-frame pass has no contention to release and the upload
        # eats the kernel gain.  The host path is the right one here.
        # Card 129: the shared pure core directly (no device lock on the
        # host path — same values, one implementation).
        class_mads = _class_mads_values(values)
        if class_mads_out is not None:
            class_mads_out["class_mads"] = class_mads
    # Card 132: the parity-class floor plane is 4 strided fills — the old
    # ``np.mgrid[0:h, 0:w]`` index pair alone was 132 MB of int64 at 4K.
    class_floor = np.empty((height, width), dtype=np.float32)
    for _row in (0, 1):
        for _col in (0, 1):
            class_floor[_row::2, _col::2] = class_mads[_row, _col]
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
    # cross-channel level, and must be spike-shaped.  The old comment here
    # claimed the ``centre > same_max`` rule alone "keeps the overreach down to
    # the true spikes"; card 53 measured that it does not - on undersampled
    # real data (mosaic FWHM ~2 px) 74 of 75 repairs landed inside star
    # footprints, because a star core IS the local maximum of its colour.  The
    # discriminating quantity is the dimensionless ratio below.
    with np.errstate(all="ignore"):
        # ``same_max`` was computed above (card 132: before the in-place
        # deviation pass reused ``neighbours``).
        spike_rho = (centre - cross_median) / np.maximum(centre - same_median, 1e-6)
    spike_like = np.isfinite(spike_rho) & (spike_rho >= SPIKE_ISOLATION_RATIO)
    suspect = (
        finite
        & np.isfinite(same_median)
        & np.isfinite(cross_median)
        & (dev_same > sigma * scale)
        & (dev_cross > sigma * scale)
        & (centre > same_median)
        & (centre > cross_median)
        & (centre > np.where(np.isfinite(same_max), same_max, -np.inf))
        & spike_like
    )
    if hot_threshold is not None:
        suspect |= finite & (values >= hot_threshold)
    if cold_threshold is not None:
        suspect |= finite & (values <= cold_threshold)

    if site_map is not None:
        # AP-24: session-measured warm/hot sites (repeat >= 75 % of frames at
        # the same detector coordinate, card 53 §5) are repaired with the same
        # same-colour median as the gate's own repairs — no threshold guess.
        suspect |= site_map
    if warm_fraction > 0:
        # WARM pixels: thermally elevated sites that are not the local maximum.
        # Two guards, both measured (see WARM_MIN_EXCESS_SIGMA above):
        #  * an absolute floor on the excess, because ``fraction * sigma`` alone
        #    is a noise-tail threshold (it repaired 1.78 % of a real frame);
        #  * the same spike-shape ratio, so PSF wings - elevated together with
        #    their neighbours - are never replaced by the local median.
        # A genuine warm pixel passes both; escaping a marginal one is the safe
        # error, and a master dark (or the repeat-site map, AP-24) is the right
        # tool for the population this floor gives up on.
        # hot level for reference is ``same_median + sigma * scale``; the warm
        # floor is the larger of ``fraction`` of it and the measured minimum.
        level = max(warm_fraction * sigma, WARM_MIN_EXCESS_SIGMA)
        warm_level = same_median + level * scale
        warm = (
            finite
            & ~suspect
            & np.isfinite(same_median)
            & np.isfinite(cross_median)
            & np.isfinite(warm_level)
            & (centre > warm_level)
            & (centre > cross_median + scale)
            & spike_like
        )
        suspect |= warm

    if out is not None:
        out[suspect] = np.where(
            np.isfinite(same_median[suspect]), same_median[suspect], values[suspect]
        )
    mask[suspect] = True
    return (None if out is None else out.astype(np.float32, copy=False)), mask


# ---------------------------------------------------------------- AP-24
# ---------------------------------------------------------------- card 70


def warm_excess_flags(mosaic: np.ndarray, *, sigma: float = 8.0,
                      class_mads: np.ndarray | None = None,
                      class_mads_out: dict | None = None) -> np.ndarray:
    """Per-frame defect flags for the AP-24 repeat-site map.

    Exactly what the per-frame gate WOULD flag at its absolute floor — one
    implementation, zero drift: the flags are ``cosmetic_correction``'s
    repair mask at a positive ``warm_fraction`` (where the level is the
    measured ``WARM_MIN_EXCESS_SIGMA`` floor, card 53) INCLUDING the hot
    suspects.  A genuine warm site measures ~4 MADs, inside the single-frame
    noise tail — the per-frame flag is not trustworthy alone; its
    RECURRENCE is (see :func:`repeat_site_map`).
    """
    # Card 118: mask_only — the flag pass never needs the corrected image
    # (downloading it was 52 % of the frame's wall on the device path).
    # Card 121: the class-MAD floors may ride in from the caller's own
    # frame statistics (the screening's card-89/105 pass) — same values,
    # one computation per frame (Chronos D4 at the image level).
    _, mask = cosmetic_correction(
        mosaic, sigma=sigma, warm_fraction=1e-9, mask_only=True,
        class_mads=class_mads, class_mads_out=class_mads_out,
    )
    return mask


def repeat_site_map(
    flag_maps,
    *,
    min_fraction: float = 0.75,
) -> tuple[np.ndarray, dict]:
    """AP-24 rule (card 53 §5, measured): a site flagged in >= 75 % of the
    frames at the SAME detector coordinate is thermal — noise does not
    repeat (845 sites / 8 frames = 1.0e-4 of the frame area) and stars drift
    with the dither.

    Pure: ``flag_maps`` is a sequence of per-frame boolean maps of equal
    shape.  Returns ``(site_map, stats)``.
    """
    if not 0.0 < float(min_fraction) <= 1.0:
        raise ValueError(f"min_fraction must be in (0, 1], got {min_fraction!r}")
    maps = [np.asarray(f, dtype=bool) for f in flag_maps]
    if not maps:
        raise ValueError("repeat_site_map needs at least one flag map")
    shape = maps[0].shape
    if any(m.shape != shape for m in maps):
        raise ValueError("repeat_site_map: flag maps have unequal shapes")
    stack = np.stack(maps)
    frac = stack.mean(axis=0)
    sites = frac >= float(min_fraction)
    return sites, {
        "n_frames": len(maps),
        "n_sites": int(sites.sum()),
        "density": float(sites.mean()),
        "min_fraction": float(min_fraction),
    }


#: The repeat rule needs repetition: below this the 75 % criterion cannot
#: separate a site from a coin flip.  The card 53 measurement used 8 frames.
REPEAT_MAP_MIN_FRAMES = 4


def warm_site_map_from_frames(
    paths,
    reader,
    *,
    shifts=None,
    min_fraction: float = 0.75,
    sigma: float = 8.0,
) -> tuple[np.ndarray, dict]:
    """Session-level warm-site map (AP-24): one dedicated flag pass over the
    frames, then the repeat rule.  ``reader(path) -> 2-D mosaic``; this is a
    SECOND read of every frame by construction (the stacking pass needs the
    complete map before it can repair) — Chronos Đ4 note: fold the flags
    into AP-21's stream pass when that lands.

    ``shifts`` — per-frame (dy, dx) registration shifts — guards the rule's
    own premise: stars drift with the dither, so a session whose frames sit
    still would alias STARS as warm sites.  Measurable drift required
    (>= 1 px peak-to-peak); a still session raises, loudly (S30: a guard
    runs BEFORE the operation it protects).
    """
    paths = list(paths)
    if len(paths) < REPEAT_MAP_MIN_FRAMES:
        raise StackError(
            f"warm repeat-site map needs >= {REPEAT_MAP_MIN_FRAMES} frames "
            f"({len(paths)} given): the 75% criterion cannot separate a site "
            "from a coin flip below that")
    if shifts is not None:
        arr = np.asarray(shifts, dtype=np.float64)
        spread = float(np.max(arr.max(axis=0) - arr.min(axis=0))) if arr.size else 0.0
        if spread < 1.0:
            raise StackError(
                "warm repeat-site map refused: the session has no measurable "
                f"dither (shift spread {spread:.2f} px) and would alias STARS "
                "as warm sites — card 53 §5's rule needs stars to drift")
    flags = [warm_excess_flags(reader(p), sigma=sigma) for p in paths]
    return repeat_site_map(flags, min_fraction=min_fraction)


__all__ = [
    "REPEAT_MAP_MIN_FRAMES",
    "cosmetic_correction",
    "repeat_site_map",
    "warm_excess_flags",
    "warm_site_map_from_frames",
]
