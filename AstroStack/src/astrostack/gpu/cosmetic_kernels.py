"""S3 P4: fused cosmetic-repair NVRTC kernel (mosaic batch, one pass).

The registration/stack prep repairs hot pixels on the raw mosaic with a
same-colour median test (:func:`astrostack.gpu.registration_gpu.
_cosmetic_mosaic_batch_device`).  That twin is a chain of ~30 full-frame
CuPy elementwise passes, i.e. memory-bound on temporaries, and it measured
**0.442 s / 4 frames** (4K, RTX 5060) — 88 % of the whole fused prep.

This module compiles the identical recipe into one launch: eight same-colour
taps at (+-2), a NaN-ignoring median-of-8 via the same sorting network, the
MAD floor, the four cross taps, and the hot/warm decision, all in registers.
Every order statistic keeps the reference sentinel rule (+inf for non-finite
inputs, average of the middle two of the finite run), so the output is
bit-identical to the twin; the parity test
``tests/test_cosmetic_kernel_parity.py`` pins that.

Header-free on purpose: NVRTC in this repo compiles without the CUDA headers
(``warp_kernels`` precedent), so ``isfinite``/``fabsf``/``fminf`` are local
bit/compare helpers.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from astrostack.errors import StackError

__all__ = ["cosmetic_mosaic_batch_device_fast", "get_cosmetic_module"]

_COSMETIC_CUDA = r"""
__device__ __forceinline__ bool isfinite_f(float v) {
    // Bit test: NVRTC runs header-free in this repo (warp_kernels precedent).
    return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ float nan_f() { return __int_as_float(0x7fc00000); }

__device__ __forceinline__ float inf_f() { return __int_as_float(0x7f800000); }

__device__ __forceinline__ float ninf_f() { return __int_as_float(0xff800000); }

__device__ __forceinline__ float fabs_f(float v) { return v < 0.0f ? -v : v; }
__device__ __forceinline__ float fmin_f(float a, float b) { return a < b ? a : b; }
__device__ __forceinline__ float fmax_f(float a, float b) { return a > b ? a : b; }

__device__ __forceinline__ void cswap(float &a, float &b) {
    float lo = fmin_f(a, b), hi = fmax_f(a, b);
    a = lo; b = hi;
}

/* Median of an already-sorted fixed-size window: non-finite entries count as
   missing, the middle order statistics of the finite run are averaged (two
   for even counts) — cosmetic._nanmedian_axis0.  The +inf sentinel is
   applied BEFORE the network (replacing it after sorting scrambles order). */
__device__ __forceinline__ float select_order_statistics(
    const float *sorted, const float *raw, int n) {
    int count = 0;
    for (int i = 0; i < n; ++i) { if (isfinite_f(raw[i])) { ++count; } }
    if (count == 0) { return nan_f(); }
    int lower = max((count - 1) / 2, 0);
    int upper = count / 2;
    return 0.5f * (sorted[lower] + sorted[upper]);
}

__device__ __forceinline__ void sanitize(float *w, int n) {
    for (int i = 0; i < n; ++i) { if (!isfinite_f(w[i])) { w[i] = inf_f(); } }
}

__device__ __forceinline__ float median8(const float *raw) {
    float w[8];
    for (int i = 0; i < 8; ++i) { w[i] = raw[i]; }
    sanitize(w, 8);
    cswap(w[0], w[1]); cswap(w[2], w[3]); cswap(w[0], w[2]); cswap(w[1], w[3]);
    cswap(w[1], w[2]);
    cswap(w[4], w[5]); cswap(w[6], w[7]); cswap(w[4], w[6]); cswap(w[5], w[7]);
    cswap(w[5], w[6]);
    cswap(w[0], w[4]); cswap(w[2], w[6]); cswap(w[2], w[4]); cswap(w[1], w[5]);
    cswap(w[3], w[7]); cswap(w[3], w[5]);
    cswap(w[1], w[2]); cswap(w[3], w[4]); cswap(w[5], w[6]);
    return select_order_statistics(w, raw, 8);
}

__device__ __forceinline__ float median4(const float *raw) {
    float w[4];
    for (int i = 0; i < 4; ++i) { w[i] = raw[i]; }
    sanitize(w, 4);
    cswap(w[0], w[1]); cswap(w[2], w[3]); cswap(w[0], w[2]); cswap(w[1], w[3]);
    cswap(w[1], w[2]);
    return select_order_statistics(w, raw, 4);
}

extern "C" __global__ void cosmetic_mosaic_fused(
    const float *__restrict__ src, float *__restrict__ dst,
    const float *__restrict__ floors,
    const int height, const int width,
    const float warm_fraction)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;
    if (x >= width || y >= height) { return; }

    const float sigma = 8.0f;
    const int frame = blockIdx.z;
    const long plane = (long)height * width;
    const long base = plane * frame;
    const long idx = base + (long)y * width + x;

    const float centre = src[idx];
    const bool finite_centre = isfinite_f(centre);

    const int dys[8] = {-2, -2, -2, 0, 0, 2, 2, 2};
    const int dxs[8] = {-2, 0, 2, -2, 2, -2, 0, 2};
    float same[8];
    for (int i = 0; i < 8; ++i) {
        int yy = y + dys[i], xx = x + dxs[i];
        bool inside = (yy >= 0) && (yy < height) && (xx >= 0) && (xx < width);
        same[i] = inside ? src[base + (long)yy * width + xx] : nan_f();
    }
    const float same_median = median8(same);

    float dev[8];
    for (int i = 0; i < 8; ++i) { dev[i] = fabs_f(same[i] - same_median); }
    float same_mad = median8(dev);

    /* Colour-class MAD floor: one scalar per (row parity, column parity). */
    const float *floor_row = floors + 4 * frame;
    float floor_value;
    if ((y & 1) == 0) { floor_value = (x & 1) == 0 ? floor_row[0] : floor_row[1]; }
    else { floor_value = (x & 1) == 0 ? floor_row[2] : floor_row[3]; }

    same_mad = isfinite_f(same_mad) ? same_mad * 1.4826f : inf_f();
    same_mad = fmax_f(same_mad, floor_value);

    float cross[4];
    cross[0] = (y - 1 >= 0) ? src[idx - width] : nan_f();
    cross[1] = (y + 1 < height) ? src[idx + width] : nan_f();
    cross[2] = (x - 1 >= 0) ? src[idx - 1] : nan_f();
    cross[3] = (x + 1 < width) ? src[idx + 1] : nan_f();
    const float cross_median = median4(cross);

    const float scale = fmax_f(same_mad, 1e-6f);
    float same_max = ninf_f();
    for (int i = 0; i < 8; ++i) {
        same_max = fmax_f(same_max, isfinite_f(same[i]) ? same[i] : ninf_f());
    }

    /* card 53 / AP-23 guards — must stay identical to the numpy/CuPy twins
       (WARM_MIN_EXCESS_SIGMA, SPIKE_ISOLATION_RATIO in astrostack.cosmetic).
       rho = (centre - cross_median) / (centre - same_median) is ~1 for a
       single-site defect and ~0.17 for an undersampled star core. */
    const float excess_same = centre - same_median;
    const float denom = fmax_f(excess_same, 1e-6f);
    const bool spike_like = isfinite_f((centre - cross_median) / denom)
        && ((centre - cross_median) / denom) >= ASTROSTACK_SPIKE_RATIO;

    bool suspect = finite_centre && isfinite_f(same_median)
        && isfinite_f(cross_median)
        && (fabs_f(centre - same_median) > sigma * scale)
        && (fabs_f(centre - cross_median) > sigma * scale)
        && (centre > same_median) && (centre > cross_median)
        && (centre > same_max)
        && spike_like;
    if (warm_fraction > 0.0f) {
        const float level = fmax_f(warm_fraction * sigma, ASTROSTACK_WARM_FLOOR);
        float warm_level = same_median + level * scale;
        bool warm = finite_centre && !suspect && isfinite_f(same_median)
            && isfinite_f(cross_median) && isfinite_f(warm_level)
            && (centre > warm_level) && (centre > cross_median + scale)
            && spike_like;
        suspect = suspect || warm;
    }
    dst[idx] = suspect
        ? (isfinite_f(same_median) ? same_median : centre)
        : centre;
}
"""


def _ensure_cache_dir() -> None:
    """Point ``CUPY_CACHE_DIR`` at app data so the compile is cached once."""
    if os.environ.get("CUPY_CACHE_DIR"):
        return
    try:
        from astrostack.perf.policy import perf_dir

        cache = perf_dir() / "cupy_cache"
    except Exception:
        cache = Path.home() / ".astrostack" / "cupy_cache"
    try:
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["CUPY_CACHE_DIR"] = str(cache)
    except OSError:
        pass


def _guard_defines() -> str:
    """Prelude injecting the two card-53 guards from the Python constants.

    The kernel, the numpy gate and both CuPy twins must implement ONE rule
    (doctrine rule 7); the literals therefore come from ``astrostack.cosmetic``
    instead of being retyped here.
    """
    from astrostack.cosmetic import SPIKE_ISOLATION_RATIO, WARM_MIN_EXCESS_SIGMA

    return (
        f"#define ASTROSTACK_SPIKE_RATIO {SPIKE_ISOLATION_RATIO}f\n"
        f"#define ASTROSTACK_WARM_FLOOR {WARM_MIN_EXCESS_SIGMA}f\n"
    )


def get_cosmetic_module(cp: Any) -> Any:
    """Compile/memoize the cosmetic ``RawModule``; raises on failure.

    No silent fallback: a CUDA user that asked for the GPU path must not be
    handed a 2x-slower chain without telemetry (doctrine rule 5).
    """
    module = getattr(get_cosmetic_module, "_module", None)
    if module is not None:
        return module
    try:
        from astrostack.gpu import _patch_nvrtc_cxx17

        _patch_nvrtc_cxx17(cp)
        _ensure_cache_dir()
        start = time.perf_counter()
        module = cp.RawModule(code=_guard_defines() + _COSMETIC_CUDA)
        module.get_function("cosmetic_mosaic_fused")
    except Exception as exc:  # NVRTC raises a zoo of types
        raise StackError(
            f"cosmetic kernel compile failed (nvrtc_compile_failed): {exc}"
        ) from exc
    get_cosmetic_module._module = module
    get_cosmetic_module._compile_ms = round(
        (time.perf_counter() - start) * 1000.0, 3
    )
    return module


def cosmetic_mosaic_batch_device_fast(
    cp: Any,
    mosaics: Any,
    warm_fraction: float,
    floors: Any,
) -> Any:
    """Repair a ``(B, H, W)`` GRBG mosaic batch in one kernel launch.

    ``floors`` is the ``(B, 4)`` float32 colour-class MAD table for the batch
    (row-major ``[00, 01, 10, 11]``), i.e. exactly the ``class_mads`` the
    reference twin computes before broadcasting; the caller owns that
    reduction because it is batch-repartition-sensitive.
    """
    kernel = get_cosmetic_module(cp).get_function("cosmetic_mosaic_fused")
    batch, height, width = mosaics.shape
    src = cp.ascontiguousarray(mosaics, dtype=cp.float32)
    floor_dev = cp.ascontiguousarray(floors, dtype=cp.float32)
    out = cp.empty_like(src)
    grid = ((width + 31) // 32, (height + 7) // 8, batch)
    kernel(
        grid,
        (32, 8, 1),
        (
            src,
            out,
            floor_dev,
            cp.int32(height),
            cp.int32(width),
            cp.float32(warm_fraction),
        ),
    )
    return out
