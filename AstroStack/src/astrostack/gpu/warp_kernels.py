"""NVRTC Keys-cubic warp kernel for the fused GRBG batch (card 39, PR1).

Frozen master warp contract (card 39 §1): the registration resampler is
**Keys cubic convolution with a = -0.75**, which is bit-for-bit the kernel
``cv2.INTER_CUBIC`` evaluates (measured on cv2 5.0.0, card 39 §1.2 probe):

    value(u) = sum_{j=0..3} W(t + 1 - j) * v[floor(u) - 1 + j],  t = u - floor(u)

    W(x) =  1.25|x|^3 - 2.25|x|^2 + 1          |x| <= 1
         = -0.75|x|^3 + 3.75|x|^2 - 6|x| + 3   1 < |x| < 2
         =  0                                  otherwise

(Keys 1981, "Cubic convolution interpolation for digital image
processing"; cv2-measured golden taps: t=0.5 -> {-3/32, 19/32, 19/32,
-3/32}, taps sum exactly 1.0 at every t, t=0 -> {0, 1, 0, 0} exact
identity.  scipy ``map_coordinates(order=3)`` is a *B-spline* (core weight
0.6005) and is OUT of this contract.)

Border semantics (card 39 §1.2, measured decisive): ``BORDER_CONSTANT`` is
**per-tap** — out-of-image taps read ``borderValue=0`` and contribute to
neither numerator nor denominator, including centre-out-of-range samples.
The centre-oob -> NaN rule comes from the pipeline's explicit ``valid``
mask (``fits_stack.py`` CPU reference), replicated in-kernel.  Degenerate
isolated-valid pixels can drive the denominator <= 0 through the negative
lobes, so the kernel uses the ``den > 0`` test (not ``!= 0``), matching the
CPU ``weights > 0`` behaviour exactly.

The module owns one NVRTC ``RawModule`` (memoized per process, on-disk
cached through ``CUPY_CACHE_DIR`` which is pointed at app data here —
never temp — so version bumps do not recompile).  One launch per
(tile, batch) with the frame loop inside the kernel (WDDM submission
jitter rationale, card 39 §5.6).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

# Master warp contract identifier recorded in telemetry and stack headers
# (card 39 §1.3 / R06).
WARP_CONTRACT = "keys-cubic-a=-0.75"

# Golden taps of the frozen contract (card 39 §1.1, cv2 5.0.0-measured):
# t -> (W(1+t), W(t), W(1-t), W(2-t)).
KEYS_GOLDEN_TAPS: dict[float, tuple[float, float, float, float]] = {
    0.00: (0.0, 1.0, 0.0, 0.0),
    0.25: (-0.10546875, 0.87890625, 0.26171875, -0.03515625),
    0.50: (-0.09375, 0.59375, 0.59375, -0.09375),
    0.75: (-0.03515625, 0.26171875, 0.87890625, -0.10546875),
}


def _keys_cubic_taps(t: float) -> tuple[float, float, float, float]:
    """Reference Keys a=-0.75 taps ``(W(1+t), W(t), W(1-t), W(2-t))``.

    Pure-python twin of the device ``keys_w`` used by the parity tests
    (card 39 §4.1).  Source: Keys 1981 cubic convolution kernel with the
    cv2-compatible sharpness a = -0.75 (card 39 §1, cv2-measured on
    cv2 5.0.0 — see :data:`KEYS_GOLDEN_TAPS`).
    """

    def w(x: float) -> float:
        ax = abs(x)
        if ax <= 1.0:
            return 1.25 * ax**3 - 2.25 * ax**2 + 1.0
        if ax < 2.0:
            return -0.75 * ax**3 + 3.75 * ax**2 - 6.0 * ax + 3.0
        return 0.0

    return (w(1.0 + t), w(t), w(1.0 - t), w(2.0 - t))


def fused_warp_rgb_reference(
    src: np.ndarray,
    acoeffs: np.ndarray,
    *,
    out_shape: tuple[int, int],
    x_start: int,
    y_start: int,
    off_x: float,
    off_y: float,
    clamp_bounds: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """CPU twin of the ``fused_warp_rgb`` kernel (card 88 oracle, pure).

    Same pipeline as the kernel: the global affine evaluation in fp32
    (elementwise round-to-nearest order), the virtual-dither clip
    translated to global coordinates, the CANONICAL floor/frac
    decomposition on the GLOBAL sample position, exact integer origin
    subtraction, Keys a=-0.75 4x4 taps with per-tap border-constant and
    the finite-mask numerator/denominator ``den > 0`` rule.

    The accumulation order differs from the kernel's fma chain (numpy is
    pairwise), so value parity with the kernel is the contract class
    ``rel <= 1e-5`` like the rest of the warp pins; the POSITION and TAP
    semantics are exact.  Tile-geometry invariance is exact BY
    CONSTRUCTION and is pinned CPU-runnably: the same global output pixel
    samples the same taps with the same weights for any ``(x_start,
    off_x)`` window pair — the oracle for the S27-remainder fix.
    """
    import numpy as np

    src = np.asarray(src, dtype=np.float32)
    acoeffs = np.asarray(acoeffs, dtype=np.float32)
    b, hs, ws, _ = src.shape
    ho, wo = int(out_shape[0]), int(out_shape[1])
    out = np.full((b, ho, wo, 3), np.nan, dtype=np.float32)
    cl = clamp_bounds if clamp_bounds is not None else (0.0, 0.0, 0.0, 0.0)

    def _w(vec):
        ax = np.abs(vec)
        r = np.zeros(ax.shape, dtype=np.float32)
        m1 = ax <= np.float32(1.0)
        r[m1] = (np.float32(1.25) * ax[m1] ** 3
                 - np.float32(2.25) * ax[m1] ** 2 + np.float32(1.0))
        m2 = (ax > np.float32(1.0)) & (ax < np.float32(2.0))
        r[m2] = (np.float32(-0.75) * ax[m2] ** 3
                 + np.float32(3.75) * ax[m2] ** 2
                 - np.float32(6.0) * ax[m2] + np.float32(3.0))
        return r

    xg = (np.arange(wo, dtype=np.float32) + np.float32(x_start))[None, :]
    yg = (np.arange(ho, dtype=np.float32) + np.float32(y_start))[:, None]
    for f in range(b):
        A = acoeffs[f]
        # fp32 elementwise order — the kernel's __fadd_rn/__fmul_rn chain.
        ug = (A[0] * xg + A[1] * yg) + A[2]
        vg = (A[3] * xg + A[4] * yg) + A[5]
        if A[6] != 0.0 or A[7] != 0.0:
            ug = ug + A[6]
            vg = vg + A[7]
            ug = np.clip(
                ug, np.float32(cl[0] + off_x), np.float32(cl[1] + off_x))
            vg = np.clip(
                vg, np.float32(cl[2] + off_y), np.float32(cl[3] + off_y))
        valid = (
            (ug >= np.float32(off_x))
            & (ug <= np.float32(off_x + (ws - 1)))
            & (vg >= np.float32(off_y))
            & (vg <= np.float32(off_y + (hs - 1)))
        )
        fgu = np.floor(ug)
        fgv = np.floor(vg)
        tu = (ug - fgu).astype(np.float32)
        tv = (vg - fgv).astype(np.float32)
        iu = fgu.astype(np.int64) - int(off_x)
        iv = fgv.astype(np.int64) - int(off_y)
        wu = [(_w(tu + np.float32(1.0)), -1), (_w(tu), 0),
              (_w(np.float32(1.0) - tu), 1), (_w(np.float32(2.0) - tu), 2)]
        wv = [(_w(tv + np.float32(1.0)), -1), (_w(tv), 0),
              (_w(np.float32(1.0) - tv), 1), (_w(np.float32(2.0) - tv), 2)]
        num = np.zeros((ho, wo, 3), dtype=np.float32)
        den = np.zeros((ho, wo, 3), dtype=np.float32)
        for wvv, dr in wv:
            yy = iv + dr
            ok_y = (yy >= 0) & (yy < hs) & valid
            for wuu, dc in wu:
                xx = iu + dc
                ok = ok_y & (xx >= 0) & (xx < ws)
                if not ok.any():
                    continue
                wgt = (wvv * wuu).astype(np.float32)
                yy_c = np.where(ok, yy, 0)
                xx_c = np.where(ok, xx, 0)
                samp = src[f, yy_c, xx_c]                       # (ho, wo, 3)
                finite = np.isfinite(samp) & ok[:, :, None]
                w3 = np.where(finite, wgt[:, :, None], np.float32(0.0))
                v3 = np.where(finite, samp, np.float32(0.0))
                num += w3 * v3
                den += w3
        out[f] = np.where(
            den > 0.0, num / np.where(den > 0.0, den, np.float32(1.0)),
            np.nan,
        ).astype(np.float32)
    return out


_FUSED_WARP_CUDA = r"""
// fused_warp_rgb — one thread per output pixel; serial frame loop 0..B-1.
// src  : (B, Hs, Ws, 3) fp32 interleaved (fused-prep output, device-resident)
// acoef: (B, 8) fp32 rows [a0 a1 a2; a3 a4 a5; fdx; fdy] — backward map,
//        GLOBAL output coords:
//        u = a0*xg + a1*yg + a2 - off_x ;  v = a3*xg + a4*yg + a5 - off_y
//        (xg = x + x_start, yg = y + y_start; off_* = source tile origin).
//        fdx/fdy: per-frame virtual-dither offsets (identity transforms
//        only; 0 for registered frames).  When either is non-zero the map
//        is post-clamped into the mosaic exactly like the host path:
//        u = clip(u + fdx, -off_x, mosaic_w - 1 - off_x)  (and y alike).
// out  : (B, Ho, Wo, 3) fp32; NaN where (u,v) outside [0,Ws-1]x[0,Hs-1].
// Contract: Keys cubic a=-0.75 == cv2.INTER_CUBIC (card 39 section 1);
//           per-tap BORDER_CONSTANT; finite-mask numerator/denominator;
//           den <= 0 -> NaN.
__device__ __forceinline__ float keys_w(float x) {
    const float ax = fabsf(x);
    if (ax <= 1.0f) {                       // 1.25x^3 - 2.25x^2 + 1
        const float x2 = ax * ax, x3 = x2 * ax;
        return __fmaf_rn(1.25f, x3, __fmaf_rn(-2.25f, x2, 1.0f));
    }
    if (ax < 2.0f) {                        // -0.75x^3 + 3.75x^2 - 6x + 3
        const float x2 = ax * ax, x3 = x2 * ax;
        return __fmaf_rn(-0.75f, x3,
                         __fmaf_rn(3.75f, x2, __fmaf_rn(-6.0f, ax, 3.0f)));
    }
    return 0.0f;
}

extern "C" __global__ void fused_warp_rgb(
    const float* __restrict__ src, const float* __restrict__ acoef,
    float* __restrict__ out,
    const int B, const int Hs, const int Ws, const int Ho, const int Wo,
    const int x_start, const int y_start, const float off_x, const float off_y,
    const float cl_x_lo, const float cl_x_hi,
    const float cl_y_lo, const float cl_y_hi)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wo || y >= Ho) return;
    const float xg = (float)(x + x_start), yg = (float)(y + y_start);
    const float wsm1 = (float)(Ws - 1), hsm1 = (float)(Hs - 1);
    const size_t frame_px = (size_t)Ho * (size_t)Wo * 3;
    size_t obase = ((size_t)y * (size_t)Wo + (size_t)x) * 3;

    for (int f = 0; f < B; ++f, obase += frame_px) {
        const float* A = acoef + 8 * f;
        // round-to-nearest chain, NO FMA — bit-matches the host fp32 map
        // math ((a*xg + b*yg) + a2) (numpy elementwise order).
        //
        // Card 88 (S27-remainder): the source tile origin (off_*) is
        // subtracted from the INTEGER part AFTER the floor/frac
        // decomposition (exact integer math) instead of being folded into
        // the fp32 sample position.  The old `fl32(g - off)` rounding
        // depended on the window origin, so the taps and weights moved
        // with the tile geometry (measured: 46.7k px of 24.9 M between
        // tile_mb 64 and 16 on the star path).  The decomposition now runs
        // on the GLOBAL position, which is identical for every geometry;
        // `fused_warp_rgb_reference` (numpy twin) is the oracle.
        float ug = __fadd_rn(__fadd_rn(__fmul_rn(A[0], xg), __fmul_rn(A[1], yg)), A[2]);
        float vg = __fadd_rn(__fadd_rn(__fmul_rn(A[3], xg), __fmul_rn(A[4], yg)), A[5]);
        if (A[6] != 0.0f || A[7] != 0.0f) {
            // Virtual-dither frames: replicate the host clip semantics
            // (np.clip(map + fdx, -off, mosaic-1-off)) — the same window
            // expressed in global coordinates (integer-valued bounds, the
            // translation by off_* is exact).
            ug = __fadd_rn(ug, A[6]);
            vg = __fadd_rn(vg, A[7]);
            ug = fminf(fmaxf(ug, cl_x_lo + off_x), cl_x_hi + off_x);
            vg = fminf(fmaxf(vg, cl_y_lo + off_y), cl_y_hi + off_y);
        }
        float* o = out + obase;
        if (!(ug >= off_x && ug <= off_x + wsm1 && vg >= off_y && vg <= off_y + hsm1)) {
            o[0] = nanf(""); o[1] = nanf(""); o[2] = nanf("");
            continue;
        }
        const float fgu = floorf(ug), fgv = floorf(vg);
        const float tu = ug - fgu, tv = vg - fgv;
        const int iu = (int)fgu - (int)off_x, iv = (int)fgv - (int)off_y;
        const float wu0 = keys_w(tu + 1.0f), wu1 = keys_w(tu);
        const float wu2 = keys_w(1.0f - tu), wu3 = keys_w(2.0f - tu);
        const float wv0 = keys_w(tv + 1.0f), wv1 = keys_w(tv);
        const float wv2 = keys_w(1.0f - tv), wv3 = keys_w(2.0f - tv);

        float nx = 0.f, ny = 0.f, nz = 0.f;
        float dx = 0.f, dy = 0.f, dz = 0.f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int yy = iv - 1 + r;
            if (yy < 0 || yy >= Hs) continue;   // per-tap border constant
            const float wy = (r == 0) ? wv0 : (r == 1) ? wv1
                             : (r == 2) ? wv2 : wv3;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int xx = iu - 1 + c;
                if (xx < 0 || xx >= Ws) continue;
                const float wx = (c == 0) ? wu0 : (c == 1) ? wu1
                                 : (c == 2) ? wu2 : wu3;
                const float w = wy * wx;
                const size_t sbase = (((size_t)f * Hs + yy) * Ws + xx) * 3;
                const float sx = src[sbase];
                const float sy = src[sbase + 1];
                const float sz = src[sbase + 2];
                if (isfinite(sx)) { nx = __fmaf_rn(w, sx, nx); dx += w; }
                if (isfinite(sy)) { ny = __fmaf_rn(w, sy, ny); dy += w; }
                if (isfinite(sz)) { nz = __fmaf_rn(w, sz, nz); dz += w; }
            }
        }
        // den > 0 (not != 0): negative lobes on isolated-valid pixels must
        // produce NaN, matching the CPU weights > 0 rule (card 39 section 5.5).
        o[0] = dx > 0.f ? nx / dx : nanf("");
        o[1] = dy > 0.f ? ny / dy : nanf("");
        o[2] = dz > 0.f ? nz / dz : nanf("");
    }
}
"""


def _ensure_cache_dir() -> None:
    """Point ``CUPY_CACHE_DIR`` at app data (never temp) before compiling.

    The persistent on-disk NVRTC cache means kernel version bumps pay the
    compile once per version, not once per run (card 39 §5.2).  The GUI
    already sets its own dir; an explicit env var always wins.
    """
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


def get_warp_module(cp: Any) -> Any | None:
    """Compile/memoize the fused-warp ``RawModule``; ``None`` on failure.

    Calls ``_patch_nvrtc_cxx17`` first (the CUDA 13.x NVRTC dialect fix)
    so the compile never depends on import order (drizzle.py precedent).
    Failures are memoized too: one loud fallback per process, no per-tile
    compile attempts inside the tile loop.
    """
    module = getattr(get_warp_module, "_module", None)
    if module is not None:
        return module
    if getattr(get_warp_module, "_failed", False):
        return None
    try:
        from astrostack.gpu import _patch_nvrtc_cxx17

        _patch_nvrtc_cxx17(cp)
        _ensure_cache_dir()
        start = time.perf_counter()
        module = cp.RawModule(code=_FUSED_WARP_CUDA)
        # Force the load at factory time so compile errors surface here
        # (not mid-tile) and the on-disk cache entry is written.
        module.get_function("fused_warp_rgb")
        get_warp_module._module = module
        get_warp_module._compile_ms = round(
            (time.perf_counter() - start) * 1000.0, 3
        )
        return module
    except Exception:
        get_warp_module._failed = True
        get_warp_module._compile_ms = None
        return None


def warp_compile_ms() -> float | None:
    """Measured NVRTC compile time (ms) once compiled; ``None`` before/failed."""
    return getattr(get_warp_module, "_compile_ms", None)


def prewarm(cp: Any) -> float | None:
    """Compile the warp kernel once (startup probe / backend init).

    Returns the measured compile time in ms, or ``None`` when NVRTC cannot
    build the kernel — the caller keeps the loud CPU/cv2 fallback path.
    """
    return None if get_warp_module(cp) is None else warp_compile_ms()


def warp_rgb_batch_device(
    cp: Any,
    src_dev: Any,
    acoeffs: Any,
    *,
    out_shape: tuple[int, int],
    x_start: int,
    y_start: int,
    off_x: int,
    off_y: int,
    clamp_bounds: tuple[float, float, float, float] | None = None,
) -> Any:
    """Warp one device batch with one kernel launch (frame loop inside).

    ``acoeffs`` is ``(B, 8)`` fp32 rows ``[a0..a5, fdx, fdy]`` (host or
    device).  ``clamp_bounds`` is ``(x_lo, x_hi, y_lo, y_hi)`` — the host
    virtual-dither clip bounds; dithered rows are clamped into it exactly
    like ``np.clip`` on the host maps.  Returns the device output
    ``(B, Ho, Wo, 3)`` fp32.  Raises ``RuntimeError`` when the NVRTC
    module is unavailable (callers translate to the loud fallback).
    """
    module = get_warp_module(cp)
    if module is None:
        raise RuntimeError("nvrtc_compile_failed")
    b, hs, ws, _ = src_dev.shape
    ho, wo = int(out_shape[0]), int(out_shape[1])
    if ho < 1 or wo < 1:
        raise ValueError(f"invalid warp out_shape {out_shape!r}")
    if clamp_bounds is None:
        clamp_bounds = (0.0, 0.0, 0.0, 0.0)
    acoeffs_dev = cp.asarray(acoeffs, dtype=cp.float32)
    if not acoeffs_dev.flags.c_contiguous:
        acoeffs_dev = cp.ascontiguousarray(acoeffs_dev)
    out = cp.empty((b, ho, wo, 3), dtype=cp.float32)
    kernel = module.get_function("fused_warp_rgb")
    import numpy as np

    kernel(
        ((wo + 31) // 32, (ho + 7) // 8),
        (32, 8),
        (
            src_dev,
            acoeffs_dev,
            out,
            np.int32(b),
            np.int32(hs),
            np.int32(ws),
            np.int32(ho),
            np.int32(wo),
            np.int32(x_start),
            np.int32(y_start),
            np.float32(off_x),
            np.float32(off_y),
            np.float32(clamp_bounds[0]),
            np.float32(clamp_bounds[1]),
            np.float32(clamp_bounds[2]),
            np.float32(clamp_bounds[3]),
        ),
    )
    return out


__all__ = [
    "KEYS_GOLDEN_TAPS",
    "WARP_CONTRACT",
    "_keys_cubic_taps",
    "get_warp_module",
    "prewarm",
    "warp_compile_ms",
    "warp_rgb_batch_device",
]
