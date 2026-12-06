"""AP-41b: Batched CuPy GPU Accelerator for Spatially-Varying OLA Wavelet-RL Deconvolution.

Runs full OLA Target-PSF Wavelet-RL, BrightDamp, morphology/wavelet-grain masks,
and SPLIT_LAYER prep/recomposition directly on GPU using cached pure-C CUDA kernels
(zero slow per-shape NVRTC template compilations) and bounded tile batches
(``<= 1.5 GB`` peak extra VRAM), keeping ``<= 1e-4`` peak-normalized parity with
Rust CPU (``deconv.rs``).
"""
from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Optional, TYPE_CHECKING

import numpy as np
from scipy.fft import next_fast_len

if TYPE_CHECKING:
    from astrostack.ai.spatial_deconv import OLAConfig, SpatialPSFField

log = logging.getLogger(__name__)

_DISABLE_TRUTHY = {"1", "true", "yes", "on"}
_KERNEL_CACHE: dict[str, Any] = {}


def _env_gpu_disabled() -> bool:
    return os.environ.get("ASTROSTACK_DISABLE_GPU", "").strip().lower() in _DISABLE_TRUTHY


def free_cupy_pools() -> None:
    """Release CuPy default, pinned memory pools, and trim large FFT caches cleanly."""
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def gpu_deconv_available(*, use_gpu: bool = True) -> tuple[bool, str]:
    """Return ``(True, '')`` when CuPy/CUDA is ready for AP-41b, else ``(False, reason)``."""
    if not use_gpu:
        return False, "use_gpu=False"
    if _env_gpu_disabled():
        return False, "ASTROSTACK_DISABLE_GPU"
    try:
        import cupy as cp  # noqa: F401
    except Exception as exc:
        return False, f"cupy_unavailable:{type(exc).__name__}"
    try:
        n_dev = int(cp.cuda.runtime.getDeviceCount())
        if n_dev < 1:
            return False, "no_cuda_device"
        free_b, _ = cp.cuda.runtime.memGetInfo()
        if int(free_b) < 256 * 1024 * 1024:
            return False, f"low_vram:{free_b // (1024 * 1024)}MB"
        return True, ""
    except Exception as exc:
        return False, f"cuda_runtime_error:{type(exc).__name__}:{exc}"


def _get_kernels(cp) -> dict[str, Any]:
    """Compile and cache 4 shape-invariant pure-C CUDA kernels for AP-41b."""
    if _KERNEL_CACHE:
        return _KERNEL_CACHE

    gauss_src = r"""
    extern "C" __global__
    void gaussian_h_f32(const float* __restrict__ src, float* __restrict__ dst,
                        const float* __restrict__ ker, int h, int w, int r) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= w || y >= h) return;
        int roff = y * w;
        float acc = 0.0f;
        int wm1 = w - 1;
        for (int k = -r; k <= r; ++k) {
            int sx = x + k;
            sx = sx < 0 ? 0 : (sx > wm1 ? wm1 : sx);
            acc += ker[k + r] * src[roff + sx];
        }
        dst[roff + x] = acc;
    }

    extern "C" __global__
    void gaussian_v_f32(const float* __restrict__ src, float* __restrict__ dst,
                        const float* __restrict__ ker, int h, int w, int r) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= w || y >= h) return;
        float acc = 0.0f;
        int hm1 = h - 1;
        for (int k = -r; k <= r; ++k) {
            int sy = y + k;
            sy = sy < 0 ? 0 : (sy > hm1 ? hm1 : sy);
            acc += ker[k + r] * src[sy * w + x];
        }
        dst[y * w + x] = acc;
    }
    """

    dilate_src = r"""
    extern "C" __global__
    void dilate_offs_f32(const float* __restrict__ src, float* __restrict__ dst,
                         const int* __restrict__ dy_arr, const int* __restrict__ dx_arr,
                         int n_offs, int h, int w) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= w || y >= h) return;
        int hm1 = h - 1;
        int wm1 = w - 1;
        float mx = -3.402823466e+38f;
        for (int i = 0; i < n_offs; ++i) {
            int sy = y + dy_arr[i];
            int sx = x + dx_arr[i];
            sy = sy < 0 ? 0 : (sy > hm1 ? hm1 : sy);
            sx = sx < 0 ? 0 : (sx > wm1 ? wm1 : sx);
            float v = src[sy * w + sx];
            if (v > mx) mx = v;
        }
        dst[y * w + x] = mx;
    }

    extern "C" __global__
    void dilate_box_h_f32(const float* __restrict__ src, float* __restrict__ dst, int h, int w, int r) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= w || y >= h) return;
        int roff = y * w;
        int wm1 = w - 1;
        float mx = -3.402823466e+38f;
        for (int k = -r; k <= r; ++k) {
            int sx = x + k;
            sx = sx < 0 ? 0 : (sx > wm1 ? wm1 : sx);
            float v = src[roff + sx];
            if (v > mx) mx = v;
        }
        dst[roff + x] = mx;
    }

    extern "C" __global__
    void dilate_box_v_f32(const float* __restrict__ src, float* __restrict__ dst, int h, int w, int r) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= w || y >= h) return;
        int hm1 = h - 1;
        float mx = -3.402823466e+38f;
        for (int k = -r; k <= r; ++k) {
            int sy = y + k;
            sy = sy < 0 ? 0 : (sy > hm1 ? hm1 : sy);
            float v = src[sy * w + x];
            if (v > mx) mx = v;
        }
        dst[y * w + x] = mx;
    }
    """

    tv_rl_src = r"""
    extern "C" __global__
    void pack_sky_cells_f32(
        const float* __restrict__ safe,
        const unsigned char* __restrict__ fin,
        int h, int w, int has_nan, int gh, int gw, int max_cell,
        float* __restrict__ buf,
        int* __restrict__ cnts
    ) {
        int ci = blockIdx.x;
        int n_cells = gh * gw;
        if (ci >= n_cells) return;
        int r = ci / gw;
        int c = ci - r * gw;
        int y0 = (r * h) / gh;
        int y1 = ((r + 1) * h) / gh;
        int x0 = (c * w) / gw;
        int x1 = ((c + 1) * w) / gw;
        int ny = (y1 > y0) ? ((y1 - y0 + 1) / 2) : 0;
        int nx = (x1 > x0) ? ((x1 - x0 + 1) / 2) : 0;
        int tot = ny * nx;
        int stride_ch = max_cell;
        int stride_ci = 3 * max_cell;

        if (!has_nan) {
            for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
                int iy = idx / nx;
                int ix = idx - iy * nx;
                int sy = y0 + iy * 2;
                int sx = x0 + ix * 2;
                int poff = (sy * w + sx) * 3;
                int boff = ci * stride_ci + idx;
                buf[boff] = safe[poff];
                buf[boff + stride_ch] = safe[poff + 1];
                buf[boff + 2 * stride_ch] = safe[poff + 2];
            }
            if (threadIdx.x == 0) cnts[ci] = tot;
            return;
        }

        // With NaNs: single thread compact write preserves exact finite cell elements per block (only 192 blocks)
        if (threadIdx.x == 0) {
            int nf = 0;
            int boff0 = ci * stride_ci;
            for (int sy = y0; sy < y1; sy += 2) {
                int row_off = sy * w;
                for (int sx = x0; sx < x1; sx += 2) {
                    int p = row_off + sx;
                    if (fin[p]) {
                        int poff = p * 3;
                        buf[boff0 + nf] = safe[poff];
                        buf[boff0 + stride_ch + nf] = safe[poff + 1];
                        buf[boff0 + 2 * stride_ch + nf] = safe[poff + 2];
                        nf++;
                    }
                }
            }
            cnts[ci] = nf;
        }
    }

    extern "C" __global__
    void check_active_tiles_u8(
        const unsigned char* __restrict__ wsig_ext,
        const int* __restrict__ tile_y0,
        const int* __restrict__ tile_x0,
        int ext_w, int hp, int wp, int n_tiles,
        unsigned char* __restrict__ out_flags
    ) {
        int ti = blockIdx.x;
        if (ti >= n_tiles) return;
        int y0 = tile_y0[ti];
        int x0 = tile_x0[ti];
        int total = hp * wp;
        int found = 0;
        for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
            int r = idx / wp;
            int c = idx - r * wp;
            if (wsig_ext[(y0 + r) * ext_w + (x0 + c)] != 0) {
                found = 1;
                break;
            }
        }
        if (__syncthreads_or(found)) {
            if (threadIdx.x == 0) out_flags[ti] = 1;
        }
    }

    extern "C" __global__
    void tv_rl_update_fused_f32(
        const float* __restrict__ est,
        const float* __restrict__ corr,
        const float* __restrict__ lam_pad,
        const float* __restrict__ step_pad,
        const unsigned char* __restrict__ act_pad,
        const int* __restrict__ slice_ti,
        float* __restrict__ upd,
        double* __restrict__ diff_sums,
        double* __restrict__ ref_sums,
        int n_slices, int h, int w,
        int use_tv, float real_lam, int has_lam_map, int has_step, int check_stop
    ) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        int m = blockIdx.z;
        if (m >= n_slices) return;
        int ti = slice_ti[m];
        int hw = h * w;

        double local_diff = 0.0;
        double local_ref = 0.0;

        if (x < w && y < h) {
            int p_tile = y * w + x;
            int p = m * hw + p_tile;
            float cur = est[p];
            float cand;
            if (use_tv) {
                const float eps = 1.192092896e-7f;
                float gx = (x + 1 < w) ? (est[p + 1] - cur) : 0.0f;
                float gy = (y + 1 < h) ? (est[p + w] - cur) : 0.0f;
                float inv_m = 1.0f / (hypotf(gx, gy) + eps);
                float ux = gx * inv_m;
                float uy = gy * inv_m;

                float left_ux = 0.0f;
                if (x > 0) {
                    int pm = p - 1;
                    float gxl = cur - est[pm];
                    float gyl = (y + 1 < h) ? (est[pm + w] - est[pm]) : 0.0f;
                    left_ux = gxl * (1.0f / (hypotf(gxl, gyl) + eps));
                }

                float up_uy = 0.0f;
                if (y > 0) {
                    int pu = p - w;
                    float gxu = (x + 1 < w) ? (est[pu + 1] - est[pu]) : 0.0f;
                    float gyu = cur - est[pu];
                    up_uy = gyu * (1.0f / (hypotf(gxu, gyu) + eps));
                }

                float div = ux + uy - left_ux - up_uy;
                float lam = has_lam_map ? lam_pad[ti * hw + p_tile] : real_lam;
                float tv = 1.0f - lam * div;
                float tv_s = (fabsf(tv) > 1e-7f) ? tv : 1.0f;
                cand = fmaxf(cur * (corr[p] / tv_s), 0.0f);
            } else {
                cand = fmaxf(cur * corr[p], 0.0f);
            }

            float u_val = has_step ? (cur + step_pad[ti * hw + p_tile] * (cand - cur)) : cand;
            upd[p] = u_val;

            if (check_stop && act_pad[ti * hw + p_tile]) {
                local_diff = (double)fabsf(u_val - cur);
                local_ref = (double)cur;
            }
        }

        if (check_stop) {
            // Warp-level tree reduction -> single atomic per warp per block
            unsigned int mask = 0xffffffffu;
            for (int offset = 16; offset > 0; offset >>= 1) {
                local_diff += __shfl_down_sync(mask, local_diff, offset);
                local_ref += __shfl_down_sync(mask, local_ref, offset);
            }
            if ((threadIdx.x & 31) == 0 && (local_diff != 0.0 || local_ref != 0.0)) {
                atomicAdd(&diff_sums[m], local_diff);
                atomicAdd(&ref_sums[m], local_ref);
            }
        }
    }
    """

    mod_g = cp.RawModule(code=gauss_src)
    mod_d = cp.RawModule(code=dilate_src)
    mod_r = cp.RawModule(code=tv_rl_src)
    _KERNEL_CACHE["gaussian_h"] = mod_g.get_function("gaussian_h_f32")
    _KERNEL_CACHE["gaussian_v"] = mod_g.get_function("gaussian_v_f32")
    _KERNEL_CACHE["dilate_offs"] = mod_d.get_function("dilate_offs_f32")
    _KERNEL_CACHE["dilate_box_h"] = mod_d.get_function("dilate_box_h_f32")
    _KERNEL_CACHE["dilate_box_v"] = mod_d.get_function("dilate_box_v_f32")
    _KERNEL_CACHE["pack_sky_cells"] = mod_r.get_function("pack_sky_cells_f32")
    _KERNEL_CACHE["check_active_tiles"] = mod_r.get_function("check_active_tiles_u8")
    _KERNEL_CACHE["tv_rl_update"] = mod_r.get_function("tv_rl_update_fused_f32")
    return _KERNEL_CACHE


_GAUSS_1D_CACHE: dict[tuple[int, float], np.ndarray] = {}
_OFFS_CACHE: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}


def _gaussian_kernel_1d_np(ksize: int, sigma: float) -> np.ndarray:
    k = int(ksize) | 1
    key = (k, round(float(sigma), 6))
    if key in _GAUSS_1D_CACHE:
        return _GAUSS_1D_CACHE[key]
    half = 0.5 * (k - 1)
    s = float(sigma) if sigma > 0.0 else 0.3 * ((k - 1) * 0.5 - 1.0) + 0.8
    ax = np.arange(k, dtype=np.float64) - half
    ker = np.exp(-(ax * ax) / (2.0 * s * s))
    ker /= max(float(ker.sum()), 1e-12)
    out = ker.astype(np.float32)
    _GAUSS_1D_CACHE[key] = out
    return out


def _ellipse_offsets_np(ksize: int) -> tuple[np.ndarray, np.ndarray]:
    k = int(ksize) | 1
    key = ("ellipse", k)
    if key in _OFFS_CACHE:
        return _OFFS_CACHE[key]
    r = k // 2
    if r <= 0:
        out = (np.array([0], dtype=np.int32), np.array([0], dtype=np.int32))
        _OFFS_CACHE[key] = out
        return out
    inv_r2 = 1.0 / float(r * r)
    dys, dxs = [], []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if (dx * dx + dy * dy) * inv_r2 <= 1.0 + 1e-6:
                dys.append(dy)
                dxs.append(dx)
    out = (np.array(dys, dtype=np.int32), np.array(dxs, dtype=np.int32))
    _OFFS_CACHE[key] = out
    return out


def _box_offsets_np(ksize: int) -> tuple[np.ndarray, np.ndarray]:
    k = int(ksize) | 1
    key = ("box", k)
    if key in _OFFS_CACHE:
        return _OFFS_CACHE[key]
    r = k // 2
    dys, dxs = np.mgrid[-r : r + 1, -r : r + 1]
    out = (dys.ravel().astype(np.int32), dxs.ravel().astype(np.int32))
    _OFFS_CACHE[key] = out
    return out


def _gaussian_blur_gpu(cp, kernels, arr_2d, ksize: int, sigma: float):
    if ksize <= 1:
        return arr_2d
    h, w = arr_2d.shape
    k = int(ksize) | 1
    r = k // 2
    src = cp.ascontiguousarray(arr_2d, dtype=cp.float32)
    ker_g = cp.asarray(_gaussian_kernel_1d_np(k, sigma))
    tmp = cp.empty_like(src)
    dst = cp.empty_like(src)
    block = (32, 8)
    grid = ((w + 31) // 32, (h + 7) // 8)
    kernels["gaussian_h"](grid, block, (src, tmp, ker_g, np.int32(h), np.int32(w), np.int32(r)))
    kernels["gaussian_v"](grid, block, (tmp, dst, ker_g, np.int32(h), np.int32(w), np.int32(r)))
    return dst


def _dilate_gpu(cp, kernels, arr_2d, ksize: int, *, box: bool = False):
    if ksize <= 1:
        return arr_2d
    h, w = arr_2d.shape
    src = cp.ascontiguousarray(arr_2d, dtype=cp.float32)
    dst = cp.empty_like(src)
    block = (32, 8)
    grid = ((w + 31) // 32, (h + 7) // 8)
    if box:
        r = (int(ksize) | 1) // 2
        tmp = cp.empty_like(src)
        kernels["dilate_box_h"](grid, block, (src, tmp, np.int32(h), np.int32(w), np.int32(r)))
        kernels["dilate_box_v"](grid, block, (tmp, dst, np.int32(h), np.int32(w), np.int32(r)))
        return dst
    dy_np, dx_np = _ellipse_offsets_np(ksize)
    dy_g = cp.asarray(dy_np)
    dx_g = cp.asarray(dx_np)
    kernels["dilate_offs"](grid, block, (src, dst, dy_g, dx_g, np.int32(len(dy_np)), np.int32(h), np.int32(w)))
    return dst


def _cv2_cubic_weights_gpu(cp, t):
    a = -0.75
    t1 = t + 1.0
    t_inv = 1.0 - t
    w0 = ((a * t1 - 5.0 * a) * t1 + 8.0 * a) * t1 - 4.0 * a
    w1 = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0
    w2 = ((a + 2.0) * t_inv - (a + 3.0)) * t_inv * t_inv + 1.0
    w3 = 1.0 - w0 - w1 - w2
    return w0, w1, w2, w3


def _bicubic_resize_rep_gpu(cp, coarse_hwc, dh: int, dw: int):
    sh, sw, _ = coarse_hwc.shape
    c_f64 = coarse_hwc.astype(cp.float64)
    sx = (cp.arange(dw, dtype=cp.float64) + 0.5) * (sw / float(dw)) - 0.5
    fx = cp.floor(sx)
    ix = fx.astype(cp.int64)
    xw0, xw1, xw2, xw3 = _cv2_cubic_weights_gpu(cp, sx - fx)
    xi0, xi1, xi2, xi3 = cp.clip(ix - 1, 0, sw - 1), cp.clip(ix, 0, sw - 1), cp.clip(ix + 1, 0, sw - 1), cp.clip(ix + 2, 0, sw - 1)

    horiz = (
        c_f64[:, xi0, :] * xw0[None, :, None]
        + c_f64[:, xi1, :] * xw1[None, :, None]
        + c_f64[:, xi2, :] * xw2[None, :, None]
        + c_f64[:, xi3, :] * xw3[None, :, None]
    )

    sy = (cp.arange(dh, dtype=cp.float64) + 0.5) * (sh / float(dh)) - 0.5
    fy = cp.floor(sy)
    iy = fy.astype(cp.int64)
    yw0, yw1, yw2, yw3 = _cv2_cubic_weights_gpu(cp, sy - fy)
    yi0, yi1, yi2, yi3 = cp.clip(iy - 1, 0, sh - 1), cp.clip(iy, 0, sh - 1), cp.clip(iy + 1, 0, sh - 1), cp.clip(iy + 2, 0, sh - 1)

    out = (
        horiz[yi0, :, :] * yw0[:, None, None]
        + horiz[yi1, :, :] * yw1[:, None, None]
        + horiz[yi2, :, :] * yw2[:, None, None]
        + horiz[yi3, :, :] * yw3[:, None, None]
    )
    return out.astype(cp.float32)


def estimate_sky_and_noise_gpu(cp, kernels, hwc_gpu, fin_gpu=None):
    """Estimate (sky_2d, sig_sky) directly on GPU with deconv.rs parity."""
    h, w, _ = hwc_gpu.shape
    fin = fin_gpu if fin_gpu is not None else cp.isfinite(hwc_gpu).all(axis=2)
    has_fin = bool(fin[::4, ::4].any().item())
    if has_fin:
        sub_f = fin[::4, ::4]
        g_med = cp.array([cp.median(hwc_gpu[::4, ::4, c][sub_f]) for c in range(3)], dtype=cp.float32)
    else:
        g_med = cp.zeros(3, dtype=cp.float32)

    safe = cp.where(fin[..., None], hwc_gpu, g_med[None, None, :]).astype(cp.float32)
    gh, gw = 12, 16
    ys_b = [(r * h) // gh for r in range(gh + 1)]
    xs_b = [(c * w) // gw for c in range(gw + 1)]
    max_ny = max(max(1, (ys_b[r + 1] - ys_b[r] + 1) // 2) for r in range(gh))
    max_nx = max(max(1, (xs_b[c + 1] - xs_b[c] + 1) // 2) for c in range(gw))
    max_cell = max_ny * max_nx

    # Match deconv.rs exact cell bounds & (y0..y1:2, x0..x1:2) striding in 1 CUDA kernel + 1 batched cp.sort
    has_nan = 0 if bool(cp.all(fin).item()) else 1
    buf = cp.full((gh * gw, 3, max_cell), np.inf, dtype=cp.float32)
    cnts_gpu = cp.empty((gh * gw,), dtype=cp.int32)
    fin_u8 = fin.astype(cp.uint8) if has_nan else cp.empty(1, dtype=cp.uint8)
    kernels["pack_sky_cells"](
        (gh * gw,),
        (256,),
        (safe, fin_u8, np.int32(h), np.int32(w), np.int32(has_nan), np.int32(gh), np.int32(gw), np.int32(max_cell), buf, cnts_gpu),
    )
    cnts = cp.asnumpy(cnts_gpu)
    del cnts_gpu, fin_u8

    buf_s = cp.sort(buf, axis=2)
    del buf
    valid_c = cnts >= 16
    pos = np.where(valid_c, 0.20 * np.maximum(cnts - 1, 0), 0.0)
    lo_np = np.floor(pos).astype(np.int32)
    hi_np = np.where(valid_c, np.minimum(lo_np + 1, np.maximum(cnts - 1, 0)), 0).astype(np.int32)
    frac_g = cp.asarray((pos - lo_np).astype(np.float32))[:, None]
    ci_g = cp.arange(gh * gw, dtype=cp.int32)
    lo_g = cp.asarray(lo_np)
    hi_g = cp.asarray(hi_np)
    p20 = buf_s[ci_g, :, lo_g] * (np.float32(1.0) - frac_g) + buf_s[ci_g, :, hi_g] * frac_g
    del buf_s, lo_g, hi_g, frac_g, ci_g
    valid_g = cp.asarray(valid_c)[:, None]
    coarse_gpu = cp.where(valid_g, p20, g_med[None, :]).reshape(gh, gw, 3)
    del p20, valid_g

    for ch in range(3):
        coarse_gpu[:, :, ch] = _gaussian_blur_gpu(cp, kernels, coarse_gpu[:, :, ch], 3, 0.9)
    sky_2d = _bicubic_resize_rep_gpu(cp, coarse_gpu, h, w)
    del coarse_gpu

    y0_i, y1_i = h // 10, max(h // 10 + 4, (9 * h) // 10)
    x0_i, x1_i = w // 10, max(w // 10 + 4, (9 * w) // 10)
    sub_int = safe[y0_i:y1_i:2, x0_i:x1_i:2, :]
    del safe
    sig_sky = cp.empty(3, dtype=cp.float32)
    for ch in range(3):
        dx = cp.abs(sub_int[:, 1:, ch] - sub_int[:, :-1, ch]).ravel()
        dy = cp.abs(sub_int[1:, :, ch] - sub_int[:-1, :, ch]).ravel()
        d_all = cp.concatenate([dx, dy])
        med_d = float(cp.median(d_all).item()) if d_all.size else 0.0
        sig_sky[ch] = max(1.4826 * med_d / 1.4142135, 1e-6)
    return sky_2d, sig_sky


def _synthesize_anisotropic_moffat_batch_gpu(cp, fwhms, abs_arr, thetas, betas, size: int):
    sz = int(size) | 1
    n = len(fwhms)
    if n == 0:
        return cp.zeros((0, sz, sz), dtype=cp.float32)
    ab_c = cp.clip(cp.asarray(abs_arr, dtype=cp.float64), 1.0, 2.5)
    fh = cp.asarray(fwhms, dtype=cp.float64)
    f_maj = fh * cp.sqrt(ab_c)
    f_min = fh / cp.sqrt(ab_c)
    b = cp.maximum(cp.asarray(betas, dtype=cp.float64), 1.5)
    den = 2.0 * cp.sqrt(cp.power(2.0, 1.0 / b) - 1.0)
    a_maj = cp.maximum(f_maj / den, 0.25)[:, None, None]
    a_min = cp.maximum(f_min / den, 0.25)[:, None, None]
    half = sz // 2
    ax = cp.arange(-half, half + 1, dtype=cp.float64)
    xx, yy = cp.meshgrid(ax, ax)
    th = cp.asarray(thetas, dtype=cp.float64)[:, None, None]
    ct, st = cp.cos(th), cp.sin(th)
    xr = xx[None, :, :] * ct + yy[None, :, :] * st
    yr = -xx[None, :, :] * st + yy[None, :, :] * ct
    r2 = (xr / a_maj) ** 2 + (yr / a_min) ** 2
    ker = cp.power(1.0 + r2, -b[:, None, None])
    s = cp.sum(ker, axis=(1, 2), keepdims=True)
    ident = cp.zeros((sz, sz), dtype=cp.float64)
    ident[half, half] = 1.0
    good = cp.isfinite(s) & (s > 0.0)
    ker = cp.where(good, ker / cp.maximum(s, 1e-12), ident[None, :, :])
    return ker.astype(cp.float32)


def _factor_relative_kernel_batch_gpu(cp, p_meas_gpu, p_tgt_gpu, iters: int = 50):
    b, ks, _ = p_meas_gpu.shape
    if b == 0:
        return cp.zeros((0, ks, ks), dtype=cp.float32)
    p_m = cp.maximum(p_meas_gpu.astype(cp.float64), 0.0)
    p_m = p_m / cp.maximum(cp.sum(p_m, axis=(1, 2), keepdims=True), 1e-12)
    p_t = cp.maximum(p_tgt_gpu.astype(cp.float64), 0.0)
    p_t = p_t / cp.maximum(cp.sum(p_t, axis=(1, 2), keepdims=True), 1e-12)

    fft_sz = next_fast_len(ks * 2)
    pad = fft_sz // 2 - ks // 2
    half = ks // 2

    em = cp.zeros((b, fft_sz, fft_sz), dtype=cp.float64)
    em[:, :ks, :ks] = p_t
    em = cp.roll(em, (-(ks // 2), -(ks // 2)), axis=(1, 2))
    otf_t = cp.fft.rfft2(em, axes=(-2, -1))
    otf_t_conj = cp.conj(otf_t)

    ax = cp.arange(-half, half + 1, dtype=cp.float64)
    xx, yy = cp.meshgrid(ax, ax)
    k_init = cp.exp(-(xx ** 2 + yy ** 2) / (2.0 * 0.7 ** 2))
    k_init = k_init / cp.sum(k_init)

    y_emb = cp.zeros((b, fft_sz, fft_sz), dtype=cp.float64)
    y_emb[:, pad : pad + ks, pad : pad + ks] = p_m
    est = cp.zeros((b, fft_sz, fft_sz), dtype=cp.float64)
    est[:, pad : pad + ks, pad : pad + ks] = k_init[None, :, :]

    eps = 1e-9
    for _ in range(iters):
        conv = cp.fft.irfft2(cp.fft.rfft2(est, axes=(-2, -1)) * otf_t, s=(fft_sz, fft_sz), axes=(-2, -1))
        ratio = cp.where(conv > eps, y_emb / (conv + eps), 0.0)
        corr = cp.fft.irfft2(cp.fft.rfft2(ratio, axes=(-2, -1)) * otf_t_conj, s=(fft_sz, fft_sz), axes=(-2, -1))
        sub = cp.maximum(est[:, pad : pad + ks, pad : pad + ks] * corr[:, pad : pad + ks, pad : pad + ks], 0.0)
        s = cp.sum(sub, axis=(1, 2), keepdims=True)
        good = s > eps
        sub_norm = cp.where(good, sub / cp.maximum(s, eps), 0.0)
        est.fill(0.0)
        est[:, pad : pad + ks, pad : pad + ks] = sub_norm
        if not bool(cp.all(good).item()):
            est[~good[:, 0, 0], pad + half, pad + half] = 1.0

    out = est[:, pad : pad + ks, pad : pad + ks].astype(cp.float32)
    s_out = cp.sum(out, axis=(1, 2), keepdims=True)
    good_o = s_out > 0.0
    out = cp.where(good_o, out / cp.maximum(s_out, 1e-12), 0.0)
    if not bool(cp.all(good_o).item()):
        out[~good_o[:, 0, 0], half, half] = 1.0
    return out.astype(cp.float32)


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    step = max(tile - overlap, 16)
    pts = list(range(0, length - tile + 1, step))
    if pts[-1] != length - tile:
        pts.append(length - tile)
    return pts


def _raised_cosine_1d_np(n: int, overlap: int) -> np.ndarray:
    wt = np.ones(n, dtype=np.float32)
    if overlap > 0:
        ov = min(overlap, n // 2)
        ramp = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ov) + 0.5) / ov))
        wt[:ov] = np.maximum(ramp, 1e-3)
        wt[-ov:] = np.maximum(ramp[::-1], 1e-3)
    return wt


def deconvolve_spatial_ola_gpu_core(
    cp,
    kernels: dict[str, Any],
    hwc_gpu,
    psf_field: SpatialPSFField,
    cfg: OLAConfig,
    *,
    is_stars_only: bool = False,
    zero_sky: bool = False,
    protect_mask_gpu=None,
    sky_bg_gpu=None,
    sig_sky_gpu=None,
    per_channel_fields: Optional[tuple[SpatialPSFField, SpatialPSFField, SpatialPSFField]] = None,
    fin_gpu=None,
):
    """Run full OLA Wavelet-RL + BrightDamp on GPU arrays with <= 1.5 GB extra VRAM."""
    from astrostack.ai.spatial_deconv import _taper_weights_2d

    t_start = time.perf_counter()
    h, w, _ = hwc_gpu.shape
    fin = fin_gpu if fin_gpu is not None else cp.isfinite(hwc_gpu).all(axis=2)

    t_bg0 = time.perf_counter()
    if zero_sky:
        sky_2d = None
        if sig_sky_gpu is not None:
            sig_sky = sig_sky_gpu
        else:
            _, sig_sky = estimate_sky_and_noise_gpu(cp, kernels, hwc_gpu, fin_gpu=fin)
    elif sky_bg_gpu is not None and sig_sky_gpu is not None:
        sky_2d = sky_bg_gpu
        sig_sky = sig_sky_gpu
    elif is_stars_only:
        sky_2d = None
        zero_sky = True
        _, sig_sky = estimate_sky_and_noise_gpu(cp, kernels, hwc_gpu, fin_gpu=fin)
    else:
        sky_2d, sig_sky = estimate_sky_and_noise_gpu(cp, kernels, hwc_gpu, fin_gpu=fin)
    sky_bg_s = float(time.perf_counter() - t_bg0)

    if zero_sky or sky_2d is None:
        rel = cp.where(fin[..., None], hwc_gpu, np.float32(0.0)).astype(cp.float32)
        g_max_per_px = cp.max(rel, axis=2)
        max_v = float(cp.max(g_max_per_px).item())
        if max_v > 100.0:
            sat_ref = 0.95 * max_v if max_v >= 40000.0 else 65535.0
        else:
            sat_ref = max(1.0, float(cp.percentile(rel[::2, ::2, :], 99.999).item()))
    else:
        g_fill = cp.where(fin[..., None], hwc_gpu, sky_2d).astype(cp.float32)
        rel = g_fill - sky_2d
        g_max_per_px = cp.max(g_fill, axis=2)
        max_v = float(cp.max(g_max_per_px).item())
        if max_v > 100.0:
            sat_ref = 0.95 * max_v if max_v >= 40000.0 else 65535.0
        else:
            sat_ref = max(1.0, float(cp.percentile(g_fill[::2, ::2, :], 99.999).item()))
        del g_fill

    sat_2d = g_max_per_px >= np.float32(float(cfg.sat_frac_ref) * sat_ref)
    del g_max_per_px
    if bool(cp.any(sat_2d).item()):
        sat_f = sat_2d.astype(cp.float32)
        sat_dil = _dilate_gpu(cp, kernels, sat_f, 5, box=True) > np.float32(0.5)
        sat_halo = _dilate_gpu(cp, kernels, sat_f, 17, box=False)
        alpha_sat = _gaussian_blur_gpu(cp, kernels, sat_halo, 21, 4.5)
        del sat_f, sat_halo
    else:
        sat_dil, alpha_sat = sat_2d, None

    valid_w_full = cp.where(sat_dil | (~fin), np.float32(0.0), np.float32(1.0)).astype(cp.float32)
    del sat_2d, sat_dil
    sig_sky_np = cp.asnumpy(sig_sky).astype(np.float64)
    sig_lum = float(0.2126 * sig_sky_np[0] + 0.7152 * sig_sky_np[1] + 0.0722 * sig_sky_np[2])

    tile = min(int(cfg.tile), h, w)
    ov = min(int(cfg.overlap), tile // 3)
    pad = int(cfg.pad)

    y_pos = cp.maximum(rel, np.float32(0.0)).astype(cp.float32)
    y_ext = cp.pad(y_pos, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    del y_pos
    y_zero = y_ext[pad : pad + h, pad : pad + w, :]  # zero-copy view saving 100 MB

    rel_lum = np.float32(0.2126) * y_zero[..., 0] + np.float32(0.7152) * y_zero[..., 1] + np.float32(0.0722) * y_zero[..., 2]

    dk = int(cfg.snr_dilate_ksize) | 1
    w_sig_3 = cp.empty((h, w, 3), dtype=cp.float32)
    for c in range(3):
        sm_c = _gaussian_blur_gpu(cp, kernels, y_zero[..., c], 5, 1.0)
        sm_c = _dilate_gpu(cp, kernels, sm_c, dk, box=False)
        sm_c = _gaussian_blur_gpu(cp, kernels, sm_c, dk, float(cfg.snr_blur_sigma))
        lo_c = float(cfg.snr_gate_lo) * float(sig_sky_np[c])
        hi_c = float(cfg.snr_gate_hi) * float(sig_sky_np[c])
        ttc = cp.clip((sm_c - np.float32(lo_c)) / np.float32(max(hi_c - lo_c, 1e-6)), np.float32(0.0), np.float32(1.0))
        w_sig_3[..., c] = ttc * ttc * (np.float32(3.0) - np.float32(2.0) * ttc)
    del sm_c, ttc

    sm_lum_act = cp.max(w_sig_3, axis=2) > np.float32(0.25)
    if alpha_sat is not None:
        w_sig_3 = w_sig_3 * (np.float32(1.0) - cp.clip(alpha_sat, np.float32(0.0), np.float32(1.0)))[..., None]
    if protect_mask_gpu is not None:
        w_sig_3 = w_sig_3 * (np.float32(1.0) - cp.clip(protect_mask_gpu.astype(cp.float32), np.float32(0.0), np.float32(1.0)))[..., None]

    if cfg.bright_damp:
        damp_src = rel_lum if is_stars_only else cp.maximum(
            rel_lum - _gaussian_blur_gpu(cp, kernels, rel_lum, 31, 6.5), np.float32(0.0)
        )
        sm_bright = _dilate_gpu(cp, kernels, damp_src, 15, box=False)
        sm_bright = _gaussian_blur_gpu(cp, kernels, sm_bright, 15, 3.0)
        fb = cp.clip((sm_bright - np.float32(100.0 * sig_lum)) / np.float32(max(800.0 * sig_lum, 1.0)), np.float32(0.0), np.float32(1.0))
        sb_full = fb * fb * (np.float32(3.0) - np.float32(2.0) * fb)
        step_full = np.float32(1.0) - np.float32(0.78) * sb_full
        sb_ext = cp.pad(sb_full, ((pad, pad), (pad, pad)), mode="edge")
        step_ext = cp.pad(step_full, ((pad, pad), (pad, pad)), mode="edge")
        del damp_src, sm_bright, fb, sb_full, step_full
    else:
        sb_ext, step_ext = None, None

    need_grain = float(cfg.wavelet_grain_snr_hi) > float(cfg.snr_gate_hi)
    if not need_grain:
        del rel_lum

    ys = _tile_starts(h, tile, ov)
    xs = _tile_starts(w, tile, ov)
    win2d = cp.asarray(_raised_cosine_1d_np(tile, ov)[:, None] * _raised_cosine_1d_np(tile, ov)[None, :], dtype=cp.float32)

    accum = cp.zeros((h, w, 3), dtype=cp.float32)
    w_sum = cp.zeros((h, w), dtype=cp.float32)
    vw_ext = cp.pad(valid_w_full, ((pad, pad), (pad, pad)), mode="edge")
    wsig_ext = cp.pad(sm_lum_act.astype(cp.uint8), ((pad, pad), (pad, pad)), mode="edge")
    del valid_w_full, sm_lum_act

    ref_fld = per_channel_fields[1] if per_channel_fields is not None else psf_field
    shared_tgt_fwhm = max(float(cfg.fwhm_floor), float(cfg.target_c) * float(ref_fld.fwhm_center))

    hp = tile + 2 * pad
    wp = tile + 2 * pad
    ext_w = w + 2 * pad
    all_coords = [(y0, x0) for y0 in ys for x0 in xs]
    n_all = len(all_coords)
    y0_g = cp.asarray([c[0] for c in all_coords], dtype=cp.int32)
    x0_g = cp.asarray([c[1] for c in all_coords], dtype=cp.int32)
    act_flags_g = cp.zeros((n_all,), dtype=cp.uint8)
    kernels["check_active_tiles"](
        (n_all,),
        (256,),
        (wsig_ext, y0_g, x0_g, np.int32(ext_w), np.int32(hp), np.int32(wp), np.int32(n_all), act_flags_g),
    )
    act_flags = cp.asnumpy(act_flags_g).astype(bool)
    del y0_g, x0_g, act_flags_g

    active_coords: list[tuple[int, int]] = []
    for (y0, x0), is_act in zip(all_coords, act_flags):
        if bool(is_act):
            active_coords.append((y0, x0))
        else:
            accum[y0 : y0 + tile, x0 : x0 + tile, :] += y_zero[y0 : y0 + tile, x0 : x0 + tile, :] * win2d[..., None]
            w_sum[y0 : y0 + tile, x0 : x0 + tile] += win2d

    t_ola0 = time.perf_counter()
    iters_list: list[int] = []
    ch_iters = cfg.iters_per_ch if cfg.iters_per_ch is not None else (int(cfg.iterations),) * 3

    try:
        cp.fft.config.get_plan_cache().set_size(24)
    except Exception:
        pass

    if active_coords:
        n_act = len(active_coords)
        flds = per_channel_fields if per_channel_fields is not None else (psf_field, psf_field, psf_field)
        n_ch_k = 3 if per_channel_fields is not None else 1

        fl_arr = np.empty((n_act, n_ch_k), dtype=np.float64)
        ab_arr = np.empty((n_act, n_ch_k), dtype=np.float64)
        th_arr = np.empty((n_act, n_ch_k), dtype=np.float64)
        bm_arr = np.empty((n_act, n_ch_k), dtype=np.float64)
        for ti, (y0, x0) in enumerate(active_coords):
            cx, cy = x0 + 0.5 * tile, y0 + 0.5 * tile
            for ck in range(n_ch_k):
                fl_arr[ti, ck], ab_arr[ti, ck], th_arr[ti, ck], bm_arr[ti, ck] = flds[ck].eval_at_px(cx, cy)

        ks_mat = np.clip(np.ceil(4.2 * np.maximum(fl_arr, 3.0)).astype(np.int32) | 1, 15, 39)
        teff_mat = np.minimum(shared_tgt_fwhm, np.maximum(1.75, 0.96 * fl_arr))
        rel_kernels_cpu: list[list[np.ndarray]] = [[None, None, None] for _ in range(n_act)]  # type: ignore[list-item]

        for ks_val in np.unique(ks_mat):
            mask_k = ks_mat == ks_val
            coords_k = np.argwhere(mask_k)
            f_sub = fl_arr[mask_k]
            a_sub = ab_arr[mask_k]
            t_sub = th_arr[mask_k]
            b_sub = bm_arr[mask_k]
            pm_k = _synthesize_anisotropic_moffat_batch_gpu(cp, f_sub, a_sub, t_sub, b_sub, int(ks_val))
            if cfg.mode == "classic_rl":
                kr_k = pm_k
            else:
                te_sub = teff_mat[mask_k]
                need = ~((f_sub <= te_sub + 0.04) & (a_sub <= 1.04))
                hk = int(ks_val) // 2
                kr_k = cp.zeros_like(pm_k)
                kr_k[:, hk, hk] = 1.0
                if np.any(need):
                    n_need = int(np.count_nonzero(need))
                    pt_k = _synthesize_anisotropic_moffat_batch_gpu(
                        cp, te_sub[need], np.ones(n_need, dtype=np.float64), np.zeros(n_need, dtype=np.float64), b_sub[need], int(ks_val)
                    )
                    kr_k[need] = _factor_relative_kernel_batch_gpu(cp, pm_k[need], pt_k, iters=50)
            kr_np = cp.asnumpy(kr_k)
            for idx_k, (ti_idx, ck_idx) in enumerate(coords_k):
                k_arr = kr_np[idx_k]
                if n_ch_k == 1:
                    rel_kernels_cpu[ti_idx] = [k_arr, k_arr, k_arr]
                else:
                    rel_kernels_cpu[ti_idx][ck_idx] = k_arr
            del pm_k, kr_k

        tile_ks_max_arr = np.array([max(k.shape[0] for k in rel_kernels_cpu[ti]) for ti in range(n_act)], dtype=np.int32)
        tile_fft_arr = np.array(
            [(next_fast_len(hp + 2 * (int(k) // 2)), next_fast_len(wp + 2 * (int(k) // 2))) for k in tile_ks_max_arr],
            dtype=np.int32,
        )
        uniq_fft = np.unique(tile_fft_arr, axis=0)

        for fft_pair in uniq_fft:
            fft_h, fft_w = int(fft_pair[0]), int(fft_pair[1])
            grp_indices = np.where((tile_fft_arr[:, 0] == fft_h) & (tile_fft_arr[:, 1] == fft_w))[0]
            ks_max = int(np.max(tile_ks_max_arr[grp_indices]))
            half = ks_max // 2
            rb_h = fft_h - hp - half
            rb_w = fft_w - wp - half
            tw_gpu = cp.asarray(_taper_weights_2d(fft_h, fft_w, ks_max, ks_max), dtype=cp.float32)

            n_grp = len(grp_indices)

            k_grp_np = np.zeros((n_grp, 3, ks_max, ks_max), dtype=np.float32)
            for gi, ti in enumerate(grp_indices):
                for ck in range(3):
                    kb = rel_kernels_cpu[ti][ck]
                    kh = kb.shape[0]
                    if kh < ks_max:
                        off = (ks_max - kh) // 2
                        k_grp_np[gi, ck, off : off + kh, off : off + kh] = kb
                    else:
                        k_grp_np[gi, ck] = kb
                    sk = float(k_grp_np[gi, ck].sum())
                    if sk > 0.0:
                        k_grp_np[gi, ck] /= sk

            skip_grp = (np.abs(k_grp_np[:, :, half, half] - 1.0) < 1e-4) & (k_grp_np.sum(axis=(2, 3)) <= 1.0001)

            # Adaptive VRAM budget keeping peak <= 1.5 GB alongside NAFNet CUDA EP
            free_b, _ = cp.cuda.runtime.memGetInfo()
            est_per_tile_b = max(1, 12 * 3 * fft_h * fft_w * 4)
            budget_b = min(200 * 1024 * 1024, max(64 * 1024 * 1024, int(0.22 * free_b)))
            batch_tiles = max(2, min(6, int(budget_b // est_per_tile_b), n_grp))

            real_lam = np.float32(0.5 * float(cfg.reg_lambda))
            eps = np.float32(1e-7)
            use_tv = 1 if float(cfg.reg_lambda) > 0.0 else 0
            has_lam_map = 1 if sb_ext is not None else 0
            has_step = 1 if step_ext is not None else 0
            block_tv = (32, 8, 1)
            grid_tv_base = ((fft_w + 31) // 32, (fft_h + 7) // 8)

            b_start = 0
            while b_start < n_grp:
                b_end = min(b_start + batch_tiles, n_grp)
                bs = b_end - b_start
                sub_idx = grp_indices[b_start:b_end]
                coords_b = [active_coords[ti] for ti in sub_idx]

                p_in = cp.empty((bs, 3, hp, wp), dtype=cp.float32)
                for idx, (y0, x0) in enumerate(coords_b):
                    p_in[idx] = cp.moveaxis(y_ext[y0 : y0 + hp, x0 : x0 + wp, :], -1, 0)

                dmax = cp.max(p_in, axis=(2, 3))
                dmax_np = cp.asnumpy(dmax)
                skip_b = skip_grp[b_start:b_end] | (dmax_np <= 1e-7)
                if bool(np.all(skip_b)):
                    for idx, (y0, x0) in enumerate(coords_b):
                        crop = cp.moveaxis(p_in[idx, :, pad : pad + tile, pad : pad + tile], 0, -1)
                        accum[y0 : y0 + tile, x0 : x0 + tile, :] += crop * win2d[..., None]
                        w_sum[y0 : y0 + tile, x0 : x0 + tile] += win2d
                    iters_list.extend([0] * bs)
                    del p_in
                    b_start = b_end
                    continue

                crop_in = cp.ascontiguousarray(p_in[:, :, pad : pad + tile, pad : pad + tile])
                dmax_safe = cp.maximum(dmax, eps)
                f_pad = cp.pad(p_in / dmax_safe[:, :, None, None], ((0, 0), (0, 0), (half, rb_h), (half, rb_w)), mode="edge")
                del p_in

                em_k = cp.zeros((bs, 3, fft_h, fft_w), dtype=cp.float32)
                em_k[:, :, :ks_max, :ks_max] = cp.asarray(k_grp_np[b_start:b_end])
                em_k = cp.roll(em_k, (-half, -half), axis=(2, 3))
                otf_3 = cp.fft.rfft2(em_k, axes=(-2, -1))
                del em_k

                for _ in range(2):
                    bl = cp.fft.irfft2(cp.fft.rfft2(f_pad, axes=(-2, -1)) * otf_3, s=(fft_h, fft_w), axes=(-2, -1))
                    f_pad = tw_gpu[None, None, :, :] * f_pad + (np.float32(1.0) - tw_gpu[None, None, :, :]) * bl
                    del bl
                f_pad = cp.maximum(f_pad, np.float32(0.0))

                vw_p = cp.empty((bs, hp, wp), dtype=cp.float32)
                for idx, (y0, x0) in enumerate(coords_b):
                    vw_p[idx] = vw_ext[y0 : y0 + hp, x0 : x0 + wp]
                w_pad = cp.pad(vw_p, ((0, 0), (half, rb_h), (half, rb_w)), mode="edge")
                del vw_p

                w_fft = cp.fft.rfft2(w_pad, axes=(-2, -1))[:, None, :, :]
                norm_den = cp.maximum(
                    cp.fft.irfft2(w_fft * cp.conj(otf_3), s=(fft_h, fft_w), axes=(-2, -1)), np.float32(1e-4)
                )
                del w_fft

                wf_pad = w_pad[:, None, :, :] * f_pad
                w_valid_m = w_pad > np.float32(0.01)  # (bs, fft_h, fft_w)
                del w_pad
                est = cp.maximum(f_pad, eps)
                del f_pad

                if step_ext is not None:
                    p_step = cp.empty((bs, hp, wp), dtype=cp.float32)
                    for idx, (y0, x0) in enumerate(coords_b):
                        p_step[idx] = step_ext[y0 : y0 + hp, x0 : x0 + wp]
                    step_pad = cp.pad(p_step, ((0, 0), (half, rb_h), (half, rb_w)), mode="edge")
                    del p_step
                else:
                    step_pad = cp.empty(1, dtype=cp.float32)

                if sb_ext is not None:
                    p_sb = cp.empty((bs, hp, wp), dtype=cp.float32)
                    for idx, (y0, x0) in enumerate(coords_b):
                        p_sb[idx] = sb_ext[y0 : y0 + hp, x0 : x0 + wp]
                    lam_pad = real_lam * (np.float32(1.0) + np.float32(8.0) * cp.pad(p_sb, ((0, 0), (half, rb_h), (half, rb_w)), mode="edge"))
                    del p_sb
                else:
                    lam_pad = cp.empty(1, dtype=cp.float32)

                act_p = cp.empty((bs, hp, wp), dtype=cp.uint8)
                for idx, (y0, x0) in enumerate(coords_b):
                    act_p[idx] = wsig_ext[y0 : y0 + hp, x0 : x0 + wp]
                act_pad = cp.pad(act_p, ((0, 0), (half, rb_h), (half, rb_w)), mode="constant", constant_values=0)
                del act_p
                act_cnts_np = np.maximum(cp.asnumpy(cp.sum(act_pad, axis=(1, 2))), 1).astype(np.float64)

                # Flatten (bs, 3, ...) -> (bs*3, ...) for zero-waste active-slice execution
                n_bc = bs * 3
                est_flat = est.reshape(n_bc, fft_h, fft_w)
                wf_flat = wf_pad.reshape(n_bc, fft_h, fft_w)
                nd_flat = norm_den.reshape(n_bc, fft_h, fft_w)
                otf_flat = otf_3.reshape(n_bc, otf_3.shape[-2], otf_3.shape[-1])
                otf_conj_flat = cp.conj(otf_flat)
                upd_full = cp.empty_like(est_flat)
                all_ti_gpu = cp.asarray(np.arange(n_bc, dtype=np.int32) // 3)
                diff_sums_full = cp.empty((n_bc,), dtype=cp.float64)
                ref_sums_full = cp.empty((n_bc,), dtype=cp.float64)

                used = 0
                max_ch_it = max(ch_iters)
                skip_gpu = cp.asarray(skip_b)
                tile_done = np.zeros(bs, dtype=bool)
                prev_act_bc: Optional[np.ndarray] = None
                cached_sub: Optional[tuple] = None

                for it in range(max_ch_it):
                    run_mat = np.array(
                        [
                            (not tile_done[ti]) and (not skip_b[ti, c]) and (it < ch_iters[c])
                            for ti in range(bs)
                            for c in range(3)
                        ],
                        dtype=bool,
                    ).reshape(bs, 3)
                    act_bc = np.flatnonzero(run_mat.ravel()).astype(np.int32)
                    m_act = len(act_bc)
                    if m_act == 0:
                        break
                    used = it + 1

                    full_batch = m_act == n_bc
                    if full_batch:
                        if cached_sub is not None:
                            prev_g = cached_sub[0]
                            est_flat[prev_g] = cached_sub[1]
                            cached_sub = None
                            prev_act_bc = None
                        est_a = est_flat
                        upd_a = upd_full
                        otf_a = otf_flat
                        otf_ca = otf_conj_flat
                        wf_a = wf_flat
                        nd_a = nd_flat
                        ti_g = all_ti_gpu
                        wm_a = cp.repeat(w_valid_m[:, None, :, :], 3, axis=1).reshape(n_bc, fft_h, fft_w)
                        ds_a = diff_sums_full
                        rs_a = ref_sums_full
                    else:
                        if prev_act_bc is None or not np.array_equal(act_bc, prev_act_bc):
                            if cached_sub is not None:
                                prev_g, prev_est_a = cached_sub[0], cached_sub[1]
                                est_flat[prev_g] = prev_est_a
                            act_bc_g = cp.asarray(act_bc)
                            act_ti_g = cp.asarray(act_bc // 3)
                            est_a = est_flat[act_bc_g]
                            upd_a = cp.empty_like(est_a)
                            otf_a = otf_flat[act_bc_g]
                            otf_ca = otf_conj_flat[act_bc_g]
                            wf_a = wf_flat[act_bc_g]
                            nd_a = nd_flat[act_bc_g]
                            ti_g = act_ti_g
                            wm_a = cp.ascontiguousarray(w_valid_m[act_ti_g])
                            ds_a = diff_sums_full[:m_act]
                            rs_a = ref_sums_full[:m_act]
                            prev_act_bc = act_bc
                            cached_sub = (act_bc_g, est_a, upd_a, otf_a, otf_ca, wf_a, nd_a, ti_g, wm_a, ds_a, rs_a)
                        else:
                            act_bc_g, est_a, upd_a, otf_a, otf_ca, wf_a, nd_a, ti_g, wm_a, ds_a, rs_a = cached_sub  # type: ignore[misc]

                    conv = cp.maximum(
                        cp.fft.irfft2(cp.fft.rfft2(est_a, axes=(-2, -1)) * otf_a, s=(fft_h, fft_w), axes=(-2, -1)), eps
                    )
                    ratio = cp.where(wm_a, wf_a / conv, np.float32(0.0))
                    del conv
                    corr = cp.fft.irfft2(cp.fft.rfft2(ratio, axes=(-2, -1)) * otf_ca, s=(fft_h, fft_w), axes=(-2, -1))
                    del ratio
                    corr = cp.where(nd_a > np.float32(0.02), corr / nd_a, np.float32(1.0))

                    check_stop = 1 if (cfg.stop_criterion > 0.0 and it >= 3) else 0
                    if check_stop:
                        ds_a.fill(0.0)
                        rs_a.fill(0.0)

                    kernels["tv_rl_update"](
                        (grid_tv_base[0], grid_tv_base[1], m_act),
                        block_tv,
                        (
                            est_a, corr, lam_pad, step_pad, act_pad, ti_g, upd_a, ds_a, rs_a,
                            np.int32(m_act), np.int32(fft_h), np.int32(fft_w),
                            np.int32(use_tv), np.float32(real_lam), np.int32(has_lam_map), np.int32(has_step),
                            np.int32(check_stop),
                        ),
                    )
                    del corr

                    if full_batch:
                        est_flat, upd_full = upd_full, est_flat
                        est = est_flat.reshape(bs, 3, fft_h, fft_w)
                    else:
                        # Swap subset buffers in-place without scattering back until active set changes or loop ends
                        cached_sub = (act_bc_g, upd_a, est_a, otf_a, otf_ca, wf_a, nd_a, ti_g, wm_a, ds_a, rs_a)

                    if check_stop:
                        ds_np = cp.asnumpy(ds_a)
                        rs_np = cp.asnumpy(rs_a)
                        rel_mat = np.zeros((bs, 3), dtype=np.float64)
                        for idx_m, bc_val in enumerate(act_bc):
                            ti_m, ck_m = int(bc_val) // 3, int(bc_val) % 3
                            cnt = act_cnts_np[ti_m]
                            rel_mat[ti_m, ck_m] = (ds_np[idx_m] / cnt) / ((rs_np[idx_m] / cnt) + 1e-6)
                        tile_max_rel = np.max(rel_mat, axis=1)
                        tile_done |= (tile_max_rel > 0.0) & (tile_max_rel < float(cfg.stop_criterion))
                        if bool(np.all(tile_done)):
                            break

                if cached_sub is not None:
                    est_flat[cached_sub[0]] = cached_sub[1]
                    cached_sub = None
                    del wm_a, act_bc_g, act_ti_g, est_a, upd_a, otf_a, otf_ca, wf_a, nd_a
                est = est_flat.reshape(bs, 3, fft_h, fft_w)

                crop_est = est[:, :, half + pad : half + pad + tile, half + pad : half + pad + tile] * dmax_safe[:, :, None, None]
                crop_out = cp.where(skip_gpu[:, :, None, None], crop_in, crop_est)
                for idx, (y0, x0) in enumerate(coords_b):
                    tile_hwc = cp.moveaxis(crop_out[idx], 0, -1)
                    accum[y0 : y0 + tile, x0 : x0 + tile, :] += tile_hwc * win2d[..., None]
                    w_sum[y0 : y0 + tile, x0 : x0 + tile] += win2d
                iters_list.extend([used] * bs)
                del crop_in, otf_3, otf_flat, otf_conj_flat, norm_den, nd_flat, wf_pad, wf_flat, w_valid_m
                del est, est_flat, upd_full, act_pad, step_pad, lam_pad, diff_sums_full, ref_sums_full, all_ti_gpu, crop_est, crop_out
                b_start = b_end
            del tw_gpu

    t_ola_end = time.perf_counter()
    del y_ext, vw_ext, wsig_ext, sb_ext, step_ext, win2d
    delta = (accum / cp.maximum(w_sum[..., None], np.float32(1e-6))) - rel
    del accum, w_sum
    if need_grain:
        gk = int(cfg.wavelet_grain_ksize) | 1
        delta_sm = cp.empty_like(delta)
        for c in range(3):
            delta_sm[..., c] = _gaussian_blur_gpu(cp, kernels, delta[..., c], gk, float(cfg.wavelet_grain_sigma))
        sm_raw = _gaussian_blur_gpu(cp, kernels, rel_lum, 5, 1.0)
        del rel_lum
        lo_g = float(cfg.snr_gate_hi) * sig_lum
        span_g = max((float(cfg.wavelet_grain_snr_hi) - float(cfg.snr_gate_hi)) * sig_lum, 1e-6)
        tg = cp.clip((sm_raw - np.float32(lo_g)) / np.float32(span_g), np.float32(0.0), np.float32(1.0))
        del sm_raw
        w_d1 = (tg * tg * (np.float32(3.0) - np.float32(2.0) * tg))[..., None]
        del tg
        delta = delta_sm + w_d1 * (delta - delta_sm)
        del delta_sm, w_d1

    if sky_2d is not None:
        g_fill_out = sky_2d + rel
    else:
        g_fill_out = rel
    out = (g_fill_out + w_sig_3 * delta).astype(cp.float32)
    del rel, w_sig_3, delta
    if alpha_sat is not None:
        out = alpha_sat[..., None] * g_fill_out + (np.float32(1.0) - alpha_sat[..., None]) * out
        del alpha_sat
    del g_fill_out

    if max_v > 100.0:
        hi_mask = fin[..., None] & (out > np.float32(55000.0))
        if bool(cp.any(hi_mask).item()):
            out = cp.where(
                hi_mask,
                np.float32(55000.0) + np.float32(9500.0) * cp.tanh((out - np.float32(55000.0)) / np.float32(9500.0)),
                out,
            )
    if not bool(cp.all(fin).item()):
        out = cp.where(fin[..., None], out, cp.nan)

    cp.cuda.Stream.null.synchronize()
    return out, {
        "n_tiles": n_all,
        "mean_iters": float(np.mean(iters_list)) if iters_list else 0.0,
        "sky_bg_s": round(sky_bg_s, 4),
        "ola_s": round(float(t_ola_end - t_ola0), 4),
        "sig_sky": [round(float(s), 3) for s in sig_sky_np],
        "target_fwhm": round(float(shared_tgt_fwhm), 3),
        "total_s": round(float(time.perf_counter() - t_start), 4),
    }


def deconvolve_single_layer_gpu(
    hwc_in: np.ndarray,
    psf_field: SpatialPSFField,
    rgb_fields: tuple[SpatialPSFField, SpatialPSFField, SpatialPSFField],
    cfg: OLAConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Execute full AP-41b SINGLE_LAYER on CuPy GPU with clean VRAM teardown."""
    import cupy as cp

    cp.cuda.Device().use()
    free_cupy_pools()
    t0 = time.perf_counter()
    pool = cp.get_default_memory_pool()
    kernels = _get_kernels(cp)
    try:
        hwc_gpu = cp.asarray(np.ascontiguousarray(hwc_in, dtype=np.float32))
        out_gpu, info = deconvolve_spatial_ola_gpu_core(
            cp, kernels, hwc_gpu, psf_field, cfg,
            is_stars_only=False, per_channel_fields=rgb_fields,
        )
        del hwc_gpu
        peak_vram_mb = pool.total_bytes() / (1024.0 * 1024.0)
        out_np = cp.asnumpy(out_gpu)
        del out_gpu
        info["peak_vram_mb"] = round(peak_vram_mb, 1)
        info["prep_s"] = round(max(0.0, (time.perf_counter() - t0) - float(info["ola_s"])), 4)
        return out_np, info
    finally:
        try:
            cp.fft.config.get_plan_cache().clear()
        except Exception:
            pass
        free_cupy_pools()


def deconvolve_split_layer_gpu(
    hwc_in: np.ndarray,
    sl_in: np.ndarray,
    lum_fld: SpatialPSFField,
    rgb_flds: tuple[SpatialPSFField, SpatialPSFField, SpatialPSFField],
    cfg_stars: OLAConfig,
    cfg_sl: OLAConfig,
    *,
    scene_class: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Execute full AP-41b SPLIT_LAYER (prep + stars pass + starless pass + recombine) on CuPy GPU."""
    import cupy as cp

    cp.cuda.Device().use()
    free_cupy_pools()
    t0 = time.perf_counter()
    pool = cp.get_default_memory_pool()
    kernels = _get_kernels(cp)
    try:
        hwc_np = np.ascontiguousarray(hwc_in, dtype=np.float32)
        sl_np_in = np.ascontiguousarray(sl_in, dtype=np.float32)
        fin_np = np.isfinite(hwc_np).all(axis=2)
        fin_gpu = cp.asarray(fin_np)
        has_all_fin = bool(np.all(fin_np))

        # Phase A: sky_2d + scene protect_mask from sl_gpu alone (~350 MB peak, not overlapped with hwc_gpu/stars)
        t_prep0 = time.perf_counter()
        sl_gpu = cp.asarray(sl_np_in)
        sky_2d, sig_sky = estimate_sky_and_noise_gpu(cp, kernels, sl_gpu, fin_gpu=fin_gpu)

        hwc_gpu = cp.asarray(hwc_np)
        if has_all_fin:
            max_raw_v = float(cp.max(hwc_gpu).item())
        else:
            max_raw_v = float(cp.max(cp.where(fin_gpu, cp.max(hwc_gpu, axis=2), np.float32(-1e30))).item())
        if max_raw_v > 100.0:
            sat_ref_raw = 0.95 * max_raw_v if max_raw_v >= 40000.0 else 65535.0
        else:
            sat_ref_raw = max(1.0, float(cp.percentile(cp.where(fin_gpu, hwc_gpu[..., 1], np.float32(0.0))[::2, ::2], 99.999).item()))

        sat_ref_sl = 65535.0 if max_raw_v > 100.0 else sat_ref_raw
        protect_2d_np = None
        if scene_class in ("HDR_CORE", "REFLECTION_CLUSTER"):
            sl_rel = cp.maximum((sl_gpu if has_all_fin else cp.where(fin_gpu[..., None], sl_gpu, np.float32(0.0))) - sky_2d, np.float32(0.0))
            sl_lum = np.float32(0.2126) * sl_rel[..., 0] + np.float32(0.7152) * sl_rel[..., 1] + np.float32(0.0722) * sl_rel[..., 2]
            del sl_rel
            if scene_class == "HDR_CORE":
                core_thr = max(0.35 * sat_ref_sl, float(cp.percentile(sl_lum[::2, ::2], 99.6).item()))
                pm = cp.clip((sl_lum - np.float32(0.65 * core_thr)) / np.float32(max(0.35 * core_thr, 1e-6)), np.float32(0.0), np.float32(1.0))
                protect_gpu = _gaussian_blur_gpu(cp, kernels, pm, 15, 4.0)
                protect_2d_np = cp.asnumpy(protect_gpu)
                del pm, protect_gpu
            else:
                halo_thr = max(0.06 * sat_ref_sl, float(cp.percentile(sl_lum[::2, ::2], 99.0).item()))
                pm = cp.clip((sl_lum - np.float32(0.5 * halo_thr)) / np.float32(max(0.5 * halo_thr, 1e-6)), np.float32(0.0), np.float32(1.0))
                pm_d = _dilate_gpu(cp, kernels, pm, 15, box=True)
                protect_gpu = _gaussian_blur_gpu(cp, kernels, pm_d, 21, 6.0)
                protect_2d_np = cp.asnumpy(protect_gpu)
                del pm, pm_d, protect_gpu
            del sl_lum

        raw_sat = cp.max(hwc_gpu if has_all_fin else cp.where(fin_gpu[..., None], hwc_gpu, np.float32(0.0)), axis=2) >= np.float32(0.82 * sat_ref_raw)
        if bool(cp.any(raw_sat).item()):
            raw_halo = _dilate_gpu(cp, kernels, raw_sat.astype(cp.float32), 17, box=False)
            sat_prot_2d = _gaussian_blur_gpu(cp, kernels, raw_halo, 21, 4.5)
            del raw_halo
        else:
            sat_prot_2d = None
        del raw_sat

        # Compute st_diff in-place in hwc_gpu to avoid extra 100 MB peak buffer
        hwc_gpu -= sl_gpu
        del sl_gpu
        stars_neg_gpu = cp.minimum(hwc_gpu, np.float32(0.0)) if has_all_fin else cp.where(fin_gpu[..., None], cp.minimum(hwc_gpu, np.float32(0.0)), np.float32(0.0))
        stars_neg_np = cp.asnumpy(stars_neg_gpu)
        del stars_neg_gpu
        stars_pos = cp.maximum(hwc_gpu, np.float32(0.0)) if has_all_fin else cp.where(fin_gpu[..., None], cp.maximum(hwc_gpu, np.float32(0.0)), cp.nan)
        del hwc_gpu
        prep_split_s = float(time.perf_counter() - t_prep0)

        # Pass 1: Stars layer
        stars_dec_gpu, info_st = deconvolve_spatial_ola_gpu_core(
            cp, kernels, stars_pos, lum_fld, cfg_stars,
            is_stars_only=True, zero_sky=True, protect_mask_gpu=sat_prot_2d,
            sig_sky_gpu=sig_sky, per_channel_fields=rgb_flds, fin_gpu=fin_gpu,
        )
        stars_dec_np = cp.asnumpy(stars_dec_gpu)
        del stars_pos, sat_prot_2d, stars_dec_gpu
        peak_vram_mb = pool.total_bytes() / (1024.0 * 1024.0)

        # Pass 2: Starless layer (sky_2d stays resident on GPU -> saves 70ms PCIe while peak <= 1.35 GB)
        sl_gpu2 = cp.asarray(sl_np_in)
        protect_gpu2 = cp.asarray(protect_2d_np) if protect_2d_np is not None else None
        sl_dec_gpu, info_sl = deconvolve_spatial_ola_gpu_core(
            cp, kernels, sl_gpu2, lum_fld, cfg_sl,
            is_stars_only=False, protect_mask_gpu=protect_gpu2,
            sky_bg_gpu=sky_2d, sig_sky_gpu=sig_sky,
            per_channel_fields=rgb_flds, fin_gpu=fin_gpu,
        )
        sl_np = cp.asnumpy(sl_dec_gpu)
        del sl_gpu2, sky_2d, protect_gpu2, sl_dec_gpu, fin_gpu, sig_sky
        peak_vram_mb = max(peak_vram_mb, pool.total_bytes() / (1024.0 * 1024.0))

        # Recompose in-place with sparse soft-clip (zero extra 4K host allocations)
        lin_np = sl_np + stars_dec_np
        lin_np += stars_neg_np
        del stars_dec_np, stars_neg_np
        if max_raw_v > 100.0:
            hi_m = (lin_np > np.float32(55000.0)) if has_all_fin else (fin_np[..., None] & (lin_np > np.float32(55000.0)))
            if np.any(hi_m):
                lin_np[hi_m] = np.float32(55000.0) + np.float32(9500.0) * np.tanh(
                    (lin_np[hi_m] - np.float32(55000.0)) / np.float32(9500.0)
                )
        if not has_all_fin:
            lin_np[~fin_np] = np.nan

        ola_tot = float(info_st.get("ola_s", 0.0)) + float(info_sl.get("ola_s", 0.0))
        total_s = float(time.perf_counter() - t0)
        return lin_np, sl_np, {
            "ola_s": round(ola_tot, 4),
            "prep_s": round(max(0.0, total_s - ola_tot), 4),
            "prep_split_s": round(prep_split_s, 4),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "n_tiles": int(info_st.get("n_tiles", 0)),
        }
    finally:
        try:
            cp.fft.config.get_plan_cache().clear()
        except Exception:
            pass
        free_cupy_pools()
