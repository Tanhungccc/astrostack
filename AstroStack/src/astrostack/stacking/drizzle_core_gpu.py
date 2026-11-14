"""CUDA scatter backend for drizzle v2 (counts, CFA, exact polygon).

The CPU reference (:mod:`astrostack.stacking.drizzle_core`) and the Numba
gather kernel (:mod:`astrostack.stacking.drizzle_core_numba`) are the
parity anchors.  This module adds a GPU *scatter*: one thread per input
pixel, its ``pixfrac`` drop square transformed by the frame affine and
clipped exactly against every output pixel box it touches, with float64
``atomicAdd`` accumulation per (channel, output pixel).

Contract (identical to the core):

* ``affine`` maps **input pixel centre -> output pixel centre**, with the
  drizzle scale already folded in (see
  :func:`astrostack.stacking.drizzle_core.forward_affine_from_source_map`).
* CFA channel is decided by the **input** pixel parity (the sensor Bayer
  grid), exactly like ``drizzle_core.channel_of(y, x, cfa)`` and the Numba
  kernel.
* ``counts`` divides by ``S^2`` at finalisation (Fruchter & Hook 2002,
  eq. 5); empty pixels stay NaN with weight 0.
* The intersection area is the exact convex-polygon / pixel-box area
  (Sutherland-Hodgman clipping, shoelace), *not* an axis-aligned
  approximation — rotation must conserve flux (T4 gate).

Atomic addition order is not deterministic across runs; parity is gated at
``rtol=1e-6`` against the pure core (``tests/test_drizzle_gpu_parity.py``)
and any larger difference is a bug.  A failed compile/launch raises
``StackError`` here; the caller decides whether to degrade loudly.
"""

from __future__ import annotations

import numpy as np

from astrostack.errors import StackError
from astrostack.stacking.drizzle_core import (
    DrizzleParams,
    DrizzleStackResult,
)

__all__ = ["drizzle_stack_gpu", "gpu_drizzle_available"]

_CFA_CODE = {None: 0, "RGGB": 1, "GRBG": 2, "BGGR": 3, "GBRG": 4}

_SCATTER_KERNEL = r"""
__device__ __forceinline__ int clip_half(
    double* px, double* py, int n, int axis, double bound, int keep_ge,
    double* qx, double* qy)
{
    int m = 0;
    for (int i = 0; i < n; ++i) {
        int j = (i + 1) % n;
        int ai = (axis == 0)
            ? (keep_ge ? (px[i] >= bound) : (px[i] <= bound))
            : (keep_ge ? (py[i] >= bound) : (py[i] <= bound));
        int aj = (axis == 0)
            ? (keep_ge ? (px[j] >= bound) : (px[j] <= bound))
            : (keep_ge ? (py[j] >= bound) : (py[j] <= bound));
        if (ai) {
            qx[m] = px[i];
            qy[m] = py[i];
            ++m;
        }
        if (ai != aj) {
            if (axis == 0) {
                double den = px[j] - px[i];
                if (den != 0.0) {
                    double t = (bound - px[i]) / den;
                    qx[m] = bound;
                    qy[m] = py[i] + t * (py[j] - py[i]);
                    ++m;
                }
            } else {
                double den = py[j] - py[i];
                if (den != 0.0) {
                    double t = (bound - py[i]) / den;
                    qy[m] = bound;
                    qx[m] = px[i] + t * (px[j] - px[i]);
                    ++m;
                }
            }
        }
    }
    return m;
}

__device__ __forceinline__ double clip_area(
    const double* cx, const double* cy,
    double x0, double y0, double x1, double y1)
{
    double px[12], py[12], qx[12], qy[12];
    for (int i = 0; i < 4; ++i) { px[i] = cx[i]; py[i] = cy[i]; }
    int n = 4;
    n = clip_half(px, py, n, 0, x0, 1, qx, qy);
    n = clip_half(qx, qy, n, 0, x1, 0, px, py);
    n = clip_half(px, py, n, 1, y0, 1, qx, qy);
    n = clip_half(qx, qy, n, 1, y1, 0, px, py);
    if (n < 3) { return 0.0; }
    double area = 0.0;
    for (int i = 0; i < n; ++i) {
        int j = (i + 1) % n;
        area += px[i] * py[j] - px[j] * py[i];
    }
    return fabs(0.5 * area);
}

__device__ __forceinline__ int channel_of(int y, int x, int cfa_code)
{
    if (cfa_code == 0) { return 0; }
    int yy = y & 1;
    int xx = x & 1;
    if (cfa_code == 1) {          // RGGB
        if (yy == 0) { return (xx == 0) ? 0 : 1; }
        return (xx == 0) ? 1 : 2;
    }
    if (cfa_code == 2) {          // GRBG
        if (yy == 0) { return (xx == 0) ? 1 : 0; }
        return (xx == 0) ? 2 : 1;
    }
    if (cfa_code == 3) {          // BGGR
        if (yy == 0) { return (xx == 0) ? 2 : 1; }
        return (xx == 0) ? 1 : 0;
    }
    if (yy == 0) { return (xx == 0) ? 1 : 2; }   // GBRG
    return (xx == 0) ? 0 : 1;
}

extern "C" __global__ void drizzle_scatter_v2(
    const float* __restrict__ frame, int H, int W,
    const double* __restrict__ mat, int homog,
    double half, double frame_weight,
    int y0, int out_h, int out_w, int channels, int cfa_code,
    double* __restrict__ img, double* __restrict__ wht,
    int* __restrict__ ncont)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = H * W;
    if (idx >= total) { return; }
    float fval = frame[idx];
    if (!isfinite(fval)) { return; }
    int x = idx % W;
    int y = idx / W;

    double cx[4], cy[4];
    cx[0] = (double)x - half; cy[0] = (double)y - half;
    cx[1] = (double)x + half; cy[1] = (double)y - half;
    cx[2] = (double)x + half; cy[2] = (double)y + half;
    cx[3] = (double)x - half; cy[3] = (double)y + half;
    double minx = 1e300, maxx = -1e300, miny = 1e300, maxy = -1e300;
    for (int i = 0; i < 4; ++i) {
        double hx = cx[i];
        double hy = cy[i];
        double ox = mat[0] * hx + mat[1] * hy + mat[2];
        double oy = mat[3] * hx + mat[4] * hy + mat[5];
        if (homog) {
            double w = mat[6] * hx + mat[7] * hy + mat[8];
            if (!(w > 0.0) || !isfinite(w)) { return; }
            ox /= w;
            oy /= w;
        }
        cx[i] = ox;
        cy[i] = oy;
        minx = fmin(minx, ox); maxx = fmax(maxx, ox);
        miny = fmin(miny, oy); maxy = fmax(maxy, oy);
    }
    int x0 = max(0, (int)floor(minx - 0.5));
    int x1 = min(out_w - 1, (int)ceil(maxx + 0.5));
    int gy0 = max(y0, (int)floor(miny - 0.5));
    int gy1 = min(y0 + out_h - 1, (int)ceil(maxy + 0.5));
    if (x0 > x1 || gy0 > gy1) { return; }

    int c = channel_of(y, x, cfa_code);
    if (c >= channels) { return; }
    double value = (double)fval;
    double plane = (double)out_h * (double)out_w;
    for (int oy = gy0; oy <= gy1; ++oy) {
        int ly = oy - y0;
        if (ly < 0 || ly >= out_h) { continue; }
        for (int ox = x0; ox <= x1; ++ox) {
            double area = clip_area(
                cx, cy,
                (double)ox - 0.5, (double)oy - 0.5,
                (double)ox + 0.5, (double)oy + 0.5);
            if (area <= 0.0) { continue; }
            double factor = area * frame_weight;
            long long base = (long long)c * (long long)plane
                           + (long long)ly * (long long)out_w + ox;
            atomicAdd(&img[base], value * factor);
            atomicAdd(&wht[base], factor);
            atomicAdd(&ncont[(long long)ly * out_w + ox], 1);
        }
    }
}
"""


def gpu_drizzle_available() -> bool:
    """True when CuPy and at least one CUDA device are usable."""
    try:
        from astrostack.gpu import gpu_available

        return bool(gpu_available())
    except Exception:
        return False


class GpuBand:
    """Device accumulator for one output row band (v2 counts/CFA)."""

    def __init__(self, y0: int, height: int, width: int, channels: int) -> None:
        from astrostack.gpu import get_cupy

        self.cp = get_cupy()
        self.y0 = int(y0)
        self.height = int(height)
        self.width = int(width)
        self.channels = int(channels)
        self.img = self.cp.zeros((channels, height, width), dtype=self.cp.float64)
        self.wht = self.cp.zeros_like(self.img)
        self.ncont = self.cp.zeros((height, width), dtype=self.cp.int32)

    def add_frame(
        self,
        data: np.ndarray,
        affine: np.ndarray,
        params: DrizzleParams,
        frame_weight: float = 1.0,
    ) -> int:
        """Scatter one 2-D raw frame into this band; returns contributions."""
        if params.kernel != "square":
            raise StackError("GPU drizzle supports the square kernel only")
        arr = np.ascontiguousarray(np.asarray(data, dtype=np.float32))
        if arr.ndim != 2:
            raise StackError(f"expected a 2-D raw frame, got {arr.shape}")
        height, width = arr.shape
        mat = np.asarray(affine, dtype=np.float64)
        if params.model == "homography":
            if mat.shape != (3, 3):
                raise StackError(f"homography must be 3x3, got {mat.shape}")
            homog = 1
            corners = np.array(
                [
                    [0.0, 0.0, 1.0],
                    [width - 1.0, 0.0, 1.0],
                    [0.0, height - 1.0, 1.0],
                    [width - 1.0, height - 1.0, 1.0],
                ]
            )
            w_forward = corners @ mat[2]
            if not np.all(np.isfinite(w_forward)) or np.any(w_forward <= 0.0):
                raise StackError(
                    "homography maps an image corner to w <= 0; refusing to "
                    "drizzle an invalid projective transform."
                )
            try:
                inverse = np.linalg.inv(mat)
            except np.linalg.LinAlgError as exc:
                raise StackError("homography matrix is singular") from exc
            out_corners = np.array(
                [
                    [0.0, float(self.y0), 1.0],
                    [float(self.width - 1), float(self.y0), 1.0],
                    [0.0, float(self.y0 + self.height - 1), 1.0],
                    [
                        float(self.width - 1),
                        float(self.y0 + self.height - 1),
                        1.0,
                    ],
                ]
            )
            w_inverse = out_corners @ inverse[2]
            if not np.all(np.isfinite(w_inverse)) or np.any(w_inverse <= 0.0):
                raise StackError(
                    "inverse homography maps an output corner to w <= 0; "
                    "refusing to drizzle an invalid projective transform."
                )
        else:
            if mat.shape != (2, 3):
                raise StackError(f"affine must be 2x3, got {mat.shape}")
            homog = 0
        kernel = _kernel(self.cp)
        device_frame = self.cp.asarray(arr)
        device_mat = self.cp.asarray(mat.reshape(-1))
        before = int(self.ncont.sum())
        try:
            block = 256
            grid = (int(height * width) + block - 1) // block
            kernel(
                (grid,),
                (block,),
                (
                    device_frame, height, width, device_mat, homog,
                    0.5 * float(params.pixfrac), float(frame_weight),
                    self.y0, self.height, self.width, self.channels,
                    _CFA_CODE[params.cfa],
                    self.img, self.wht, self.ncont,
                ),
            )
        finally:
            del device_frame, device_mat
        return int(self.ncont.sum()) - before

    def finalize(self, params: DrizzleParams):
        """Download and normalise: (image float32, weight float32, ncont)."""
        img_host = self.cp.asnumpy(self.img)
        wht_host = self.cp.asnumpy(self.wht)
        ncont_host = self.cp.asnumpy(self.ncont).astype(np.int64)
        mask = wht_host > 0.0
        image = np.full(img_host.shape, np.nan, dtype=np.float64)
        image[mask] = img_host[mask] / wht_host[mask]
        if params.units == "counts":
            image[mask] /= params.scale * params.scale
        weight = np.where(mask, wht_host, 0.0).astype(np.float32)
        ncont = np.minimum(ncont_host, np.iinfo(np.uint16).max).astype(np.uint16)
        return image.astype(np.float32), weight, ncont, int(ncont_host.sum())

    def release(self) -> None:
        del self.img, self.wht, self.ncont


def _kernel(cp):
    kernel = getattr(_kernel, "_kernel", None)
    if kernel is not None:
        return kernel
    try:
        from astrostack.gpu import _patch_nvrtc_cxx17

        _patch_nvrtc_cxx17(cp)
        compiled = cp.RawKernel(_SCATTER_KERNEL, "drizzle_scatter_v2")
        _kernel._kernel = compiled
        return compiled
    except Exception as exc:  # pragma: no cover - environment dependent
        raise StackError(
            "Could not compile the CUDA drizzle v2 scatter kernel "
            f"({type(exc).__name__}: {exc}); run with the Numba backend."
        ) from exc


# CAP-EXCEED(function>80): the GPU driver owns the per-frame upload, kernel
# launch, device buffers and host finalisation; splitting would duplicate the
# device lifetime contract (one frame resident at a time) that the parity
# test pins.
def drizzle_stack_gpu(
    frames,
    affines,
    params: DrizzleParams,
    output_shape: tuple[int, int],
    *,
    weights=None,
    frame_weights=None,
) -> DrizzleStackResult:
    """GPU twin of :func:`drizzle_core_numba.drizzle_stack_numba`.

    ``weights`` (per-pixel weight maps) is not implemented on the GPU yet:
    passing it raises rather than silently dropping the weights.  Per-frame
    scalar ``frame_weights`` are supported.
    """
    if params.kernel != "square":
        raise StackError("GPU drizzle supports the square kernel only")
    if weights is not None:
        raise StackError(
            "GPU drizzle v2 does not implement per-pixel weight maps; "
            "use the Numba backend or pass frame_weights."
        )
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
    cfa_code = _CFA_CODE[params.cfa]

    try:
        from astrostack.gpu import get_cupy

        cp = get_cupy()
    except Exception as exc:
        raise StackError(
            f"CUDA drizzle v2 requested but CuPy is unavailable: {exc}"
        ) from exc

    band = GpuBand(0, out_h, out_w, channels)
    try:
        for index, (frame, affine) in enumerate(zip(frames, affines)):
            frame_weight = (
                1.0 if frame_weights is None else float(frame_weights[index])
            )
            band.add_frame(frame, affine, params, frame_weight)
    except StackError:
        band.release()
        raise
    except Exception as exc:  # pragma: no cover - device dependent
        band.release()
        raise StackError(
            f"CUDA drizzle v2 scatter failed ({type(exc).__name__}: {exc})"
        ) from exc

    image, weight, ncont, nhit = band.finalize(params)
    band.release()
    stats = {
        "n_frames": len(frames),
        "output_shape": (out_h, out_w),
        "channels": channels,
        "scale": params.scale,
        "pixfrac": params.pixfrac,
        "units": params.units,
        "kernel": params.kernel,
        "cfa": params.cfa,
        "nhit": nhit,
        "nmiss": len(frames) * out_h * out_w - nhit,
        "backend": "cuda-scatter",
    }
    return DrizzleStackResult(
        image.astype(np.float32), weight, ncont, stats
    )
