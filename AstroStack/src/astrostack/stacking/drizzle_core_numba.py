"""Numba gather kernel for drizzle v2 (deterministic, no atomics).

The CPU reference in :mod:`astrostack.stacking.drizzle_core` loops input
pixels and accumulates into every output pixel the drop touches.  That is
simple but slow.  This kernel inverts the loop: each output pixel walks the
small input-pixel neighbourhood whose drops can overlap it.  Output pixels
are independent, so ``prange`` over output rows is race-free and the result
is bit-deterministic for a fixed frame order.

The kernel is only a *fast path*: parity against the reference is the gate
(``tests/test_drizzle_numba_parity.py``); a mismatch is a bug, not a
tolerance.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange
    _NUMBA = True
except Exception:  # pragma: no cover - optional at import time
    _NUMBA = False
    prange = range

    def njit(*args, **kwargs):
        def deco(func):
            return func
        return deco

from astrostack.errors import StackError
from astrostack.stacking.drizzle_core import (
    DrizzleParams,
    DrizzleStackResult,
    drizzle_finalize,
    new_band,
)

__all__ = ["drizzle_stack_numba", "numba_available"]


def numba_available() -> bool:
    return _NUMBA


@njit(cache=True, fastmath=False)
def _clip_half(px, py, n, axis, bound, keep_ge, qx, qy):
    m = 0
    for i in range(n):
        j = (i + 1) % n
        if axis == 0:
            ai = px[i] >= bound if keep_ge else px[i] <= bound
            aj = px[j] >= bound if keep_ge else px[j] <= bound
        else:
            ai = py[i] >= bound if keep_ge else py[i] <= bound
            aj = py[j] >= bound if keep_ge else py[j] <= bound
        if ai:
            qx[m] = px[i]
            qy[m] = py[i]
            m += 1
        if ai != aj:
            if axis == 0:
                den = px[j] - px[i]
                if den != 0.0:
                    t = (bound - px[i]) / den
                    qx[m] = bound
                    qy[m] = py[i] + t * (py[j] - py[i])
                    m += 1
            else:
                den = py[j] - py[i]
                if den != 0.0:
                    t = (bound - py[i]) / den
                    qy[m] = bound
                    qx[m] = px[i] + t * (px[j] - px[i])
                    m += 1
    return m


@njit(cache=True, fastmath=False)
def _clip_area(cx, cy, x0, y0, x1, y1, px, py, qx, qy):
    for i in range(4):
        px[i] = cx[i]
        py[i] = cy[i]
    n = 4
    n = _clip_half(px, py, n, 0, x0, True, qx, qy)
    n = _clip_half(qx, qy, n, 0, x1, False, px, py)
    n = _clip_half(px, py, n, 1, y0, True, qx, qy)
    n = _clip_half(qx, qy, n, 1, y1, False, px, py)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += px[i] * py[j] - px[j] * py[i]
    area *= 0.5
    return area if area >= 0.0 else -area


@njit(cache=True, fastmath=False)
def _channel_of(y, x, cfa_code):
    if cfa_code == 0:
        return 0
    yy = y & 1
    xx = x & 1
    if cfa_code == 1:      # RGGB
        if yy == 0:
            return 0 if xx == 0 else 1
        return 1 if xx == 0 else 2
    if cfa_code == 2:      # GRBG
        if yy == 0:
            return 1 if xx == 0 else 0
        return 2 if xx == 0 else 1
    if cfa_code == 3:      # BGGR
        if yy == 0:
            return 2 if xx == 0 else 1
        return 1 if xx == 0 else 0
    # GBRG
    if yy == 0:
        return 1 if xx == 0 else 2
    return 0 if xx == 0 else 1


@njit(parallel=True, cache=True, fastmath=False)
def _accumulate_kernel(
    img, wht, ncont, data, weight, mat, inv, y0, height, width,
    channels, frame_weight, pixfrac, cfa_code,
):
    h = data.shape[0]
    w = data.shape[1]
    half = 0.5 * pixfrac
    for ly in prange(height):
        oy = y0 + ly
        ux = np.empty(4, dtype=np.float64)
        uy = np.empty(4, dtype=np.float64)
        cx4 = np.empty(4, dtype=np.float64)
        cy4 = np.empty(4, dtype=np.float64)
        mx = np.empty(4, dtype=np.float64)
        my = np.empty(4, dtype=np.float64)
        px = np.empty(16, dtype=np.float64)
        py = np.empty(16, dtype=np.float64)
        qx = np.empty(16, dtype=np.float64)
        qy = np.empty(16, dtype=np.float64)
        for ox in range(width):
            # Inverse-map the output pixel square to an input bbox.  The
            # third row is [0,0,1] for affine, so the divide is by exactly
            # 1.0 and the affine path stays bit-identical.
            k = 0
            for cy in (oy - 0.5, oy + 0.5):
                for cx in (ox - 0.5, ox + 0.5):
                    wi = inv[2, 0] * cx + inv[2, 1] * cy + inv[2, 2]
                    ux[k] = (
                        inv[0, 0] * cx + inv[0, 1] * cy + inv[0, 2]
                    ) / wi
                    uy[k] = (
                        inv[1, 0] * cx + inv[1, 1] * cy + inv[1, 2]
                    ) / wi
                    k += 1
            ix0 = int(np.floor(ux.min())) - 1
            ix1 = int(np.ceil(ux.max())) + 1
            iy0 = int(np.floor(uy.min())) - 1
            iy1 = int(np.ceil(uy.max())) + 1
            if ix0 < 0:
                ix0 = 0
            if iy0 < 0:
                iy0 = 0
            if ix1 >= w:
                ix1 = w - 1
            if iy1 >= h:
                iy1 = h - 1
            for iy in range(iy0, iy1 + 1):
                for ix in range(ix0, ix1 + 1):
                    val = data[iy, ix]
                    wt = weight[iy, ix] * frame_weight
                    if not np.isfinite(val) or not np.isfinite(wt) or wt <= 0.0:
                        continue
                    cx4[0] = ix - half
                    cy4[0] = iy - half
                    cx4[1] = ix + half
                    cy4[1] = iy - half
                    cx4[2] = ix + half
                    cy4[2] = iy + half
                    cx4[3] = ix - half
                    cy4[3] = iy + half
                    for v in range(4):
                        hx = cx4[v]
                        hy = cy4[v]
                        wf = mat[2, 0] * hx + mat[2, 1] * hy + mat[2, 2]
                        mx[v] = (
                            mat[0, 0] * hx + mat[0, 1] * hy + mat[0, 2]
                        ) / wf
                        my[v] = (
                            mat[1, 0] * hx + mat[1, 1] * hy + mat[1, 2]
                        ) / wf
                    area = _clip_area(mx, my, ox - 0.5, oy - 0.5, ox + 0.5, oy + 0.5, px, py, qx, qy)
                    if area <= 0.0:
                        continue
                    c = _channel_of(iy, ix, cfa_code)
                    if c >= channels:
                        continue
                    img[c, ly, ox] += val * area * wt
                    wht[c, ly, ox] += area * wt
                    if ncont[ly, ox] < 65535:
                        ncont[ly, ox] += 1


_CFA_CODE = {None: 0, "RGGB": 1, "GRBG": 2, "BGGR": 3, "GBRG": 4}


def drizzle_accumulate_numba(
    band, data, weight, affine, params: DrizzleParams, frame_weight: float = 1.0
) -> dict:
    """Accumulate one raw frame into an existing band (fast path).

    ``affine`` maps input centres to GLOBAL output centres; ``band.y0``
    is handled by the kernel.  Same contract as the reference
    ``drizzle_core.drizzle_accumulate``.
    """
    if not _NUMBA:
        raise StackError("numba is not installed")
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise StackError(f"expected a 2-D raw frame, got {arr.shape}")
    wt = (
        np.ones(arr.shape, dtype=np.float64)
        if weight is None
        else np.asarray(weight, dtype=np.float64)
    )
    if wt.shape != arr.shape:
        raise StackError(f"weight shape {wt.shape} != data {arr.shape}")
    mat = np.asarray(affine, dtype=np.float64)
    homog = 0
    inv = np.zeros((3, 3), dtype=np.float64)
    if params.model == "homography":
        if mat.shape != (3, 3):
            raise StackError(f"homography must be 3x3, got {mat.shape}")
        try:
            inv[:, :] = np.linalg.inv(mat)
        except np.linalg.LinAlgError as exc:
            raise StackError("homography matrix is singular") from exc
        homog = 1
        corners = np.array(
            [
                [0.0, 0.0, 1.0],
                [arr.shape[1] - 1.0, 0.0, 1.0],
                [0.0, arr.shape[0] - 1.0, 1.0],
                [arr.shape[1] - 1.0, arr.shape[0] - 1.0, 1.0],
            ]
        )
        w_forward = corners @ mat[2]
        if not np.all(np.isfinite(w_forward)) or np.any(w_forward <= 0.0):
            raise StackError(
                "homography maps an image corner to w <= 0; refusing to "
                "drizzle an invalid projective transform."
            )
        # The inverse w is affine in (x, y): positive at the four corners of
        # the output rectangle implies positive everywhere inside it.
        out_corners = np.array(
            [
                [0.0, float(band.y0), 1.0],
                [float(band.width - 1), float(band.y0), 1.0],
                [0.0, float(band.y0 + band.height - 1), 1.0],
                [float(band.width - 1), float(band.y0 + band.height - 1), 1.0],
            ]
        )
        w_inverse = out_corners @ inv[2]
        if not np.all(np.isfinite(w_inverse)) or np.any(w_inverse <= 0.0):
            raise StackError(
                "inverse homography maps an output corner to w <= 0; "
                "refusing to drizzle an invalid projective transform."
            )
    else:
        if mat.shape != (2, 3):
            raise StackError(f"affine must be 2x3, got {mat.shape}")
        lin = np.linalg.inv(mat[:, :2])
        inv[:2, :2] = lin
        inv[:2, 2] = -lin @ mat[:, 2]
        inv[2, 2] = 1.0
        mat3 = np.eye(3, dtype=np.float64)
        mat3[:2] = mat
    if params.model == "homography":
        mat3 = mat
    before = int(band.ncont.sum())
    _accumulate_kernel(
        band.img, band.wht, band.ncont, arr, wt, mat3, inv, band.y0,
        band.height, band.width, band.channels, float(frame_weight),
        params.pixfrac, _CFA_CODE[params.cfa],
    )
    after = int(band.ncont.sum())
    return {"nhit": after - before, "nmiss": 0}


def drizzle_stack_numba(
    frames,
    affines,
    params: DrizzleParams,
    output_shape: tuple[int, int],
    *,
    weights=None,
    frame_weights=None,
) -> DrizzleStackResult:
    """Fast-path driver with the same contract as ``drizzle_stack``."""
    if not _NUMBA:
        raise StackError("numba is not installed; use drizzle_core.drizzle_stack")
    frames = list(frames)
    affines = list(affines)
    if len(frames) != len(affines):
        raise StackError(
            f"frames/affines length mismatch: {len(frames)} vs {len(affines)}"
        )
    out_h, out_w = int(output_shape[0]), int(output_shape[1])
    channels = 3 if params.cfa else 1
    band = new_band(0, out_h, out_w, channels)
    cfa_code = _CFA_CODE[params.cfa]
    n_hit = n_miss = 0
    for index, (frame, affine) in enumerate(zip(frames, affines)):
        fw = 1.0 if frame_weights is None else float(frame_weights[index])
        wt = None if weights is None else weights[index]
        report = drizzle_accumulate_numba(band, frame, wt, affine, params, fw)
        n_hit += int(report["nhit"])
    n_miss = len(frames) * out_h * out_w - n_hit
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
        "backend": "numba-gather",
    }
    return DrizzleStackResult(image, weight, ncont, stats)
