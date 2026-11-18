"""Numba twin of :func:`zephyr.drizzle.drizzle_accumulate` (card 04 §9.1).

Same algorithm as the reference drop-gather — a *device twin* in the proven
``4ed6013`` pattern: fused per-output-point evaluation, no per-(ky, kx)
block temporaries, one write per output slot.  The gather form also makes
the accumulation DETERMINISTIC by construction: every output pixel is owned
by exactly one loop iteration and its contributions are summed in the same
increasing (iy, ix) order the reference's scatter loop visits them, so
``parallel=True`` cannot inject float-order noise between runs.

Contract (doctrine #10, pinned by ``tests/test_zephyr_numba_parity.py``):
    * speedup >= 2x on full 4K bands -- measured, card 04 §9.1;
    * parity max|delta| <= 1e-11 against the NumPy reference
      (``fastmath=False``; measured bit-identical on the tested classes);
    * loud fallback through the backend chain (numba -> numpy), warnings on
      fallback, raise when ``backend="numba"`` lacks the toolchain.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from zephyr.types import ZephyrConfig, ZephyrError

__all__ = ["numba_available", "drizzle_accumulate_fused"]

try:  # pragma: no cover - machine-dependent
    from numba import njit, prange

    NUMBA_OK = True
except Exception:  # noqa: BLE001
    NUMBA_OK = False


def numba_available() -> bool:
    """True when the JIT toolchain imported cleanly (checked by the dispatch)."""
    return NUMBA_OK


if NUMBA_OK:

    @njit(parallel=True, fastmath=False, cache=True)
    def _kernel(img, wht, ncont, a, wm, chan, use_chan,
                s, dx, dy, half, out_y0, out_h, out_w, h_in, w_in):
        # Gather form: output pixel (oy, ox) pulls the input drops that cover
        # it and accumulates them in (iy, ix) order -- the same sequence the
        # reference's (ky, kx) scatter loop visits, so the sum rounds the same
        # way and the twin is order-deterministic even under prange.
        miss_arr = np.zeros(out_h, dtype=np.int64)
        for oy in prange(out_h):
            row_miss = 0
            gy = oy + out_y0
            lo_y = (gy - 0.5) / s - dy
            hi_y = (gy + 0.5) / s - dy
            iy_lo = int(math.ceil(lo_y - half))
            iy_hi = int(math.floor(hi_y + half))
            for ox in range(out_w):
                lo_x = (ox - 0.5) / s - dx
                hi_x = (ox + 0.5) / s - dx
                ix_lo = int(math.ceil(lo_x - half))
                ix_hi = int(math.floor(hi_x + half))
                cnt = 0
                for iy in range(iy_lo, iy_hi + 1):
                    if iy < 0 or iy >= h_in:
                        continue
                    ovy = min(hi_y, iy + half) - max(lo_y, iy - half)
                    if ovy <= 0.0:
                        continue
                    for ix in range(ix_lo, ix_hi + 1):
                        if ix < 0 or ix >= w_in:
                            continue
                        ovx = min(hi_x, ix + half) - max(lo_x, ix - half)
                        if ovx <= 0.0:
                            continue
                        area = ovy * ovx
                        v = a[iy, ix]
                        wv = wm[iy, ix]
                        # good = finite(v) & finite(wv) & wv > 0 (reference)
                        if not (np.isfinite(v) and np.isfinite(wv) and wv > 0.0):
                            row_miss += 1
                            continue
                        aw = area * wv
                        if use_chan:
                            c = chan[iy, ix]
                            img[c, oy, ox] += v * aw
                            wht[c, oy, ox] += aw
                        else:
                            img[0, oy, ox] += v * aw
                            wht[0, oy, ox] += aw
                        cnt += 1
                ncont[oy, ox] += cnt
            miss_arr[oy] = row_miss
        return miss_arr


def drizzle_accumulate_fused(
    img: np.ndarray, wht: np.ndarray, ncont: np.ndarray,
    frame: np.ndarray, weight_map: np.ndarray, params: ZephyrConfig,
    dx: float, dy: float, *, pixfrac: float | None = None,
    frame_weight: float = 1.0, out_y0: int = 0,
) -> dict:
    """Fused twin of :func:`zephyr.drizzle.drizzle_accumulate` (same contract).

    Accumulates one frame into ``img``/``wht``/``ncont`` in place with the
    exact-area square drop (F&H 2002 §2) and the reference's validation.
    """
    from zephyr.geometry import channel_of_matrix

    a = np.ascontiguousarray(frame, dtype=np.float64)
    wm = np.ascontiguousarray(
        np.asarray(weight_map, dtype=np.float64) * float(frame_weight))
    if a.ndim != 2:
        raise ZephyrError(f"drizzle_accumulate needs a 2-D plane, got {a.shape}")
    if wm.shape != a.shape:
        raise ZephyrError(f"weight/frame shape mismatch {wm.shape} vs {a.shape}")
    if not (img.ndim == 3 and wht.ndim == 3 and img.shape == wht.shape):
        raise ZephyrError("accumulator shapes do not match the requested band")
    if ncont.shape != (img.shape[1], img.shape[2]):
        raise ZephyrError("ncont shape does not match the band")
    s = float(params.scale)
    if pixfrac is None and params.pixfrac is None:
        raise ZephyrError(
            "drizzle_accumulate needs an explicit pixfrac (or a config with "
            "one): the adaptive value is computed by zephyr_stack, not here "
            "(audit N1)")
    p = float(params.pixfrac if pixfrac is None else pixfrac)
    if not (0.0 < p <= 1.0):
        raise ZephyrError(f"pixfrac must be in (0, 1], got {p}")
    h_in, w_in = a.shape
    channels = img.shape[0]
    out_h, out_w = img.shape[1], img.shape[2]
    use_chan = params.cfa is not None
    if use_chan:
        chan = np.ascontiguousarray(
            channel_of_matrix(params.cfa, h_in, w_in))
    else:
        chan = np.zeros((h_in, w_in), dtype=np.int32)
    # NOTE: img/wht/ncont are passed AS-IS (never copied): the contract is
    # in-place accumulation, and a contiguity copy here would silently write
    # into the copy (a named wrong-answer trap).
    before = int(ncont.sum())
    miss = int(_kernel(img, wht, ncont, a, wm, chan, use_chan,
                       s, float(dx), float(dy), 0.5 * p, int(out_y0),
                       out_h, out_w, h_in, w_in).sum())
    return {"nhit": int(ncont.sum()) - before, "nmiss": miss}
