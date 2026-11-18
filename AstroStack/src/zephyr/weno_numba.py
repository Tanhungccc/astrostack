"""Numba twin of the FV-WENO6-SYM resample kernel (card 04 §9, doctrine #10).

Same algorithm as :mod:`zephyr.weno` — a *device twin*, not a second
implementation: every formula below mirrors the reference term by term and
the contract is enforced by ``tests/test_zephyr_numba_parity.py``
(max |delta| <= 1e-11 against the pure-NumPy reference, golden vectors
included).  The reference path stays: it is the parity anchor and the
fallback.

Why this exists: cProfile put 93 % of a stack's wall time in the warp, and
the cost per megapixel is 4x worse at 4K than at 512^2 (13.4 vs 3.4 s/MP) —
the NumPy block form streams dozens of full-block temporaries through L3.
The fused kernel evaluates the whole 8-tap stencil per point in registers
and touches the plane once per axis, so the cost per megapixel is flat.

Gate (doctrine #10, measured before "auto" prefers this path):
    * speedup >= 2x on 4K full frames -- measured, card 04 §9;
    * parity <= 1e-11 against the reference -- pinned by tests;
    * ``fastmath=False`` (IEEE 754 order preserved; no reassociation);
    * loud fallback: ``backend="auto"`` falls back to the reference with a
      warning, ``backend="numba"`` raises -- never a silent switch.
"""

from __future__ import annotations

import warnings

import numpy as np

from zephyr.types import WarpConfig, ZephyrError

__all__ = ["numba_available", "resample_axis_fused"]

try:  # pragma: no cover - availability is machine-dependent
    from numba import njit, prange

    NUMBA_OK = True
except Exception:  # noqa: BLE001 - any import failure means "not available"
    NUMBA_OK = False

    def njit(*_a, **_k):  # type: ignore[misc]
        raise RuntimeError("numba is not available")

    def prange(*_a, **_k):  # type: ignore[misc]
        raise RuntimeError("numba is not available")


def numba_available() -> bool:
    """True when the JIT toolchain imported cleanly (checked by the dispatch)."""
    return NUMBA_OK


# The seven constants below are the measured noise equalizers and the
# WENO-CU6 balance point (weno.BETA_NOISE_EXPECTATION / c_z), mirrored here
# as literals because numba typed code cannot read module tuples cheaply --
# parity tests pin that they match the reference's sources.
_BETA_K = (12.0 / 33.0, 12.0 / 13.0, 12.0 / 7.0, 12.0 / 28.0)


if NUMBA_OK:

    @njit(parallel=True, fastmath=False, cache=True)
    def _kernel(out, arr, base, w, axis, eps, c_z, c_sigma, linear, sigma):
        H, W = arr.shape
        if axis == 1:
            for i in prange(H):
                for j in range(W):
                    b = int(base[i, j])
                    t = w[i, j]
                    e = eps if sigma is None else eps + c_sigma * sigma[i, j] * sigma[i, j]
                    # 8 taps f[b-3..b+4] with edge clamp (reference _taps)
                    f0 = arr[i, min(max(b - 3, 0), W - 1)]
                    f1 = arr[i, min(max(b - 2, 0), W - 1)]
                    f2 = arr[i, min(max(b - 1, 0), W - 1)]
                    f3 = arr[i, min(max(b, 0), W - 1)]
                    f4 = arr[i, min(max(b + 1, 0), W - 1)]
                    f5 = arr[i, min(max(b + 2, 0), W - 1)]
                    f6 = arr[i, min(max(b + 3, 0), W - 1)]
                    f7 = arr[i, min(max(b + 4, 0), W - 1)]
                    phi_l = _flux_interface(f0, f1, f2, f3, f4, f5, f6, t, e, c_z, linear)
                    phi_r = _flux_interface(f1, f2, f3, f4, f5, f6, f7, t, e, c_z, linear)
                    out[i, j] = f3 - phi_l + phi_r
        else:
            for j in prange(W):
                for i in range(H):
                    b = int(base[i, j])
                    t = w[i, j]
                    e = eps if sigma is None else eps + c_sigma * sigma[i, j] * sigma[i, j]
                    f0 = arr[min(max(b - 3, 0), H - 1), j]
                    f1 = arr[min(max(b - 2, 0), H - 1), j]
                    f2 = arr[min(max(b - 1, 0), H - 1), j]
                    f3 = arr[min(max(b, 0), H - 1), j]
                    f4 = arr[min(max(b + 1, 0), H - 1), j]
                    f5 = arr[min(max(b + 2, 0), H - 1), j]
                    f6 = arr[min(max(b + 3, 0), H - 1), j]
                    f7 = arr[min(max(b + 4, 0), H - 1), j]
                    phi_l = _flux_interface(f0, f1, f2, f3, f4, f5, f6, t, e, c_z, linear)
                    phi_r = _flux_interface(f1, f2, f3, f4, f5, f6, f7, t, e, c_z, linear)
                    out[i, j] = f3 - phi_l + phi_r

    @njit(fastmath=False, cache=True, inline="always")
    def _flux_interface(f0, f1, f2, f3, f4, f5, f6, t, eps, c_z, linear):
        # Pinned endpoints (reference flux_interface): Phi(0) = 0, Phi(1) = f3
        if t == 0.0:
            return 0.0
        if t >= 1.0:
            return f3
        fwd = _flux_unsym(f0, f1, f2, f3, f4, f5, f6, t, eps, c_z, linear)
        back = _flux_unsym(f6, f5, f4, f3, f2, f1, f0, 1.0 - t, eps, c_z, linear)
        return 0.5 * (fwd + (f3 - back))

    @njit(fastmath=False, cache=True, inline="always")
    def _flux_unsym(fm3, fm2, fm1, f0, fp1, fp2, fp3, t, eps, c_z, linear):
        # fp3 is unused: the window is 6 cells; kept for call symmetry.
        t2 = 0.5 * t * t
        t3 = t * t * t / 3.0
        # phi_m: ((t*lin + t2*quad) + t3*cub) / 6 — same tree as the reference
        lin0 = 2.0 * fm3 - 7.0 * fm2 + 11.0 * fm1
        quad0 = 6.0 * fm3 - 18.0 * fm2 + 12.0 * fm1
        cub0 = 3.0 * fm3 - 6.0 * fm2 + 3.0 * fm1
        phi0 = ((t * lin0 + t2 * quad0) + t3 * cub0) / 6.0
        lin1 = -fm2 + 5.0 * fm1 + 2.0 * f0
        quad1 = -6.0 * fm1 + 6.0 * f0
        cub1 = 3.0 * fm2 - 6.0 * fm1 + 3.0 * f0
        phi1 = ((t * lin1 + t2 * quad1) + t3 * cub1) / 6.0
        lin2 = 2.0 * fm1 + 5.0 * f0 - fp1
        quad2 = -6.0 * fm1 + 6.0 * f0
        cub2 = 3.0 * fm1 - 6.0 * f0 + 3.0 * fp1
        phi2 = ((t * lin2 + t2 * quad2) + t3 * cub2) / 6.0
        lin3 = 11.0 * f0 - 7.0 * fp1 + 2.0 * fp2
        quad3 = -12.0 * f0 + 18.0 * fp1 - 6.0 * fp2
        cub3 = 3.0 * f0 - 6.0 * fp1 + 3.0 * fp2
        phi3 = ((t * lin3 + t2 * quad3) + t3 * cub3) / 6.0

        # beta_m = a1*a1 + 2*a1*a2 + (16/3)*a2*a2, then noise equalized
        jump = f0 - fm1
        a1 = fm3 - 3.0 * fm2 + 2.0 * fm1
        a2 = 0.5 * (fm3 - 2.0 * fm2 + fm1)
        b0 = ((a1 * a1 + (2.0 * a1) * a2) + ((16.0 / 3.0) * a2) * a2) + jump * jump
        a1 = f0 - fm1
        a2 = 0.5 * (fm2 - 2.0 * fm1 + f0)
        b1 = (a1 * a1 + (2.0 * a1) * a2) + ((16.0 / 3.0) * a2) * a2
        a1 = f0 - fm1
        a2 = 0.5 * (fm1 - 2.0 * f0 + fp1)
        b2 = (a1 * a1 + (2.0 * a1) * a2) + ((16.0 / 3.0) * a2) * a2
        a1 = 3.0 * f0 - 2.0 * fp1 - fp2
        a2 = 0.5 * (f0 - 2.0 * fp1 + fp2)
        b3 = (a1 * a1 + (2.0 * a1) * a2) + ((16.0 / 3.0) * a2) * a2
        b0 = b0 * _BETA_K[0]
        b1 = b1 * _BETA_K[1]
        b2 = b2 * _BETA_K[2]
        b3 = b3 * _BETA_K[3]

        d5 = fm3 - 5.0 * fm2 + 10.0 * fm1 - 10.0 * f0 + 5.0 * fp1 - fp2
        tau6 = (d5 * d5) / 36.0

        # ideal degree-5 weights
        d0 = (1.0 - t) * (2.0 - t) * (3.0 - t) / 120.0
        d1 = (2.0 - t) * (3.0 - t) * (3.0 + t) / 40.0
        d2 = (3.0 - t) * (2.0 + t) * (3.0 + t) / 40.0
        d3 = (1.0 + t) * (2.0 + t) * (3.0 + t) / 120.0

        if linear:
            num = d0 * phi0 + d1 * phi1
            num = num + d2 * phi2
            num = num + d3 * phi3
            den = d0 + d1
            den = den + d2
            den = den + d3
            return num / den

        ratio = tau6 / (b0 + eps)
        alpha = d0 * (c_z + ratio * ratio * ratio * ratio)
        num = alpha * phi0
        den = alpha
        ratio = tau6 / (b1 + eps)
        alpha = d1 * (c_z + ratio * ratio * ratio * ratio)
        num = num + alpha * phi1
        den = den + alpha
        ratio = tau6 / (b2 + eps)
        alpha = d2 * (c_z + ratio * ratio * ratio * ratio)
        num = num + alpha * phi2
        den = den + alpha
        ratio = tau6 / (b3 + eps)
        alpha = d3 * (c_z + ratio * ratio * ratio * ratio)
        num = num + alpha * phi3
        den = den + alpha
        return num / den


def resample_axis_fused(
    arr: np.ndarray, centres: np.ndarray, cfg: WarpConfig, axis: int,
    sigma=None,
) -> np.ndarray:
    r"""Fused twin of :func:`zephyr.weno.resample_axis` (same contract).

    ``out_b = f_b - Phi(I_b, w) + Phi(I_{b+1}, w)`` evaluated per point with
    the whole 8-tap stencil kept in registers.  Parity contract: max
    |delta| <= 1e-11 against the reference (tests pin it on random data,
    sigma fields, border clipping and the golden vectors).
    """
    if not NUMBA_OK:
        raise ZephyrError("numba is not available (backend='numba')")
    a = np.ascontiguousarray(arr, dtype=np.float64)
    if a.ndim != 2:
        raise ZephyrError(f"resample_axis_fused expects 2-D, got {a.ndim}-D")
    if axis not in (0, 1):
        raise ZephyrError("axis must be 0 or 1")
    from zephyr.weno import split_centre

    c = np.ascontiguousarray(
        np.broadcast_to(np.asarray(centres, dtype=np.float64), a.shape))
    base, w = split_centre(c)
    base = np.ascontiguousarray(base)
    w = np.ascontiguousarray(w)
    if not np.all(np.isfinite(w)) or np.any(w < 0.0) or np.any(w > 1.0):
        raise ZephyrError("resample_axis_fused: w must lie in [0, 1]")
    sig = None
    if sigma is not None:
        sig = np.ascontiguousarray(
            np.broadcast_to(np.asarray(sigma, dtype=np.float64), a.shape))
    out = np.empty(a.shape, dtype=np.float64)
    _kernel(out, a, base, w, axis, float(cfg.eps0), float(cfg.c_z),
            float(cfg.c_sigma), cfg.weights == "linear", sig)
    return out
