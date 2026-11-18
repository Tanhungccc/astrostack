"""Numba twin of :func:`zephyr.blot.blot_gate` (card 04 §9.2, lever 1).

Same algorithm as the reference — a *device twin* in the proven ``465b4de``
pattern: one fused per-pixel pass replaces the reference's ~12 full-frame
temporaries (``np.gradient`` planes, ``hypot``, ``var``, ``k1/k2``, ``rel``,
``resid``, three masks, ``clamped``) with three output writes (``out``,
``weights``, ``tol``).  ``tol`` must still be materialised: the tally reports
its median, and a median is an order statistic — it cannot be streamed.

The kernel mirrors the reference term by term, including the awkward parts:
* ``np.gradient`` edge rules (first-order one-sided at borders, central
  ``0.5*(f[i+1]-f[i-1])`` inside);
* ``np.maximum`` NaN propagation in the ``k1/k2`` floors (a NaN ``rel`` must
  poison the floor — the branch-free ``max`` variant silently diverges here
  and the divergence is invisible unless a test pins it);
* ``np.clip(b - bg, 0, None)`` NaN semantics inside the gamma term;
* the two-step ``sqrt`` of the per-pixel ``sigma_map`` branch (different
  rounding from the single-sqrt scalar branch — mirrored exactly).

Contract (doctrine #10, pinned by ``tests/test_zephyr_numba_parity.py``):
speedup >= 2x on 4K planes; parity max|delta| <= 1e-11 (bit-identical on the
tested classes) incl. counts; ``fastmath=False``; loud fallback through the
backend chain; outputs are written into caller-owned arrays (never copied —
the ``ascontiguousarray``-on-accumulator trap from step 1 is avoided by
construction: inputs may be copied, outputs are preallocated and passed
as-is).
"""

from __future__ import annotations

import warnings
from math import hypot as math_hypot, isfinite, isnan, sqrt as math_sqrt

import numpy as np

from zephyr.types import ZephyrConfig, ZephyrError

__all__ = ["numba_available", "blot_gate_fused", "RELATIVE_TOLERANCE_FLOOR"]

#: Mirror of blot.RELATIVE_TOLERANCE_FLOOR (float32->float64 blot round-trip
#: noise is numerical identity, never an outlier — council R4 finding 6).
RELATIVE_TOLERANCE_FLOOR = 1.0e-4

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
    def _kernel(out, wts, tol, f, b, smap, per_px_sigma, sigma0, bg,
                beta_deriv, gamma_shot, k_winsor, k_cr, H, W):
        n_clamp = np.zeros(H, dtype=np.int64)
        n_rej = np.zeros(H, dtype=np.int64)
        n_nan = np.zeros(H, dtype=np.int64)
        for i in prange(H):
            rc = 0
            rr = 0
            rn = 0
            for j in range(W):
                bv = b[i, j]
                fv = f[i, j]
                # np.gradient edge rules
                if i == 0:
                    gy = b[1, j] - b[0, j]
                elif i == H - 1:
                    gy = b[H - 1, j] - b[H - 2, j]
                else:
                    gy = 0.5 * (b[i + 1, j] - b[i - 1, j])
                if j == 0:
                    gx = b[i, 1] - b[i, 0]
                elif j == W - 1:
                    gx = b[i, W - 1] - b[i, W - 2]
                else:
                    gx = 0.5 * (b[i, j + 1] - b[i, j - 1])
                g = math_hypot(gx, gy)

                if per_px_sigma:
                    sg = smap[i, j]
                    v = sg * sg + (beta_deriv * g) * (beta_deriv * g)
                    t = math_sqrt(v)
                    if gamma_shot > 0.0:
                        d = bv - bg
                        if isnan(d):
                            add = np.nan
                        elif d > 0.0:
                            add = gamma_shot * d
                        else:
                            add = 0.0
                        t = math_sqrt(t * t + add)
                else:
                    v = sigma0 * sigma0 + (beta_deriv * g) * (beta_deriv * g)
                    if gamma_shot > 0.0:
                        d = bv - bg
                        if isnan(d):
                            add = np.nan
                        elif d > 0.0:
                            add = gamma_shot * d
                        else:
                            add = 0.0
                        v = v + add
                    t = math_sqrt(v)
                tol[i, j] = t

                # np.maximum floors with NaN propagation
                k1 = k_winsor * t
                k2 = k_cr * t
                rel = RELATIVE_TOLERANCE_FLOOR * abs(bv)
                if isnan(k1) or isnan(rel):
                    k1 = np.nan
                elif k1 < rel:
                    k1 = rel
                if isnan(k2) or isnan(rel):
                    k2 = np.nan
                elif k2 < rel:
                    k2 = rel

                if not isfinite(fv):
                    out[i, j] = np.nan
                    wts[i, j] = 0.0
                    rn += 1
                    continue
                resid = fv - bv
                ares = abs(resid)
                if ares <= k2:                 # NaN -> False, like numpy
                    wts[i, j] = 1.0
                    if ares > k1:
                        sgn = 0.0 if resid == 0.0 else (1.0 if resid > 0.0 else -1.0)
                        out[i, j] = bv + sgn * k1
                        rc += 1
                    else:
                        out[i, j] = fv
                else:
                    out[i, j] = fv
                    wts[i, j] = 0.0
                    rr += 1
            n_clamp[i] = rc
            n_rej[i] = rr
            n_nan[i] = rn
        return n_clamp, n_rej, n_nan


def blot_gate_fused(
    frame: np.ndarray, blot: np.ndarray, params: ZephyrConfig, *,
    sky_sigma: float | None = None, background: float | None = None,
    sigma_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fused twin of :func:`zephyr.blot.blot_gate` (same contract)."""
    f = np.asarray(frame, dtype=np.float64)
    b = np.asarray(blot, dtype=np.float64)
    if f.ndim != 2 or b.shape != f.shape:
        raise ZephyrError(f"frame/blot shape mismatch {f.shape} vs {b.shape}")
    H, W = f.shape
    if H < 2 or W < 2:
        raise ZephyrError(
            f"blot_gate needs >= 2 rows and columns (np.gradient contract), "
            f"got {f.shape}")
    st = _robust(f) if (sky_sigma is None or background is None) else None
    sigma = st[0] if sky_sigma is None else float(sky_sigma)
    bg = st[1] if background is None else float(background)
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ZephyrError(f"sky_sigma must be finite and >= 0, got {sigma!r}")
    if params.beta_deriv < 0.0 or params.gamma_shot < 0.0:
        raise ZephyrError("beta_deriv and gamma_shot must be >= 0")
    per_px = False
    smap_arr = np.zeros((1, 1))
    if sigma_map is not None:
        sm = np.asarray(sigma_map, dtype=np.float64)
        if sm.ndim == 0:
            sigma = float(sm)
        else:
            if sm.shape != f.shape:
                raise ZephyrError(
                    f"sigma_map shape {sm.shape} != frame {f.shape}")
            per_px = True
            smap_arr = np.ascontiguousarray(sm)
    # outputs preallocated and passed AS-IS (inputs may be copied freely)
    out = np.empty(f.shape, dtype=np.float64)
    wts = np.empty(f.shape, dtype=np.float64)
    tol = np.empty(f.shape, dtype=np.float64)
    fc = np.ascontiguousarray(f)
    bc = np.ascontiguousarray(b)
    nc, nr, nn = _kernel(out, wts, tol, fc, bc, smap_arr, per_px,
                         float(sigma), float(bg), float(params.beta_deriv),
                         float(params.gamma_shot), float(params.kappa_winsor),
                         float(params.kappa_cr), H, W)
    tally = {
        "n_clamped": int(nc.sum()),
        "n_rejected": int(nr.sum()),
        "n_nan": int(nn.sum()),
        "tol_median": float(np.median(tol)),
        "tol_max": float(np.max(tol)) if tol.size else 0.0,
        "sky_sigma": float(sigma),
    }
    return out, wts, tally


def _robust(f: np.ndarray):
    """(sigma, median) of a plane — the same estimator blot_gate uses."""
    from zephyr.types import robust_sky_stats

    st = robust_sky_stats(f)
    return st.sigma, st.median
