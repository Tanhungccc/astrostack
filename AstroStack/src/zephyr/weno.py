r"""Stage 1 of ZEPHYR — ``FV-WENO6-SYM``: symmetric 6th-order finite-volume
flux remapping, the replacement for Siril's clamped Lanczos-4 warp.

Why not WENO-Z as the source report wrote it
--------------------------------------------
The report (`02_research_lanczos4_replacement_modern_platforms.md` §5, and
`Hệ Thống…` §5.1) quotes WENO5-JS as ``(2f_{i-2}-7f_{i-1}+11f_i)/6`` with
``d = (1/10, 6/10, 3/10)``.  Those are coefficients for the **fixed cell
interface** (``t = 0`` of a flux), not an interpolant at an arbitrary sub-pixel
offset.  Used as a point-value interpolator on astronomical data, the nonlinear
weights vary pixel to pixel and destroy flux: a direct probe (card 04 §1.2)
measured ``-16 %`` photocentre flux on a ``sigma = 0.9 px`` (FWHM 2.12 px)
undersampled star, and ``-7.4 %`` on the peak.

ZEPHYR keeps the conservative form: the new cell value is a **difference of two
interface fluxes**,

.. math::  \hat f_i = f_i - \Phi^{\mathrm{sym}}_{i-1/2}(w) + \Phi^{\mathrm{sym}}_{i+1/2}(w)

so the total flux is conserved for *any* weights (telescoping), measured at
``1e-13`` relative — against the ``+1.9 %`` to ``+3.8 %`` flux **gain** of
Siril's clamped Lanczos-4 (`competitors.siril_clamped_lanczos4`, card 04 §1.1).

Flux primitives (derived, not fitted)
-------------------------------------
On the 6-cell window centred on an interface, cells ``k-3 … k+2`` (cell ``j``
occupies face interval ``[j-1, j]``), the four 3-cell substencils are
``S0=(k-3,k-2,k-1)``, ``S1=(k-2,k-1,k)``, ``S2=(k-1,k,k+1)``, ``S3=(k,k+1,k+2)``.
Writing ``q_m(u)=a0+a1 u+a2 u^2`` and using ``mean over [m,m+1] =
a0 + a1(m+1/2) + a2(m^2+m+1/3)``, inverting the 3x3 systems gives

.. math::
    S0:\ a_1 = f_{k-3}-3f_{k-2}+2f_{k-1},\quad a_2=\tfrac12(f_{k-3}-2f_{k-2}+f_{k-1})\\
    S1:\ a_1 = f_{k}-f_{k-1},\quad a_2=\tfrac12(f_{k-2}-2f_{k-1}+f_{k})\\
    S2:\ a_1 = f_{k}-f_{k-1},\quad a_2=\tfrac12(f_{k-1}-2f_{k}+f_{k+1})\\
    S3:\ a_1 = -2f_{k}+3f_{k+1}-f_{k+2},\quad a_2=\tfrac12(f_{k}-2f_{k+1}+f_{k+2})

and ``phi_m(w) = int_0^w q_m`` are the four cubic forms below.  Solving the
degree-5 flux system exactly for the combination that reproduces
``int_0^w`` of the unique quintic through the 6 cells gives the ideal weights

.. math::
    d_0=\frac{(1-w)(2-w)(3-w)}{120},\quad d_1=\frac{(2-w)(3-w)(3+w)}{40},\quad
    d_2=\frac{(3-w)(2+w)(3+w)}{40},\quad d_3=\frac{(1+w)(2+w)(3+w)}{120}

(``sum d_m = 1``, ``d_m >= 0`` on ``[0,1]``; they tend to the Hu, Wang & Adams
2010 WENO-CU6 values as ``w -> 0``).  ``tests/test_zephyr_weno.py`` pins both
the degree-5 exactness and ``d`` against a numerically solved Vandermonde.

Symmetrization
--------------
``Phi_sym`` averages the forward sliver estimate with the estimate obtained
from the other side of the same cell (mirror about the centre of cell ``k``,
a second 6-cell window — total support **7 cells per interface, 8 per output
cell**, i.e. no wider than Lanczos-4's 8):

.. math::
    \Phi^{\mathrm{sym}}(w)=\tfrac12\Big[\Phi^{+}(f_{k-3\ldots k+2},\,w)
      +\big(f_k-\Phi^{+}(f_{k+3\ldots k-2},\,1-w)\big)\Big]

Consequences, each pinned by a test: ``Phi_sym(0)=0`` and ``Phi_sym(1)=f_k``
(so an integer shift is a **bit-exact** identity), coordinate-reflection
invariance (``2.3e-13`` measured — removes the phase-dependent photocentre
bias that costs registration its accuracy), and zero overshoot/undershoot on
a step edge.

CPU first (doctrine #10): this module *is* the reference.  A Numba/CuPy twin
needs ``>= 2x`` measured speedup plus ``max|Δ| <= 1e-11`` parity before it may
exist; asking for ``backend="numba"`` raises instead of silently degrading.
"""

from __future__ import annotations

import math

import warnings

import numpy as np

from zephyr.types import WarpConfig, ZephyrError

__all__ = [
    "HALO",
    "SUPPORT",
    "flux_interface",
    "ideal_weights",
    "beta_noise_floor",
    "BETA_NOISE_EXPECTATION",
    "resample_axis",
    "shift2d",
    "shear2d",
    "rotate2d",
    "warp_affine",
    "warp_resample",
    "split_centre",
]

#: Cells on each side of an interface used by ``flux_interface`` (7-tap window).
HALO = 3
#: Output cells needed for one 1-D remap (8-tap, identical support to Lanczos-4).
SUPPORT = 2 * HALO + 2
#: Measured ``E[beta_m] / sigma^2`` of the four smoothness indicators under
#: i.i.d. noise (Monte-Carlo over 200k windows, pinned by
#: ``tests/test_zephyr_weno.py::test_beta_noise_expectations_are_measured_not_claimed``).
#: Not a literature number: the textbook ``10/3 s^2`` and the single ``13 s^2``
#: derivation in the first draft of card 04 both failed against it — S0 is the
#: noisiest because it extrapolates across the interface (and carries that jump
#: term), S2 the cheapest because two of its three cells straddle it.
BETA_NOISE_EXPECTATION: tuple[float, ...] = (33.0, 13.0, 7.0, 28.0)
#: Common reference the indicators are normalized to (mean of the measured set).
BETA_NOISE_REFERENCE: float = 12.0


def ideal_weights(w: np.ndarray | float) -> tuple[np.ndarray, ...]:
    r"""Exact degree-5 linear weights ``(d_0, d_1, d_2, d_3)`` of the flux."""
    t = np.asarray(w, dtype=np.float64)
    return (
        (1.0 - t) * (2.0 - t) * (3.0 - t) / 120.0,
        (2.0 - t) * (3.0 - t) * (3.0 + t) / 40.0,
        (3.0 - t) * (2.0 + t) * (3.0 + t) / 40.0,
        (1.0 + t) * (2.0 + t) * (3.0 + t) / 120.0,
    )


def beta_noise_floor(sigma: float) -> tuple[float, ...]:
    r"""``E[beta_m]`` per substencil for i.i.d. noise of std ``sigma``.

    Measured, not derived: ``BETA_NOISE_EXPECTATION * sigma^2``.  The gate
    divides each indicator by its own constant and rescales to
    ``BETA_NOISE_REFERENCE``, so ``c_sigma = 12.0`` means the same thing for all
    four substencils: "this stencil is at the noise floor, do not call it
    structure".  Without that normalization the noisiest stencil is trusted
    ~5x more readily than the quietest, which is how grain becomes blocky.
    """
    s2 = float(sigma) * float(sigma)
    return tuple(e * s2 for e in BETA_NOISE_EXPECTATION)


def _epsilon(cfg: WarpConfig, sigma) -> np.ndarray | float:
    if sigma is None:
        return cfg.eps0
    return cfg.eps0 + cfg.c_sigma * np.square(np.asarray(sigma, dtype=np.float64))


def _phi_windows(
    c: tuple, w: np.ndarray, cfg: WarpConfig, eps
) -> tuple:
    """The four substencil flux integrals ``(phi_0..phi_3)`` and smoothness
    indicators ``(beta_0..beta_3)`` plus ``tau_6`` for a 6-cell window
    ``(f_{k-3}, f_{k-2}, f_{k-1}, f_k, f_{k+1}, f_{k+2})`` whose interface is
    the left face of cell ``f_k`` (index 3).

    Scratch-buffer form (2026-11-17 speed pass): every intermediate lands in
    one of four reusable buffers instead of a fresh temporary — this kernel is
    memory-bound (profile: 60 % of a stack's wall time is in here) and the old
    expression form allocated ~200 temporaries per call.  The arithmetic trees
    are kept IDENTICAL term by term so the output is bit-for-bit the previous
    implementation's (pinned by golden vectors in the test suite).
    """
    fm3, fm2, fm1, f0, fp1, fp2 = c
    t = np.asarray(w, dtype=np.float64)
    sh = np.broadcast(t, fm3).shape if np.shape(fm3) else t.shape
    s1 = np.empty(sh); s2 = np.empty(sh); s3 = np.empty(sh); s4 = np.empty(sh)

    t2 = 0.5 * t * t
    t3 = t * t * t / 3.0     # int_0^t u^2 du — NOT t2*t/3 (= t^3/6)

    def phi(a: np.ndarray, b: np.ndarray, cc: np.ndarray,
            ka: float, kb: float, kc: float,
            la: float, lb: float, lc: float,
            qa: float, qb: float, qc: float) -> np.ndarray:
        nonlocal s1, s2
        # ((t*(ka*a + kb*b + kc*c)) + (t2*(la*a + lb*b + lc*c))
        #  + (t3*(qa*a + qb*b + qc*c))) / 6 — same tree as the closed form
        np.multiply(a, ka, out=s1); s1 += kb * b; s1 += kc * cc      # lin
        np.multiply(t, s1, out=s1)
        np.multiply(a, la, out=s2); s2 += lb * b; s2 += lc * cc      # quad
        s2 *= t2
        s1 += s2
        np.multiply(a, qa, out=s2); s2 += qb * b; s2 += qc * cc      # cub
        s2 *= t3
        s1 += s2
        s1 /= 6.0
        return s1.copy()

    phi0 = phi(fm3, fm2, fm1, 2.0, -7.0, 11.0, 6.0, -18.0, 12.0, 3.0, -6.0, 3.0)
    phi1 = phi(fm2, fm1, f0, -1.0, 5.0, 2.0, 0.0, -6.0, 6.0, 3.0, -6.0, 3.0)
    phi2 = phi(fm1, f0, fp1, 2.0, 5.0, -1.0, -6.0, 6.0, 0.0, 3.0, -6.0, 3.0)
    # phi3's cubic term is (3 f0 - 6 fp1 + 3 fp2)/6 = (f0 - 2 fp1 + fp2)/2,
    # the exact integral of the S3 quadratic — a transcription pass once
    # wrote the last coefficient as 2, which broke step monotonicity
    # (overshoot 20361 ADU) and was hunted down via the golden vectors.
    phi3 = phi(f0, fp1, fp2, 11.0, -7.0, 2.0, -12.0, 18.0, -6.0, 3.0, -6.0, 3.0)

    def beta(a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
        nonlocal s3, s4
        # ((a1*a1) + ((2*a1)*a2)) + (((16/3)*a2)*a2) — identical tree
        np.multiply(a1, a1, out=s3)
        np.multiply(2.0, a1, out=s4)
        s4 *= a2
        s3 += s4
        np.multiply(16.0 / 3.0, a2, out=s4)
        s4 *= a2
        s3 += s4
        return s3.copy()

    # S0 has to extrapolate across the interface, so its indicator carries
    # the jump there; without that term a perfectly flat stencil on the far
    # side of a step is trusted and drags the far-side level into the swept
    # sliver (measured step overshoot 1187 ADU -> 0 ADU, card 04 test gate).
    jump = f0 - fm1
    b0 = beta(fm3 - 3.0 * fm2 + 2.0 * fm1, 0.5 * (fm3 - 2.0 * fm2 + fm1))
    b0 = b0 + jump * jump
    b1 = beta(f0 - fm1, 0.5 * (fm2 - 2.0 * fm1 + f0))
    b2 = beta(f0 - fm1, 0.5 * (fm1 - 2.0 * f0 + fp1))
    b3 = beta(3.0 * f0 - 2.0 * fp1 - fp2, 0.5 * (f0 - 2.0 * fp1 + fp2))

    # Equalize the noise response of the four indicators (BETA_NOISE_EXPECTATION)
    # so that a single epsilon floor means the same thing for every stencil.
    b0 *= BETA_NOISE_REFERENCE / BETA_NOISE_EXPECTATION[0]
    b1 *= BETA_NOISE_REFERENCE / BETA_NOISE_EXPECTATION[1]
    b2 *= BETA_NOISE_REFERENCE / BETA_NOISE_EXPECTATION[2]
    b3 *= BETA_NOISE_REFERENCE / BETA_NOISE_EXPECTATION[3]

    # tau_6 = (5th undivided difference)^2 / 36: O(w^6) on smooth data, O(1)
    # across any jump in the window, scale-invariant, and invariant under
    # reversal of the window (which is what keeps Phi_sym mirror-symmetric).
    d5 = fm3 - 5.0 * fm2 + 10.0 * fm1 - 10.0 * f0 + 5.0 * fp1 - fp2
    tau6 = (d5 * d5) / 36.0
    return (phi0, phi1, phi2, phi3), (b0, b1, b2, b3), tau6


def _flux_unsym(c: tuple, w: np.ndarray, cfg: WarpConfig, eps) -> np.ndarray:
    """WENO-CU6 nonlinear flux ``Phi^+`` (card 04 §2 stage 1).

    ``cfg.weights == "linear"`` returns the pure convex degree-5 flux
    ``sum d_m phi_m`` instead: better near-Nyquist transmission (measured 0.62
    vs 0.32 at period 2.5 px) but NO step monotonicity (+1865 ADU overshoot vs
    0) — the measured trade the ``WarpConfig.weights`` knob exposes.
    """
    phis, betas, tau6 = _phi_windows(c, w, cfg, eps)
    d = ideal_weights(w)
    if cfg.weights == "linear":
        num = den = None
        for dm, pm in zip(d, phis):
            num = dm * pm if num is None else num + dm * pm
            den = dm if den is None else den + dm
        return num / den
    num = den = None
    for dm, bm, pm in zip(d, betas, phis):
        ratio = tau6 / (bm + eps)
        alpha = dm * (cfg.c_z + ratio * ratio * ratio * ratio)
        num = alpha * pm if num is None else num + alpha * pm
        den = alpha if den is None else den + alpha
    # den > 0 by construction: d_m > 0 on [0, 1] and the bracket >= c_z > 0.
    return num / den


def flux_interface(cells, w, cfg: WarpConfig, sigma=None) -> np.ndarray:
    r"""Symmetric interface flux ``Phi_sym`` swept into the window's centre cell.

    ``cells`` has 7 entries on the last axis, ``(f_{k-3}, ..., f_{k+3})``; the
    interface is the left face of cell ``k = cells[..., 3]`` and ``w`` is the
    swept width in cell units.  ``Phi_sym(0) = 0`` and ``Phi_sym(1) = f_k`` are
    *pinned*, not left to rounding: those endpoints are what make an integer
    shift a bit-exact identity and what make two neighbouring output cells
    agree exactly on their shared interface, so a 1e-16 wobble there would
    break both contracts for no numerical gain.
    """
    arr = np.asarray(cells, dtype=np.float64)
    if arr.shape[-1] != 2 * HALO + 1:
        raise ZephyrError(
            f"flux_interface needs {2 * HALO + 1} cells on the last axis, "
            f"got {arr.shape[-1]}"
        )
    t = np.asarray(w, dtype=np.float64)
    if not np.all(np.isfinite(t)) or np.any(t < 0.0) or np.any(t > 1.0):
        raise ZephyrError(
            f"flux_interface width w must lie in [0, 1]; refusing to silently "
            f"extrapolate (got min={float(np.min(t))}, max={float(np.max(t))})"
        )
    eps = _epsilon(cfg, sigma)
    fwd = _flux_unsym(tuple(arr[..., i] for i in range(6)), t, cfg, eps)
    back = _flux_unsym(
        tuple(arr[..., 6 - i] for i in range(6)), 1.0 - t, cfg, eps
    )
    out = 0.5 * (fwd + (arr[..., 3] - back))
    return np.where(t == 0.0, 0.0, np.where(t >= 1.0, arr[..., 3], out))


def split_centre(centres) -> tuple[np.ndarray, np.ndarray]:
    """``(b, w)`` such that the box ``[c-1/2, c+1/2]`` equals cell ``b``
    shifted right by ``w in [0, 1)``.  Uses round-to-nearest, so ``w`` never
    exceeds 0.5 and integer centres give ``w = 0`` exactly."""
    c = np.asarray(centres, dtype=np.float64)
    m = np.rint(c)
    frac = c - m
    b = m - (frac < 0.0)
    w = np.where(frac >= 0.0, frac, 1.0 + frac)
    return b.astype(np.int64), w


def _taps(arr: np.ndarray, base: np.ndarray, axis: int) -> list[np.ndarray]:
    """The 8 cells ``f_{b-3} ... f_{b+4}`` gathered along ``axis``."""
    n = arr.shape[axis]
    out = []
    for s in range(-HALO, HALO + 2):
        idx = np.clip(base + s, 0, n - 1)
        out.append(np.take_along_axis(arr, idx, axis=axis))
    return out


def _remap_from_taps(taps: list[np.ndarray], w, cfg: WarpConfig, sigma) -> np.ndarray:
    """``f_b - Phi(I_b, w) + Phi(I_{b+1}, w)`` from 8 aligned taps."""
    left_cells = np.stack(taps[0:7], axis=-1)
    right_cells = np.stack(taps[1:8], axis=-1)
    wl = np.asarray(w, dtype=np.float64)
    phi_l = flux_interface(left_cells, wl, cfg, sigma)
    phi_r = flux_interface(right_cells, wl, cfg, sigma)
    return taps[3] - phi_l + phi_r


def resample_axis(
    arr: np.ndarray, centres: np.ndarray, cfg: WarpConfig, axis: int,
    sigma=None,
) -> np.ndarray:
    r"""1-D flux-conserving resample of ``arr`` along ``axis`` at ``centres``.

    ``centres`` (in cell units, same shape as ``arr`` or broadcastable) is the
    *source* coordinate of each output cell centre; the returned value is the
    exact box average of the WENO6 reconstruction over the unit output cell.
    Blocking happens along the other axis so memory stays
    ``8 * block * len(axis)`` doubles.
    """
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2:
        raise ZephyrError(f"resample_axis expects a 2-D array, got {a.ndim}-D")
    if axis not in (0, 1):
        raise ZephyrError("axis must be 0 or 1")
    if cfg.backend != "numpy":
        from zephyr.weno_numba import numba_available, resample_axis_fused
        if numba_available():
            return resample_axis_fused(arr, centres, cfg, axis, sigma)
        if cfg.backend == "numba":
            raise ZephyrError(
                "backend='numba' but the numba toolchain is not available "
                "(refusing to pretend — doctrine #5)")
        warnings.warn(
            "zephyr: numba unavailable — falling back to the NumPy reference "
            "warp (loud by contract, card 04 §9)", stacklevel=2)
    c = np.broadcast_to(np.asarray(centres, dtype=np.float64), a.shape)
    base, w = split_centre(c)
    out = np.empty(a.shape, dtype=np.float64)
    block = max(1, int(cfg.block_rows))
    if axis == 1:
        for y0 in range(0, a.shape[0], block):
            sl = slice(y0, min(y0 + block, a.shape[0]))
            taps = _taps(a[sl], base[sl], 1)
            out[sl] = _remap_from_taps(taps, w[sl], cfg, sigma)
    else:
        for x0 in range(0, a.shape[1], block):
            sl = slice(x0, min(x0 + block, a.shape[1]))
            taps = _taps(a[:, sl], base[:, sl], 0)
            out[:, sl] = _remap_from_taps(taps, w[:, sl], cfg, sigma)
    return out


def shift2d(
    img: np.ndarray, dx: float, dy: float, cfg: WarpConfig | None = None, sigma=None
) -> np.ndarray:
    """Translate ``img`` so its content moves by ``(dx, dy)`` pixels.

    Backward form: output cell ``i`` takes the box average centred at
    ``i - dx`` in source coordinates.  Exact flux transport (telescoping).
    """
    cfg = cfg or WarpConfig()
    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape
    cx = np.arange(w, dtype=np.float64)[np.newaxis, :] - float(dx)
    cy = np.arange(h, dtype=np.float64)[:, np.newaxis] - float(dy)
    out = resample_axis(a, np.broadcast_to(cx, (h, w)), cfg, axis=1, sigma=sigma)
    return resample_axis(out, np.broadcast_to(cy, (h, w)), cfg, axis=0, sigma=sigma)


def shear2d(
    img: np.ndarray, sx: float, sy: float, cfg: WarpConfig | None = None, sigma=None
) -> np.ndarray:
    """Move row ``j`` in ``x`` by ``sx*j``, then column ``i`` in ``y`` by ``sy*i``.

    Each line is displaced by a constant, so each line keeps its own sum:
    exactly conservative, and the building block of :func:`rotate2d`.
    """
    cfg = cfg or WarpConfig()
    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape
    if sx != 0.0:
        cx = (np.arange(w, dtype=np.float64)[np.newaxis, :]
              - sx * np.arange(h, dtype=np.float64)[:, np.newaxis])
        a = resample_axis(a, cx, cfg, axis=1, sigma=sigma)
    if sy != 0.0:
        cy = (np.arange(h, dtype=np.float64)[:, np.newaxis]
              - sy * np.arange(w, dtype=np.float64)[np.newaxis, :])
        a = resample_axis(a, cy, cfg, axis=0, sigma=sigma)
    return a


def rotate2d(
    img: np.ndarray, angle_rad: float, center=None, cfg: WarpConfig | None = None,
    sigma=None,
) -> np.ndarray:
    r"""Rotate content by ``angle_rad`` about ``center`` (default: frame centre).

    Implemented as one direct backward box resample (:func:`warp_affine`).
    The classic three-shear form ``R = Lx(-tan(t/2)) Ly(sin t) Lx(-tan(t/2))``
    (Paeth 1975, IEEE CG&A 5(4) 45-51; Larkin, Lowe & Nowak 1997, JOSA A 14,
    814 — also what Seti Astro's "Unwarp" uses) is exactly conservative and
    stays available through :func:`shear2d`, but measured on a ``sigma = 1.3
    px`` star at 3 deg it leaves a ``0.055 px`` photocentre bias from
    splitting error, so it is not the default.
    """
    cfg = cfg or WarpConfig()
    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    if center is not None:
        cy, cx = float(center[0]), float(center[1])
    co, si = math.cos(float(angle_rad)), math.sin(float(angle_rad))
    lin = np.array([[co, si], [-si, co]], dtype=np.float64)
    c = np.array([cx, cy], dtype=np.float64)
    # src = R(-a) (out - c) + c  =  R(-a) out + (c - R(-a) c)
    return warp_affine(a, lin, c - lin @ c, cfg, sigma)


def warp_affine(
    img: np.ndarray, linear: np.ndarray, centre: np.ndarray,
    cfg: WarpConfig | None = None, sigma=None,
) -> np.ndarray:
    r"""Affine warp by the backward map ``src = linear @ out + centre``.

    ``linear`` is the 2x2 source-per-output-pixel Jacobian, ``centre`` the
    source coordinate of output pixel ``(0, 0)`` as ``(x, y)``.  The output
    canvas has the input's shape; call :func:`warp_resample` directly for a
    different one.
    """
    cfg = cfg or WarpConfig()
    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape
    lin = np.asarray(linear, dtype=np.float64)
    off = np.asarray(centre, dtype=np.float64)
    if lin.shape != (2, 2) or off.shape != (2,):
        raise ZephyrError(f"need (2,2) linear and (2,) centre, got {lin.shape}, {off.shape}")
    yy, xx = np.mgrid[0:h, 0:w]
    u = lin[0, 0] * xx + lin[0, 1] * yy + off[0]
    v = lin[1, 0] * xx + lin[1, 1] * yy + off[1]
    return warp_resample(a, u, v, cfg, sigma)


def warp_resample(
    img: np.ndarray, u: np.ndarray, v: np.ndarray, cfg: WarpConfig | None = None,
    sigma=None,
) -> np.ndarray:
    r"""General 2-D resample: exact box average of the reconstruction.

    ``u, v`` are source-pixel coordinates of each output pixel centre (0-based,
    cell centres at integers, backward map).  The 2-D box integral is split as
    "average along the source ``x``-window on each of the 8 rows that the
    ``y``-window needs, then box-average those row values along ``y``".  That
    is exact: the x-window integral of ``F`` restricted to source row ``j`` is
    a cell average along ``y`` of ``g(y) = int_{x-window} F dy``, so the second
    pass returns ``int`` over the output box.  Used for the blot back-map and
    for any geometry that is not a pure translation.
    """
    cfg = cfg or WarpConfig()
    a = np.asarray(img, dtype=np.float64)
    if a.ndim != 2:
        raise ZephyrError(f"warp_resample needs a 2-D image, got {a.ndim}-D")
    uu = np.asarray(u, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    if uu.shape != vv.shape:
        raise ZephyrError(f"u/v shape mismatch: {uu.shape} vs {vv.shape}")
    h, w = a.shape
    bv, wv = split_centre(vv)
    stack = np.empty((8,) + uu.shape, dtype=np.float64)
    block = max(1, int(cfg.block_rows))
    # The 8 source rows the y-window touches: bv-3 ... bv+4 (edge-extended).
    for s in range(-HALO, HALO + 2):
        prow = np.clip(bv + s, 0, h - 1)
        vals = np.empty(uu.shape, dtype=np.float64)
        for y0 in range(0, uu.shape[0], block):
            sl = slice(y0, min(y0 + block, uu.shape[0]))
            vals[sl] = _xboxes_flat(a, prow[sl], uu[sl], cfg, sigma)
        stack[s + HALO] = vals
    cells_l = np.moveaxis(stack[0:7], 0, -1)
    cells_r = np.moveaxis(stack[1:8], 0, -1)
    return stack[3] - flux_interface(cells_l, wv, cfg, sigma) + flux_interface(
        cells_r, wv, cfg, sigma
    )


def _xboxes_flat(
    a: np.ndarray, prow: np.ndarray, u: np.ndarray, cfg: WarpConfig, sigma
) -> np.ndarray:
    """Box averages along x for output pixels whose source row is ``prow``."""
    base, frac = split_centre(u)
    rows = np.broadcast_to(prow, u.shape)
    taps = [
        a[rows, np.clip(base + s, 0, a.shape[1] - 1)]
        for s in range(-HALO, HALO + 2)
    ]
    return _remap_from_taps(taps, frac, cfg, sigma)
