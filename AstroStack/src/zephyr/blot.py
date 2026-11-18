r"""Stage 2A — the Blot gate: reject cosmic rays *inside* the coadd, without a
mask pipeline and without clipping a star.

Two facts drive this module (card 04 §1.1 / §1.5):

1. Drizzle's own CR recipe (Fruchter & Hook 2002 §6, "Blot") compares each input
   frame against a median-like reference resampled *back* into the frame's
   coordinates, and the tolerance must include the **spatial derivative** of the
   reference, because a 0.5 px registration error on a steep stellar slope looks
   like an outlier:

   .. math::  \sigma^2_{\mathrm{tol}} = \sigma^2_{\mathrm{sky}}
              + \gamma\,\max(0, \hat I - B) + \bigl(\beta\,\|\nabla\hat I\|\bigr)^2

   (``driz_cr_scale`` in AstroDrizzle; ``beta`` = the registration error you are
   willing to pay for, in pixels).
2. Rejecting the sample outright costs S/N and, on undersampled data, costs
   *flux* — the repo measured ``peak ratio 0.9686`` for kappa vs ``0.9910`` for
   winsorized clipping (AGENTS F32/F35, research card S4).  So the middle band
   is **clamped to the tolerance limit, not dropped**; only a genuine CR gets
   zero weight.  That is exactly the "analytic-bounds winsorization" of card S4
   transplanted onto the Blot gate.

Everything here is pure: array in, array out, no I/O, NaN-aware, and the
gradient is central-difference on the *blotted* reference (never on the noisy
frame — the frame's own noise would raise the tolerance and let CRs through).
"""

from __future__ import annotations

import warnings

import numpy as np

from zephyr.types import MAD_TO_SIGMA, WarpConfig, ZephyrConfig, ZephyrError, robust_sky_stats
from zephyr.weno import shift2d, warp_resample

__all__ = [
    "blot_reference",
    "tolerance_field",
    "blot_gate",
    "gradient_magnitude",
    "RELATIVE_TOLERANCE_FLOOR",
]

#: Residuals below this fraction of the local signal are numerical identity,
#: never an outlier (float32->float64 blot round-trip noise; council R4).
RELATIVE_TOLERANCE_FLOOR = 1.0e-4


def blot_reference(
    master: np.ndarray, dx: float, dy: float, cfg: WarpConfig | None = None, *,
    scale: float = 1.0, target_shape: tuple[int, int] | None = None,
    units: str = "counts",
) -> np.ndarray:
    r"""Resample a stacked master back into a frame's coordinates (Blot).

    ``dx, dy`` is the displacement ZEPHYR *applied* to that frame when the
    master was built (input pixel ``x`` landed at output ``S*(x + dx)``), so the
    master position of that input pixel is ``S*(x + dx)`` and the blot reads the
    master there.  At ``S = 1`` this is exactly ``shift2d(master, -dx, -dy)`` and
    that branch is kept because it is the one the gate uses most and it must
    stay bit-consistent with the warp path.  At ``S > 1`` the master lives on a
    finer grid, so the blot is a genuine down-sampling — AstroDrizzle's ``blot``
    step, with stage 1's conservative flux kernel instead of a point sample.

    The sign is the whole point of the step: flipped, every star looks like a
    cosmic ray, and a gate that flags stars is worse than no gate.

    **Units are the second half of that trap.**  In the ``counts`` convention a
    master pixel holds ``S^2`` times less flux than an input pixel (F&H eq. 5
    divides by ``S^2``), so blotting it raw into the frame would leave a
    residual of ``+75 %`` of the sky everywhere at ``S = 2`` and the gate would
    reject the *entire* sequence — measured, not hypothetical: the first S=2
    bench run produced an all-NaN master this way.  The ``S^2`` restore below is
    what makes ``frame - blot`` a statement about the same physical quantity.
    """
    a = np.asarray(master, dtype=np.float64)
    if a.ndim != 2:
        raise ZephyrError(f"blot_reference expects a single 2-D plane, got {a.shape}")
    if units not in {"counts", "cps"}:
        raise ZephyrError(
            f"units must be exactly 'counts' or 'cps', got {units!r}: a typo "
            f"('Counts') would silently change the S^2 convention (audit N2)"
        )
    s = float(scale)
    if not np.isfinite(s) or s <= 0.0:
        raise ZephyrError(f"scale must be > 0, got {scale!r}")
    h_out, w_out = target_shape or a.shape
    if s == 1.0 and (h_out, w_out) == a.shape:
        return shift2d(a, -float(dx), -float(dy), cfg or WarpConfig())
    u = (np.arange(w_out, dtype=np.float64) + float(dx)) * s
    v = (np.arange(h_out, dtype=np.float64) + float(dy)) * s
    vv, uu = np.meshgrid(v, u, indexing="ij")
    out = warp_resample(a, uu, vv, cfg or WarpConfig())
    if units == "counts":
        out = out * (s * s)
    return out


def gradient_magnitude(field: np.ndarray) -> np.ndarray:
    """Central-difference ``|grad|`` of the blotted reference (no smoothing).

    Central differences are used deliberately: a one-sided gradient would bias
    the tolerance up-slope/down-slope of a star and reject only one side of a
    cosmic ray sitting on a stellar wing.
    """
    gy, gx = np.gradient(np.asarray(field, dtype=np.float64))
    return np.hypot(gx, gy)


def tolerance_field(
    blot: np.ndarray, *, sky_sigma: float, beta_deriv: float,
    gamma_shot: float = 0.0, background: float = 0.0,
) -> np.ndarray:
    r"""Per-pixel tolerance of the Blot gate.

    .. math:: \sigma^2_{\rm tol} = \sigma^2_{\rm sky}
              + \gamma \max(0, \hat I - B) + (\beta \|\nabla \hat I\|)^2

    ``gamma_shot`` is the inverse electron gain (ADU/e-) when the caller knows
    it; with ``gamma_shot = 0`` only read noise and the derivative term remain,
    which is the conservative choice for a linearity-safe gate (card 04 §3).
    """
    b = np.asarray(blot, dtype=np.float64)
    if not np.isfinite(sky_sigma) or sky_sigma < 0.0:
        raise ZephyrError(f"sky_sigma must be finite and >= 0, got {sky_sigma!r}")
    if beta_deriv < 0.0 or gamma_shot < 0.0:
        raise ZephyrError("beta_deriv and gamma_shot must be >= 0")
    grad = gradient_magnitude(b)
    var = float(sky_sigma) ** 2 + (beta_deriv * grad) ** 2
    if gamma_shot > 0.0:
        var = var + gamma_shot * np.clip(b - background, 0.0, None)
    return np.sqrt(var)


def blot_gate(
    frame: np.ndarray, blot: np.ndarray, params: ZephyrConfig, *,
    sky_sigma: float | None = None, background: float | None = None,
    sigma_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    r"""Winsorize/flag one frame against the blotted reference.

    Returns ``(values, weights, tally)``:

    * ``|r| <= k1 * sigma_tol``           -> keep, ``weight = 1``
    * ``k1 * sigma_tol < |r| <= k2``      -> **clamped** to the limit, ``weight = 1``
      (flux and S/N preserved; this is the card-S4 argument)
    * ``|r| > k2 * sigma_tol``            -> ``weight = 0`` (cosmic ray / hot pixel)

    Clamping happens on the *frame* value, so the coadd sees a physically
    possible pixel instead of a hole; NaN input samples always get weight 0 and
    never contaminate the master silently.
    """
    if params.backend != "numpy":
        from zephyr.blot_numba import blot_gate_fused, numba_available
        if numba_available():
            return blot_gate_fused(frame, blot, params, sky_sigma=sky_sigma,
                                   background=background, sigma_map=sigma_map)
        if params.backend == "numba":
            raise ZephyrError(
                "backend='numba' but the numba toolchain is not available "
                "(refusing to pretend — doctrine #5)")
        warnings.warn(
            "zephyr: numba unavailable — blot_gate falls back to the NumPy "
            "reference (loud by contract, card 04 §9.2)", stacklevel=2)
    f = np.asarray(frame, dtype=np.float64)
    b = np.asarray(blot, dtype=np.float64)
    if f.shape != b.shape:
        raise ZephyrError(f"frame/blot shape mismatch {f.shape} vs {b.shape}")
    st = robust_sky_stats(f)
    sigma = st.sigma if sky_sigma is None else float(sky_sigma)
    bg = st.median if background is None else float(background)
    if sigma_map is None:
        tol = tolerance_field(
            b, sky_sigma=sigma, beta_deriv=params.beta_deriv,
            gamma_shot=params.gamma_shot, background=bg,
        )
    else:
        smap = np.asarray(sigma_map, dtype=np.float64)
        if smap.ndim == 0:
            tol = tolerance_field(b, sky_sigma=float(smap), beta_deriv=params.beta_deriv,
                                  gamma_shot=params.gamma_shot, background=bg)
        else:
            if smap.shape != f.shape:
                raise ZephyrError(f"sigma_map shape {smap.shape} != frame {f.shape}")
            grad = gradient_magnitude(b)
            tol = np.sqrt(smap ** 2 + (params.beta_deriv * grad) ** 2)
            if params.gamma_shot > 0.0:
                tol = np.sqrt(tol ** 2 + params.gamma_shot * np.clip(b - bg, 0.0, None))
    k1 = float(params.kappa_winsor) * tol
    k2 = float(params.kappa_cr) * tol
    # Relative tolerance floor (council R4 finding 6): on a NOISELESS input
    # sigma_sky -> 0, so the absolute tolerance collapses and every float32 ->
    # float64 blot round-trip mismatch reads as an outlier (measured: 8777 false
    # rejects on a noiseless synthetic).  A residual below 1e-4 of the local
    # signal is numerical identity, not a cosmic ray.
    rel = RELATIVE_TOLERANCE_FLOOR * np.abs(b)
    k1 = np.maximum(k1, rel)
    k2 = np.maximum(k2, rel)
    resid = f - b
    out = np.where(np.isfinite(f), f, np.nan)
    weights = np.isfinite(f) & (np.abs(resid) <= k2)
    band = weights & (np.abs(resid) > k1)
    clamped = b + np.sign(resid) * k1
    out = np.where(band, clamped, out)
    tally = {
        "n_clamped": int(np.count_nonzero(band)),
        "n_rejected": int(np.count_nonzero(~weights & np.isfinite(f))),
        "n_nan": int(np.count_nonzero(~np.isfinite(f))),
        "tol_median": float(np.median(tol)),
        "tol_max": float(np.max(tol)) if tol.size else 0.0,
        "sky_sigma": float(sigma),
    }
    return out, weights.astype(np.float64), tally
