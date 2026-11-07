"""Per-frame noise-minimizing dark optimization (card 38 PART 1 §4).

Siril parity core: for non-cooled cameras the master dark is taken at a
different sensor temperature than the lights, so the additive dark-current
level drifts.  Siril ``calibrate -opt`` fits a per-frame dark scale ``k0``
that minimizes the noise signature of the calibrated frame (Siril FAQ:
"scales the level of the dark to the level of additive noise in the image,
simulating a master dark made at a different temperature").  It requires a
*bias-subtracted* master dark — a bias-inclusive dark would make
``raw - k*dark`` chase the bias pedestal instead of the dark current.

Verified against the Siril source snapshot
``reports/research_20261107/_src/preprocess.c`` (frozen references):

* Objective ``evaluateNoiseOfCalibratedImage`` (preprocess.c:43-88): on a
  512x512 square centered in the image, ``residual = raw - k*dark``
  (soper OPER_MUL line 64, imoper OPER_SUB line 65) and
  ``noise(k) = sum over channels of sigma / normValue`` where the channel
  statistics come from ``statistics(..., STATS_SIGMEAN, ...)`` on the
  centered square (lines 72-79) and ``normValue`` is the channel mean.
* Search ``goldenSectionSearch`` (preprocess.c:90-122): ``GR = (sqrt(5)-1)/2``
  (line 89), interval ``[lo, hi] = [0, 2]`` passed from ``darkOptimization``
  (line 173), ``tol = 1e-3`` (line 174); ``c = b - GR*(b-a)``,
  ``d = a + GR*(b-a)``; ``fc == fd`` -> return 1.0 (line 101 — a RESULT:
  the dark is already exactly right, NOT a fallback); ``f < 0`` -> error
  (lines 104-105); ``fc < fd`` -> ``b = d, d = c, fd = fc`` else
  ``a = c, c = d, fc = fd``; stop when ``|c - d| <= tol`` -> return
  ``(a + b) / 2`` (lines 120-121).

Both entry points are pure (no I/O, no logging) and xp-compatible: they run
identically on numpy or CuPy arrays (the array namespace is taken from the
inputs; every operation used is namespace-uniform).  The out-of-core
pipeline feeds this module 1/4-downsampled full-frame reads (the E25
``collect_ramp_stats`` read pattern) — card 38 §4 hook contract; the
golden-section k0 from the downsampled read is parity-tested against the
full-frame k0 (tests/test_dark_optimization.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from astrostack.errors import StackError

__all__ = [
    "DarkOptimParams",
    "dark_noise_objective",
    "golden_section_dark_scale",
    "golden_section_dark_scale_traced",
]

#: Siril ``GR`` (preprocess.c:89): the golden-section contraction ratio.
GR = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True)
class DarkOptimParams:
    """Frozen ``darkopt-v1`` search policy (card 38 §4/§6).

    ``lo``/``hi`` bound the optimal dark scale to [0, 2] (Siril
    ``darkOptimization`` arguments, preprocess.c:170: ``lo=0, up=2``);
    ``tol`` is the golden-section convergence tolerance (preprocess.c:174,
    1e-3); ``square`` is Siril ``SQUARE_SIZE`` (preprocess.c:40) — the side
    of the noise-measurement square centered in the frame, clamped down to
    the frame when the frame is smaller; ``max_eval`` is the objective
    evaluation budget (golden section needs ~18 evaluations for interval
    2 / tol 1e-3, so 40 is a parity guard against runaway loops, not a
    tuning knob); ``policy_id`` is stamped verbatim into the ``DRKOPT``
    header card and telemetry so runs are auditable.
    """

    lo: float = 0.0
    hi: float = 2.0
    tol: float = 1e-3
    square: int = 512
    max_eval: int = 40
    policy_id: str = "darkopt-v1"


def _xp_of(raw):
    """Array namespace of the inputs (numpy or CuPy; nothing else)."""
    module = type(raw).__module__.split(".")[0]
    if module == "cupy":
        import cupy

        return cupy
    return np


def dark_noise_objective(
    raw, dark, k: float, square: int = 512
) -> float:
    """Siril ``evaluateNoiseOfCalibratedImage`` (preprocess.c:43-88), pure.

    On the ``square``-sized window centered in the frame (Siril
    ``area.x = (rx - size) / 2`` / ``area.y = (ry - size) / 2``, lines 55-59;
    clamped to the frame when the frame is smaller than ``square`` — Siril
    assumes a >= 512 frame and AstroStack must also accept probe fixtures):
    ``residual = raw - k * dark`` and the objective is

        noise(k) = sum over channels of  sigma_c / mean_c

    with ``sigma``/``mean`` the per-channel statistics of the residual on
    the centered square (Siril ``STATS_SIGMEAN``, lines 72-79: ``noise +=
    stat->sigma / stat->normValue``).  Mono frames are one channel; RGB
    frames are channels-first ``(C, H, W)`` (the ``read_tile`` layout).

    Returns the raw sum: it can be negative when a channel mean is <= 0
    (over-subtracted data), which the search treats as failure exactly like
    Siril's ``fc < 0`` check.  A NaN/Inf residual (NaN/Inf inputs or a zero
    channel mean) propagates and the search raises on it.  Pure: operates
    on whatever array namespace ``raw`` carries.
    """
    xp = _xp_of(raw)
    raw_sq = xp.asarray(raw)
    dark_sq = xp.asarray(dark, dtype=raw_sq.dtype)
    height, width = raw_sq.shape[-2], raw_sq.shape[-1]
    size = int(min(square, height, width))
    y0 = (height - size) // 2
    x0 = (width - size) // 2
    raw_window = raw_sq[..., y0 : y0 + size, x0 : x0 + size]
    dark_window = dark_sq[..., y0 : y0 + size, x0 : x0 + size]
    residual = raw_window - xp.float32(k) * dark_window
    noise = 0.0
    if residual.ndim == 2:
        channels = (residual,)
    else:
        channels = tuple(residual)
    for channel in channels:
        # sigma of an exactly-constant window is 0 by definition; np.std's
        # mean-subtraction leaves ~1e-8 rounding dust there, which would
        # defeat the fc == fd degenerate contract (Siril line 101) with
        # numerical noise.  The min==max exactness guard is part of the
        # formula, not a fallback.
        lo = float(xp.min(channel))
        hi = float(xp.max(channel))
        sigma = 0.0 if hi == lo else float(xp.std(channel))
        mean = float(xp.mean(channel))
        noise += sigma / mean
    return noise


def golden_section_dark_scale_traced(
    raw, dark, *, params: DarkOptimParams | None = None
) -> tuple[float, int]:
    """Siril ``goldenSectionSearch`` (preprocess.c:90-122), pure.

    Minimizes :func:`dark_noise_objective` over ``k`` in
    ``[params.lo, params.hi]`` with the golden-section contraction
    ``GR = (sqrt(5)-1)/2`` and convergence ``|c - d| <= params.tol``;
    returns ``(k0, evals)`` where ``k0 = (a + b) / 2`` (Siril line 121) and
    ``evals`` is the number of objective evaluations consumed (the
    ``objective_evals`` telemetry field; the interval contracts by ``GR``
    every iteration regardless of the branch taken, so the count is a
    deterministic function of the policy and the ``fc == fd`` short-circuit).

    Faithful degenerate contracts (card 38 §4):

    * ``fc == fd`` on the two initial probes -> return 1.0 — a RESULT
      (Siril line 101: the dark scale is already exactly right; noise is
      flat in ``k``, e.g. a noise-free residual), never a fallback.
    * an objective value below 0 or not finite (over-subtracted mean, NaN
      residual) -> :class:`StackError` (Siril returns -1.0 and the caller
      aborts; we raise directly, doctrine 26 §5: no silent path).
    * more than ``params.max_eval`` evaluations without convergence ->
      :class:`StackError` (golden section needs ~18; 40 is the guard).
    """
    params = params or DarkOptimParams()
    a = float(params.lo)
    b = float(params.hi)
    c = b - GR * (b - a)
    d = a + GR * (b - a)
    fc = dark_noise_objective(raw, dark, c, square=params.square)
    fd = dark_noise_objective(raw, dark, d, square=params.square)
    evals = 2
    if fc == fd:  # Siril line 101, BEFORE the error checks (faithful order).
        return 1.0, evals
    while True:
        if (
            not math.isfinite(fc)
            or not math.isfinite(fd)
            or fc < 0.0
            or fd < 0.0
        ):
            raise StackError(
                "dark optimization failed: the noise objective is not "
                f"evaluable for this frame (f(c)={fc!r}, f(d)={fd!r}); "
                "check the dark master and light frames for NaN/Inf or "
                "over-subtracted (negative-mean) data."
            )
        if evals >= params.max_eval:
            raise StackError(
                "dark optimization failed: golden-section search exceeded "
                f"max_eval={params.max_eval} objective evaluations "
                f"(policy {params.policy_id})."
            )
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - GR * (b - a)
            fc = dark_noise_objective(raw, dark, c, square=params.square)
        else:
            a, c, fc = c, d, fd
            d = a + GR * (b - a)
            fd = dark_noise_objective(raw, dark, d, square=params.square)
        evals += 1
        if abs(c - d) <= params.tol:
            return (a + b) / 2.0, evals


def golden_section_dark_scale(
    raw, dark, *, params: DarkOptimParams | None = None
) -> float:
    """Return the optimal dark scale ``k0`` (frozen card 38 §4 contract).

    The one-argument-search projection of
    :func:`golden_section_dark_scale_traced` — same core, evals discarded.
    """
    k0, _evals = golden_section_dark_scale_traced(raw, dark, params=params)
    return k0
