"""Non-linear display stretches with colour-ratio preservation.

Implements the two-stage pipeline the teacher's notes describe:

1.  Background neutralisation — match per-channel medians so the sky is
    neutral grey before any stretch (otherwise the stretch bakes the cast in).
2.  Colour-preserving stretch — the curve is evaluated **once** on the
    luminance ``L`` to get a per-pixel gain ``K = S(L) / L``; that single ``K``
    multiplies R, G and B.  Channel ratios (hue/saturation) are therefore
    locked; only intensity grows.  Stretching R/G/B independently drives every
    channel toward 1.0 (white) and is exactly what bleaches orange stars and
    red H-alpha into white blobs.

Stretches provided:

- ``ghs`` — Generalised Hyperbolic Stretch, normalised asinh curve with
  symmetry point ``SP`` (where the curve bends hardest, put near the sky
  level) and strength ``D``::

      S(x) = (asinh(D·(x-SP)) - asinh(D·(0-SP)))
           / (asinh(D·(1-SP)) - asinh(D·(0-SP)))

- ``asinh`` — classic screen transfer function ``arcsinh(a·L)/arcsinh(a)``.
- ``mtf`` — PixInsight/Siril midtones transfer function (legacy export path).

All functions are pure NumPy over float tiles; no C++ toolchain required.
NaN/Inf pixels pass through as NaN and are only materialised to 0 at the
final uint8 quantisation step.
"""

from __future__ import annotations

import warnings

import numpy as np

from astrostack.errors import StackError


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Perceived-brightness luminance (Rec.709) of an (H, W, 3) image."""
    rgb = np.asarray(rgb, dtype=np.float32)
    return (
        0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    ).astype(np.float32, copy=False)


def _sky_pedestal(finite: np.ndarray, n_bins: int = 256) -> float:
    """Sky level = mode (histogram peak) of the below-median pixels.

    Real-data finding (NGC 7293 chain C, 2026-10-31): stacks with large
    registration shifts carry black no-data borders (25 % of pixels at
    exactly 0).  The old estimator — the median of the below-median half —
    collapsed onto that border spike, returned a pedestal of 0 and left the
    light-pollution sky glow completely uncorrected (B/G background 1.43).
    The histogram MODE of the lower half sits on the sky hump itself; a
    lone zero/low spike at the bottom (no-data border) is skipped before
    taking the mode.  For a clean sky the lower half of a Gaussian hump is
    monotonically increasing, so the mode never sits in the bottom bin and
    the spike-skip never triggers.
    """
    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None
    fin_f32 = np.ascontiguousarray(finite, dtype=np.float32)
    if _rs is not None:
        med = float(_rs.median_mad_f32_rs(fin_f32)[0])
        lower = fin_f32[fin_f32 <= med]
        if lower.size == 0:
            return med
        lo = float(np.min(lower))
        if med - lo < 1e-6:
            return float(_rs.median_mad_f32_rs(np.ascontiguousarray(lower, dtype=np.float32))[0])
    else:
        med = float(np.median(finite))
        lower = finite[finite <= med]
        if lower.size == 0:
            return med
        lo = float(np.min(lower))
        if med - lo < 1e-6:
            return float(np.median(lower))
    hist, edges = np.histogram(lower, bins=n_bins, range=(lo, med))
    peak = int(np.argmax(hist))
    if peak == 0:
        # A no-data spike (exact-zero border) piles into the bottom bin.
        # Skip the descending leading run, then take the mode of the rest —
        # that is the sky hump.
        i = 0
        while i + 1 < n_bins and hist[i] > 2.0 * max(hist[i + 1], 1):
            i += 1
        if i + 1 < n_bins:
            peak = int(np.argmax(hist[i + 1:])) + i + 1
    return float(0.5 * (edges[peak] + edges[peak + 1]))


def background_neutralization(
    rgb: np.ndarray,
    *,
    clip_negative: bool = True,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Remove the per-channel sky pedestal (sky -> neutral grey).

    The sky level of each channel is the MODE of the below-median pixels
    (the peak of the sky hump, excluding stars/nebulosity and any black
    no-data borders from large registration shifts), and that pedestal is
    subtracted.  All channels are brought to ~0, so the sky is neutral grey
    *without* rescaling anything above it: channel ratios of stars and
    nebulosity are untouched.

    ``clip_negative=True`` (default, backward-compatible) clips the result
    at 0 — negative light does not exist, and keeping it would poison the
    luminance gain ``K = S(L)/L`` used by the GHS/asinh stretch paths and
    flip the sky's hue.  ``clip_negative=False`` (Siril float path) keeps
    the negative tail below the pedestal: on a high-gain MTF render the
    clipped floor otherwise lifts the whole sky into a grey plateau and
    compresses the faintest structure (measured on F50: with clip the
    rendered darkest sky sits at 0.12–0.20, without it at 0.08 and the
    cross-channel tint disappears).

    Narrowband note (dual-band / H-alpha): the band that carries the nebula
    (usually R) has a fat bright tail that drags a plain median upward, so a
    naive median pedestal would *subtract nebulosity as if it were sky* and
    bleach the red band out of existence.  The mode-of-sky-hump estimator
    keeps the pedestal on the sky hump, protecting the emission tail.
    """
    img = np.asarray(rgb, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {img.shape}.")
    pedestals: list[float] = []
    for channel in range(3):
        finite = img[..., channel][np.isfinite(img[..., channel])]
        if finite.size == 0:
            pedestals.append(0.0)
            continue
        pedestals.append(_sky_pedestal(finite))
    out = img.copy()
    for channel, pedestal in enumerate(pedestals):
        out[..., channel] -= pedestal
    if clip_negative:
        out = np.maximum(out, 0.0)
    return out.astype(np.float32, copy=False), (
        pedestals[0],
        pedestals[1],
        pedestals[2],
    )


def ghs_curve(
    x: np.ndarray,
    stretch_factor: float,
    symmetry_point: float,
) -> np.ndarray:
    """Normalised GHS curve mapping [0, 1] -> [0, 1]."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    d = float(stretch_factor)
    sp = float(symmetry_point)
    if not np.isfinite(d) or d <= 0:
        raise ValueError(f"stretch_factor D must be finite and > 0, got {stretch_factor!r}.")
    if not np.isfinite(sp) or not 0.0 <= sp <= 1.0:
        raise ValueError(f"symmetry point SP must be in [0, 1], got {symmetry_point!r}.")
    base = np.arcsinh(d * (0.0 - sp))
    norm = np.arcsinh(d * (1.0 - sp)) - base
    if norm == 0.0:
        raise ValueError(f"Degenerate GHS normalisation (D={d}, SP={sp}).")
    return ((np.arcsinh(d * (x - sp)) - base) / norm).astype(np.float64)


def asinh_curve(x: np.ndarray, stretch_factor: float = 10.0) -> np.ndarray:
    """Classic arcsinh screen transfer function on [0, 1]."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    a = float(stretch_factor)
    if not np.isfinite(a) or a <= 0:
        raise ValueError(f"stretch_factor must be finite and > 0, got {stretch_factor!r}.")
    return (np.arcsinh(a * x) / np.arcsinh(a)).astype(np.float64)


def ghs_payne_curve(
    x: np.ndarray,
    D: float,
    SP: float,
    b: float = 0.5,
    LP: float = 0.0,
    HP: float = 1.0,
    BP: float = 0.0,
) -> np.ndarray:
    """Siril PAYNE_NORMAL generalised hyperbolic stretch on [0, 1].

    Verbatim transcription of Siril ``src/filters/ght.c`` — ``GHTsetup``
    (B>0 and B==0 branches) and ``GHT`` evaluation: the curve is a
    piecewise inverse-power/exp kernel with linear shadow (below ``LP``)
    and highlight (above ``HP``) ramps, normalised so the tone at ``SP``
    sits at the curve's mid-contrast pivot.

    * ``D`` — stretch strength, (0, 10] (Siril GUI linear units).
    * ``SP`` — symmetry point in [0, 1] (sky/anchor position).
    * ``b`` — bias (concentration around SP), [0, 15]; ``b=0`` uses Siril's
      exp kernel, ``b>0`` the power kernel.  Negative b is rejected loudly —
      Siril's own validation (``command.c``) restricts B to [0, 15].
    * ``LP``/``HP`` — linear protection ramps: [0, SP] / [SP, 1].
      ``HP<1`` compresses the top so star cores keep detail (slope drops
      ~45% at HP=0.7 — card 37 §4); with ``HP=1`` the curve maps 1 -> 1.
    * ``BP`` — accepted for signature compatibility; Siril only applies it
      to the LINEAR type, so it is ignored here (documented, not silent).

    Degenerate normalisation (``q1 - q0 <= 0``) raises loudly — the power
    bases are positive on their segments by construction for validated
    inputs, so no NaN path exists.

    Reference: Siril GPLv3 ``ght.c`` (GHTsetup lines 60-141, GHT eval
    lines 279-346); GHS by D. Payne / M. Cranfield, Siril integration
    2022.  Measured anchors (card 37): y(0)=0, y(1)=1 at HP=1, y(SP)=
    0.2751, y(HP)=0.9322 for D=5, b=13, LP=0, SP=0.05, HP=0.7.
    """
    xin = np.asarray(x, dtype=np.float64)
    d = float(D)
    sp = float(SP)
    bb = float(b)
    lp = float(LP)
    hp = float(HP)
    if not np.isfinite(d) or d <= 0.0 or d > 10.0:
        raise ValueError(f"D must be in (0, 10], got {D!r}.")
    if not np.isfinite(bb) or not 0.0 <= bb <= 15.0:
        raise ValueError(f"b must be in [0, 15], got {b!r}.")
    if not np.isfinite(sp) or not 0.0 <= sp <= 1.0:
        raise ValueError(f"SP must be in [0, 1], got {SP!r}.")
    if not np.isfinite(lp) or not 0.0 <= lp <= sp:
        raise ValueError(f"LP must be in [0, SP], got {LP!r}.")
    if not np.isfinite(hp) or not sp <= hp <= 1.0:
        raise ValueError(f"HP must be in [SP, 1], got {HP!r}.")

    xin = np.maximum(xin, 0.0)  # GHT: fmaxf(0, (x - BP)/(1 - BP)), BP=0

    # Card 102: evaluate each curve segment ONLY on its own region — the
    # old code computed res1 and res2 (two pow/exp passes) over the whole
    # plane and then selected with np.where.  Elementwise expressions are
    # unchanged, so the values are bit-identical (pinned by the card-37
    # anchors), and NaN keeps its old path: every mask comparison is
    # False for NaN, so it lands in the tail branch a4 + b4*x = NaN.
    below_lp = xin < lp
    mid_lo = (~below_lp) & (xin < sp)
    mid_hi = (xin >= sp) & (xin < hp)
    x_lo = xin[mid_lo]
    x_hi = xin[mid_hi]

    if bb == 0.0:
        # B=0 exp kernel (ght.c GHTsetup B==0 branch).
        e_lp = float(np.exp(-d * (sp - lp)))
        q0 = e_lp - d * lp * e_lp
        e_hp = float(np.exp(-d * (hp - sp)))
        qwp = 2.0 - e_hp
        q1 = qwp + d * (1.0 - hp) * e_hp
        q = 1.0 / (q1 - q0)
        b1 = d * e_lp * q
        res1 = -q0 * q + q * np.exp(d * (x_lo - sp))
        res2 = (2.0 - q0) * q - q * np.exp(d * (sp - x_hi))
        a4 = (qwp - q0 - d * hp * e_hp) * q
        b4 = d * e_hp * q
    else:
        u_lp = 1.0 + d * bb * (sp - lp)
        u_hp = 1.0 + d * bb * (hp - sp)
        q_lp = float(u_lp ** (-1.0 / bb))
        q0 = q_lp - d * lp * float(u_lp ** (-(1.0 + bb) / bb))
        qwp = 2.0 - float(u_hp ** (-1.0 / bb))
        q1 = qwp + d * (1.0 - hp) * float(u_hp ** (-(1.0 + bb) / bb))
        denom = q1 - q0
        if not np.isfinite(denom) or denom <= 0.0:
            raise ValueError(
                f"Payne GHS degenerate normalisation (q1-q0={denom:.3g}) "
                f"for D={d}, b={bb}, SP={sp}, LP={lp}, HP={hp}."
            )
        q = 1.0 / denom
        b1 = d * float(u_lp ** (-(1.0 + bb) / bb)) * q
        # Direct PAYNE_NORMAL constants (ght.c B>0 branch) — NOT the
        # inverse-form set.  Bases are positive on their own segments by
        # construction (1 + D*b*(SP-x) >= 1, 1 + D*b*(x-SP) >= 1), so the
        # global pow warnings here are harmless; silence them.
        with np.errstate(invalid="ignore", divide="ignore"):
            res1 = -q0 * q + q * (1.0 + d * bb * sp - d * bb * x_lo) ** (-1.0 / bb)
            res2 = (2.0 - q0) * q - q * (1.0 - d * bb * sp + d * bb * x_hi) ** (-1.0 / bb)
        a4 = (
            (qwp - q0 - d * hp * float(u_hp ** (-(bb + 1.0) / bb))) * q
        )
        b4 = d * float(u_hp ** (-(bb + 1.0) / bb)) * q

    out = np.empty_like(xin)
    out[below_lp] = b1 * xin[below_lp]
    out[mid_lo] = res1
    out[mid_hi] = res2
    # xin >= hp AND NaN/anything-else lands here: a4 + b4*x reproduces the
    # old np.where's tail branch exactly (NaN -> NaN).
    tail = ~(below_lp | mid_lo | mid_hi)
    out[tail] = a4 + b4 * xin[tail]
    return out.astype(np.float64)


def rgb_blend_clip(
    rgb: np.ndarray,
    sf: np.ndarray,
    tf: np.ndarray,
    amount: float = 1.0,
) -> np.ndarray:
    """Siril RGBBLEND clipping: ``k*sf + (1-k)*tf`` with the largest
    ``k`` in [0, 1] keeping every channel <= 1.

    ``sf`` is the luminance-gain stretch result (colour-ratio preserving),
    ``tf`` the per-channel stretch.  Where a channel would clip, the blend
    pulls it down toward the per-channel curve instead of hard-clipping —
    this is what prevents colour fringes around nearly-saturated stars
    (Siril docs §clipping modes; default mode there).  When nothing clips,
    ``k=1`` and the output equals ``sf`` (equivalent to plain clip).

    Per pixel: upper bounds come from channels with ``sf > tf``
    (k <= (1 - tf)/(sf - tf)); lower bounds from ``tf > sf`` channels
    (k >= (tf - 1)/(tf - sf)); k = clip(min_upper, 0, 1) and must satisfy
    the lower bound or the blend is infeasible (raise — never silently
    clamp).

    Reference: Siril ``stretching.rst`` RGBBLEND; card 37 §2.5.
    """
    rgb_a = np.asarray(rgb, dtype=np.float64)
    sf_a = np.asarray(sf, dtype=np.float64)
    tf_a = np.asarray(tf, dtype=np.float64)
    if rgb_a.shape != sf_a.shape or rgb_a.shape != tf_a.shape:
        raise ValueError(
            f"rgb/sf/tf must share shape, got {rgb_a.shape}, "
            f"{sf_a.shape}, {tf_a.shape}."
        )
    if rgb_a.shape[-1] != 3:
        raise ValueError(f"Expected RGB (…, 3), got {rgb_a.shape}.")
    if not np.isfinite(amount) or not 0.0 <= amount <= 1.0:
        raise ValueError(f"amount must be in [0, 1], got {amount!r}.")

    denom = sf_a - tf_a
    with np.errstate(divide="ignore", invalid="ignore"):
        upper = np.where(denom > 1e-12, (1.0 - tf_a) / denom, np.inf)
        lower = np.where(denom < -1e-12, (tf_a - 1.0) / (tf_a - sf_a), -np.inf)
    k = np.minimum(upper.min(axis=-1), 1.0)
    k = np.maximum(k, lower.max(axis=-1))
    if np.any(k > 1.0 + 1e-12):
        raise ValueError(
            "RGB-blend infeasible: no k keeps all channels <= 1 "
            "(per-channel stretch exceeds the gain path at every blend)."
        )
    k = np.clip(k, 0.0, 1.0)
    k = amount * k + (1.0 - amount)
    return (k[..., None] * sf_a + (1.0 - k[..., None]) * tf_a).astype(np.float64)


def neutralize_chain(
    rgb: np.ndarray,
    scnr_amount: float = 0.5,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Default display neutralizing chain (item 27): SCNR -> neutralize.

    Order follows Siril/PixInsight canon: SCNR (green-cast removal) first on
    the linear data — it only ever lowers G, so running it before the
    pedestal subtraction lets the subsequent neutralization place the sky at
    ~0 on the corrected channels; a second neutralization after SCNR is
    numerically redundant (measurably identical up to clip/rounding).
    Neutralization keeps the negative tail (``clip_negative=False``): on a
    high-gain MTF render a hard floor at 0 lifts the rendered sky into a
    grey plateau and leaves a cross-channel tint (measured on F50: clipped
    chain renders sky at 0.12–0.20 with B/G mismatch; no-clip at ~0.08,
    balanced).  Returns ``(rgb, pedestals)`` of the single neutralization.
    """
    img = np.asarray(rgb, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {img.shape}.")
    if scnr_amount:
        img = scnr_green(img, amount=scnr_amount)
    out, pedestals = background_neutralization(img, clip_negative=False)
    return out, pedestals


def mtf_curve(x: np.ndarray, midtones: float = 0.18) -> np.ndarray:
    """PixInsight/Siril midtones transfer function on [0, 1]."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    mid = float(np.clip(midtones, 1e-6, 1.0 - 1e-6))
    num = (mid - 1.0) * x
    den = (2.0 * mid - 1.0) * x - mid
    return np.clip(num / np.where(np.abs(den) < 1e-9, 1e-9, den), 0.0, 1.0)


def _shared_normalise(
    image: np.ndarray,
    shadows_percentile: float,
    highlights_percentile: float = 99.9,
    lo_value: float | None = None,
    hi_value: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Normalise RGB/grey to [0, 1] with ONE limit pair from the luminance.

    Per-channel limits are what bleach colour (each channel stretched to fill
    [0, 1] independently -> everything tends to white).  Limits come from the
    luminance histogram so channel ratios survive.  ``lo_value``/``hi_value``
    override the percentile-derived pair (used by the ASIF auto mode, which
    derives its black point from median - 2.8*sigma_MAD instead).
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 2:
        samples = img[np.isfinite(img)]
    elif img.ndim == 3 and img.shape[2] == 3:
        lum = luminance(np.where(np.isfinite(img), img, np.nan))
        samples = lum[np.isfinite(lum)]
    else:
        raise ValueError(f"Expected (H, W) or (H, W, 3), got {img.shape}.")
    if samples.size == 0:
        raise ValueError("No finite pixels to stretch.")
    lo = (
        float(lo_value)
        if lo_value is not None
        else float(np.percentile(samples, shadows_percentile))
    )
    hi = (
        float(hi_value)
        if hi_value is not None
        else float(np.percentile(samples, highlights_percentile))
    )
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(samples))
        hi = float(np.max(samples))
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32), lo, hi


def _curve_lut_eval(fn, x: np.ndarray, *, grid_n: int = 16384) -> np.ndarray:
    """Evaluate a 1-D curve through a sampled LUT (card 135).

    PREVIEW CONTRACT (user decision 2026-11-23): the 8-bit JPEG/PNG
    export may differ from the exact curve by at most 1/255 — invisible
    after quantisation and irrelevant to any science metric — while the
    FITS outputs never use this path (they are written from the
    processed arrays, not through a stretch).  A 16384-point grid with
    linear interpolation delivers that bound with room to spare (pinned
    in ``tests/test_export_lut_preview.py``); the exact element-wise
    curve remains the default everywhere else.
    """
    x_arr = np.asarray(x, dtype=np.float32)
    finite = np.isfinite(x_arr)
    hi = 1.0
    if finite.any():
        hi = max(1.0, float(np.nanmax(x_arr)))
    grid = np.linspace(0.0, hi, int(grid_n), dtype=np.float64)
    vals = np.asarray(fn(grid), dtype=np.float64)
    out = np.interp(np.where(finite, x_arr, 0.0), grid, vals)
    return np.where(finite, out, np.nan)


def color_preserving_stretch(
    image: np.ndarray,
    method: str = "ghs",
    shadows_percentile: float = 3.0,
    highlights_percentile: float = 99.9,
    stretch_factor: float = 5.0,
    symmetry_point: float = 0.05,
    midtones: float = 0.18,
    neutralize: bool = True,
    shadows_value: float | None = None,
    highlights_value: float | None = None,
    ghs_b: float | None = None,
    ghs_lp: float = 0.0,
    ghs_hp: float = 1.0,
    rgb_blend: bool = False,
    curve_lut: bool = False,
) -> np.ndarray:
    """Stretch to [0, 1] float, preserving colour ratios.

    ``curve_lut`` (card 135, PREVIEW-ONLY contract): evaluate the curve
    through :func:`_curve_lut_eval` instead of the exact element-wise
    form — the 8-bit JPEG/PNG export path uses it; every FITS output and
    every measured path keeps the exact curve.

    ``method`` is ``"ghs"`` | ``"asinh"`` | ``"mtf"``.  The curve is applied
    to the luminance only; per-pixel gain ``K = S(L)/L`` rescales RGB.
    Grey (H, W) input returns a grey (H, W) stretch.

    Optional Payne GHS (item 21, card 37): when ``ghs_b`` is not None and
    ``method == "ghs"``, the luminance curve is Siril's PAYNE_NORMAL
    generalised hyperbolic stretch with bias/shadow/highlight protection
    (``ghs_payne_curve``) instead of the legacy modified-asinh wrapper.
    ``rgb_blend=True`` then blends the per-channel stretch (Siril
    RGBBLEND) so saturated star cores do not fringe colour.
    """
    img = np.asarray(image, dtype=np.float32)
    mono = img.ndim == 2
    if mono:
        rgb = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 3:
        rgb = img
    else:
        raise ValueError(f"Expected (H, W) or (H, W, 3), got {img.shape}.")

    payne = method == "ghs" and ghs_b is not None
    if ghs_b is not None and method != "ghs":
        raise ValueError(
            f"ghs_b is only meaningful with method='ghs', got {method!r}."
        )

    if neutralize:
        rgb, _ = background_neutralization(np.where(np.isfinite(rgb), rgb, np.nan))

    if shadows_value is not None or highlights_value is not None:
        # Explicit override limits must be sane — the downstream fallback to
        # min/max is intended for the *derived* percentile pair, not for
        # caller-supplied values.  A degenerate pair would otherwise change
        # normalization semantics silently (digest 48 A8).
        lo_in = shadows_value if shadows_value is not None else 0.0
        hi_in = highlights_value if highlights_value is not None else 1.0
        if not np.isfinite(lo_in) or not np.isfinite(hi_in) or hi_in <= lo_in:
            raise ValueError(
                f"Invalid shadow/highlight value pair "
                f"({shadows_value}, {highlights_value}): limits must be "
                f"finite and strictly increasing."
            )

    normed, _, _ = _shared_normalise(
        rgb, shadows_percentile, highlights_percentile,
        lo_value=shadows_value, hi_value=highlights_value,
    )
    lum = luminance(np.where(np.isfinite(normed), normed, 0.0))

    if payne:
        _curve = lambda t: ghs_payne_curve(   # noqa: E731
            t, stretch_factor, symmetry_point,
            b=ghs_b, LP=ghs_lp, HP=ghs_hp)
    elif method == "ghs":
        _curve = lambda t: ghs_curve(t, stretch_factor, symmetry_point)  # noqa: E731
    elif method == "asinh":
        _curve = lambda t: asinh_curve(t, stretch_factor)  # noqa: E731
    elif method == "mtf":
        _curve = lambda t: mtf_curve(t, midtones)  # noqa: E731
    else:
        raise ValueError(f"Unknown stretch method: {method!r}.")
    if curve_lut:
        stretched_lum = _curve_lut_eval(_curve, lum)
    else:
        stretched_lum = _curve(lum)

    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(lum > 1e-9, stretched_lum / np.maximum(lum, 1e-9), 0.0)
    out = np.clip(normed * gain[..., None], 0.0, 1.0).astype(np.float32)
    if payne and rgb_blend:
        # Siril RGBBLEND: blend the luminance-gain result with the
        # per-channel stretch so saturated cores do not fringe colour.
        per_channel = np.empty_like(out)
        for c in range(3):
            if curve_lut:
                per_channel[..., c] = _curve_lut_eval(_curve, normed[..., c])
            else:
                per_channel[..., c] = _curve(normed[..., c])
        out = np.clip(
            rgb_blend_clip(out, out, per_channel), 0.0, 1.0
        ).astype(np.float32)
    out[~np.isfinite(out)] = 0.0
    if mono:
        return luminance(out)
    return out


def _quantize_uint8(stretched: np.ndarray, *, source: str = "stretch") -> np.ndarray:
    """Quantise a stretched array to uint8 without hiding non-finite pixels.

    NaN/Inf used to become 0 through the uint8 cast, so an all-NaN stack
    exported as a black image with exit code 0.  Now an all-non-finite
    image raises, and a partial one is counted + warned before zeroing.
    """
    arr = np.asarray(stretched, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        raise StackError(
            f"{source}: every pixel is non-finite (NaN/Inf); refusing to " 
            "write a black image."
        )
    if not finite.all():
        missing = int(arr.size - int(finite.sum()))
        warnings.warn(
            f"{source}: {missing} non-finite pixel(s) set to 0; " 
            "check coverage/rejection before publishing.",
            RuntimeWarning,
            stacklevel=3,
        )
        arr = np.where(finite, arr, 0.0)
    return np.rint(np.clip(arr * 255.0, 0.0, 255.0)).astype(np.uint8)


def stretch_to_8bit(
    image: np.ndarray,
    method: str = "ghs",
    shadows_percentile: float = 3.0,
    stretch_factor: float = 5.0,
    symmetry_point: float | None = None,
    midtones: float = 0.18,
    neutralize: bool = True,
    ghs_b: float | None = None,
    ghs_lp: float = 0.0,
    ghs_hp: float = 1.0,
    rgb_blend: bool = False,
) -> np.ndarray:
    """Colour-preserving stretch quantised to uint8 (H, W[, 3]).

    ``symmetry_point`` defaults to ``None``: for GHS it is estimated from
    the sky level (median of luminance), matching ``export.stretch_to_8bit``.
    Pass an explicit float (e.g. ``0.05``) for the legacy fixed point.
    """
    img = np.asarray(image, dtype=np.float32)
    if not np.isfinite(img).any():
        raise StackError(
            "stretch.stretch_to_8bit: every pixel is non-finite (NaN/Inf); " 
            "refusing to write a black image."
        )
    if method == "auto_ghs":
        work = img
        if neutralize and work.ndim == 3 and work.shape[2] == 3:
            work, _ = background_neutralization(work, clip_negative=False)
        return _quantize_uint8(
            auto_ghs_stretch(work),
            source="stretch.stretch_to_8bit",
        )
    sp = symmetry_point
    if method == "ghs" and sp is None:
        lum = img if img.ndim == 2 else luminance(
            np.where(np.isfinite(img), img, np.nan)
        )
        finite = lum[np.isfinite(lum)]
        lo = float(np.percentile(finite, shadows_percentile))
        hi = float(np.percentile(finite, 99.9))
        med = float(np.median(finite))
        sp = (
            float(np.clip((med - lo) / (hi - lo), 0.01, 0.5))
            if hi > lo
            else 0.05
        )
    stretched = color_preserving_stretch(
        image,
        method=method,
        shadows_percentile=shadows_percentile,
        stretch_factor=stretch_factor,
        symmetry_point=0.05 if sp is None else sp,
        midtones=midtones,
        neutralize=neutralize,
        ghs_b=ghs_b,
        ghs_lp=ghs_lp,
        ghs_hp=ghs_hp,
        rgb_blend=rgb_blend,
    )
    return _quantize_uint8(stretched, source="stretch.stretch_to_8bit")


__all__ = [
    "luminance",
    "background_neutralization",
    "neutralize_chain",
    "ghs_curve",
    "ghs_payne_curve",
    "rgb_blend_clip",
    "asinh_curve",
    "mtf_curve",
    "color_preserving_stretch",
    "AutoGHSParams",
    "auto_ghs_params",
    "auto_ghs_stretch",
    "stretch_to_8bit",
]


def scnr_green(rgb: np.ndarray, amount: float = 0.6, *, mode: str = "min",
               protect: np.ndarray | None = None) -> np.ndarray:
    """FITS-level green reduction (Siril SCNR): blend G toward a neutral value.

    ``amount`` in [0, 1]: 0 = off, 1 = full clamp ``G = neutral`` per pixel.
    Removes the green cast light-pollution leaves in broadband stacks
    (skyglow is strongest in G for most sensors).  Display-agnostic:
    operates on the linear array, before any stretch.

    ``mode`` picks the neutral value the green is pulled toward (card 145,
    the user's B6 audit — the old ``min(R, B)`` is the most aggressive of
    the three and measured to push the sky's G/R BELOW 1, i.e. it trades a
    green cast for a magenta one):

    * ``"min"`` — ``m = min(R, B)``  (legacy; aggressive)
    * ``"average"`` — ``m = (R + B) / 2``  (Siril "Average Neutral")
    * ``"max"`` — ``m = max(R, B)``  ("Maximum Neutral"; safe for emission:
      where [O III] makes B the brightest channel, ``min(G, m) = G`` and the
      nebula is untouched — measured: 0 % G loss in the Helix core vs 26.7 %
      with ``min``)

    ``protect`` (optional float mask in [0, 1], 1 = real signal) scales the
    correction: protected pixels get ``amount * (1 - protect)`` — the same
    protect mask the guided pass builds (Gaia stars + photon-recurrence
    detections), so SCNR cannot eat emission it was never meant to touch.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"Expected RGB (H, W, 3), got {rgb.shape}.")
    if not 0.0 <= amount <= 1.0:
        raise ValueError(f"amount must be in [0, 1], got {amount!r}.")
    if mode not in ("min", "average", "max"):
        raise ValueError(f"mode must be min/average/max, got {mode!r}.")
    out = rgb.copy()
    if mode == "min":
        neutral = np.minimum(out[..., 0], out[..., 2])
    elif mode == "average":
        neutral = 0.5 * (out[..., 0] + out[..., 2])
    else:
        neutral = np.maximum(out[..., 0], out[..., 2])
    if protect is None:
        a = amount
    else:
        p = np.clip(np.asarray(protect, dtype=np.float32), 0.0, 1.0)
        if p.shape != out.shape[:2]:
            raise ValueError(
                f"protect must match the image shape {out.shape[:2]}, "
                f"got {p.shape}.")
        a = amount * (1.0 - p)
    out[..., 1] = (
        out[..., 1] * (1.0 - a) + np.minimum(out[..., 1], neutral) * a
    ).astype(np.float32)
    return out


def chroma_denoise_mid(
    rgb: np.ndarray,
    *,
    sigma_px: float = 24.0,
    strength: float = 1.0,
    snr_k: float = 2.0,
    feather_px: float = 2.0,
) -> np.ndarray:
    """Medium-scale chroma denoise in a LINEAR opponent split (card 149).

    The leopard-spot sky (red/blue patches at ~15-40 px) survives both the
    local_bayes denoise (which is a luminance/high-frequency filter) and the
    coarse-grid ``flatten_background_chroma`` (which only removes the 100-500
    px field).  This step filters the CHROMA at the mid scale only.

    Three hard constraints from the user (2026-11-24), each enforced here:

    1. **Linear split, never CIE Lab.**  The data is signed linear float32
       (the sky sits at ~0 with a negative half); Lab's cube root and its
       thresholding break there.  The split is the linear BT.601 matrix:
       ``Y = 0.299R + 0.587G + 0.114B``, ``Cb = (B - Y)/1.772``,
       ``Cr = (R - Y)/1.402`` — invertible, no nonlinearity.
    2. **The luminance is invariant.**  Only Cb/Cr are filtered; the inverse
       transform (``R' = Y + 1.402Cr'``, ``B' = Y + 1.772Cb'``, ``G'`` solved
       from Y) is Y-preserving by construction, and the residual is pushed
       back into G so ``Y(R',G',B')`` matches the input Y to float32
       rounding.  The star FWHM therefore cannot move.
    3. **The nebula's colour boundaries are protected, not just star cores.**
       The mask is a feathered luminance-SNR ramp: full strength only where
       ``Y_smooth <= k * sigma_Y`` (the dark sky), fading out over
       ``feather_px`` as the [O III] core, the H-alpha shell or a star halo
       rises above the noise — so the filter cannot bleed the red shell into
       the teal core.

    Defaults are the A/B-accepted point (card 149, real 20-frame Helix LP
    finish artifact): ``sigma_px=24, snr_k=2.0, feather_px=2.0`` passed all
    three of the user's gates -- luminance FWHM 0.000 % (max |dY| = 1e-3
    ADU), mid-band (32-100 px) sky-chroma RMS down 61 %/66 % (R-G / B-G),
    nebula colour ratios within +1.04 % (core) and -0.53 % (shell).
    ``strength`` in [0, 1].
    """
    import numpy as _np
    from scipy import ndimage as _ndi

    img = _np.asarray(rgb, dtype=_np.float32)
    if img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError(f"Expected RGB (H, W, 3), got {img.shape}.")
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength!r}.")
    if strength == 0.0:
        return img.copy()
    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None

    if _rs is not None:
        img_c = _np.ascontiguousarray(img, dtype=_np.float32)
        Y, Cb, Cr, finite = _rs.rgb_to_ycbcr_bt601_rs(img_c)
    else:
        R, G, B = img[..., 0], img[..., 1], img[..., 2]
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        Cb = (B - Y) / 1.772
        Cr = (R - Y) / 1.402
        finite = _np.isfinite(Y)

    def _gauss(arr: np.ndarray, sig: float) -> np.ndarray:
        if sig <= 0.0:
            return arr
        try:
            import cv2 as _cv2

            return _cv2.GaussianBlur(
                arr, (0, 0), float(sig), borderType=_cv2.BORDER_REFLECT101
            )
        except Exception:
            return _ndi.gaussian_filter(arr, float(sig))

    # (3) the feathered SNR protect ramp
    all_fin = bool(_np.all(finite))
    y_fill = Y if all_fin else _np.where(finite, Y, 0.0).astype(_np.float32)
    y_smooth = _gauss(y_fill, 2.0)
    y_hp = y_fill - _gauss(y_fill, 8.0)
    if _rs is not None:
        _y_ref, _sig_g = _rs.median_mad_f32_rs(Y)
        y_ref = float(_y_ref) if _np.isfinite(_y_ref) else 0.0
        sigma_global = float(_sig_g) if _np.isfinite(_sig_g) else 0.0
        _yhp_arg = y_hp if all_fin else _np.ascontiguousarray(_np.where(finite, y_hp, _np.nan), dtype=_np.float32)
        _, _sig_hp = _rs.median_mad_f32_rs(_yhp_arg)
        sigma_hp = float(_sig_hp) if _np.isfinite(_sig_hp) else 0.0
    else:
        ys = Y[finite]
        y_ref = float(_np.median(ys)) if ys.size else 0.0
        sigma_global = (1.4826 * float(_np.median(_np.abs(ys - _np.median(ys))))
                        if ys.size else 0.0)
        y_hp_fin = y_hp[finite]
        sigma_hp = (1.4826 * float(_np.median(_np.abs(y_hp_fin - _np.median(y_hp_fin))))
                    if y_hp_fin.size else 0.0)
    sigma_y = min(sigma_global, sigma_hp) if sigma_hp > 0 else sigma_global
    if sigma_y > 0:
        ramp = ((y_smooth - y_ref) - snr_k * sigma_y) / max(
            feather_px * sigma_y, 1e-6)
        protect = _np.clip(ramp, 0.0, 1.0).astype(_np.float32)
    else:
        protect = _np.ones(Y.shape, dtype=_np.float32)
    w = (float(strength) * (1.0 - protect)).astype(_np.float32)

    weight_map = (1.0 - protect if all_fin else _np.where(finite, 1.0 - protect, 0.0)).astype(_np.float32)
    cb_safe = Cb if all_fin else _np.where(finite, Cb, 0.0).astype(_np.float32)
    cr_safe = Cr if all_fin else _np.where(finite, Cr, 0.0).astype(_np.float32)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=3) as _pool:
        _f_den = _pool.submit(_gauss, weight_map, sigma_px)
        _f_cb = _pool.submit(_gauss, cb_safe * weight_map, sigma_px)
        _f_cr = _pool.submit(_gauss, cr_safe * weight_map, sigma_px)
        denom = _f_den.result()
        _den_safe = _np.maximum(denom, 1e-6)
        _m = denom > 1e-6
        Cb_low = _np.where(_m, _f_cb.result() / _den_safe, cb_safe).astype(_np.float32)
        Cr_low = _np.where(_m, _f_cr.result() / _den_safe, cr_safe).astype(_np.float32)

    if _rs is not None:
        return _rs.ycbcr_blend_to_rgb_rs(
            img_c,
            Y,
            _np.ascontiguousarray(cb_safe, dtype=_np.float32),
            _np.ascontiguousarray(cr_safe, dtype=_np.float32),
            _np.ascontiguousarray(Cb_low, dtype=_np.float32),
            _np.ascontiguousarray(Cr_low, dtype=_np.float32),
            _np.ascontiguousarray(w, dtype=_np.float32),
            finite,
        )

    Cb2 = (Cb * (1.0 - w) + Cb_low * w).astype(_np.float32)
    Cr2 = (Cr * (1.0 - w) + Cr_low * w).astype(_np.float32)
    R2 = Y + 1.402 * Cr2
    B2 = Y + 1.772 * Cb2
    G2 = (Y - 0.299 * R2 - 0.114 * B2) / 0.587
    y_back = 0.299 * R2 + 0.587 * G2 + 0.114 * B2
    G2 = G2 + (Y - y_back) / 0.587
    out = _np.stack([R2, G2, B2], axis=-1).astype(_np.float32)
    return out


def denoise_nebula_chroma_fine(
    rgb: np.ndarray,
    star_protect: np.ndarray | None = None,
    *,
    sigma_px: float = 3.5,
    strength: float = 0.72,
    transition_sigma_px: float = 8.5,
    transition_strength: float = 0.65,
) -> np.ndarray:
    """Suppress mid-fine (4-10 px) chroma speckles inside nebula/signal regions
    and bridge the 2-5 sigma transition halo between ``chroma_denoise_mid`` and
    bright emission cores.

    Uses the exact same BT.601 linear opponent split and Y-invariant residual
    push-back as :func:`chroma_denoise_mid` so luminance structure, filaments,
    and stellar FWHM remain untouched.  Normalized convolution over
    ``1 - clip(1.5 * star_protect, 0, 1)`` keeps star cores and star hues
    isolated while cleaning localized purple/yellow color blotches inside
    extended emission (e.g. Helix H-alpha shell and OIII core).
    """
    import numpy as _np
    from scipy import ndimage as _ndi

    img = _np.asarray(rgb, dtype=_np.float32)
    if img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError(f"Expected RGB (H, W, 3), got {img.shape}.")
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength!r}.")
    if not 0.0 <= transition_strength <= 1.0:
        raise ValueError(f"transition_strength must be in [0, 1], got {transition_strength!r}.")
    if (strength == 0.0 or sigma_px <= 0.0) and (transition_strength == 0.0 or transition_sigma_px <= 0.0):
        return img.copy()

    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None

    if _rs is not None:
        img_c = _np.ascontiguousarray(img, dtype=_np.float32)
        Y, Cb, Cr, finite = _rs.rgb_to_ycbcr_bt601_rs(img_c)
    else:
        R, G, B = img[..., 0], img[..., 1], img[..., 2]
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        Cb = (B - Y) / 1.772
        Cr = (R - Y) / 1.402
        finite = _np.isfinite(Y)

    if star_protect is None:
        from astrostack.ai.alcyone_v10 import compute_soft_star_protect_mask

        star_a = compute_soft_star_protect_mask(Y)
    else:
        star_a = _np.asarray(star_protect, dtype=_np.float32)

    all_fin = bool(_np.all(finite))
    prot_base = _np.clip(1.0 - 1.5 * star_a, 0.0, 1.0).astype(_np.float32)
    prot_w = prot_base if all_fin else _np.where(finite, prot_base, 0.0).astype(_np.float32)

    def _gauss(arr: np.ndarray, sig: float) -> np.ndarray:
        try:
            import cv2 as _cv2

            return _cv2.GaussianBlur(arr, (0, 0), float(sig), borderType=_cv2.BORDER_REFLECT101)
        except Exception:
            return _ndi.gaussian_filter(arr, float(sig))

    cb_in = Cb if all_fin else _np.where(finite, Cb, 0.0).astype(_np.float32)
    cr_in = Cr if all_fin else _np.where(finite, Cr, 0.0).astype(_np.float32)
    Cb2, Cr2 = cb_in, cr_in

    from concurrent.futures import ThreadPoolExecutor

    # Stage 1: bridge the 2-5 sigma transition halo (~8-15 px chroma waves)
    # where chroma_denoise_mid (snr_k=2.0, feather_px=2.0) ramps down.
    if transition_strength > 0.0 and transition_sigma_px > 0.0 and finite.any():
        y_fill = Y if all_fin else _np.where(finite, Y, 0.0).astype(_np.float32)
        y_sm = _gauss(y_fill, 2.0)
        y_hp = y_fill - _gauss(y_fill, 8.0)
        if _rs is not None:
            _y_med, _sig_g = _rs.median_mad_f32_rs(Y)
            y_med = float(_y_med) if _np.isfinite(_y_med) else 0.0
            sig_g = float(_sig_g) if _np.isfinite(_sig_g) else 0.0
            _yhp_arg = y_hp if all_fin else _np.ascontiguousarray(_np.where(finite, y_hp, _np.nan), dtype=_np.float32)
            _, _sig_hp = _rs.median_mad_f32_rs(_yhp_arg)
            sig_hp = float(_sig_hp) if _np.isfinite(_sig_hp) else 0.0
        else:
            ys = Y[finite]
            y_med = float(_np.median(ys))
            sig_g = 1.4826 * float(_np.median(_np.abs(ys - y_med)))
            y_hp_fin = y_hp[finite]
            sig_hp = 1.4826 * float(_np.median(_np.abs(y_hp_fin - _np.median(y_hp_fin))))
        sig_y = min(sig_g, sig_hp) if sig_hp > 0 else sig_g
        if sig_y > 0.0:
            snr_map = (y_sm - y_med) / max(sig_y, 1e-6)
            trans_w = _np.exp(-0.5 * ((snr_map - 3.2) / 1.8) ** 2).astype(_np.float32) * prot_w
            w_t = float(transition_strength) * trans_w
            with ThreadPoolExecutor(max_workers=3) as _pool:
                _f_dt = _pool.submit(_gauss, prot_w, transition_sigma_px)
                _f_cbt = _pool.submit(_gauss, Cb2 * prot_w, transition_sigma_px)
                _f_crt = _pool.submit(_gauss, Cr2 * prot_w, transition_sigma_px)
                den_t = _f_dt.result()
                den_t_safe = _np.maximum(den_t, 1e-6)
                ok_t = den_t > 1e-6
                cb_t = _np.where(ok_t, _f_cbt.result() / den_t_safe, Cb2)
                cr_t = _np.where(ok_t, _f_crt.result() / den_t_safe, Cr2)
            Cb2 = (Cb2 * (1.0 - w_t) + cb_t * w_t).astype(_np.float32)
            Cr2 = (Cr2 * (1.0 - w_t) + cr_t * w_t).astype(_np.float32)

    # Stage 2: fine interior nebula speckle smooth (~3.5 px)
    if strength > 0.0 and sigma_px > 0.0:
        w = (float(strength) * prot_w).astype(_np.float32)
        with ThreadPoolExecutor(max_workers=3) as _pool:
            _f_d2 = _pool.submit(_gauss, prot_w, sigma_px)
            _f_cb2 = _pool.submit(_gauss, Cb2 * prot_w, sigma_px)
            _f_cr2 = _pool.submit(_gauss, Cr2 * prot_w, sigma_px)
            denom = _f_d2.result()
            den_safe = _np.maximum(denom, 1e-6)
            valid_conv = denom > 1e-6
            cb_l = _np.where(valid_conv, _f_cb2.result() / den_safe, Cb2).astype(_np.float32)
            cr_l = _np.where(valid_conv, _f_cr2.result() / den_safe, Cr2).astype(_np.float32)
    else:
        w = _np.zeros_like(Y, dtype=_np.float32)
        cb_l, cr_l = Cb2, Cr2

    if _rs is not None:
        return _rs.ycbcr_blend_to_rgb_rs(
            img_c,
            Y,
            _np.ascontiguousarray(Cb2, dtype=_np.float32),
            _np.ascontiguousarray(Cr2, dtype=_np.float32),
            _np.ascontiguousarray(cb_l, dtype=_np.float32),
            _np.ascontiguousarray(cr_l, dtype=_np.float32),
            _np.ascontiguousarray(w, dtype=_np.float32),
            finite,
        )

    Cb2 = (Cb2 * (1.0 - w) + cb_l * w).astype(_np.float32)
    Cr2 = (Cr2 * (1.0 - w) + cr_l * w).astype(_np.float32)
    R2 = Y + 1.402 * Cr2
    B2 = Y + 1.772 * Cb2
    G2 = (Y - 0.299 * R2 - 0.114 * B2) / 0.587
    y_back = 0.299 * R2 + 0.587 * G2 + 0.114 * B2
    G2 = G2 + (Y - y_back) / 0.587
    out = _np.stack([R2, G2, B2], axis=-1).astype(_np.float32)
    if not finite.all():
        out[~finite] = img[~finite]
    return out


def flatten_background_chroma(
    rgb: np.ndarray,
    tile: int = 128,
    order: int = 1,
    *,
    include_edges: bool = False,
    memo=None,
) -> tuple[np.ndarray, dict]:
    """Remove the LARGE-SCALE chroma field from the sky background.

    Post-neutralization backgrounds still show purple/green mottling at
    100-500 px scales (measured ~1 ADU tile-to-tile on a 48-frame stack —
    visible after the 20-40x display stretch even though it is invisible
    in the linear data).  A gaussian cannot touch variation this broad.

    Method: median R-G and B-G are sampled per background tile (tiles
    dominated by below-median-luminance pixels, i.e. sky — nebula and
    stars are excluded so REAL colour is never flattened), a low-order
    polynomial surface is robustly fitted per chroma channel, and the
    surface is subtracted from R and B.  Small-scale colour (stars,
    nebula) is untouched by construction — only the smooth field goes.

    Returns (rgb, info dict with the fit rms before/after).
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    h, w, _ = rgb.shape
    lum = (memo.luma(rgb) if memo is not None
           else 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
    # Background-only, but NOT the clipped-at-0 floor: neutralization
    # clamps negatives to exactly 0, so the dimmest half carries no chroma
    # information at all (tile medians there are identically 0).  The
    # chroma field lives in the P10-P60 band — sky, above the clip.
    # Card 96: percentiles over the FINITE samples — one NaN pixel used to
    # poison p10/p60 to NaN and the sky mask went all-False, silently
    # disabling the flatten (S22: NaN is a state, not a value).  For
    # NaN-free data `lum[np.isfinite(lum)]` is the same multiset, so the
    # values are bit-identical — pinned by tests/test_chroma_flatten_hoist.py.
    finite_mask = memo.finite(lum) if memo is not None else np.isfinite(lum)
    lum_finite = lum[finite_mask]
    if lum_finite.size == 0:
        return rgb, {"tiles": 0, "status": "no finite luminance"}
    p10, p60 = np.percentile(lum_finite, [10, 60])
    sky = (lum < p60) & (lum > p10)

    # Card 96: the two chroma-difference planes ONCE — the old loop
    # evaluated `(rgb[..., 0] - rgb[..., 1])[sl][m]` per tile, i.e. a full
    # 8.3 Mpx subtraction for every one of ~131 tiles (~2.2 G ops, 3.1 s
    # of the finish chain).  Elementwise subtractions are order-free, so
    # hoisting is bit-exact — pinned against the verbatim old expression
    # in tests/test_chroma_flatten_hoist.py.
    rg_plane = rgb[..., 0] - rgb[..., 1]
    bg_plane = rgb[..., 2] - rgb[..., 1]

    xs, ys, samples_rg, samples_bg = [], [], [], []
    nty = -(-h // tile) if include_edges else (h // tile)
    ntx = -(-w // tile) if include_edges else (w // tile)
    for iy in range(nty):
        y0 = iy * tile
        y1 = min(h, (iy + 1) * tile) if include_edges else (iy + 1) * tile
        for ix in range(ntx):
            x0 = ix * tile
            x1 = min(w, (ix + 1) * tile) if include_edges else (ix + 1) * tile
            if y1 <= y0 or x1 <= x0:
                continue
            sl = (slice(y0, y1), slice(x0, x1))
            m = sky[sl]
            if m.mean() < 0.5:
                continue  # nebula/star-dominated tile — skip, protect colour
            rg = float(np.median(rg_plane[sl][m]))
            bg = float(np.median(bg_plane[sl][m]))
            if include_edges:
                xs.append(0.5 * (x0 + x1))
                ys.append(0.5 * (y0 + y1))
            else:
                xs.append((ix + 0.5) * tile)
                ys.append((iy + 0.5) * tile)
            samples_rg.append(rg)
            samples_bg.append(bg)
    info = {"tiles": len(xs)}
    min_pts = 10 if order >= 3 else 6
    if len(xs) < min_pts:
        info["status"] = "too few background tiles"
        return rgb, info

    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    nx = xs / max(w - 1, 1)
    ny = ys / max(h - 1, 1)
    terms = [np.ones_like(nx), nx, ny]
    if order >= 2:
        terms += [nx * nx, nx * ny, ny * ny]
    if order >= 3:
        terms += [nx * nx * nx, (nx * nx) * ny, nx * (ny * ny), ny * ny * ny]
    A = np.stack(terms, axis=1)

    def robust_fit(resid):
        coef, *_ = np.linalg.lstsq(A, resid, rcond=None)
        fit = A @ coef
        r = resid - fit
        keep = np.abs(r) < 2.5 * (1.4826 * np.median(np.abs(r)) + 1e-6)
        if keep.all() or keep.sum() < min_pts:
            return coef, fit, r
        coef, *_ = np.linalg.lstsq(A[keep], resid[keep], rcond=None)
        return coef, A @ coef, resid - (A @ coef)

    nxg = (np.arange(w, dtype=np.float64) / max(w - 1, 1))[None, :]
    nyg = (np.arange(h, dtype=np.float64) / max(h - 1, 1))[:, None]
    out = rgb.copy()
    for ch, samples in ((0, samples_rg), (2, samples_bg)):
        coef, fit, resid = robust_fit(np.asarray(samples))
        info[f"ch{ch}_rms_before"] = float(np.std(resid + fit))
        info[f"ch{ch}_rms_after"] = float(np.std(resid))
        surface = (coef[0] + coef[1] * nxg + coef[2] * nyg)
        if order >= 2:
            surface += (coef[3] * nxg * nxg + coef[4] * nxg * nyg
                        + coef[5] * nyg * nyg)
        if order >= 3:
            surface += (
                coef[6] * (nxg * nxg * nxg)
                + coef[7] * (nxg * nxg) * nyg
                + coef[8] * nxg * (nyg * nyg)
                + coef[9] * (nyg * nyg * nyg)
            )
        out[..., ch] -= surface.astype(np.float32)
    return out, info


from dataclasses import dataclass as _dataclass


@_dataclass(frozen=True)
class AutoGHSParams:
    """Parameters solved automatically by ``auto_ghs_params`` (AutoGHS3)."""

    lo: float
    hi: float
    sky_med: float
    sky_sig: float
    p9985: float
    core_snr: float
    dr_hi: float
    k_black: float
    gamma: float
    sp1: float
    d1: float
    b1: float
    hp: float
    target_sky: float
    degenerate: bool = False
    high_snr_damp: float = 0.0


def auto_ghs_params(
    image: np.ndarray,
    *,
    target_sky: float = 0.032,
    border_frac: float = 0.06,
    b1: float = 2.0,
    snr_adaptive: bool = True,
) -> AutoGHSParams:
    """Estimate AutoGHS3 stretch parameters from linear stacked pixels.

    Pure parameter solver (no I/O). Excludes the outer ``border_frac`` margin
    (default 6% dither border), computes 2-pass kappa-clipped sky statistics,
    detects extended cores on 3x3 median-despiked interior P99.85 for a smooth
    ``HP`` ramp in ``[0.76, 0.93]``, adapts ``k_black`` in ``[1.0, 2.8]``
    plus a continuous shadow-toe ``gamma`` on low-DR inputs so ``sp1 <= 0.45 *
    target_sky`` (prevents grey sky fog while preserving a healthy stretch on
    compact nebulae), and solves ``D1 in [0.1, 10.0]`` by bisection.
    """
    from scipy.ndimage import median_filter

    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] != 3):
        raise StackError(f"Unsupported image shape: {arr.shape}.")

    lum = arr if arr.ndim == 2 else luminance(
        np.where(np.isfinite(arr), arr, np.nan)
    )
    if not np.isfinite(lum).any():
        raise StackError(
            "auto_ghs_params: every pixel is non-finite (NaN/Inf)."
        )

    h, w = lum.shape
    y0 = int(round(border_frac * h)) if h >= 24 else 0
    x0 = int(round(border_frac * w)) if w >= 24 else 0
    interior = lum[y0:max(y0 + 1, h - y0), x0:max(x0 + 1, w - x0)]
    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None
    finite_int = np.ascontiguousarray(interior, dtype=np.float32)
    if _rs is not None:
        if finite_int.size < 16 or int(np.isfinite(finite_int).sum()) < 16:
            finite_int = np.ascontiguousarray(lum, dtype=np.float32)
        med0, mad0 = _rs.median_mad_f32_rs(finite_int)
        if not np.isfinite(med0):
            finite_int = np.ascontiguousarray(lum, dtype=np.float32)
            med0, mad0 = _rs.median_mad_f32_rs(finite_int)
    else:
        finite_int = interior[np.isfinite(interior)]
        if finite_int.size < 16:
            finite_int = lum[np.isfinite(lum)]
        med0 = float(np.median(finite_int))
        mad0 = 1.4826 * float(np.median(np.abs(finite_int - med0)))
    if mad0 > 0.0:
        sky_sample = finite_int[finite_int <= med0 + 2.5 * mad0]
        if sky_sample.size < 16:
            sky_sample = finite_int[np.isfinite(finite_int)] if _rs is not None else finite_int
    else:
        sky_sample = finite_int[np.isfinite(finite_int)] if _rs is not None else finite_int
    if _rs is not None:
        sky_med, sky_sig = _rs.median_mad_f32_rs(np.ascontiguousarray(sky_sample, dtype=np.float32))
        p99 = float(_rs.percentile_f32_rs(finite_int, 99.0))
        p999 = float(_rs.percentile_f32_rs(finite_int, 99.9))
    else:
        sky_med = float(np.median(sky_sample))
        sky_sig = 1.4826 * float(np.median(np.abs(sky_sample - sky_med)))
        p99 = float(np.percentile(finite_int, 99.0))
        p999 = float(np.percentile(finite_int, 99.9))
    if sky_sig <= 1e-9 and p999 > sky_med + 1e-12:
        # Guard against zero-clipped sky inputs where >=50% of background pixels
        # sit pinned at sky_med: estimate noise sigma from the lower 60% of the
        # positive sky tail instead of collapsing eff_sig to 1e-3 * span.
        pos = finite_int[finite_int > sky_med + 1e-9]
        if pos.size >= 32:
            cut = float(_rs.percentile_f32_rs(np.ascontiguousarray(pos, dtype=np.float32), 60.0)) if _rs is not None else float(np.percentile(pos, 60.0))
            sky_pos = pos[pos <= cut]
            if sky_pos.size >= 16:
                if _rs is not None:
                    med_pos, sig_pos = _rs.median_mad_f32_rs(np.ascontiguousarray(sky_pos, dtype=np.float32))
                else:
                    med_pos = float(np.median(sky_pos))
                    sig_pos = 1.4826 * float(np.median(np.abs(sky_pos - med_pos)))
                sky_sig = max((med_pos - sky_med) * 1.4826, sig_pos)
    if interior.shape[0] >= 3 and interior.shape[1] >= 3:
        import cv2

        clean_int = np.where(np.isfinite(interior), interior, sky_med).astype(np.float32)
        despiked = cv2.medianBlur(clean_int, 3)
        p9985 = float(_rs.percentile_f32_rs(np.ascontiguousarray(despiked, dtype=np.float32), 99.85)) if _rs is not None else float(np.percentile(despiked, 99.85))
    elif interior.size >= 9:
        clean_int = np.where(np.isfinite(interior), interior, sky_med)
        despiked = median_filter(clean_int, size=3)
        p9985 = float(_rs.percentile_f32_rs(np.ascontiguousarray(despiked, dtype=np.float32), 99.85)) if _rs is not None else float(np.percentile(despiked, 99.85))
    else:
        p9985 = p999

    hi_raw = max(p999, p9985)
    hi = hi_raw
    bright_star_tail = False
    if interior.shape[0] >= 32 and interior.shape[1] >= 32 and sky_sig > 0.0:
        import cv2

        clean_int_ns = np.where(np.isfinite(interior), interior, sky_med).astype(np.float32)
        ih, iw = clean_int_ns.shape
        sub4 = cv2.resize(
            clean_int_ns, (max(8, iw // 4), max(8, ih // 4)), interpolation=cv2.INTER_AREA
        )
        bg_est = cv2.resize(cv2.medianBlur(sub4, 5), (iw, ih), interpolation=cv2.INTER_LINEAR)
        star_pts = (
            ((clean_int_ns - bg_est) > 10.0 * sky_sig)
            & ((clean_int_ns - sky_med) > 15.0 * sky_sig)
        ).astype(np.uint8)
        if star_pts.any():
            star_mask = (
                cv2.dilate(star_pts, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
            )
            ns_vals = clean_int_ns[~star_mask]
            if ns_vals.size >= 64:
                _p999_ns = float(_rs.percentile_f32_rs(np.ascontiguousarray(ns_vals, dtype=np.float32), 99.9)) if _rs is not None else float(np.percentile(ns_vals, 99.9))
                ns_span = _p999_ns - sky_med
                # Only engage when bright point stars push hi_raw >= 8x above the
                # brightest non-star nebula/halo pixel (e.g. M45 = 38x), keeping
                # high-DR nebulae like M42 (6.3x) & normal nebulae (NGC7293 2.5x) intact.
                if ns_span > 0.0 and (hi_raw - sky_med) >= 8.0 * ns_span:
                    hi = min(hi_raw, sky_med + 6.5 * ns_span)
            # Isolated ultra-bright stars (e.g. 52 Cygni in C34, p9985/p99 > 1.8) cast >15 px
            # haloes beyond star_mask; check a 45x45 mask around localized >60-sigma stars
            # purely to exempt the field from mid-DR high_snr_damp (preserving Veil brightness
            # +10% without crushing bright Pleiades star wings on small/saturated frames).
            if p99 > 0.0 and (p9985 / p99) > 1.8:
                ultra_pts = (
                    ((clean_int_ns - bg_est) > 25.0 * sky_sig)
                    & ((clean_int_ns - sky_med) > 60.0 * sky_sig)
                ).astype(np.uint8)
                if ultra_pts.any():
                    star_mask_45 = star_mask | (
                        cv2.dilate(
                            ultra_pts,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)),
                        )
                        > 0
                    )
                    ns_vals_45 = clean_int_ns[~star_mask_45]
                    if ns_vals_45.size >= 64:
                        _p999_ns45 = (
                            float(_rs.percentile_f32_rs(np.ascontiguousarray(ns_vals_45, dtype=np.float32), 99.9))
                            if _rs is not None
                            else float(np.percentile(ns_vals_45, 99.9))
                        )
                        ns_span_45 = _p999_ns45 - sky_med
                        if ns_span_45 > 0.0 and (hi_raw - sky_med) >= 8.0 * ns_span_45:
                            bright_star_tail = True
    if hi <= sky_med + 1e-12:
        return AutoGHSParams(
            lo=sky_med,
            hi=sky_med + 1.0,
            sky_med=sky_med,
            sky_sig=0.0,
            p9985=p9985,
            core_snr=0.0,
            dr_hi=0.0,
            k_black=2.8,
            gamma=1.0,
            sp1=target_sky,
            d1=0.1,
            b1=b1,
            hp=0.93,
            target_sky=target_sky,
            degenerate=True,
        )

    eff_sig = max(sky_sig, (hi - sky_med) * 1e-3, 1e-9)
    core_snr = max(0.0, (p9985 - sky_med) / eff_sig)
    # Smooth highlight-protection ramp: 0.93 for diffuse/compact targets -> 0.76
    # for high-SNR extended cores (e.g. M42 Trapezium) across log10(SNR) 1.6..2.4.
    t_hdr = float(np.clip((np.log10(max(core_snr, 1.0)) - 1.6) / 0.8, 0.0, 1.0))
    hp = 0.93 - 0.17 * t_hdr

    dr_hi = (hi - sky_med) / eff_sig
    # Band-pass SNR-adaptive damping for deep moderate-DR stacks (e.g. 825f
    # NGC 7293 at dr_hi ~ 43, core_snr ~ 22): prevents low sky_sig from turning
    # subtle BE residuals into sky mottle while keeping both 50f stacks (dr_hi<=36)
    # AND bright-star / HDR-core targets (M42/M45 where core_snr/dr_hi >= 85)
    # at full stretch (high_snr_damp == 0).
    band_up = float(np.clip((dr_hi - 36.0) / 16.0, 0.0, 1.0))
    band_dn = 1.0 - float(np.clip((max(dr_hi, core_snr) - 85.0) / 45.0, 0.0, 1.0))
    high_snr_damp = (band_up * band_dn) if (snr_adaptive and not bright_star_tail) else 0.0
    eff_target_sky = float(target_sky) * (1.0 - 0.25 * high_snr_damp)
    eff_b1 = float(b1) * (1.0 - 0.375 * high_snr_damp)
    sp_cap = 0.45 * eff_target_sky
    k_min = 2.0 + 0.55 * high_snr_damp
    k_ideal = dr_hi * sp_cap / max(1.0 - sp_cap, 1e-9)
    k_black = float(np.clip(k_ideal, k_min, 2.8))
    lo = sky_med - k_black * eff_sig

    x_sky = float(np.clip((sky_med - lo) / max(hi - lo, 1e-12), 1e-5, 0.95))
    if x_sky > sp_cap:
        gamma = float(np.clip(np.log(sp_cap) / np.log(x_sky), 1.0, 6.0))
        sp1 = float(np.clip(x_sky ** gamma, 1e-5, 0.95))
    else:
        gamma = 1.0
        sp1 = x_sky

    lo_d, hi_d = 0.1, 10.0
    sp_arr = np.array([sp1], dtype=np.float32)
    for _ in range(28):
        mid = 0.5 * (lo_d + hi_d)
        val = float(ghs_payne_curve(sp_arr, mid, sp1, eff_b1, 0.0, hp)[0])
        if val < eff_target_sky:
            lo_d = mid
        else:
            hi_d = mid
    d1 = 0.5 * (lo_d + hi_d)

    return AutoGHSParams(
        lo=lo,
        hi=hi,
        sky_med=sky_med,
        sky_sig=sky_sig,
        p9985=p9985,
        core_snr=core_snr,
        dr_hi=dr_hi,
        k_black=k_black,
        gamma=gamma,
        sp1=sp1,
        d1=d1,
        b1=eff_b1,
        hp=hp,
        target_sky=eff_target_sky,
        degenerate=False,
        high_snr_damp=high_snr_damp,
    )


def _eval_curve_fast(x: np.ndarray, fn) -> np.ndarray:
    """Evaluate a monotone [0, 1] -> [0, 1] curve via 65536 LUT on large arrays."""
    if x.size <= 65536:
        return fn(x)
    grid = np.linspace(0.0, 1.0, 65536, dtype=np.float32)
    lut = fn(grid)
    idx = np.clip(x, 0.0, 1.0) * 65535.0
    i0 = idx.astype(np.int32)
    i1 = np.minimum(i0 + 1, 65535)
    frac = (idx - i0).astype(np.float32)
    return lut[i0] + frac * (lut[i1] - lut[i0])


def auto_ghs_stretch(
    image: np.ndarray,
    *,
    target_sky: float = 0.032,
    contrast_d: float = 0.50,
    sat_boost: float = 1.15,
    border_frac: float = 0.06,
    params: AutoGHSParams | None = None,
    return_params: bool = False,
    snr_adaptive: bool = True,
) -> np.ndarray | tuple[np.ndarray, AutoGHSParams]:
    """AutoGHS3 colour-preserving stretch for deep-sky linear masters.

    Pure float transform returning values in ``[0, 1]`` (with original non-finite
    pixels preserved as NaN).  Applies adaptive ``k_black`` + low-DR toe guard,
    2-pass Payne GHS with SNR-masked midtone contrast lift and SNR-masked
    saturation boost so sky noise stays clean near ``target_sky`` (~9.7/255),
    plus high-SNR damping (``high_snr_damp``) for deep multi-hundred-frame stacks.
    """
    arr = np.asarray(image, dtype=np.float32)
    p = params if params is not None else auto_ghs_params(
        arr, target_sky=target_sky, border_frac=border_frac, snr_adaptive=snr_adaptive
    )

    valid_all = np.isfinite(arr)
    if p.degenerate:
        fill = float(p.target_sky if p.sky_med > 0.0 else 0.0)
        out = np.where(valid_all, np.float32(fill), np.nan).astype(np.float32)
        return (out, p) if return_params else out

    if arr.ndim == 2:
        lum_valid = valid_all
        lum_safe = np.where(lum_valid, arr, p.sky_med)
    else:
        lum_valid = valid_all.all(axis=2)
        arr_safe = np.where(valid_all, arr, p.sky_med)
        lum_safe = luminance(arr_safe)

    span = max(p.hi - p.lo, 1e-12)
    sig_for_mask = p.sky_sig if p.sky_sig > 1e-9 else max(span * 1e-3, 1e-6)
    damp = float(getattr(p, "high_snr_damp", 0.0)) if snr_adaptive else 0.0
    eff_contrast_d = float(contrast_d) * (1.0 - 0.65 * damp)
    low_snr = 1.5 + 1.7 * damp
    high_snr = 6.0 + 3.5 * damp
    sp2 = 0.22 + 0.06 * damp
    need_mask = (eff_contrast_d > 0.0) or (arr.ndim == 3 and abs(sat_boost - 1.0) > 1e-4)
    if need_mask:
        from astrostack.wavelets import snr_mask

        mask = snr_mask(
            lum_safe, sig_for_mask, low_snr=low_snr, high_snr=high_snr, smooth_px=16
        )
    else:
        mask = None

    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None
    if _rs is not None and arr.ndim == 3:
        _grid = np.linspace(0.0, 1.0, 65536, dtype=np.float32)
        _lut1 = np.asarray(
            ghs_payne_curve(_grid, p.d1, p.sp1, p.b1, 0.0, p.hp), dtype=np.float32
        )
        _lut2 = (
            np.asarray(
                ghs_payne_curve(_grid, eff_contrast_d, sp2, 1.5, 0.05, p.hp),
                dtype=np.float32,
            )
            if (eff_contrast_d > 0.0 and mask is not None)
            else None
        )
        out = _rs.auto_ghs_apply_rs(
            np.ascontiguousarray(arr, dtype=np.float32),
            _lut1,
            _lut2,
            None if mask is None else np.ascontiguousarray(mask, dtype=np.float32),
            float(p.lo),
            float(span),
            float(p.gamma),
            float(eff_contrast_d),
            float(sat_boost),
            float(p.sky_med),
        )
        return (out, p) if return_params else out

    x_lin = np.clip((lum_safe - p.lo) / span, 0.0, 1.0).astype(np.float32)
    x_adj = np.power(x_lin, p.gamma, dtype=np.float32) if p.gamma > 1.001 else x_lin

    y1 = _eval_curve_fast(
        x_adj, lambda t: ghs_payne_curve(t, p.d1, p.sp1, p.b1, 0.0, p.hp)
    )

    if eff_contrast_d > 0.0 and mask is not None:
        y2 = _eval_curve_fast(
            y1, lambda t: ghs_payne_curve(t, eff_contrast_d, sp2, 1.5, 0.05, p.hp)
        )
        y_lum = np.clip(y1 + mask * (y2 - y1), 0.0, 1.0).astype(np.float32)
    else:
        y_lum = np.clip(y1, 0.0, 1.0).astype(np.float32)

    if arr.ndim == 2:
        out = np.where(lum_valid, y_lum, np.nan).astype(np.float32)
        return (out, p) if return_params else out

    rgb_pos = np.maximum((arr_safe - p.lo) / span, 0.0)
    gain = np.where(x_lin > 1e-5, y_lum / np.maximum(x_lin, 1e-5), 0.0)
    out_raw = np.where(
        x_lin[..., None] > 1e-5,
        rgb_pos * gain[..., None],
        y_lum[..., None],
    ).astype(np.float32)

    # Broad C1 highlight shoulder + log-domain smoothstep white convergence:
    # 1. Wide knee/scale (0.78, scale=0.50, ceil=0.992) spreads star shoulders
    #    over 4-5 px so no bullseye "fried-egg" step forms around Pleiades stars.
    # 2. Converge hue toward neutral white smoothly in log(intensity) (matched
    #    to exponential star wings, max dL/dr <= 0.14/px) while preserving
    #    nebula/Huygens hue structure below saturation.
    out_rgb = out_raw.copy()
    _knee = 0.78
    _ceil = 0.992
    _scale_hi_curve = 0.50
    _peak = np.max(out_raw, axis=2)
    _hm = _peak > _knee
    if _hm.any():
        _pk_h = _peak[_hm]
        _dl = _pk_h - _knee
        _mapped = (_knee + (_ceil - _knee) * (_dl / (_dl + _scale_hi_curve))).astype(np.float32)
        _hue_rgb = out_raw[_hm] * (_mapped / np.maximum(_pk_h, 1e-6))[:, None]
        _mid_ch = np.partition(out_raw[_hm], 1, axis=1)[:, 1]
        _t1 = np.clip(np.log(np.maximum(_pk_h, 1.15) / 1.15) / np.log(24.0 / 1.15), 0.0, 1.0)
        _s1 = _t1 * _t1 * (3.0 - 2.0 * _t1)
        _t2 = np.clip(np.log(np.maximum(_mid_ch, 0.85) / 0.85) / np.log(10.0 / 0.85), 0.0, 1.0)
        _s2 = _t2 * _t2 * (3.0 - 2.0 * _t2)
        _w_wh = np.maximum(0.80 * _s2, _s1)[:, None].astype(np.float32)
        out_rgb[_hm] = _hue_rgb * (1.0 - _w_wh) + _mapped[:, None] * _w_wh

    out_rgb = np.clip(out_rgb, 0.0, 1.0).astype(np.float32)

    if abs(sat_boost - 1.0) > 1e-4 and mask is not None:
        y_cur = luminance(out_rgb)[..., None]
        _hi_guard = np.clip((0.80 - np.max(out_rgb, axis=2)) / 0.40, 0.0, 1.0)
        sat_map = 1.0 + (float(sat_boost) - 1.0) * (mask * _hi_guard)[..., None]
        out_rgb = np.clip(y_cur + (out_rgb - y_cur) * sat_map, 0.0, 1.0).astype(np.float32)

    out = np.where(valid_all, out_rgb, np.nan).astype(np.float32)
    return (out, p) if return_params else out


