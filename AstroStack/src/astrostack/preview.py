"""Display-only FITS rendering with bounded, downsampled image reads."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.visualization import ZScaleInterval

from astrostack.errors import StackError
from astrostack.representation import ImageLayout, normalize_image_layout

# Preview-chain defaults (single source; GUI reset + tests read these).
# "auto" = ASIFitsView's ON-OPEN display (AWB + auto stretch) — proven by the
# app's own runtime log: opening a dark M45 raw logged "Hist Auto Stretch" +
# "autoStretch minValue/midValue" + runStretch before the first paint.
# "native" = the linear v>>8 view (what the app shows after "Reset stretch").
DEFAULT_STRETCH = "auto"
DEFAULT_ASINH_Q = 8.0
DEFAULT_BLACK_POINT = 0.0
DEFAULT_SCNR = 0.0
DEFAULT_STARLESS = False
DEFAULT_STARLESS_STRENGTH = 1.0
DEFAULT_GHS_D = 5.0


def fits_palette(path) -> "str | None":
    """Return the scientific palette a stacked FITS was mapped with.

    Reads the PALETTE header card (cheap header-only open).  Returns None
    for unmapped (true-colour or mono) images.
    """
    from astrostack.narrowband import SCIENTIFIC_PALETTES

    try:
        with fits.open(Path(path), mode="readonly", memmap=False) as hdus:
            value = str(hdus[0].header.get("PALETTE", "") or "").upper()
    except Exception:
        return None
    return value if value in SCIENTIFIC_PALETTES else None


def _auto_sp(work: np.ndarray) -> float:
    """Symmetry point just above the sky hump of the current work array."""
    lum = (
        work[..., 0]
        if work.shape[2] == 1
        else (
            0.2126 * work[..., 0]
            + 0.7152 * work[..., 1]
            + 0.0722 * work[..., 2]
        )
    )
    finite = lum[np.isfinite(lum)]
    if finite.size == 0:
        return 0.08
    lo = float(np.percentile(finite, 3.0))
    hi = float(np.percentile(finite, 99.9))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(finite))
        hi = float(np.max(finite))
    if hi <= lo:
        return 0.08
    return float(np.clip((float(np.median(finite)) - lo) / (hi - lo), 0.01, 0.5))


def _attenuate_stars(work: np.ndarray, strength: float) -> np.ndarray:
    """Morphological star attenuation for display-only starless preview.

    Stars are compact bright blobs; nebulosity is extended.  A white top-hat
    (image minus morphological opening with an elliptical ~7px kernel) finds
    the compact cores; they are inpainted per channel and blended back by
    ``strength``.  Nebulosity (larger than the kernel) passes through.
    """
    lum = (
        work[..., 0]
        if work.shape[2] == 1
        else (
            0.2126 * work[..., 0]
            + 0.7152 * work[..., 1]
            + 0.0722 * work[..., 2]
        )
    ).astype(np.float32)
    finite = np.isfinite(lum)
    filled = np.where(finite, lum, 0.0).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel)
    tophat = np.clip(filled - opened, 0.0, None)
    finite_top = tophat[np.isfinite(tophat)]
    if finite_top.size == 0:
        return work
    level = float(np.percentile(finite_top, 99.0))
    if not np.isfinite(level) or level <= 0:
        return work
    cores = (tophat >= level) & finite
    # Keep only compact components (real stars); drop large nebular patches.
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        cores.astype(np.uint8), connectivity=8
    )
    keep = np.zeros_like(cores)
    for label in range(1, num):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if 2 <= area <= 400:
            keep |= labels == label
    if not keep.any():
        return work
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.dilate(keep.astype(np.uint8), dilate_kernel).astype(bool)
    out = work.copy()
    for channel in range(work.shape[2]):
        plane = np.where(np.isfinite(work[..., channel]), work[..., channel], 0.0)
        plane = plane.astype(np.float32)
        filled_plane = cv2.inpaint(
            plane, mask.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA
        )
        out[..., channel] = (
            work[..., channel] * (1.0 - strength) + filled_plane * strength
        )
    return out.astype(np.float32, copy=False)


def prepare_display_image(
    data: np.ndarray,
    *,
    header: fits.Header | None = None,
    cfa_pattern_override: str | None = None,
) -> np.ndarray:
    """Return display data as mono ``(H, W)`` or RGB ``(H, W, 3)`` float32.

    This is display-only: callers must not use the returned array as the
    scientific stack.  FITS plane order and singleton planes are normalized
    before CFA decoding so a ``(1, H, W)`` mono image cannot become a one-column
    preview.
    """
    array = np.asarray(data)
    if header is not None and array.ndim == 2:
        from astrostack.cfa import debayer_any_pattern
        from astrostack.fits_io import detect_cfa_pattern

        pattern = detect_cfa_pattern(
            header,
            override=cfa_pattern_override,
            image_shape=array.shape,
        )
        if pattern is not None:
            array = debayer_any_pattern(array.astype(np.float32), pattern)
    normalized, layout = normalize_image_layout(array)
    if layout == ImageLayout.MONO:
        return normalized
    return normalized


# ASIFitsView auto-stretch constants — reverse-engineered with Ghidra/REA from
# ZHistogram.dll (ASIStudio, sha256 b8a3a435e7be94e034a224575ded3cbf) functions
# FUN_180017700 (autoStretch) and FUN_18001fbc0 (median + MAD), session
# 2026-11-07.  Same formula family as Siril's MTF auto-level
# (black = median - 2.8 * sigma_MAD); ASIFitsView additionally SOLVES the
# midtones so the sky median lands at screen 0.15, which is why its display
# shows faint nebulosity immediately on any frame.
ASIF_SHADOW_K = 2.8
ASIF_MAD_TO_SIGMA = 1.4826
ASIF_MID_TARGET = 0.15
ASIF_WHITE = 1.0  # REA: the LUT white anchor is the absolute full scale — no
# soft clip; values at sensor maximum are the only ones that reach white.
# REA getHistParam2 passes StretchConfig bytes {01,01,01,01} for colour
# (0x101 little-endian = two 0x01 bytes): histogram + AUTO-WB computed on
# open.  The STRETCH itself is NOT applied on open — the ZHistogram object
# constructs with StretchRange {0, 0.5, 1.0} which hits runStretch's
# identity shortcut (memcpy), and the user's own histogram-panel stats
# prove it: channel averages identical post-AWB (22743/22743/22743) and the
# screenshot brightness matches v>>8 exactly (avg 22743 -> 88/255).  The
# median->0.15 MTF is the explicit "Auto stretch" action, not the default.
# So our default mode "native" = AWB + linear >>8, exactly the first paint.
DEFAULT_AWB = True
DEFAULT_MANUAL_LO_PCT = 1.0
DEFAULT_MANUAL_HI_PCT = 99.5


def asif_midtones(t: float) -> float:
    """MTF midtones ``m`` placing input position ``t`` at screen 0.15.

    Inverts ``mtf_curve`` for a fixed output q: m = t(q-1)/((2q-1)t - q)
    with q = ASIF_MID_TARGET -> m = 0.85 t / (0.7 t + 0.15).
    REA source: ZHistogram.dll FUN_180017700 (ASIFitsView auto stretch).
    """
    t = float(np.clip(t, 0.0, 1.0))
    if t <= 1e-9:
        return 0.25  # Siril's fixed midtones when the median sits ON black
    m = 0.85 * t / (0.7 * t + 0.15)
    # Siril clamps its solved midtones the same way: an all-saturated frame
    # solves m -> 1, where asif_lut's MTF denominator collapses and every
    # entry clips to 0 — a white frame rendering black (digest 48 A5).
    return float(np.clip(m, 0.02, 0.98))


def asif_auto_params(luminance: np.ndarray) -> tuple[float, float, float]:
    """Auto ``(black, midtones, white)`` — REA-faithful ASIFitsView recipe.

    Histogram of 4096 bins over [0, 65535] with bin 0 EXCLUDED (REA
    FUN_18001fbc0 — pedestal immunity); median and 1.4826*MAD are taken in
    bin units and normalised by (bins-1); black = median - 2.8*sigma_MAD;
    midtones solved so the SHIFTED median t = median - black lands at screen
    0.15 (REA FUN_180017700); white = absolute full scale (REA
    FUN_18000a620 LUT).  Because the LUT stretches x' = (x - black)/
    (white - black), the actual on-screen median is MTF(t/(1 - black)) —
    above 0.15 whenever black > 0.  REA-faithful: ASIF solves on the shifted
    value, not the normalised one.  Must be fed the RAW-scale luminance (no
    pedestal subtraction) — the formula's black point sits below the sky
    pedestal by design.  Values outside [0, 65535] are clipped before the
    histogram (never silently dropped) so an outlier cannot shift the
    solved params (digest 48 A7).
    """
    lum = np.clip(np.asarray(luminance, dtype=np.float64), 0.0, 65535.0)
    finite = lum[np.isfinite(lum)]
    if finite.size == 0:
        return 0.0, 0.25, ASIF_WHITE
    hist, _ = np.histogram(finite, bins=4096, range=(0.0, 65535.0))
    h1 = hist.astype(np.int64)
    h1[0] = 0  # exclude bin 0, REA FUN_18001fbc0
    total = int(h1.sum())
    if total == 0:
        return 0.0, 0.25, ASIF_WHITE
    cum = np.cumsum(h1)
    med_bin = float(np.searchsorted(cum, total / 2.0))
    dev = np.zeros(4096, dtype=np.int64)
    np.add.at(dev, np.abs(np.arange(4096) - int(med_bin)), h1)
    cum_dev = np.cumsum(dev)
    mad_bin = float(np.searchsorted(cum_dev, int(dev.sum()) / 2.0))
    med_n = med_bin / 4095.0
    mad_n = ASIF_MAD_TO_SIGMA * mad_bin / 4095.0
    black = min(max(med_n - ASIF_SHADOW_K * mad_n, 0.0), 1.0)
    t = min(max(med_n - black, 0.0), 1.0)
    return black, asif_midtones(t), ASIF_WHITE


def asif_lut(black: float, midtones: float, white: float) -> np.ndarray:
    """Build the 65536-entry uint16 display LUT (REA FUN_18000a620).

    For input value v: x = v/65535; x <= black -> 0; x >= white -> 65535;
    otherwise x' = (x - black)/(white - black) and the MTF curve with
    ``midtones`` maps x' (input x' = midtones lands at screen 0.5).
    ``black``/``white`` and the LUT input must live in the SAME domain —
    for 12-bit content that is the 16x-scaled domain (see the auto branch
    of :func:`render_display_asif`).
    """
    v = np.arange(65536, dtype=np.float64)
    x = v / 65535.0
    xp = (x - black) / max(white - black, 1e-12)
    den = (2.0 * midtones - 1.0) * xp - midtones
    out = ((midtones - 1.0) * xp) / np.where(np.abs(den) < 1e-12, 1e-12, den)
    out = np.where(xp <= 0.0, 0.0, np.where(xp >= 1.0, 1.0, out))
    return (np.clip(np.nan_to_num(out), 0.0, 1.0) * 65535.0).astype(np.uint16)


def render_display_asif(
    data: np.ndarray,
    *,
    mono: bool = False,
    awb: bool = DEFAULT_AWB,
    stretch: str = "auto",
    manual_lo_pct: float = DEFAULT_MANUAL_LO_PCT,
    manual_hi_pct: float = DEFAULT_MANUAL_HI_PCT,
) -> np.ndarray:
    """ASIFitsView-faithful display chain (REA-verified).  Display-only.

    Runs on the RAW debayered scale with NO pedestal subtraction and NO
    background neutralisation — ASIFitsView's histogram statistics expect
    the sky pedestal to still be present (its black point sits below it).
    The screen mapping is a 16-bit LUT (see :func:`asif_lut`) applied per
    pixel, then /257 to 8-bit with no gamma, matching the reference viewer.

    ``awb=True`` mirrors the reference viewer's ON-OPEN default (REA
    getHistParam2 StretchConfig bytes {01,01,01,01}): gray-world gains from
    the channel means are applied to the raw image BEFORE the stretch
    statistics, so the histogram sees the balanced image.

    ``mono=True`` runs the same chain on the luminance plane (the Mono
    branch semantics).  ``stretch="manual"`` replaces the solved MTF with a
    linear window between the ``manual_lo_pct``/``manual_hi_pct``
    percentiles of the luminance (the two-slider mode).
    """
    array = np.asarray(data, dtype=np.float32)
    if array.ndim == 2:
        planes = array[..., None]
    elif array.ndim == 3 and array.shape[2] == 3:
        planes = array
    else:
        raise StackError(f"Unsupported display shape {array.shape}.")
    # Float-domain contract: normalized [0, 1] FITS masters are common and
    # would map to 0 under a 16-bit LUT (silent all-black — digest 48 A1).
    # Rescale once here so every mode (auto/native/manual) sees ADU domain.
    if planes.dtype.kind == "f":
        fin = planes[np.isfinite(planes)]
        if fin.size and 0.0 < float(fin.max()) <= 1.0 + 1e-6:
            planes = planes * (65535.0 / float(fin.max()))
    source = planes
    if awb and planes.shape[2] == 3:
        # REA FUN_1800173b0 + runAutoWhiteBalance: gray-world gains from the
        # channel means, R and B scaled toward the reference (middle) plane,
        # applied BEFORE the stretch statistics are computed.  Means must be
        # finite-masked: one NaN pixel otherwise zeroes the whole R/B plane
        # (digest 48 A4).
        means = np.empty(3, dtype=np.float64)
        for c in range(3):
            vals = planes[..., c][np.isfinite(planes[..., c])]
            means[c] = float(np.mean(vals)) if vals.size else 0.0
        balanced = planes.astype(np.float32)
        gain_r = means[1] / means[0] if means[0] > 0 else 1.0
        gain_b = means[1] / means[2] if means[2] > 0 else 1.0
        balanced[..., 0] = np.clip(balanced[..., 0] * gain_r, 0.0, 65535.0)
        balanced[..., 2] = np.clip(balanced[..., 2] * gain_b, 0.0, 65535.0)
        source = balanced
    lum = (
        source[..., 0]
        if source.shape[2] == 1
        else (
            0.2126 * source[..., 0]
            + 0.7152 * source[..., 1]
            + 0.0722 * source[..., 2]
        )
    )
    if mono:
        source = lum[..., None]
    src16 = np.clip(
        np.nan_to_num(source, nan=0.0, posinf=65535.0, neginf=0.0), 0.0, 65535.0
    ).astype(np.uint16)
    if stretch == "native":
        # ASIFitsView's on-open first paint: the constructed StretchRange
        # {0, 0.5, 1.0} trips runStretch's identity shortcut, so the AWB'd
        # 16-bit buffer goes to screen UNCHANGED via v>>8 (REA:
        # convertRaw16ToRaw8).  No stretch, no gamma.
        out16 = src16
    elif stretch == "manual":
        fin = lum[np.isfinite(lum)]
        lo = float(np.percentile(fin, manual_lo_pct)) if fin.size else 0.0
        hi = float(np.percentile(fin, manual_hi_pct)) if fin.size else 1.0
        if hi <= lo:
            hi = lo + 1.0
        out16 = (
            np.clip((src16.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
            * 65535.0
        ).astype(np.uint16)
    else:  # auto
        # Effective bit-depth: 12-bit content (Seestar raws, median < 4096)
        # is stretched in a 16x-SCALED domain — ASIFitsView's own runtime
        # log for a median-1300 raw gave autoStretch min 18659 / mid 29244,
        # which reconcile with the median-anchored formula only when BOTH
        # the histogram statistics and the LUT input live on the scaled
        # data (raw 1301*16 = 20816 -> black 18847 ~= 18659 logged).  The
        # exact detection line inside ASIFitsView was not pinned; the
        # median<4096 heuristic reproduces its behaviour on Seestar files.
        fin_lum = lum[np.isfinite(lum)]
        med_est = float(np.median(fin_lum)) if fin_lum.size else 65535.0
        scale = 16.0 if med_est < 4096.0 else 1.0
        black, mid, white = asif_auto_params(np.clip(lum * scale, 0.0, 65535.0))
        src_lut = np.clip(src16.astype(np.float32) * scale, 0.0, 65535.0).astype(
            np.uint16
        )
        out16 = asif_lut(black, mid, white)[src_lut]
    screen = (out16.astype(np.float32) / 257.0).astype(np.uint8)
    return screen[..., 0] if screen.shape[2] == 1 else screen


def channel_stats(data: np.ndarray) -> dict[str, tuple[float, float, float, float]]:
    """Per-channel ``(min, max, mean, std)`` of finite pixels.

    Keys are ``L`` for mono input, ``R``/``G``/``B`` for channels-last RGB.
    Data statistics, not display statistics: callers pass pre-stretch
    arrays, so the readout describes the photons, not the view.
    """
    array = np.asarray(data)
    planes = (
        {"L": array}
        if array.ndim == 2
        else {name: array[..., i] for i, name in enumerate(("R", "G", "B"))}
    )
    stats: dict[str, tuple[float, float, float, float]] = {}
    for name, plane in planes.items():
        finite = plane[np.isfinite(plane)]
        if finite.size:
            stats[name] = (
                float(np.min(finite)),
                float(np.max(finite)),
                float(np.mean(finite)),
                float(np.std(finite)),
            )
    return stats


def render_display_uint8(
    data: np.ndarray,
    *,
    stretch: str = "linear",
    asinh_q: float = 8.0,
    calibrate_color: bool = True,
    scnr_amount: float = 0.0,
    black_point: float = 0.0,
    starless: bool = False,
    starless_strength: float = 1.0,
    ghs_d: float = 5.0,
    highlights_percentile: float = 99.99,
    ghs_b: float | None = None,
    ghs_lp: float = 0.0,
    ghs_hp: float = 1.0,
    rgb_blend: bool = False,
    mono: bool = False,
) -> np.ndarray:
    """Apply one shared display stretch to mono or RGB data.

    Display-only knobs (never touch the FITS):

    - ``scnr_amount`` in [0, 1]: green-cast removal.  0 = off, 1 = full
      Siril-style clamp ``G = min(G, R, B)`` per pixel.  Fractional values
      blend, so nebular OIII green is not nuked by accident.
    - ``black_point`` in [0, 1): fraction of the normalised range pinned to
      black — the left histogram slider.  Cuts skyglow/noise floor; push too
      far and the faintest nebulosity clips with it.
    - ``highlights_percentile``: white-point percentile of the shared
      luminance range.  Display default 99.99 keeps raw-frame hot pixels
      below clipping (measured on a Seestar raw: 7270 → 779 px >= 245);
      the export path keeps its own 99.9 default via ``stretch.py``.
    - ``starless``: attenuate star cores (morphological star mask +
      inpaint) so faint nebulosity can be stretched without star bloat.
      ``starless_strength`` blends original/inpainted (0 = off).
    """
    array = np.asarray(data, dtype=np.float32)
    if array.ndim == 2:
        channels = array[..., None]
    elif array.ndim == 3 and array.shape[2] == 3:
        channels = array
    else:
        raise StackError(f"Unsupported display shape {array.shape}.")

    work = channels.astype(np.float32, copy=True)

    # --- RGB channel status (shown in preview corner) ---------------------
    # A dead/missing channel (all-NaN, all-zero) must never be silently
    # dropped or stretched: report it so the user fixes CFA/filter, not the
    # stretch slider.  Computed BEFORE any pedestal subtraction.
    channel_status: list[str] = []
    if work.shape[2] == 3:
        for channel in range(3):
            finite = work[..., channel][np.isfinite(work[..., channel])]
            if finite.size == 0:
                channel_status.append("no-data")
            elif np.max(np.abs(finite)) <= 0:
                channel_status.append("zero")
            else:
                channel_status.append("ok")
    else:
        channel_status = ["ok"]

    for channel in range(work.shape[2]):
        finite = work[..., channel][np.isfinite(work[..., channel])]
        if finite.size == 0:
            continue
        threshold = np.percentile(finite, 25.0)
        sky = finite[finite <= threshold]
        work[..., channel] -= float(np.median(sky)) if sky.size else float(np.median(finite))

    if work.shape[2] == 3 and calibrate_color:
        from astrostack.stretch import background_neutralization

        work, _ = background_neutralization(
            np.where(np.isfinite(work), work, np.nan)
        )
        work = np.where(np.isfinite(work), work, 0.0).astype(np.float32)

    # Black point (left histogram slider): pin the bottom fraction of the
    # normalised range to black.  Applied pre-stretch on linear data so the
    # GHS/asinh curve still sees real contrast above the floor.
    if not 0.0 <= black_point < 1.0:
        raise StackError(f"black_point must be in [0, 1), got {black_point!r}.")
    if black_point > 0:
        for channel in range(work.shape[2]):
            finite = work[..., channel][np.isfinite(work[..., channel])]
            if finite.size == 0:
                continue
            lo = float(np.percentile(finite, 0.5))
            hi = float(np.percentile(finite, 99.9))
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                continue
            cut = lo + black_point * (hi - lo)
            work[..., channel] = np.where(
                work[..., channel] < cut, 0.0, work[..., channel] - cut
            )

    # SCNR (display-only green-cast removal, Siril semantics): blend
    # G toward min(R, B) by scnr_amount.  Runs on the linear array AFTER
    # neutralisation so the slider visibly desaturates the sky hump without
    # touching R/B photons.  stacking QA reads the pre-SCNR array, so set
    # scnr_amount=0 whenever statistics must stay honest.
    if work.shape[2] == 3 and scnr_amount:
        if not 0.0 <= scnr_amount <= 1.0:
            raise StackError(f"scnr_amount must be in [0, 1], got {scnr_amount!r}.")
        gmin = np.minimum(work[..., 0], work[..., 2])
        work[..., 1] = (
            work[..., 1] * (1.0 - scnr_amount) + np.minimum(work[..., 1], gmin) * scnr_amount
        ).astype(np.float32)

    # Starless preview (morphological star attenuation + inpaint).  Stars are
    # detected as compact bright blobs on the luminance; cores are inpainted
    # per channel and blended by starless_strength so nebulosity survives and
    # star colour/position stay registered.  Pure display aid — FITS untouched.
    if starless and starless_strength > 0:
        work = _attenuate_stars(work, strength=float(starless_strength))

    # stash + auto-SP path (kept in order: status first, then stretch)
    if stretch == "auto_ghs":
        from astrostack.stretch import _quantize_uint8, auto_ghs_stretch, luminance

        img_in = work if work.shape[2] == 3 else work[..., 0]
        if mono and img_in.ndim == 3 and img_in.shape[2] == 3:
            img_in = luminance(img_in)
        stretched = auto_ghs_stretch(img_in)
        result = _quantize_uint8(
            stretched, source="preview.render_display_uint8"
        )
        if mono and result.ndim == 2 and array.ndim == 3:
            result = np.repeat(result[..., None], 3, axis=2)
        elif result.ndim == 2:
            result = result[..., None]
        try:
            result = np.ascontiguousarray(result)
            setattr(result, "_astrostack_channel_status", channel_status)
        except Exception:
            pass
        return result[..., 0] if array.ndim == 2 else result

    if stretch == "ghs":
        # The GHS path re-derives its limits from the CURRENT work array, so
        # display knobs above (black point / SCNR / starless) must be visible
        # here.  neutralize=False because work is already neutralised.
        from astrostack.stretch import color_preserving_stretch

        stretched = color_preserving_stretch(
            work if work.shape[2] == 3 else work[..., 0],
            method="ghs",
            shadows_percentile=3.0,
            highlights_percentile=highlights_percentile,
            stretch_factor=ghs_d,
            symmetry_point=_auto_sp(work),
            neutralize=False,
            ghs_b=ghs_b,
            ghs_lp=ghs_lp,
            ghs_hp=ghs_hp,
            rgb_blend=rgb_blend,
        )
        result = np.rint(
            np.nan_to_num(stretched, nan=0.0, posinf=1.0, neginf=0.0) * 255.0
        ).astype(np.uint8)
        if result.ndim == 2:
            result = result[..., None]
        try:
            result = np.ascontiguousarray(result)
            setattr(result, "_astrostack_channel_status", channel_status)
        except Exception:
            pass
        return result[..., 0] if array.ndim == 2 else result

    # Stash the status on the array so the GUI corner readout can show it
    # without recomputing.
    try:
        work = np.ascontiguousarray(work)
        setattr(work, "_astrostack_channel_status", channel_status)
    except Exception:
        pass

    # Auto sky level (legacy stretches): the SP of the GHS curve must sit
    # right above the sky so faint nebulosity gets the steep part of the
    # curve while the sky itself stays dark.
    lum = (
        work[..., 0]
        if work.shape[2] == 1
        else (
            0.2126 * work[..., 0]
            + 0.7152 * work[..., 1]
            + 0.0722 * work[..., 2]
        )
    )
    finite_lum = lum[np.isfinite(lum)]
    if finite_lum.size == 0:
        result = np.zeros(work.shape, dtype=np.uint8)
    elif stretch == "ghs":
        sp = _auto_sp(work)
        from astrostack.stretch import color_preserving_stretch

        stretched = color_preserving_stretch(
            work if work.shape[2] == 3 else work[..., 0],
            method="ghs",
            shadows_percentile=3.0,
            highlights_percentile=highlights_percentile,
            stretch_factor=5.0,
            symmetry_point=sp,
            neutralize=False,  # sky already removed above
            ghs_b=ghs_b,
            ghs_lp=ghs_lp,
            ghs_hp=ghs_hp,
            rgb_blend=rgb_blend,
        )
        result = np.rint(
            np.nan_to_num(stretched, nan=0.0, posinf=1.0, neginf=0.0) * 255.0
        ).astype(np.uint8)
        if result.ndim == 2:
            result = result[..., None]
    else:
        finite = work[np.isfinite(work)]
    if finite.size == 0:
        result = np.zeros(work.shape, dtype=np.uint8)
    else:
        luminance = work[..., 0] if work.shape[2] == 1 else np.mean(work, axis=2)
        finite_luminance = luminance[np.isfinite(luminance)]
        lower = float(np.percentile(finite_luminance, 5.0))
        upper = float(np.percentile(finite_luminance, 99.5))
        if upper <= lower:
            upper = lower + 1.0
        normalized = np.clip((work - lower) / (upper - lower), 0.0, 1.0)
        if stretch == "asinh":
            lum = (
                0.2126 * normalized[..., 0]
                + 0.7152 * normalized[..., 1]
                + 0.0722 * normalized[..., 2]
            ) if (normalized.ndim == 3 and normalized.shape[2] == 3) else normalized
            s = float(asinh_q)
            denom = s * lum
            factor = np.ones_like(lum, dtype=np.float32)
            mask = denom > 1e-6
            factor[mask] = (np.arcsinh(denom[mask]) / denom[mask]).astype(np.float32)
            if normalized.ndim == 3 and normalized.shape[2] == 3:
                normalized = np.clip(normalized * factor[..., None], 0.0, 1.0)
            else:
                normalized = np.clip(normalized * factor, 0.0, 1.0)
        elif stretch == "mtf":
            mid = 0.12
            numerator = (mid - 1.0) * normalized
            denominator = (2.0 * mid - 1.0) * normalized - mid
            normalized = np.clip(
                numerator / np.where(np.abs(denominator) < 1e-9, 1e-9, denominator),
                0.0,
                1.0,
            )
        result = np.rint(
            np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0) * 255.0
        ).astype(np.uint8)
    try:
        result = np.ascontiguousarray(result)
        setattr(result, "_astrostack_channel_status", channel_status)
    except Exception:
        pass
    return result[..., 0] if array.ndim == 2 else result


def create_preview(
    input_path: Path,
    output_path: Path,
    *,
    max_size: int = 1600,
    stretch: str = "linear",
    asinh_q: float = 8.0,
    scnr: bool = False,
    overwrite: bool = False,
    ghs_b: float | None = None,
    ghs_lp: float = 0.0,
    ghs_hp: float = 1.0,
    rgb_blend: bool = False,
) -> None:
    source = Path(input_path).resolve()
    output = Path(output_path).resolve()
    if not source.is_file():
        raise StackError(f"Input FITS file does not exist: {source}")
    if source == output:
        raise StackError("The preview output must not overwrite the input FITS.")
    if output.suffix.lower() != ".png":
        raise StackError("Preview output must use the .png extension.")
    if output.exists() and not overwrite:
        raise StackError(
            f"Preview already exists: {output}. Use --overwrite to replace it."
        )
    if max_size < 64:
        raise StackError("--max-size must be at least 64 pixels.")
    if stretch not in {"linear", "asinh", "ghs", "auto_ghs"}:
        raise StackError(
            "Preview stretch must be 'linear', 'asinh', 'ghs' or 'auto_ghs'."
        )
    if not math.isfinite(asinh_q) or asinh_q <= 0:
        raise StackError("--asinh-q must be finite and positive.")
    # SCNR (green-cast removal) is a DISPLAY toggle, like Siril's: it never
    # touches the FITS.  Default off — the stacked file keeps every photon.

    try:
        with fits.open(source, mode="readonly", memmap=False) as hdus:
            hdu = None
            for candidate in hdus:
                if getattr(candidate, "data", None) is not None:
                    hdu = candidate
                    break
            if hdu is None:
                raise StackError(f"FITS file has no image data: {source}")
            image_data = prepare_display_image(
                np.asarray(hdu.data),
                header=hdu.header,
            )
            shape = image_data.shape
            if len(shape) == 2:
                height, width = shape
                channels = 1
                axis_order = "gray"
            elif len(shape) == 3 and shape[2] == 3:
                height, width, channels = shape
                axis_order = "last"
            else:
                raise StackError(
                    "Preview supports 2D grayscale FITS and 3-channel RGB FITS; "
                    f"found shape {shape}."
                )
            if height < 1 or width < 1:
                raise StackError(f"FITS image dimensions must be positive: {shape}")

            sample_step = max(1, math.ceil(max(height, width) / 1024))
            if axis_order == "gray":
                sample = np.asarray(
                    image_data[::sample_step, ::sample_step], dtype=np.float32
                )
            else:
                sample = np.asarray(
                    image_data[::sample_step, ::sample_step, :], dtype=np.float32
                ).mean(axis=2)
            finite_sample = sample[np.isfinite(sample)]
            if finite_sample.size < 2:
                raise StackError("FITS image has too few finite pixels to preview.")
            zscale = ZScaleInterval()
            lower, upper = zscale.get_limits(finite_sample)
            if not math.isfinite(float(lower)) or not math.isfinite(float(upper)):
                raise StackError("Could not determine shared display limits.")
            if upper <= lower:
                lower = float(np.min(finite_sample))
                upper = float(np.max(finite_sample))
            if upper <= lower:
                raise StackError("FITS image has no displayable contrast.")
            limits = [(float(lower), float(upper))] * channels

            scale = max(1, math.ceil(max(height, width) / max_size))
            preview_height = math.ceil(height / scale)
            preview_width = math.ceil(width / scale)
            if stretch == "auto_ghs":
                from astrostack.stretch import auto_ghs_stretch, background_neutralization

                arr_f = np.asarray(image_data, dtype=np.float32)
                if not np.isfinite(arr_f).all():
                    med = float(np.nanmedian(arr_f)) if np.isfinite(arr_f).any() else 0.0
                    arr_f = np.where(np.isfinite(arr_f), arr_f, np.float32(med))
                work_img = (
                    arr_f
                    if (preview_height == height and preview_width == width)
                    else cv2.resize(
                        arr_f,
                        (preview_width, preview_height),
                        interpolation=cv2.INTER_AREA,
                    )
                )
                if channels == 3:
                    work_img, _ = background_neutralization(work_img, clip_negative=False)
                stretched = auto_ghs_stretch(work_img)
                if stretched.ndim == 2:
                    stretched = stretched[..., None]
                preview = np.nan_to_num(
                    stretched, nan=0.0, posinf=1.0, neginf=0.0
                ).astype(np.float32)
            else:
                preview = np.empty(
                    (preview_height, preview_width, channels), dtype=np.float32
                )
                for output_y, source_y in enumerate(range(0, height, scale)):
                    source_y_end = min(height, source_y + scale)
                    for channel, (lower, upper) in enumerate(limits):
                        tile = (
                            image_data[source_y:source_y_end, 0:width]
                            if axis_order == "gray"
                            else image_data[source_y:source_y_end, 0:width, channel]
                        )
                        resized = cv2.resize(
                            np.asarray(tile, dtype=np.float32),
                            (preview_width, 1),
                            interpolation=cv2.INTER_AREA,
                        ).reshape(preview_width)
                        normalized = np.clip(
                            (resized - lower) / (upper - lower), 0.0, 1.0
                        )
                        if stretch == "asinh":
                            normalized = (
                                np.arcsinh(asinh_q * normalized)
                                / np.arcsinh(asinh_q)
                            )
                        elif stretch == "ghs":
                            if ghs_b is not None:
                                from astrostack.stretch import ghs_payne_curve

                                # Payne GHS preview (item 21): shared luminance
                                # normalisation like legacy, with bias/shadow/
                                # highlight protection optics.
                                normalized = ghs_payne_curve(
                                    normalized, 5.0, 0.08,
                                    b=ghs_b, LP=ghs_lp, HP=ghs_hp,
                                ).astype(np.float32)
                            else:
                                from astrostack.stretch import ghs_curve

                                # GHS preview must share ONE normalisation across
                                # channels (per-channel re-normalisation here is what
                                # bleached colour in the old export path).
                                normalized = ghs_curve(
                                    normalized, stretch_factor=5.0, symmetry_point=0.08
                                ).astype(np.float32)
                        preview[output_y, :, channel] = np.nan_to_num(
                            normalized, nan=0.0, posinf=1.0, neginf=0.0
                        )
    except StackError:
        raise
    except (OSError, ValueError, cv2.error) as exc:
        raise StackError(f"Could not create preview from {source}: {exc}") from exc

    image = np.rint(np.clip(preview * 255.0, 0.0, 255.0)).astype(np.uint8)
    if channels == 3 and scnr:
        # Display-only SCNR: clamp green to min(R, B) per pixel.  Siril
        # semantics — removes the OSC green cast from the *preview* while the
        # FITS keeps the measured photons untouched.
        image[..., 1] = np.minimum(image[..., 1], np.minimum(image[..., 0], image[..., 2]))
    encoded_image = (
        cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        if channels == 1
        else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )
    success, encoded = cv2.imencode(".png", encoded_image)
    if not success:
        raise StackError(f"Could not encode preview image for {source}.")

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(encoded.tobytes())
    except OSError as exc:
        raise StackError(f"Could not write preview image {output}: {exc}") from exc


# ---------------------------------------------------------------------------
# FITS file → display array (Qt-free so tests can run headless)
# ---------------------------------------------------------------------------

def _fits_to_display_array(
    data: np.ndarray,
    stretch: str = "asinh",
    asinh_q: float = 8.0,
    percentile: float = 99.5,
    apply_negative_shift: bool = True,
    mtf_midtones: float = 0.12,
) -> np.ndarray:
    """Normalize a FITS array to uint8 for display."""
    data = np.asarray(data, dtype=np.float64)

    # Background extraction for grayscale: subtract sky pedestal.
    finite = data[np.isfinite(data)]
    if finite.size:
        thresh = np.percentile(finite, 25.0)
        sky = finite[finite <= thresh]
        bg = float(np.median(sky)) if sky.size else float(np.median(finite))
        data = data - bg

    # Handle negative values by shifting (per-image, for grayscale/mono).
    if apply_negative_shift and np.any(data < 0):
        data = data - np.nanmin(data)

    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return np.zeros(data.shape, dtype=np.uint8)

    # Use percentile-based scaling for better contrast. A higher black point
    # (5th percentile) keeps the sky background dark so faint nebula/galaxy
    # structure is not washed out by the negative tail.
    try:
        lo = np.percentile(finite, 5.0)
        hi = np.percentile(finite, percentile)
    except Exception:
        lo, hi = float(finite.min()), float(finite.max())

    if hi <= lo:
        hi = lo + 1.0

    normalized = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)

    if stretch == "asinh":
        q = max(asinh_q, 1e-6)
        normalized = np.arcsinh(q * normalized) / np.arcsinh(q)
    elif stretch == "mtf":
        mid = float(np.clip(mtf_midtones, 1e-6, 1.0 - 1e-6))
        num = (mid - 1.0) * normalized
        den = (2.0 * mid - 1.0) * normalized - mid
        normalized = np.clip(num / np.where(np.abs(den) < 1e-9, 1e-9, den), 0.0, 1.0)

    return np.rint(normalized * 255.0).astype(np.uint8)


def _downsample_preview_area(data: np.ndarray, max_dim: int) -> np.ndarray:
    """Anti-aliased INTER_AREA downsampling when max(H, W) > max_dim.

    Replaces point-striding (``[::step, ::step]``) so sub-2px stars do not
    alias and single-pixel shot noise is area-averaged rather than kept at
    100% variance.  NaN pixels are weighted out where partially present.
    """
    h, w = data.shape[:2]
    if max(h, w) <= max_dim:
        return data
    scale = max_dim / float(max(h, w))
    out_w = max(1, int(round(w * scale)))
    out_h = max(1, int(round(h * scale)))
    arr = np.ascontiguousarray(data, dtype=np.float32)
    if np.isfinite(arr).all():
        return cv2.resize(arr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    valid = np.isfinite(arr).astype(np.float32)
    safe = np.where(valid > 0.0, arr, 0.0)
    num = cv2.resize(safe, (out_w, out_h), interpolation=cv2.INTER_AREA)
    den = cv2.resize(valid, (out_w, out_h), interpolation=cv2.INTER_AREA)
    out = np.full_like(num, np.nan, dtype=np.float32)
    np.divide(num, den, out=out, where=den > 1e-6)
    return out


def _load_fits_preview(
    path: Path,
    max_dim: int = 2048,
    stretch: str = "linear",
    asinh_q: float = 8.0,
    mtf_midtones: float = 0.12,
    cfa_pattern_override: str | None = None,
    ghs_d: float = 5.0,
    black_point: float = 0.0,
    scnr_amount: float = 0.0,
    starless: bool = False,
    starless_strength: float = 1.0,
    mono: bool = False,
    awb: bool = DEFAULT_AWB,
    manual_lo_pct: float = DEFAULT_MANUAL_LO_PCT,
    manual_hi_pct: float = DEFAULT_MANUAL_HI_PCT,
    ghs_b: float | None = None,
    ghs_lp: float = 0.0,
    ghs_hp: float = 1.0,
    rgb_blend: bool = False,
) -> np.ndarray:
    """Load FITS and return a uint8 display array (H, W) or (H, W, 3)."""
    with fits.open(Path(path), mode="readonly", memmap=False) as hdul:
        data = None
        header = None
        for hdu in hdul:
            if getattr(hdu, "data", None) is not None:
                data = hdu.data
                header = hdu.header
                break
        if data is None:
            raise ValueError("No image data in FITS file")
        palette = fits_palette(path)
        data = prepare_display_image(
            np.asarray(data),
            header=header,
            cfa_pattern_override=cfa_pattern_override,
        )

    # Anti-aliased area downsample for large images (> max_dim)
    data = _downsample_preview_area(data, max_dim)

    if palette:
        # A scientifically palette-mapped image must never be colour-corrected:
        # SCNR, background neutralization AND gray-world AWB would un-map the
        # SII/Ha/OIII chemistry the palette exists to show (digest 48 A3 —
        # the asif branch honoured neither calibrate_color nor scnr before).
        scnr_amount = 0.0
        calibrate_color = False
        awb = False
    else:
        calibrate_color = True

    # ASIF-faithful modes run on the RAW debayered scale — no pedestal
    # subtraction, no neutralisation — because ASIFitsView's histogram
    # statistics expect the sky pedestal to still be present.
    if stretch in ("auto", "manual", "native"):
        return render_display_asif(
            data,
            mono=mono,
            awb=awb,
            stretch=stretch,
            manual_lo_pct=manual_lo_pct,
            manual_hi_pct=manual_hi_pct,
        )

    return render_display_uint8(
        data,
        stretch=stretch,
        asinh_q=asinh_q if asinh_q else DEFAULT_ASINH_Q,
        calibrate_color=calibrate_color,
        scnr_amount=scnr_amount,
        black_point=black_point,
        starless=starless,
        starless_strength=starless_strength,
        ghs_d=ghs_d,
        ghs_b=ghs_b,
        ghs_lp=ghs_lp,
        ghs_hp=ghs_hp,
        rgb_blend=rgb_blend,
        mono=mono,
    )
