"""Hierarchical phase-correlation translation estimator (ladder rung 4).

This module PROMOTES the surviving, measured hierarchical PC estimator from
``cfa.py`` privates (card 41 A.2 move table — bodies moved verbatim, math
untouched) and adds the peak/secondary ratio gate so it can serve as the
translation-only LAST RESORT of the registration ladder (plan v5 §2.3,
adjudication 25 ruling 1):

    star triangle + RANSAC -> relaxed floors -> WCS (separate card)
    -> hierarchical phase correlation, translation-only  <- this module
    -> reject with a typed reason

Accepted only when BOTH gates hold on the correlation surface of the
accepted stage (card 41 A.3):

    ratio      = c_peak / c_second >= PCParams.peak_ratio_min (1.5)
    c_second   = max(surface) outside a 2 px (Chebyshev) disk around the
                 wrapped integer peak
    response_z = (peak - mean) / std > 0          (legacy z-score gate)

Every failure raises :class:`astrostack.errors.PCRegistrationError` with a
typed reason — never a silent ``(0, 0)``: ``pc_flat_field`` (no valid
samples), ``pc_no_peak`` (flat/degenerate surface or non-positive z),
``pc_ratio_below_gate`` (secondary lobe too strong), ``pc_shift_out_of_bounds``
(wrapped shift beyond ``max_shift_frac`` of the frame — input-order class).

Plane choice (C3, frozen green): 3-plane input extracts the GREEN channel
(channels-first ``(3, H, W)`` -> plane 1; channels-last ``(H, W, 3)`` ->
``[..., 1]``); mono passes through.  Green matches the out-of-core
green-superpixel design and avoids the color-cast sensitivity of a shared
luminance stretch (AGENTS.md gotcha).

Hann window A/B validation plan (C1, card 41 A.4 — default ON, flip OFF only
on regression; the decision rides telemetry as ``pc_hann``):

1. E3/G1 synthetic ±60 px — ``tests.synth.frames.write_registration_lights`` +
   ``make_frame_shifts(large_drift=60)``, 30 frames, Hann ON vs OFF; gate:
   mean/max |err| < 0.2 px both arms (ON must not degrade).
2. F50 real (NGC7293 ``test150/`` staged subset): ratio distribution +
   accepted-frame count Hann ON vs OFF; accepted-PC rate must stay <= ~5 %
   on this star-rich set.
3. Q9 subpixel-bias table — synthetic at Seestar sampling (FWHM 2-2.5 px),
   shifts swept [0, 1) px x SNR {10, 20, 50, 100}; per-axis bias < 0.05 px is
   the evidence bar (0.2 px is the freeze gate) that decides the default
   ``subpixel`` method; table written to
   ``reports/perf_cpu_gpu/q9_bias_table.json``.

Guard: Hann is skipped when ``min(H, W) < 512`` (card 28 §7.5 — the taper
eats the ±60 px overlap on small frames).

References: Guizar-Sicairos et al. (2008) DFT upsampled subpixel refinement;
Reddy/Kaithi/Chatterji (1996) phase correlation; digest
``13_registration_astrometry.md`` §4; research card
``28_research_card_p2_pc_path.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging

import cv2
import numpy as np

from astrostack.errors import PCRegistrationError, StackError

# CAP-EXCEED(file>400): promoted move-table module (card 41 A.2) — the
# measured estimator bodies plus the ratio gate, params and the A/B plan
# docs live together by contract; splitting the promoted estimator would
# fork the one-algorithm-one-implementation rule (doctrine 26 §7).
logger = logging.getLogger(__name__)

__all__ = [
    "PCParams",
    "PCEstimate",
    "estimate_pc_translation",
    "extract_registration_plane",
    "peak_secondary_ratio",
    "phase_correlate_surface",
    "prepare_phase_image",
    "refine_subpixel_guizar_1d",
    "resample_1d",
    "parabolic_offset",
]

# Secondary-peak exclusion radius (Chebyshev px) around the wrapped integer
# peak — provisional per card 41 A.3 / C2; validated by the F50 ratio
# distribution + the two-lobe golden vector; sensitivity over {1, 2, 3} is
# recorded in telemetry, never silently retuned.
PC_EXCLUDE_RADIUS_PX = 2

# Hann guard: skip windowing below this many rows/cols (card 28 §7.5).
PC_HANN_MIN_SIDE_PX = 512


# ---------------------------------------------------------------------------
# Promoted from cfa.py:205-284 (bodies verbatim, renamed per card 41 A.2)
# ---------------------------------------------------------------------------

def phase_correlate_surface(
    reference: np.ndarray,
    moving: np.ndarray,
    *,
    fft_backend: str | None = None,
) -> np.ndarray:
    """Return the phase-only cross-correlation surface of two images.

    ``surface[i, j]`` is the correlation at a cyclic shift of ``(i, j)`` pixels,
    so an image that moved by ``(dx, dy)`` peaks at ``(dy, dx)``.

    The FFT dispatch (``_rfft2``/``_irfft2``/``_fft_backend``) stays in
    ``astrostack.cfa`` per card 41 A.2 (pyFFTW backend selection used by
    tests); it is imported lazily here to avoid the cfa <-> phase import
    cycle (cfa re-imports this module's names as compat shims).
    """
    from astrostack.cfa import _irfft2, _rfft2

    spectra = np.conj(_rfft2(reference, fft_backend)) * _rfft2(
        moving, fft_backend
    )
    magnitude = np.abs(spectra)
    spectra = np.divide(
        spectra,
        magnitude,
        out=np.zeros_like(spectra),
        where=magnitude > 0,
    )
    return _irfft2(spectra, reference.shape, fft_backend=fft_backend)


def parabolic_offset(values: np.ndarray) -> float:
    """Sub-sample peak offset of three samples, in units of the sample step."""
    left, centre, right = (float(value) for value in values)
    denominator = left - 2.0 * centre + right
    if denominator == 0.0:
        return 0.0
    return float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))


def refine_subpixel_guizar_1d(
    surface: np.ndarray,
    integer_dx: int,
    integer_dy: int,
    *,
    order: int = 256,
    half_width: float = 1.0,
) -> tuple[float, float]:
    """Refine an integer correlation peak by resampling its 1-D profiles.

    The phase-correlation peak of a smooth, band-limited star field is a broad
    lobe, so a three-point parabola on the integer grid under-estimates the
    shift by up to 35 % of a pixel (finding A5).  The row and column through
    the peak are instead resampled with the DFT at ``order`` points per pixel
    and the maximum is polished with a parabola on that fine grid.
    """
    height, width = surface.shape
    centre_y = int(round(integer_dy)) % height
    centre_x = int(round(integer_dx)) % width
    offsets = np.arange(-half_width, half_width + 1e-9, 1.0 / order)

    row = np.roll(surface[centre_y, :], -centre_x)
    column = np.roll(surface[:, centre_x], -centre_y)
    row_fine = resample_1d(row, offsets)
    column_fine = resample_1d(column, offsets)

    row_peak = int(np.argmax(row_fine))
    column_peak = int(np.argmax(column_fine))
    row_window = row_fine[max(0, row_peak - 1) : row_peak + 2]
    column_window = column_fine[max(0, column_peak - 1) : column_peak + 2]
    if len(row_window) < 3 or len(column_window) < 3:
        # Fine-grid edge peak: the parabola polish needs 3 samples.  The GPU
        # twin degrades to the fine-grid position here (registration_gpu.py
        # per-frame fallback); the CPU path raises the typed reason
        # (card 41 A.6) instead of the historical unpack crash.
        raise PCRegistrationError(
            "pc_no_peak",
            "subpixel peak at the fine-grid edge (< 3 samples for the "
            "parabola polish)",
        )
    sub_x = parabolic_offset(row_window) / order
    sub_y = parabolic_offset(column_window) / order
    return (
        integer_dx + offsets[row_peak] + sub_x,
        integer_dy + offsets[column_peak] + sub_y,
    )


def resample_1d(values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Sample a periodic 1-D signal at fractional sample offsets."""
    count = values.size
    frequencies = np.fft.fftfreq(count)
    spectra = np.fft.fft(values)
    kernel = np.exp(2j * np.pi * np.outer(offsets, frequencies))
    return np.real(kernel @ spectra)


def prepare_phase_image(image: np.ndarray, *, hann: bool = False) -> np.ndarray:
    """High-pass, zero-mean float32 registration image (shared by estimators).

    NO clipping here — measured failure mode: any percentile/MAD clip of the
    high-pass (0.5/99.5, symmetric MAD, even 99.999 upper) flattens the
    brightest star cores into top-hats, the common background/vignetting
    zero-lag correlation wins, and large true shifts (measured: 60 px on
    Seestar frames) are reported as (0, 0) — the stack then smears every star
    into a 40-px trail.  The phase-only correlation is scale-invariant, so
    outliers are harmless; only zero-mean is required.

    ``hann=True`` applies the separable 2-D Hann window (card 28 §2.5, digest
    13 §4.3) after the zero-mean step to suppress edge-discontinuity leakage;
    the caller enforces the ``min(H, W) >= 512`` guard (card 28 §7.5).
    """
    values = image.astype(np.float32, copy=True)
    invalid = ~np.isfinite(values)
    if np.all(invalid):
        raise StackError("Registration image contains no valid green CFA samples.")
    if np.any(invalid):
        valid_values = values[~invalid]
        fill = float(np.median(valid_values))
        values[invalid] = fill
        values = cv2.inpaint(
            values,
            invalid.astype(np.uint8) * 255,
            inpaintRadius=3,
            flags=cv2.INPAINT_TELEA,
        )
    background = cv2.GaussianBlur(values, (0, 0), sigmaX=3.0)
    highpass = values - background
    highpass -= np.mean(highpass, dtype=np.float64)
    if hann:
        height, width = highpass.shape
        highpass = highpass * (
            np.hanning(height).astype(np.float32)[:, None]
            * np.hanning(width).astype(np.float32)[None, :]
        )
    return np.ascontiguousarray(highpass, dtype=np.float32)


def _coarse_peak(
    reference: np.ndarray,
    moving: np.ndarray,
    *,
    fft_backend: str | None = None,
) -> tuple[float, float, float]:
    """Integer phase-correlation peak (cheap guidance for the hierarchical stage).

    The coarse stage only has to localize the true peak within the fine
    window, so the subpixel refinement of the single-stage core is skipped.
    """
    surface = phase_correlate_surface(reference, moving, fft_backend=fft_backend)
    mean = float(np.mean(surface))
    spread = float(np.std(surface))
    peak_y, peak_x = np.unravel_index(np.argmax(surface), surface.shape)
    response = (float(surface[peak_y, peak_x]) - mean) / spread
    if not np.isfinite((peak_x, peak_y, response)).all() or spread <= 0 or response <= 0:
        raise StackError("Coarse registration stage could not find a reliable peak.")
    return float(peak_x), float(peak_y), float(response)


# ---------------------------------------------------------------------------
# New: plane extraction, ratio gate, params, estimator (card 41 A.2/A.3/A.6)
# ---------------------------------------------------------------------------

def extract_registration_plane(
    image: np.ndarray,
    plane: str = "green",
) -> np.ndarray:
    """Extract the registration plane from a frame.

    Mono (2-D) passes through unchanged; 3-plane input extracts the GREEN
    channel — channels-first ``(3, H, W)`` -> plane 1, channels-last
    ``(H, W, 3)`` -> ``[..., 1]`` (C3 frozen: green, NOT luminance — the
    shared-luminance stretch is color-cast sensitive, AGENTS.md gotcha).
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr
    if plane != "green":
        raise StackError(f"Unsupported registration plane: {plane!r}")
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        return arr[1]
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return arr[..., 1]
    raise StackError(
        "Registration input must be 2-D or 3-plane (3, H, W) / (H, W, 3); "
        f"got shape {arr.shape}."
    )


def peak_secondary_ratio(
    surface: np.ndarray,
    peak_y: int,
    peak_x: int,
    *,
    radius: int = PC_EXCLUDE_RADIUS_PX,
    peak: float | None = None,
) -> float:
    """Peak/secondary ratio of a correlation surface (card 41 A.3, frozen).

    ``c_second`` is the maximum of ``surface`` outside a ``radius`` px
    (Chebyshev) disk around the wrapped integer peak ``(peak_y, peak_x)``;
    ``c_peak`` is ``peak`` when given (the accepted stage's chosen value —
    the origin-override case uses the origin 3x3 max) else
    ``surface[peak_y, peak_x]``.  A non-positive or non-finite secondary
    means the peak dominates absolutely: the ratio is infinite.
    """
    height, width = surface.shape
    py = int(peak_y) % height
    px = int(peak_x) % width
    yy, xx = np.mgrid[0:height, 0:width]
    disk = (np.abs(yy - py) <= radius) & (np.abs(xx - px) <= radius)
    outside = surface[~disk]
    c_peak = float(peak) if peak is not None else float(surface[py, px])
    if outside.size == 0:
        c_second = 0.0
    else:
        c_second = float(np.max(outside))
    if not np.isfinite(c_second) or c_second <= 0.0:
        return float("inf")
    return c_peak / c_second


@dataclass(frozen=True)
class PCParams:
    """Frozen parameter bundle for the PC last-resort estimator (card 28 §5)."""

    levels: tuple[int, ...] = (4, 1)  # coarse decimation factors, first->last
    fine_window: int = 8              # (2*w+1)^2 cyclic search around the coarse prediction
    refine_order: int = 32            # DFT samples per pixel (GS-1D)
    subpixel: str = "guizar1d"        # "guizar1d" (Foroosh only as future diagnostic)
    hann: bool = True                 # 13 §4.3; skipped when min(H, W) < 512 (card 28 §7.5)
    peak_ratio_min: float = 1.5       # 13 §4.5; digest 22 §1.3 "Peak gate >= 1.5 else fail"
    saturation_mask: bool = False     # Q13: mask ==65535 + 1-px dilation -> inpaint (opt-in)
    max_shift_frac: float = 0.5       # legacy guard cfa.py:463-467 (post-wrap |shift| bound)
    plane: str = "green"              # C3 frozen green (color-cast-safe)


@dataclass(frozen=True)
class PCEstimate:
    """Accepted PC estimate: measured displacement + gate evidence.

    ``(dx, dy)`` is the MEASURED displacement of ``mov`` content relative to
    ``ref`` in pixels (the surface peaks at the displacement; the pipeline
    warp consumes ``[[1, 0, dx], [0, 1, dy]]`` so content moves ``-t`` —
    exactly one negation end-to-end, card 28 §7.9).
    """

    dx: float
    dy: float
    peak_ratio: float      # c_peak / c_second (gate >= PCParams.peak_ratio_min)
    response_z: float      # legacy (peak - mean) / std (must be > 0)
    subpixel_method: str   # which refine produced dx, dy
    level_used: int        # decimation of the accepted stage (1 = full res)
    hann: bool             # whether the Hann window was actually applied


def _mask_saturated(image: np.ndarray) -> np.ndarray:
    """Mask saturated samples (== 65535 + 1-px dilation) as NaN (Q13).

    The NaN samples flow into ``prepare_phase_image``'s existing
    median-fill + TELEA-inpaint path.  Phase-only correlation is
    scale-invariant so clipping is banned (cfa.py:288-297); this masks the
    saturated INPUT samples instead so moving blobs cannot mint secondary
    peaks (M45 carries hundreds of 65535 clips/frame).
    """
    values = np.asarray(image, dtype=np.float32)
    saturated = values == 65535.0
    if not saturated.any():
        return values
    dilated = cv2.dilate(
        saturated.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)
    ).astype(bool)
    masked = values.copy()
    masked[dilated] = np.nan
    return masked


def _wrap_signed(value: float, size: int) -> float:
    """Smallest signed equivalent of a cyclic displacement on ``size`` samples."""
    return (value + size / 2.0) % size - size / 2.0


def _run_single_stage(
    ref_prepared: np.ndarray,
    mov_prepared: np.ndarray,
    params: PCParams,
    *,
    fft_backend: str | None = None,
) -> tuple[float, float, float, float]:
    """Single-stage branch: global peak + z + ratio + subpixel (no coarse prior).

    This is the promoted ``cfa._phase_shift_core`` single-stage flow with the
    ratio gate added and typed errors — the fold target named by the card 41
    A.2 move table.  Returns the UNWRAPPED refined ``(dx, dy)`` surface
    units plus ``(chosen_value, ratio)`` for the gates.
    """
    surface = phase_correlate_surface(ref_prepared, mov_prepared, fft_backend=fft_backend)
    peak_y, peak_x = np.unravel_index(np.argmax(surface), surface.shape)
    mean = float(np.mean(surface))
    spread = float(np.std(surface))
    chosen_value = float(surface[peak_y, peak_x])
    if (
        not np.isfinite((chosen_value, mean, spread)).all()
        or spread <= 0
        or chosen_value <= 0
    ):
        raise PCRegistrationError(
            "pc_no_peak",
            f"degenerate surface (peak={chosen_value!r}, mean={mean!r}, "
            f"std={spread!r})",
        )
    response = (chosen_value - mean) / spread
    if response <= 0:
        raise PCRegistrationError(
            "pc_no_peak", f"non-positive response z ({response!r})"
        )
    ratio = peak_secondary_ratio(surface, int(peak_y), int(peak_x), peak=chosen_value)
    refined_x, refined_y = refine_subpixel_guizar_1d(
        surface, int(peak_x), int(peak_y), order=params.refine_order
    )
    if not np.isfinite((refined_x, refined_y)).all():
        raise PCRegistrationError(
            "pc_no_peak", "subpixel refinement produced a non-finite shift"
        )
    return float(refined_x), float(refined_y), float(response), float(ratio)


def _run_hierarchical(
    ref_prepared: np.ndarray,
    mov_prepared: np.ndarray,
    params: PCParams,
    *,
    fft_backend: str | None = None,
) -> tuple[float, float, float, float, int]:
    """Coarse->fine ladder: returns refined full-res (dx, dy), z, ratio, level.

    Stage 1 runs phase correlation on the coarsely downsampled prepared
    images (global argmax, cheap guidance).  The final (last) level computes
    the surface at that decimation, restricts the integer peak to the
    ``(2*fine_window+1)**2`` cyclic window around the coarse prediction, and
    applies the strong-zero-lag origin override ported unchanged from
    ``cfa.py:430-446``.  A degenerate coarse stage falls back to the exact
    single-stage branch (measured legacy behavior; both paths end in the
    same typed gates — no silent fallback).
    """
    prior_dx = prior_dy = None
    cumulative_scale = 1
    ref_coarse = ref_prepared
    mov_coarse = mov_prepared

    for scale in params.levels[:-1]:
        cumulative_scale *= scale
        ref_coarse = cv2.resize(
            ref_coarse,
            (max(1, ref_coarse.shape[1] // scale), max(1, ref_coarse.shape[0] // scale)),
            interpolation=cv2.INTER_AREA,
        )
        mov_coarse = cv2.resize(
            mov_coarse,
            (max(1, mov_coarse.shape[1] // scale), max(1, mov_coarse.shape[0] // scale)),
            interpolation=cv2.INTER_AREA,
        )
        try:
            dx_coarse, dy_coarse, _response = _coarse_peak(
                ref_coarse, mov_coarse, fft_backend=fft_backend
            )
        except (StackError, ZeroDivisionError):
            # Degenerate coarse stage (incl. the flat-surface 0/0 spread):
            # fall back to the single-stage branch.
            dx, dy, response, ratio = _run_single_stage(
                ref_prepared, mov_prepared, params,
                fft_backend=fft_backend,
            )
            return dx, dy, response, ratio, 1
        # Coarse guidance in full-resolution units (unwrapped, as legacy).
        prior_dx = float(dx_coarse) * cumulative_scale
        prior_dy = float(dy_coarse) * cumulative_scale

    # Fine stage: always computed from the FULL-resolution prepared images
    # (the coarse working copies above are guidance only — legacy recomputes
    # the full-res surface at cfa.py:420).
    fine_scale = params.levels[-1]
    ref_level = ref_prepared
    mov_level = mov_prepared
    if fine_scale != 1:
        ref_level = cv2.resize(
            ref_level,
            (max(1, ref_level.shape[1] // fine_scale), max(1, ref_level.shape[0] // fine_scale)),
            interpolation=cv2.INTER_AREA,
        )
        mov_level = cv2.resize(
            mov_level,
            (max(1, mov_level.shape[1] // fine_scale), max(1, mov_level.shape[0] // fine_scale)),
            interpolation=cv2.INTER_AREA,
        )
    fine_height, fine_width = ref_level.shape
    surface = phase_correlate_surface(ref_level, mov_level, fft_backend=fft_backend)
    mean = float(np.mean(surface))
    spread = float(np.std(surface))
    if not np.isfinite((mean, spread)).all() or spread <= 0:
        raise PCRegistrationError(
            "pc_no_peak", f"degenerate surface (mean={mean!r}, std={spread!r})"
        )

    if prior_dx is None:
        # Single-level ladder (levels == (1,)): global argmax, no override.
        py0, px0 = np.unravel_index(np.argmax(surface), surface.shape)
        xs = ys = None
    else:
        px0 = int(round(prior_dx / fine_scale)) % fine_width
        py0 = int(round(prior_dy / fine_scale)) % fine_height
        xs = (np.arange(-params.fine_window, params.fine_window + 1) + px0) % fine_width
        ys = (np.arange(-params.fine_window, params.fine_window + 1) + py0) % fine_height

    origin_in_window = bool(xs is not None and 0 in xs and 0 in ys)
    if xs is None:
        chosen_value = float(surface[py0, px0])
        integer_x, integer_y = int(px0), int(py0)
        use_origin = False
    else:
        win = surface[np.ix_(ys, xs)]
        wy, wx = np.unravel_index(np.argmax(win), win.shape)
        peak_value = float(win[wy, wx])
        use_origin = False
        if not origin_in_window:
            origin_window = surface[
                np.ix_((np.arange(-1, 2)) % fine_height, (np.arange(-1, 2)) % fine_width)
            ]
            if float(np.max(origin_window)) > peak_value:
                use_origin = True
        if use_origin:
            chosen_value = float(np.max(origin_window))
            integer_x = integer_y = 0
        else:
            chosen_value = peak_value
            integer_x = int(xs[wx])
            integer_y = int(ys[wy])

    response = (chosen_value - mean) / spread
    if not np.isfinite(response) or chosen_value <= 0 or response <= 0:
        raise PCRegistrationError(
            "pc_no_peak", f"non-positive response z ({response!r})"
        )
    ratio = peak_secondary_ratio(
        surface, integer_y, integer_x, peak=chosen_value
    )
    refined_x, refined_y = refine_subpixel_guizar_1d(
        surface, integer_x, integer_y, order=params.refine_order
    )
    if not np.isfinite((refined_x, refined_y)).all():
        raise PCRegistrationError(
            "pc_no_peak", "subpixel refinement produced a non-finite shift"
        )
    refined_x *= fine_scale
    refined_y *= fine_scale
    return float(refined_x), float(refined_y), float(response), float(ratio), int(fine_scale)


def estimate_pc_translation(
    reference: np.ndarray,
    moving: np.ndarray,
    params: PCParams | None = None,
    *,
    fft_backend: str | None = None,
) -> PCEstimate:
    """Hierarchical PC translation estimate with the ratio gate (ladder rung 4).

    Raises :class:`PCRegistrationError` with a typed reason on every
    estimator-internal failure — never returns a silent ``(0, 0)``:
    ``pc_flat_field`` (no valid samples), ``pc_no_peak`` (flat surface /
    non-positive z), ``pc_ratio_below_gate`` (peak/secondary <
    ``peak_ratio_min``), ``pc_shift_out_of_bounds`` (wrapped shift beyond
    ``max_shift_frac`` of the frame — the input-order guard, card 28 §7.8).
    """
    params = params or PCParams()
    ref_plane = extract_registration_plane(reference, params.plane)
    mov_plane = extract_registration_plane(moving, params.plane)
    if ref_plane.shape != mov_plane.shape or ref_plane.ndim != 2:
        raise StackError("Registration images must be same-size 2D arrays.")
    if min(ref_plane.shape) < 32:
        raise StackError("Registration requires at least 32 pixels per axis.")

    height, width = ref_plane.shape
    if not np.isfinite(ref_plane).any() or not np.isfinite(mov_plane).any():
        raise PCRegistrationError(
            "pc_flat_field",
            "registration image contains no valid samples (all NaN/Inf)",
        )
    if params.saturation_mask:
        ref_plane = _mask_saturated(ref_plane)
        mov_plane = _mask_saturated(mov_plane)

    hann_effective = bool(params.hann) and min(height, width) >= PC_HANN_MIN_SIDE_PX
    ref_prepared = prepare_phase_image(ref_plane, hann=hann_effective)
    mov_prepared = prepare_phase_image(mov_plane, hann=hann_effective)

    if len(params.levels) == 1:
        dx, dy, response, ratio = _run_single_stage(
            ref_prepared, mov_prepared, params,
            fft_backend=fft_backend,
        )
        level_used = int(params.levels[0])
    else:
        dx, dy, response, ratio, level_used = _run_hierarchical(
            ref_prepared, mov_prepared, params,
            fft_backend=fft_backend,
        )

    # Surface is cyclic: report the smallest signed shift, then apply the
    # legacy |shift| > max_shift_frac * frame guard (input-order class).
    dx = _wrap_signed(dx, width)
    dy = _wrap_signed(dy, height)
    # Peak/secondary ratio gate (card 41 A.3, frozen): measured on the
    # correlation surface of the accepted stage.  A non-positive secondary
    # (ratio = inf) means the peak dominates absolutely — the formula
    # "accept iff ratio >= peak_ratio_min" accepts it; only NaN fails.
    if np.isnan(ratio) or ratio < params.peak_ratio_min:
        raise PCRegistrationError(
            "pc_ratio_below_gate",
            f"peak/secondary ratio {ratio:.3f} < {params.peak_ratio_min:g} "
            f"(accepted stage level {level_used})",
        )
    if abs(dx) > width * params.max_shift_frac or abs(dy) > height * params.max_shift_frac:
        raise PCRegistrationError(
            "pc_shift_out_of_bounds",
            f"wrapped shift ({dx:.3f}, {dy:.3f}) exceeds "
            f"{params.max_shift_frac:g}x frame ({width}x{height}) — "
            "check the input order",
        )
    if not np.isfinite((dx, dy, response)).all():
        raise PCRegistrationError(
            "pc_no_peak", "non-finite estimate components"
        )
    return PCEstimate(
        dx=float(dx),
        dy=float(dy),
        peak_ratio=float(ratio),
        response_z=float(response),
        subpixel_method=str(params.subpixel),
        level_used=int(level_used),
        hann=bool(hann_effective),
    )
