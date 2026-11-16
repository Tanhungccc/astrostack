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
from scipy.spatial import cKDTree

from astrostack.errors import PCRegistrationError, StackError

# Reference-frame caches for the star-map guard (S1/A1).  The guard runs once
# per frame against the SAME reference array; recomputing its star map and
# centroids every frame cost ~1.17 s/frame.  Caches hold a strong reference
# to the array (so its id cannot be reused) and one entry per kind; a
# different reference object or parameter invalidates them.  Every cached
# value is the exact output of the uncached function (bit-identical).
_REFERENCE_STAR_MAP_CACHE: tuple[np.ndarray, float, np.ndarray, int] | None = None
_REFERENCE_CENTROID_CACHE: tuple[np.ndarray, int, np.ndarray] | None = None


def _cached_reference_star_map(
    reference: np.ndarray, *, k_sigma: float
) -> tuple[np.ndarray, int]:
    """``star_map_image`` for a run's reference frame, computed once."""
    global _REFERENCE_STAR_MAP_CACHE
    array = np.asarray(reference)
    cached = _REFERENCE_STAR_MAP_CACHE
    if cached is not None and cached[0] is array and cached[1] == float(k_sigma):
        return cached[2], cached[3]
    star_map, count = star_map_image(array, k_sigma=k_sigma)
    _REFERENCE_STAR_MAP_CACHE = (array, float(k_sigma), star_map, int(count))
    return star_map, int(count)


def _cached_reference_centroids(
    reference: np.ndarray, *, max_stars: int
) -> np.ndarray:
    """``star_centroids`` for a run's reference frame, computed once."""
    global _REFERENCE_CENTROID_CACHE
    array = np.asarray(reference)
    cached = _REFERENCE_CENTROID_CACHE
    if cached is not None and cached[0] is array and cached[1] == int(max_stars):
        return cached[2]
    points = star_centroids(array, max_stars=int(max_stars))
    _REFERENCE_CENTROID_CACHE = (array, int(max_stars), points)
    return points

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


def star_map_image(
    image: np.ndarray,
    *,
    k_sigma: float = 8.0,
    max_stars: int = 4000,
    box: int = 5,
    subpixel: bool = True,
) -> tuple[np.ndarray, int]:
    """Sparse map with a 1 at every compact source; 0 elsewhere.

    Why this exists (measured 2026-11-10, Eagle/M16 475-frame stack): a
    fixed-pattern (static sensor) signal shared by every frame correlates at
    ZERO lag with amplitude 0.25, while the dithered sky correlates at the
    true shift with amplitude 0.010 — 25x weaker.  Phase correlation
    therefore locks onto (0, 0), the frames are stacked unaligned, and the
    master ends up flat (max 1 588 ADU vs 10 982 for one frame through the
    same pipeline; every star erased).  Replacing the image by its sparse
    star map drops the zero-lag value to 0.000 and puts the true peak at
    (-15, +26) px, exactly the offset measured independently from star
    centroid matching.
    """
    values = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(values)
    sky = float(np.median(values[finite])) if finite.any() else 0.0
    spread = 1.4826 * float(np.median(np.abs(values[finite] - sky))) if finite.any() else 0.0
    spread = max(spread, 1e-6)
    work = np.where(finite, values, sky).astype(np.float32)
    # Peaks must be found on the UNSMOOTHED quarter-sample image: these stars
    # are 1-2 px wide, so even a sigma=1 blur removes ~40% of the peak and the
    # 8-sigma gate then keeps 7 stars instead of 44 (measured).
    local_max = work >= cv2.dilate(work, np.ones((box, box), np.uint8))
    ys = xs = np.empty(0, dtype=np.int64)
    for gate in (k_sigma, 5.0, 3.5):
        peaks = local_max & (work > sky + gate * spread)
        ys, xs = np.nonzero(peaks)
        if ys.size >= 3 * max_stars or ys.size >= 40:
            break
    if ys.size > max_stars:
        order = np.argsort(work[ys, xs])[::-1][:max_stars]
        ys, xs = ys[order], xs[order]
    star_map = np.zeros(values.shape, dtype=np.float32)
    if subpixel:
        # Splat each peak at its sub-pixel centroid.  A hard 1.0 per peak
        # quantises the map to whole pixels, which biases the correlation by
        # up to 0.25 px (measured: true 0.35 px -> 0.20 px) and that bias is
        # what blurred the stack.
        cys, cxs = _centroids_maybe_batch(work, ys, xs)
        for index, (y, x) in enumerate(zip(ys, xs)):
            fy, fx = cys[index], cxs[index]
            if not (np.isfinite(fy) and np.isfinite(fx)):
                fy, fx = float(y), float(x)
            y0, x0 = int(np.floor(fy)), int(np.floor(fx))
            wy, wx = fy - y0, fx - x0
            for dy, wy_ in ((0, 1.0 - wy), (1, wy)):
                for dx, wx_ in ((0, 1.0 - wx), (1, wx)):
                    yy, xx = y0 + dy, x0 + dx
                    if 0 <= yy < star_map.shape[0] and 0 <= xx < star_map.shape[1]:
                        star_map[yy, xx] += np.float32(wy_ * wx_)
    else:
        star_map[ys, xs] = 1.0
    return star_map, int(ys.size)


def _centroid(image: np.ndarray, y: int, x: int, radius: int = 2) -> tuple[float, float] | None:
    """Flux-weighted centroid of one source inside its ``radius`` box."""
    height, width = image.shape
    y0, y1 = max(y - radius, 0), min(y + radius + 1, height)
    x0, x1 = max(x - radius, 0), min(x + radius + 1, width)
    cut = np.asarray(image[y0:y1, x0:x1], dtype=np.float64)
    sky = float(np.median(cut))
    weights = cut - sky
    weights[weights < 0] = 0.0
    total = weights.sum()
    if total <= 0:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return float((weights * yy).sum() / total), float((weights * xx).sum() / total)


def _centroids_batch(
    image: np.ndarray, ys: np.ndarray, xs: np.ndarray, radius: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Batched ``_centroid`` for many sources; NaN rows mean no flux.

    Interior sources use one gathered ``(N, 2r+1, 2r+1)`` window, which keeps
    the same float64 median / C-order pairwise sums as the per-star path
    (the windows are contiguous slices of the same array).  Sources within
    ``radius`` of a border fall back to :func:`_centroid` so clipped windows
    stay exact.
    """
    values = np.asarray(image)
    ys = np.asarray(ys, dtype=np.int64).reshape(-1)
    xs = np.asarray(xs, dtype=np.int64).reshape(-1)
    out = np.full((ys.size, 2), np.nan, dtype=np.float64)
    if ys.size == 0:
        return out[:, 0], out[:, 1]
    height, width = values.shape
    interior = (
        (ys >= radius) & (ys < height - radius)
        & (xs >= radius) & (xs < width - radius)
    )
    if interior.any():
        iy = ys[interior][:, None] + np.arange(-radius, radius + 1)
        ix = xs[interior][:, None] + np.arange(-radius, radius + 1)
        windows = values[iy[:, :, None], ix[:, None, :]].astype(np.float64)
        count = windows.shape[0]
        sky = np.median(windows.reshape(count, -1), axis=1)
        weights = np.maximum(windows - sky[:, None, None], 0.0)
        total = weights.sum(axis=(1, 2))
        valid = total > 0.0
        yy = iy[:, :, None].astype(np.float64)
        xx = ix[:, None, :].astype(np.float64)
        cy = np.full(count, np.nan)
        cx = np.full(count, np.nan)
        if valid.any():
            cy[valid] = (
                (weights[valid] * yy[valid]).sum(axis=(1, 2)) / total[valid]
            )
            cx[valid] = (
                (weights[valid] * xx[valid]).sum(axis=(1, 2)) / total[valid]
            )
        out[interior, 0] = cy
        out[interior, 1] = cx
    for index in np.nonzero(~interior)[0]:
        centroid = _centroid(values, int(ys[index]), int(xs[index]), radius)
        if centroid is not None:
            out[index] = centroid
    return out[:, 0], out[:, 1]


def _centroids_maybe_batch(
    image: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    radius: int = 2,
    *,
    threshold: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-star centroid for sparse fields, batched gather for dense ones.

    Measured on a real 140-peak green plane: the batched 5x5 gather costs
    0.054 s while 140 per-star slices cost 0.0056 s (advanced indexing and
    per-row median dominate).  The batch only pays off for the dense star
    maps (thousands of peaks), so the threshold keeps both regimes exact.
    """
    if len(ys) < int(threshold):
        out = np.full((len(ys), 2), np.nan, dtype=np.float64)
        for index, (y, x) in enumerate(zip(ys, xs)):
            centroid = _centroid(image, int(y), int(x), radius)
            if centroid is not None:
                out[index] = centroid
        return out[:, 0], out[:, 1]
    return _centroids_batch(image, ys, xs, radius)


def refine_shift_with_centroids(
    reference: np.ndarray,
    moving: np.ndarray,
    dx: float,
    dy: float,
    *,
    k_sigma: float = 8.0,
    match_radius: float = 3.0,
    min_matches: int = 8,
) -> tuple[float, float, int]:
    """Sub-pixel shift from matched star centroids (kills the 1-2 px slop).

    Correlating sparse star maps fixes the static-pattern trap but the peak
    position is quantised to the star positions, which left a residual blur
    over a 60-frame stack (measured: 0.25x the single-frame star area).  Here
    the coarse shift only pairs up stars; the shift itself comes from
    flux-weighted centroids, which are accurate to ~0.05 px.
    """
    ref_map, _ = _cached_reference_star_map(reference, k_sigma=k_sigma)
    mov_map, _ = star_map_image(moving, k_sigma=k_sigma)
    ref_ys, ref_xs = np.nonzero(ref_map)
    mov_ys, mov_xs = np.nonzero(mov_map)
    if ref_ys.size < min_matches or mov_ys.size < min_matches:
        return dx, dy, 0
    pred_y = ref_ys + dy
    pred_x = ref_xs + dx
    tree = cKDTree(np.stack([mov_ys, mov_xs], axis=1))
    dist, index = tree.query(np.stack([pred_y, pred_x], axis=1), k=1)
    keep = dist <= match_radius
    if keep.sum() < min_matches:
        return dx, dy, 0
    offs = []
    keep_indices = np.nonzero(keep)[0]
    matched = index[keep_indices]
    ref_centroids = _centroids_maybe_batch(
        reference, ref_ys[keep_indices], ref_xs[keep_indices]
    )
    mov_centroids = _centroids_maybe_batch(
        moving, mov_ys[matched], mov_xs[matched]
    )
    for i in range(keep_indices.size):
        rc = (ref_centroids[0][i], ref_centroids[1][i])
        mc = (mov_centroids[0][i], mov_centroids[1][i])
        if not (np.isfinite(rc).all() and np.isfinite(mc).all()):
            continue
        offs.append((mc[0] - rc[0], mc[1] - rc[1]))
    if len(offs) < min_matches:
        return dx, dy, 0
    arr = np.asarray(offs)
    # Trim the tails (mismatches) before taking the median.
    med = np.median(arr, axis=0)
    dev = np.abs(arr - med).max(axis=1)
    keep2 = dev <= max(1.5, 3.0 * float(np.median(dev)))
    if keep2.sum() >= min_matches:
        arr = arr[keep2]
    return float(np.median(arr[:, 1])), float(np.median(arr[:, 0])), int(arr.shape[0])


def refine_shift_by_sharpness(
    reference: np.ndarray,
    moving: np.ndarray,
    dx: float,
    dy: float,
    *,
    radius: float = 0.75,
    step: float = 0.25,
    crop: int = 512,
) -> tuple[float, float]:
    """Pick the shift, inside ``radius``, that leaves the sharpest stars.

    The sparse star map removes the static-pattern trap but still leaves
    ~0.2-0.5 px of slop (crowded fields mis-pair stars), and that slop blurs
    the master: a 60-frame Eagle stack kept only 0.25x the single-frame star
    area at 0.64x the peak.  Here the residual itself decides: resample a
    central crop at a small grid of sub-pixel shifts and keep the one whose
    aligned sum has the largest high-frequency energy.
    """
    height, width = reference.shape
    half = min(crop, height, width) // 2
    cy, cx = height // 2, width // 2
    ys = slice(max(cy - half, 0), min(cy + half, height))
    xs = slice(max(cx - half, 0), min(cx + half, width))
    ref_crop = np.asarray(reference[ys, xs], dtype=np.float32)
    ref_crop = ref_crop - cv2.GaussianBlur(ref_crop, (0, 0), sigmaX=2.0)
    offsets = np.arange(-radius, radius + step / 2, step)
    best = (float(dx), float(dy), -np.inf)
    for oy in offsets:
        for ox in offsets:
            shifted = cv2.warpAffine(
                np.asarray(moving[ys, xs], dtype=np.float32),
                np.array([[1.0, 0.0, ox], [0.0, 1.0, oy]]),
                (ref_crop.shape[1], ref_crop.shape[0]),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            high = shifted - cv2.GaussianBlur(shifted, (0, 0), sigmaX=2.0)
            # Aligning two crops must make the star cores coincide; any shift
            # error splits them and the summed high-pass energy drops.
            summed = np.clip(ref_crop + high, 0.0, None)
            score = float(np.sum(summed ** 2))
            if score > best[2]:
                best = (float(dx + ox), float(dy + oy), score)
    return best[0], best[1]


def star_centroids(image: np.ndarray, *, k_sigma: float = 6.0,
                   max_stars: int = 120, box: int = 5) -> np.ndarray:
    """Sub-pixel centroids of the brightest compact sources, brightest first."""
    values = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(values)
    sky = float(np.median(values[finite])) if finite.any() else 0.0
    spread = 1.4826 * float(np.median(np.abs(values[finite] - sky))) if finite.any() else 0.0
    work = np.where(finite, values, sky).astype(np.float32)
    peaks = (work >= cv2.dilate(work, np.ones((box, box), np.uint8))) & (
        work > sky + k_sigma * max(spread, 1e-6)
    )
    ys, xs = np.nonzero(peaks)
    if ys.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    order = np.argsort(work[ys, xs])[::-1][:max_stars]
    cys, cxs = _centroids_maybe_batch(work, ys[order], xs[order])
    valid = np.isfinite(cys) & np.isfinite(cxs)
    return np.column_stack((cys[valid], cxs[valid])).reshape(-1, 2)


def centroid_mode_shift(
    reference: np.ndarray,
    moving: np.ndarray,
    *,
    max_shift: float = 90.0,
    max_stars: int = 120,
    min_votes: int = 3,
) -> tuple[float, float, int, int, int] | None:
    """Shift from the MODE of all pairwise centroid offsets.

    Needs no prior and no dense field: measured on real Eagle/M16 frames it
    recovers the true dither from only 2-3 matching stars, which is exactly
    where the correlation surfaces fail (frames 300 and 325 gave (0, 0) from
    PHASE and -529/-394 and +225/+934 from a sparse star map -- both wrong by
    hundreds of pixels, system: 7/18 frames were off by >1 px).

    Returns ``(dx, dy, votes, n_ref, n_mov)`` or ``None``.
    """
    ref_points = _cached_reference_centroids(reference, max_stars=max_stars)
    mov_points = star_centroids(moving, max_stars=max_stars)
    if ref_points.shape[0] < min_votes or mov_points.shape[0] < min_votes:
        return None
    offsets = (mov_points[None, :, :] - ref_points[:, None, :]).reshape(-1, 2)
    keep = (np.abs(offsets[:, 0]) <= max_shift) & (np.abs(offsets[:, 1]) <= max_shift)
    offsets = offsets[keep]
    if offsets.shape[0] < min_votes:
        return None
    size = int(2 * np.ceil(max_shift) + 1)
    bins = np.rint(offsets).astype(np.int64) + int(np.ceil(max_shift))
    inside = (bins[:, 0] >= 0) & (bins[:, 0] < size) & (bins[:, 1] >= 0) & (bins[:, 1] < size)
    if int(inside.sum()) < min_votes:
        return None
    histogram = np.zeros((size, size), dtype=np.float32)
    np.add.at(histogram, (bins[inside, 0], bins[inside, 1]), 1.0)
    smoothed = cv2.boxFilter(histogram, -1, (3, 3), normalize=False)
    peak_y, peak_x = np.unravel_index(int(np.argmax(smoothed)), smoothed.shape)
    votes = int(round(float(smoothed[peak_y, peak_x])))
    if votes < min_votes:
        return None
    centre = np.array([peak_y - int(np.ceil(max_shift)),
                       peak_x - int(np.ceil(max_shift))], dtype=np.float64)
    near = np.abs(offsets - centre).max(axis=1) <= 2.0
    if int(near.sum()) < min_votes:
        return None
    dy, dx = np.median(offsets[near], axis=0)
    return float(dx), float(dy), int(near.sum()), int(ref_points.shape[0]), int(mov_points.shape[0])


def match_fraction(
    ref_points: np.ndarray,
    mov_points: np.ndarray,
    dx: float,
    dy: float,
    *,
    tol: float = 1.5,
) -> float:
    """Fraction of reference stars that have a partner under the shift (dx, dy).

    This is the discriminator the correlation score cannot provide: a wrong
    shift has ~0 partners, the true one has most of them.  Measured on the
    Eagle frames where PHASE returned (-529, -394) and a sparse star map
    returned (+225, +934) for a real dither of (-39, -26) px.
    """
    if ref_points.shape[0] == 0 or mov_points.shape[0] == 0:
        return 0.0
    predicted = ref_points + np.array([[dy, dx]], dtype=np.float64)
    tree = cKDTree(mov_points)
    distances, _ = tree.query(predicted, k=1)
    return float(np.count_nonzero(distances <= tol)) / float(ref_points.shape[0])


def select_shift_by_star_match(
    reference: np.ndarray,
    moving: np.ndarray,
    candidates: list[tuple[float, float]],
    *,
    tol: float = 2.0,
    min_fraction: float = 0.30,
    max_stars: int = 120,
    dominance: float = 2.5,
) -> tuple[float, float, float] | None:
    """Pick the candidate shift that pairs up the most stars, then refine it.

    Candidates come from independent estimators (phase correlation, sparse
    star map, offset mode); the star-match fraction decides between them, so
    no single estimator's peak has to be trusted.  Returns
    ``(dx, dy, fraction)`` or ``None`` when nothing pairs up.
    """
    ref_points = _cached_reference_centroids(reference, max_stars=max_stars)
    mov_points = star_centroids(moving, max_stars=max_stars)
    if ref_points.shape[0] < 3 or mov_points.shape[0] < 3:
        return None
    best: tuple[float, float, float] | None = None
    for dx, dy in candidates:
        fraction = match_fraction(ref_points, mov_points, dx, dy, tol=tol)
        if best is None or fraction > best[2]:
            best = (float(dx), float(dy), fraction)
    if best is None or best[2] < min_fraction:
        return None
    # Null distribution: on a dense field (or a synthetic grid) almost any
    # shift pairs up "enough" stars, so the raw fraction is meaningless.  Only
    # override when the winner stands far above what random shifts achieve.
    rng = np.random.default_rng(12345)
    null = [match_fraction(ref_points, mov_points, float(rng.uniform(-20, 20)),
                           float(rng.uniform(-20, 20)), tol=tol)
            for _ in range(12)]
    null_level = float(np.median(null))
    if best[2] < max(min_fraction, 3.0 * null_level + 0.05):
        return None
    # ... and clearly better than the estimator's own answer.
    baseline = match_fraction(ref_points, mov_points, candidates[0][0],
                              candidates[0][1], tol=tol)
    if baseline > 0 and best[2] < dominance * baseline:
        return None
    refined = refine_shift_with_centroids(
        reference, moving, best[0], best[1], match_radius=max(2.0, 2 * tol),
        min_matches=3,
    )
    # Accept the centroid-refined shift only if it is better under a TIGHT
    # tolerance: with a handful of stars a loose 2 px tolerance accepts almost
    # any refinement (measured: it moved a correct 30 px answer to 1.4 px).
    tight = 0.5
    refined_tight = match_fraction(ref_points, mov_points, refined[0], refined[1],
                                   tol=tight)
    best_tight = match_fraction(ref_points, mov_points, best[0], best[1], tol=tight)
    if refined_tight > best_tight:
        return float(refined[0]), float(refined[1]), float(refined_tight)
    return best
    # NOTE: a residual-minimisation stage was tried here and made the median
    # error worse (1.03 px vs 0.57 px) because median|high-pass difference| is
    # dominated by the diffuse nebula gradient, not by the stars.  Frames with
    # too few stars are rejected by the stacker's shift guard instead.
    return best


def refine_shift_by_residual(
    reference: np.ndarray,
    moving: np.ndarray,
    dx: float,
    dy: float,
    *,
    radius: float = 1.5,
    step: float = 0.5,
    crop: int = 512,
) -> tuple[float, float]:
    """Local search for the shift that minimises the high-pass residual.

    Star matching fixes the static-pattern trap but still leaves frames where
    a handful of mismatched stars pick a shift a few pixels off (measured:
    10 px on one Eagle frame).  Aligning the same sky to itself cannot make
    the residual smaller, so the true shift is the minimum of
    ``median(|hp(ref) - hp(moving shifted)|)`` over the overlap.
    """
    height, width = reference.shape
    half = min(crop, height, width) // 2
    cy, cx = height // 2, width // 2
    ys = slice(max(cy - half, 0), min(cy + half, height))
    xs = slice(max(cx - half, 0), min(cx + half, width))
    ref_hp = np.asarray(reference[ys, xs], dtype=np.float32)
    ref_hp = ref_hp - cv2.GaussianBlur(ref_hp, (0, 0), sigmaX=2.0)
    mov_crop = np.asarray(moving[ys, xs], dtype=np.float32)
    offsets = np.arange(-radius, radius + step / 2, step)
    best = (float(dx), float(dy), np.inf)
    for oy in offsets:
        for ox in offsets:
            shifted = cv2.warpAffine(
                mov_crop,
                np.array([[1.0, 0.0, ox], [0.0, 1.0, oy]]),
                (mov_crop.shape[1], mov_crop.shape[0]),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            shifted = shifted - cv2.GaussianBlur(shifted, (0, 0), sigmaX=2.0)
            residual = float(np.median(np.abs(ref_hp - shifted)))
            if residual < best[2]:
                best = (float(dx + ox), float(dy + oy), residual)
    return best[0], best[1]


def star_map_translation(
    reference: np.ndarray,
    moving: np.ndarray,
    *,
    k_sigma: float = 8.0,
    min_stars: int = 20,
    min_score: float = 0.02,
    refine_centroids: bool = False,
    refine_sharpness: bool = False,
) -> tuple[float, float, float, int, int] | None:
    """Translation from correlating sparse star maps (static-pattern immune).

    Returns ``(dx, dy, score, n_ref, n_mov)`` or ``None`` when either frame
    carries too few compact sources to trust the estimate.
    """
    ref_map, n_ref = _cached_reference_star_map(reference, k_sigma=k_sigma)
    mov_map, n_mov = star_map_image(moving, k_sigma=k_sigma)
    if n_ref < min_stars or n_mov < min_stars:
        # Too sparse for a map correlation: the pairwise-offset mode still
        # works from a handful of stars, and it is prior-free.
        fallback = centroid_mode_shift(reference, moving)
        if fallback is None:
            return None
        dx, dy, _votes, n_ref, n_mov = fallback
        return float(dx), float(dy), 1.0, n_ref, n_mov
    height, width = ref_map.shape
    a = ref_map - float(ref_map.mean())
    b = mov_map - float(mov_map.mean())
    spectrum = np.fft.rfft2(b) * np.conj(np.fft.rfft2(a))
    surface = np.fft.irfft2(spectrum, s=a.shape)
    norm = float(np.sqrt((a * a).sum() * (b * b).sum())) + 1e-12
    surface = surface / norm
    peak_y, peak_x = np.unravel_index(np.argmax(surface), surface.shape)
    score = float(surface[peak_y, peak_x])
    if score < min_score:
        fallback = centroid_mode_shift(reference, moving)
        if fallback is None:
            return None
        dx, dy, _votes, n_ref, n_mov = fallback
        return float(dx), float(dy), 1.0, n_ref, n_mov

    def parabolic(vm: float, v0: float, vp: float) -> float:
        den = vm - 2.0 * v0 + vp
        return 0.0 if den == 0 else 0.5 * (vm - vp) / den

    ym, yp = (peak_y - 1) % height, (peak_y + 1) % height
    xm, xp = (peak_x - 1) % width, (peak_x + 1) % width
    dy = _wrap_signed(peak_y + parabolic(surface[ym, peak_x], score,
                                        surface[yp, peak_x]), height)
    dx = _wrap_signed(peak_x + parabolic(surface[peak_y, xm], score,
                                         surface[peak_y, xp]), width)
    # Guizar-Sicairos upsampling on the splatted star map is the accurate
    # step: measured error 0.00 px on integer shifts and <= 0.10 px on
    # fractional ones, versus 0.25 px for the coarse parabolic peak.  The
    # centroid pass stays available for callers that prefer star pairing, and
    # the sharpness search is off: its score is not monotonic in the shift.
    try:
        refined_px, refined_py = refine_subpixel_guizar_1d(
            surface, peak_x, peak_y, order=64
        )
        if np.isfinite((refined_px, refined_py)).all():
            dx = _wrap_signed(float(refined_px), width)
            dy = _wrap_signed(float(refined_py), height)
    except Exception:  # noqa: BLE001 - keep the parabolic estimate
        pass
    if refine_centroids:
        dx, dy = refine_shift_with_centroids(
            reference, moving, dx, dy, k_sigma=k_sigma
        )[:2]
    if refine_sharpness:
        dx, dy = refine_shift_by_sharpness(reference, moving, dx, dy)
    return float(dx), float(dy), score, n_ref, n_mov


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
    # Degenerate pair (identical frames, or a flat one: a lens-cap light, a dark
    # handed in as a light) gives spread == 0.  The check must run BEFORE the
    # division — it used to sit underneath it, so the caller got
    # ZeroDivisionError, an untyped crash that no door can report usefully
    # (found 2026-11-16 by an agent-route probe, lesson S30).
    if not np.isfinite((mean, spread)).all() or spread <= 0.0:
        raise StackError(
            "Coarse registration stage could not find a reliable peak: the "
            "correlation surface is degenerate (std = 0), which means the two "
            "frames carry no independent signal (identical, flat, or all-NaN)."
        )
    response = (float(surface[peak_y, peak_x]) - mean) / spread
    if not np.isfinite((peak_x, peak_y, response)).all() or response <= 0:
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
