"""Recover stars erased by per-frame AI star suppression (Seestar LP data).

The Seestar S50's light-pollution mode runs a per-frame AI denoiser that
crushes star flux in MOST frames while a few frames keep stars intact.
Sigma-clip stacking then rejects the surviving bright samples as outliers
and the master ends up star-less (measured: 5/40 frames keep a given star;
master max 1437 ADU vs raw 33522).

Recovery (the proven v4 prototype, productionized): a second pass over the
raw frames tracks the per-pixel SECOND-MAX in the same plane layout as the
master, removes the systematic raw-vs-master scale offset, and blends the
excess back where it is a *transient* brightening:

    frac  = fraction of frames above master + 8 MAD   (transient statistic)
    diff0 = second_max - master - median(second_max - master)
    mask  = diff0 > sigma * robust_sigma(diff0)
            and min_frac < frac < max_frac

Stars survive suppression in a minority of frames (frac ~ 0.13 measured);
warm/hot pixels at fixed sensor positions are bright in nearly every frame
(frac ~ 1.0) and are rejected as defects; single-frame cosmic rays have a
noise-level second-max and fail the diff0 gate.  The master's background
and nebula are untouched outside the mask.

With ``psf_sharp=True`` (default) the excess is not blended pixel-wise:
candidates are detected ONCE on the shared excess field (mean across the
three color planes — so a star is found at one common position, and a
spurious single-channel bump is attenuated ~sqrt(3) in significance) and
are transient-gated on the max per-plane fraction (brightest kept at >= 6
px separation).  Each candidate's PSF geometry is fitted ONCE on that same
shared field with an isotropic Moffat — reusing the proven ``star_removal``
machinery, with a Gaussian-from-moments fallback — and the *fitted profile*
is added to the star's patch in each plane whose own excess refits a real
amplitude (>= 2 robust sigmas of that plane; amplitude capped at 3x the
local excess peak).  Every recovery is therefore one compact, PSF-shaped
source with one common position and shape across channels and only its per-
channel amplitude differs, so no single-channel-only blend or per-channel
position mismatch can paint red/magenta/blue speckle.  Every pixel outside
the fitted patches stays bit-identical.
``psf_sharp=False`` keeps the legacy per-pixel blend.  The stats dict gains
``n_stars`` (recovered stars; 0 in legacy mode) and ``psf_model``
("moffat" | "gaussian" | "none"); ``STARNSRC`` records the star count
(pixel count in legacy mode).

Two master layouts are supported (``master_layout``):

- ``"cfa-split"``: super-pixel planes (3, H/2, W/2) built by
  ``split_cfa_planes``; each raw frame is split into the same planes.
- ``"rgb"``: a registered RGB master (3, H, W) at full mosaic resolution
  (e.g. ``stack --register-grbg`` output); each raw frame is debayered with
  ``debayer_any_pattern`` to (3, H, W).

``"auto"`` (default) picks the layout by comparing the master's height and
width with the raw frame size (equal -> rgb, half -> cfa-split).
"""
from __future__ import annotations

import json
import math
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import InconsistentAxisTypesError
from scipy import ndimage

from astrostack.cfa import debayer_any_pattern, split_cfa_planes
# PSF-shaped recovery reuses the proven star-removal fit machinery
# (isotropic Moffat via curve_fit, Gaussian-from-moments fallback, fixed-
# shape least-squares amplitude refit).
from astrostack.star_removal import (
    _fit_star_geometry,
    _patch_moments,
    _refit_amplitude,
    _star_shape,
)
# Opt-in faint-star detection (detect_mode="psf_fdr"): SExtractor-style mesh
# background, PSF-matched significance and Benjamini-Hochberg FDR.
from astrostack.faint_detection import (
    default_psf_kernel,
    fdr_threshold,
    mesh_background,
    psf_area,
    psf_matched_significance,
)
# T2-core evidence (card 50): per-frame evidence is measured on the SAME
# prepared pipeline the stack used — calibration, CFA equalization and the
# registration warp — so the master and the evidence share one scale (fixes
# the S1 ``frac≡1`` silent no-op) and one reference frame (fixes the S3
# ±28 px placement phantoms).  The helpers below are the stack's own
# plumbing; this module only re-wires them at full-frame granularity.
from astrostack.errors import StackError
from astrostack.fits_stack import (
    _apply_cfa_gains_inplace,
    _estimate_frame_cfa_gains,
    _estimate_frame_normalization,
    _keys_remap_channel,
    _read_image,
    _telemetry,
    RegistrationEstimate,
)

# Structural WCS failure (card 50 S4): a broken/mismatched WCS must fail
# loud, never silently empty the Gaia candidate set.  Subclasses ValueError
# so the CLI's existing `--star-recovery` error wrapping applies.
class WcsMappingError(ValueError):
    """Raised when a catalog position cannot be mapped through the WCS."""


def _frame_planes(path: Path, cfa_pattern: str) -> np.ndarray:
    """Return (3, H/2, W/2) planes for one raw frame, matching the master."""
    with fits.open(path, memmap=False) as hdus:
        raw = np.asarray(hdus[0].data, dtype=np.float32)
    planes = split_cfa_planes(raw, cfa_pattern)
    return np.stack(
        [planes["R"], planes["G"], planes["B"]], axis=0
    )


def _frame_rgb(path: Path, cfa_pattern: str) -> np.ndarray:
    """Return (3, H, W) float32 for one raw frame, matching an RGB master.

    Raw CFA mosaics are debayered (bilinear, no mask) to (H, W, 3) and
    transposed to the master's channels-first layout.  Frames that are
    already debayered channels-last (H, W, 3) pass through unchanged.
    """
    with fits.open(path, memmap=False) as hdus:
        raw = np.asarray(hdus[0].data, dtype=np.float32)
    if raw.ndim == 3 and raw.shape[-1] == 3:
        rgb = raw
    else:
        rgb = debayer_any_pattern(raw, cfa_pattern)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)


_FRAME_PREPARERS = {"cfa-split": _frame_planes, "rgb": _frame_rgb}


def _resolve_master_layout(
    master_shape: tuple[int, ...],
    first_frame: Path,
    requested: str,
) -> str:
    """Resolve ``master_layout`` against the master and raw frame shapes.

    ``"auto"`` compares the master's height/width with the raw frame: equal
    -> ``"rgb"`` (registered full-resolution master), half -> ``"cfa-split"``
    (super-pixel planes).  An explicit layout must agree with the detected
    one, otherwise recovery would silently blend nothing.
    """
    if requested not in _FRAME_PREPARERS and requested != "auto":
        raise ValueError(
            f"master_layout must be 'auto', 'rgb' or 'cfa-split', "
            f"got {requested!r}"
        )
    with fits.open(first_frame) as hdus:
        raw_shape = tuple(hdus[0].data.shape)
    if len(raw_shape) == 3 and raw_shape[-1] == 3:
        fh, fw = raw_shape[:2]
    elif len(raw_shape) == 2:
        fh, fw = raw_shape
    else:
        raise ValueError(
            f"raw frame {first_frame.name} has unsupported shape {raw_shape}; "
            "star recovery needs 2D CFA mosaics or (H, W, 3) RGB frames"
        )
    mh, mw = int(master_shape[1]), int(master_shape[2])
    if (mh, mw) == (fh, fw):
        detected = "rgb"
    elif (mh, mw) == (fh // 2, fw // 2):
        detected = "cfa-split"
    else:
        raise ValueError(
            f"master {master_shape} matches neither full ({fh}x{fw}) nor "
            f"half ({fh // 2}x{fw // 2}) resolution of {first_frame.name}; "
            "cannot auto-detect master_layout for star recovery"
        )
    if requested != "auto" and requested != detected:
        raise ValueError(
            f"master_layout={requested!r} contradicts the master shape "
            f"{tuple(master_shape)} versus raw frame {raw_shape} "
            f"(detected {detected!r})"
        )
    return detected


# --- T2-core evidence prep (card 50): calibrated + registered frames ------
# The evidence the recovery blends against must live on the master's own
# scale and reference frame.  These helpers rebuild ONE frame the same way
# the stack prepared it (calibration + CFA equalization + the Keys warp),
# so ``max2 - master`` measures real transient excess instead of a raw-vs-
# calibrated scale artifact (S1) at positions that agree with the master
# (S3).  The math mirrors ``CpuBackend.calibrate_frame`` and the stack's
# resample function verbatim (parity-pinned by tests); only the cosmetic
# hot-pixel pass is deliberately NOT replayed — hot pixels are already
# rejected by the transient-fraction gate, and re-filtering the evidence
# could eat the faint survivor cores recovery exists to save (digest 51
# D1-4).


def _calibrate_mosaic(
    mosaic: np.ndarray,
    *,
    bias: np.ndarray | None,
    dark: np.ndarray | None,
    dark_bias_subtracted: bool,
    flat: np.ndarray | None,
    flat_mean: float | None,
) -> np.ndarray:
    """Calibrate one mosaic, bit-identical to ``CpuBackend.calibrate_frame``.

    Dark subtraction is performed before bias subtraction when the dark is
    bias-inclusive (``dark_bias_subtracted=False``), matching the stack; a
    flat divides by ``(flat - bias)`` after rescaling to ``flat_mean`` and
    yields NaN where the corrected flat is non-positive/non-finite.
    """
    calibrated = mosaic.astype(np.float32, copy=True)
    if dark is not None and not dark_bias_subtracted:
        calibrated -= dark
    else:
        if bias is not None:
            calibrated -= bias
        if dark is not None:
            calibrated -= dark
    if flat is not None:
        if flat_mean is None:
            raise StackError("Flat calibration is missing its normalization mean.")
        corrected_flat = flat if bias is None else flat - bias
        valid_flat = np.isfinite(corrected_flat) & (corrected_flat > 0)
        valid_calibrated = np.isfinite(calibrated) & valid_flat
        result = np.full(calibrated.shape, np.nan, dtype=np.float32)
        np.divide(
            calibrated * flat_mean,
            corrected_flat,
            out=result,
            where=valid_calibrated,
        )
        return result
    return calibrated


def _load_calibration_masters(
    bias_path: Path | None,
    dark_path: Path | None,
    flat_path: Path | None,
    shape: tuple[int, int],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, float | None]:
    """Read the calibration masters once (full frame) for the evidence loop.

    ``flat_mean`` is the finite positive mean of ``flat - bias`` exactly as
    the stack computes it (``CpuBackend.flat_statistics``); a flat with no
    finite positive pixels after bias correction raises loud (doctrine 5).
    """
    bias = None if bias_path is None else np.asarray(
        _read_image(bias_path, shape), dtype=np.float32
    )
    dark = None if dark_path is None else np.asarray(
        _read_image(dark_path, shape), dtype=np.float32
    )
    flat = None if flat_path is None else np.asarray(
        _read_image(flat_path, shape), dtype=np.float32
    )
    flat_mean: float | None = None
    if flat is not None:
        corrected = flat if bias is None else flat - bias
        valid = np.isfinite(corrected) & (corrected > 0)
        if not valid.any():
            raise StackError(
                "Flat master has no finite positive pixels after bias correction."
            )
        flat_mean = float(
            np.sum(corrected, where=valid, dtype=np.float64)
        ) / int(np.count_nonzero(valid))
    return bias, dark, flat, flat_mean


def _warp_planes_to_master(
    planes: np.ndarray,
    source_map,
) -> np.ndarray:
    """Warp channels-first (3, H, W) planes onto the master reference frame.

    Uses the same Keys-cubic two-remap contract as the stack's warp
    (``_keys_remap_channel``); full-frame maps (no tile offset).  Pixels
    outside the source map to NaN, exactly like the stack's border handling.
    """
    height, width = planes.shape[1], planes.shape[2]
    out_x, out_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    map_x = (
        source_map[0, 0] * out_x
        + source_map[0, 1] * out_y
        + source_map[0, 2]
    )
    map_y = (
        source_map[1, 0] * out_x
        + source_map[1, 1] * out_y
        + source_map[1, 2]
    )
    out = np.empty_like(planes)
    for c in range(3):
        ch = planes[c]
        out[c] = _keys_remap_channel(ch, np.isfinite(ch), map_x, map_y)
    return out


def _prepare_evidence_frame(
    path: Path,
    cfa_pattern: str,
    *,
    shape: tuple[int, int],
    bias: np.ndarray | None,
    dark: np.ndarray | None,
    dark_bias_subtracted: bool,
    flat: np.ndarray | None,
    flat_mean: float | None,
    gains: dict[str, float] | None,
    loc: float | np.ndarray | None,
    scl: float | np.ndarray | None,
    ref_loc: float | np.ndarray | None,
    ref_scl: float | np.ndarray | None,
    normalize_mode: str,
    source_map,
) -> np.ndarray:
    """Prepare ONE frame as registered/calibrated evidence (3, H, W).

    Order matches the stack: CFA class gains (equalize) on the raw mosaic,
    then calibration, then debayer, then the registration warp, then global
    per-frame normalization (the exact ``_apply_frame_normalization``
    formulas: the reference is frame 0 of the kept set).  The cosmetic pass
    is deliberately skipped (see module note above).  Returns float32
    channels-first planes in the master's scale and reference frame.
    """
    mosaic = np.asarray(_read_image(path, shape), dtype=np.float32)
    if gains is not None:
        _apply_cfa_gains_inplace(mosaic, cfa_pattern, gains)
    calibrated = _calibrate_mosaic(
        mosaic,
        bias=bias,
        dark=dark,
        dark_bias_subtracted=dark_bias_subtracted,
        flat=flat,
        flat_mean=flat_mean,
    )
    rgb = debayer_any_pattern(calibrated, cfa_pattern)
    planes = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)
    if source_map is not None:
        planes = _warp_planes_to_master(planes, source_map)
    if normalize_mode != "none" and loc is not None and scl is not None:
        arr = planes
        loc_i = loc
        scl_i = scl
        if arr.ndim == 3 and np.ndim(loc_i) == 1:
            loc_i = loc_i[:, None, None]
            scl_i = scl_i[:, None, None]
        if normalize_mode == "add":
            arr += (ref_loc - loc_i)
        elif normalize_mode == "addscale":
            arr -= loc_i
            arr *= (ref_scl / scl_i)
            arr += ref_loc
        else:  # "mul" | "mulscale"
            arr *= (ref_scl / scl_i)
        planes = arr
    return planes


# --- PSF-shaped recovery (psf_sharp=True) --------------------------------
# Local-maximum footprint on the excess field (odd).
_LOCAL_MAX_SIZE = 5
# Minimum separation between recovered stars (px); brightest kept.
_MIN_STAR_SEPARATION = 6.0
# Safety cap per plane, matching remove_stars' max_stars practice.
_MAX_STARS_PER_PLANE = 2000
# Fit/blend patch half-size (matches star_removal's default; a compactness-
# clamped profile is dead well before r = 8, so the patch needs no growth).
_PATCH_HALF = 8
# Fitted-amplitude cap, in units of the patch peak of the excess field.
_AMPLITUDE_CAP = 3.0
# Moffat initial beta (curve_fit start point), as in remove_stars.
_PSF_BETA = 2.5
# Minimum enclosed profile-flux fraction within 4 px of the centroid.  A
# degenerate fat-wing fit (large alpha with small beta, or divergent
# beta <= 1) would smear the recovery into a fresh fragment swarm; the width
# clamp below keeps every recovered profile compact (Gaussian sigma <= 2.5
# keeps ~72%).
_R4_FRACTION_MIN = 0.65
_ALPHA_FLOOR = 0.3
_SIGMA_RANGE = (0.3, 2.5)
# Per-plane blend evidence gate: a plane only receives a recovery when its
# least-squares refit amplitude exceeds this many robust sigmas of ITS OWN
# excess field.  A plane without real star signal refits to ~0 and is left
# bit-identical, so no single-channel-only blend can inject a colored blob.
_PER_PLANE_AMP_SIGMA = 2.0
# Radius (px) of the per-plane coverage check around a shared candidate.
_PLANE_COVERAGE_RADIUS = 1

# --- Cross-frame consistency gate (per-frame verification) --------------
# The aggregate second-max field can let a *satellite/cosmic trail* through
# the object priors: the trail is a thin streak in any single frame
# (elongation gate rejects it), but the virtual-dither remap smears it into
# a fat band in the second-max field, so the aggregate elongation test
# (and the z/compactness tests) pass it anyway.  Measured on NGC 7293:
# a 5-frame trail leaked 60k-ADU phantom recoveries into v15.  The fix is
# to verify each aggregate candidate against the PER-FRAME evidence: a
# candidate is a real star only if the same 2-px cell shows a compact,
# roundish source above its own frame's robust noise in at least
# ``_CROSS_FRAME_MIN`` frames.  Trails show a thin streak in every one of
# their frames (elongation < 0.4) and fail; stars appear round and pass.
_PATCH_HALF_CONSISTENCY = 4   # 9x9 patch around each candidate
_PER_FRAME_Z_MIN = 6.0        # significance in units of the patch's robust MAD
_PER_FRAME_ELONG_MIN = 0.4    # same roundness gate as the aggregate path
_CROSS_FRAME_MIN = 2          # default minimum frames per cell
# Default aggregate priors (validated on NGC 7293: strict 6/0.55/0.4
# rejected too many real bright stars — top-50 coverage 50 -> 14; the soft
# values keep the shape filtering while retaining coverage and, together
# with the temporal gates, still suppress satellite/meteor phantoms).
_Z_MIN_DEFAULT = 4.0
_COMPACT_MIN_DEFAULT = 0.40
_ELONG_MIN_DEFAULT = 0.30
# A satellite/meteor is a compact, ROUND knot in each frame (so the shape
# priors cannot reject it) that drifts slowly: it lights the same cell in
# only a short run of CONSECUTIVE frames.  A real suppressed star, by
# contrast, survives the per-frame AI denoiser in ~13% of frames at random
# positions in the sequence.  Require the verifying frames to span at least
# ``_MIN_SPREAD_FRAC`` of the stack (bursts of <5 frames then fail; the
# intra-frame jitter of ±0.75 px is far below the cell size, so this never
# rejects a star).
_MIN_SPREAD_FRAC = 0.05
# Satellite/meteor bursts are CONSECUTIVE: their per-frame detections sit in
# a tight frame-index cluster (median gap 1).  A real suppressed star
# survives in ~13% of frames at random positions, so its verifying frames
# are separated by large gaps (median >> 1).  Require a median gap >= this
# to admit a candidate.
_MIN_MEDIAN_GAP = 2

# --- Opt-in faint-star detection (detect_mode="psf_fdr") -----------------
# Detection mode: "legacy" (default; current candidate generation) or
# "psf_fdr" (mesh-background subtraction + PSF-matched significance + FDR
# gate).  The default stays "legacy" so existing runs are bit-for-bit
# unchanged.
_DETECT_MODE_DEFAULT = "legacy"
# FDR target false-discovery rate for the psf_fdr candidate gate.
_FDR_Q_DEFAULT = 0.05
# Mesh-background geometry (SExtractor defaults).
_BG_BOX_DEFAULT = 64
_BG_FILTER_SIZE_DEFAULT = 3
# Gaia forced-photometry fixed-position significance floor (no trials
# penalty: the catalog position is a prior hypothesis).
_GAIA_Z_MF_MIN = 1.5


def _enforce_compact_width(geom: dict) -> None:
    """Clamp the fitted profile width in place for compact recoveries.

    Solves ``1 - (1 + 16/alpha^2)^(1-beta) >= _R4_FRACTION_MIN`` for the
    largest allowed alpha at the fitted beta (a beta <= 1 Moffat has
    divergent wings and is treated as degenerate, beta -> 2); Gaussian
    fallbacks are bounded by ``_SIGMA_RANGE``.  The subsequent amplitude
    refit absorbs the shape change.
    """
    if geom["kind"] == "gaussian":
        geom["sigma"] = min(max(geom["sigma"], _SIGMA_RANGE[0]), _SIGMA_RANGE[1])
        return
    beta = geom["beta"]
    if beta <= 1.0:
        geom["beta"] = beta = 2.0
    one_minus = 1.0 - _R4_FRACTION_MIN
    expo = 1.0 / (1.0 - beta)
    if expo <= -600.0:
        # beta ~ 1: the allowed alpha collapses to 0 regardless of the
        # exact power (and one_minus ** expo would overflow).
        alpha_max = 0.0
    else:
        alpha_max = math.sqrt(16.0 / (one_minus**expo - 1.0))
    geom["alpha"] = min(max(geom["alpha"], _ALPHA_FLOOR), alpha_max)


def _patch_window(height: int, width: int, yc: int, xc: int, half: int):
    """Clamped square patch window around (yc, xc)."""
    return (
        max(0, yc - half),
        min(height, yc + half + 1),
        max(0, xc - half),
        min(width, xc + half + 1),
    )


def _local_noise_map(diff0: np.ndarray, finite: np.ndarray) -> np.ndarray:
    """Robust local noise per pixel: MAD of the excess field in a ring
    neighbourhood, so each candidate is scored against ITS OWN local
    fluctuation level (hot regions with wide noise cannot fake a star)."""
    work = np.where(finite, diff0, np.float32(np.nan))
    # median filter of |diff - local_median| in a 15x15 window
    local_med = ndimage.median_filter(np.where(finite, diff0, 0.0), size=15)
    dev = np.abs(work - local_med)
    local_mad = ndimage.median_filter(np.where(finite, dev, np.float32(np.nan)), size=15)
    # NaN areas: fall back to the finite global MAD
    fallback = float(np.nanmedian(dev)) if np.isfinite(dev).any() else 1.0
    local_mad = np.where(np.isfinite(local_mad), local_mad, fallback)
    return local_mad * 1.4826 + 1e-9


def _compactness_frac(diff0: np.ndarray, yc: int, xc: int, r: int = 3) -> float:
    """Fraction of the excess field's 7x7 patch energy within radius r."""
    h, w = diff0.shape
    y0, y1 = max(0, yc - 7), min(h, yc + 8)
    x0, x1 = max(0, xc - 7), min(w, xc + 8)
    patch = diff0[y0:y1, x0:x1]
    if patch.size == 0 or not np.isfinite(patch).any():
        return 0.0
    p = np.where(np.isfinite(patch), patch, 0.0)
    total = p.sum()
    if total <= 0:
        return 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d2 = (yy - yc) ** 2 + (xx - xc) ** 2
    core = p[d2 <= r**2].sum()
    return float(core / total)


def _elongation(diff0: np.ndarray, yc: int, xc: int) -> float:
    """Axis ratio (minor/major) of the bright mask above half peak.

    A satellite/cosmic trail is a thin elongated streak (ratio close to 0);
    a real (possibly slightly elliptical) star is roundish (>= 0.4).
    Returns 1.0 for degenerate/empty patches, so the gate is conservative.
    """
    h, w = diff0.shape
    y0, y1 = max(0, yc - 6), min(h, yc + 7)
    x0, x1 = max(0, xc - 6), min(w, xc + 7)
    patch = diff0[y0:y1, x0:x1]
    if patch.size == 0 or not np.isfinite(patch).any():
        return 1.0
    peak = float(np.nanmax(patch))
    if peak <= 0 or not np.isfinite(peak):
        return 1.0
    mask = np.where(np.isfinite(patch), patch, 0.0) > 0.5 * peak
    if mask.sum() < 4:
        return 1.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    ys = yy[mask]; xs = xx[mask]
    cy = ys.mean(); cx = xs.mean()
    ixx = float(((xs - cx) ** 2).sum()) / len(xs)
    iyy = float(((ys - cy) ** 2).sum()) / len(ys)
    ixy = float(((xs - cx) * (ys - cy)).sum()) / len(xs)
    tr = ixx + iyy
    det = ixx * iyy - ixy**2
    lam = 0.5 * (tr + np.sqrt(max(tr**2 - 4 * det, 0.0)))
    lam2 = 0.5 * (tr - np.sqrt(max(tr**2 - 4 * det, 0.0)))
    major = max(lam, lam2, 1e-9)
    minor = min(lam, lam2, major)
    return float(minor / major)


def _select_candidates(
    diff0: np.ndarray,
    work: np.ndarray,
    z: np.ndarray,
    thresh: float,
    frac_plane: np.ndarray,
    min_frac: float,
    max_frac: float,
    z_min: float,
    compact_min: float,
    elong_min: float,
) -> list[tuple[int, int]]:
    """Shared candidate selection: local maxima + z + transient + shape gates.

    A candidate must be a local maximum (``_LOCAL_MAX_SIZE``) whose excess
    exceeds ``thresh`` AND at least ``z_min`` significance (the caller's
    significance map ``z`` — robust local-z for legacy detection, PSF-matched
    ``z_mf`` for psf_fdr), whose 7x7 energy is compact (≥ ``compact_min``
    within r=3), and that passes the transient-fraction gate (``min_frac <
    frac < max_frac``).  Returns ``(y, x)`` plane coordinates, brightest
    first, keeping maxima at least ``_MIN_STAR_SEPARATION`` px apart (capped).
    """
    finite = np.isfinite(diff0)
    local_max = ndimage.maximum_filter(work, size=_LOCAL_MAX_SIZE, mode="nearest")
    gate = (
        finite
        & (work >= local_max)
        & (work > thresh)
        & (z >= z_min)
        & (frac_plane > min_frac)
        & (frac_plane < max_frac)
    )
    ys, xs = np.nonzero(gate)
    if ys.size == 0:
        return []
    order = np.argsort(work[ys, xs])[::-1]
    kept: list[tuple[int, int]] = []
    min_sep2 = _MIN_STAR_SEPARATION**2
    for idx in order:
        y = int(ys[idx])
        x = int(xs[idx])
        if len(kept) >= _MAX_STARS_PER_PLANE:
            break
        if _compactness_frac(diff0, y, x) < compact_min:
            continue
        if _elongation(diff0, y, x) < elong_min:
            continue  # satellite / cosmic-ray streak, not a star
        if all((y - ky) ** 2 + (x - kx) ** 2 >= min_sep2 for ky, kx in kept):
            kept.append((y, x))
    return kept


def _detect_star_candidates(
    diff0: np.ndarray,
    frac_plane: np.ndarray,
    thresh: float,
    min_frac: float,
    max_frac: float,
    z_min: float = 6.0,
    compact_min: float = 0.55,
    elong_min: float = 0.4,
) -> list[tuple[int, int]]:
    """Legacy candidate detection: local-z significance (unchanged contract).

    See ``_select_candidates`` for the gates; significance is the excess over
    the robust local noise (``_local_noise_map``), as before.
    """
    finite = np.isfinite(diff0)
    if not finite.any():
        return []
    work = np.where(finite, diff0, np.float32(-np.inf))
    z = work / _local_noise_map(diff0, finite)
    return _select_candidates(
        diff0, work, z, thresh, frac_plane, min_frac, max_frac,
        z_min, compact_min, elong_min,
    )


def _zmf_planes(
    diff0s: list[np.ndarray | None],
    kernel: np.ndarray,
    bg_box: int,
    bg_filter_size: int,
) -> list[np.ndarray | None]:
    """Per-plane PSF-matched significance maps on background-subtracted excess.

    For every plane the SExtractor-style mesh background is subtracted from
    the excess field and the residual is matched-filtered (see
    ``psf_matched_significance``) against the local robust noise map.  The
    maps are shared by psf_fdr candidate detection and the Gaia forced-
    photometry hook.
    """
    out: list[np.ndarray | None] = []
    for diff0 in diff0s:
        if diff0 is None:
            out.append(None)
            continue
        finite = np.isfinite(diff0)
        bg = mesh_background(
            np.where(finite, diff0, 0.0), box=bg_box, filter_size=bg_filter_size
        )
        resid = diff0 - bg
        sigma_map = _local_noise_map(resid, finite)
        out.append(psf_matched_significance(np.where(finite, resid, 0.0), sigma_map, kernel))
    return out


def _decimate_candidates(
    work: np.ndarray,
    ys: np.ndarray,
    xs: np.ndarray,
    max_count: int,
    min_sep: float = _MIN_STAR_SEPARATION,
) -> np.ndarray:
    """Thin a candidate set to one candidate per resolution element.

    Keeps the brightest (highest excess) candidates with at least
    ``min_sep`` pixels separation, up to ``max_count`` — the honest mapping
    from a dense grid of correlated local maxima to independent trials for
    the FDR family (each surviving candidate represents one effective PSF
    footprint).  Returns a boolean mask over the input arrays.
    """
    order = np.argsort(work[ys, xs])[::-1]
    keep = np.zeros(len(ys), dtype=bool)
    kept: list[tuple[int, int]] = []
    min_sep2 = min_sep**2
    for idx in order:
        if len(kept) >= max_count:
            break
        y = int(ys[idx])
        x = int(xs[idx])
        if all((y - ky) ** 2 + (x - kx) ** 2 >= min_sep2 for ky, kx in kept):
            keep[idx] = True
            kept.append((y, x))
    return keep


def _detect_star_candidates_psf_fdr(
    diff0: np.ndarray,
    frac_plane: np.ndarray,
    min_frac: float,
    max_frac: float,
    kernel: np.ndarray,
    z_min: float,
    fdr_q: float,
    compact_min: float,
    elong_min: float,
    z_mf: np.ndarray,
) -> list[tuple[int, int]]:
    """PSF-matched + FDR-gated candidate detection (opt-in faint-star path).

    Candidates are the positive local maxima of the excess field whose PSF-
    matched significance (``z_mf``) is at least ``max(z_min, fdr_cut)``.
    The FDR cut is a Benjamini-Hochberg threshold over the candidate z's,
    computed on the decimated family (one candidate per PSF footprint,
    brightest first, capped at the effective number of independent resolution
    elements ``N_pix / psf_area``) so the tested family is genuinely
    independent and the family size never exceeds the candidate count.  The
    same transient-fraction, compactness and elongation gates as legacy
    detection then apply; the result still flows through the cross-frame
    consistency and temporal gates in the caller.
    """
    finite = np.isfinite(diff0)
    if not finite.any():
        return []
    work = np.where(finite, diff0, np.float32(-np.inf))
    local_max = ndimage.maximum_filter(work, size=_LOCAL_MAX_SIZE, mode="nearest")
    pre = (
        finite
        & (work >= local_max)
        & (work > 0.0)
        & (frac_plane > min_frac)
        & (frac_plane < max_frac)
    )
    py, px = np.nonzero(pre)
    if py.size:
        n_pix = int(finite.sum())
        psf_area_px = max(int(psf_area(kernel)), 1)
        m_eff = max(n_pix // psf_area_px, 1)
        keep = _decimate_candidates(work, py, px, m_eff)
        if keep.any():
            fdr_cut = fdr_threshold(
                z_mf[py[keep], px[keep]],
                q=fdr_q,
                m_eff=m_eff,
                multiplicity=psf_area_px,
            )
        else:
            fdr_cut = float("inf")
    else:
        fdr_cut = float("inf")
    z_floor = max(float(z_min), fdr_cut)
    return _select_candidates(
        diff0, work, z_mf, 0.0, frac_plane, min_frac, max_frac,
        z_floor, compact_min, elong_min,
    )


def _shared_excess(diff0s: list[np.ndarray | None]) -> np.ndarray | None:
    """Mean excess field across the available planes (color-coherent).

    Candidate detection runs once on this shared field so a star is found at
    ONE common position instead of independently per channel.  A spurious
    single-channel bump is attenuated ~sqrt(3) in significance (its peak is
    divided by the channel count while the shared noise drops only as the
    square root), so weak single-plane junk no longer clears the detection
    gates; a real star, present in all channels, adds coherently.
    """
    arr = [d for d in diff0s if d is not None]
    if not arr:
        return None
    stack = np.stack(arr)
    finite = np.all(np.isfinite(stack), axis=0)
    if not finite.any():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmean(stack, axis=0).astype(np.float32)
    out[~finite] = np.nan
    return out


def _plane_has_excess(
    diff0: np.ndarray,
    thresh: float,
    yc: int,
    xc: int,
) -> bool:
    """Does this plane show detection-level excess near a shared candidate?

    ``thresh`` is the plane's own detection threshold (``sigma * robust
    sigma``), so this reports whether the plane alone would have detected the
    candidate there — the per-plane coverage statistic.  The window is a
    small ``2*_PLANE_COVERAGE_RADIUS+1`` square, so a candidate that sits on
    a plane's boundary still counts.
    """
    h, w = diff0.shape
    y0, y1 = max(0, yc - _PLANE_COVERAGE_RADIUS), min(
        h, yc + _PLANE_COVERAGE_RADIUS + 1
    )
    x0, x1 = max(0, xc - _PLANE_COVERAGE_RADIUS), min(
        w, xc + _PLANE_COVERAGE_RADIUS + 1
    )
    win = diff0[y0:y1, x0:x1]
    return bool(np.isfinite(win).any() and float(np.nanmax(win)) > thresh)


_WCS_KEEP_KEYS = ("CTYPE1", "CTYPE2", "CRPIX1", "CRPIX2", "CD1_1")


def _header_has_wcs(header) -> bool:
    """Structural WCS presence: the celestial keywords that define a mapping."""
    return all(key in header for key in _WCS_KEEP_KEYS)


def _world_to_pixel(ra: float, dec: float, wcs, header):
    """Map a catalog RA/Dec (deg) to master pixel coordinates.

    ``wcs`` (anything exposing ``world_to_pixel``) wins; otherwise a celestial
    WCS is parsed from the master FITS header.  A structural WCS absence
    raises :class:`WcsMappingError` (card 50 S4: a broken/mismatched WCS
    must fail loud, never silently empty the Gaia candidate set).  A
    per-coordinate conversion failure (position off image / NaN) returns
    ``None`` — the catalog star is simply not in this frame.
    """
    if wcs is not None:
        try:
            xy = wcs.world_to_pixel(ra, dec)
            return tuple(map(float, xy))
        except InconsistentAxisTypesError as exc:
            # Structural mismatch: a broken WCS must never look like
            # "this catalog star is off frame".
            raise WcsMappingError(
                f"WCS axis mismatch while mapping ({ra:.6f}, {dec:.6f}): {exc}"
            ) from exc
        except (ValueError, TypeError):
            # Per-coordinate failure (off-frame/NaN): benign, skip star.
            return None
        except Exception as exc:  # noqa: BLE001 - re-raised as typed
            raise WcsMappingError(
                f"WCS mapping failed unexpectedly ({type(exc).__name__}): {exc}"
            ) from exc
    if not _header_has_wcs(header):
        raise WcsMappingError(
            "the master header carries no celestial WCS keywords "
            f"(missing among {_WCS_KEEP_KEYS}) — cannot map Gaia positions"
        )
    from astropy.wcs import WCS

    try:
        w = WCS(header)
    except Exception as exc:  # noqa: BLE001 - structural parse failure
        raise WcsMappingError(
            f"failed to parse a celestial WCS from the master header: {exc}"
        ) from exc
    try:
        xy = w.world_to_pixel(ra, dec)
        return tuple(map(float, xy))
    except InconsistentAxisTypesError as exc:
        raise WcsMappingError(
            f"WCS axis mismatch while mapping ({ra:.6f}, {dec:.6f}): {exc}"
        ) from exc
    except (ValueError, TypeError):
        return None
    except Exception as exc:  # noqa: BLE001 - re-raised as typed
        raise WcsMappingError(
            f"WCS mapping failed unexpectedly ({type(exc).__name__}): {exc}"
        ) from exc


def _gaia_position_candidates(
    gaia_catalog: list,
    wcs,
    master_header,
    diff0s: list[np.ndarray | None],
    z_mfs: list[np.ndarray | None],
    kernel: np.ndarray,
    z_min_floor: float = _GAIA_Z_MF_MIN,
) -> list[list[tuple[int, int]]]:
    """Fixed-position Gaia forced-photometry candidates (no trials penalty).

    For each catalog ``(ra, dec)`` within the master's frame bounds the
    residual's PSF-matched significance at the FIXED pixel is evaluated in
    every plane (the caller's ``wcs`` maps sky to the master plane grid; by
    default the master header's celestial WCS is parsed).  A catalog position
    is admitted when ``z_mf >= z_min_floor`` in a plane — because the
    position is a prior hypothesis, no local-maximum requirement and no
    trials penalty apply.  These candidates bypass the aggregate shape/
    transient gates but are still blended as PSF-shaped sources; the caller
    may additionally subject them to cross-frame verification.
    """
    n_planes = len(diff0s)
    out: list[list[tuple[int, int]]] = [[] for _ in range(n_planes)]
    if not gaia_catalog:
        return out
    # Structural WCS failure fails loud (card 50 S4) before any candidate is
    # silently dropped; per-coordinate failures stay benign.
    try:
        _world_to_pixel(float(gaia_catalog[0][0]), float(gaia_catalog[0][1]), wcs, master_header)
    except WcsMappingError:
        raise
    seen = set()
    mapped = 0
    for entry in gaia_catalog:
        ra, dec = float(entry[0]), float(entry[1])
        pix = _world_to_pixel(ra, dec, wcs, master_header)
        if pix is None:
            continue
        x = int(round(pix[0]))
        y = int(round(pix[1]))
        for c, (diff0, z_mf) in enumerate(zip(diff0s, z_mfs)):
            if diff0 is None or z_mf is None:
                continue
            hgt, wid = diff0.shape
            if not (0 <= y < hgt and 0 <= x < wid):
                continue
            mapped += 1
            key = (c, y, x)
            if key in seen:
                continue
            seen.add(key)
            zc = float(z_mf[y, x])
            if np.isfinite(zc) and zc >= z_min_floor:
                out[c].append((y, x))
    if mapped == 0:
        raise WcsMappingError(
            "no catalog position mapped into the master frame — the WCS "
            "does not cover the field or is broken; refusing to admit Gaia "
            "candidates blindly"
        )
    return out


def _frame_patch_evidence(
    plane: np.ndarray,
    cands: list[tuple[int, int]],
    half: int = _PATCH_HALF_CONSISTENCY,
) -> np.ndarray:
    """Per-frame verification of aggregate candidates on one plane.

    For every candidate ``(yc, xc)`` a 9x9 zero-padded patch is scored
    against the frame's OWN local noise: the patch peak above its robust
    median must reach ``_PER_FRAME_Z_MIN`` robust local sigmas, and the
    bright mask above half-peak must be roundish (elongation ≥
    ``_PER_FRAME_ELONG_MIN``; single-pixel masks count as round).  A
    satellite/cosmic trail is a thin streak in every frame it appears in
    and fails the elongation test; a real star is compact and round and
    passes.  Returns a boolean array over ``cands``.
    """
    if not cands:
        return np.zeros(0, dtype=bool)
    ys = np.asarray([c[0] for c in cands], dtype=np.int64)
    xs = np.asarray([c[1] for c in cands], dtype=np.int64)
    # Constant (zero) padding, not reflect: a bright source near the window
    # border must not be mirrored into the opposite border, which would
    # corrupt the elongation/moment gate with phantom copies.
    pad = np.pad(plane, half, mode="constant")
    py, px = ys + half, xs + half
    patches = np.stack(
        [
            pad[y - half : y + half + 1, x - half : x + half + 1]
            for y, x in zip(py, px)
        ]
    )  # (N, 2h+1, 2h+1)
    bg = np.median(patches, axis=(1, 2))
    resid = patches - bg[:, None, None]
    dev = np.abs(resid - np.median(resid, axis=(1, 2), keepdims=True))
    mad = np.median(dev, axis=(1, 2)) * 1.4826 + 1e-9
    peak = resid.max(axis=(1, 2))
    z = peak / mad
    thr = 0.5 * peak[:, None, None]
    mask = resid > thr
    n = mask.sum(axis=(1, 2)).astype(np.float64)
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    cy = (mask * yy[None]).sum(axis=(1, 2)) / np.maximum(n, 1.0)
    cx = (mask * xx[None]).sum(axis=(1, 2)) / np.maximum(n, 1.0)
    ixx = (mask * (xx[None] - cx[:, None, None]) ** 2).sum(axis=(1, 2)) / np.maximum(n, 1.0)
    iyy = (mask * (yy[None] - cy[:, None, None]) ** 2).sum(axis=(1, 2)) / np.maximum(n, 1.0)
    ixy = (
        mask * (xx[None] - cx[:, None, None]) * (yy[None] - cy[:, None, None])
    ).sum(axis=(1, 2)) / np.maximum(n, 1.0)
    tr = ixx + iyy
    det = ixx * iyy - ixy**2
    lam = 0.5 * (tr + np.sqrt(np.maximum(tr**2 - 4 * det, 0.0)))
    lam2 = 0.5 * (tr - np.sqrt(np.maximum(tr**2 - 4 * det, 0.0)))
    major = np.maximum(lam, np.maximum(lam2, 1e-9))
    minor = np.minimum(lam, np.minimum(lam2, major))
    elong = np.where(n < 4, 1.0, minor / major)  # degenerate: treat as round
    return (z >= _PER_FRAME_Z_MIN) & (elong >= _PER_FRAME_ELONG_MIN)


def _filter_candidates_by_consistency(
    frame_paths: list[Path],
    prepare_frame,
    master_shape: tuple[int, ...],
    cands: list[tuple[int, int]],
    workers: int,
    min_frames: int,
) -> list[tuple[int, int]]:
    """Keep shared candidates that appear as a real source in ≥
    ``min_frames`` frames (a second, verification pass over the raws).

    Candidates are verified against the per-frame SHARED plane (mean of the
    frame's channels, matching the shared detection field), so a star shows
    its common evidence across channels.  A candidate is kept only if its
    verifying frames (a) span at least ``_MIN_SPREAD_FRAC`` of the stack and
    (b) have a median gap ≥ ``_MIN_MEDIAN_GAP`` — a satellite/meteor lights
    the same cell in a tight run of consecutive frames (median gap 1, short
    window) and is rejected, while a star's random ~13% survival spreads its
    detections across the sequence.  Returns the filtered candidate list, so
    the phantom recoveries (satellite/cosmic objects that the aggregate field
    fattened past its own gates) never reach the blend.
    """
    if not cands:
        return []
    n_frames = len(frame_paths)
    counts = np.zeros(len(cands), dtype=np.int32)
    # verifying frame indices per candidate (small: <= n_frames ints each)
    idxs: list[list[int]] = [[] for _ in cands]
    min_spread = max(min_frames, int(_MIN_SPREAD_FRAC * n_frames))
    chunk = 2 * workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, n_frames, chunk):
            batch = frame_paths[start : start + chunk]
            for f_idx, planes in enumerate(
                pool.map(prepare_frame, batch),
                start=start,
            ):
                if planes.shape != master_shape:
                    continue
                shared = planes.mean(axis=0)
                ok = _frame_patch_evidence(shared, cands)
                counts[ok] += 1
                for k in np.nonzero(ok)[0]:
                    idxs[k].append(f_idx)
    kept: list[tuple[int, int]] = []
    for cand, n, idx_list in zip(cands, counts, idxs):
        if n < min_frames:
            continue
        if (idx_list[-1] - idx_list[0]) < min_spread:
            continue  # burst confined to a short window
        gaps = np.diff(np.asarray(idx_list, dtype=np.int64))
        if gaps.size and float(np.median(gaps)) < _MIN_MEDIAN_GAP:
            continue  # consecutive cluster: satellite/meteor, not a star
        kept.append(cand)
    return kept


def _fit_geometry_on_shared(
    diff0_shared: np.ndarray,
    yc: int,
    xc: int,
) -> tuple[dict, tuple[int, int, int, int]] | None:
    """Fit the PSF geometry ONCE on the shared excess field at a candidate.

    Reuses the star-removal machinery: an isotropic Moffat (amplitude, x0,
    y0, alpha, beta) on the shared-field patch, with the Gaussian-from-
    moments fallback when the fit fails or is degenerate; the fitted width is
    clamped compact (``_enforce_compact_width``).  The returned geometry and
    patch window are shared by ALL channels, so a recovered star has one
    common position and shape and only its per-channel amplitude differs.
    Returns ``(geom, (y0, y1, x0, x1))`` or None.
    """
    height, width = diff0_shared.shape
    y0, y1, x0, x1 = _patch_window(height, width, yc, xc, _PATCH_HALF)
    patch = diff0_shared[y0:y1, x0:x1]
    geom = _fit_star_geometry(
        patch, float(yc - y0), float(xc - x0), "moffat", _PSF_BETA
    )
    if geom is None:
        return None
    _enforce_compact_width(geom)
    # Guard against degenerate sub-pixel Moffat "pencil" fits: curve_fit can
    # let alpha collapse toward 0 with the centroid drifting off-grid, which
    # then misses its own target pixel and would blend nothing.  Fall back to
    # the proven Gaussian-from-moments estimate (the same fallback
    # ``_fit_star_geometry`` uses for degenerate fits), which stays anchored
    # on the grid and still carries the star's flux.
    xx0, yy0 = np.mgrid[0 : y1 - y0, 0 : x1 - x0].astype(np.float64)
    if _star_shape(geom, xx0, yy0)[yc - y0, xc - x0] < 0.25:
        finite = np.isfinite(patch)
        fill = float(np.median(patch[finite]))
        work = np.where(finite, patch, fill).astype(np.float64)
        bg0 = float(np.percentile(work, 5))
        a0 = float(np.max(work)) - bg0
        if a0 <= 1e-9:
            return None
        cx0 = min(max(float(xc - x0), 0.0), float(x1 - x0) - 1.0)
        cy0 = min(max(float(yc - y0), 0.0), float(y1 - y0) - 1.0)
        _, _, sigma0 = _patch_moments(work, cy0, cx0, bg0)
        geom = {
            "kind": "gaussian",
            "A": a0,
            "sigma": max(sigma0, 0.3),
            "xc": cx0,
            "yc": cy0,
            "B": bg0,
        }
        _enforce_compact_width(geom)
    return geom, (y0, y1, x0, x1)


def _plane_blend_params(
    diff0: np.ndarray,
    geom: dict,
    window: tuple[int, int, int, int],
    robust_sigma: float,
) -> dict | None:
    """Per-plane refit info for the shared geometry (one plane).

    Evaluates the shared PSF shape on the plane's own excess field and
    least-squares refits its amplitude (with a pedestal absorbed).  The
    refit amplitude acts as the plane's EVIDENCE: a plane carrying no real
    star signal refits to ~0, so this returns None (its pixels stay bit-
    identical) unless the amplitude exceeds ``_PER_PLANE_AMP_SIGMA`` robust
    sigmas of the plane.  Returns ``{"A", "patch_peak", "shape", "finite",
    "kind"}`` or None.
    """
    y0, y1, x0, x1 = window
    patch = diff0[y0:y1, x0:x1]
    finite = np.isfinite(patch)
    if not finite.any():
        return None
    xx, yy = np.mgrid[0 : y1 - y0, 0 : x1 - x0].astype(np.float64)
    shape = _star_shape(geom, xx, yy)
    refit = _refit_amplitude(patch, shape, finite)
    if refit is None:
        return None
    amplitude = refit[0]
    if not np.isfinite(amplitude):
        return None
    if amplitude < _PER_PLANE_AMP_SIGMA * robust_sigma:
        return None  # no real per-plane evidence: leave this channel alone
    # Card 50 T2-core: the amplitude is the bounded least-squares PSF
    # amplitude ONLY (the DAOPHOT/ALLSTAR contract).  The retired
    # ``max(LSQ, F/V)`` window-sum path inflated the amplitude without
    # bound — a single contaminated patch pixel (neighbor star wing,
    # remap-smear outlier) grows ``F`` arbitrarily, and the only cap was
    # 3x of the contaminated field's own peak (the ×1108 phantom class on
    # F50).  LSQ with an absorbed pedestal is bounded by construction.
    return {
        "A": float(amplitude),
        "patch_peak": float(np.max(patch[finite])),
        "shape": shape,
        "finite": finite,
        "kind": geom["kind"],
    }


# Post-blend residual gate (card 50 T2-core).  After a blend the patch is
# re-checked against the EVIDENCE field (the second-max field ``max2`` the
# recovery is restoring): if the blend correctly covered the evidence, the
# remaining evidence ``max2 - out`` is pure noise; if the blend was placed
# where no evidence exists, or added too little flux, a structured positive
# residual remains.  The gate is the PSF-filtered z of that residual, not
# its raw peak — a 9x9 pure-noise patch peaks at ~2.7σ routinely, so a
# 2-3σ peak gate would false-revert genuine recoveries (digest 53 Attack 3).
# Revert only when z_res >= 3.5 AND the residual fits a real amplitude
# (> 0.3x the blended amplitude): a noise ripple never reverts a strong star;
# a misplaced phantom's residual amplitude ≈ its own flux.
_RESIDUAL_Z_MIN = 3.5
_RESIDUAL_AMP_FRAC = 0.3


def _residual_gate_fails(
    region: np.ndarray,
    evidence_region: np.ndarray,
    addition: np.ndarray,
    shape: np.ndarray,
    amplitude: float,
) -> bool:
    """True when the blend leaves structured evidence mismatch.

    ``evidence_region`` is the second-max field patch (``max2``) for this
    plane — the excess the recovery is restoring.  ``resid = evidence -
    region`` is (i) positive where evidence is NOT yet covered by the blend
    (under-add / misplaced), or (ii) negative where the blend added flux
    with no evidence support (over-add).  Both are structured; the gate is
    the PSF-filtered z of |resid| plus a proportional amplitude term
    (digest 53 Attack 3), so a noise-level ripple never reverts a strong
    star.
    """
    resid = evidence_region - region
    finite = np.isfinite(resid)
    if not finite.any():
        return False
    kernel = default_psf_kernel()
    sigma_map = _local_noise_map(resid, finite)
    z_res = psf_matched_significance(
        np.where(finite, np.abs(resid), 0.0), sigma_map, kernel
    )
    z_max = float(np.nanmax(z_res))
    refit = _refit_amplitude(resid, shape, finite)
    if refit is None:
        return z_max >= _RESIDUAL_Z_MIN
    amp_res = float(refit[0])
    return (
        z_max >= _RESIDUAL_Z_MIN
        and abs(amp_res) > _RESIDUAL_AMP_FRAC * abs(amplitude)
    )


def _apply_blend(
    out_plane: np.ndarray,
    evidence_plane: np.ndarray,
    gain: float,
    robust_sigma: float,
    window: tuple[int, int, int, int],
    params: dict,
    amplitude: float,
) -> tuple[int, str] | None:
    """Blend the shared profile into one plane at the given amplitude.

    Each channel blends at its OWN per-plane LSQ amplitude (color-coherent:
    the same fitted geometry everywhere, the plane's own measured amplitude
    per channel — so a recovered star keeps its color against the equalized
    background instead of being forced neutral, S5).  The amplitude is
    capped at ``_AMPLITUDE_CAP`` x the plane's own patch peak, and the
    profile is added only where it exceeds half the robust noise, so patch
    far-field pixels stay bit-identical.  After blending, the residual gate
    (``_residual_gate_fails``) re-checks the EVIDENCE field (``max2``);
    a failing blend is reverted (the plane's original pixels are restored)
    — the DAOPHOT closure: a blend that leaves uncovered evidence (wrong
    placement or under-add) is flagged.  Returns ``(pixels_blended, kind)``
    or ``None`` when nothing blendable was written (including reverted
    blends).
    """
    y0, y1, x0, x1 = window
    amplitude = min(amplitude, _AMPLITUDE_CAP * params["patch_peak"])
    if amplitude <= 0.0:
        return None
    addition = (gain * amplitude) * params["shape"]
    region = out_plane[y0:y1, x0:x1]
    before = region.copy()
    blend = params["finite"] & (addition > max(0.5 * robust_sigma, 1e-9))
    if not blend.any():
        return None
    np.add(region, addition, out=region, where=blend)
    if _residual_gate_fails(
        region, evidence_plane[y0:y1, x0:x1], addition, params["shape"], amplitude
    ):
        region[:] = before
        return None
    return int(blend.sum()), params["kind"]


def recover_suppressed_stars(
    master_path: Path | str,
    frame_paths: list[Path],
    *,
    cfa_pattern: str = "GRBG",
    master_layout: str = "auto",
    sigma: float = 8.0,
    gain: float = 1.0,
    min_frac: float = 0.02,
    max_frac: float = 0.7,
    workers: int | None = None,
    in_place: bool = True,
    psf_sharp: bool = True,
    cross_frame_min: int = _CROSS_FRAME_MIN,
    z_min: float = _Z_MIN_DEFAULT,
    compact_min: float = _COMPACT_MIN_DEFAULT,
    elong_min: float = _ELONG_MIN_DEFAULT,
    detect_mode: str = _DETECT_MODE_DEFAULT,
    kernel: np.ndarray | None = None,
    fdr_q: float = _FDR_Q_DEFAULT,
    bg_box: int = _BG_BOX_DEFAULT,
    bg_filter_size: int = _BG_FILTER_SIZE_DEFAULT,
    gaia_catalog: list | None = None,
    wcs=None,
    min_color_planes: int | None = None,
    # Card 50 T2-core evidence: pass the stack's registration estimates (the
    # ``StackResult.registrations`` from ``stack_fits``) and the calibration
    # / normalization settings the stack used, and the evidence is prepared
    # on calibrated + registered frames instead of raw ones (fixes the S1
    # silent no-op and the S3 ±28 px placement phantoms).
    registrations: Sequence | None = None,
    bias_path: Path | str | None = None,
    dark_path: Path | str | None = None,
    flat_path: Path | str | None = None,
    dark_bias_subtracted: bool = False,
    dark_scale: float = 1.0,
    normalize: str = "none",
    equalize_cfa: bool = False,
    # True when the stack actually applied GLOBAL full-image normalization
    # (StackResult.normalize_global).  When the stack fell back to per-
    # tile normalization, the per-frame coefficients here are NOT the ones
    # the master was built with — re-applying a global re-estimate would
    # silently put the evidence on a wrong scale (hotfix, card 54).
    normalize_global: bool = True,
) -> dict:
    """Blend suppressed star flux back into a stacked master.

    ``master_path``: stacked FITS, channels-first (3, H, W), in either
    layout: a registered RGB master at full mosaic resolution (per-frame
    preparation debayers each raw frame), or a cfa-split super-pixel master
    (3, H/2, W/2).  ``master_layout``: ``"auto"`` detects the layout from
    the master shape versus the raw frame size; ``"rgb"`` / ``"cfa-split"``
    force one (and must agree, or a ValueError is raised).
    ``frame_paths``: the raw light frames (any order).
    ``psf_sharp``: when True (default) recover stars color-coherently:
    candidates are detected once on the shared excess field (mean across
    the three planes), each candidate's isotropic-Moffat geometry is fitted
    once there, and the fitted profile is blended into each plane whose own
    excess field refits a real amplitude (>= 2 robust sigmas of that plane)
    at that SAME position with that SAME shape; when False, keep the legacy
    per-pixel excess blend.
    ``cross_frame_min``: minimum number of frames in which an aggregate
    candidate must independently appear as a compact, roundish source
    (per-frame verification) for it to be recovered.  0/1 disables the
    gate (legacy behavior); the default 2 rejects satellite/cosmic trails,
    whose per-frame streaks fail the roundness test, while real stars pass.
    ``z_min`` / ``compact_min`` / ``elong_min``: the aggregate object
    priors (local-z significance, 7x7 energy within r=3, minor/major axis
    ratio); lowering them admits fainter/recovered-bluish candidates at the
    cost of more fragments.
    ``detect_mode``: ``"legacy"`` (default; unchanged candidate gates) or
    ``"psf_fdr"`` (opt-in scientific faint-star detection, when
    ``psf_sharp=True``): the SExtractor-style mesh background (``bg_box`` /
    ``bg_filter_size``) is subtracted from the SHARED excess field,
    candidates are scored with the PSF-matched significance (``kernel``,
    default a unit-flux Gaussian, sigma 1 px) and must reach
    ``max(z_min, fdr_cut)`` where ``fdr_cut`` is a Benjamini-Hochberg FDR
    cut (``fdr_q``) over candidate z's with family size capped at
    ``N_pix / psf_area``.  The compactness/elongation/transient and
    cross-frame consistency/temporal gates still apply.
    ``gaia_catalog``: optional list of ``(ra, dec)`` degrees for this field;
    when given, a forced-photometry check runs at every FIXED catalog
    position inside the master (``wcs`` — anything exposing
    ``world_to_pixel``; default: the master FITS header's celestial WCS is
    parsed).  Positions with ``z_mf >= 1.5`` are admitted without a trials
    penalty (the catalog entry is a prior hypothesis) and added to the
    recovered set; they bypass the aggregate local-maximum/shape gates but
    are still blended as PSF-shaped sources.  Requires no network; the
    existing Gaia TAP cache (``query_gaia_field`` in photometric_calib) can
    produce the catalog offline.

    ``registrations`` (card 50 T2-core): pass the stack's registration
    estimates (``StackResult.registrations``) and the evidence is measured
    on calibrated + registered frames instead of raws — the S1 ``frac≡1``
    silent no-op and the S3 ±28 px placement phantoms are fixed by
    construction.  ``bias_path``/``dark_path``/``flat_path``/
    ``dark_bias_subtracted``/``dark_scale`` reproduce the stack's
    calibration; ``normalize`` (none/add/mul/addscale/mulscale) re-applies
    the per-frame normalization; ``equalize_cfa`` re-applies the per-frame
    CFA class gains.  When ``registrations`` is None the legacy raw-frame
    evidence is used, but a detected scale mismatch (median transient
    fraction > 0.85 with zero blends) raises :class:`StackError` instead of
    silently doing nothing.  Recovery is opt-in (off by default) until the
    falsification gate passes: F50 + 20 injected makemoffat stars (5-of-40
    frames) must yield ≤1.5 px placement error, median flux ratio in
    [0.8, 1.2] and max flux ratio ≤ 3.

    Returns a stats dict: ``sources`` (pixels blended), ``n_stars`` (stars
    recovered; 0 in legacy mode), ``psf_model`` ("moffat" | "gaussian" |
    "none"), per-plane ``max_excess``, ``n_frames``, ``master_layout``,
    ``gain``, ``sigma``, ``cross_frame_min``, ``verified_cells`` (per-plane
    candidate counts after the consistency gate), ``raw_cells`` (before it),
    ``gaia_candidates`` (per-plane counts admitted by the forced-photometry
    hook), ``evidence`` ("registered-calibrated" | "raw"),
    ``scale_mismatch_detected`` and ``sidecar`` (path of the JSON position
    sidecar).  ``STARNSRC`` records the star count (legacy: blended pixel
    count); ``STARNCON`` records the verified cell total.
    """
    master_path = Path(master_path)
    with fits.open(master_path) as hdul:
        master = hdul[0].data.astype(np.float32)
        header = hdul[0].header.copy()
    if master.ndim != 3 or master.shape[0] != 3:
        raise ValueError(
            f"star recovery expects a channels-first (3,H,W) master, got {master.shape}"
        )
    if not frame_paths:
        raise ValueError("star recovery needs at least one raw frame")
    layout = _resolve_master_layout(
        master.shape, Path(frame_paths[0]), str(master_layout).lower()
    )
    prepare_frame = _FRAME_PREPARERS[layout]

    # T2-core evidence mode (card 50): when the caller hands over the stack's
    # registration estimates, the evidence is measured on calibrated +
    # registered frames instead of raws.  The registration map mirrors the
    # stack warp exactly; calibration masters are loaded once and applied
    # per frame; CFA gains and normalization coefficients are recomputed
    # with the stack's own estimators over the kept frame set.
    evidence_mode = False
    if registrations is not None:
        if layout != "rgb":
            raise StackError(
                "registered evidence requires the 'rgb' master layout "
                "(--register-grbg); got "
                f"{layout!r} — pass registrations=None to use raw evidence"
            )
        if len(registrations) != len(frame_paths):
            raise StackError(
                f"registration estimates ({len(registrations)}) do not match "
                f"the frame list ({len(frame_paths)}) — pass the stack's "
                "StackResult.registrations"
            )
        evidence_mode = True
        shape = (int(master.shape[1]), int(master.shape[2]))
        bias, dark, flat, flat_mean = _load_calibration_masters(
            None if bias_path is None else Path(bias_path),
            None if dark_path is None else Path(dark_path),
            None if flat_path is None else Path(flat_path),
            shape,
        )
        norm_coeffs = None
        normalize_mode = str(normalize).lower()
        if normalize_mode not in ("none", "add", "mul", "addscale", "mulscale"):
            raise StackError(
                f"normalize mode must be one of none/add/mul/addscale/"
                f"mulscale, got {normalize!r}"
            )
        if normalize_mode != "none":
            if not normalize_global:
                raise StackError(
                    "star recovery requires the stack's GLOBAL full-image "
                    "normalization, but the stack fell back to per-tile "
                    "normalization (its per-frame scale is not reproducible "
                    "here) — re-run the stack with --normalize "
                    f"{normalize_mode!r} on non-degenerate frames, or run "
                    "recovery with --normalize none"
                )
            norm_coeffs = _estimate_frame_normalization(
                frame_paths, shape, workers=workers
            )
            if norm_coeffs is None:
                raise StackError(
                    "could not estimate frame normalization coefficients for "
                    "star-recovery evidence (degenerate frames)"
                )
        gains_list: list[dict[str, float] | None] = [None] * len(frame_paths)
        if equalize_cfa:
            with ThreadPoolExecutor(max_workers=workers or 4) as pool:
                gains_list = list(
                    pool.map(
                        lambda p: _estimate_frame_cfa_gains(p, cfa_pattern, shape),
                        frame_paths,
                    )
                )
        if dark_scale != 1.0 and dark is not None:
            dark = np.asarray(dark, dtype=np.float32) * np.float32(dark_scale)
        evidence_cfgs = []
        for i, est in enumerate(registrations):
            loc = scl = ref_loc = ref_scl = None
            if norm_coeffs is not None:
                loc = norm_coeffs[0][i]
                scl = norm_coeffs[1][i]
                ref_loc = norm_coeffs[0][0]
                ref_scl = norm_coeffs[1][0]
            evidence_cfgs.append(
                {
                    "gains": gains_list[i],
                    "loc": loc,
                    "scl": scl,
                    "ref_loc": ref_loc,
                    "ref_scl": ref_scl,
                    "source_map": np.asarray(est.source_map, dtype=np.float32)
                    if isinstance(est, RegistrationEstimate)
                    else None,
                }
            )

        def _prepare_evidence(path: Path, cfg: dict) -> np.ndarray:
            return _prepare_evidence_frame(
                path,
                cfa_pattern,
                shape=shape,
                bias=bias,
                dark=dark,
                dark_bias_subtracted=dark_bias_subtracted,
                flat=flat,
                flat_mean=flat_mean,
                gains=cfg["gains"],
                loc=cfg["loc"],
                scl=cfg["scl"],
                ref_loc=cfg["ref_loc"],
                ref_scl=cfg["ref_scl"],
                normalize_mode=normalize_mode,
                source_map=cfg["source_map"],
            )

    # High floor for the transient-fraction statistic, from the master's
    # own robust noise.
    floors = []
    for c in range(3):
        ch = master[c]
        finite = np.isfinite(ch)
        mad = float(np.median(np.abs(ch[finite] - np.median(ch[finite]))))
        floors.append(float(np.nanmedian(ch)) + 8.0 * max(mad, 1e-6))
    floor = np.asarray(floors, dtype=np.float32)[:, None, None]

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    neg_inf = np.float32(-np.inf)
    max1 = np.full(master.shape, neg_inf, dtype=np.float32)
    max2 = np.full(master.shape, neg_inf, dtype=np.float32)
    count_above = np.zeros(master.shape, dtype=np.int32)
    n_frames = 0
    # Batch the frame reading: an unbounded pool.map queue over hundreds of
    # full-resolution frames prefetches them all at once (each prepared
    # frame is ~100 MB), which spiked memory past the limit on the 825-frame
    # full-res run.  Chunks of ~2x the worker count keep the pipeline full
    # while bounding peak memory.
    chunk = 2 * workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(frame_paths), chunk):
            batch = frame_paths[start : start + chunk]
            if evidence_mode:
                jobs = [
                    (path, evidence_cfgs[start + i])
                    for i, path in enumerate(batch)
                ]
                iter_planes = pool.map(lambda j: _prepare_evidence(*j), jobs)
            else:
                iter_planes = pool.map(
                    lambda p: prepare_frame(p, cfa_pattern), batch
                )
            for planes in iter_planes:
                if planes.shape != master.shape:
                    continue
                n_frames += 1
                gt = planes > max1
                max2 = np.where(gt, max1, np.maximum(max2, planes))
                max1 = np.where(gt, planes, max1)
                count_above += (planes > floor).astype(np.int32)
    frac = count_above / max(n_frames, 1)

    blended = 0
    n_stars = 0
    moffat_stars = 0
    gaussian_stars = 0
    recovered: list[dict] = []
    # Honest evidence label: "registered-calibrated" only when the run
    # actually applied calibration/normalization/equalization (masters
    # loaded or per-frame transforms active); otherwise "registered" (the
    # warp alone was applied).  Reported side-by-side with the stats.
    evidence_label = "raw"
    if evidence_mode:
        evidence_label = (
            "registered-calibrated"
            if (
                bias is not None
                or dark is not None
                or flat is not None
                or equalize_cfa
                or normalize_mode != "none"
            )
            else "registered"
        )
    stats = {
        "max_excess": [],
        "n_frames": n_frames,
        "master_layout": layout,
        "evidence": evidence_label,
    }
    out = master.copy()

    # Per-plane excess fields and their thresholds, computed once so the
    # candidate list can be filtered by cross-frame consistency before any
    # blending happens.
    diff0s: list[np.ndarray | None] = []
    robust_sigmas: list[float] = []
    threshs: list[float] = []
    for c in range(3):
        diff = max2[c] - master[c]
        finite = np.isfinite(diff) & (diff > neg_inf)
        if not finite.any():
            stats["max_excess"].append(0.0)
            diff0s.append(None)
            robust_sigmas.append(1e-6)
            threshs.append(0.0)
            continue
        offset = float(np.median(diff[finite]))
        diff0 = diff - offset
        med = float(np.median(diff0[finite]))
        mad = float(np.median(np.abs(diff0[finite] - med)))
        robust_sigma = max(1.4826 * mad, 1e-6)
        thresh = sigma * robust_sigma
        stats["max_excess"].append(round(float(diff0[finite].max()), 2))
        diff0s.append(diff0)
        robust_sigmas.append(robust_sigma)
        threshs.append(thresh)

    if psf_sharp:
        detect_mode = str(detect_mode).lower()
        # Color-coherent recovery: candidates are detected ONCE on the shared
        # excess field (mean across the three planes) and the PSF geometry is
        # fitted ONCE there, so a star is recovered at one position with one
        # shape; only the per-channel amplitude is refit on each plane's own
        # excess field (with a per-plane evidence gate).  This kills the
        # single-channel-only blends and per-channel position mismatch that
        # painted the S5 stack with red/magenta/blue speckle.
        diff0_shared = _shared_excess(diff0s)
        kernel_arr: np.ndarray | None = None
        z_mfs: list[np.ndarray | None] | None = None
        frac_shared = None
        if diff0_shared is not None:
            fplanes = [frac[c] for c in range(3) if diff0s[c] is not None]
            if fplanes:
                frac_shared = np.maximum.reduce(fplanes)
        if diff0_shared is None or frac_shared is None:
            cands: list[tuple[int, int]] = []
            stats["detect_mode"] = detect_mode
            stats["cross_frame_min"] = cross_frame_min
            stats["raw_cells"] = [0, 0, 0]
            stats["verified_cells"] = [0, 0, 0]
            stats["gaia_candidates"] = [0, 0, 0]
        else:
            finite_s = np.isfinite(diff0_shared)
            med_s = float(np.median(diff0_shared[finite_s]))
            mad_s = float(np.median(np.abs(diff0_shared[finite_s] - med_s)))
            robust_sigma_shared = max(1.4826 * mad_s, 1e-6)
            thresh_shared = sigma * robust_sigma_shared
            if detect_mode == "psf_fdr":
                kernel_arr = (
                    default_psf_kernel() if kernel is None else np.asarray(kernel, dtype=np.float64)
                )
                z_mfs = _zmf_planes(diff0s, kernel_arr, bg_box, bg_filter_size)
                z_mf_shared = _zmf_planes(
                    [diff0_shared], kernel_arr, bg_box, bg_filter_size
                )[0]
                cands = _detect_star_candidates_psf_fdr(
                    diff0_shared, frac_shared, min_frac, max_frac, kernel_arr,
                    z_min, fdr_q, compact_min, elong_min, z_mf_shared,
                )
            elif detect_mode == "legacy":
                cands = _detect_star_candidates(
                    diff0_shared, frac_shared, thresh_shared,
                    min_frac, max_frac,
                    z_min=z_min, compact_min=compact_min, elong_min=elong_min,
                )
            else:
                raise ValueError(
                    f"detect_mode must be 'legacy' or 'psf_fdr', got {detect_mode!r}"
                )
            stats["detect_mode"] = detect_mode
            stats["cross_frame_min"] = cross_frame_min

            def _coverage(cands_):
                return [
                    sum(
                        _plane_has_excess(diff0s[c], threshs[c], y, x)
                        for y, x in cands_
                    )
                    if diff0s[c] is not None
                    else 0
                    for c in range(3)
                ]

            stats["raw_cells"] = _coverage(cands)
            # Gaia forced photometry (opt-in): FIXED catalog positions are
            # admitted without a trials penalty (prior hypotheses) and skip
            # the aggregate local-maximum/shape gates — but they are merged
            # BEFORE the cross-frame consistency pass, so they go through the
            # SAME per-frame verification and temporal gates as every other
            # candidate (card 50 S3: the old code appended them after the
            # filter, bypassing verification entirely).
            if gaia_catalog:
                if kernel_arr is None:
                    kernel_arr = (
                        default_psf_kernel() if kernel is None else np.asarray(kernel, dtype=np.float64)
                    )
                    z_mfs = _zmf_planes(diff0s, kernel_arr, bg_box, bg_filter_size)
                gaia_cands = _gaia_position_candidates(
                    gaia_catalog, wcs, header, diff0s, z_mfs, kernel_arr
                )
                stats["gaia_candidates"] = [len(g) for g in gaia_cands]
                seen = set(cands)
                for g in gaia_cands:
                    for pos in g:
                        if pos not in seen:
                            seen.add(pos)
                            cands.append(pos)
            else:
                stats["gaia_candidates"] = [0, 0, 0]
            if cross_frame_min >= 2:
                if evidence_mode:
                    path_to_cfg = {
                        path: cfg for path, cfg in zip(frame_paths, evidence_cfgs)
                    }

                    def _verifier(path: Path) -> np.ndarray:
                        return _prepare_evidence(path, path_to_cfg[path])

                else:
                    def _verifier(path: Path) -> np.ndarray:
                        return prepare_frame(path, cfa_pattern)
                cands = _filter_candidates_by_consistency(
                    frame_paths,
                    _verifier,
                    master.shape,
                    cands,
                    workers,
                    cross_frame_min,
                )
                stats["verified_cells"] = _coverage(cands)
            else:
                stats["verified_cells"] = stats["raw_cells"]
            for yc, xc in cands:
                fitted = _fit_geometry_on_shared(diff0_shared, yc, xc)
                if fitted is None:
                    continue
                geom, window = fitted
                plane_params = []
                for c in range(3):
                    if diff0s[c] is None:
                        continue
                    params = _plane_blend_params(
                        diff0s[c], geom, window, robust_sigmas[c]
                    )
                    if params is not None:
                        plane_params.append((c, params))
                if not plane_params:
                    continue
                # Color-coherent admission: a candidate must show real excess in
                # at least two planes.  Single-plane-only evidence (hot pixels,
                # CR, one-channel CA fringes) otherwise paints a red/green/blue
                # blob — the S5 chroma regression source.  The shared median
                # amplitude is then blended into every admitted plane.
                if min_color_planes is not None and len(plane_params) < min_color_planes:
                    continue
                # A recovered star blends the SAME neutral profile into every
                # channel that showed evidence, with one shared amplitude (the
                # median of the per-plane refits) — so no single-channel-only
                # or imbalanced-color addition can reach the master.  Planes
                # whose refit is a noise-floor fraction of the strongest one
                # (below 1/3) do not set the star's scale.
                # Card 50 T2-core (S5): each admitted plane blends at ITS OWN
                # per-plane LSQ amplitude — the fitted geometry is shared (one
                # position, one shape), but the plane's own measured
                # amplitude sets its scale, so a recovered star keeps its
                # color against the equalized background instead of being
                # forced neutral.  The per-plane evidence gate and the
                # ``min_color_planes`` guard still block single-channel-only
                # blobs.
                star_blended = False
                recovered_pos: dict = {"y": int(yc), "x": int(xc), "planes": []}
                for c, params in plane_params:
                    result = _apply_blend(
                        out[c],
                        max2[c],
                        gain,
                        robust_sigmas[c],
                        window,
                        params,
                        params["A"],
                    )
                    if result is None:
                        continue
                    blended += result[0]
                    star_blended = True
                    recovered_pos["planes"].append(
                        [c, round(float(params["A"]), 4)]
                    )
                    if result[1] == "moffat":
                        moffat_stars += 1
                    else:
                        gaussian_stars += 1
                if star_blended:
                    n_stars += 1
                    recovered_pos["kind"] = (
                        "moffat" if moffat_stars >= gaussian_stars else "gaussian"
                    )
                    recovered.append(recovered_pos)
    else:
        for c in range(3):
            diff0 = diff0s[c]
            if diff0 is None:
                continue
            finite = np.isfinite(diff0)
            mask = (
                finite
                & (diff0 > threshs[c])
                & (frac[c] > min_frac)
                & (frac[c] < max_frac)
            )
            n = int(mask.sum())
            if n:
                out[c][mask] = master[c][mask] + gain * diff0[mask]
                blended += n

    stats["sources"] = blended
    stats["gain"] = gain
    stats["sigma"] = sigma
    stats["n_stars"] = n_stars
    if not psf_sharp or n_stars == 0:
        stats["psf_model"] = "none"
    else:
        stats["psf_model"] = (
            "moffat" if moffat_stars >= gaussian_stars else "gaussian"
        )

    # Card 50 S1: no silent no-op.  When the raw evidence sits on a
    # different absolute scale than the master (calibration/normalize
    # mismatch), every pixel passes the transient-fraction gate
    # (frac ≡ 1) and candidates are rejected wholesale; detect that
    # signature and fail loud with guidance instead of returning a dead
    # zero.  Healthy evidence is bimodal: most pixels have frac ≈ 0
    # (below the master floor), so a median frac near 1.0 with zero
    # blended stars is the mismatch fingerprint.
    scale_mismatch = False
    med_frac = 0.0
    if not evidence_mode and n_frames >= 3 and np.isfinite(frac).any():
        med_frac = float(np.nanmedian(frac))
        scale_mismatch = bool(med_frac > 0.85)
    stats["scale_mismatch_detected"] = scale_mismatch
    if scale_mismatch and blended == 0:
        raise StackError(
            "star recovery found nothing to blend and its raw-frame evidence "
            f"is on a different scale than the master (median transient "
            f"fraction {med_frac:.2f} — nearly every pixel passed the "
            "transient gate, so no candidate can be admitted) — almost "
            "certainly a calibration/normalize mismatch.  Pass the stack's "
            "registration estimates and calibration settings (--bias/"
            "--dark/--flat/--normalize) so recovery measures evidence on "
            "calibrated+registered frames."
        )

    # Card 50 S5/S8: recovery provenance is written even when nothing was
    # blended (zero-recovery is auditable, never silent), plus the position
    # sidecar for PCC-exclude / background sampling / audits (Attack 5).
    header["STARREC"] = (True, "Suppressed-star recovery executed")
    header["STARNGAIN"] = (float(gain), "Recovery blend gain")
    if psf_sharp:
        header["STARNSRC"] = (n_stars, "Recovered stars (PSF-fitted)")
    else:
        header["STARNSRC"] = (blended, "Recovered star pixels")
    if cross_frame_min >= 2 and stats.get("verified_cells"):
        header["STARNCON"] = (
            int(sum(stats["verified_cells"])),
            "Verified via cross-frame consistency",
        )

    sidecar_path = master_path.with_name(master_path.stem + "_starrrec.json")
    sidecar = {
        "version": "2-minimal",
        "requested": True,
        "evidence": evidence_label,
        "master_layout": layout,
        "psf_model": stats["psf_model"],
        "n_stars": n_stars,
        "sources_pixels": int(blended),
        "scale_mismatch_detected": scale_mismatch,
        "positions": recovered,
    }
    try:
        tmp_sc = sidecar_path.with_suffix(".json.tmp")
        tmp_sc.write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
        os.replace(tmp_sc, sidecar_path)
    except OSError as exc:
        raise StackError(
            f"could not write recovery sidecar {sidecar_path}: {exc}"
        ) from exc
    stats["sidecar"] = str(sidecar_path)

    _telemetry(
        {
            "event": "star_recovery",
            "version": "2-minimal",
            "n_stars": n_stars,
            "sources_pixels": int(blended),
            "psf_model": stats["psf_model"],
            "evidence": evidence_label,
            "scale_mismatch_detected": scale_mismatch,
            "sidecar": str(sidecar_path),
        },
        master_path,
    )

    if in_place:
        tmp = master_path.with_suffix(".fits.tmp")
        try:
            fits.PrimaryHDU(data=out.astype(np.float32), header=header).writeto(tmp)
            os.replace(tmp, master_path)
        except OSError as exc:
            raise StackError(f"could not write recovered master {master_path}: {exc}") from exc
    return stats


__all__ = ["recover_suppressed_stars"]
