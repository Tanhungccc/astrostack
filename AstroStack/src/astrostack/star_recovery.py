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
local maxima of ``diff0`` (``scipy.ndimage.maximum_filter`` size 5, above
``sigma * robust_sigma(diff0)``, transient-gated, brightest kept at >= 6 px
separation) are fitted with an isotropic Moffat — reusing the proven
``star_removal`` PSF machinery, with a Gaussian-from-moments fallback — and
the *fitted profile* is added to the star's patch (amplitude capped at 3x
the local excess peak).  Each recovery is therefore one compact, PSF-shaped
source at the star's position instead of a swarm of blended fragments, and
every pixel outside the fitted patches stays bit-identical.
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

import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

from astrostack.cfa import debayer_any_pattern, split_cfa_planes
# PSF-shaped recovery reuses the proven star-removal fit machinery
# (isotropic Moffat via curve_fit, Gaussian-from-moments fallback, fixed-
# shape least-squares amplitude refit).
from astrostack.star_removal import _fit_star_geometry, _refit_amplitude, _star_shape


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
    """Local maxima of the excess field with object priors, transient-gated.

    A candidate must be a local maximum (``_LOCAL_MAX_SIZE``) whose excess
    exceeds ``thresh`` AND at least ``z_min`` robust local sigmas
    (``_local_noise_map``), whose 7x7 energy is compact (≥
    ``compact_min`` within r=3), and that passes the transient-fraction gate
    (``min_frac < frac < max_frac``).  These priors reject the noise field's
    diffuse blobs (“mold” spots) that a single global threshold attracted.
    Returns ``(y, x)`` plane coordinates, brightest first, keeping maxima at
    least ``_MIN_STAR_SEPARATION`` px apart (capped).
    """
    finite = np.isfinite(diff0)
    if not finite.any():
        return []
    work = np.where(finite, diff0, np.float32(-np.inf))
    local_max = ndimage.maximum_filter(work, size=_LOCAL_MAX_SIZE, mode="nearest")
    z = work / _local_noise_map(diff0, finite)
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
    cfa_pattern: str,
    master_shape: tuple[int, ...],
    cands: list[list[tuple[int, int]]],
    workers: int,
    min_frames: int,
) -> list[list[tuple[int, int]]]:
    """Keep aggregate candidates that appear as a real source in ≥
    ``min_frames`` frames (a second, verification pass over the raws).

    A candidate is kept only if its verifying frames (a) span at least
    ``_MIN_SPREAD_FRAC`` of the stack and (b) have a median gap ≥
    ``_MIN_MEDIAN_GAP`` — a satellite/meteor lights the same cell in a
    tight run of consecutive frames (median gap 1, short window) and is
    rejected, while a star's random ~13% survival spreads its detections
    across the sequence.  Returns per-plane candidate lists filtered by the
    per-frame evidence, so the phantom recoveries (satellite/cosmic objects
    that the aggregate field fattened past its own gates) never reach the
    blend.
    """
    n_frames = len(frame_paths)
    counts = [np.zeros(len(c), dtype=np.int32) for c in cands]
    # verifying frame indices per candidate (small: <= n_frames ints each)
    idxs = [[[] for _ in c_plane] for c_plane in cands]
    min_spread = max(min_frames, int(_MIN_SPREAD_FRAC * n_frames))
    chunk = 2 * workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, n_frames, chunk):
            batch = frame_paths[start : start + chunk]
            for f_idx, planes in enumerate(
                pool.map(lambda p: prepare_frame(p, cfa_pattern), batch),
                start=start,
            ):
                if planes.shape != master_shape:
                    continue
                for c, c_plane in enumerate(cands):
                    if not c_plane:
                        continue
                    ok = _frame_patch_evidence(planes[c], c_plane)
                    counts[c][ok] += 1
                    for k in np.nonzero(ok)[0]:
                        idxs[c][k].append(f_idx)
    out = []
    for c_plane, cnt, per_cand_idx in zip(cands, counts, idxs):
        kept = []
        for cand, n, idx_list in zip(c_plane, cnt, per_cand_idx):
            if n < min_frames:
                continue
            if (idx_list[-1] - idx_list[0]) < min_spread:
                continue  # burst confined to a short window
            gaps = np.diff(np.asarray(idx_list, dtype=np.int64))
            if gaps.size and float(np.median(gaps)) < _MIN_MEDIAN_GAP:
                continue  # consecutive cluster: satellite/meteor, not a star
            kept.append(cand)
        out.append(kept)
    return out


def _blend_psf_star(
    out_plane: np.ndarray,
    diff0: np.ndarray,
    yc: int,
    xc: int,
    gain: float,
    robust_sigma: float,
) -> tuple[int, str] | None:
    """Fit one excess candidate and blend the fitted profile into the patch.

    The fit reuses the star-removal machinery: an isotropic Moffat
    (amplitude, x0, y0, alpha, beta) on the ``diff0`` patch, with the
    Gaussian-from-moments fallback when the fit fails or is degenerate.
    The fitted width is clamped compact (``_enforce_compact_width``), the
    blended amplitude is the patch's least-squares refit for that shape,
    capped at ``_AMPLITUDE_CAP`` x the patch peak of ``diff0``; the profile
    is added only where it exceeds half the robust noise, so patch
    far-field pixels stay bit-identical.  Returns ``(pixels_blended, kind)``
    or ``None`` when nothing blendable was fitted.
    """
    height, width = diff0.shape
    y0, y1, x0, x1 = _patch_window(height, width, yc, xc, _PATCH_HALF)
    patch = diff0[y0:y1, x0:x1]
    geom = _fit_star_geometry(
        patch, float(yc - y0), float(xc - x0), "moffat", _PSF_BETA
    )
    if geom is None:
        return None
    _enforce_compact_width(geom)
    finite = np.isfinite(patch)
    if not finite.any():
        return None
    patch_peak = float(np.max(patch[finite]))
    xx, yy = np.mgrid[0 : y1 - y0, 0 : x1 - x0].astype(np.float64)
    shape = _star_shape(geom, xx, yy)
    refit = _refit_amplitude(patch, shape, finite)
    if refit is None:
        return None
    amplitude = refit[0]
    if not np.isfinite(amplitude):
        return None
    amplitude = min(amplitude, _AMPLITUDE_CAP * patch_peak)
    if amplitude <= 0.0:
        return None

    addition = (gain * amplitude) * shape
    region = out_plane[y0:y1, x0:x1]
    blend = finite & (addition > max(0.5 * robust_sigma, 1e-9))
    if not blend.any():
        return None
    np.add(region, addition, out=region, where=blend)
    return int(blend.sum()), geom["kind"]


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
) -> dict:
    """Blend suppressed star flux back into a stacked master.

    ``master_path``: stacked FITS, channels-first (3, H, W), in either
    layout: a registered RGB master at full mosaic resolution (per-frame
    preparation debayers each raw frame), or a cfa-split super-pixel master
    (3, H/2, W/2).  ``master_layout``: ``"auto"`` detects the layout from
    the master shape versus the raw frame size; ``"rgb"`` / ``"cfa-split"``
    force one (and must agree, or a ValueError is raised).
    ``frame_paths``: the raw light frames (any order).
    ``psf_sharp``: when True (default) recover stars by fitting an
    isotropic Moffat to the excess field at each detected candidate and
    blending the fitted profile (compact, PSF-shaped recoveries); when
    False, keep the legacy per-pixel excess blend.
    ``cross_frame_min``: minimum number of frames in which an aggregate
    candidate must independently appear as a compact, roundish source
    (per-frame verification) for it to be recovered.  0/1 disables the
    gate (legacy behavior); the default 2 rejects satellite/cosmic trails,
    whose per-frame streaks fail the roundness test, while real stars pass.
    ``z_min`` / ``compact_min`` / ``elong_min``: the aggregate object
    priors (local-z significance, 7x7 energy within r=3, minor/major axis
    ratio); lowering them admits fainter/recovered-bluish candidates at the
    cost of more fragments.

    Returns a stats dict: ``sources`` (pixels blended), ``n_stars`` (stars
    recovered; 0 in legacy mode), ``psf_model`` ("moffat" | "gaussian" |
    "none"), per-plane ``max_excess``, ``n_frames``, ``master_layout``,
    ``gain``, ``sigma``, ``cross_frame_min``, ``verified_cells`` (per-plane
    candidate counts after the consistency gate) and ``raw_cells`` (before
    it).  ``STARNSRC`` records the star count (legacy: blended pixel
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
            for planes in pool.map(
                lambda p: prepare_frame(p, cfa_pattern), batch
            ):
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
    stats = {"max_excess": [], "n_frames": n_frames, "master_layout": layout}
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
        cands = [
            _detect_star_candidates(
                diff0, frac[c], thresh, min_frac, max_frac,
                z_min=z_min, compact_min=compact_min, elong_min=elong_min,
            )
            if diff0 is not None
            else []
            for c, (diff0, thresh) in enumerate(zip(diff0s, threshs))
        ]
        stats["cross_frame_min"] = cross_frame_min
        stats["raw_cells"] = [len(c) for c in cands]
        if cross_frame_min >= 2:
            cands = _filter_candidates_by_consistency(
                frame_paths,
                prepare_frame,
                cfa_pattern,
                master.shape,
                cands,
                workers,
                cross_frame_min,
            )
            stats["verified_cells"] = [len(c) for c in cands]
        else:
            stats["verified_cells"] = stats["raw_cells"]
        for c, c_plane in enumerate(cands):
            diff0 = diff0s[c]
            if diff0 is None:
                continue
            robust_sigma = robust_sigmas[c]
            for yc, xc in c_plane:
                result = _blend_psf_star(
                    out[c], diff0, yc, xc, gain, robust_sigma
                )
                if result is None:
                    continue
                blended += result[0]
                n_stars += 1
                if result[1] == "moffat":
                    moffat_stars += 1
                else:
                    gaussian_stars += 1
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
    if blended == 0:
        return stats

    header["STARREC"] = (True, "Suppressed-star recovery applied")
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

    if in_place:
        tmp = master_path.with_suffix(".fits.tmp")
        fits.PrimaryHDU(data=out.astype(np.float32), header=header).writeto(tmp)
        os.replace(tmp, master_path)
    return stats


__all__ = ["recover_suppressed_stars"]
