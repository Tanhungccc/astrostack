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


def _detect_star_candidates(
    diff0: np.ndarray,
    frac_plane: np.ndarray,
    thresh: float,
    min_frac: float,
    max_frac: float,
) -> list[tuple[int, int]]:
    """Local maxima of the excess field above ``thresh``, transient-gated.

    A candidate is a finite pixel that is the maximum of its
    ``_LOCAL_MAX_SIZE`` neighbourhood, exceeds ``thresh`` and passes the
    transient-fraction gate (``min_frac < frac < max_frac``).  Returns
    ``(y, x)`` plane coordinates, brightest first, keeping only maxima at
    least ``_MIN_STAR_SEPARATION`` px apart (capped at
    ``_MAX_STARS_PER_PLANE``).
    """
    finite = np.isfinite(diff0)
    if not finite.any():
        return []
    work = np.where(finite, diff0, np.float32(-np.inf))
    local_max = ndimage.maximum_filter(work, size=_LOCAL_MAX_SIZE, mode="nearest")
    gate = (
        finite
        & (work >= local_max)
        & (work > thresh)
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
        if all((y - ky) ** 2 + (x - kx) ** 2 >= min_sep2 for ky, kx in kept):
            kept.append((y, x))
    return kept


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

    Returns a stats dict: ``sources`` (pixels blended), ``n_stars`` (stars
    recovered; 0 in legacy mode), ``psf_model`` ("moffat" | "gaussian" |
    "none"), per-plane ``max_excess``, ``n_frames``, ``master_layout``,
    ``gain``, ``sigma``.  ``STARNSRC`` records the recovered star count
    (legacy: blended pixel count).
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
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for planes in pool.map(
            lambda p: prepare_frame(p, cfa_pattern), frame_paths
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
    for c in range(3):
        diff = max2[c] - master[c]
        finite = np.isfinite(diff) & (diff > neg_inf)
        if not finite.any():
            stats["max_excess"].append(0.0)
            continue
        offset = float(np.median(diff[finite]))
        diff0 = diff - offset
        med = float(np.median(diff0[finite]))
        mad = float(np.median(np.abs(diff0[finite] - med)))
        robust_sigma = max(1.4826 * mad, 1e-6)
        thresh = sigma * robust_sigma
        stats["max_excess"].append(round(float(diff0[finite].max()), 2))
        if psf_sharp:
            for yc, xc in _detect_star_candidates(
                diff0, frac[c], thresh, min_frac, max_frac
            ):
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
            mask = (
                finite
                & (diff0 > thresh)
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

    if in_place:
        tmp = master_path.with_suffix(".fits.tmp")
        fits.PrimaryHDU(data=out.astype(np.float32), header=header).writeto(tmp)
        os.replace(tmp, master_path)
    return stats


__all__ = ["recover_suppressed_stars"]
