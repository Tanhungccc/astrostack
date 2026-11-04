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

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack.cfa import debayer_any_pattern, split_cfa_planes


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
) -> dict:
    """Blend suppressed star flux back into a stacked master.

    ``master_path``: stacked FITS, channels-first (3, H, W), in either
    layout: a registered RGB master at full mosaic resolution (per-frame
    preparation debayers each raw frame), or a cfa-split super-pixel master
    (3, H/2, W/2).  ``master_layout``: ``"auto"`` detects the layout from
    the master shape versus the raw frame size; ``"rgb"`` / ``"cfa-split"``
    force one (and must agree, or a ValueError is raised).
    ``frame_paths``: the raw light frames (any order).  Returns a stats dict
    (sources blended, per-plane max excess, frame count, layout).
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
        stats["max_excess"].append(round(float(diff0[finite].max()), 2))

    stats["sources"] = blended
    stats["gain"] = gain
    stats["sigma"] = sigma
    if blended == 0:
        return stats

    header["STARREC"] = (True, "Suppressed-star recovery applied")
    header["STARNGAIN"] = (float(gain), "Recovery blend gain")
    header["STARNSRC"] = (blended, "Recovered star pixels")

    if in_place:
        tmp = master_path.with_suffix(".fits.tmp")
        fits.PrimaryHDU(data=out.astype(np.float32), header=header).writeto(tmp)
        os.replace(tmp, master_path)
    return stats


__all__ = ["recover_suppressed_stars"]
