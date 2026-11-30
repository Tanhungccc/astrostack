"""Band I/O reference driver for drizzle v2.

Reads raw FITS row bands and feeds :mod:`astrostack.stacking.drizzle_core`.
This is the *reference* driver: it applies optional bias/dark/flat,
per-frame normalisation and rejection masks, but has no equalize_cfa,
no GPU/Numba fast path and is not wired to ``_drizzle_tile`` yet.

Output contract (written to FITS)::

    BUNIT   = 'ADU'
    DRZUNIT = 'counts' | 'cps'
    DRZSC   = scale
    DRZPFR  = pixfrac
    DRZKRN  = 'square'
    DRIZZLE = True
    STACKMTH= 'DRIZZLE'
    NSTACK  = number of frames
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack.backends import CpuBackend
from astrostack.errors import StackError
from astrostack.fits_io import read_tile
from astrostack.stacking.drizzle_core import (
    DrizzleParams,
    drizzle_accumulate,
    drizzle_finalize,
    forward_affine_from_source_map,
    new_band,
)

__all__ = ["drizzle_fits_reference"]


def _inverse_affine(source_map: np.ndarray, scale: float, y0: int) -> np.ndarray:
    """output->source ``source_map`` -> forward input->output local affine."""
    return forward_affine_from_source_map(source_map, scale, y0=y0)


# CAP-EXCEED(function>80): the band driver keeps calibration, normalization,
# rejection, affine localisation and header provenance in one loop so every
# band sees the exact same per-frame state; splitting would duplicate the
# band-crop arithmetic that the E1/calibration tests pin.
def drizzle_fits_reference(
    paths,
    estimates,
    output_path: Path,
    shape: tuple[int, int],
    params: DrizzleParams,
    *,
    band_rows: int = 128,
    backend: str = "core",
    frame_weights=None,
    bias=None,
    dark=None,
    flat=None,
    flat_mean: float | None = None,
    dark_bias_subtracted: bool = False,
    norm_locations=None,
    norm_scales=None,
    normalize_mode: str = "none",
    frame_gains_for=None,
    rejection_maps=None,
    saturation_limits=None,
    registration_model: str | None = None,
    registration_quality: float | None = None,
    registration_fallback: bool = False,
    overwrite: bool = False,
) -> dict:
    """Drizzle raw FITS frames through the pure core (reference driver).

    ``estimates[i]`` maps output sensor coordinates to source sensor
    coordinates.  Optional ``bias``/``dark``/``flat`` are FULL-SIZE
    arrays (cropped per band); ``norm_locations``/``norm_scales`` are
    global per-frame IKSS arrays (reference = index 0);
    ``rejection_maps`` is ``(N,H,W)`` bool or a list of 2-D masks.
    ``frame_gains_for(path)`` returns the per-frame CFA colour-class gains
    (card 62 / AP-27): applied after calibration and before the normalize
    coefficients — the tiled path's ``calibrate → gains → cosmetic`` order,
    safe here because the CFA crop is even-snapped (Bayer phase preserved).
    """
    paths = [Path(p) for p in paths]
    estimates = list(estimates)
    if len(paths) != len(estimates):
        raise StackError(
            f"paths/estimates length mismatch: {len(paths)} vs {len(estimates)}"
        )
    if not paths:
        raise StackError("drizzle_fits_reference needs at least one frame")
    if backend not in {"core", "numba", "cuda"}:
        raise StackError(f"backend must be core/numba/cuda, got {backend!r}")
    h, w = int(shape[0]), int(shape[1])
    for name, master in (("bias", bias), ("dark", dark), ("flat", flat)):
        if master is not None and np.asarray(master).shape != (h, w):
            raise StackError(
                f"{name} master shape {np.asarray(master).shape} != frame {(h, w)}"
            )
    if normalize_mode not in {"none", "add", "mul", "addscale", "mulscale"}:
        raise StackError(f"unknown normalize_mode {normalize_mode!r}")
    if normalize_mode != "none":
        if norm_locations is None or norm_scales is None:
            raise StackError("normalize_mode needs norm_locations and norm_scales")
        if len(norm_locations) != len(paths) or len(norm_scales) != len(paths):
            raise StackError("norm arrays length must equal number of frames")
    if rejection_maps is not None:
        rej_arr = np.asarray(rejection_maps)
        if rej_arr.ndim == 3 and rej_arr.shape != (len(paths), h, w):
            raise StackError(
                f"rejection_maps shape {rej_arr.shape} != {(len(paths), h, w)}"
            )
    scale = float(params.scale)
    out_h = int(round(h * scale))
    out_w = int(round(w * scale))
    channels = 3 if params.cfa else 1
    result = np.full((channels, out_h, out_w), np.nan, dtype=np.float32)
    margin = int(np.ceil(params.pixfrac * scale / 2.0)) + 2
    n_hit = n_miss = 0
    rows = max(1, int(band_rows))
    for y0 in range(0, out_h, rows):
        y1 = min(out_h, y0 + rows)
        if backend == "cuda":
            from astrostack.stacking.drizzle_core_gpu import GpuBand

            device_band = GpuBand(y0, y1 - y0, out_w, channels)
            band = None
            band_hits = 0
        else:
            band = new_band(y0, y1 - y0, out_w, channels)
            device_band = None
            band_hits = 0
        for index, (path, estimate) in enumerate(zip(paths, estimates)):
            # Source bbox covering this output band (+ drop margin).
            corners = np.array(
                [
                    [0.0, y0],
                    [out_w, y0],
                    [0.0, y1],
                    [out_w, y1],
                ]
            )
            if params.model == "homography":
                raw_h = np.asarray(estimate.homography, dtype=np.float64)
                if raw_h.shape != (3, 3):
                    raise StackError(
                        "homography band driver needs a 3x3 estimate.homography"
                    )
                matrix = (
                    np.diag([scale, scale, 1.0]) @ raw_h
                    if scale != 1.0
                    else raw_h
                )
                try:
                    inverse = np.linalg.inv(matrix)
                except np.linalg.LinAlgError as exc:
                    raise StackError("homography matrix is singular") from exc
                homogeneous = np.column_stack(
                    (corners, np.ones(len(corners), dtype=np.float64))
                )
                mapped = homogeneous @ inverse.T
                weights = mapped[:, 2]
                if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
                    raise StackError(
                        "inverse homography maps a band corner to w <= 0"
                    )
                src = mapped[:, :2] / weights[:, None]
                global_affine = None
            else:
                global_affine = _inverse_affine(estimate.source_map, scale, 0)
                inv = np.linalg.inv(global_affine[:, :2])
                src = (corners - global_affine[:, 2]) @ inv.T
            sx0 = max(0, int(np.floor(src[:, 0].min())) - margin)
            sx1 = min(w, int(np.ceil(src[:, 0].max())) + margin)
            sy0 = max(0, int(np.floor(src[:, 1].min())) - margin)
            sy1 = min(h, int(np.ceil(src[:, 1].max())) + margin)
            if params.cfa is not None:
                # CFA channel is chosen by the INPUT pixel parity; a crop
                # starting on an odd row/column would flip R/G/B.  Aligning
                # the crop origin to even keeps the sensor Bayer phase.
                sx0 -= sx0 % 2
                sy0 -= sy0 % 2
            if sx0 >= sx1 or sy0 >= sy1:
                n_miss += 1
                continue
            data = read_tile(path, sy0, sy1, sx0, sx1).astype(np.float32)
            sat = None if saturation_limits is None else saturation_limits.get(
                path, saturation_limits.get(str(path))
            )
            if sat is not None:
                data[data >= float(sat)] = np.nan
            if bias is not None or dark is not None or flat is not None:
                data = CpuBackend().calibrate_frame(
                    data,
                    bias=None if bias is None else bias[sy0:sy1, sx0:sx1],
                    dark=None if dark is None else dark[sy0:sy1, sx0:sx1],
                    dark_bias_subtracted=dark_bias_subtracted,
                    flat=None if flat is None else flat[sy0:sy1, sx0:sx1],
                    flat_mean=flat_mean,
                )
            if frame_gains_for is not None and params.cfa is not None:
                from astrostack.fits_stack import _apply_cfa_gains_inplace

                gains = frame_gains_for(path)
                if gains:
                    _apply_cfa_gains_inplace(data, params.cfa, gains)
            if normalize_mode != "none":
                loc_i = float(np.asarray(norm_locations)[index])
                scl_i = float(np.asarray(norm_scales)[index])
                ref_loc = float(np.asarray(norm_locations)[0])
                ref_scl = float(np.asarray(norm_scales)[0])
                if normalize_mode == "add":
                    data = data + (ref_loc - loc_i)
                elif normalize_mode == "addscale":
                    data = (data - loc_i) * (ref_scl / scl_i) + ref_loc
                else:
                    data = data * (ref_scl / scl_i)
            if rejection_maps is not None:
                rej = rejection_maps[index]
                data[rej[sy0:sy1, sx0:sx1]] = np.nan
            # Re-express the map in (cropped source -> global output).
            if params.model == "homography":
                shift = np.array(
                    [[1.0, 0.0, sx0], [0.0, 1.0, sy0], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                local = matrix @ shift
            else:
                local = global_affine.copy()
                # core expects GLOBAL output coordinates; it subtracts band.y0 itself.
                local[:, 2] += global_affine[:, :2] @ np.array(
                    [sx0, sy0], dtype=np.float64
                )
            fw = 1.0 if frame_weights is None else float(frame_weights[index])
            if backend == "cuda":
                band_hits += device_band.add_frame(data, local, params, fw)
            elif backend == "numba":
                from astrostack.stacking.drizzle_core_numba import (
                    drizzle_accumulate_numba,
                )
                report = drizzle_accumulate_numba(
                    band, data, None, local, params, fw
                )
                n_hit += int(report["nhit"])
                n_miss += int(report["nmiss"])
            else:
                report = drizzle_accumulate(band, data, None, local, params, fw)
                n_hit += int(report["nhit"])
                n_miss += int(report["nmiss"])
        if backend == "cuda":
            image, weight, _ncont, _hits = device_band.finalize(params)
            device_band.release()
            n_hit += band_hits
            result[:, y0:y1, :] = np.where(weight > 0, image, np.nan)
            continue
        image, weight, _ = drizzle_finalize(band, params)
        result[:, y0:y1, :] = np.where(weight > 0, image, np.nan)

    header = fits.Header()
    header["BUNIT"] = ("ADU", "counts per output pixel")
    header["DRZUNIT"] = (params.units, "drizzle output unit")
    header["DRZSC"] = (scale, "output pixels per input pixel")
    header["DRZPFR"] = (params.pixfrac, "drop size in input pixels")
    header["DRZKRN"] = (params.kernel, "drizzle kernel")
    if frame_gains_for is not None:
        header["EQCFA"] = (True, "CFA class gains equalized per frame (card 62)")
    header["DRIZZLE"] = (True, "drizzled stack")
    header["STACKMTH"] = ("DRIZZLE", "combination method")
    header["NSTACK"] = (len(paths), "number of input frames")
    first_header = fits.getheader(paths[0])
    for key in ("DATE-OBS", "OBJECT", "EXPTIME", "GAIN", "TELESCOP", "INSTRUME"):
        if key in first_header:
            header[key] = first_header[key]
    if params.cfa:
        header["BAYERPAT"] = (params.cfa, "CFA pattern routed per pixel")
    header["BIASCOR"] = (bias is not None, "bias master applied")
    header["DARKCOR"] = (dark is not None, "dark master applied")
    header["FLATCOR"] = (flat is not None, "flat master applied")
    header["NORMMODE"] = (normalize_mode, "per-frame normalization")
    header["REJMAP"] = (rejection_maps is not None, "per-frame rejection masks applied")
    header["DRZBACK"] = (f"{backend}-band", "drizzle backend")
    header["DRZMODEL"] = (params.model, "projective model")
    if registration_model is not None:
        header["REGMODEL"] = (
            registration_model,
            "registration model actually used",
        )
    if registration_quality is not None:
        header["REGQUAL"] = (float(registration_quality), "mean ECC response")
    if registration_fallback:
        header["REGFALL"] = (
            True,
            "ECC quality below threshold; translation used",
        )
    out = Path(output_path)
    if out.exists() and not overwrite:
        raise StackError(f"output exists: {out}; use overwrite=True")
    out.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=result, header=header).writeto(out, overwrite=True)
    return {
        "output": out,
        "shape": result.shape,
        "n_frames": len(paths),
        "nhit": n_hit,
        "nmiss": n_miss,
        "units": params.units,
        "scale": scale,
    }
