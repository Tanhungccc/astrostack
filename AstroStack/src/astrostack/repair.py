"""Targeted raw-FITS repair for sentinel-confirmed artifacts (DESIGN 3).

Re-opens the raw frames ONLY inside merged+dilated boxes around the
confirmed sentinel mask, re-aligns them with the *persisted* registration
estimates (pixel-identical to the main pass), identifies the offender
frame(s) per box, and re-combines the box with the MAIN combiner — never a
foreign estimator, so there is no statistical seam by construction
(RISK_AUDIT S3-3).  Repair runs on the CPU backend only (small boxes; no
new CUDA surface).  Only ``mask`` pixels are written back: a repair
decision is never applied to a protected science pixel (golden rule).

This module is imported lazily by ``fits_stack.stack_fits`` so the
multi-session merge surface of ``fits_stack.py`` stays thin
(RISK_AUDIT S3-5).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from astrostack.cfa import RegistrationEstimate
from astrostack.errors import StackError
from astrostack.sentinel import (
    REPAIR_DILATE_PX,
    REPAIR_PAD_PX,
    boxes_from_mask,
    identify_offenders,
    offender_core_mask,
)

# Raw FITS sample bytes for the I/O cost model (int16 typical; DESIGN 3
# step 3 uses 2 B/sample).
RAW_BYTES_PER_SAMPLE = 2


@dataclass
class RepairContext:
    """Everything the repair pass needs, bundled by ``fits_stack``.

    The preparation callables close over the calibration/cosmetic/debayer
    context of the main pass, so repaired samples go through EXACTLY the
    same pixel preparation chain (calibration -> cosmetic -> debayer or
    plane split -> align -> normalization) as the stacked samples they
    replace.
    """

    paths: Sequence[Path]
    estimates: Sequence[RegistrationEstimate]
    patterns: Sequence[str | None]
    image_shape: tuple[int, int]                  # full mosaic (H, W)
    channels: bool                                # prepared tiles (h, w, 3)?
    cfa_split: bool                               # planes path (half-res grid)
    register_grbg: bool
    # Preparation context (mirrors the main pass exactly).
    backend: object = None                        # CPU backend for repair
    masters: dict = field(default_factory=dict)
    dark_bias_subtracted: bool = False
    flat_mean: float | None = None
    saturation_limits: dict = field(default_factory=dict)
    reject_saturated: bool = False
    warm_fraction: float = 0.0
    dark_scale: float | Callable[[Path], float] = 1.0
    equalize_cfa: bool = False
    # R50 (research 47 §2.3): whole-frame per-frame CFA gain provider,
    # wired by fits_stack so repair re-prep applies the SAME per-frame
    # gains the main pass used (per-tile re-estimation here would change
    # the repaired samples' colour balance).
    cfa_gains_for: (
        Callable[[Path, str | None], dict[str, float] | None] | None
    ) = None
    # Normalization (persisted per-frame coefficients from the main pass).
    normalize: str = "none"
    norm_locations: np.ndarray | None = None
    norm_scales: np.ndarray | None = None
    # Deterministic virtual dither for identity transforms, ONLY when the
    # main pass actually applied it (fused CUDA path).
    dither_offsets: dict[int, tuple[float, float]] = field(default_factory=dict)
    # Main combiner factory (same method/params as the stack).
    make_combiner: Callable[[], object] = None  # type: ignore[assignment]
    frame_weights: np.ndarray | None = None
    # Offender-score threshold factor (DESIGN 3 step 4).
    factor: float = 3.0


def _apply_frame_norm(
    tile: np.ndarray,
    index: int,
    mode: str,
    locations: np.ndarray | None,
    scales: np.ndarray | None,
) -> np.ndarray:
    """Apply the main pass's per-frame normalization to one prepared tile."""
    if locations is None or scales is None or mode == "none":
        return tile
    arr = np.asarray(tile, dtype=np.float32)
    loc_i = locations[index]
    scl_i = scales[index]
    ref_loc = locations[0]
    ref_scl = scales[0]
    if arr.ndim == 3 and np.ndim(loc_i) == 1:
        loc_i = np.asarray(loc_i)[:, None, None]
        scl_i = np.asarray(scl_i)[:, None, None]
        ref_loc = np.asarray(ref_loc)[:, None, None]
        ref_scl = np.asarray(ref_scl)[:, None, None]
    if mode == "add":
        arr = arr + (ref_loc - loc_i)
    elif mode == "mul":
        arr = arr * (ref_scl / scl_i)
    elif mode == "addscale":
        arr = (arr - loc_i) * (ref_scl / scl_i) + ref_loc
    else:  # "mulscale"
        arr = arr * (ref_scl / scl_i)
    return arr.astype(np.float32, copy=False)


def _dithered_estimate(
    estimate: RegistrationEstimate, offset: tuple[float, float]
) -> RegistrationEstimate:
    """Fold the virtual-dither offset into the registration translation.

    The main pass's fused CUDA path applies the deterministic virtual
    dither to identity-transform frames by adding the offset to the
    sampling map; adding it to the source-map translation column
    reproduces that sampling through the per-frame path (the per-frame
    path is deliberately dither-free — fits_stack resample note).
    """
    source_map = np.asarray(estimate.source_map, dtype=np.float64).copy()
    source_map[0, 2] += offset[0]
    source_map[1, 2] += offset[1]
    return RegistrationEstimate(
        source_map=(
            (
                float(source_map[0, 0]),
                float(source_map[0, 1]),
                float(source_map[0, 2]),
            ),
            (
                float(source_map[1, 0]),
                float(source_map[1, 1]),
                float(source_map[1, 2]),
            ),
        ),
        response=estimate.response,
        method=estimate.method,
        dx=estimate.dx,
        dy=estimate.dy,
    )


def _prepare_box_tiles(
    context: RepairContext, box: tuple[int, int, int, int]
) -> np.ndarray:
    """Re-open the raw frames for one box and rebuild the aligned tiles.

    Returns a float32 cube ``(N, h, w[, 3])`` of exactly the samples the
    main pass combined for this region.
    """
    from astrostack.fits_stack import (
        _prepare_aligned_planes,
        _prepare_aligned_tile,
    )

    y0, y1, x0, x1 = box
    shape_2d = (y1 - y0, x1 - x0)
    tiles = np.empty(
        (len(context.paths), *shape_2d, 3)
        if context.channels
        else (len(context.paths), *shape_2d),
        dtype=np.float32,
    )
    for index, (path, estimate) in enumerate(
        zip(context.paths, context.estimates)
    ):
        offset = context.dither_offsets.get(index)
        effective_estimate = (
            _dithered_estimate(estimate, offset)
            if offset is not None
            else estimate
        )
        if context.cfa_split:
            tile = _prepare_aligned_planes(
                path,
                effective_estimate,
                y0,
                y1,
                x0,
                x1,
                context.image_shape,
                backend=context.backend,
                masters=context.masters,
                dark_bias_subtracted=context.dark_bias_subtracted,
                flat_mean=context.flat_mean,
                saturation_limit=context.saturation_limits.get(path),
                saturation_counts=None,
                cfa_pattern=context.patterns[index] or "GRBG",
                warm_fraction=context.warm_fraction,
                dark_scale=context.dark_scale,
                equalize_cfa=context.equalize_cfa,
                cfa_gains_for=context.cfa_gains_for,
            )
        else:
            tile = _prepare_aligned_tile(
                path,
                effective_estimate,
                y0,
                y1,
                x0,
                x1,
                context.image_shape,
                backend=context.backend,
                masters=context.masters,
                dark_bias_subtracted=context.dark_bias_subtracted,
                flat_mean=context.flat_mean,
                reject_saturated=context.reject_saturated,
                saturation_limit=context.saturation_limits.get(path),
                saturation_counts=None,
                register_grbg=context.register_grbg,
                cfa_pattern=context.patterns[index],
                warm_fraction=context.warm_fraction,
                dark_scale=context.dark_scale,
                equalize_cfa=context.equalize_cfa,
                cfa_gains_for=context.cfa_gains_for,
            )
        tile = _apply_frame_norm(
            tile,
            index,
            context.normalize,
            context.norm_locations,
            context.norm_scales,
        )
        tiles[index] = tile
    return tiles


def run_targeted_repair(
    context: RepairContext,
    *,
    confirmed_mask: np.ndarray,
    sigma_pred: np.ndarray,
    result_map: np.ndarray,
    mask_map: np.ndarray | None,
    channels_first: bool,
    pad_px: int = REPAIR_PAD_PX,
) -> dict:
    """Run the targeted repair pass; returns telemetry stats.

    ``result_map`` is the float32 work memmap holding the finished stack in
    channels-first ``(3, H, W)`` (``channels_first=True``) or ``(H, W)``
    layout; repairs are written back in place.  ``mask_map`` (the per-frame
    uint8 rejection sidecar, when generated) gains the offender frames'
    bits so a downstream drizzle pass inherits every repair
    (RISK_AUDIT S3-8: repair runs BEFORE the sidecar FITS is written).

    Raises :class:`StackError` when a box's re-combination fails — the
    stack itself is untouched (write-back happens per box after the
    re-combination succeeded).
    """
    started = time.perf_counter()
    mask = np.asarray(confirmed_mask, dtype=bool)
    if not mask.any():
        return {
            "n_boxes": 0,
            "n_pixels": 0,
            "n_offender_frames": 0,
            "offender_indices": [],
            "estimator": "",
            "io_bytes": 0,
            "wall_s": 0.0,
        }

    boxes = boxes_from_mask(mask, pad=pad_px, dilate=REPAIR_DILATE_PX)
    repaired_pixels = 0
    offender_set: set[int] = set()
    io_bytes = 0
    estimator_name = ""
    raw_bpp = RAW_BYTES_PER_SAMPLE * (3 if context.channels else 1)
    for box in boxes:
        y0, y1, x0, x1 = box
        box_mask = mask[y0:y1, x0:x1]
        tiles = _prepare_box_tiles(context, box)
        io_bytes += tiles.shape[0] * tiles.shape[1] * tiles.shape[2] * raw_bpp
        offenders, _scores = identify_offenders(
            tiles,
            box_mask,
            sigma_pred[y0:y1, x0:x1],
            factor=context.factor,
        )
        if offenders.size:
            # Offender samples are excluded by NaN-seeding (RISK_AUDIT
            # S3-6): the main combiner's finite-only accumulation then
            # treats them as missing, exactly like any other invalid
            # sample.  Only the trail-CORE mask pixels are seeded (the
            # dilated+pad box mask is mostly clean sky, and seeding the
            # whole box would discard the offender's clean samples there);
            # the core is the full mask when it is a near-total subset.
            core = offender_core_mask(tiles, box_mask, sigma_pred[y0:y1, x0:x1])
            for frame_index in offenders:
                frame = tiles[frame_index]
                frame[core] = np.nan
                offender_set.add(int(frame_index))
        combiner = context.make_combiner()
        estimator_name = combiner.__class__.__name__

        def source():
            return iter(tiles)

        combined = np.asarray(
            combiner.run(
                source,
                shape=tiles.shape[1:],
                frame_count=tiles.shape[0],
            ),
            dtype=np.float32,
        )
        # Write back ONLY mask pixels, all channels (DESIGN 3 step 5).
        if channels_first:
            combined_cf = np.moveaxis(combined, -1, 0)
            for channel in range(result_map.shape[0]):
                plane = result_map[channel, y0:y1, x0:x1]
                plane[box_mask] = combined_cf[channel][box_mask]
        else:
            plane = result_map[y0:y1, x0:x1]
            plane[box_mask] = combined[box_mask]
        repaired_pixels += int(np.count_nonzero(box_mask))
        result_map.flush()
        if mask_map is not None and offenders.size:
            # Design 3 step 6: drizzle inherits every repair through the
            # rejection sidecar (it NaNs flagged samples before the kernel).
            for frame_index in offenders:
                sub = mask_map[frame_index, y0:y1, x0:x1]
                sub[box_mask] = 1
    if mask_map is not None:
        mask_map.flush()
    return {
        "n_boxes": len(boxes),
        "n_pixels": repaired_pixels,
        "n_offender_frames": len(offender_set),
        "offender_indices": sorted(offender_set),
        "estimator": estimator_name,
        "io_bytes": io_bytes,
        "wall_s": round(time.perf_counter() - started, 3),
    }
