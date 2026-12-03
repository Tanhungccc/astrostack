"""Out-of-core FITS mean stacking."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import threading
import time
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np
from astropy.io import fits

from dataclasses import dataclass

from astrostack.atomic_memmap import AtomicMemmap
from astrostack.backends import (
    HOT_BACKEND as _HOTBK, BackendError, CpuBackend, CudaBackend, create_backend,
)

try:  # Older backend modules may predate the dedicated CUDA OOM class.
    from astrostack.backends import CudaOutOfMemoryError
except ImportError:
    class CudaOutOfMemoryError(BackendError):
        """Placeholder matching astrostack.backends.CudaOutOfMemoryError."""
from astrostack.cfa import (
    RegistrationEstimate,
    prefer_star_shift,
    convert_pattern_to_grbg,
    debayer_grbg_bilinear,
    estimate_similarity,
    estimate_translation,
    estimate_translation_hierarchical,
    grbg_green_superpixels,
)
from astrostack.errors import StackError
from astrostack.fits_io import (
    detect_cfa_pattern,
    inspect_inputs,
    integer_saturation_limit,
    read_rgb_channel,
    read_rgb_tile,
    read_tile as _read_tile,
    read_tile_strided,
)
from astrostack.guards import outlier_safe_weights, precheck_stack_method
from astrostack.raw_frame_pool import RawFramePool
from astrostack.pipeline import (
    TileOperation,
    TilePipeline,
    TileRegion,
    TileStacker,
)
from astrostack.sentinel import (
    DEFAULT_CAP_PERCENT,
    DEFAULT_DETREND_BOX,
    DEFAULT_Z_TRIG,
    SentinelBandAccumulator,
    analyze_sentinel,
    build_protected_mask,
    build_sentinel_groups,
    finalize_z,
    grouping_seed,
    sentinel_sidecar_path,
    write_sentinel_fits,
)
from astrostack.color_calib import color_calibrate
from astrostack.gpu.warp_kernels import WARP_CONTRACT

#: combine -> the code written into ``STACKMTH``.  Module level because
#: ``pilot.run`` reads the master header back and must compare against THE SAME
#: table the writer used (card 51 M2: an audit that re-implements the mapping is
#: an audit that can drift).  Order and values are the historical inline dict.
COMBINE_HEADER_CODES = {
    "mean": "MEAN",
    "median": "MEDIAN",
    "sigma-clip": "SIGMA-CLIP",
    "winsorized-sigma": "WINSOR",
    "weighted": "WEIGHTED",
    "weighted_sigma_clip": "WEIGHTED-SIGMA-CLIP",
    "opt_wmean": "OPT-WMEAN",
    "linear-fit": "LINFIT",
    "mad": "MAD",
    "median-sigma": "MEDSIGMA",
    "percentile": "PCTCLIP",
    "gesd": "GESD",
    "min": "MIN",
    "max": "MAX",
    "sum": "SUM",
}
from astrostack.stacking.drizzle import DrizzleResampler, _fill_empty_weight
from astrostack.stacking.linear_fit_rejection import linear_fit_rejection_stack


def _read_image(path: Path, shape: tuple[int, int]) -> np.ndarray:
    return _read_tile(path, 0, shape[0])


# Bounded LRU for tile reads that repeat across output tiles (registered
# runs overlap source regions; the batched CUDA path asks for the same
# region repeatedly).  Keyed by exact (path, region); capped by bytes.
_READ_TILE_CACHE: dict = {}
_READ_TILE_CACHE_LOCK = threading.Lock()
_READ_TILE_CACHE_MAX_BYTES = 1024 * 1024 * 1024


def _cached_read_tile(path, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """Read a tile through the LRU, keyed by file identity too.

    The cache used to key on ``(path, region)`` only, so a frame
    rewritten on disk during a long-lived process kept returning the
    OLD pixels.  ``st_mtime_ns`` + ``st_size`` make the key change with
    the file; ``stack_fits`` also clears the cache at the start of each
    run.  Returned arrays are read-only by contract — callers that need
    in-place edits must copy (e.g. ``_apply_cfa_gains``).
    """
    stat = os.stat(path)
    key = (
        str(path), y0, y1, x0, x1,
        stat.st_mtime_ns, stat.st_size,
    )
    with _READ_TILE_CACHE_LOCK:
        hit = _READ_TILE_CACHE.get(key)
        if hit is not None:
            return hit
    arr = _read_tile(path, y0, y1, x0, x1)
    with _READ_TILE_CACHE_LOCK:
        _READ_TILE_CACHE[key] = arr
        total = sum(a.nbytes for a in _READ_TILE_CACHE.values())
        while total > _READ_TILE_CACHE_MAX_BYTES and len(_READ_TILE_CACHE) > 1:
            oldest = next(iter(_READ_TILE_CACHE))
            total -= _READ_TILE_CACHE.pop(oldest).nbytes
    return arr


def _normalize_aligned_tiles(tiles, mode: str):
    """Per-frame (per-tile) normalization helper (Siril -norm).

    Applies an additive offset and/or multiplicative scale so each frame's
    tile matches the reference frame's median/scale.  ``mode`` is one of
    ``add``, ``mul``, ``addscale``, ``mulscale``.

    NOTE: this helper computes statistics *per tile*, which can produce
    grid-seam artifacts when the sky gradient / light pollution varies
    across the field (see `_estimate_frame_normalization` for the global,
    full-image IKSS-style alternative used by the stacking pipeline).
    """
    tiles = list(tiles)
    if mode == "none" or len(tiles) < 2:
        yield from tiles
        return
    ref = np.asarray(tiles[0], dtype=np.float32)
    axes = (0, 1) if ref.ndim == 3 else None
    ref_med = np.nanmedian(ref, axis=axes)
    ref_std = np.nanstd(ref, axis=axes)
    ref_std = np.where(ref_std == 0, 1.0, ref_std)
    for tile in tiles:
        arr = np.asarray(tile, dtype=np.float32).copy()
        tile_med = np.nanmedian(arr, axis=axes)
        tile_std = np.nanstd(arr, axis=axes)
        tile_std = np.where(tile_std == 0, 1.0, tile_std)
        if mode in ("add", "addscale"):
            arr = arr + (ref_med - tile_med)
        if mode in ("mul", "mulscale", "addscale", "mulscale"):
            arr = arr * (ref_std / tile_std)
        yield arr


def _estimate_frame_normalization(
    paths: Sequence[Path],
    shape: tuple[int, int],
    workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Full-image per-frame location/scale (IKSS-style robust stats).

    Replaces per-tile statistics (see `_normalize_aligned_tiles`) with
    global, per-frame estimates over a 1/4 downsampled read of the entire
    frame — fast enough for 825-frame sets while capturing sky-gradient and
    transparency offsets that tile-local stats cannot see. Location =
    median; scale = 1.4826*MAD (robust, mirrors Siril's IKSS scale
    estimator).  The reference is the first frame in ``paths`` order.

    Returns ``(locations, scales)`` arrays of shape ``(N,)`` (mono) or
    ``(N, C)`` (RGB) aligned to ``paths``; ``None`` when any reference
    statistic is not computable (all frames degenerate).
    """
    def _frame_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
        try:
            # 1/4-downsampled read straight from FITS section indexing:
            # the sample is identical to slicing the full frame, but only
            # 1/16 of the pixels are transferred.
            data = read_tile_strided(
                path, step=4, y_end=shape[0], x_end=shape[1]
            )
        except Exception:
            return np.array([np.nan]), np.array([np.nan])
        if data.ndim == 3:
            flat = data.reshape(data.shape[0], -1)
        else:
            flat = data.reshape(1, -1)
        loc, scl = [], []
        for channel in flat:
            finite = channel[np.isfinite(channel)]
            if finite.size < 16:
                loc.append(np.nan)
                scl.append(np.nan)
                continue
            med = float(np.median(finite))
            mad = float(np.median(np.abs(finite - med)))
            loc.append(med)
            scl.append(1.4826 * mad if mad > 0 else float(np.std(finite)))
        return np.asarray(loc), np.asarray(scl)

    workers = workers or _cpu_worker_count()
    if len(paths) <= workers:
        stats = [_frame_stats(p) for p in paths]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, _OPEN_FITS_LIMIT.capacity)) as pool:
            stats = list(pool.map(_frame_stats, paths))
    locations = np.stack([s[0] for s in stats])
    scales = np.stack([s[1] for s in stats])
    if locations.ndim == 2 and locations.shape[1] == 1:
        # mono frames: squeeze (N, 1) -> (N,)
        locations = locations[:, 0]
        scales = scales[:, 0]
    if not np.isfinite(locations[0]).all() or not np.isfinite(scales[0]).all():
        return None
    return locations, scales


def _estimate_dark_optim_scales(
    paths: Sequence[Path],
    dark_path: Path,
    shape: tuple[int, int],
    *,
    bias_path: Path | None = None,
    params: "DarkOptimParams | None" = None,
    workers: int | None = None,
) -> tuple[list[float], int]:
    """Per-frame noise-minimizing dark scale k0 (card 38 §4 pre-pass).

    One 1/4-downsampled full-frame read per light frame plus one of the
    dark master (and of the bias master when present), then the pure
    golden-section core from :mod:`astrostack.quality.dark_optimization`.
    The read pattern mirrors ``_estimate_frame_normalization`` /
    ``auto_exclusion.collect_ramp_stats`` exactly (one whole-frame
    ``_read_tile`` + stride-4 subsample); the E25 gate's read cannot be
    shared because it discards its samples after the medians, so this is
    the card's budgeted "one additional downsample read per frame".

    Siril runs ``darkOptimization`` on the bias-subtracted frame
    (preprocess.c:127-131: bias first, then the optimizer), so the bias
    master is subtracted from the downsample before the objective when one
    is supplied; without it the raw pedestal stays (a constant offset only
    rescales the objective's mean term and cannot move the minimum).

    Thread-pooled exactly like the normalize pre-pass; each frame's k0 is
    independent, so pooling cannot change any result.  Returns the k0 per
    path in input order and the total objective evaluation count; the pure
    core raises :class:`StackError` on degenerate frames (doctrine 26 §5:
    no silent path — a failed optimization aborts the run).
    """
    from astrostack.quality.dark_optimization import (
        DarkOptimParams,
        golden_section_dark_scale_traced,
    )

    params = params or DarkOptimParams()
    workers = workers or _cpu_worker_count()
    height, _width = shape
    dark_data = _read_tile(dark_path, 0, height)
    dark_ds = dark_data[:, ::4, ::4] if dark_data.ndim == 3 else dark_data[::4, ::4]
    bias_ds = None
    if bias_path is not None:
        bias_data = _read_tile(bias_path, 0, height)
        bias_ds = (
            bias_data[:, ::4, ::4] if bias_data.ndim == 3 else bias_data[::4, ::4]
        )

    def _frame_k0(path: Path) -> tuple[float, int]:
        data = _read_tile(path, 0, height)
        sub = data[:, ::4, ::4] if data.ndim == 3 else data[::4, ::4]
        if bias_ds is not None:
            sub = sub - bias_ds
        return golden_section_dark_scale_traced(sub, dark_ds, params=params)

    if len(paths) <= workers:
        results = [_frame_k0(path) for path in paths]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, _OPEN_FITS_LIMIT.capacity)) as pool:
            results = list(pool.map(_frame_k0, paths))
    return [k0 for k0, _evals in results], int(sum(evals for _k0, evals in results))


def _estimate_frame_normalization_cfa(
    paths: Sequence[Path],
    shape: tuple[int, int],
    workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Per-channel (R, G, B) IKSS stats from raw Bayer mosaics (R5 fix).

    The mono estimator pools the whole CFA mosaic into one scalar per
    frame, so a frame whose color balance drifted (Seestar AWB across the
    night: measured R−B from −113 to +612 ADU) survives every scalar mode
    — and with one-sided dither the output edge strips average a small
    frame subset whose color differs from the population (the orange band
    on the M33 987-frame master, vault Nợ R5).  This estimator restores
    one (location, scale) pair per CHANNEL by sampling each Bayer site
    class directly from the mosaic — no debayer in the stats path.

    Read budget: two strided reads per frame (rows ≡ 0 and ≡ 1 mod 8, full
    width via ``read_tile_strided(x_step=1)``), then in-memory column
    decimation into the four site classes at 1/64 each — 4/64 = 1/16 of
    the pixels retained, the SAME retained-sample budget as the mono
    estimator's step-4 read (F27 contract).  G pools both green sites
    (matches bilinear debayer, which merges G1/G2 into one channel).
    Channel order is always R, G, B (COLORORD contract), so stats are
    comparable across frames with different Bayer patterns.

    3-D (already-debayered RGB) files take the file's channel order
    directly.  A 2-D frame without a detectable Bayer pattern is a LOUD
    StackError (doctrine 26 rule 5) — per-channel stats are impossible
    there and a silent scalar fallback would reintroduce the R5 band.

    Returns ``(locations, scales)`` of shape ``(N, 3)`` aligned to
    ``paths``; ``None`` when any reference statistic is not computable
    (same contract as the mono estimator).
    """
    from astrostack.fits_io import detect_cfa_pattern
    # (row parity, col parity) -> channel letter, per Bayer pattern.
    site_map = {
        "RGGB": ("R", "G", "G", "B"),
        "GRBG": ("G", "R", "B", "G"),
        "BGGR": ("B", "G", "G", "R"),
        "GBRG": ("G", "B", "R", "G"),
    }

    def _frame_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
        try:
            even_rows = read_tile_strided(
                path, step=8, y_end=shape[0], x_end=shape[1], x_step=1
            )
            odd_rows = read_tile_strided(
                path, step=8, y_start=1, y_end=shape[0], x_end=shape[1],
                x_step=1,
            )
        except Exception:
            return np.full(3, np.nan), np.full(3, np.nan)
        if even_rows.ndim == 3:
            # Already-debayered RGB file: channels are the stored planes.
            sites = [even_rows[c] for c in range(3)]
            letters = ("R", "G", "B")
        else:
            pattern = _bayer_pattern(path)
            if pattern is None:
                raise StackError(
                    "addscale-rgb/mulscale-rgb need per-channel statistics, "
                    f"but {path.name} has no detectable Bayer pattern and "
                    "is not an RGB file."
                )
            pattern = str(pattern).upper()
            if pattern not in site_map:
                raise StackError(
                    f"Unsupported Bayer pattern {pattern!r} for per-channel "
                    f"normalization ({path.name})."
                )
            letters = site_map[pattern]
            sites = [
                even_rows[:, 0::8],  # (row even, col even)
                even_rows[:, 1::8],  # (row even, col odd)
                odd_rows[:, 0::8],   # (row odd,  col even)
                odd_rows[:, 1::8],   # (row odd,  col odd)
            ]
        per_channel: dict[str, list[np.ndarray]] = {"R": [], "G": [], "B": []}
        for site, letter in zip(sites, letters):
            per_channel[letter].append(np.ravel(site))
        loc, scl = [], []
        for letter in ("R", "G", "B"):
            finite = np.concatenate(per_channel[letter]) if len(
                per_channel[letter]
            ) > 1 else per_channel[letter][0]
            finite = finite[np.isfinite(finite)]
            if finite.size < 16:
                loc.append(np.nan)
                scl.append(np.nan)
                continue
            med = float(np.median(finite))
            mad = float(np.median(np.abs(finite.astype(np.float64) - med)))
            loc.append(med)
            scl.append(1.4826 * mad if mad > 0 else float(np.std(finite)))
        return np.asarray(loc), np.asarray(scl)

    workers = workers or _cpu_worker_count()
    if len(paths) <= workers:
        stats = [_frame_stats(p) for p in paths]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, _OPEN_FITS_LIMIT.capacity)) as pool:
            stats = list(pool.map(_frame_stats, paths))
    locations = np.stack([s[0] for s in stats])
    scales = np.stack([s[1] for s in stats])
    if not np.isfinite(locations[0]).all() or not np.isfinite(scales[0]).all():
        return None
    return locations, scales


def normalization_affine(locations, scales, mode: str):
    """Per-frame, per-channel (scale, offset) of the global normalisation.

    One implementation shared by the HOST combiner (``_apply_frame_normalization``)
    and the DEVICE band (card 164 fold) so the two can never drift:

    * ``add``:      x + (loc0 - loc_i)            -> (1, loc0 - loc_i)
    * ``addscale``: (x - loc_i) * (scl0/scl_i) + loc0
                    -> (scl0/scl_i, loc0 - loc_i * scl0/scl_i)
    * ``mul`` / ``mulscale``: x * (scl0/scl_i)    -> (scl0/scl_i, 0)

    Anchor rule (unchanged): frame 0 for mono, the population median over all
    frames for the ``-rgb`` variants (the first frame's colour can be an
    outlier; the median is the robust consensus colour).
    """
    rgb_mode = mode.endswith("-rgb")
    if rgb_mode:
        mode = mode[: -len("-rgb")]
    if mode not in {"add", "mul", "addscale", "mulscale"}:
        raise StackError(f"Unknown normalization mode: {mode!r}")
    locations = np.asarray(locations, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    if rgb_mode and locations.ndim == 2:
        ref_loc = np.median(locations, axis=0)
        ref_scl = np.median(scales, axis=0)
    else:
        ref_loc = locations[0]
        ref_scl = scales[0]
    ratio = ref_scl / scales
    if mode == "add":
        return np.ones_like(ratio), (ref_loc - locations) * np.ones_like(ratio)
    if mode == "addscale":
        return ratio, ref_loc - locations * ratio
    return ratio, np.zeros_like(ratio)   # mul | mulscale


def _apply_frame_normalization(
    tiles,
    locations: np.ndarray,
    scales: np.ndarray,
    mode: str,
):
    """Apply global per-frame normalization coefficients (no per-tile stats).

    ``locations``/``scales`` come from :func:`_estimate_frame_normalization`
    (shape ``(N,)`` mono or ``(N, C)`` RGB); the reference frame is index 0.
    Modes (mirror Siril's ADDITIVE / MULTIPLICATIVE / *_SCALING):
    * ``add``:      x + (loc0 - loc_i)
    * ``mul``:      x * (scl0 / scl_i)
    * ``addscale``: (x - loc_i) * (scl0 / scl_i) + loc0
    * ``mulscale``: x * (scl0 / scl_i)

    The ``-rgb`` variants (``addscale-rgb`` / ``mulscale-rgb``, R5 fix)
    run the SAME formulas with per-channel coefficients (``(N, C)``
    stats from :func:`_estimate_frame_normalization_cfa` or from
    already-RGB files) — the math below is shared verbatim, but the
    per-channel ANCHOR is the population median over all frames, not
    frame 0: with AWB drift the first frame's color can be an extreme
    outlier (M33 30s set: frame 0 R−B = +329 ADU vs population median
    +36), and a frame-0 anchor would bake that cast into the whole
    master.  The population median is the robust consensus color.
    """
    rgb_mode = mode.endswith("-rgb")
    if rgb_mode:
        mode = mode[: -len("-rgb")]
    if mode not in {"add", "mul", "addscale", "mulscale"}:
        raise StackError(f"Unknown normalization mode: {mode!r}")
    if rgb_mode and np.ndim(locations[0]):
        ref_loc = np.median(locations, axis=0)
        ref_scl = np.median(scales, axis=0)
    else:
        ref_loc = locations[0]
        ref_scl = scales[0]
    for index, tile in enumerate(tiles):
        # In-place on the freshly yielded frame tile (never shared with any
        # other consumer); avoids a full-frame copy per frame (~5.5 GB for
        # 825 frames at 3840x2160x3).
        arr = np.asarray(tile, dtype=np.float32)
        loc_i = locations[index]
        scl_i = scales[index]
        ref_loc_i, ref_scl_i = ref_loc, ref_scl
        if arr.ndim == 3 and np.ndim(loc_i) == 1:
            # Stack tiles are channels-last (h, w, 3); channels-first frames
            # (3, h, w) still broadcast correctly (S17).  Anything else is a
            # layout mismatch: fail loudly instead of a broadcast crash.
            if arr.shape[-1] == 3:
                axis = (None, None, slice(None))
            elif arr.shape[0] == 3:
                axis = (slice(None), None, None)
            else:
                raise StackError(
                    "Per-channel normalization coefficients "
                    f"{np.shape(loc_i)} do not match tile shape {arr.shape}; "
                    "expected (h, w, 3) or (3, h, w)."
                )
            loc_i = loc_i[axis]
            scl_i = scl_i[axis]
            ref_loc_i = ref_loc[axis]
            ref_scl_i = ref_scl[axis]
        if mode == "add":
            arr += (ref_loc_i - loc_i)
        elif mode == "addscale":
            arr -= loc_i
            arr *= (ref_scl_i / scl_i)
            arr += ref_loc_i
        else:  # "mul" | "mulscale"
            arr *= (ref_scl_i / scl_i)
        yield arr


def _cpu_worker_count() -> int:
    """Use about 80% of logical CPUs without oversubscribing the host."""
    return max(1, min(24, int(math.ceil((os.cpu_count() or 2) * 0.8))))


# Registration's CPU estimate path is memory-bandwidth-bound (the cosmetic
# hot-pixel median pass streams several full-mosaic arrays per frame); more
# than a handful of workers oversubscribes the memory controller and
# regresses wall time (measured on 50 real 4K frames: workers=16 was ~3x
# slower than workers=4).  The GPU batch reader is I/O-bound and keeps its
# own cap (stack_fits passes min(registration_workers, 8) for reads); this
# constant only caps the CPU per-frame estimate pool.
_REGISTRATION_CPU_MAX_WORKERS = 4


# The FD budget lives in fits_io so every reader (not just this module)
# shares one semaphore. Imported here to keep the historical name used in
# this file's helpers.
from astrostack.fits_io import OPEN_FITS_LIMIT as _OPEN_FITS_LIMIT, open_fits

# Out-of-core combination methods. "mean" keeps its historical TileStacker
# streaming behaviour; "sigma-clip" routes through _SigmaClipAutoRouteCombiner
# (card 74: one-drain buffered mirror when the tile cube fits
# SIGMA_CLIP_BUFFER_MAX_BYTES, streaming above it — bit-identical routes,
# the drain count is the only contract difference);
# "winsorized-sigma" always uses the buffered star-safe host-side combiner;
# "median", "weighted", "weighted_sigma_clip", "linear-fit" and the Siril
# rejection methods ("mad", "median-sigma", "percentile") are wired through
# the tile combiners below. weighted_sigma_clip is the tile version of the
# GUI pipeline's method: per-pixel median + MAD build the acceptance mask
# (no whole-image baseline needed), survivors combine with per-frame
# quality weights (--weight auto / --quality-from).
_STACK_COMBINE_METHODS = (
    "mean",
    "median",
    "sigma-clip",
    "winsorized-sigma",
    "weighted",
    "weighted_sigma_clip",
    "opt_wmean",
    "linear-fit",
    "mad",
    "median-sigma",
    "percentile",
    "gesd",
    "min",
    "max",
    "sum",
)
# Methods that are statistically meaningless below 3 frames; guards
# .precheck_stack_method demotes them to "median" (CLI path only).
# The Siril rejection methods are deliberately absent: their selling point
# (Siril docs) is small stacks, and Siril enforces no minimum frame count
# for them — the rejection math degrades gracefully on its own.
_THREE_FRAME_COMBINE_METHODS = frozenset(
    {"sigma-clip", "winsorized-sigma", "weighted_sigma_clip", "linear-fit"}
)
# Methods that buffer every frame of one tile in memory before combining
# (tile sizing must reserve frame_count × tile bytes).
_TILE_BUFFERING_COMBINE_METHODS = frozenset(
    {
        "winsorized-sigma",
        "median",
        "weighted_sigma_clip",
        "opt_wmean",
        "linear-fit",
        "mad",
        "median-sigma",
        "percentile",
        "gesd",
    }
)
# Siril-exact rejection methods handled by _SirilRejectionTileCombiner.
_SIRIL_REJECTION_METHODS = frozenset(
    {"mad", "median-sigma", "percentile", "gesd"}
)
# hosts.precheck_stack_method classifies by the stacking package's
# underscore-free names; map CLI dash names onto them.
_PRECHECK_METHOD_NAMES = {
    "sigma-clip": "sigma_clip",
    "winsorized-sigma": "winsorized_sigma",
    "linear-fit": "linear_fit",
    "weighted_sigma_clip": "weighted_sigma_clip",
}


def _precheck_effective_method(n_frames: int, combine: str) -> str:
    """Return the guard-adjusted combination method for *n_frames* inputs.

    Wraps ``astrostack.guards.precheck_stack_method``: sigma-family and
    linear-fit methods with fewer than 3 frames are demoted to "median".
    """
    mapped = _PRECHECK_METHOD_NAMES.get(combine, combine)
    effective = precheck_stack_method(n_frames, mapped)
    if effective != mapped:
        return "median"
    return combine


def _validate_combiner_frame(frame: np.ndarray, shape: tuple[int, ...]) -> None:
    if not isinstance(frame, np.ndarray) or frame.shape != shape:
        actual = getattr(frame, "shape", None)
        raise StackError(
            f"Stack frame tile has shape {actual}; expected {shape}."
        )
    if not np.issubdtype(frame.dtype, np.floating):
        raise StackError(
            f"Stack frame tiles must use floating-point data; received {frame.dtype}."
        )


def _assert_tile_ownership(
    tile_index: int,
    y_start: int,
    y_end: int,
    x_start: int,
    x_end: int,
    shape: tuple[int, int],
    rows_per_tile: int,
    columns_per_tile: int,
) -> None:
    """Assert a sequential tile lies exactly inside its grid cell.

    Guards against a caller producing overlapped, out-of-bounds or
    mis-sequenced tile regions (which would double-count or drop pixels
    in the disk-backed result map).  Raises :class:`StackError` on any
    violation.
    """
    image_h, image_w = shape
    n_cols = max(1, (image_w + columns_per_tile - 1) // columns_per_tile)
    expected_row = (tile_index - 1) // n_cols
    expected_col = (tile_index - 1) % n_cols
    expected = (
        min(image_h, expected_row * rows_per_tile),
        min(image_h, (expected_row + 1) * rows_per_tile),
        min(image_w, expected_col * columns_per_tile),
        min(image_w, (expected_col + 1) * columns_per_tile),
    )
    actual = (y_start, y_end, x_start, x_end)
    if actual != expected:
        raise StackError(
            f"Tile {tile_index} ownership violation: region {actual} "
            f"does not match grid cell {expected} "
            f"(grid {rows_per_tile}x{columns_per_tile}, image {shape})."
        )


class _MedianTileCombiner:
    """Exact per-tile median combination.

    Every aligned frame of the tile is buffered in memory
    (``frame_count × tile`` float32 samples, the same profile as the
    winsorized-sigma path) and handed to the backend's median operation,
    which exists on both the CPU and CUDA backends. Memory therefore
    scales with frame count as well as tile size; ``_stack_tile_shape``
    reserves headroom for it via ``robust=True``.
    """

    def __init__(self, backend: CpuBackend | CudaBackend) -> None:
        self.backend = backend

    def run(
        self,
        frame_tiles: Callable[[], Iterable[np.ndarray]],
        *,
        shape: tuple[int, ...],
        frame_count: int | None = None,
        rejection_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if frame_count is None or frame_count < 1:
            raise StackError("Median stacking requires at least one frame.")
        try:
            frames = np.empty((frame_count, *shape), dtype=np.float32)
        except MemoryError as exc:
            raise StackError(
                "Insufficient host memory for a median tile; reduce "
                "--tile-mb or choose another combination method."
            ) from exc
        received = 0
        for index, frame in enumerate(frame_tiles()):
            if index >= frame_count:
                raise StackError(
                    "Frame-tile source returned more frames than expected."
                )
            _validate_combiner_frame(frame, shape)
            frames[index] = frame
            received += 1
        if received != frame_count:
            raise StackError(
                f"Frame-tile source returned {received} frames; "
                f"expected {frame_count}."
            )
        return self.backend.median(frames)


class _WeightedTileCombiner:
    """Per-frame weighted mean accumulation.

    Keeps streaming float64 sums of ``weight × sample`` and ``weight`` per
    pixel, honouring per-pixel validity exactly like the mean path. Weights
    are scalars per frame (per-frame quality), so the accumulation runs on
    the host for both backends; calibration/debayer/registration still use
    the selected backend.
    """

    def __init__(self, frame_weights: np.ndarray) -> None:
        self.frame_weights = np.asarray(frame_weights, dtype=np.float64)

    def run(
        self,
        frame_tiles: Callable[[], Iterable[np.ndarray]],
        *,
        shape: tuple[int, ...],
        frame_count: int | None = None,
        rejection_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if frame_count is None or frame_count < 1:
            raise StackError("Weighted stacking requires at least one frame.")
        if self.frame_weights.shape != (frame_count,):
            raise StackError(
                f"Weighted stacking needs {frame_count} per-frame weights; "
                f"got {self.frame_weights.size}."
            )
        total = np.zeros(shape, dtype=np.float64)
        weight_sum = np.zeros(shape, dtype=np.float64)
        received = 0
        for index, frame in enumerate(frame_tiles()):
            if index >= frame_count:
                raise StackError(
                    "Frame-tile source returned more frames than expected."
                )
            _validate_combiner_frame(frame, shape)
            weight = np.float64(self.frame_weights[index])
            valid = np.isfinite(frame)
            values = frame.astype(np.float64, copy=False) * weight
            np.add(total, values, out=total, where=valid)
            np.add(weight_sum, weight, out=weight_sum, where=valid)
            received += 1
        if received != frame_count:
            raise StackError(
                f"Frame-tile source returned {received} frames; "
                f"expected {frame_count}."
            )
        result = np.full(shape, np.nan, dtype=np.float64)
        np.divide(total, weight_sum, out=result, where=weight_sum > 0)
        return result.astype(np.float32)


def _linear_fit_rejection_with_mask(
    frames: np.ndarray, sigma: float = 3.0, iterations: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Linear-fit rejection mirroring ``linear_fit_rejection_stack``.

    Returns ``(combined, mask)`` where ``mask`` (bool (N, H, W[, C])) marks
    the finite samples that the iterative fit rejected (the complement of
    the final inlier set). The combined image uses the exact arithmetic of
    ``linear_fit_rejection_stack``; the mask is produced in the same pass,
    never by recomputing the rejection afterwards.
    """
    frames = np.asarray(frames)
    squeeze = frames.ndim == 3
    if squeeze:
        frames = frames[:, :, :, None]
    if frames.dtype != np.float32:
        frames = frames.astype(np.float32)
    n = frames.shape[0]
    y = frames.reshape(n, -1, frames.shape[-1])
    p, c = y.shape[1], y.shape[2]

    x = np.arange(n, dtype=np.float32)
    inl = np.isfinite(y)

    x_c = x - x.mean()

    for _ in range(iterations):
        cnt = inl.sum(axis=0)  # (P, C)
        ok = cnt >= 2
        cnt_safe = np.maximum(cnt, 1)
        ym = np.where(inl, y, 0.0).sum(axis=0) / cnt_safe
        xim = np.where(inl, x[:, None, None], 0.0).sum(axis=0) / cnt_safe
        xc3 = x_c[:, None, None]
        sxy = ((xc3 * (y - ym[None])) * inl).sum(axis=0)
        sxx = (inl * (xc3 * xc3)).sum(axis=0)
        slope = np.where(ok, sxy / np.maximum(sxx, 1e-12), 0.0)
        intercept = ym - slope * xim
        model = slope[None] * x[:, None, None] + intercept[None]  # (N,P,C)
        resid = np.where(inl, y - model, np.inf)
        sd = np.sqrt(
            np.where(inl, resid * resid, 0.0).sum(axis=0) / cnt_safe
        ) + 1e-12
        new_inl = inl & (np.abs(resid) < sigma * sd)
        if np.array_equal(new_inl, inl):
            break
        inl = new_inl

    cnt = inl.sum(axis=0)
    with np.errstate(invalid="ignore"):
        out = np.where(cnt > 0,
                       np.where(inl, y, 0.0).sum(axis=0) / np.maximum(cnt, 1),
                       np.nan)
    out = out.reshape(frames.shape[1], frames.shape[2], frames.shape[3])
    if squeeze:
        out = out[..., 0]
    mask = ~inl & np.isfinite(y)
    mask = mask.reshape(n, frames.shape[1], frames.shape[2], frames.shape[3])
    if squeeze:
        mask = mask[..., 0]
    return out.astype(np.float32), mask


class _LinearFitTileCombiner:
    """Siril-style linear-fit rejection, exact per tile.

    ``linear_fit_rejection_stack`` fits a line across the frame index for
    every pixel independently — no whole-image statistic is involved — so
    running it on the buffered tile cube is mathematically identical to the
    in-memory method. Memory profile matches the median combiner plus the
    rejection temporaries.
    """

    def __init__(self, *, sigma: float, iterations: int) -> None:
        self.sigma = float(sigma)
        self.iterations = int(iterations)

    def run(
        self,
        frame_tiles: Callable[[], Iterable[np.ndarray]],
        *,
        shape: tuple[int, ...],
        frame_count: int | None = None,
        rejection_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if frame_count is None or frame_count < 3:
            raise StackError(
                "Linear-fit rejection requires at least 3 frames."
            )
        try:
            frames = np.empty((frame_count, *shape), dtype=np.float32)
        except MemoryError as exc:
            raise StackError(
                "Insufficient host memory for a linear-fit tile; reduce "
                "--tile-mb or choose another combination method."
            ) from exc
        received = 0
        for index, frame in enumerate(frame_tiles()):
            if index >= frame_count:
                raise StackError(
                    "Frame-tile source returned more frames than expected."
                )
            _validate_combiner_frame(frame, shape)
            frames[index] = frame
            received += 1
        if received != frame_count:
            raise StackError(
                f"Frame-tile source returned {received} frames; "
                f"expected {frame_count}."
            )
        if rejection_mask is not None:
            combined, mask = _linear_fit_rejection_with_mask(
                frames, sigma=self.sigma, iterations=self.iterations
            )
            rejection_mask[...] = mask
            return combined
        return linear_fit_rejection_stack(
            frames, sigma=self.sigma, iterations=self.iterations
        )


def _nan_column_median(values: np.ndarray) -> np.ndarray:
    """Median along axis 0 ignoring NaN; all-NaN columns yield NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=0)


def _siril_nan_sample_sd(values: np.ndarray) -> np.ndarray:
    """Per-column sample standard deviation (N-1 divisor) over finite samples.

    Transcribed from Siril ``siril_stats_float_sd``
    (siril-master/src/algos/statistics.h:84-107): arithmetic mean, squared
    deviations accumulated in double, ``sqrt(vsum / (N - 1))``. No epsilon
    floor; columns with fewer than two finite samples yield NaN (the C code
    would divide by zero — unreachable there because single-sample stacks
    return early).
    """
    finite = np.isfinite(values)
    count = finite.sum(axis=0).astype(np.float64)
    total = np.sum(values, axis=0, dtype=np.float64, where=finite)
    mean = total / np.maximum(count, 1.0)
    deviation = np.where(finite, values - mean.astype(np.float32), np.float32(0))
    vsum = np.sum(deviation * deviation, axis=0, dtype=np.float64)
    sd = np.sqrt(vsum / np.maximum(count - 1.0, 1.0))
    return np.where(count >= 2, sd, np.nan)


def _siril_mad_sigma_rejection(
    values: np.ndarray,
    sigma_low: float,
    sigma_high: float,
    out_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Siril MAD or sigma clipping on a (N, P) sample cube; NaN = excluded.

    ``out_mask``, when given (bool (N, P)), is filled with the per-sample
    rejection decisions (True = rejected in some pass) without recomputing
    any statistic — the mask is the cumulative ``reject`` set.

    Faithful transcription of the ``SIGMA``/``MAD`` branch of
    ``apply_rejection_float`` (siril-master/src/stacking/rejection_float.c:192-227)
    with the shared pre-checks at :165-175 and the survivor mean of
    siril-master/src/stacking/median_and_mean.c:1046-1104.

    Per pixel, iteratively (Siril's exact order, including the quirk that
    from the second pass on the scale is computed around the *previous*
    pass's median before the median is refreshed):

    * median m of the finite samples (rejection_float.c:169),
    * scale = raw MAD = median(|x - m|) for MAD (rejection_float.c:199 with
      siril_stats_float_mad, statistics_float.c:78-100 — Siril applies NO
      1.4826 factor in the stacking rejection path; MAD_NORM
      (core/siril.h:121) is only used in other modules) or the sample
      standard deviation for sigma,
    * reject sample x when ``m - x > scale * sigma_low`` or
      ``x - m > scale * sigma_high`` (rejection_float.c:50-61; asymmetric
      k low/high is supported),
    * a sample may only be rejected while ``N - r > 4`` where N is the
      per-pixel sample count at the start of the pass and r the cumulative
      rejection count (rejection_float.c:206) — evaluated sample by sample
      in frame order, so each pass gets a rejection budget of
      ``N - 4 - r``; with N <= 4 and r = 0 nothing is ever rejected,
    * the loop stops when a pass rejects nothing or N <= 3
      (rejection_float.c:226).

    Siril short-circuits a pixel whose median is exactly 0 to the median
    (rejection_float.c:170-171 returning 0 kept samples, and
    median_and_mean.c:1047-1048 falling back to the median of the original
    stack); the same fallback covers the (reachable) case where every
    sample is rejected.

    Returns (combined float32 (P,), kept count int64 (P,)).
    """
    median = _nan_column_median(values)
    zero_median = median == 0.0
    alive = np.isfinite(values)
    alive_count = alive.sum(axis=0).astype(np.int64)
    rejected_total = np.zeros(values.shape[1], dtype=np.int64)
    first_pass = True
    while True:
        work = np.where(alive, values, np.nan)
        scale = _nan_column_median(np.abs(work - median))
        if not first_pass:
            median = _nan_column_median(work)
        first_pass = False
        # Per-pass rejection budget: a sample is rejected only while
        # N - r > 4, tested sequentially in frame order (rejection_float.c:206).
        budget = np.maximum(alive_count - 4 - rejected_total, 0)
        low = (median - values) > scale * np.float32(sigma_low)
        high = (values - median) > scale * np.float32(sigma_high)
        failing = alive & (low | high)
        # Reject the first `budget` failing samples per column in frame order.
        failing_rank = np.cumsum(failing, axis=0)
        reject = failing & (failing_rank <= budget) & ~zero_median
        if out_mask is not None:
            out_mask |= reject
        rejected_this_pass = reject.sum(axis=0)
        if not rejected_this_pass.any():
            break
        rejected_total += rejected_this_pass
        alive &= ~reject
        alive_count -= rejected_this_pass
        # Siril loop condition: while (changed && N > 3), per pixel.
        if not ((rejected_this_pass > 0) & (alive_count > 3)).any():
            break
    original_median = _nan_column_median(values)
    kept = alive_count
    combined = np.divide(
        np.sum(values, axis=0, dtype=np.float64, where=alive),
        kept,
        out=original_median.astype(np.float64),
        # Siril: zero-median pixels return 0 kept samples and the caller
        # substitutes the median of the original samples
        # (rejection_float.c:170-171 + median_and_mean.c:1047-1048).
        where=(kept > 0) & ~zero_median,
    )
    return combined.astype(np.float32), kept


def _siril_median_sigma_rejection(
    values: np.ndarray,
    sigma_low: float,
    sigma_high: float,
    out_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Siril median sigma clipping on a (N, P) sample cube; NaN = excluded.

    ``out_mask``, when given (bool (N, P)), records the samples whose
    value was replaced by the running median (the outlier flag).

    Faithful transcription of the ``SIGMEDIAN`` branch
    (siril-master/src/stacking/rejection_float.c:228-240): rejected samples
    are *replaced* by the current per-pixel median (never removed) and the
    pass repeats until no sample fails
    ``median - x > sd * sigma_low`` or ``x - median > sd * sigma_high``
    (rejection_float.c:50-61) where ``sd`` is the sample standard deviation
    (statistics.h:84-107). The survivor mean is taken over all samples,
    replacement included (the SIGMEDIAN branch never shrinks N, so the
    caller averages all of it: median_and_mean.c:1046, 1090-1104).

    Unlike SIGMA/MAD there is no minimum-kept guard and no exact-zero-median
    short-circuit (SIGMEDIAN is absent from the pre-check switch at
    rejection_float.c:165-175). A safety cap of 1000 passes bounds the
    theoretically possible (but practically unreachable for k >= 1)
    ping-pong of a replaced sample being re-rejected after the median
    shifts; the cap mirrors the WITMAX=1000 convention of the winsorized
    path and cannot change results for any sane threshold.

    Returns (combined float32 (P,), kept count int64 (P,)).
    """
    finite = np.isfinite(values)
    work = values.copy()
    for _ in range(1000):
        count = finite.sum(axis=0)
        sd = _siril_nan_sample_sd(work)
        median = _nan_column_median(work)
        low = (median - work) > sd * np.float32(sigma_low)
        high = (work - median) > sd * np.float32(sigma_high)
        replace = finite & (low | high) & (count >= 2)
        if out_mask is not None:
            out_mask |= replace
        if not replace.any():
            break
        work[replace] = np.broadcast_to(median, work.shape)[replace]
    kept = finite.sum(axis=0)
    combined = np.divide(
        np.sum(work, axis=0, dtype=np.float64, where=finite),
        kept,
        out=np.full(values.shape[1], np.nan, dtype=np.float64),
        where=kept > 0,
    )
    return combined.astype(np.float32), kept


def _siril_percentile_rejection(
    values: np.ndarray,
    plow: float,
    phigh: float,
    out_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Siril percentile clipping on a (N, P) sample cube; NaN = excluded.

    ``out_mask``, when given (bool (N, P)), records the rejected finite
    samples (the complement of ``surviving`` over finite samples).

    Faithful transcription of ``percentile_clipping``
    (siril-master/src/stacking/rejection_float.c:32-45) driven by the
    single-pass ``PERCENTILE`` branch (:178-191): with m the per-pixel
    median, reject x when ``m - x > m * plow`` (too far below) or
    ``x - m > m * phigh`` (too far above). The thresholds are FRACTIONS of
    the median, not sigma multiples (Siril validates them into [0, 1] with
    defaults 0.2/0.1 — src/core/command.c, process_stackall). One pass, no
    iteration, no minimum-kept budget.

    The exact-zero-median short-circuit (rejection_float.c:170-171) and the
    kept == 0 fallback to the median of the original samples
    (median_and_mean.c:1047-1048) apply here too.

    Returns (combined float32 (P,), kept count int64 (P,)).
    """
    median = _nan_column_median(values)
    finite = np.isfinite(values)
    failing = (
        ((median - values) > median * np.float32(plow))
        | ((values - median) > median * np.float32(phigh))
    )
    if out_mask is not None:
        out_mask |= finite & failing
    surviving = finite & ~failing
    kept = surviving.sum(axis=0)
    combined = np.divide(
        np.sum(values, axis=0, dtype=np.float64, where=surviving),
        kept,
        out=median.astype(np.float64),
        # Siril: zero-median pixels return 0 kept samples and the caller
        # substitutes the median of the original samples
        # (rejection_float.c:170-171 + median_and_mean.c:1047-1048).
        where=(kept > 0) & (median != 0.0),
    )
    return combined.astype(np.float32), kept


def _siril_gesd_critical_value(size: int, alpha: float) -> float:
    """Siril GESDT critical value, lambda_j (median_and_mean.c:1437-1446).

    ``lambda_j = (size - 1) * t / (sqrt(size) * sqrt(size - 2 + t^2))``
    with ``t = t_inv(1 - alpha / (2 * size), size - 2)`` — the inverse
    Student-t CDF at ``p = 1 - alpha/(2*size)`` with ``size - 2`` degrees
    of freedom (GSL ``gsl_cdf_tdist_Pinv``), mirrored by SciPy's
    ``scipy.stats.t.ppf``.
    """
    from scipy.stats import t as _tdist

    t_dist = float(_tdist.ppf(1.0 - alpha / (2.0 * size), size - 2))
    numerator = (size - 1) * t_dist
    denominator = math.sqrt(size) * math.sqrt(size - 2 + t_dist * t_dist)
    return numerator / denominator


def _siril_gesd_rejection(
    values: np.ndarray,
    sigma_low: float,
    sigma_high: float,
    out_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Siril GESDT (generalized extreme Studentized deviate) rejection.

    ``out_mask``, when given (bool (N, P)), records the confirmed outlier
    samples (the ``rejected`` set per column, mapped back to original
    sample indices).

    Faithful transcription of the ``GESDT`` branch of
    ``apply_rejection_float`` (siril-master/src/stacking/rejection_float.c:
    319-352) with the shared zero-sample removal (:135-154), the
    ``grubbs_stat`` deviation test (:81-99), ``find_ESD_candidates``
    (:102-120), ``check_G_values`` (median_and_mean.c:686) and
    ``confirm_outliers`` (median_and_mean.c:690-710):

    * NaN samples play the role of Siril's zero samples — they are
      removed/compacted first (``removed`` count), and per-pixel counts
      drive every later statistic.
    * ``max_outliers = floor(frame_count * sigma_low)``; if
      ``removed >= max_outliers`` nothing else is evaluated.
    * Per iteration the most extreme remaining sample (max deviation from
      the current mean in units of the sample standard deviation) is
      compared against ``lambda`` at ``(frame_count, alpha=sigma_high)``;
      candidates are only *recorded* while ``Gstat > lambda``.
    * ``confirm_outliers``: if candidate ``i`` passes, *all* candidates
      ``j <= i`` are rejected (cold = below the median, hot = above).

    Returns (combined float32 (P,), kept count int64 (P,)).
    """
    n_frames, n_pixels = values.shape
    combined = np.empty(n_pixels, dtype=np.float32)
    kept_counts = np.empty(n_pixels, dtype=np.int64)
    for col in range(n_pixels):
        sample = values[:, col]
        finite = np.isfinite(sample)
        finite_indices = np.flatnonzero(finite)
        kept_vals = sample[finite]
        kept_vals = kept_vals[kept_vals != 0.0]
        kept_indices = finite_indices[np.flatnonzero(sample[finite] != 0.0)]
        kept = kept_vals.size
        removed = n_frames - kept
        if kept == 0:
            combined[col] = np.nan
            kept_counts[col] = 0
            continue
        max_outliers_base = int(math.floor(n_frames * sigma_low))
        if removed >= max_outliers_base:
            combined[col] = float(np.mean(kept_vals))
            kept_counts[col] = kept
            continue
        max_outliers = max_outliers_base - removed

        sorted_vals = np.sort(kept_vals)
        perm = np.argsort(kept_vals)
        size = kept
        cold = 0
        passed: list[int] = []
        for _it in range(max_outliers):
            if size <= 3:
                break
            active = sorted_vals[cold : cold + size]
            avg = float(np.mean(active))
            sd = float(np.std(active, ddof=1))
            if not (sd > 0.0):
                # Identical values: no meaningful outlier (div-by-zero in
                # Siril's Gstat); stop before any spurious rejection.
                break
            dev_low = avg - float(active[0])
            dev_high = float(active[-1]) - avg
            if dev_high > dev_low:
                local_idx = size - 1
            else:
                local_idx = 0
            gstat = max(dev_low, dev_high) / sd
            critical = _siril_gesd_critical_value(
                n_frames - removed - len(passed), sigma_high
            )
            if not (gstat > critical):
                break
            passed.append(int(perm[cold + local_idx]))
            if local_idx == 0:
                cold += 1
            size -= 1

        rejected = np.zeros(kept, dtype=bool)
        if passed:
            rejected[passed] = True
        if out_mask is not None and rejected.any():
            out_mask[col, kept_indices[rejected]] = True
        survivors = kept_vals[~rejected]
        if survivors.size:
            combined[col] = float(np.mean(survivors))
            kept_counts[col] = int(survivors.size)
        else:
            # Every kept sample rejected (only reachable for pathological
            # data): fall back to the median of the original samples,
            # matching Siril's kept==0 caller fallback.
            combined[col] = float(np.median(kept_vals))
            kept_counts[col] = 0
    return combined, kept_counts


class _SirilRejectionTileCombiner:
    """Siril-exact per-tile rejection stacking (MAD / median-sigma / percentile / GESD).

    Buffers every aligned frame of the tile in memory exactly like
    :class:`_MedianTileCombiner` (``frame_count × tile`` float32 samples)
    and runs Siril's per-pixel rejection (siril-master/src/stacking/
    rejection_float.c) vectorized over the tile's pixels on the host for
    both backends — the math needs no GPU operation, like the weighted
    combiner. Memory profile matches the median combiner plus the
    rejection temporaries; ``_stack_tile_shape`` reserves headroom via
    ``robust=True``.

    Degenerate stacks (Siril enforces no minimum frame count for these
    methods): N == 1 returns the frame itself; with N <= 4 the MAD/sigma
    rejection budget (``N - r > 4``) blocks every rejection, so the result
    is the plain mean; MAD/sigma percentile and median-sigma handle any
    N >= 2 through their formulas. Non-finite samples play the role of
    Siril's zero samples (rejection_float.c:135-154 removes zero-valued
    samples before rejecting): they are excluded from every statistic and
    a pixel with no finite samples stacks to NaN.
    """

    def __init__(self, *, method: str, sigma_low: float, sigma_high: float) -> None:
        if method not in _SIRIL_REJECTION_METHODS:
            raise StackError(f"Unsupported Siril rejection method: {method!r}.")
        self.method = method
        if method == "percentile":
            # Siril validates the percentile fractions into [0, 1] and errors
            # outside that range ("Extra parameters of percentile rejection
            # algorithm must be between 0 and 1, default is 0.2 and 0.1",
            # siril-master/src/core/command.c:11963) — they are fractions of
            # the per-pixel median, not sigma multiples, so the sigma-clip
            # CLI defaults (3.0) are invalid here by design.
            for name, value in (("low", sigma_low), ("high", sigma_high)):
                if not 0.0 <= float(value) <= 1.0:
                    raise StackError(
                        f"Percentile rejection {name} threshold must be a "
                        f"fraction of the median in [0, 1] (Siril defaults "
                        f"0.2 and 0.1); got {value}. Pass e.g. "
                        f"--sigma-low 0.2 --sigma-high 0.1 with --combine "
                        f"percentile."
                    )
        elif method == "gesd":
            # Siril GESDT interprets the two thresholds as (low) the max
            # outlier fraction of the frame count (sig[0]) and (high) the
            # p-value alpha of the Student-t critical test (sig[1]); both
            # are probabilities in (0, 1).
            for name, value in (("low", sigma_low), ("high", sigma_high)):
                if not 0.0 < float(value) < 1.0:
                    raise StackError(
                        f"GESD rejection {name} threshold must be a "
                        f"probability in (0, 1): {name} is the max outlier "
                        f"fraction (Siril default 0.1), high is the alpha "
                        f"p-value (Siril default 0.05); got {value}. Pass "
                        f"e.g. --sigma-low 0.1 --sigma-high 0.05 with "
                        f"--combine gesd."
                    )
        self.sigma_low = float(sigma_low)
        self.sigma_high = float(sigma_high)

    def run(
        self,
        frame_tiles: Callable[[], Iterable[np.ndarray]],
        *,
        shape: tuple[int, ...],
        frame_count: int | None = None,
        rejection_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if frame_count is None or frame_count < 1:
            raise StackError(
                f"{self.method} stacking requires at least one frame."
            )
        try:
            frames = np.empty((frame_count, *shape), dtype=np.float32)
        except MemoryError as exc:
            raise StackError(
                f"Insufficient host memory for a {self.method} tile; reduce "
                "--tile-mb or choose another combination method."
            ) from exc
        received = 0
        for index, frame in enumerate(frame_tiles()):
            if index >= frame_count:
                raise StackError(
                    "Frame-tile source returned more frames than expected."
                )
            _validate_combiner_frame(frame, shape)
            frames[index] = frame
            received += 1
        if received != frame_count:
            raise StackError(
                f"Frame-tile source returned {received} frames; "
                f"expected {frame_count}."
            )
        if frame_count == 1:
            # Documented degenerate case: a single frame stacks to itself.
            return frames[0].copy()
        flat = frames.reshape(frame_count, -1)
        out_mask = (
            rejection_mask.reshape(frame_count, -1)
            if rejection_mask is not None
            else None
        )
        if self.method == "mad":
            combined, _kept = _siril_mad_sigma_rejection(
                flat, self.sigma_low, self.sigma_high, out_mask=out_mask
            )
        elif self.method == "median-sigma":
            combined, _kept = _siril_median_sigma_rejection(
                flat, self.sigma_low, self.sigma_high, out_mask=out_mask
            )
        elif self.method == "percentile":
            combined, _kept = _siril_percentile_rejection(
                flat, self.sigma_low, self.sigma_high, out_mask=out_mask
            )
        else:
            combined, _kept = _siril_gesd_rejection(
                flat, self.sigma_low, self.sigma_high, out_mask=out_mask
            )
        return combined.reshape(shape)


class _WeightedSigmaClipTileCombiner:
    """Per-tile weighted sigma clipping (GUI-pipeline method, tiled).

    Buffers the tile's frame cube exactly like :class:`_MedianTileCombiner`,
    builds a per-pixel acceptance mask from robust statistics (median + MAD,
    the same estimator the in-memory pipeline uses — no whole-image baseline
    is required), then combines the surviving samples with a per-frame
    weighted mean. Crisp (high-weight) frames dominate the survivors while
    outlier samples are rejected. ``--weight auto`` / ``--quality-from``
    supply the per-frame weights; when every weight is zero (or a pixel has
    no accepted survivor) the combiner falls back to the plain survivor mean
    so the output stays finite.
    """

    def __init__(
        self,
        *,
        sigma_low: float,
        sigma_high: float,
        frame_weights: np.ndarray,
    ) -> None:
        self.sigma_low = float(sigma_low)
        self.sigma_high = float(sigma_high)
        self.frame_weights = np.asarray(frame_weights, dtype=np.float64)
        self.rejected_samples = 0
        self.total_samples = 0

    def run(
        self,
        frame_tiles: Callable[[], Iterable[np.ndarray]],
        *,
        shape: tuple[int, ...],
        frame_count: int | None = None,
        rejection_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if frame_count is None or frame_count < 3:
            raise StackError(
                "Weighted sigma clipping requires at least 3 frames."
            )
        if self.frame_weights.shape != (frame_count,):
            raise StackError(
                f"Weighted sigma clipping needs {frame_count} per-frame "
                f"weights; got {self.frame_weights.size}."
            )
        try:
            frames = np.empty((frame_count, *shape), dtype=np.float32)
        except MemoryError as exc:
            raise StackError(
                "Insufficient host memory for a weighted-sigma-clip tile; "
                "reduce --tile-mb or choose another combination method."
            ) from exc
        received = 0
        for index, frame in enumerate(frame_tiles()):
            if index >= frame_count:
                raise StackError(
                    "Frame-tile source returned more frames than expected."
                )
            _validate_combiner_frame(frame, shape)
            frames[index] = frame
            received += 1
        if received != frame_count:
            raise StackError(
                f"Frame-tile source returned {received} frames; "
                f"expected {frame_count}."
            )
        flat = frames.reshape(frame_count, -1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(flat, axis=0)
            mad = 1.4826 * np.nanmedian(np.abs(flat - median), axis=0)
        scale = np.maximum(mad, 1e-6)
        accepted = np.isfinite(flat) & (
            (flat >= median - self.sigma_low * scale)
            & (flat <= median + self.sigma_high * scale)
        )
        w = self.frame_weights[:, None]
        wsum = np.where(accepted, w, 0.0).sum(axis=0)
        vsum = np.where(accepted, flat * w, 0.0).sum(axis=0)
        kept = accepted.sum(axis=0)
        survivor_mean = np.divide(
            np.where(accepted, flat, 0.0).sum(axis=0),
            np.maximum(kept, 1),
            out=np.full(flat.shape[1], np.nan, dtype=np.float64),
            where=kept > 0,
        )
        combined = np.divide(
            vsum,
            np.maximum(wsum, 1e-12),
            out=np.full(flat.shape[1], np.nan, dtype=np.float64),
            where=wsum > 0,
        )
        combined = np.where(wsum > 0, combined, survivor_mean)
        rejected = np.isfinite(flat) & ~accepted
        if rejection_mask is not None:
            rejection_mask[...] = rejected.reshape(rejection_mask.shape)
        self.rejected_samples += int(rejected.sum())
        self.total_samples += int(flat.size)
        return combined.reshape(shape).astype(np.float32)


class _OptWMeanTileCombiner:
    """Per-pixel optimal weighted mean with winsorized outlier rejection.

    Buffers every aligned frame of the tile in memory (``frame_count ×
    tile`` float32 samples, the same profile as the median combiner) and
    per tile:

    1. per-pixel robust center/scale: median ``m`` and ``1.4826 * MAD``
       (robust sigma; the same estimator the weighted-sigma-clip path
       uses),
    2. winsorized rejection: samples beyond ``m ± kappa * scale`` are
       *replaced* by the boundary value (the kappa-th largest/smallest
       sample) — never deleted — so the sample count per pixel is
       preserved,
    3. per-pixel inverse-variance weights ``w = 1 / sigma^2`` with
       ``sigma^2 = read_noise^2 + gain * (level + bias)`` where ``level``
       is the pixel's robust winsorized median (constant across frames, so
       the weight is decoupled from the frame-to-frame noise realization —
       using single-sample ``x_i`` would correlate the weights with the
       noise and bias the mean), floored by the read-noise term or a tiny
       epsilon, then a weighted mean over the finite samples (Zackay &
       Ofek proper-coaddition weighting).

    When ``gain == 0`` and ``read_noise == 0`` the variance model carries
    no information: every weight equals 1 and the result is the plain
    winsorized mean. NaN samples are excluded from every statistic and
    never count as rejected. The recorded rejection mask marks the finite
    samples whose value the winsorization changed (never the NaNs).

    A device-kernel failure (``BackendError``/``MemoryError``/``RuntimeError``)
    degrades to exactly this host estimator, which is a *different* float
    path from the CUDA kernel: the swap prints one stderr line and records
    ``opt_wmean_cpu_fallback`` telemetry (S9, doctrine 26 §5).
    """

    def __init__(
        self,
        *,
        gain: float,
        bias: float,
        read_noise: float,
        kappa: float,
        backend=None,
        telemetry_path: Path | None = None,
    ) -> None:
        self.gain = float(gain)
        self.bias = float(bias)
        self.read_noise = float(read_noise)
        self.kappa = float(kappa)
        self.backend = backend
        self.telemetry_path = telemetry_path
        self.rejected_samples = 0
        self.total_samples = 0
        self._fallback_reported = False

    def run(
        self,
        frame_tiles: Callable[[], Iterable[np.ndarray]],
        *,
        shape: tuple[int, ...],
        frame_count: int | None = None,
        rejection_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if frame_count is None or frame_count < 1:
            raise StackError("Optimal weighted mean requires at least one frame.")
        try:
            frames = np.empty((frame_count, *shape), dtype=np.float32)
        except MemoryError as exc:
            raise StackError(
                "Insufficient host memory for an opt_wmean tile; reduce "
                "--tile-mb or choose another combination method."
            ) from exc
        received = 0
        for index, frame in enumerate(frame_tiles()):
            if index >= frame_count:
                raise StackError(
                    "Frame-tile source returned more frames than expected."
                )
            _validate_combiner_frame(frame, shape)
            frames[index] = frame
            received += 1
        if received != frame_count:
            raise StackError(
                f"Frame-tile source returned {received} frames; "
                f"expected {frame_count}."
            )
        flat = frames.reshape(frame_count, -1)
        backend = self.backend
        if backend is not None and hasattr(backend, "opt_wmean_combine"):
            try:
                combined, rej, tot = backend.opt_wmean_combine(
                    flat,
                    kappa=self.kappa,
                    gain=self.gain,
                    bias=self.bias,
                    read_noise=self.read_noise,
                    rejection_mask=rejection_mask,
                )
                self.rejected_samples += rej
                self.total_samples += tot
                return combined.reshape(shape).astype(np.float32)
            except (BackendError, MemoryError, RuntimeError) as exc:
                # The host path below is a different estimator (winsorized
                # weighted mean, different float order) from the device
                # kernel, so swapping kernels changes pixels slightly.  Loud
                # once per run: doctrine 26 §5 forbids silent GPU->CPU.
                if not self._fallback_reported:
                    self._fallback_reported = True
                    print(
                        "astrostack: opt_wmean GPU combine failed "
                        f"({type(exc).__name__}: {exc}); falling back to the "
                        "host winsorized path for this tile — pixel values "
                        "may differ slightly from the CUDA kernel.",
                        file=sys.stderr,
                        flush=True,
                    )
                    _telemetry(
                        {
                            "event": "opt_wmean_cpu_fallback",
                            "reason": f"{type(exc).__name__}: {exc}",
                        },
                        self.telemetry_path,
                    )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(flat, axis=0)
            scale = 1.4826 * np.nanmedian(np.abs(flat - median), axis=0)
        finite = np.isfinite(flat)
        lower = median - self.kappa * scale
        upper = median + self.kappa * scale
        # Winsorize: replace samples beyond +/- kappa*scale per pixel with
        # the boundary value (the kappa-th value); NaN stays NaN.
        work = np.where(finite, flat, np.nan)
        clipped = np.clip(work, lower, upper)
        rejected = finite & ((work < lower) | (work > upper))
        if rejection_mask is not None:
            rejection_mask[...] = rejected.reshape(rejection_mask.shape)
        self.rejected_samples += int(rejected.sum())
        self.total_samples += int(finite.sum())

        if self.gain == 0.0 and self.read_noise == 0.0:
            # Unknown noise model: uniform weights, plain winsorized mean.
            weights = np.ones_like(clipped)
        else:
            # Variance model evaluated on the pixel's robust winsorized
            # median (a single-sample variance estimate would correlate the
            # weights with the per-frame noise and bias the mean low).
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                level = np.nanmedian(clipped, axis=0)
            raw_var = self.read_noise**2 + self.gain * np.maximum(
                level + self.bias, 0.0
            )
            floor = max(self.read_noise**2, self.gain * 1e-6)
            var = np.maximum(raw_var, floor)
            weights = np.broadcast_to((1.0 / var)[None, :], clipped.shape)
        count = finite.sum(axis=0)
        total = np.sum(
            clipped * weights, axis=0, dtype=np.float64, where=finite
        )
        wsum = np.sum(weights, axis=0, dtype=np.float64, where=finite)
        combined = np.divide(
            total,
            wsum,
            out=np.full(flat.shape[1], np.nan, dtype=np.float64),
            where=count > 0,
        )
        return combined.reshape(shape).astype(np.float32)


# Card 128: the sigma-clip device->CPU fallback is NAMED and loud
# (doctrine #5, S25 recipe — the 2026-11-23 user directive on fallbacks).
_SIGMA_FALLBACK_NOTICES: dict = {}


def _sigma_fallback_notice(exc: BaseException) -> None:
    key = f"{type(exc).__name__}: {exc}"
    _SIGMA_FALLBACK_NOTICES[key] = _SIGMA_FALLBACK_NOTICES.get(key, 0) + 1
    if _SIGMA_FALLBACK_NOTICES[key] == 1:
        print(
            f"astrostack: notice: sigma-clip device accumulation "
            f"unavailable ({key}); falling back to the CPU reference "
            f"path (named fallback, latched)",
            file=sys.stderr, flush=True,
        )
    _telemetry(
        {
            "event": "sigma_clip_fallback",
            "reason": key,
            "count": _SIGMA_FALLBACK_NOTICES[key],
        },
        None,
    )


class _SigmaClipRejectionTileCombiner:
    """Buffered sigma-clip combiner that records the rejection mask.

    Used when the tile cube fits the buffer budget (or a rejection-map
    sidecar is requested).  Since card 128 the MOMENT arithmetic is the
    backends' own :meth:`add_moment_frame` / :meth:`finish_moments` — the
    same calls the streaming route makes — so there is exactly ONE
    implementation of the sigma-clip moments in the repo (doctrine #7;
    before this class re-implemented them as a host mirror).  On the
    CUDA backend the accumulation runs on the device (measured: the
    host mirror owned 24 s of the 20-frame product run).  This class
    keeps what the streaming route cannot: the per-sample rejection
    mask (host-side, only when a sidecar is requested).

    Parity: per-frame sequential accumulation in the SAME frame order as
    the old mirror, so results are bit-identical to it and to the
    streaming route (``tests/test_sigma_clip_route.py``).  Known edge:
    the CUDA accumulator clamps negative running totals (its documented
    semantics, also what the streaming route produces) where the old
    mirror did not — identical whenever the accumulated signal is
    non-negative (all real masters measured, and the acceptance A/B is
    0 px).

    A device failure (BackendError / OOM) falls back to the CPU backend
    for the WHOLE pass loop — named and loud, latched for the rest of
    the run (user directive 2026-11-23: fallbacks fit the machine and
    never overflow RAM/VRAM).
    """

    def __init__(
        self,
        *,
        sigma_low: float,
        sigma_high: float,
        iterations: int,
        backend=None,
    ) -> None:
        self.sigma_low = float(sigma_low)
        self.sigma_high = float(sigma_high)
        self.iterations = int(iterations)
        self._backend = backend

    def run(
        self,
        frame_tiles: Callable[[], Iterable[np.ndarray]],
        *,
        shape: tuple[int, ...],
        frame_count: int | None = None,
        rejection_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if frame_count is None or frame_count < 1:
            raise StackError("Sigma clipping requires at least one frame.")
        try:
            frames = np.empty((frame_count, *shape), dtype=np.float32)
        except MemoryError as exc:
            raise StackError(
                "Insufficient host memory for a sigma-clip tile; reduce "
                "--tile-mb or choose another combination method."
            ) from exc
        received = 0
        for index, frame in enumerate(frame_tiles()):
            if index >= frame_count:
                raise StackError(
                    "Frame-tile source returned more frames than expected."
                )
            _validate_combiner_frame(frame, shape)
            frames[index] = frame
            received += 1
        if received != frame_count:
            raise StackError(
                f"Frame-tile source returned {received} frames; "
                f"expected {frame_count}."
            )
        mask = (
            np.zeros((frame_count, *shape), dtype=bool)
            if rejection_mask is not None
            else None
        )
        backend = self._backend
        if backend is None:
            from astrostack.backends import CpuBackend

            backend = CpuBackend()
        try:
            out = self._passes(backend, frames, mask, shape)
        except Exception as exc:
            # Doctrine #5 / S25 + the 2026-11-23 user directive: a device
            # failure is NAMED and loud, and the CPU reference re-runs the
            # whole pass loop (the cube is already on the host).
            from astrostack.backends import BackendError, CpuBackend

            if not isinstance(exc, BackendError):
                raise
            _sigma_fallback_notice(exc)
            self._backend = CpuBackend()   # latched for the rest of the run
            if mask is not None:
                mask[...] = False          # the re-run rebuilds the union
            out = self._passes(self._backend, frames, mask, shape)
        if rejection_mask is not None:
            rejection_mask[...] = mask
        return out

    def _passes(self, backend, frames, mask, shape) -> np.ndarray:
        frame_count = frames.shape[0]
        center: np.ndarray | None = None
        spread: np.ndarray | None = None
        for _iteration in range(self.iterations + 1):
            accumulator = backend.create_moment_accumulator(shape)
            # Card 128 hoist: the clip bounds are per-PASS invariants
            # (they depend only on the previous pass's center/spread), so
            # they are computed once here and handed to every frame call.
            can_clip = lower = upper = None
            if center is not None and spread is not None:
                can_clip = np.isfinite(center) & np.isfinite(spread)
                lower = center - self.sigma_low * spread
                upper = center + self.sigma_high * spread
            for index in range(frame_count):
                frame = frames[index]
                if mask is not None and lower is not None and upper is not None:
                    valid = np.isfinite(frame)
                    mask[index] |= (
                        valid & can_clip & ((frame < lower) | (frame > upper))
                    )
                backend.add_moment_frame(
                    accumulator,
                    frame,
                    center=center,
                    spread=spread,
                    sigma_low=self.sigma_low,
                    sigma_high=self.sigma_high,
                    can_clip=can_clip,
                    lower=lower,
                    upper=upper,
                )
            center, spread = backend.finish_moments(accumulator)
            del accumulator
        return center


def _sorted_finite_columns(values: np.ndarray):
    """Per-pixel ascending sort of the finite samples, NaN pushed past +inf.

    Returns ``(order, counts)``: ``order`` is ``values`` with the reduction
    axis moved to a contiguous last dimension and sorted along it (NaN
    samples replaced by ``+inf`` so they land past every finite value),
    ``counts`` holds the finite-sample count per pixel.  Consumers must
    index only the first ``count`` entries of each pixel.

    Why: ``np.nanmedian``/``np.nanpercentile`` with ``axis=0`` route through
    ``apply_along_axis`` — one Python-level call per pixel (measured
    2026-11-12: ~50 µs each, 357 s for a 50×2160×1920×3 half-tile).  The
    sorted-selection reimplementation below is bit-identical to both
    (verified in the W1 probe) and runs in ~10 s.
    """
    finite = np.isfinite(values)
    packed = np.where(finite, values, np.inf)
    packed = np.ascontiguousarray(np.moveaxis(packed, 0, -1))
    packed.sort(axis=-1)
    return packed, finite.sum(axis=0, dtype=np.int64)


def _median_from_order(order: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """``np.nanmedian(values, axis=0)`` from :func:`_sorted_finite_columns`.

    Bit-exact replica of numpy's nan-median: odd counts take the single
    middle element ``order[count // 2]``; even counts average the two
    central elements in the input dtype (``(a + b) / 2`` in float32).
    All-NaN pixels (``count == 0``) map to NaN like the original.
    """
    half = counts // 2
    upper = np.take_along_axis(order, half[..., None], axis=-1)[..., 0]
    lower = np.take_along_axis(
        order, np.maximum(half - 1, 0)[..., None], axis=-1
    )[..., 0]
    even = np.divide(np.add(lower, upper), 2.0, dtype=order.dtype)
    med = np.where((counts % 2) == 1, upper, even)
    return np.where(counts > 0, med, np.nan)


def _quantile_from_order(
    order: np.ndarray, counts: np.ndarray, q: float
) -> np.ndarray:
    """``np.nanpercentile(values, 100*q, axis=0)`` from the sorted columns.

    Bit-exact replica of numpy's two code paths: without NaN the fast
    ``np.percentile`` route keeps the input dtype (float32 lerp); with any
    NaN the ``_nanquantile_1d`` route promotes to float64.  Both use the
    virtual rank ``q*(count-1)`` and the ``_lerp`` arithmetic ``a +
    (b-a)*t`` with numpy's ``t >= 0.5`` branch ``b - (b-a)*(1-t)``.
    All-NaN pixels map to NaN like the original.
    """
    top = np.maximum(counts - 1, 0)
    virtual = q * top
    prev = np.floor(virtual).astype(np.int64)
    frac = virtual - prev
    nxt = np.minimum(prev + 1, top)
    sel_a = np.take_along_axis(order, prev[..., None], axis=-1)[..., 0]
    sel_b = np.take_along_axis(order, nxt[..., None], axis=-1)[..., 0]
    if bool(np.any(counts < order.shape[-1])):
        a = sel_a.astype(np.float64)
        b = sel_b.astype(np.float64)
    else:
        a = sel_a
        b = sel_b
        frac = frac.astype(a.dtype)
    diff = np.subtract(b, a)
    lerp = np.add(a, diff * frac)
    lerped = np.subtract(b, diff * (1.0 - frac), out=lerp, where=frac >= 0.5)
    return np.where(counts > 0, lerped, np.nan)


def _point_source_high_guard(
    values: np.ndarray,
    *,
    ratio: float = 5.0,
) -> np.ndarray:
    """Per-pixel mask of bipolar (point-source) distributions.

    At a star core the frame samples are bimodal: background in the frames
    whose sub-pixel phase puts the core on a neighbouring pixel and the star
    in the rest.  A median-centred sigma clip then treats the bright mode as
    an outlier and deletes the star, which is exactly what happened to the
    undersampled, dithered Seestar masters.  A distribution whose upper tail
    is at least ``ratio`` times farther from the median than its lower tail
    is a point source, not a one-sided defect, so the high side must not be
    rejected there.  Vectorised over the whole tile (no Python pixel loop).
    """

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        order, counts = _sorted_finite_columns(values)
        p10 = _quantile_from_order(order, counts, 0.10)
        p90 = _quantile_from_order(order, counts, 0.90)
        center = _median_from_order(order, counts)
    low_span = center - p10
    high_span = p90 - center
    return (
        np.isfinite(low_span)
        & np.isfinite(high_span)
        & (low_span >= 0)
        & (high_span > ratio * low_span)
    )


class _WinsorizedSigmaCombiner:
    """Buffered host-side star-safe winsorized-sigma combiner.

    The arithmetic mirrors ``_winsorized_sigma_stack`` in backends.py
    (median-centered sigma refinement with the 1.5-sigma winsorization clip
    and 1.134 correction) plus two star-preservation rules for undersampled,
    dithered data:

    * high-side rejection is skipped at bipolar pixels (``p90 - median >
      5 * (median - p10)``), where the bright samples are a point source and
      not an outlier;
    * winsorization likewise leaves the high side untouched at those pixels,
      so the sigma estimate is not dragged back down to the background.

    Winsorization replaces outlier samples instead of removing them, so the
    recorded mask marks every sample whose value the winsorization clipped
    (the outlier flag), which is what a downstream drizzle should skip.
    """

    #: p90/median/p10 asymmetry above which the high side is a point source.
    POINT_SOURCE_RATIO = 5.0

    def __init__(self, *, sigma_low: float, sigma_high: float,
                 iterations: int = 3) -> None:
        self.sigma_low = float(sigma_low)
        self.sigma_high = float(sigma_high)
        # ``sigma_iterations`` is the caller's contract (same knob the other
        # sigma methods take).  The loop used to run ``frames + 1`` times,
        # which ignored it: measured 350 s for a 1024^2 x 16-frame tile
        # because every outer pass re-ran the 67-pass sigma refinement.
        self.iterations = max(1, int(iterations))

    def run(
        self,
        frame_tiles: Callable[[], Iterable[np.ndarray]],
        *,
        shape: tuple[int, ...],
        frame_count: int | None = None,
        rejection_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if frame_count is None or frame_count < 3:
            raise StackError(
                "Winsorized sigma clipping requires at least 3 frames."
            )
        try:
            frames = np.empty((frame_count, *shape), dtype=np.float32)
        except MemoryError as exc:
            raise StackError(
                "Insufficient host memory for a winsorized tile; reduce "
                "--tile-mb or choose another combination method."
            ) from exc
        received = 0
        for index, frame in enumerate(frame_tiles()):
            if index >= frame_count:
                raise StackError(
                    "Frame-tile source returned more frames than expected."
                )
            _validate_combiner_frame(frame, shape)
            frames[index] = frame
            received += 1
        if received != frame_count:
            raise StackError(
                f"Frame-tile source returned {received} frames; "
                f"expected {frame_count}."
            )
        samples = frames.astype(np.float32, copy=True)
        samples[~np.isfinite(samples)] = np.nan
        sample_count = np.sum(np.isfinite(samples), axis=0)
        enough_samples = sample_count >= 3
        point_source = _point_source_high_guard(
            samples, ratio=self.POINT_SOURCE_RATIO
        )
        mask = (
            np.zeros((frame_count, *shape), dtype=bool)
            if rejection_mask is not None
            else None
        )

        def estimate_sigma(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # Active-set refinement (card S3 §14, W1): the sigma recursion is
            # per-pixel independent, so a converged pixel never moves again —
            # except for exactly ONE further clip at its frozen bounds, which
            # the original full-array loop performed on every remaining pass
            # (a no-op after the first because frozen bounds cannot clip a
            # value twice).  Reproducing that no-op-for-free semantics needs a
            # one-iteration "carry": pixels that converged last pass are
            # processed once more with their frozen sigma, then dropped.
            # Pixels that are inactive from the start (non-finite sigma) are
            # skipped: their NaN bounds make every original pass a no-op for
            # the mask and only NaN-poison the discarded scratch buffer.
            # Measured on 50x4K this removed >900 s of full-tile nanstd/
            # clip passes (card §14); mask is bit-identical and the master
            # differs at most a few float32 ULP (subset reduction blocking),
            # i.e. ~4e-7 relative — far below every gate resolution.
            center = _median_from_order(*_sorted_finite_columns(values))
            sigma = np.nanstd(values, axis=0, ddof=1, dtype=np.float64)
            # Pixel-major scratch (rows = pixels, columns = samples): the
            # per-iteration gather / compare / clip / scatter / reduce all
            # stay contiguous instead of striding (N, P) columns — measured
            # 5-8x faster at probe scale (card S3 §14).
            win = np.ascontiguousarray(
                np.moveaxis(values, 0, -1)
            ).reshape(-1, values.shape[0])
            active = (enough_samples & np.isfinite(sigma)).reshape(-1)
            c_flat = center.reshape(-1)
            s_flat = sigma.reshape(-1)
            ps_flat = np.asarray(point_source).reshape(-1)
            mask_flat = (
                mask.reshape(mask.shape[0], -1) if mask is not None else None
            )
            carry = np.zeros_like(active)
            for _ in range(1000):
                if not bool(active.any()):
                    break
                flat = np.flatnonzero(active | carry)
                sub = win[flat]
                lo = c_flat[flat] - 1.5 * s_flat[flat]
                hi = np.where(
                    ps_flat[flat], np.inf, c_flat[flat] + 1.5 * s_flat[flat]
                )
                outside = np.isfinite(sub) & (
                    (sub < lo[:, None]) | (sub > hi[:, None])
                )
                if mask_flat is not None and bool(outside.any()):
                    pp, ss = np.nonzero(outside)
                    mask_flat[ss, flat[pp]] = True
                np.clip(sub, lo[:, None], hi[:, None], out=sub)
                win[flat] = sub
                updated = 1.134 * np.nanstd(
                    sub, axis=1, ddof=1, dtype=np.float64
                )
                sig_sub = s_flat[flat]
                act_sub = active[flat]
                finite_pair = np.isfinite(sig_sub) & np.isfinite(updated)
                converged = ~act_sub | (
                    finite_pair
                    & (np.abs(updated - sig_sub) <= np.abs(sig_sub) * 0.0005)
                )
                s_flat[flat] = np.where(act_sub, updated, sig_sub)
                carry = np.zeros_like(active)
                carry[flat[converged & act_sub]] = True
                active[flat] = ~converged
            return center, sigma

        for _ in range(self.iterations):
            center, spread = estimate_sigma(samples)
            valid = np.isfinite(samples)
            high_reject = samples > center + self.sigma_high * spread
            high_reject &= ~point_source[None, ...]
            reject = valid & (
                (samples < center - self.sigma_low * spread) | high_reject
            )
            reject_count = np.sum(reject, axis=0)
            remaining = np.sum(valid, axis=0) - reject_count
            can_reject = enough_samples & (remaining >= 5)
            changed = reject & can_reject
            if not bool(np.any(changed)):
                break
            samples[changed] = np.nan
        else:
            # Hitting the iteration cap is not an error: the survivors of the
            # current pass are still a valid (slightly less converged) sample
            # set.  Raising here made every stack fail as soon as `iterations`
            # replaced the old frames+1 loop (measured 2026-11-10: a 12-frame
            # crop stack died with did-not-stabilize).
            warnings.warn(
                "winsorized-sigma: rejection hit the iteration cap "
                f"(sigma_iterations={self.iterations}); using the current "
                "survivors",
                RuntimeWarning,
                stacklevel=2,
            )
        count = np.sum(np.isfinite(samples), axis=0)
        total = np.nansum(samples, axis=0, dtype=np.float64)
        valid_out = count >= 3
        mean = total / np.maximum(count, 1)
        result = np.where(valid_out, mean, np.nan).astype(np.float32)
        if rejection_mask is not None:
            rejection_mask[...] = mask
        return result


# Historical name kept for callers that import the rejection-mask class.
_WinsorizedRejectionTileCombiner = _WinsorizedSigmaCombiner


class _MinMaxSumTileCombiner:
    """Streaming min / max / sum combination (no frame buffering).

    ``min``/``max`` use ``np.fmin``/``np.fmax`` so non-finite samples are
    skipped (NaN-excluded convention).  ``sum`` accumulates raw finite
    values (non-finite treated as 0), matching Siril's ``sum`` stacking.
    """

    def __init__(self, mode: str) -> None:
        if mode not in {"min", "max", "sum"}:
            raise StackError(f"Unsupported extreme combiner mode: {mode!r}.")
        self.mode = mode

    def run(
        self,
        frame_tiles: Callable[[], Iterable[np.ndarray]],
        *,
        shape: tuple[int, ...],
        frame_count: int | None = None,
        rejection_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        out: np.ndarray | None = None
        received = 0
        for frame in frame_tiles():
            value = np.asarray(frame, dtype=np.float32)
            _validate_combiner_frame(value, shape)
            if out is None:
                if self.mode == "sum":
                    out = np.where(
                        np.isfinite(value), value, 0.0
                    ).astype(np.float32)
                else:
                    out = value.copy()
            elif self.mode == "min":
                np.fmin(out, value, out=out)
            elif self.mode == "max":
                np.fmax(out, value, out=out)
            else:  # "sum"
                finite = np.isfinite(value)
                np.add(out, np.where(finite, value, 0.0), out=out)
            received += 1
        if received == 0:
            raise StackError(
                f"{self.mode} stacking requires at least one frame."
            )
        return out


class _SigmaClipAutoRouteCombiner:
    """Sigma-clip route chooser (card 74 / Chronos D4).

    One drain when the tile cube fits :data:`SIGMA_CLIP_BUFFER_MAX_BYTES`
    (the buffered :class:`_SigmaClipRejectionTileCombiner` mirror), the
    historical streaming :class:`TileStacker` when it does not (or when
    ``frame_count`` is unknown).  The two routes are bit-identical — the
    drain count is the ONLY contract difference, pinned by
    ``tests/test_sigma_clip_route.py``.  The chosen route is stamped once
    into the telemetry (S31).
    """

    def __init__(
        self,
        *,
        backend: CpuBackend | CudaBackend,
        sigma_low: float,
        sigma_high: float,
        sigma_iterations: int,
        telemetry_path: Path | None = None,
    ) -> None:
        self._backend = backend
        self._sigma_low = float(sigma_low)
        self._sigma_high = float(sigma_high)
        self._iterations = int(sigma_iterations)
        self._telemetry_path = telemetry_path
        self.last_route: str | None = None
        self._stamped = False

    def run(
        self,
        frame_tiles: Callable[[], Iterable[np.ndarray]],
        *,
        shape: tuple[int, ...],
        frame_count: int | None = None,
        rejection_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        pixels = 1
        for dim in shape:
            pixels *= int(dim)
        cube_bytes = int(frame_count or 0) * pixels * 4
        if rejection_mask is not None or (
            frame_count is not None and cube_bytes <= SIGMA_CLIP_BUFFER_MAX_BYTES
        ):
            self.last_route = "buffered"
            out = _SigmaClipRejectionTileCombiner(
                sigma_low=self._sigma_low,
                sigma_high=self._sigma_high,
                iterations=self._iterations,
                backend=self._backend,
            ).run(
                frame_tiles,
                shape=shape,
                frame_count=frame_count,
                rejection_mask=rejection_mask,
            )
        else:
            self.last_route = "streaming"
            out = TileStacker(
                backend=self._backend,
                method="sigma-clip",
                sigma_low=self._sigma_low,
                sigma_high=self._sigma_high,
                sigma_iterations=self._iterations,
            ).run(frame_tiles, shape=shape, frame_count=frame_count)
        if not self._stamped:
            self._stamped = True
            _telemetry(
                {
                    "event": "sigma_clip_route",
                    "route": self.last_route,
                    "cube_bytes": cube_bytes,
                    "budget_bytes": SIGMA_CLIP_BUFFER_MAX_BYTES,
                },
                self._telemetry_path,
            )
        return out


def _make_tile_combiner(
    *,
    backend: CpuBackend | CudaBackend,
    method: str,
    sigma_low: float,
    sigma_high: float,
    sigma_iterations: int,
    frame_weights: np.ndarray | None,
    record_rejection: bool = False,
    opt_wmean_gain: float = 1.0,
    opt_wmean_bias: float = 0.0,
    opt_wmean_read_noise: float = 0.0,
    opt_wmean_kappa: float = 4.0,
    telemetry_path: Path | None = None,
) -> (
    TileStacker
    | _MedianTileCombiner
    | _WeightedTileCombiner
    | _WeightedSigmaClipTileCombiner
    | _OptWMeanTileCombiner
    | _LinearFitTileCombiner
    | _SirilRejectionTileCombiner
    | _SigmaClipRejectionTileCombiner
    | _SigmaClipAutoRouteCombiner
    | _WinsorizedSigmaCombiner
):
    """Build the tile accumulator for *method*.

    "mean" keeps the unchanged TileStacker streaming behaviour;
    "sigma-clip" routes through :class:`_SigmaClipAutoRouteCombiner`
    (one-drain buffered mirror when the tile cube fits
    :data:`SIGMA_CLIP_BUFFER_MAX_BYTES`, streaming above it — card 74);
    the other methods use the combiners above.  ``winsorized-sigma``
    always uses the buffered host-side :class:`_WinsorizedSigmaCombiner` so
    the star-preservation guard applies to production stacks (without and
    with a rejection-map sidecar).  With ``record_rejection`` the combiner
    also records the per-sample rejection mask.
    """
    if method == "winsorized-sigma":
        return _WinsorizedSigmaCombiner(
            sigma_low=sigma_low, sigma_high=sigma_high,
            iterations=sigma_iterations,
        )
    if method in {"mean", "sigma-clip"}:
        if record_rejection and method == "sigma-clip":
            return _SigmaClipRejectionTileCombiner(
                sigma_low=sigma_low,
                sigma_high=sigma_high,
                iterations=sigma_iterations,
            )
        if method == "sigma-clip":
            return _SigmaClipAutoRouteCombiner(
                backend=backend,
                sigma_low=sigma_low,
                sigma_high=sigma_high,
                sigma_iterations=sigma_iterations,
                telemetry_path=telemetry_path,
            )
        return TileStacker(
            backend=backend,
            method=method,
            sigma_low=sigma_low,
            sigma_high=sigma_high,
            sigma_iterations=sigma_iterations,
        )
    if method == "median":
        return _MedianTileCombiner(backend=backend)
    if method == "weighted":
        if frame_weights is None:
            raise StackError("Weighted stacking requires per-frame weights.")
        return _WeightedTileCombiner(frame_weights=frame_weights)
    if method == "weighted_sigma_clip":
        if frame_weights is None:
            raise StackError(
                "Weighted sigma clipping requires per-frame weights."
            )
        return _WeightedSigmaClipTileCombiner(
            sigma_low=sigma_low,
            sigma_high=sigma_high,
            frame_weights=frame_weights,
        )
    if method == "opt_wmean":
        return _OptWMeanTileCombiner(
            gain=opt_wmean_gain,
            bias=opt_wmean_bias,
            read_noise=opt_wmean_read_noise,
            kappa=opt_wmean_kappa,
            backend=backend,
            telemetry_path=telemetry_path,
        )
    if method == "linear-fit":
        return _LinearFitTileCombiner(
            sigma=sigma_low, iterations=sigma_iterations
        )
    if method in _SIRIL_REJECTION_METHODS:
        return _SirilRejectionTileCombiner(
            method=method, sigma_low=sigma_low, sigma_high=sigma_high
        )
    if method in {"min", "max", "sum"}:
        return _MinMaxSumTileCombiner(mode=method)
    raise StackError(f"Unsupported tile stack method: {method!r}.")


def _drizzle_tile(
    *,
    region: tuple[int, int, int, int],
    jobs: Sequence[tuple[Path, RegistrationEstimate, str | None]],
    shape: tuple[int, int],
    backend: CpuBackend | CudaBackend,
    masters: dict[str, Path | None],
    dark_bias_subtracted: bool,
    flat_mean: float | None,
    reject_saturated: bool,
    saturation_limits: dict[Path, float],
    warm_fraction: float,
    warm_site_map: np.ndarray | None = None,
    dark_scale: float | Callable[[Path], float],
    frame_weights: np.ndarray | None,
    rejection_map: np.ndarray | None,
    scale: float,
    pixfrac: float,
    kernel: str = "square",
    rgb_input: bool = False,
    # Card 54 / item 24(b) (R49): the drizzle path prepares frames exactly
    # like the stack (calibration + warp) but previously skipped the global
    # per-frame normalization — with `--drizzle --normalize`, drizzle output
    # sat on the raw scale while the non-drizzle master was normalized.
    # When the stack used global coefficients, apply the SAME per-frame
    # locations/scales here so both routes agree.
    norm_locations: np.ndarray | None = None,
    norm_scales: np.ndarray | None = None,
    normalize_mode: str = "none",
    region_reader: Callable[..., np.ndarray] | None = None,
) -> np.ndarray:
    """Drizzle one input tile region onto the supersampled output grid.

    For each frame, ``_prepare_aligned_tile`` takes the OUTPUT region and
    applies the registration affine exactly once (it derives the source bbox
    from the affine itself).  The returned tile is already in output
    geometry, so the drizzle scatter must only apply the kernel
    (``pixfrac``/``scale``) — passing the affine's linear part again would
    rotate/scale it twice.  Rejected samples are zeroed from the drizzle
    kernel (via NaN) when a rejection map is provided.  Output blocks tile
    exactly because output pixel indices are a global function of input
    coordinates (``floor(u*scale + 0.5)``).  Uncovered border pixels (no
    drop reaches them) stay NaN.
    """
    y0, y1, x0, x1 = region
    s = float(scale)
    ky0 = int(math.floor(y0 * s + 0.5))
    ky1 = int(math.floor(y1 * s + 0.5))
    kx0 = int(math.floor(x0 * s + 0.5))
    kx1 = int(math.floor(x1 * s + 0.5))
    out_h = max(1, ky1 - ky0)
    out_w = max(1, kx1 - kx0)
    channels = 3
    output_image = np.zeros((channels, out_h, out_w), dtype=np.float64)
    weight_map = np.zeros((out_h, out_w), dtype=np.float64)
    resampler = DrizzleResampler(
        pixfrac=float(pixfrac), scale=s, kernel=kernel
    )
    for index, (path, estimate, pattern) in enumerate(jobs):
        # ``_prepare_aligned_tile`` takes the OUTPUT region; it derives the
        # source bbox from the (possibly rotated) affine itself.  Passing the
        # source bbox here made the warp grid a second copy of the source
        # geometry, which is why the old scatter needed the affine again and
        # why rotation was applied twice.
        tile = _prepare_aligned_tile(
            path,
            estimate,
            y0,
            y1,
            x0,
            x1,
            shape,
            backend=backend,
            masters=masters,
            dark_bias_subtracted=dark_bias_subtracted,
            flat_mean=flat_mean,
            reject_saturated=reject_saturated,
            saturation_limit=saturation_limits.get(path),
            saturation_counts=None,
            register_grbg=not rgb_input,
            cfa_pattern=pattern,
            rgb_input=rgb_input,
            warm_fraction=warm_fraction,
            warm_site_map=warm_site_map,
            dark_scale=dark_scale,
            region_reader=region_reader,
        )
        if rejection_map is not None:
            # The prepared tile is output-shaped; the mask is per output
            # pixel, so the slice uses the same output region.
            rejected = np.asarray(
                rejection_map[index, y0:y1, x0:x1], dtype=bool
            )
            if rejected.any():
                tile[rejected] = np.nan
        if normalize_mode != "none" and norm_locations is not None:
            tile = next(
                _apply_frame_normalization(
                    [tile],
                    norm_locations[index : index + 1],
                    norm_scales[index : index + 1],
                    normalize_mode,
                )
            )
        frame_weight = (
            float(frame_weights[index]) if frame_weights is not None else 1.0
        )
        # The prepared tile is already resampled into the output frame; only
        # the drizzle kernel (pixfrac/scale) may act on it now.
        for channel in range(channels):
            resampler._drizzle_frame(
                tile[..., channel],
                0.0,
                0.0,
                output_image[channel],
                weight_map,
                frame_weight,
                float(pixfrac),
                matrix=None,
            )
    # One weight map is shared by the three channels, so _drizzle_frame added
    # the same weight once per channel.  Divide back before normalising;
    # without this every --drizzle master is exactly `channels` times too
    # dark (S1 audit 2026-11-11: constant 1000 -> 333.33).  Coverage ratios
    # are unaffected: the statistic is normalised by its own maximum.
    if channels > 1:
        weight_map /= float(channels)
    _fill_empty_weight(weight_map)
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = np.where(
            weight_map > 0,
            output_image / np.maximum(weight_map, 1e-300),
            np.nan,
        ).astype(np.float32)
    return normalized


def _load_quality_scores(path: Path, expected_count: int) -> np.ndarray:
    """Load per-frame quality scores from a JSON list file.

    The list must contain one finite number per input frame, in the same
    order the frames were discovered (sorted file names). Scores are
    sanitized afterwards by ``guards.outlier_safe_weights``: non-positive
    scores drop a frame from the weighted mean, and if every score is
    non-positive the weights fall back to uniform.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise StackError(
            f"Could not read quality scores from {path}: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise StackError(
            f"Quality scores file {path} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(raw, list) or not raw:
        raise StackError(
            f"Quality scores file {path} must contain a non-empty JSON "
            "list of numbers, one per input frame in discovery order."
        )
    if len(raw) != expected_count:
        raise StackError(
            f"Quality scores file {path} lists {len(raw)} score(s) for "
            f"{expected_count} input frame(s); provide one score per frame "
            "in the sorted input order reported at startup."
        )
    values: list[float] = []
    for index, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise StackError(
                f"Quality score {index} in {path} is not a number: {item!r}."
            )
        value = float(item)
        if not math.isfinite(value):
            raise StackError(
                f"Quality score {index} in {path} is not finite: {item!r}."
            )
        values.append(value)
    return np.asarray(values, dtype=np.float64)


def _is_fits_file(path: Path) -> bool:
    """Return True when *path* is a FITS file (magic-number sniff).

    The raw rejection-map sidecar is a flat uint8 memmap, so a FITS
    rejection image passed to ``--drizzle --rejection-map`` must be told
    apart from it by its ``SIMPLE`` primary-card signature.
    """
    try:
        with open(path, "rb") as handle:
            return handle.read(8) == b"SIMPLE  "
    except OSError:
        return False


def _rejection_map_fits_path(mask_path: Path) -> Path:
    """Derive the FITS rejection image path from the sidecar path.

    ``--rejection-map <stem>`` writes the uint8 sidecar at ``<stem>`` and
    the FITS rejection image at ``<stem>_rej.fits`` beside it.
    """
    return mask_path.with_name(f"{mask_path.stem}_rej.fits")


def _prepare_rejection_map_fits(
    mask_map: np.ndarray,
    coverage: np.ndarray | None,
    combine: str,
    channels: int,
) -> tuple[list[np.ndarray], int, float]:
    """Reduce the per-frame rejection mask to FITS rejection-image planes.

    ``mask_map`` is the per-frame uint8 mask of shape ``(N, H, W)``. Each
    output plane is float32 with 1.0 = at least one rejected sample,
    0.0 = sampled with no rejection, NaN = never sampled (any pixel the
    stack output left non-finite, unless a rejection flags it first).
    ``coverage`` is the stack result at the mask's resolution (``(3, H, W)``
    for RGB/CFA-split stacks, ``(H, W)`` for mono); when None (drizzle runs,
    where the output grid is supersampled and does not align with the mask)
    every pixel is treated as sampled and ``channels`` planes are emitted.
    Returns the planes plus the total rejected-sample count and rejected
    percentage.
    """
    rejected = mask_map.any(axis=0)
    n_rejected = int(mask_map.sum())
    total_samples = int(mask_map.size)
    pct = float(n_rejected) / total_samples * 100.0 if total_samples else 0.0
    if coverage is None:
        planes = [
            np.where(rejected, 1.0, 0.0).astype(np.float32)
            for _ in range(channels)
        ]
    else:
        planes = []
        channel_count = 1 if coverage.ndim == 2 else coverage.shape[0]
        for channel in range(channel_count):
            source = coverage if coverage.ndim == 2 else coverage[channel]
            never_sampled = ~np.isfinite(source)
            planes.append(
                np.where(
                    rejected,
                    1.0,
                    np.where(never_sampled, np.nan, 0.0),
                ).astype(np.float32)
            )
    return planes, n_rejected, pct


def _write_rejection_map_fits(
    fits_path: Path,
    planes: list[np.ndarray],
    n_rejected: int,
    pct: float,
    combine: str,
) -> None:
    """Write the FITS rejection image (channels-first) with provenance header."""
    data = planes[0] if len(planes) == 1 else np.stack(planes, axis=0)
    header = fits.Header()
    header["REJMAP"] = (
        "1",
        "Rejection image (1=rejected, 0=accepted, NaN=never sampled)",
    )
    header["REJN"] = (int(n_rejected), "Rejected sample count")
    header["REJPCT"] = (round(float(pct), 4), "Percentage of rejected samples")
    header["MODE"] = (combine, "Combine method that produced the map")
    # PR4+5: WARPCON rides every stack output, including this sidecar —
    # the map documents decisions over samples warped with that contract.
    header["WARPCON"] = (WARP_CONTRACT, "Registration warp contract")
    fits.PrimaryHDU(data=data, header=header).writeto(
        fits_path, overwrite=True, checksum=True
    )


def _compute_auto_weights(
    paths: Sequence[Path],
    shape: tuple[int, int],
    clip_percentile: float = 5.0,
    workers: int | None = None,
    telemetry_path: Path | None = None,
    rgb_input: bool = False,
) -> tuple[np.ndarray, list[float]]:
    """Auto-compute per-frame weights from star count, FWHM and SNR.

    Siril parity gap P1.2, extended beyond Siril with robust
    normalization (median-normalize + MAD clamp) and a percentile clip
    that zeroes weak frames instead of merely down-weighting them.

    Per frame, weight is proportional to ``num_stars * fwhm_score *
    snr_score`` over a center crop (4x less I/O than a full read);
    saturation is excluded deliberately — it is exposure-dependent, not
    image quality, and would bias the weights.

    Returns (weights float64 array, per-frame raw scores).  Every frame
    that ends up zero-weighted is recorded in the JSONL telemetry beside
    ``telemetry_path`` (when given) with the reason it scored zero —
    frame quality vs. read failure vs. percentile clip must never be
    conflated (digest 48 A10).
    """
    from astrostack.quality.quality_score import (
        compute_fwhm_score,
        compute_snr_score,
    )

    def _score_frame(path: Path) -> tuple[float, str]:
        try:
            h, w = shape
            # Center crop: 50% of each dimension, enough stars + FWHM
            # profile while cutting I/O 4x (NVMe + Ryzen pipeline).
            y0, y1 = h // 4, h - h // 4
            x0, x1 = w // 4, w - w // 4
            crop = (
                read_rgb_channel(path, 1, y0, y1, x0, x1)
                if rgb_input
                else _read_tile(path, y0, y1, x0, x1)
            )
            if crop.size < 16:
                return 0.0, "crop-too-small"
            # Normalize for scale-invariant star detection.
            finite = crop[np.isfinite(crop)]
            if finite.size == 0:
                return 0.0, "no-finite-pixels"
            lo, hi = float(finite.min()), float(finite.max())
            span = hi - lo
            if span <= 0:
                return 0.0, "zero-span"
            img = ((crop - lo) / span).astype(np.float64)
            from astrostack.quality.star_detection import detect_and_refine_stars
            stars = detect_and_refine_stars(
                img, sigma=2.0, threshold=3.0, min_separation=10,
                max_stars=50, refine=False,
            )
            n_stars = len(stars)
            if n_stars == 0:
                return 0.0, "no-stars"
            snr_values = [s.snr for s in stars if s.snr and s.snr > 0]
            snr = float(np.median(snr_values)) if snr_values else 0.0
            if snr <= 0:
                return 0.0, "no-snr"
            snr_score = compute_snr_score(snr, min_snr=10.0, max_snr=100.0)
            # FWHM: median of the brightest 20 stars' profile widths.
            fwhm = 0.0
            fwhm_reason: str | None = None
            try:
                from astrostack.quality.quality_score import (
                    _median_fwhm_from_stars,
                )
                fwhm = _median_fwhm_from_stars(stars, img)
            except Exception as exc:
                fwhm_reason = f"fwhm-failed:{type(exc).__name__}"
            fwhm_score = compute_fwhm_score(fwhm, ideal_fwhm=2.5)
            score = float(n_stars) * fwhm_score * snr_score
            return score, fwhm_reason or ("ok" if score > 0 else "zero-score")
        except Exception as exc:
            # A frame that fails scoring gets weight 0; never aborts the
            # whole stack — but say WHY in telemetry (digest 48 A10).
            return 0.0, f"exception:{type(exc).__name__}"

    workers = workers or _cpu_worker_count()
    if len(paths) <= workers:
        scored = [_score_frame(p) for p in paths]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, _OPEN_FITS_LIMIT.capacity)) as pool:
            scored = list(pool.map(_score_frame, paths))
    raw_scores = [score for score, _ in scored]
    raw_reasons = [reason for _, reason in scored]
    raw = np.asarray(raw_scores, dtype=np.float64)

    # Robust normalization + MAD clamp (the "surpass Siril" lever): one
    # outlier frame cannot skew the weight distribution.
    med = float(np.median(raw))
    mad = float(np.median(np.abs(raw - med)))
    if mad > 0:
        # Clamp to +/- 5 MAD; frames beyond are treated as the clamp value.
        lo_clip = med - 5.0 * mad
        hi_clip = med + 5.0 * mad
        raw = np.clip(raw, lo_clip, hi_clip)
    # Median-normalize so weights sum to ~n_frames (keeps the weighted mean
    # scale comparable to the plain mean, and `outlier_safe_weights`
    # downstream keeps working unchanged).
    norm_med = float(np.median(raw))
    weights = np.where(raw > 0, raw / max(norm_med, 1e-12), 0.0)

    # Percentile clip: zero-weight frames below the cutoff percentile of the
    # raw distribution. 0 disables.
    if clip_percentile and len(raw) > 2:
        cutoff = float(np.percentile(raw, clip_percentile))
        weights = np.where(raw >= cutoff, weights, 0.0)
        for i in range(len(raw)):
            if raw[i] < cutoff and raw[i] > 0:
                raw_reasons[i] = "percentile-clip"

    # Every zero-weighted frame must say why (digest 48 A10): quality
    # (no stars / no SNR), data (unreadable crop / zero span) or policy
    # (percentile clip) are distinct causes.
    if telemetry_path is not None:
        for i, (w, r) in enumerate(zip(weights, raw_reasons)):
            if w == 0.0:
                _telemetry(
                    {
                        "event": "auto_weight_zero",
                        "frame_index": int(i),
                        "path": str(paths[i]),
                        "reason": r,
                    },
                    telemetry_path,
                )

    return weights, raw_scores


_TELEMETRY_WRITE_FAILURES = 0
_TELEMETRY_WARNING_EMITTED = False
_COSMETIC_DEVICE_FALLBACKS = 0


#: Card 162: hot-loop phase accumulators (one GIL-held += per call).
#: Card 163c: every telemetry event carries the RUN_ID of the stack_fits call
#: that emitted it.  The misreading of appended .jsonl files (first line of a
#: multi-run file) has now happened FOUR times -- the reader must check the
#: run identity, not the file's shape.
_RUN_ID: str = "unset"


def read_run_events(telemetry_path, run_id: str) -> list[dict]:
    """All events of ONE run; raises when the run_id is absent (card 163c)."""
    import json as _json

    events = []
    with open(telemetry_path, encoding="utf-8") as stream:
        for line in stream:
            rec = _json.loads(line)
            if rec.get("run_id") == run_id:
                events.append(rec)
    if not events:
        raise AssertionError(
            f"telemetry run_id {run_id!r} not found in {telemetry_path} "
            "-- wrong run or unstamped events (card 163c)")
    return events


_HOT: dict[str, float] = {"prep": 0.0, "h2d": 0.0, "warp_dev": 0.0,
                          "d2h": 0.0, "warp_cpu": 0.0, "combine": 0.0,
                          "read": 0.0}


def _hot_wrap(key):
    """Wall-time one hot-loop kernel into _HOT (card 162 tap 3a)."""
    def _dec(fn):
        def _w(*a, **k):
            _t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                _HOT[key] += time.perf_counter() - _t0
        return _w
    return _dec


def _h2d_timed(cp, a_batch):
    _t = time.perf_counter()
    out = cp.asarray(a_batch)
    _HOT["h2d"] += time.perf_counter() - _t
    return out


def _telemetry(event: dict, output_path: Path | None) -> None:
    """Append one JSON telemetry line beside the output (best-effort).

    Telemetry must never fail a stack: any error opening or writing the
    log is swallowed.  The first failure prints one stderr line and is
    counted, because a silently missing audit trail defeats the purpose
    of the log (S10).  Each record carries a UTC ISO timestamp.
    """
    global _TELEMETRY_WRITE_FAILURES, _TELEMETRY_WARNING_EMITTED
    try:
        record = {"ts": datetime.now(timezone.utc).isoformat(),
                  "run_id": _RUN_ID, **event}
        directory = (
            Path(output_path).parent if output_path is not None else Path.cwd()
        )
        log_path = directory / ".astrostack-telemetry.jsonl"
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        _TELEMETRY_WRITE_FAILURES += 1
        if not _TELEMETRY_WARNING_EMITTED:
            _TELEMETRY_WARNING_EMITTED = True
            print(
                "astrostack: telemetry disabled — cannot append "
                f".astrostack-telemetry.jsonl ({type(exc).__name__}: {exc}); "
                "continuing without an audit log.",
                file=sys.stderr,
                flush=True,
            )


def _unlink_best_effort(path: Path, *, label: str) -> None:
    """Delete a scratch/sidecar file, but never silently (S13).

    A missing file is the normal post-run state.  Any other ``OSError``
    (Windows sharing violation, read-only volume) leaves a stale file that
    ``--resume`` or a later run can mistake for valid data, so it is
    reported instead of swallowed.
    """
    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError as exc:
        print(
            f"astrostack: could not remove {label} {path} "
            f"({type(exc).__name__}: {exc}); a later --resume run may read "
            "this stale file.",
            file=sys.stderr,
            flush=True,
        )


def _is_out_of_memory(exc: BaseException) -> bool:
    """Best-effort detection of allocator or backend out-of-memory errors."""
    if isinstance(exc, (CudaOutOfMemoryError, MemoryError)):
        return True
    return "out of memory" in str(exc).lower()


def _perf_pipeline_stages(
    *,
    combine: str,
    register_grbg: bool,
    cfa_split: bool,
    drizzle: bool,
) -> tuple[str, ...]:
    """Pipeline-stage names for tile sizing (mirror of cli._infer_pipeline_stages)."""
    stages: list[str] = []
    if combine in {
        "weighted_sigma_clip",
        "winsorized-sigma",
        "median",
        "linear-fit",
        "gesd",
        "mad",
        "median-sigma",
        "percentile",
    }:
        stages.append("wsc")
    if register_grbg or (cfa_split and drizzle):
        stages.append("register")
    if drizzle:
        stages.append("drizzle")
    if cfa_split and not drizzle:
        stages.append("cfa")
    return tuple(stages)


def _perf_resolve_plan_grid(
    *,
    shape: tuple[int, int],
    n_frames: int,
    stages: tuple[str, ...],
    device: str,
    device_info: dict | None,
    tile_mb_auto: bool,
) -> tuple[int | None, int | None, dict | None]:
    """Resolve the frozen perf-planner grid for this run (plan item 9, card 33).

    Gate semantics (``policy.auto_enabled`` with the real fingerprint —
    the safe-rollout contract, card 33 §4.1/§8): a cold microbench cache
    collects the probe here (bounded 2 s, budget inside ``auto_enabled``)
    and returns False, so the FIRST run keeps legacy sizing byte-for-byte
    ("collect + no behavior flip"); a warm cache (or
    ``ASTROSTACK_PERF_AUTO=1``) applies the frozen planner tile/batch WHEN
    the tile differs from the legacy ``device.calculate_optimal_tile_size``
    reference and the caller did not pin a tile budget (an explicit user
    ``--tile-mb`` always wins, like every explicit override in this repo).
    The decision runs BEFORE ``registry.begin_run()`` opens the run scope
    on purpose: the first-run collect latch must survive into the scope,
    and ``begin_run`` resets it for the NEXT run only.

    Returns ``(tile_mb_override, batch_pin, telemetry_event)``; a None
    override means legacy sizing (the byte-identical path).  The batch pin
    rides the existing ``ASTROSTACK_CUDA_BATCH`` mechanism (the repo's
    only batch-pinning contract) and only when the user has not pinned it.

    Never raises: a perf-plan failure degrades to legacy sizing and is
    logged loud in the perf decision log.  That is an observability loss,
    NOT a silenced engine fallback — legacy sizing remains the documented
    default posture (same guard convention as the CLI perf preflight).
    """
    try:
        import os as _os

        from astrostack import device as _device
        from astrostack.perf import policy
        from astrostack.perf.capability import collect_fingerprint
        from astrostack.perf.planner import plan as build_plan

        fp = collect_fingerprint()
        if not policy.auto_enabled(fp):
            return None, None, None
        forced = policy.auto_mode() == "on"
        plan_obj = build_plan(tuple(shape), int(n_frames), tuple(stages), fp)
        plan_tile_mb = int(plan_obj.tile_mb)
        try:
            legacy_tile_mb = int(
                _device.calculate_optimal_tile_size(
                    tuple(shape), list(stages), device_info,
                    n_frames=int(n_frames),
                )
            )
        except Exception:
            legacy_tile_mb = None
        if (
            not tile_mb_auto
            or legacy_tile_mb is None
            or plan_tile_mb == legacy_tile_mb
        ):
            # Grid already matches the frozen model (or the caller pinned a
            # tile budget): nothing to apply, no decision to report.
            return None, None, None
        batch_pin = None
        if (
            device == "cuda"
            and plan_obj.device_mode == "cuda"
            and not _os.environ.get("ASTROSTACK_CUDA_BATCH")
        ):
            batch_pin = int(plan_obj.batch)
        event = {
            "event": "perf_plan_applied",
            "tile": plan_tile_mb,
            "batch": int(plan_obj.batch),
            "source": "forced" if forced else "cached",
            "legacy_tile_mb": legacy_tile_mb,
            "tier": policy.resolve_tier(fp),
        }
        policy.log_decision(event)
        return plan_tile_mb, batch_pin, event
    except Exception as exc:
        try:
            from astrostack.perf import policy as _policy

            _policy.log_decision(
                {"event": "perf_plan_error", "reason": str(exc)[:200]}
            )
        except Exception:
            pass
        return None, None, None


def _virtual_dither_offset(index: int) -> tuple[float, float]:
    """Deterministic sub-pixel sampling offset for frame ``index``.

    Seestar LP frames stack at ~identity (the mount tracks), so the
    registered remap would be a pure copy and per-pixel fixed-pattern
    noise survives averaging at full strength (measured: stacked local
    std 24.9 ADU identity vs 11.8 with mixing).  A ±0.75 px deterministic
    dither forces the remap interpolation to mix neighbouring sensor
    pixels — the same FPN reduction real dithering + registration
    resampling provides — at the cost of a sub-pixel blur (negligible at
    the Seestar 2.66"/px scale).  Applied only when the measured
    registration transform is the identity.
    """
    return (
        0.75 * ((index % 4) - 1.5),
        0.75 * (((index // 4) % 4) - 1.5),
    )


def _is_identity_map(source_map, shift_tol: float = 0.25) -> bool:
    """True when the transform is a near-identity translation.

    A measured shift below ``shift_tol`` px mixes almost no neighbouring
    pixels through the remap, so fixed-pattern noise survives at full
    strength — exactly the regime the virtual dither targets.  Rotation /
    scale terms must be ~0; only the translation is tolerated.
    """
    m = np.asarray(source_map, dtype=np.float64)
    return (
        m.shape == (2, 3)
        and bool(
            np.isclose(m[0, 0], 1.0, atol=1e-6)
            and np.isclose(m[0, 1], 0.0, atol=1e-6)
            and np.isclose(m[1, 0], 0.0, atol=1e-6)
            and np.isclose(m[1, 1], 1.0, atol=1e-6)
            and abs(m[0, 2]) < shift_tol
            and abs(m[1, 2]) < shift_tol
        )
    )


def _all_source_maps_usable(jobs) -> bool:
    """True when every registered job carries a finite 2x3 output->source map.

    Card 86: the device warp kernel takes backward-affine rows
    ``[a0..a5, fdx, fdy]`` and is matrix-generic — the old
    ``registration_model == "translation"`` gate was conservatism, not a
    kernel limit.  What the kernel genuinely needs is a usable map per
    frame: a star fit whose correction matrix is not invertible leaves
    ``source_map = None`` (see ``correction_matrix_to_source_map``), and a
    NaN map would poison the batch.  Such sessions stay on the host route
    (the documented normal route — ineligible is not a failure).
    """
    for _path, estimate, _pattern in jobs:
        source_map = getattr(estimate, "source_map", None)
        if source_map is None:
            return False
        arr = np.asarray(source_map, dtype=np.float64)
        if arr.shape != (2, 3) or not bool(np.all(np.isfinite(arr))):
            return False
    return True


def _fused_source_bounds(
    source_maps: Sequence[np.ndarray],
    x_start: int,
    x_end: int,
    y_start: int,
    y_end: int,
    image_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Expanded source-tile bounds for the fused CUDA branch.

    Union of every frame's affine-mapped output-tile corners, padded and
    aligned to even extents (CFA class rows), clamped to the mosaic.
    Shared by the host fused branch and the PR1 device-warp path so both
    read identical source regions.

    Card 88 (S27-remainder): the pad policy is the SAME as
    ``_prepare_aligned_tile``'s — taps (2 low / 3 high) + the cosmetic
    halo (``_COSMETIC_HALO``, so every USED pixel's median support lies
    strictly inside the window and the repair never sees a clamped
    window edge) + the virtual-dither margin (``_virtual_dither_offset``
    moves samples by up to 1.125 px -> pad 2).  The old 2/3-only pad left
    the band/fused windows 2-4 px short of the per-tile route's: the
    cosmetic repair then depended on the band geometry, which is exactly
    the S27 mechanism — measured as 46.7k px of 24.9 M differing between
    `tile_mb` 64 and 16 on the star path (max 48.6 ADU).
    """
    pad_lo = 2 + _COSMETIC_HALO + 2
    pad_hi = 3 + _COSMETIC_HALO + 2
    output_corners = np.array(
        [
            [x_start, y_start, 1],
            [x_end - 1, y_start, 1],
            [x_start, y_end - 1, 1],
            [x_end - 1, y_end - 1, 1],
        ],
        dtype=np.float32,
    )
    all_source_corners = np.concatenate(
        [output_corners @ source_map.T for source_map in source_maps]
    )
    source_x_start = max(
        0, math.floor(float(all_source_corners[:, 0].min())) - pad_lo
    )
    source_x_start -= source_x_start % 2
    source_x_end = min(
        image_shape[1], math.ceil(float(all_source_corners[:, 0].max())) + pad_hi
    )
    if source_x_end < image_shape[1] and source_x_end % 2:
        source_x_end += 1
    source_y_start = max(
        0, math.floor(float(all_source_corners[:, 1].min())) - pad_lo
    )
    source_y_start -= source_y_start % 2
    source_y_end = min(
        image_shape[0], math.ceil(float(all_source_corners[:, 1].max())) + pad_hi
    )
    if source_y_end < image_shape[0] and source_y_end % 2:
        source_y_end += 1
    return source_x_start, source_x_end, source_y_start, source_y_end


def _warp_buffer_projected_bytes(n_frames: int, rows: int, cols: int) -> int:
    """Projected device working set for a buffered device-warp tile.

    The ``(N, rows, cols, 3)`` fp32 N-buffer plus the opt_wmean sort
    workspace profile (~5x the buffer: work/dev/clipped fp32 planes and
    float64 sums — card 39 §3.4).
    """
    return 6 * 4 * 3 * int(n_frames) * int(rows) * int(cols)


def _is_programming_error(exc: BaseException) -> bool:
    """True when ``exc`` denotes a bug or invalid input, not a backend failure.

    These always propagate: retrying them on another backend cannot help,
    and silently swallowing them would hide real errors.  Everything else
    raised while a CUDA backend is active is treated as a backend failure
    and degrades to the CPU path.
    """
    return isinstance(
        exc,
        (
            StackError,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            ArithmeticError,
            EOFError,
            LookupError,
            UnicodeError,
            NotImplementedError,
            AssertionError,
        ),
    )


_FRAME_REJECTION_FINITE_FRACTION = 0.95

#: Cosmetic-repair context halo (S27 root cause, card 61 §7): the repair
#: decision in :func:`astrostack.cosmetic.cosmetic_correction` runs on the
#: same-colour neighbour median over the 8 sites at ±2 mosaic px (K=8 in
#: ``cosmetic.py``).  Applied to a tile's source WINDOW it saw clamped
#: neighbours at the window border and repaired different pixels for
#: different tile geometries — the engine's tile non-invariance (S27: 1503
#: px, max 548 ADU) was this, not the warp.  Every source window for the
#: registered/CFA route therefore carries this halo, so the repair decision
#: is byte-identical to full-frame processing; the even snap below keeps the
#: Bayer phase.  Exposed for the tests that pin the radius to the kernel.
_COSMETIC_HALO = 2
_FRAME_REJECTION_SAMPLE_TARGET = 1_000_000
_FRAME_REJECTION_MIN_PIXELS = 1024
_OOM_MAX_HALVINGS = 4

# Conservative streaming working-set bound per output pixel-channel.
# ``TileStacker`` holds a float64 total + uint32 count (12 B), the moment
# variant a three-plane float64/float64/uint32 accumulator (20 B); the
# rest is headroom for the float32 input tile, the warp/read scratch and
# the uint8 output staging.  Tile sizing only needs an upper bound: 64 B
# keeps the peak well below --tile-mb for every combiner.
_STREAMING_TILE_BYTES_PER_PIXEL = 64

#: Buffered sigma-clip route gate (card 74 / Chronos D4).  The streaming
#: ``TileStacker`` drains the whole per-tile stream once per sigma-clip
#: pass (``sigma_iterations + 1`` drains = 4x read+debayer+warp of every
#: frame tile at the defaults — measured as the top engine wall cost:
#: 1564 s cumulative ``prepare_aligned_tile`` over a 124 s run, 4 drains
#: per tile).  The buffered mirror gathers the tile cube
#: (frame_count x tile_pixels x 4 B) once and is bit-identical (its
#: arithmetic mirror + ``tests/test_sigma_clip_route.py``).  2 GiB covers
#: the measured product class (20 frames x 24-tile grid = 0.38 GB per
#: tile) with 5x headroom; PROVISIONAL constant — flagged, its acceptance
#: is the card 74 run (20-frame Helix LP engine wall before/after).
#: Above the gate the historical streaming path stays (the 800-frame
#: sessions it was built for) and the chosen route is telemetry-stamped
#: (S31: decided ≠ silent).
SIGMA_CLIP_BUFFER_MAX_BYTES = 2 * 1024 ** 3


def _frame_rejection_reason(
    path: Path,
    shape: tuple[int, int],
    *,
    rgb_input: bool = False,
    data: np.ndarray | None = None,
    raw: np.ndarray | None = None,
) -> str | None:
    """Return why a frame is black/corrupt garbage, or None when usable.

    A frame is rejected when fewer than 95% of its samples are finite, or
    when a strided sample has zero variance AND zero median absolute
    deviation AND the constant value is black (zero). A legitimate
    low-noise bias frame keeps non-zero read-noise variance, and a
    non-black constant frame still carries signal, so neither is rejected;
    only an all-black constant (truncated or dead input) is garbage.
    Frames smaller than 32x32 are exempt: content statistics are not
    meaningful for tiny test or probe frames.

    ``data`` supplies the already-read frame (float32 mosaic, or the green
    plane for ``rgb_input``) and the identical banded rule then runs on
    in-memory slices with zero I/O — AP-21/C1b rides this on the E25 stats
    read (card 56); the values are byte-for-byte what the banded reads
    return, so verdicts cannot differ between the two routes.
    """
    height, width = shape
    if height * width < _FRAME_REJECTION_MIN_PIXELS:
        return None
    band_rows = max(1, (16 * 1024 * 1024) // max(1, width * 4))
    stride = max(
        1, int(math.sqrt(max(1.0, (height * width) / _FRAME_REJECTION_SAMPLE_TARGET)))
    )
    if (
        raw is not None
        and not rgb_input
        and isinstance(raw, np.ndarray)
        and raw.dtype == np.uint16
        and raw.shape == (height, width)
    ):
        # Unsigned 16-bit integer samples are 100% finite by construction;
        # checking only the strided sample avoids scanning 8.3M floats for NaN.
        sample_u16 = raw[::stride, ::stride]
        if sample_u16.size == 0:
            return None
        if int(sample_u16.max()) == 0 and int(sample_u16.min()) == 0:
            return "constant (all-black) frame"
        return None
    total = 0
    finite = 0
    sample_rows: list[np.ndarray] = []
    for y_start in range(0, height, band_rows):
        y_end = min(height, y_start + band_rows)
        tile = np.asarray(
            data[y_start:y_end]
            if data is not None
            else (
                read_rgb_channel(path, 1, y_start, y_end, 0, width)
                if rgb_input
                else _read_tile(path, y_start, y_end)
            ),
            dtype=np.float32,
        )
        finite += int(np.count_nonzero(np.isfinite(tile)))
        total += int(tile.size)
        sample_rows.append(tile[::stride, ::stride])
    if total == 0:
        return "empty frame"
    if finite / total < _FRAME_REJECTION_FINITE_FRACTION:
        return f"only {100.0 * finite / total:.1f}% finite pixels"
    sample = (
        np.concatenate([rows.ravel() for rows in sample_rows])
        if sample_rows
        else np.empty(0, dtype=np.float32)
    )
    if sample.size == 0:
        return None
    if float(np.var(sample)) == 0.0:
        median = float(np.median(sample))
        if (
            float(np.median(np.abs(sample - median))) == 0.0
            and median == 0.0
        ):
            return "constant (all-black) frame"
    return None


def screening_stats_for_path(path_str: str, want_warm: bool = True):
    """Process-pool worker (card 161b): the screening statistics for one file.

    The warm-flag statistics HOLD THE GIL (measured: 2 threads = 1 thread,
    0.58 s/frame serialised), so thread parallelism cannot carry them -- a
    process per frame is the honest fix without rewriting the kernel.  The
    worker reads its own bytes (one extra read per frame, parallel across
    processes) and returns the small result tuple.  Values identical by
    construction (same function, same array).
    """
    import numpy as _np
    from astropy.io import fits as _fits

    from astrostack.quality.auto_exclusion import ExclusionPolicy

    path = Path(path_str)
    raw = _np.asarray(_fits.getdata(path, memmap=False))
    data = _np.asarray(raw, dtype=_np.float32)
    try:
        from astrostack.fits_io import detect_cfa_pattern

        pat = detect_cfa_pattern(_fits.getheader(path))
    except Exception:
        pat = None
    return str(path), screening_stats_from_data(
        data, path, (data.shape[0], data.shape[1]),
        stat_policy=ExclusionPolicy(), cfa_pattern=pat,
        want_medians=True, want_warm=want_warm,
        want_class_mads=not want_warm, raw=raw,
    )


def screening_stats_from_data(
    data: np.ndarray,
    path: Path,
    shape: tuple[int, int],
    *,
    stat_policy=None,
    cfa_pattern: str | None = None,
    want_medians: bool = False,
    want_class_mads: bool = False,
    want_warm: bool = False,
    raw: "np.ndarray | None" = None,
):
    """The screening verdict + statistics for ONE frame's already-read bytes.

    Card 161 (user): one implementation shared by the engine's screening
    read and by any pass that ALREADY holds the frame (the quality gate's
    read) -- reusing those bytes is what drops the ramp_gate's 100 extra
    full-frame reads.  Values are identical to the screening route because
    the same functions see the same float32 array.

    ``raw`` (card 161b): the frame's ORIGINAL integer mosaic.  The
    median/MAD statistics are bit-identical on it (integer values promote
    losslessly; verified A/B: medians equal, warm flags array-equal) but run
    6.8x faster (warm_excess_flags 3494 -> 513 ms/frame -- measured: that one
    call was 96 % of the screening cost).  Always prefer it when at hand.

    Returns ``(reason, stat, medians, class_mads, warm_flags)``.
    """
    from astrostack.quality.auto_exclusion import frame_stats_from_data

    reason = _frame_rejection_reason(path, shape, data=data, raw=raw)
    stat_input = (
        raw
        if (
            raw is not None
            and isinstance(raw, np.ndarray)
            and raw.dtype == np.uint16
            and raw.shape == shape
        )
        else data
    )
    stat = (
        None
        if reason is not None
        else frame_stats_from_data(path, stat_input, stat_policy)
    )
    medians = None
    if want_medians and stat is not None and cfa_pattern is not None:
        medians = _cfa_class_medians(raw if raw is not None else data,
                                     cfa_pattern)
    class_mads = None
    warm_flags = None
    if want_warm and stat is not None:
        from astrostack.cosmetic import warm_excess_flags

        _mads_holder: dict = {}
        warm_flags = warm_excess_flags(
            raw if raw is not None else data,
            sigma=8.0, class_mads=None, class_mads_out=_mads_holder,
        )
        class_mads = _mads_holder.get("class_mads")
    elif want_class_mads and stat is not None:
        from astrostack.cosmetic import (
            _class_mads_from,
            _rust_class_mads,
            class_mads_device_module,
        )

        # Chronos H2: GIL-free Rust class_mads_cfa (O(N) counting histogram
        # on uint16 raw mosaics / select_nth_unstable on float32) eliminates
        # 15.6 GB of GPU uploads and synchronous .get() serialization.
        class_mads = _class_mads_from(
            raw if raw is not None else data,
            cp=None if _rust_class_mads() is not None else class_mads_device_module(),
        )
    return reason, stat, medians, class_mads, warm_flags


def _screen_frames(
    paths: Sequence[Path],
    shape: tuple[int, int],
    *,
    rgb_input: bool = False,
    stat_policy: "ExclusionPolicy | None" = None,
    workers: int | None = 1,
    cfa_patterns: dict[Path, str] | None = None,
    cfa_medians_out: dict[Path, dict[str, float]] | None = None,
    cosmetic_mads_out: dict[Path, np.ndarray] | None = None,
    warm_flags_out: dict[Path, np.ndarray] | None = None,
    precomputed: dict | None = None,
) -> tuple[list[tuple[Path, str]], dict[Path, "FrameStat"]]:
    """Black/corrupt screening riding ONE contiguous read per frame (C1b).

    AP-21 / card 56: with ``stat_policy`` set (auto-exclusion gate active)
    each frame is read exactly once (``read_tile(path, 0, height)``) and
    that array feeds BOTH the guard's statistics (the unchanged banded rule
    of :func:`_frame_rejection_reason` on in-memory slices) and the E25
    gate/normalize ``frame_stats_from_data`` — the gate's own whole-frame
    read is gone (Chronos law Đ4: one frame is read once, every statistic
    rides the same stream).  Per frame the verdict resolves BEFORE its stats
    are computed and the pass runs at the old screening pipeline position,
    so every later consumer sees the same frame lists and the registration
    reference stays the first *kept* frame (the two invariants of the fold).

    Without ``stat_policy`` (gate off), for ``rgb_input`` (the guard reads
    the green plane via ``read_rgb_channel``; ``read_tile`` section
    semantics differ on 3-D HDUs, so the gate keeps its own read there) and
    for tiny frames (below the 32x32 statistics floor) this degenerates to
    standalone ``_frame_rejection_reason`` screening with its banded reads.

    Returns ``(rejected, stats)``: ordered ``[(path, reason)]`` plus the
    kept paths' :class:`FrameStat` map (empty without ``stat_policy``).
    """
    height, width = shape
    rejected: list[tuple[Path, str]] = []
    stats: dict[Path, "FrameStat"] = {}
    if height * width < _FRAME_REJECTION_MIN_PIXELS:
        return rejected, stats
    # card 161 (user): stats already computed on bytes another pass held --
    # skip the extra full-frame read for those frames entirely.
    cached_paths = set((precomputed or {}).keys())
    if cached_paths:
        for _p in list(paths):
            _res = (precomputed or {}).get(_p)
            if _res is None:
                continue
            _reason, _stat, _med, _cm, _wf = _res
            if _reason is not None:
                rejected.append((_p, _reason))
            else:
                stats[_p] = _stat
                if cfa_medians_out is not None and _med is not None:
                    cfa_medians_out[_p] = _med
                if cosmetic_mads_out is not None and _cm is not None:
                    cosmetic_mads_out[_p] = _cm
                if warm_flags_out is not None and _wf is not None:
                    warm_flags_out[_p] = _wf
        paths = [p for p in paths if p not in cached_paths]
    if stat_policy is None:
        for path in paths:
            reason = _frame_rejection_reason(path, shape, rgb_input=rgb_input)
            if reason is not None:
                rejected.append((path, reason))
        return rejected, stats
    if rgb_input:
        from astrostack.quality.auto_exclusion import _frame_stat

        for path in paths:
            reason = _frame_rejection_reason(path, shape, rgb_input=True)
            if reason is not None:
                rejected.append((path, reason))
            else:
                stats[path] = _frame_stat(path, shape, stat_policy)
        return rejected, stats

    from astrostack.quality.auto_exclusion import frame_stats_from_data

    def _one(
        path: Path,
    ) -> tuple[Path, str | None, "FrameStat | None", dict[str, float] | None,
               np.ndarray | None]:
        data = _read_tile(path, 0, height)
        reason, stat, medians, class_mads, warm_flags = screening_stats_from_data(
            data, path, shape,
            stat_policy=stat_policy,
            cfa_pattern=(cfa_patterns or {}).get(path),
            want_medians=cfa_medians_out is not None,
            want_class_mads=cosmetic_mads_out is not None and warm_flags_out is None,
            want_warm=warm_flags_out is not None,
        )
        return path, reason, stat, medians, class_mads, warm_flags

    workers = workers if workers and workers > 0 else _cpu_worker_count()
    if len(paths) <= 1 or workers <= 1:
        results = [_one(path) for path in paths]
    else:
        with ThreadPoolExecutor(
            max_workers=min(workers, _OPEN_FITS_LIMIT.capacity)
        ) as pool:
            results = list(pool.map(_one, paths))
    for path, reason, stat, medians, class_mads, warm_flags in results:
        if reason is not None:
            rejected.append((path, reason))
        else:
            stats[path] = stat
            if cfa_medians_out is not None and medians is not None:
                cfa_medians_out[path] = medians
            if cosmetic_mads_out is not None and class_mads is not None:
                cosmetic_mads_out[path] = class_mads
            if warm_flags_out is not None and warm_flags is not None:
                warm_flags_out[path] = warm_flags
    return rejected, stats


def _bayer_pattern(path: Path, override: str | None = None) -> str | None:
    try:
        with open_fits(path, memmap=True) as hdus:
            return detect_cfa_pattern(
                hdus[0].header,
                override=override,
                image_shape=hdus[0].shape,
            )
    except (OSError, ValueError) as exc:
        raise StackError(f"Could not inspect Bayer metadata in {path}: {exc}") from exc


def _calibration_metadata(path: Path) -> tuple[str | None, bool | None, float | None]:
    try:
        with open_fits(path, memmap=True) as hdus:
            header = hdus[0].header
            calibration_type = header.get("CALTYPE")
            dark_bias_included = header.get("DBIASINC")
            exposure_value = next(
                (header[key] for key in ("EXPTIME", "EXPOSURE") if key in header),
                None,
            )
    except (OSError, ValueError) as exc:
        raise StackError(f"Could not inspect calibration metadata in {path}: {exc}") from exc

    exposure: float | None = None
    if exposure_value is not None:
        try:
            exposure = float(exposure_value)
        except (TypeError, ValueError) as exc:
            raise StackError(
                f"Exposure metadata in {path} is not numeric: {exposure_value!r}."
            ) from exc
        if not math.isfinite(exposure) or exposure <= 0:
            raise StackError(f"Exposure metadata in {path} must be positive.")

    return (
        None if calibration_type is None else str(calibration_type).strip().upper(),
        None if dark_bias_included is None else bool(dark_bias_included),
        exposure,
    )


def _device_cosmetic_enabled() -> bool:
    """Kill switch for the device cosmetic route (mirrors
    ``ASTROSTACK_WARP_DEVICE``): ``ASTROSTACK_COSMETIC_DEVICE=0`` forces
    the host recipe everywhere."""
    import os

    return os.environ.get("ASTROSTACK_COSMETIC_DEVICE", "").strip() not in {
        "0", "off", "false",
    }


def _registration_cosmetic_cp(use_gpu: bool):
    """CUDA module for the registration path's cosmetic (card 83), else None.

    The registration path (``read_green``) runs outside the engine's backend
    object, so it resolves the device module itself.  A missing/unusable CuPy
    is a correctness branch — the host recipe runs unchanged — never a
    failure (the same contract as every optional-GPU path).
    """
    if not use_gpu:
        return None
    try:
        import cupy
    except Exception:
        return None
    return cupy


def _cfa_gains_ride_enabled() -> bool:
    """Kill switch for the C2' gains fold (card 84): ``ASTROSTACK_CFA_GAINS_RIDE=0``
    forces the old standalone whole-frame re-read for the equalize_cfa
    gains (also the A/B arm for measuring the fold)."""
    import os

    return os.environ.get("ASTROSTACK_CFA_GAINS_RIDE", "").strip() not in {
        "0", "off", "false",
    }


def _cosmetic_tile(
    tile: np.ndarray,
    saturation_mask: np.ndarray | None,
    warm_fraction: float = 0.0,
    site_map: np.ndarray | None = None,
    *,
    backend: "CpuBackend | CudaBackend | None" = None,
    cp: object | None = None,
    class_mads: np.ndarray | None = None,
) -> np.ndarray:
    """Hot/warm-pixel cleanup on the calibrated CFA tile (pre-debayer).

    Hot pixels are single-site spikes: replacing them with the same-colour
    median here keeps one red-site defect from blooming into an RGB blob.
    ``warm_fraction`` additionally repairs thermally elevated sites using a
    frame-relative threshold (see ``cosmetic_correction``).  Saturated pixels
    are excluded (they are signal, not defects, and the saturation mask
    handles them separately).  ``cp`` lets a caller outside the engine
    backend (the registration path, card 83) supply the CUDA module directly;
    when ``None`` it is taken from ``backend``.

    Device route (card 75 / D3, 2026-11-19): the sorting-network twin
    (``_cosmetic_mosaic_batch_device`` — 190x measured per frame, card 42)
    replaces the host recipe on the CUDA backend when the call is in the
    twin's pinned domain (no ``site_map``, no saturation masking): the
    parity chain kernel == reference twin == ``cosmetic_correction`` is
    bitwise (``tests/test_cosmetic_kernel_parity.py``), so the route swap
    is pixel-identical by pinned contract.  Device failures fall back to
    the host recipe LOUDLY (one named stderr/telemetry event per run,
    doctrine 5 — never silently).  Measured here: the host cosmetic was
    236 s cumulative over a 72 s engine wall (500 window calls at
    0.47 s) — the top CPU cost of the tiled producer.
    """
    from astrostack.cosmetic import cosmetic_correction

    work = np.asarray(tile, dtype=np.float32)
    protect = None
    if saturation_mask is not None:
        protect = np.asarray(saturation_mask, dtype=bool)
        work = np.where(protect, np.nan, work)
    site = (None if site_map is None
            else np.where(protect, False, site_map) if protect is not None
            else site_map)
    if site is None and protect is None:
        if cp is None:
            cp = getattr(backend, "_cp", None)
        if cp is not None and _device_cosmetic_enabled():
            try:
                from astrostack.gpu.registration_gpu import (
                    _cosmetic_mosaic_batch_device,
                )

                dev = cp.asarray(work[None], dtype=cp.float32)
                fixed = cp.asnumpy(
                    _cosmetic_mosaic_batch_device(
                        cp, dev, warm_fraction,
                        class_mads=(
                            None if class_mads is None
                            else np.asarray(class_mads, dtype=np.float32)[None]
                        ),
                    )
                )[0]
                return fixed.astype(np.float32, copy=False)
            except (BackendError, RuntimeError, MemoryError, ValueError) as exc:
                global _COSMETIC_DEVICE_FALLBACKS
                _COSMETIC_DEVICE_FALLBACKS += 1
                if _COSMETIC_DEVICE_FALLBACKS == 1:
                    print(
                        f"astrostack: device cosmetic failed "
                        f"({type(exc).__name__}: {str(exc)[:80]}); using the "
                        "host recipe for the remaining tiles.",
                        file=sys.stderr,
                        flush=True,
                    )
                    _telemetry(
                        {
                            "event": "cosmetic_device_fallback",
                            "reason": f"{type(exc).__name__}: {str(exc)[:120]}",
                        },
                        None,
                    )
    corrected, _ = cosmetic_correction(
        work, sigma=8.0, warm_fraction=warm_fraction, site_map=site,
        class_mads=class_mads)
    if protect is not None:
        corrected = np.where(protect, tile, corrected)
    return corrected.astype(np.float32, copy=False)


_CFA_CLASS_LAYOUTS = {
    # Parity layout per astrostack.cfa.split_cfa_planes: (row parity,
    # col parity) -> offset of the class inside each 2x2 Bayer tile.
    "RGGB": {"R": (0, 0), "G1": (0, 1), "G2": (1, 0), "B": (1, 1)},
    "GRBG": {"G1": (0, 0), "R": (0, 1), "B": (1, 0), "G2": (1, 1)},
    "GBRG": {"G1": (0, 0), "B": (0, 1), "R": (1, 0), "G2": (1, 1)},
    "BGGR": {"B": (0, 0), "G1": (0, 1), "G2": (1, 0), "R": (1, 1)},
}


def _cfa_gains_from_medians(
    medians: dict[str, float],
    reference: str = "green",
) -> dict[str, float] | None:
    """Siril ``-equalize_cfa`` gain formula from per-class medians.

    ``gain[class] = reference_level / class_median`` with the reference
    level = mean of the two usable green class medians (``reference="green"``,
    the Siril default; ``"red"``/``"blue"`` select that single class).
    Guard rails (shared with :func:`_equalize_cfa_gains`): a class whose
    median is NaN/zero/negative keeps gain 1.  Returns ``None`` when no
    usable reference level exists, meaning "leave the frame unchanged" —
    never a silent zero gain.
    """
    if reference == "green":
        usable_green = [
            medians[name]
            for name in ("G1", "G2")
            if math.isfinite(medians[name])
        ]
        if not usable_green:
            return None
        target = sum(usable_green) / len(usable_green)
    elif reference in {"red", "blue"}:
        target = medians["R" if reference == "red" else "B"]
    else:
        raise StackError(f"Unknown CFA equalization reference: {reference!r}.")
    if not math.isfinite(target) or target <= 0.0:
        return None
    return {
        name: (
            float(target / level)
            if math.isfinite(level) and level > 0.0
            else 1.0
        )
        for name, level in medians.items()
    }


def _rust_quality_module():
    """Return ``astrostack_core_rs.quality`` when enabled and built, else None."""
    if os.environ.get("ASTROSTACK_DISABLE_RUST", "").strip().lower() in (
        "1", "true", "yes",
    ):
        return None
    try:
        import astrostack_core_rs  # type: ignore

        mod = getattr(astrostack_core_rs, "quality", None)
        if mod is not None:
            return mod
    except Exception:
        pass
    rs_py = Path(__file__).resolve().parents[2] / "rust" / "astrostack_core_rs" / "python"
    if rs_py.is_dir() and str(rs_py) not in sys.path:
        sys.path.append(str(rs_py))
        try:
            import astrostack_core_rs  # type: ignore

            return getattr(astrostack_core_rs, "quality", None)
        except Exception:
            return None
    return None


def _cfa_class_medians(mosaic: np.ndarray, pattern: str) -> dict[str, float]:
    """Per-Bayer-class medians of a raw mosaic (research 47 A3/R50).

    Each class is sampled at ``mosaic[dr::4, dc::4]`` — every 4th site of
    its parity plane (stride 4 keeps the site parity, ``dr + 4i ≡ dr mod
    2``), a 1/4-per-dimension downsample covering the WHOLE frame, the
    CFA analogue of the IKSS ``data[::4, ::4]`` sampling — so the medians
    describe the entire frame and the gains are frame-global, never
    tile-local (tile-local gains gave tile-grid colour steps and destroyed
    spatial channel structure).  Single shared implementation for the
    screening fold (C2', card 84 — computed on the C1b read's array, no
    re-read) and the standalone reader
    :func:`_estimate_frame_cfa_gains`; both see the same raw-mosaic
    pixels, so the values are bit-identical by construction.
    """
    canonical = str(pattern).strip().upper()
    if canonical not in _CFA_CLASS_LAYOUTS:
        raise StackError(f"Unknown Bayer pattern: {pattern!r}.")
    if isinstance(mosaic, np.ndarray) and mosaic.ndim == 2 and mosaic.size > 0:
        rs_mod = _rust_quality_module()
        if rs_mod is not None:
            vals = None
            if mosaic.dtype == np.uint16 and hasattr(rs_mod, "cfa_class_medians_u16"):
                vals = rs_mod.cfa_class_medians_u16(np.ascontiguousarray(mosaic))
            elif mosaic.dtype == np.float32 and hasattr(rs_mod, "cfa_class_medians_f32"):
                vals = rs_mod.cfa_class_medians_f32(np.ascontiguousarray(mosaic))
            if vals is not None:
                return {
                    name: float(vals[dr * 2 + dc])
                    for name, (dr, dc) in _CFA_CLASS_LAYOUTS[canonical].items()
                }
    medians: dict[str, float] = {}
    with warnings.catch_warnings():
        # An all-NaN class must degrade to gain 1, not raise.
        warnings.simplefilter("ignore", RuntimeWarning)
        for name, (dr, dc) in _CFA_CLASS_LAYOUTS[canonical].items():
            medians[name] = float(np.nanmedian(mosaic[dr::4, dc::4]))
    return medians


def _apply_cfa_gains_inplace(
    mosaic: np.ndarray,
    pattern: str | None,
    gains: dict[str, float] | None,
) -> None:
    """Apply precomputed per-class CFA gains to a raw mosaic, in place.

    ``gains`` comes from :func:`_cfa_gains_from_medians` (whole-frame
    per-frame estimates since research 47 A3/R50); ``None`` means the
    frame's reference was unusable and the mosaic stays unchanged.  Gains
    apply by site parity, so the caller's mosaic must share the frame's
    Bayer parity origin — every equalize_cfa route reads even-aligned
    source tiles, where tile-local parity equals mosaic parity.
    """
    if pattern is None or not gains:
        return
    canonical = str(pattern).strip().upper()
    if canonical not in _CFA_CLASS_LAYOUTS:
        raise StackError(f"Unknown Bayer pattern: {pattern!r}.")
    if mosaic.ndim != 2:
        raise StackError("CFA equalization requires a 2D mosaic.")
    for name, gain in gains.items():
        gain32 = np.float32(gain)
        if gain32 == np.float32(1.0):
            continue
        dr, dc = _CFA_CLASS_LAYOUTS[canonical][name]
        mosaic[dr::2, dc::2] *= gain32


def _apply_cfa_gains(
    mosaic: np.ndarray,
    pattern: str | None,
    gains: dict[str, float] | None,
) -> np.ndarray:
    """Copy of ``mosaic`` with per-class CFA gains applied (input untouched).

    Deterministic; the input mosaic is never modified; the result is
    float32.
    """
    out = np.array(mosaic, dtype=np.float32)
    _apply_cfa_gains_inplace(out, pattern, gains)
    return out


def _estimate_frame_cfa_gains(
    path: Path,
    pattern: str | None,
    shape: tuple[int, int],
    reference: str = "green",
    image_reader: Callable[[Path], np.ndarray] | None = None,
) -> dict[str, float] | None:
    """Whole-frame CFA class gains for one raw frame (research 47 A3/R50).

    Reads the full mosaic once and samples every 4th site of each Bayer
    parity class (``mosaic[dr::4, dc::4]`` — a 1/4-per-dimension downsample
    of that class's plane, the CFA analogue of the IKSS ``data[::4, ::4]``
    whole-frame sampling in :func:`_estimate_frame_normalization`) so the
    class medians — and therefore the gains — describe the ENTIRE frame.
    Estimating them from the tile currently being processed instead made
    the gains tile-dependent (a nebula corner vs a sky corner produced
    different gains per tile: tile-grid colour steps and destroyed spatial
    channel structure).  The gains are computed once per frame and applied
    to every tile of that frame via :func:`_apply_cfa_gains_inplace`.

    Formula and guard rails are exactly :func:`_equalize_cfa_gains`'s
    (``gain = reference_level / class_median``, green reference = mean of
    the two usable green class medians; NaN/zero/negative class medians
    keep gain 1).  Returns ``None`` when no usable reference exists —
    the caller leaves the frame unchanged.
    """
    if pattern is None:
        return None
    canonical = str(pattern).strip().upper()
    if canonical not in _CFA_CLASS_LAYOUTS:
        raise StackError(f"Unknown Bayer pattern: {pattern!r}.")
    mosaic_raw = image_reader(path) if image_reader is not None else _read_tile(path, 0, shape[0])
    mosaic = np.asarray(mosaic_raw, dtype=np.float32)
    height, width = mosaic.shape
    if height < 2 or width < 2:
        return None
    medians = _cfa_class_medians(mosaic, pattern)
    return _cfa_gains_from_medians(medians, reference)


def _equalize_cfa_gains(
    mosaic: np.ndarray,
    pattern: str | None,
    reference: str = "green",
) -> np.ndarray:
    """Siril ``calibrate -equalize_cfa`` parity for one raw mosaic array.

    Computes the median of each Bayer colour class on the given 2D mosaic
    (parity classes via the same convention as
    ``astrostack.cfa.split_cfa_planes``) and rescales every class by
    ``class_median_of_reference / class_median``, where the reference level
    is the green mean of the two green class medians (``reference="green"``,
    the Siril default; ``"red"``/``"blue"`` select that single class).

    R50 (research 47 §2.3): the stacking pipeline no longer calls this
    per tile — every route now estimates the gains ONCE per frame with
    :func:`_estimate_frame_cfa_gains` (whole-frame 1/4-downsampled class
    medians) and applies them with :func:`_apply_cfa_gains_inplace`.  This
    helper remains the reference "medians from the array you were given"
    implementation and the unit-test anchor for the gain formula.

    Deterministic; the input mosaic is never modified; the result is
    float32.  Guard rails: a class whose median is NaN/zero/negative gets
    gain 1 (a fully NaN reference leaves the frame unchanged; with one
    usable green class the reference falls back to that class's median).
    """
    out = np.array(mosaic, dtype=np.float32)
    if pattern is None:
        return out
    pattern = str(pattern).strip().upper()
    if pattern not in _CFA_CLASS_LAYOUTS:
        raise StackError(f"Unknown Bayer pattern: {pattern!r}.")
    if out.ndim != 2:
        raise StackError("CFA equalization requires a 2D mosaic.")
    height, width = out.shape
    if height < 2 or width < 2:
        return out
    # Medians come from the even-aligned part; the gains apply to the whole
    # mosaic by site parity (odd trailing rows/cols keep their parity).
    even = out[: height - height % 2, : width - width % 2]
    medians: dict[str, float] = {}
    with warnings.catch_warnings():
        # An all-NaN class must degrade to gain 1, not raise.
        warnings.simplefilter("ignore", RuntimeWarning)
        for name, (dr, dc) in _CFA_CLASS_LAYOUTS[pattern].items():
            medians[name] = float(np.nanmedian(even[dr::2, dc::2]))
    gains = _cfa_gains_from_medians(medians, reference)
    if gains is None:
        return out
    _apply_cfa_gains_inplace(out, pattern, gains)
    return out


def _lattice_registrations(paths, estimates, *, pattern, read_image):
    """Replace phase-correlation shifts with star-lattice matches (D8).

    Measured 2026-11-10 on the real Seestar frames: the phase path returns
    (0, 0) for 475/475 Eagle frames while the true dither has p50 43.7 px
    (79 % of frames wrong by >1 px, p50 error 39 px).  The lattice estimator —
    static-pattern subtraction, 6 sigma centroids, offset voting with a ratio
    test and a Huber fit — gives p50 error 0.13 px on the M42 set.  It is off
    by default while it is being validated on every field, and can be enabled
    with ``ASTROSTACK_REG=lattice``.
    """
    from astrostack.registration.lattice import (
        estimate_static_pattern, green_plane, match_to_reference,
    )

    try:
        fpn = estimate_static_pattern(paths)
    except Exception as exc:                      # noqa: BLE001 - loud fallback
        print(f"astrostack: lattice registration unavailable ({exc}); "
              "keeping phase-correlation shifts", file=sys.stderr, flush=True)
        return estimates

    def read_plane(path):
        return green_plane(read_image(path), pattern)

    fpn_plane = green_plane(fpn, pattern)
    reference = read_plane(paths[0]) - fpn_plane
    replaced = rejected = 0
    for index in range(1, len(paths)):
        moving = read_plane(paths[index]) - fpn_plane
        match = match_to_reference(reference, moving)
        if not match.usable:
            rejected += 1
            continue
        # match_to_reference answers in green-superpixel units; one superpixel
        # is two sensor pixels, so the map (consumed in sensor coordinates)
        # gets 2x while dx/dy keep the superpixel units used by the log.
        estimates[index] = RegistrationEstimate(
            source_map=((1.0, 0.0, match.dx * 2.0), (0.0, 1.0, match.dy * 2.0)),
            response=float(match.inliers),
            method="LATTICE",
            dx=match.dx,
            dy=match.dy,
        )
        replaced += 1
    if rejected:
        # A frame the lattice cannot match must NOT be stacked at the phase
        # answer ((0,0) on this data): 131 of 474 Eagle frames were like that
        # and they alone cost the master 53 % of its star peak (max ratio 0.47
        # against 0.92 for the frames around them).  Cull them from the stack.
        keep = [0] + [index for index in range(1, len(paths))
                      if estimates[index].method == "LATTICE"]
        print(f"astrostack: lattice registration culled {rejected} unmatched "
              f"frame(s); stacking {len(keep)} of {len(paths)}",
              file=sys.stderr, flush=True)
        paths[:] = [paths[index] for index in keep]
        estimates = [estimates[index] for index in keep]
    print(f"astrostack: lattice registration replaced {replaced} of "
          f"{len(paths) - 1} frames ({rejected} rejected)", file=sys.stderr,
          flush=True)
    return estimates


def _support_gate_translation(reference, moving, estimate, *, scale, name, tally):
    """Apply the card-48 star-support gate to one translation estimate.

    Thin engine-side wrapper: the arithmetic *and* the per-frame notices live in
    ``astrostack.registration.support.gate_translation_estimate``, which the
    fused/drizzle pre-pass calls with ``on_unreliable="raise"`` — one gate for
    every backend, so CPU and GPU cannot drift (doctrine #7).

    Policy here is ``"cull"``: the tiled stacker can still drop a frame from
    ``paths`` and keep stacking the rest (card 48 policy (a)); the drop itself
    happens in :func:`_cull_unsupported_frames`, once every estimate exists.
    """
    from astrostack.registration.support import gate_translation_estimate

    return gate_translation_estimate(
        reference, moving, estimate, scale=scale, name=name, tally=tally,
        on_unreliable="cull",
    )


# AP-6 auto switch (card 66): fraction of moving frames the star-support gate
# may mark "unreliable" before the session switches to the star model.  Source
# = the AP-6 acceptance criterion itself ("Helix 825 stride 25: tự đổi model,
# giữ ≥95% sao, không raise đột ngột"): at more than 5 % lost frames the
# retention budget is spent and the translation model is wrong for the
# session (card 48 session-scale zero-lag collapse).  Frame retention is the
# operational proxy for star retention — a culled frame deletes its own stars.
AUTO_STAR_SWITCH_FRACTION = 0.05


def _cull_unsupported_frames(paths, estimates, tally):
    """Refuse to stack frames the star-support gate could not place (card 48).

    Same mechanism the lattice guard already uses (see
    :func:`_lattice_registrations`): a frame that cannot be placed must not be
    stacked at a wrong shift, because a misaligned frame does not merely add
    noise — it deletes the stars of every other frame.
    """
    keep = [index for index, est in enumerate(estimates)
            if index == 0 or est.reg_state != "unreliable"]
    culled = len(estimates) - len(keep)
    if not culled:
        return estimates
    if len(keep) < 2:
        raise StackError(
            f"star-support registration gate refused all {culled} moving frame(s): "
            "no translation hypothesis pairs up stars on this session. This "
            "usually means rotation/exposure drift too large for a translation "
            "model — use --registration-model star (or a shorter session), or set "
            "ASTROSTACK_REG_GATE=off to stack unaligned knowingly."
        )
    tally["culled"] = int(tally.get("culled", 0)) + culled
    total = len(paths)
    paths[:] = [paths[index] for index in keep]
    print(
        f"astrostack: registration gate: culled {culled} unsupported frame(s); "
        f"stacking {len(keep)} of {total}",
        file=sys.stderr, flush=True,
    )
    return [estimates[index] for index in keep]


def _estimate_registrations(
    paths: Sequence[Path],
    shape: tuple[int, int],
    *,
    rgb_input: bool = False,
    model: str,
    saturation_limits: dict[Path, float],
    cfa_patterns: dict[Path, str],
    warm_fraction: float = 0.0,
    workers: int = 1,
    use_gpu: bool = False,
    min_quality: float = 0.25,
    cosmetic_mads_for: Callable[[Path], np.ndarray] | None = None,
    on_telemetry: Callable[[dict], None] | None = None,
    image_reader: Callable[[Path], np.ndarray] | None = None,
) -> list[RegistrationEstimate]:
    gate_tally: dict[str, int] = {}

    def read_green(path: Path) -> np.ndarray:
        if rgb_input:
            return read_rgb_channel(path, 1, 0, shape[0], 0, shape[1])
        mosaic_raw = (
            image_reader(path)
            if image_reader is not None
            else _read_image(path, shape)
        )
        from astrostack.cosmetic import _class_mads_from

        pat = cfa_patterns[path]
        class_mads = (
            cosmetic_mads_for(path)
            if cosmetic_mads_for is not None
            else _class_mads_from(mosaic_raw)
        )
        rs_mod = _rust_quality_module()
        if (
            rs_mod is not None
            and isinstance(mosaic_raw, np.ndarray)
            and mosaic_raw.ndim == 2
            and mosaic_raw.shape[0] % 2 == 0
            and mosaic_raw.shape[1] % 2 == 0
            and str(pat).strip().upper() in ("GRBG", "RGGB", "BGGR", "GBRG")
        ):
            mads4 = [float(x) for x in np.asarray(class_mads, dtype=np.float32).ravel()[:4]]
            sat_lim = float(saturation_limits[path]) if path in saturation_limits else None
            if mosaic_raw.dtype == np.uint16 and hasattr(rs_mod, "grbg_clean_green_superpixels_u16"):
                return rs_mod.grbg_clean_green_superpixels_u16(
                    np.ascontiguousarray(mosaic_raw),
                    pat,
                    mads4,
                    float(warm_fraction),
                    sat_lim,
                )
            if mosaic_raw.dtype == np.float32 and hasattr(rs_mod, "grbg_clean_green_superpixels_f32"):
                return rs_mod.grbg_clean_green_superpixels_f32(
                    np.ascontiguousarray(mosaic_raw),
                    pat,
                    mads4,
                    float(warm_fraction),
                    sat_lim,
                )

        mosaic = convert_pattern_to_grbg(np.asarray(mosaic_raw, dtype=np.float32), pat)

        # Hot/warm pixels are single-site spikes: mask them BEFORE the
        # superpixel average so one red-site hot pixel cannot poison a whole
        # green pair and drag phase correlation.  The stack itself runs the
        # same filter again per tile (safety net if registration used a
        # different path).  Card 83: the same pinned recipe as the tiled
        # route (``_cosmetic_tile``, sigma fixed at 8.0) so the device twin
        # covers it too — the call site is bit-exact against
        # ``cosmetic_correction(mosaic, sigma=8.0, warm_fraction=…)`` and the
        # swap is pinned by test.
        mosaic = _cosmetic_tile(
            mosaic, None, warm_fraction,
            cp=_registration_cosmetic_cp(use_gpu),
            # Cards 89/90: whole-frame colour-class floors — shared with
            # the engine's per-frame cache when the caller supplies the
            # provider (ONE computation per frame per run), else computed
            # from this full-frame mosaic directly.  Geometry-free either
            # way.
            class_mads=class_mads,
        )
        if path in saturation_limits:
            valid = np.isfinite(mosaic) & (mosaic < saturation_limits[path])
            return grbg_green_superpixels(mosaic, valid)
        return grbg_green_superpixels(mosaic)

    reference_cache: list[np.ndarray] = []

    def get_reference() -> np.ndarray:
        # Read and prep the reference only when a CPU estimate needs it: the
        # GPU fast path prepares the reference on the device instead.
        if not reference_cache:
            reference_cache.append(read_green(paths[0]))
        return reference_cache[0]

    reference_stars_cache: list = []

    def get_reference_stars() -> list:
        # The star-support guard needs the reference star list once per
        # estimate; detect it lazily and reuse across frames.
        if not reference_stars_cache:
            from astrostack.registration.star_alignment import detect_stars

            reference_stars_cache.append(detect_stars(get_reference()))
        return reference_stars_cache[0]


    estimates = [
        RegistrationEstimate(
            source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            response=1.0,
            method="IDENTITY",
            dx=0.0,
            dy=0.0,
        )
    ]
    def estimate_path(path: Path) -> tuple[Path, RegistrationEstimate]:
        moving = read_green(path)
        reference = get_reference()
        if model == "star":
            # Reuse the mature star ladder (triangle match + RANSAC +
            # inlier-support/rotation gates) instead of a second, weaker
            # implementation.  ``transform_matrix`` is the mov->ref CORRECTION
            # (``compute_affine_transform`` fits moving points onto reference
            # points; synthetic control 2026-11-13: translation t = -d for a
            # known displacement d).  The tile/fused warps consume a ref->mov
            # sampling map, so the source_map is the INVERSE of that matrix
            # (``correction_matrix_to_source_map``).
            from astrostack.registration.pipeline import (
                affine_star_support,
                correction_matrix_to_source_map,
                register_images,
            )
            from astrostack.registration.star_alignment import detect_stars

            try:
                result = register_images(
                    reference,
                    moving,
                    method="star",
                    return_matrix=True,
                    downscale_for_estimation=1,
                    warp=False,
                )
                matrix = result.transform_matrix
                confidence = result.confidence
            except Exception:
                matrix = None
                confidence = 0.0
            scale = 1.0 if rgb_input else 2.0
            # Phase translation is the usual anchor.  A star-triangle fit
            # on a sparse/aliased field can be self-consistent but wrong
            # (observed -61 px jumps on NGC7293); reject a star solution
            # whose implied source-map translation (a full-res displacement)
            # disagrees with the phase displacement by more than 5 px —
            # UNLESS the matrix is confirmed by real star support, because
            # phase itself degenerates on AI-denoised CFA frames: the static
            # sensor pattern wins the zero-lag correlation and the estimator
            # returns ~(0,0) while the true dither is tens of px (measured
            # 2026-11-13, diag_guard_reject_20261113: 681/780 frames
            # phase=(0,0) with 0-4% star support, real matrices 53-54%).
            # The two-key guard accepts on (phase agreement) OR (star
            # support): an aliased wrong matrix has few supporting stars,
            # a real matrix has many, whichever way phase leans.
            source_map = None
            if matrix is not None:
                try:
                    source_map = correction_matrix_to_source_map(matrix, scale)
                except StackError as exc:
                    print(
                        f"astrostack: notice: star affine on {path.name} "
                        f"unusable ({exc}); using phase translation.",
                        file=sys.stderr,
                        flush=True,
                    )
            phase = None
            agree = False
            if source_map is not None:
                star_dx = float(source_map[0][2])
                star_dy = float(source_map[1][2])
                sm_sp = np.asarray(source_map, dtype=np.float64).copy()
                sm_sp[:, 2] /= scale
                rot_deg = float(np.degrees(np.arctan2(sm_sp[1, 0], sm_sp[0, 0])))
                n_pairs, frac = affine_star_support(
                    get_reference_stars(), detect_stars(moving), sm_sp
                )
                # Fast star-support confirmation first: when >= 6 stars and
                # >= 25% support already confirm the affine matrix, skip the
                # expensive phase FFT correlation (~90 ms/frame).
                if n_pairs >= 6 and frac >= 0.25:
                    agree = True
                elif abs(rot_deg) > 2.0:
                    # Translation-only phase FFT breaks under >2 deg field
                    # rotation, and source_map[:, 2] is the (0,0) corner shift
                    # (~1400 px under 60 deg rotation). Accept rotated fits with
                    # >=4 sub-pixel inliers rather than bogus corner vs phase diff.
                    if n_pairs >= 4:
                        agree = True
                    else:
                        source_map = None
                        confidence = 0.0
                        print(
                            f"astrostack: notice: rotated star affine on {path.name} "
                            f"(rot={rot_deg:.1f} deg) has low support "
                            f"({n_pairs} stars, {frac * 100:.1f}%); using phase translation.",
                            file=sys.stderr,
                            flush=True,
                        )
                else:
                    h_sp, w_sp = reference.shape[:2]
                    cx, cy = 0.5 * float(w_sp), 0.5 * float(h_sp)
                    center_dx = float(
                        (sm_sp[0, 0] * cx + sm_sp[0, 1] * cy + sm_sp[0, 2] - cx) * scale
                    )
                    center_dy = float(
                        (sm_sp[1, 0] * cx + sm_sp[1, 1] * cy + sm_sp[1, 2] - cy) * scale
                    )
                    phase = estimate_translation_hierarchical(reference, moving)
                    gated_phase, _ = _support_gate_translation(
                        reference,
                        moving,
                        RegistrationEstimate(
                            source_map=(
                                (1.0, 0.0, phase.dx * scale),
                                (0.0, 1.0, phase.dy * scale),
                            ),
                            response=phase.response,
                            method="PHASE_FALLBACK",
                            dx=phase.dx,
                            dy=phase.dy,
                        ),
                        scale=scale,
                        name=path.name,
                        tally=None,
                    )
                    phase_dx = float(gated_phase.source_map[0][2])
                    phase_dy = float(gated_phase.source_map[1][2])
                    diff_px = float(np.hypot(center_dx - phase_dx, center_dy - phase_dy))
                    if gated_phase.reg_state == "unreliable" and (
                        n_pairs >= 4 or (diff_px <= 5.0 and confidence >= 0.5)
                    ):
                        # Phase collapsed and could not place stars; keep star
                        # fit when confirmed by >=4 star pairs or a high-confidence
                        # fit that matches the displacement.
                        agree = True
                    elif gated_phase.reg_state != "unreliable" and diff_px <= 5.0:
                        agree = True
                    else:
                        source_map = None
                        confidence = 0.0
                        reason_msg = (
                            f"disagrees with phase by {diff_px:.1f} px"
                            if gated_phase.reg_state != "unreliable"
                            else f"unverified against collapsed phase ({n_pairs} star pairs)"
                        )
                        print(
                            f"astrostack: notice: star affine on {path.name} "
                            f"{reason_msg}; using phase translation.",
                            file=sys.stderr,
                            flush=True,
                        )
            if source_map is None:
                if phase is None:
                    phase = estimate_translation_hierarchical(reference, moving)
                # Star-poor/ambiguous frame: phase translation is the loud
                # fallback; pass it through the same card-48 star-support gate
                # as ``model="translation"`` so a degenerate (0, 0) or bogus
                # off-target peak (+443, -659) is repaired or culled instead of
                # warping an unaligned frame (and cropping the stack) blindly.
                estimate = RegistrationEstimate(
                    source_map=(
                        (1.0, 0.0, phase.dx * scale),
                        (0.0, 1.0, phase.dy * scale),
                    ),
                    response=phase.response,
                    method="PHASE_FALLBACK",
                    dx=phase.dx,
                    dy=phase.dy,
                )
                print(
                    f"astrostack: notice: star registration failed on "
                    f"{path.name}; falling back to phase translation.",
                    file=sys.stderr,
                    flush=True,
                )
                estimate, _ = _support_gate_translation(
                    reference, moving, estimate,
                    scale=scale, name=path.name, tally=gate_tally,
                )
            else:
                estimate = RegistrationEstimate(
                    source_map=source_map,
                    response=float(confidence),
                    method="STAR",
                    # dx/dy stay in superpixel units like the other branches
                    # (telemetry consumers at REGDX/log lines).
                    dx=star_dx / scale,
                    dy=star_dy / scale,
                )
            return path, estimate
        if model == "similarity":
            estimate = estimate_similarity(
                reference,
                moving,
                reference_valid=np.isfinite(reference),
                moving_valid=np.isfinite(moving),
            )
        else:
            raw = estimate_translation_hierarchical(reference, moving)
            # estimate_translation reports in superpixel (array) units; the
            # registration source map is consumed in full-resolution sensor
            # coordinates, so scale the translational part by 2 (audit B-P1).
            raw_scale = 1.0 if rgb_input else 2.0
            estimate = RegistrationEstimate(
                source_map=(
                    (1.0, 0.0, raw.dx * raw_scale),
                    (0.0, 1.0, raw.dy * raw_scale),
                ),
                response=raw.response,
                method=raw.method,
                dx=raw.dx,
                dy=raw.dy,
            )
            # Card 48: a phase answer that pairs no stars is a static-pattern
            # collapse, not a measurement.  Arbitrate it against the star
            # evidence before it can reach the stacker.
            estimate, _ = _support_gate_translation(
                reference, moving, estimate,
                scale=raw_scale, name=path.name, tally=gate_tally,
            )
        return path, estimate

    pending = paths[1:]
    results: list[tuple[Path, RegistrationEstimate]] | None = None
    if (
        use_gpu
        and not rgb_input
        and model == "translation"
        and pending
        and shape[0] * shape[1] >= 2_000_000
        and os.environ.get("ASTROSTACK_REG_DEVICE", "").strip().lower() != "cpu"
    ):
        try:
            from astrostack.gpu.registration_gpu import (
                phase_translation_batch,
                prepare_registration_luminance,
                registration_batch_size,
            )

            def read_mosaic(path: Path) -> np.ndarray:
                if image_reader is not None:
                    return np.asarray(image_reader(path), dtype=np.float32)
                return _read_image(path, shape)

            def prep_luminance(
                frame_paths: list[Path], mosaics: list[np.ndarray]
            ) -> np.ndarray:
                return prepare_registration_luminance(
                    mosaics,
                    patterns=[cfa_patterns[path] for path in frame_paths],
                    saturation_limits=[
                        saturation_limits.get(path) for path in frame_paths
                    ],
                    warm_fraction=warm_fraction,
                )

            # Fast path: batch-read the raw mosaics through the shared FITS
            # handle budget, upload each batch once, and run pattern
            # conversion + cosmetic repair + green-superpixel averaging on the
            # device.  Only the quarter-sample luminance reaches the host for
            # the (unchanged) batched cuFFT correlation, so the per-frame CPU
            # convert/cosmetic/superpixel work that dominated this phase is
            # gone.  Batch size adapts to free VRAM; the CPU prep path below
            # remains the fallback for any GPU failure.
            batch_size = registration_batch_size(shape)
            reference_prepared = prep_luminance(
                [paths[0]], [read_mosaic(paths[0])]
            )[0]
            gpu_results = []
            for start in range(0, len(pending), batch_size):
                batch_paths = pending[start:start + batch_size]
                if workers > 1:
                    with ThreadPoolExecutor(
                        max_workers=min(workers, len(batch_paths), _OPEN_FITS_LIMIT.capacity)
                    ) as executor:
                        batch_mosaics = list(executor.map(read_mosaic, batch_paths))
                else:
                    batch_mosaics = [read_mosaic(path) for path in batch_paths]
                batch_prepared = prep_luminance(batch_paths, batch_mosaics)
                translations = phase_translation_batch(
                    reference_prepared, batch_prepared
                )
                # A static sensor pattern correlates at zero lag far above the
                # dithered sky (measured 0.25 vs 0.010), so the GPU phase
                # estimate reports (0, 0) for frames that really moved 15-60
                # px; stacking those unaligned erases every star.  Cross-check
                # each frame against the star map (static-pattern immune) and
                # keep the GPU answer when the two agree within 1 px.
                # Parity-first: the CPU hierarchical path does NOT apply
                # the star-map override, so the GPU path must not either.
                # The guard was added for the Eagle static-pattern case but
                # it can pick a wrong star-map candidate on dense fields
                # (measured 37.9 px disagreement on NGC7293).  Opt back in
                # with ASTROSTACK_STAR_GUARD=1 once the CPU path has the
                # same guard and both are parity-tested.
                # Parity-first (card 48 §8): this legacy env guard predates the
                # star-support gate and trusts a single star-map answer.  The
                # default gate now arbitrates BOTH backends by measured support
                # (registration.support), so this path is kept only for A/B.
                if os.environ.get("ASTROSTACK_STAR_GUARD", "").strip().lower() in {
                    "1", "true", "on", "yes"
                }:
                    translations = [
                        (*prefer_star_shift(reference_prepared, prepared, dx, dy),
                         response)
                        for (dx, dy, response), prepared
                        in zip(translations, batch_prepared)
                    ]
                for path, (dx, dy, response), prepared in zip(
                    batch_paths, translations, batch_prepared
                ):
                    estimate = RegistrationEstimate(
                        source_map=(
                            (1.0, 0.0, dx * 2.0),
                            (0.0, 1.0, dy * 2.0),
                        ),
                        response=response,
                        method="PHASE",
                        dx=dx,
                        dy=dy,
                    )
                    # Same gate as the CPU path, on the same host green planes
                    # that prepare_registration_luminance downloaded: one
                    # implementation, both backends (doctrine #7 + card 48).
                    estimate, _ = _support_gate_translation(
                        reference_prepared, prepared, estimate,
                        scale=2.0, name=path.name, tally=gate_tally,
                    )
                    gpu_results.append((path, estimate))
            results = gpu_results
        except Exception as exc:
            print(
                f"astrostack: GPU phase registration failed ({exc}); "
                "falling back to CPU registration.",
                file=sys.stderr,
                flush=True,
            )
    if results is None:
        if pending:
            reference = get_reference()
            cpu_workers = min(workers, _REGISTRATION_CPU_MAX_WORKERS)
            if cpu_workers > 1:
                with ThreadPoolExecutor(max_workers=min(cpu_workers, _OPEN_FITS_LIMIT.capacity)) as executor:
                    results = list(executor.map(estimate_path, pending))
            else:
                results = [estimate_path(path) for path in pending]
        else:
            results = []
    for path, estimate in results:
        estimates.append(estimate)
        print(
            f"Registration {path.name} ({estimate.method}): "
            f"dx={estimate.dx:.3f}, dy={estimate.dy:.3f}, "
            f"quality={estimate.response:.3f}",
            flush=True,
        )
    if model == "translation" and gate_tally:
        # AP-6 auto switch (card 66): when the star-support gate marks more
        # than AUTO_STAR_SWITCH_FRACTION of the moving frames unreliable, the
        # translation model is wrong for this session (card 48's session-scale
        # zero-lag collapse).  Re-estimate the whole pre-pass with the STAR
        # model INSTEAD of culling the session down or raising below 2 frames:
        # one pre-pass, one model, no sudden raise.  The header then derives
        # REGMODEL=AUTO->STAR from the estimates (S31: describe the pixels).
        moving_n = max(len(paths) - 1, 1)
        unreliable = int(gate_tally.get("unreliable", 0))
        if unreliable / moving_n > AUTO_STAR_SWITCH_FRACTION:
            print(
                f"astrostack: registration gate marked {unreliable}/{moving_n} "
                f"frames unreliable > {AUTO_STAR_SWITCH_FRACTION:.0%}; "
                "auto-switching the session to the star model (AP-6)",
                file=sys.stderr, flush=True,
            )
            gate_tally["model_switch"] = "star"
            if on_telemetry is not None:
                on_telemetry({"event": "registration_support", **gate_tally})
            return _estimate_registrations(
                paths, shape,
                rgb_input=rgb_input, model="star",
                saturation_limits=saturation_limits,
                cfa_patterns=cfa_patterns,
                warm_fraction=warm_fraction,
                workers=workers, use_gpu=use_gpu,
                on_telemetry=on_telemetry,
            )
        estimates = _cull_unsupported_frames(paths, estimates, gate_tally)
        if on_telemetry is not None:
            on_telemetry({"event": "registration_support", **gate_tally})
        print(
            "astrostack: registration star-support gate (card 48): "
            + ", ".join(f"{key}={value}" for key, value in sorted(gate_tally.items())),
            file=sys.stderr, flush=True,
        )
    elif model == "star" and gate_tally:
        estimates = _cull_unsupported_frames(paths, estimates, gate_tally)
        if on_telemetry is not None:
            on_telemetry({"event": "registration_support", **gate_tally})
        print(
            "astrostack: registration star-support gate (star PHASE_FALLBACK, card 48): "
            + ", ".join(f"{key}={value}" for key, value in sorted(gate_tally.items())),
            file=sys.stderr, flush=True,
        )
    if (os.environ.get("ASTROSTACK_REG", "").strip().lower() == "lattice"
            and not rgb_input
            and model == "translation" and len(paths) >= 20):
        estimates = _lattice_registrations(
            paths, estimates,
            pattern=(cfa_patterns.get(paths[0]) or "GRBG"),
            read_image=(
                (lambda path: np.asarray(image_reader(path), dtype=np.float32))
                if image_reader is not None
                else (lambda path: _read_image(path, shape))
            ),
        )
    if model == "similarity" and min_quality > 0.0 and results:
        # Registration quality guard (v11 finding): ECC confidence is the
        # fraction of variance ECC could explain; on the real Seestar run it
        # averaged ~0.134 — the affine fit was matching noise, not stars.
        # When the mean quality falls below the threshold, redo the whole
        # pre-pass with the robust translation path (GPU batched phase
        # correlation when available, CPU phase correlation otherwise).
        mean_quality = float(
            np.mean([estimate.response for _path, estimate in results])
        )
        if math.isfinite(mean_quality) and mean_quality < min_quality:
            print(
                f"astrostack: notice: registration quality {mean_quality:.3f} "
                f"below {min_quality:.2f}; falling back to translation",
                file=sys.stderr,
                flush=True,
            )
            return _estimate_registrations(
                paths,
                shape,
                rgb_input=rgb_input,
                model="translation",
                saturation_limits=saturation_limits,
                cfa_patterns=cfa_patterns,
                warm_fraction=warm_fraction,
                workers=workers,
                use_gpu=use_gpu,
                cosmetic_mads_for=cosmetic_mads_for,
                on_telemetry=on_telemetry,
                image_reader=image_reader,
            )
    return estimates


def _device_warp_enabled() -> bool:
    """Master warp kill-switch: device Keys warp ON unless disabled.

    ``ASTROSTACK_WARP_DEVICE`` in {0, false, off, no} disables every device
    warp route (the semi-fused band, the fused fallback branch and the
    per-frame tile route) while the rest of the GPU stack (batch prep,
    calibration, cosmetic, combiners, registration) stays enabled.
    """
    return (
        os.environ.get("ASTROSTACK_WARP_DEVICE", "1").strip().lower()
        not in ("0", "false", "off", "no")
    )


@_hot_wrap("warp_cpu")
def _keys_remap_channel(
    values: np.ndarray,
    finite: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
) -> np.ndarray:
    """One Keys-cubic two-remap channel (the CPU reference warp contract).

    Master warp contract ``keys-cubic-a=-0.75`` == ``cv2.INTER_CUBIC``
    (card 39 §1, cv2 5.0.0-measured): finite-mask numerator/denominator
    two-remap, ``weights > 0`` rule — the exact chain the NVRTC kernel
    parity tests pin (tests/test_fused_warp_parity.py).
    """
    numerator = cv2.remap(
        np.where(finite, values, 0.0),
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    weights = cv2.remap(
        finite.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.where(
        weights > 0, numerator / np.where(weights > 0, weights, 1), np.nan
    )


def _warp_tile_rgb_keys(
    backend: CpuBackend | CudaBackend,
    rgb_source: np.ndarray,
    source_map: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    *,
    x_start: int,
    y_start: int,
    off_x: int,
    off_y: int,
    frame_dither: tuple[float, float] | None = None,
    clamp_bounds: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Keys-contract registration resample of one host RGB tile (PR4+5).

    Device route: single-frame NVRTC Keys kernel via
    :meth:`CudaBackend.warp_device_batch` when the backend owns a device
    context and the kill switch is off — the in-kernel affine map from
    ``source_map`` is bit-identical to the host ``map_x``/``map_y`` built
    here (same fp32 rounding order, PR1 §3.3).  Host route: the same
    kernel ``cv2.INTER_CUBIC`` evaluates.  Device failures propagate loud
    to the band fallback machinery (doctrine 5) — never swallowed here.
    Supersedes the retired B-spline ``remap_rgb`` route (digest 34
    contract C4; deliberate contract change, telemetry
    ``warp_contract_unified``).  Dither-free by design (the per-frame
    route never applies the virtual dither).
    """
    cp = getattr(backend, "_cp", None)
    acoeffs = np.zeros((1, 8), dtype=np.float32)
    acoeffs[0, :6] = np.asarray(source_map, dtype=np.float32).reshape(6)
    if frame_dither is not None:
        acoeffs[0, 6] = np.float32(frame_dither[0])
        acoeffs[0, 7] = np.float32(frame_dither[1])
    if cp is not None and _device_warp_enabled():
        src_dev = cp.asarray(
            np.ascontiguousarray(rgb_source[None]), dtype=cp.float32
        )
        out_dev = backend.warp_device_batch(
            src_dev,
            acoeffs,
            out_shape=tuple(map_x.shape),
            x_start=x_start,
            y_start=y_start,
            off_x=off_x,
            off_y=off_y,
            clamp_bounds=clamp_bounds,
        )
        return cp.asnumpy(out_dev)[0]
    # Loud CPU fallback = the CANONICAL warp contract (card 75 s3): routing
    # through ``_cpu_keys_warp_batch`` keeps the fallback within contract by
    # construction and applies ``frame_dither`` + ``clamp_bounds`` identically
    # to the device path (card 165 anomaly fix).
    return _cpu_keys_warp_batch(
        np.ascontiguousarray(rgb_source[None]),
        acoeffs,
        out_shape=tuple(map_x.shape),
        x_start=x_start,
        y_start=y_start,
        off_x=off_x,
        off_y=off_y,
        clamp_bounds=clamp_bounds,
    )[0]


@_hot_wrap("warp_cpu")
def _cpu_keys_warp_batch(
    rgb_batch: np.ndarray,
    acoeffs: np.ndarray,
    *,
    out_shape: tuple[int, int],
    x_start: int,
    y_start: int,
    off_x: int,
    off_y: int,
    clamp_bounds: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """Host Keys two-remap warp of a device-prepped RGB batch.

    Loud-fallback CPU reference of the master warp contract (the exact
    chain ``_host_cv2_reference`` in tests/test_fused_warp_parity.py
    pins): per-frame affine map (+ the ``np.clip``-ed virtual-dither
    offsets, replicating the kernel's clamp semantics), finite-mask
    numerator/denominator two-remap per channel, centre-out-of-bounds
    -> NaN.  Replaces the retired B-spline ``fused_grbg_batch`` warp.
    """
    out_h, out_w = (int(out_shape[0]), int(out_shape[1]))
    output_x, output_y = np.meshgrid(
        np.arange(x_start, x_start + out_w, dtype=np.float32),
        np.arange(y_start, y_start + out_h, dtype=np.float32),
    )
    cl = clamp_bounds if clamp_bounds is not None else (0.0, 0.0, 0.0, 0.0)
    processed = np.empty(
        (len(rgb_batch), out_h, out_w, 3), dtype=np.float32
    )
    for frame_index, acoeff in enumerate(acoeffs):
        map_x = (
            acoeff[0] * output_x + acoeff[1] * output_y
            + acoeff[2] - np.float32(off_x)
        )
        map_y = (
            acoeff[3] * output_x + acoeff[4] * output_y
            + acoeff[5] - np.float32(off_y)
        )
        if acoeff[6] != 0.0 or acoeff[7] != 0.0:
            map_x = np.clip(map_x + acoeff[6], cl[0], cl[1])
            map_y = np.clip(map_y + acoeff[7], cl[2], cl[3])
        rgb = rgb_batch[frame_index]
        finite = np.isfinite(rgb)
        for channel in range(3):
            processed[frame_index, :, :, channel] = _keys_remap_channel(
                rgb[:, :, channel], finite[:, :, channel], map_x, map_y
            )
        valid = (
            (map_x >= 0) & (map_x <= rgb.shape[1] - 1)
            & (map_y >= 0) & (map_y <= rgb.shape[0] - 1)
        )
        processed[frame_index][~valid] = np.nan
    return processed


def _prepare_aligned_tile(
    path: Path,
    estimate: RegistrationEstimate,
    y_start: int,
    y_end: int,
    x_start: int,
    x_end: int,
    image_shape: tuple[int, int],
    *,
    backend: CpuBackend | CudaBackend,
    masters: dict[str, Path | None],
    dark_bias_subtracted: bool,
    flat_mean: float | None,
    reject_saturated: bool,
    saturation_limit: float | None,
    saturation_counts: dict[Path, int] | None,
    register_grbg: bool,
    cfa_pattern: str | None,
    rgb_input: bool = False,
    warm_fraction: float = 0.0,
    warm_site_map: np.ndarray | None = None,
    dark_scale: float | Callable[[Path], float] = 1.0,
    equalize_cfa: bool = False,
    cfa_gains_for: Callable[[Path, str | None], dict[str, float] | None]
    | None = None,
    cosmetic_mads_for: Callable[[Path], np.ndarray] | None = None,
    frame_dither: tuple[float, float] | None = None,
    region_reader: Callable[..., np.ndarray] | None = None,
) -> np.ndarray:
    height, width = image_shape
    output_region = TileRegion(image_shape, y_start, y_end, x_start, x_end)
    if register_grbg or rgb_input:
        source_map = np.asarray(estimate.source_map, dtype=np.float32)
        output_corners = np.array(
            [
                [x_start, y_start, 1],
                [x_end - 1, y_start, 1],
                [x_start, y_end - 1, 1],
                [x_end - 1, y_end - 1, 1],
            ],
            dtype=np.float32,
        )
        source_corners = output_corners @ source_map.T
        if frame_dither is not None:
            # The dither shifts sampling by up to +/-1.125 px; the source
            # crop must include it or tile boundaries lose the shifted taps
            # (full-vs-tiled seam, caught by the tile-boundary test).
            source_corners[:, 0] += np.float32(frame_dither[0])
            source_corners[:, 1] += np.float32(frame_dither[1])
        min_source_x = float(np.min(source_corners[:, 0]))
        max_source_x = float(np.max(source_corners[:, 0]))
        min_source_y = float(np.min(source_corners[:, 1]))
        max_source_y = float(np.max(source_corners[:, 1]))
        halo = _COSMETIC_HALO if register_grbg else 0
        source_x_start = max(0, math.floor(min_source_x) - 2 - halo)
        source_x_start -= source_x_start % 2
        source_x_end = min(width, math.ceil(max_source_x) + 3 + halo)
        if source_x_end < width and source_x_end % 2:
            source_x_end += 1
        source_y_start = max(0, math.floor(min_source_y) - 2 - halo)
        source_y_start -= source_y_start % 2
        source_y_end = min(height, math.ceil(max_source_y) + 3 + halo)
        if source_y_end < height and source_y_end % 2:
            source_y_end += 1
        source_y_start = min(source_y_start, height)
        source_x_start = min(source_x_start, width)
        if (
            source_y_start >= source_y_end
            or source_x_start >= source_x_end
        ):
            return np.full(output_region.shape + (3,), np.nan, dtype=np.float32)
    else:
        source_y_start = y_start
        source_y_end = y_end
        source_x_start = x_start
        source_x_end = x_end

    bias_tile = (
        None
        if masters["bias"] is None
        else _read_tile(
            masters["bias"],
            source_y_start,
            source_y_end,
            source_x_start,
            source_x_end,
        )
    )
    dark_tile = (
        None
        if masters["dark"] is None
        else _read_tile(
            masters["dark"],
            source_y_start,
            source_y_end,
            source_x_start,
            source_x_end,
        )
    )
    if dark_tile is not None and dark_scale != 1.0:
        # dark_scale may be a per-frame resolver (card 38 §4 dark-optim
        # hook) or the single exposure-ratio scalar — resolve here, once
        # per tile, exactly where the scalar was applied historically.
        if callable(dark_scale):
            dark_scale = dark_scale(path)
        dark_tile = np.asarray(dark_tile, dtype=np.float32) * np.float32(dark_scale)
    flat_tile = (
        None
        if masters["flat"] is None
        else _read_tile(
            masters["flat"],
            source_y_start,
            source_y_end,
            source_x_start,
            source_x_end,
        )
    )
    frame_tile = (
        read_rgb_tile(
            path, source_y_start, source_y_end, source_x_start, source_x_end
        )
        if rgb_input
        else (region_reader or _read_tile)(
            path, source_y_start, source_y_end, source_x_start, source_x_end
        )
    )
    saturation_mask = (
        frame_tile >= saturation_limit
        if reject_saturated and saturation_limit is not None and not rgb_input
        else None
    )
    if saturation_mask is not None and saturation_counts is not None:
        saturation_counts[path] += int(np.count_nonzero(saturation_mask))
    if equalize_cfa and cfa_pattern:
        # Siril -equalize_cfa parity, per frame: equalize the raw CFA
        # colour-class gains to green BEFORE cosmetic correction and
        # debayer.  R50 (research 47 §2.3): the gains are estimated ONCE
        # per frame from a whole-frame 1/4-downsample read (never from this
        # tile — tile-local medians made the gains tile-dependent) and
        # applied here by site parity.  The saturation mask was taken on
        # the raw values first — sensor saturation is a property of the
        # unmodified data and must not shift with the class gains.
        if cfa_gains_for is None:
            # No silent fallback (doctrine 26 rule 5): a caller that asks
            # for equalization without wiring the whole-frame gain provider
            # would silently skip the correction.
            raise StackError(
                "equalize_cfa requires the whole-frame per-frame gain "
                "provider; none was wired by the stacking pipeline."
            )
        _apply_cfa_gains_inplace(
            frame_tile, cfa_pattern, cfa_gains_for(path, cfa_pattern)
        )
    source_region = TileRegion(
        image_shape,
        source_y_start,
        source_y_end,
        source_x_start,
        source_x_end,
    )
    if rgb_input:
        def calibrate_tile(tile: np.ndarray, _region: TileRegion) -> np.ndarray:
            return np.stack(
                [
                    backend.calibrate_frame(
                        tile[..., channel],
                        bias=bias_tile,
                        dark=dark_tile,
                        dark_bias_subtracted=dark_bias_subtracted,
                        flat=flat_tile,
                        flat_mean=flat_mean,
                    )
                    for channel in range(3)
                ],
                axis=-1,
            )
    else:
        def calibrate_tile(tile: np.ndarray, _region: TileRegion) -> np.ndarray:
            return backend.calibrate_frame(
                tile,
                bias=bias_tile,
                dark=dark_tile,
                dark_bias_subtracted=dark_bias_subtracted,
                flat=flat_tile,
                flat_mean=flat_mean,
            )

    operations = [TileOperation("calibration", calibrate_tile)]
    if saturation_mask is not None and not register_grbg:

        def reject_saturated_samples(
            tile: np.ndarray,
            _region: TileRegion,
            *,
            mask: np.ndarray = saturation_mask,
        ) -> np.ndarray:
            tile[mask] = np.nan
            return tile

        operations.append(
            TileOperation("saturation mask", reject_saturated_samples)
        )

    if register_grbg or rgb_input:
        if register_grbg:
            operations.append(
                TileOperation(
                    "cosmetic correction",
                    lambda tile, _region: _cosmetic_tile(
                        tile, saturation_mask, warm_fraction,
                        backend=backend,
                        class_mads=(
                            None if cosmetic_mads_for is None
                            else cosmetic_mads_for(path)
                        ),
                        site_map=(
                            None if warm_site_map is None else
                            warm_site_map[_region.y_start:_region.y_end,
                                         _region.x_start:_region.x_end]
                        ),
                    ),
                )
            )
            operations.append(
                TileOperation(
                    "CFA debayer",
                    lambda tile, _region: debayer_grbg_bilinear(
                        convert_pattern_to_grbg(tile, cfa_pattern or "GRBG"),
                        valid_mask=(
                            None
                            if saturation_mask is None
                            else ~saturation_mask & np.isfinite(tile)
                        ),
                    ),
                )
            )


        def resample_registered_rgb(
            rgb_source: np.ndarray,
            region: TileRegion,
        ) -> np.ndarray:
            output_x, output_y = np.meshgrid(
                np.arange(x_start, x_end, dtype=np.float32),
                np.arange(y_start, y_end, dtype=np.float32),
            )
            map_x = (
                source_map[0, 0] * output_x
                + source_map[0, 1] * output_y
                + source_map[0, 2]
                - source_x_start
            )
            map_y = (
                source_map[1, 0] * output_x
                + source_map[1, 1] * output_y
                + source_map[1, 2]
                - source_y_start
            )
            # FPN-mixing virtual dither: added to the GLOBAL source
            # coordinate before the tile origin is subtracted, exactly like
            # the device kernel's [a0..a5, fdx, fdy] row.  The offset is a
            # function of the frame index only, so every tile sees the same
            # sampling grid (the old tile-local attempt was geometry
            # dependent and was removed).
            if frame_dither is not None:
                map_x = map_x + np.float32(frame_dither[0])
                map_y = map_y + np.float32(frame_dither[1])
            # NOTE: the FPN-mixing virtual dither lives in the fused CUDA
            # batch path (the real-data route).  Applying it here, in the
            # per-frame path, made sampling tile-geometry-dependent and broke
            # full-vs-tiled consistency, so this path deliberately stays
            # dither-free.
            if reject_saturated:
                # Same Keys-cubic two-remap contract as the non-saturated
                # route (``_keys_remap_channel``, card 54 / item 24(d) warp
                # unification): NaN where the weights vanish.
                aligned = np.empty(output_region.shape + (3,), dtype=np.float32)
                for channel in range(3):
                    channel_values = rgb_source[:, :, channel]
                    aligned[:, :, channel] = _keys_remap_channel(
                        channel_values.astype(np.float32),
                        np.isfinite(channel_values),
                        map_x,
                        map_y,
                    )
            else:
                # PR4+5 warp-contract unification: single Keys route —
                # device NVRTC kernel when eligible, else cv2 INTER_CUBIC
                # (the same Keys kernel).  The former CudaBackend.remap_rgb
                # B-spline route is retired (digest 34 contract C4).
                _dither_clamp = (
                    (
                        np.float32(-source_x_start),
                        np.float32(width - 1 - source_x_start),
                        np.float32(-source_y_start),
                        np.float32(height - 1 - source_y_start),
                    )
                    if frame_dither is not None
                    else None
                )
                aligned = _warp_tile_rgb_keys(
                    backend,
                    rgb_source,
                    source_map,
                    map_x,
                    map_y,
                    x_start=x_start,
                    y_start=y_start,
                    off_x=source_x_start,
                    off_y=source_y_start,
                    frame_dither=frame_dither,
                    clamp_bounds=_dither_clamp,
                )
            source_global_x = map_x + source_x_start
            source_global_y = map_y + source_y_start
            valid = (
                (map_x >= 0)
                & (map_x <= rgb_source.shape[1] - 1)
                & (map_y >= 0)
                & (map_y <= rgb_source.shape[0] - 1)
                & (source_global_x >= 0)
                & (source_global_x <= width - 1)
                & (source_global_y >= 0)
                & (source_global_y <= height - 1)
            )
            aligned[~valid] = np.nan
            return aligned

        operations.append(
            TileOperation(
                "registration resampling",
                resample_registered_rgb,
                output_region=output_region,
            )
        )

    expected_shape = (
        output_region.shape + (3,)
        if (register_grbg or rgb_input)
        else output_region.shape
    )
    return TilePipeline(operations).run(
        frame_tile,
        source_region,
        expected_shape=expected_shape,
    )


def _prepare_aligned_planes(
    path: Path,
    estimate: RegistrationEstimate,
    y_start: int,
    y_end: int,
    x_start: int,
    x_end: int,
    image_shape: tuple[int, int],
    *,
    backend: CpuBackend | CudaBackend,
    masters: dict[str, Path | None],
    dark_bias_subtracted: bool,
    flat_mean: float | None,
    saturation_limit: float | None,
    saturation_counts: dict[Path, int] | None,
    cfa_pattern: str,
    warm_fraction: float,
    warm_site_map: np.ndarray | None = None,
    dark_scale: float | Callable[[Path], float] = 1.0,
    equalize_cfa: bool = False,
    cfa_gains_for: Callable[[Path, str | None], dict[str, float] | None]
    | None = None,
) -> np.ndarray:
    """Narrowband super-pixel path for one output tile.

    Calibrate + cosmetic-correct the raw mosaic tile, split it into
    independent R/G/B planes (``split_cfa_planes``, no cross-colour
    interpolation), then remap each plane through the registration transform.
    Output is ``(rows, cols, 3)`` at half mosaic resolution in R, G, B order;
    a defect on one colour site can never leak into the other two planes.
    """
    from astrostack.cfa import split_cfa_planes
    from astrostack.cosmetic import cosmetic_correction

    height, width = image_shape
    source_map = np.asarray(estimate.source_map, dtype=np.float64)

    # Centre of output plane cell (x, y) sits at mosaic (2x + 0.5, 2y + 0.5).
    corners = np.array(
        [
            [2 * x_start + 0.5, 2 * y_start + 0.5],
            [2 * (x_end - 1) + 0.5, 2 * y_start + 0.5],
            [2 * x_start + 0.5, 2 * (y_end - 1) + 0.5],
            [2 * (x_end - 1) + 0.5, 2 * (y_end - 1) + 0.5],
        ],
        dtype=np.float64,
    )
    corners_h = np.column_stack(
        [corners, np.ones(len(corners), dtype=np.float64)]
    )
    mapped = corners_h @ source_map.T
    source_x_start = max(0, math.floor(float(mapped[:, 0].min())) - 2)
    source_x_start -= source_x_start % 2
    source_x_end = min(width, math.ceil(float(mapped[:, 0].max())) + 3)
    if source_x_end < width and source_x_end % 2:
        source_x_end += 1
    source_y_start = max(0, math.floor(float(mapped[:, 1].min())) - 2)
    source_y_start -= source_y_start % 2
    source_y_end = min(height, math.ceil(float(mapped[:, 1].max())) + 3)
    if source_y_end < height and source_y_end % 2:
        source_y_end += 1
    source_y_start = min(source_y_start, height)
    source_x_start = min(source_x_start, width)
    if source_y_start >= source_y_end or source_x_start >= source_x_end:
        return np.full(
            (y_end - y_start, x_end - x_start, 3), np.nan, dtype=np.float32
        )

    bias_tile = (
        None
        if masters["bias"] is None
        else _read_tile(
            masters["bias"],
            source_y_start,
            source_y_end,
            source_x_start,
            source_x_end,
        )
    )
    dark_tile = (
        None
        if masters["dark"] is None
        else _read_tile(
            masters["dark"],
            source_y_start,
            source_y_end,
            source_x_start,
            source_x_end,
        )
    )
    if dark_tile is not None and dark_scale != 1.0:
        # Per-frame resolver (card 38 §4 dark-optim hook) or scalar — same
        # resolution contract as _prepare_aligned_tile above.
        if callable(dark_scale):
            dark_scale = dark_scale(path)
        dark_tile = np.asarray(dark_tile, dtype=np.float32) * np.float32(dark_scale)
    flat_tile = (
        None
        if masters["flat"] is None
        else _read_tile(
            masters["flat"],
            source_y_start,
            source_y_end,
            source_x_start,
            source_x_end,
        )
    )
    frame_tile = _read_tile(
        path,
        source_y_start,
        source_y_end,
        source_x_start,
        source_x_end,
    )
    saturation_mask = (
        frame_tile >= saturation_limit
        if saturation_limit is not None
        else None
    )
    if saturation_mask is not None and saturation_counts is not None:
        saturation_counts[path] += int(np.count_nonzero(saturation_mask))
    if equalize_cfa:
        # Siril -equalize_cfa parity, per frame: equalize the raw CFA
        # colour-class gains to green BEFORE cosmetic correction and the
        # plane split.  R50 (research 47 §2.3): the gains are estimated
        # ONCE per frame from a whole-frame 1/4-downsample read (never from
        # this tile — tile-local medians made the gains tile-dependent) and
        # applied here by site parity.  The saturation mask was taken on
        # the raw values first — sensor saturation is a property of the
        # unmodified data and must not shift with the class gains.
        if cfa_gains_for is None:
            # No silent fallback (doctrine 26 rule 5): a caller that asks
            # for equalization without wiring the whole-frame gain provider
            # would silently skip the correction.
            raise StackError(
                "equalize_cfa requires the whole-frame per-frame gain "
                "provider; none was wired by the stacking pipeline."
            )
        _apply_cfa_gains_inplace(
            frame_tile, cfa_pattern, cfa_gains_for(path, cfa_pattern)
        )

    work = np.asarray(
        backend.calibrate_frame(
            frame_tile,
            bias=bias_tile,
            dark=dark_tile,
            dark_bias_subtracted=dark_bias_subtracted,
            flat=flat_tile,
            flat_mean=flat_mean,
        ),
        dtype=np.float32,
    )
    work, _ = cosmetic_correction(
        work,
        sigma=8.0,
        warm_fraction=warm_fraction,
        site_map=(None if warm_site_map is None else
                  warm_site_map[source_y_start:source_y_end,
                               source_x_start:source_x_end]),
        use_gpu=isinstance(backend, CudaBackend),
    )
    if saturation_mask is not None:
        # Saturated samples stay excluded: their mosaic site becomes NaN so
        # only the plane that site belongs to loses that sample.
        work = np.where(saturation_mask, np.nan, work)
    planes = split_cfa_planes(work, cfa_pattern)

    if (
        source_map[0, 0] == 1.0
        and source_map[0, 1] == 0.0
        and source_map[0, 2] == 0.0
        and source_map[1, 0] == 0.0
        and source_map[1, 1] == 1.0
        and source_map[1, 2] == 0.0
    ):
        # Identity registration transform: every output plane cell maps
        # straight onto the mosaic super-pixel grid, so no resampling is
        # needed at all (the common unregistered CFA path).  The source
        # tile is even-aligned, hence plane cell ``p`` covers mosaic rows
        # ``2p`` and ``2p+1``: output cell ``x`` maps to plane column
        # ``x - source_x_start // 2``.
        aligned = np.full(
            (y_end - y_start, x_end - x_start, 3), np.nan, dtype=np.float32
        )
        offset_y = source_y_start // 2
        offset_x = source_x_start // 2
        for channel, name in enumerate(("R", "G", "B")):
            plane = planes[name]
            r0 = max(0, y_start - offset_y)
            r1 = min(plane.shape[0], y_end - offset_y)
            c0 = max(0, x_start - offset_x)
            c1 = min(plane.shape[1], x_end - offset_x)
            if r1 > r0 and c1 > c0:
                aligned[
                    r0 - (y_start - offset_y): r1 - (y_start - offset_y),
                    c0 - (x_start - offset_x): c1 - (x_start - offset_x),
                    channel,
                ] = plane[r0:r1, c0:c1]
        return aligned

    out_x, out_y = np.meshgrid(
        np.arange(x_start, x_end, dtype=np.float64),
        np.arange(y_start, y_end, dtype=np.float64),
    )
    mosaic_x = 2.0 * out_x + 0.5
    mosaic_y = 2.0 * out_y + 0.5
    map_mosaic_x = (
        source_map[0, 0] * mosaic_x
        + source_map[0, 1] * mosaic_y
        + source_map[0, 2]
    )
    map_mosaic_y = (
        source_map[1, 0] * mosaic_x
        + source_map[1, 1] * mosaic_y
        + source_map[1, 2]
    )
    # Mosaic cell centre (2p + 0.5) -> source-plane coordinate p, shifted by
    # the even-aligned source tile origin.
    map_x = ((map_mosaic_x - 0.5) * 0.5 - source_x_start * 0.5).astype(np.float32)
    map_y = ((map_mosaic_y - 0.5) * 0.5 - source_y_start * 0.5).astype(np.float32)
    plane_height = (source_y_end - source_y_start) // 2
    plane_width = (source_x_end - source_x_start) // 2
    in_bounds = (
        (map_x >= 0)
        & (map_x <= plane_width - 1)
        & (map_y >= 0)
        & (map_y <= plane_height - 1)
        & (map_mosaic_x >= 0)
        & (map_mosaic_x <= width - 1)
        & (map_mosaic_y >= 0)
        & (map_mosaic_y <= height - 1)
    )

    aligned = np.full(
        (y_end - y_start, x_end - x_start, 3), np.nan, dtype=np.float32
    )
    for channel, name in enumerate(("R", "G", "B")):
        # Same Keys-cubic two-remap contract as the RGB warp
        # (``_keys_remap_channel``, card 54 / item 24(d) warp unification);
        # the per-plane ``in_bounds`` mask is applied afterwards.
        plane = planes[name]
        remapped = _keys_remap_channel(
            plane.astype(np.float32), np.isfinite(plane), map_x, map_y
        )
        aligned[:, :, channel] = np.where(
            in_bounds, remapped, np.nan
        ).astype(np.float32)
    return aligned


def _tile_height(
    width: int,
    requested_rows: int | None,
    tile_mb: int,
    backend: CpuBackend | CudaBackend,
    *,
    channels: int = 1,
) -> int:
    if tile_mb < 1:
        raise StackError("--tile-mb must be at least 1.")
    if requested_rows is not None and requested_rows < 1:
        raise StackError("--tile-rows must be at least 1.")

    budget = tile_mb * 1024 * 1024
    if isinstance(backend, CudaBackend):
        budget = min(budget, max(1, backend.available_memory() // 2))

    bytes_per_pixel = _STREAMING_TILE_BYTES_PER_PIXEL * channels
    rows = max(1, budget // (width * bytes_per_pixel))
    if requested_rows is not None:
        rows = min(rows, requested_rows)
    return int(rows)


def _stack_tile_shape(
    image_shape: tuple[int, int],
    requested_rows: int | None,
    tile_mb: int,
    backend: CpuBackend | CudaBackend,
    *,
    channels: int,
    frame_count: int,
    robust: bool,
) -> tuple[int, int]:
    height, width = image_shape
    if not robust:
        return (
            _tile_height(
                width,
                requested_rows,
                tile_mb,
                backend,
                channels=channels,
            ),
            width,
        )
    if tile_mb < 1:
        raise StackError("--tile-mb must be at least 1.")
    if requested_rows is not None and requested_rows < 1:
        raise StackError("--tile-rows must be at least 1.")

    budget = tile_mb * 1024 * 1024
    if isinstance(backend, CudaBackend):
        budget = min(budget, max(1, backend.available_memory() // 2))
    # Working set per buffered sample (robust combiners hold a float32 frame
    # cube plus a bool rejection mask; float64 accumulation temporaries are
    # per-pixel, not per-frame).  The historical 96/64-byte figures were
    # ~15x too conservative: with hundreds of frames they shrank tiles to a
    # single row, multiplying file-open and read overhead by the tile count
    # (measured: 11,520 one-row tiles for a 412-frame drizzle run).
    bytes_per_sample = 8 if isinstance(backend, CudaBackend) else 6
    pixels = budget // max(1, frame_count * bytes_per_sample * channels)
    if pixels < 1:
        raise StackError(
            "The frame count and tile budget cannot hold one pixel of "
            "buffered-frame working data (winsorized-sigma, median, or "
            "linear-fit). Increase --tile-mb or use another combination "
            "method."
        )

    row_limit = min(height, requested_rows or height)
    tile_width = min(width, max(1, pixels))
    tile_height = min(row_limit, max(1, pixels // tile_width))
    return tile_height, tile_width


def _sidecar_token(output_path: Path) -> str:
    """Collision-namespace token for everything stored beside an output."""
    return hashlib.sha256(str(output_path).encode("utf-8")).hexdigest()[:20]


def _checkpoint_paths(output_path: Path) -> tuple[Path, Path, Path]:
    token = _sidecar_token(output_path)
    work_path = output_path.parent / f".astrostack-{token}.work.dat"
    state_path = output_path.parent / f".astrostack-{token}.checkpoint.json"
    staged_path = output_path.parent / f".astrostack-{token}.staged.fits"
    return work_path, state_path, staged_path


def _registration_cache_path(output_path: Path) -> Path:
    """Persisted registration-estimate sidecar path (DESIGN 3 step 1).

    Same token namespace as the checkpoint sidecars: two runs to one
    output path share it by design (concurrent runs to one output are an
    existing, documented limitation).
    """
    return output_path.parent / (
        f".astrostack-{_sidecar_token(output_path)}.registration.json"
    )


def _file_fingerprint(path: Path) -> dict[str, int | str]:
    try:
        stat = path.stat()
    except OSError as exc:
        raise StackError(f"Could not inspect checkpoint input {path}: {exc}") from exc
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


# Registration-cache JSON schema version.  Bump when the estimate payload
# meaning changes so stale sidecars are rejected on load.
_REGISTRATION_CACHE_VERSION = 2  # v2 adds star-support gate provenance (card 48)


def _registration_cache_config(
    paths: Sequence[Path],
    *,
    shape: tuple[int, int],
    model: str,
    saturation_limits: dict[Path, float],
    cfa_patterns: dict[Path, str],
    warm_fraction: float,
    min_quality: float,
    rgb_input: bool = False,
) -> str:
    """Hash of the registration-relevant inputs only (DESIGN 3 step 1).

    Deliberately narrower than ``_checkpoint_config``: changing
    ``--combine`` or the tile size must NOT invalidate persisted
    registration estimates.  Built with the same json+sha256 machinery so
    the two caches cannot drift in encoding discipline.
    """
    config = {
        "version": _REGISTRATION_CACHE_VERSION,
        "shape": [shape[0], shape[1]],
        "model": model,
        "min_quality": min_quality,
        "warm_fraction": warm_fraction,
        "saturation_limits": {
            str(path): float(limit)
            for path, limit in sorted(
                saturation_limits.items(), key=lambda item: str(item[0])
            )
        },
        "cfa_patterns": {
            str(path): str(pattern)
            for path, pattern in sorted(
                cfa_patterns.items(), key=lambda item: str(item[0])
            )
        },
        "frames": [_file_fingerprint(path) for path in paths],
    }
    if rgb_input:
        # Only RGB runs add the key: a None value would change every 2D
        # registration-cache hash and force a needless recompute.
        config["rgb_input"] = True
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_registration_cache(
    path: Path,
    *,
    config_hash: str,
    n_frames: int,
) -> list[RegistrationEstimate] | None:
    """Load persisted registration estimates, or None on any mismatch.

    The hash covers every registration-relevant input including per-frame
    fingerprints (path/size/mtime_ns), so an edited, replaced, or
    re-sorted frame set invalidates the cache instead of silently applying
    stale offsets (RISK_AUDIT S3-2).
    """
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(state, dict):
        return None
    if state.get("version") != _REGISTRATION_CACHE_VERSION:
        return None
    if state.get("hash") != config_hash:
        return None
    estimates = state.get("estimates")
    if not isinstance(estimates, list) or len(estimates) != n_frames:
        return None
    loaded: list[RegistrationEstimate] = []
    try:
        for item in estimates:
            source_map = item["source_map"]
            loaded.append(
                RegistrationEstimate(
                    source_map=(
                        (
                            float(source_map[0][0]),
                            float(source_map[0][1]),
                            float(source_map[0][2]),
                        ),
                        (
                            float(source_map[1][0]),
                            float(source_map[1][1]),
                            float(source_map[1][2]),
                        ),
                    ),
                    response=float(item.get("response", 1.0)),
                    method=str(item.get("method", "")),
                    dx=float(item.get("dx", 0.0)),
                    dy=float(item.get("dy", 0.0)),
                    # ``null`` means "never measured" and must load back as NaN,
                    # not as 0.0: a fabricated zero support would read as a
                    # gate failure in provenance (card 48).
                    support=_support_or_nan(item.get("support")),
                    reg_state=str(item.get("reg_state", "unmeasured")),
                )
            )
    except (KeyError, TypeError, ValueError):
        return None
    return loaded


def _support_or_nan(value) -> float:
    """JSON ``null`` (gate never ran) -> NaN; anything numeric -> float."""
    return float(value) if value is not None else float("nan")


def _write_registration_cache(
    path: Path,
    *,
    config_hash: str,
    shape: tuple[int, int],
    estimates: Sequence[RegistrationEstimate],
) -> None:
    """Persist registration estimates (atomic temp + os.replace)."""
    state = {
        "version": _REGISTRATION_CACHE_VERSION,
        "hash": config_hash,
        "shape": [shape[0], shape[1]],
        "estimates": [
            {
                "dx": float(estimate.dx),
                "dy": float(estimate.dy),
                "response": float(estimate.response),
                "method": str(estimate.method),
                # Card 48: the star-support verdict must survive a --resume, or a
                # resumed run would report ungated provenance for gated work.
                "support": float(estimate.support)
                if np.isfinite(estimate.support) else None,
                "reg_state": str(estimate.reg_state),
                "source_map": [
                    [float(value) for value in row]
                    for row in np.asarray(estimate.source_map, dtype=np.float64)
                ],
            }
            for estimate in estimates
        ],
    }
    temporary_path = path.with_suffix(".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as handle:
            json.dump(state, handle, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except OSError as exc:
        raise StackError(
            f"Could not persist registration cache {path}: {exc}"
        ) from exc
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def _checkpoint_config(
    paths: Sequence[Path],
    masters: dict[str, Path | None],
    output_path: Path,
    *,
    output_shape: tuple[int, ...],
    rows_per_tile: int,
    columns_per_tile: int,
    backend: CpuBackend | CudaBackend,
    dark_bias_subtracted: bool,
    register_grbg: bool,
    rgb_input: bool = False,
    registration_model: str,
    combine: str,
    sigma_low: float,
    sigma_high: float,
    sigma_iterations: int,
    reject_saturated: bool,
    warm_fraction: float,
    cfa_split: bool,
    rejection_map: Path | None = None,
    drizzle: bool = False,
    drizzle_scale: float = 2.0,
    drizzle_pixfrac: float = 0.9,
    drizzle_kernel: str = "square",
    quality_weights: dict | None = None,
    equalize_cfa: bool = False,
    registration_min_quality: float = 0.25,
    virtual_dither: bool = True,
    opt_wmean_gain: float = 1.0,
    opt_wmean_bias: float = 0.0,
    opt_wmean_read_noise: float = 0.0,
    opt_wmean_kappa: float = 4.0,
    sentinel: dict | None = None,
) -> str:
    config = {
        "inputs": [_file_fingerprint(path) for path in paths],
        "masters": {
            kind: None if path is None else _file_fingerprint(path)
            for kind, path in masters.items()
        },
        "output": str(output_path),
        "output_shape": output_shape,
        "rows_per_tile": rows_per_tile,
        "columns_per_tile": columns_per_tile,
        "device": backend.name,
        "dark_bias_subtracted": dark_bias_subtracted,
        "register_grbg": register_grbg,
        "registration_model": registration_model,
        "registration_min_quality": registration_min_quality,
        "combine": combine,
        "sigma_low": sigma_low,
        "sigma_high": sigma_high,
        "sigma_iterations": sigma_iterations,
        "reject_saturated": reject_saturated,
        "warm_fraction": warm_fraction,
        "cfa_split": cfa_split,
        "equalize_cfa": equalize_cfa,
        "virtual_dither": virtual_dither,
        "rejection_map": (
            None if rejection_map is None else str(Path(rejection_map).resolve())
        ),
        "drizzle": drizzle,
        # Drizzle knobs only fingerprint a drizzle run: a default change here
        # must not invalidate the checkpoint of a plain (non-drizzle) stack.
        "drizzle_scale": drizzle_scale if drizzle else None,
        "drizzle_pixfrac": drizzle_pixfrac if drizzle else None,
        "drizzle_kernel": drizzle_kernel if drizzle else None,
        "quality_weights": quality_weights,
        "opt_wmean": {
            "gain": opt_wmean_gain,
            "bias": opt_wmean_bias,
            "read_noise": opt_wmean_read_noise,
            "kappa": opt_wmean_kappa,
        },
    }
    if rgb_input:
        # Only RGB runs add the key: a False value would change every
        # pre-existing 2D checkpoint hash and reject a valid --resume.
        config["rgb_input"] = True
    if sentinel is not None:
        # Any sentinel knob joins the checkpoint hash so --resume cannot
        # mix semantics (RISK_AUDIT S2-9); absent for non-sentinel runs so
        # their hashes stay byte-identical to pre-sentinel releases.
        config["sentinel"] = sentinel
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_checkpoint(
    state_path: Path,
    *,
    config_hash: str,
    completed_tiles: int,
    saturation_pixels: list[int],
) -> None:
    state = {
        "version": 1,
        "config_hash": config_hash,
        "completed_tiles": completed_tiles,
        "saturation_pixels": saturation_pixels,
    }
    temporary_path = state_path.with_suffix(".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as state_file:
            json.dump(state, state_file, separators=(",", ":"))
            state_file.flush()
            os.fsync(state_file.fileno())
        os.replace(temporary_path, state_path)
    except OSError as exc:
        raise StackError(f"Could not persist stack checkpoint {state_path}: {exc}") from exc
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def _load_checkpoint(
    state_path: Path,
    work_path: Path,
    *,
    config_hash: str,
    work_size: int,
    total_tiles: int,
) -> tuple[int, list[int]]:
    if not state_path.is_file() or not work_path.is_file():
        raise StackError(
            "No resumable stack checkpoint was found. Start a new run without "
            "--resume."
        )
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        actual_work_size = work_path.stat().st_size
    except (OSError, json.JSONDecodeError) as exc:
        raise StackError(f"Could not read stack checkpoint {state_path}: {exc}") from exc
    if not isinstance(state, dict) or state.get("version") != 1:
        raise StackError(f"Unsupported or invalid stack checkpoint: {state_path}")
    if state.get("config_hash") != config_hash:
        raise StackError(
            "Checkpoint inputs or processing settings differ from this run; "
            "use --overwrite to start a fresh stack."
        )
    if actual_work_size != work_size:
        raise StackError(
            f"Checkpoint work file has {actual_work_size} bytes; expected "
            f"{work_size}. Use --overwrite to start a fresh stack."
        )

    completed_tiles = state.get("completed_tiles")
    saturation_pixels = state.get("saturation_pixels")
    if (
        not isinstance(completed_tiles, int)
        or not 0 <= completed_tiles <= total_tiles
        or not isinstance(saturation_pixels, list)
        or len(saturation_pixels) != completed_tiles
        or any(not isinstance(count, int) or count < 0 for count in saturation_pixels)
    ):
        raise StackError(f"Invalid tile progress in stack checkpoint: {state_path}")
    return completed_tiles, saturation_pixels


def _wrap_name_history(prefix: str, names: Sequence[str], width: int = 68) -> list[str]:
    """Wrap ``prefix + comma-separated names`` into short HISTORY lines.

    FITS HISTORY cards carry at most 72 characters of text and support no
    CONTINUE long-string convention, so multi-line wrapping is manual (the
    same per-frame REG HISTORY pattern the registration cache uses).  The
    prefix rides every line ("EXCLUDED: a.fits, b.fits").
    """
    lines: list[str] = []
    chunk: list[str] = []
    for name in names:
        candidate = ", ".join([*chunk, name])
        if chunk and len(f"{prefix} {candidate}") > width:
            lines.append(f"{prefix} " + ", ".join(chunk))
            chunk = [name]
        else:
            chunk.append(name)
    if chunk:
        lines.append(f"{prefix} " + ", ".join(chunk))
    return lines


@dataclass(frozen=True)
class StackResult:
    """What ``stack_fits`` returns after a successful stack.

    ``kept_paths`` is the final light-frame list in stack order after every
    splice (black/corrupt, ``--filter-*``, E25 auto-exclusion) — the frame
    population the master was actually built from.  ``registrations``, when
    registration ran, are the per-frame registration estimates aligned to
    ``kept_paths`` (the same maps the master was warped with); ``None``
    when the stack was not registered.  ``normalize_global`` is False when
    the stack fell back to per-tile normalization (the global full-image
    coefficients were not computable) — a downstream consumer that re-
    applies ``--normalize`` on evidence frames must refuse, because the
    per-tile scale it used is not reproducible here.
    """

    kept_paths: tuple[Path, ...]
    registrations: tuple[RegistrationEstimate, ...] | None = None
    normalize_global: bool = True


def stack_fits(
    input_paths: Sequence[Path],
    output_path: Path,
    *,
    device: str = "cpu",
    workers: int | None = 0,
    tile_mb: int | None = None,
    tile_rows: int | None = None,
    bias_path: Path | None = None,
    dark_path: Path | None = None,
    flat_path: Path | None = None,
    dark_bias_subtracted: bool = False,
    register_grbg: bool = False,
    cfa_pattern: str | None = None,
    registration_model: str = "translation",
    combine: str = "mean",
    sigma_low: float = 3.0,
    sigma_high: float | None = None,
    sigma_iterations: int = 3,
    reject_saturated: bool = False,
    warm_fraction: float = 0.0,
    warm_site_map: np.ndarray | None = None,
    screening_cache: "dict | None" = None,
    cfa_split: bool = False,
    normalize: str = "none",
    filter_fwhm_min: float | None = None,
    filter_fwhm_max: float | None = None,
    filter_round_min: float | None = None,
    filter_round_max: float | None = None,
    filter_bkg_min: float | None = None,
    filter_bkg_max: float | None = None,
    quality_from: Path | None = None,
    auto_weight: bool = False,
    weight_auto_clip: float = 5.0,
    allow_method_fallback: bool = False,
    rejection_map: Path | None = None,
    drizzle: bool = False,
    drizzle_scale: float = 2.0,
    drizzle_pixfrac: float = 0.9,
    drizzle_kernel: str = "square",
    overwrite: bool = False,
    resume: bool = False,
    equalize_cfa: bool = False,
    registration_min_quality: float = 0.25,
    virtual_dither: bool = True,
    opt_wmean_gain: float = 1.0,
    opt_wmean_bias: float = 0.0,
    opt_wmean_read_noise: float = 0.0,
    opt_wmean_kappa: float = 4.0,
    sentinel_map: Path | None = None,
    sentinel_repair: bool = False,
    sentinel_k: float | None = None,
    sentinel_cap: float | None = None,
    sentinel_seed: int | None = None,
    sentinel_grouping: str = "random",
    auto_exclude: bool = True,
    keep_ramp_frames: bool = False,
    dark_optim: bool = False,
    wcs_header: dict | None = None,
    reference_path: Path | str | None = None,
) -> None:
    """Calibrate and combine FITS frames with optional Bayer registration.

    ``cfa_split`` stacks independent R/G/B super-pixel planes (half mosaic
    resolution) instead of debayering, so a defect on one colour site never
    contaminates the other two planes — the narrowband-safe path.

    ``combine`` selects the out-of-core combination method: "mean" and
    "sigma-clip" routes through the card-74 auto-route combiner;
    "winsorized-sigma" uses a buffered, star-safe host-side combiner (its
    default ``sigma_high`` is 6.0 when the caller leaves it unset);
    "median" and "linear-fit" buffer every frame of
    each tile in memory before combining (memory scales with frame count ×
    tile size, and tile sizing reserves headroom for it); "weighted" keeps
    streaming per-frame-weighted sums and needs ``quality_from`` for real
    per-frame scores, otherwise weights are uniform (plain mean).
    "mad", "median-sigma" and "percentile" implement Siril's rejection
    stackers exactly (siril-master/src/stacking/rejection_float.c): they
    buffer each tile's frame cube like "median" and are small-stack
    friendly (no 3-frame minimum, no precheck demotion; one frame stacks
    to itself). For them ``sigma_low``/``sigma_high`` are the rejection
    parameters: k thresholds in raw-MAD (not 1.4826-scaled MAD) or sample
    sigma units for "mad"/"median-sigma", or fractions of the per-pixel
    median within [0, 1] for "percentile" (Siril defaults 0.2/0.1).
    ``weighted_sigma_clip`` rejects per-pixel outliers with robust median +
    MAD statistics (no whole-image baseline) and combines the survivors with
    a per-frame weighted mean; it takes ``quality_from`` / ``auto_weight``
    exactly like ``weighted`` and requires at least 3 frames (demoted to
    median with fewer when ``allow_method_fallback``).

    ``opt_wmean`` implements the optimal weighted mean with winsorized
    outlier rejection (Zackay & Ofek proper coaddition + high-kappa
    winsorization): per pixel, samples beyond ``± kappa * 1.4826 * MAD``
    of the robust median are *replaced* by the boundary value (never
    deleted), then combined with per-pixel inverse-variance weights
    ``w = 1 / (read_noise^2 + gain * (x + bias))`` evaluated on the
    winsorized values. ``opt_wmean_gain`` / ``opt_wmean_bias`` /
    ``opt_wmean_read_noise`` model the Poisson/read noise; when the model
    is unknown (gain=0 and read_noise=0) the weights are uniform and the
    result is the plain winsorized mean. ``opt_wmean_kappa`` defaults to 4
    (>=4-sigma robust rejection). Buffers each tile's frame cube like
    ``median``; also reports the winsorized rejection fraction per tile.
    Rejection-map sidecars record the winsorized (replaced) samples.

    ``quality_from`` is a JSON file holding a list of per-frame quality
    scores in input discovery order; it requires ``combine="weighted"`` or
    ``combine="weighted_sigma_clip"``. Scores are sanitized through
    ``guards.outlier_safe_weights`` (non-positive scores drop a frame).

    ``auto_weight`` (CLI ``--weight auto``) overrides ``quality_from``:
    per-frame weights are measured on a center crop of each *kept* frame
    (star count × FWHM score × SNR score; saturation deliberately
    excluded as it is exposure-dependent), then robustly median-normalized
    and MAD-clamped so one bad frame cannot skew the distribution, with
    frames below the ``weight_auto_clip`` percentile zeroed (Siril only
    scales weights — this clip is AstroStack's quality-surpass lever).
    Stamped ``WHTSRC=AUTO`` + ``WHCLIP`` in the FITS header and logged as
    a ``weights_auto`` telemetry event.

    ``allow_method_fallback`` enables the Design-by-Contract precheck
    (``astrostack.guards.precheck_stack_method``): sigma-family and
    linear-fit methods asked to stack fewer than 3 frames are demoted to
    "median" with a one-line notice instead of raising. The default
    ``False`` preserves the historical library contract of rejecting those
    combinations with :class:`StackError`; the CLI enables the fallback.

    ``rejection_map`` writes a uint8 sidecar of shape ``(N_frames, H, W)``
    (1 = rejected) beside the stack: every rejection-style combiner
    (sigma-clip, winsorized-sigma, weighted_sigma_clip, mad, median-sigma,
    percentile, gesd, linear-fit) records its per-sample rejection
    decisions; mean/median/weighted produce an all-false sidecar. The file
    is created through :class:`AtomicMemmap` (cleaned up on error) and is
    the input artifact the ``drizzle`` pass consumes. The same run also
    writes a FITS rejection image at ``<stem>_rej.fits`` (where ``<stem>``
    is the given path): float32 channels-first ``(3, H, W)`` for RGB/CFA-
    split stacks or ``(H, W)`` for mono, with 1.0 = rejected sample,
    0.0 = accepted, NaN = never sampled, and header cards ``REJMAP="1"``,
    ``REJN``, ``REJPCT`` and ``MODE`` recording provenance. The sidecar
    keeps the per-frame decisions; the FITS image collapses them per pixel.

    ``drizzle`` resamples the registered frames onto a supersampled output
    grid (scale ``drizzle_scale``, drop ``drizzle_pixfrac``) instead of
    combining them, out-of-core per tile: each frame's aligned tile is
    gathered at its natural dither offset (derived from the registration
    pre-pass) and drizzled with ``stacking/drizzle.py``'s core kernel.
    When ``rejection_map`` points at an existing sidecar or FITS rejection
    image, rejected samples are zeroed before the kernel so rejected
    satellites/hot pixels never re-enter the drizzled result; when the
    path does not exist it is generated first using the selected
    ``combine`` rejection. A FITS image (which has no per-frame axis) is
    applied conservatively: a pixel flagged 1.0 is rejected in every
    frame. Drizzle requires ``register_grbg`` (registration shifts) and is
    not supported with ``cfa_split``. Header cards ``DRIZZLE``,
    ``DRIZSC`` and ``DRZPFR`` record the run.

    ``equalize_cfa`` (CLI ``--equalize-cfa``) is Siril ``calibrate
    -equalize_cfa`` parity: per frame, right after the raw tile is read and
    BEFORE cosmetic correction, the CFA colour-class gains are equalized to
    the green reference level, so per-frame channel drift (H-alpha excess
    on R sites, LP/moisture gradients) no longer smears nebula contrast in
    the stack.  R50 (research 47 §2.3): the gains are WHOLE-FRAME per-frame
    statistics — estimated once per frame by
    ``_estimate_frame_cfa_gains`` (one full read, every 4th site of each
    parity class, the CFA analogue of the IKSS sampling) and applied to
    every tile of that frame by site parity — never re-measured per tile,
    which made the gains tile-dependent and stamped tile-grid colour steps
    into the stack. Requires ``register_grbg`` or ``cfa_split``; stamps
    ``EQCFA = True`` in the header.

    ``registration_min_quality`` (CLI ``--registration-min-quality``, Siril
    parity guard) applies only to ``registration_model="similarity"``: when
    the mean ECC quality across frames falls below the threshold (default
    0.25; 0 disables), the whole registration pre-pass is re-estimated on
    the robust GPU/CPU translation path with a notice.

    ``tile_mb=None`` and ``workers in (0, None)`` resolve through
    ``astrostack.device.adaptive_config`` (tile budget from the device
    probe, CPU threads at cores - 1); explicit values are respected
    exactly. Black or corrupt frames (mostly non-finite, or constant) are
    rejected before accumulation. Runtime CUDA out-of-memory retries each
    tile with halved row chunks (up to four halvings) and then finishes the
    stack on the CPU backend — this applies to explicitly requested CUDA
    too; only an unavailable CUDA backend at startup is exclusive to
    explicit ``cuda`` (``device="auto"`` silently continues on CPU then).
    One JSON telemetry line per decision is appended to
    ``<output_dir>/.astrostack-telemetry.jsonl``.

    ``auto_exclude`` (CLI ``--auto-exclude/--no-auto-exclude``, default on)
    enables the E25 dawn-ramp gate (card 41 PR3, adjudication ruling 3):
    after the ``--filter-*`` block and BEFORE the normalize pre-pass and
    reference selection, one bounded 1/4-downsample pass measures each
    frame's star-masked (one-pass sigma-clipped) median, then frozen rule
    v1 (``astrostack/quality/auto_exclusion.py``: R1 level > 10x the series
    median-of-medians; R2 monotone Spearman tail over the trailing 12
    frames with window max > 3x) excludes ramp-contaminated frames from
    ``paths``/``patterns``/``frame_weights`` — the same splice the filter
    block performs, so normalize statistics and the ``paths[0]``
    registration reference only ever see kept frames.  Exclusion is
    non-destructive: one stderr line per excluded frame, a
    ``frames_auto_excluded`` telemetry event, and ``NEXCL``/``EXCLPOL``
    header cards + wrapped ``EXCLUDED:`` HISTORY lines on the stack.
    ``keep_ramp_frames`` (CLI ``--keep-ramp-frames``) is the explicit
    auditable override: the gate still runs and logs every verdict but
    excludes nothing.  A gate that would exclude every frame raises
    :class:`StackError` instead of stacking an empty set.  Frames below the
    black/corrupt check's 32x32 statistics floor are gate-exempt (the
    1/4-downsample statistic is undefined for tiny probe frames).

    ``dark_optim`` (CLI ``--dark-optim``) is Siril ``calibrate -opt``
    parity (card 38 §4): per frame, a golden-section search fits the dark
    scale ``k0`` in [0, 2] that minimizes the noise objective
    ``sum(sigma/mean)`` of ``raw - k*dark`` on the centered square
    (quality/dark_optimization.py; Siril preprocess.c:43-128).  It REQUIRES
    a bias-subtracted dark master (``dark_bias_subtracted=True``) — a
    bias-inclusive dark would make the fit chase the bias pedestal — and
    replaces the single exposure-ratio dark scalar with the per-frame k0
    when both would apply (loud notice; exposure-ratio remains the default
    whenever ``dark_optim`` is off).  The k0 pre-pass adds one
    1/4-downsampled full-frame read per frame after the master load and
    before the tile loop; ``DRKOPT`` + a per-frame-stats HISTORY line
    record provenance on the stack, and a ``dark_optim`` telemetry event
    carries k0 min/median/max, frame count and objective evaluations.
    """
    global _RUN_ID
    import uuid as _uuid
    _RUN_ID = _uuid.uuid4().hex[:12]
    # A new run must not reuse tiles read by an earlier run in this process.
    _READ_TILE_CACHE.clear()
    paths = [Path(path).resolve() for path in input_paths]
    masters = {
        "bias": None if bias_path is None else Path(bias_path).resolve(),
        "dark": None if dark_path is None else Path(dark_path).resolve(),
        "flat": None if flat_path is None else Path(flat_path).resolve(),
    }
    calibration_paths = [path for path in masters.values() if path is not None]
    if not paths:
        raise StackError("No input FITS frames were provided.")
    if workers is not None and workers < 0:
        raise StackError("--workers must be zero (auto) or a positive integer.")
    if len(set(paths)) != len(paths):
        raise StackError("The input list contains duplicate file paths.")
    if any(not path.is_file() for path in paths):
        missing = next(path for path in paths if not path.is_file())
        raise StackError(f"Input FITS file does not exist: {missing}")
    if len(set(calibration_paths)) != len(calibration_paths):
        raise StackError("Bias, dark, and flat masters must be separate files.")
    for kind, path in masters.items():
        if path is not None and not path.is_file():
            raise StackError(f"{kind.capitalize()} master does not exist: {path}")
    if dark_bias_subtracted and masters["dark"] is None:
        raise StackError("--dark-bias-subtracted requires a dark master.")
    if dark_optim and masters["dark"] is None:
        raise StackError(
            "--dark-optim requires a dark master: there is no dark to "
            "optimize without one."
        )
    if dark_optim and not dark_bias_subtracted:
        # Card 38 §4 frozen gate (Siril FAQ: the optimizer needs a
        # *calibrated* dark — a bias-inclusive dark would make
        # raw - k*dark chase the bias pedestal instead of the dark
        # current).  Same loud arg-validation pattern as the guard above.
        raise StackError(
            "dark optimization requires a bias-subtracted dark master "
            "(--dark-bias-subtracted): the golden-section fit compares "
            "light noise against dark noise and a bias-inclusive dark "
            "would make it fit the bias pedestal instead of the dark "
            "current."
        )
    if drizzle and cfa_split:
        # Smart routing: super-pixel planes cannot feed the drizzle
        # resampler (drizzle consumes full-resolution registered frames),
        # so run the registered debayer path transparently instead of
        # aborting the run.
        print(
            "astrostack: notice: --cfa-split is incompatible with "
            "--drizzle; routing to full-resolution registered debayer "
            "path (VNG-equivalent linear)",
            file=sys.stderr,
            flush=True,
        )
        register_grbg = True
        cfa_split = False
    if registration_model not in {"translation", "similarity", "star"}:
        raise StackError(
            "Registration model must be 'translation', 'similarity' or 'star'."
        )
    if registration_model != "translation" and not register_grbg:
        _guard_header = fits.getheader(paths[0]) if paths else {}
        if not (
            int(_guard_header.get("NAXIS", 0)) == 3
            and int(_guard_header.get("NAXIS3", 0)) == 3
        ):
            raise StackError("--registration-model requires --register.")
    if (
        not math.isfinite(registration_min_quality)
        or registration_min_quality < 0
    ):
        raise StackError(
            "registration_min_quality must be a finite non-negative number "
            "(0 disables the quality guard)."
        )
    if equalize_cfa and not (register_grbg or cfa_split):
        raise StackError(
            "--equalize-cfa equalizes Bayer colour classes per frame; use "
            "it with --register-grbg (debayer path) or --cfa-split "
            "(super-pixel planes)."
        )
    if drizzle:
        if not register_grbg:
            _first_header = fits.getheader(paths[0]) if paths else {}
            _first_is_rgb = (
                int(_first_header.get("NAXIS", 0)) == 3
                and int(_first_header.get("NAXIS3", 0)) == 3
            )
            if not _first_is_rgb:
                raise StackError(
                    "--drizzle requires --register-grbg so per-frame "
                    "registration shifts can be derived."
                )
        if not math.isfinite(drizzle_scale) or drizzle_scale <= 0:
            raise StackError("--drizzle-scale must be finite and positive.")
        if (
            not math.isfinite(drizzle_pixfrac)
            or not 0.0 < drizzle_pixfrac <= 1.0
        ):
            raise StackError("--drizzle-pixfrac must be in (0, 1].")
        if drizzle_kernel not in {
            "square",
            "point",
            "turbo",
            "gaussian",
            "lanczos2",
            "lanczos3",
        }:
            raise StackError(
                f"Unsupported --drizzle-kernel {drizzle_kernel!r}."
            )
    if not 0.0 <= warm_fraction <= 1.0:
        raise StackError(
            f"warm_fraction must be in [0, 1], got {warm_fraction!r}."
        )
    if normalize not in {
        "none", "add", "mul", "addscale", "mulscale",
        "addscale-rgb", "mulscale-rgb",
    }:
        raise StackError(
            "normalize must be one of: none, add, mul, addscale, mulscale, "
            "addscale-rgb, mulscale-rgb."
        )
    if keep_ramp_frames and not auto_exclude:
        raise StackError(
            "--keep-ramp-frames requires the auto-exclusion gate "
            "(--auto-exclude): there is no gate verdict to keep frames "
            "against when the gate is disabled."
        )
    if combine not in _STACK_COMBINE_METHODS:
        raise StackError(
            "Stack combination must be one of "
            + ", ".join(repr(name) for name in _STACK_COMBINE_METHODS)
            + "."
        )
    requested_combine = combine
    if allow_method_fallback:
        # Design-by-Contract precheck: sigma-family and linear-fit methods
        # are statistically meaningless below 3 frames; the guard demotes
        # them to "median" so a tiny automated run degrades gracefully
        # instead of aborting. One-line notice + telemetry record the
        # demotion.
        effective = _precheck_effective_method(len(paths), combine)
        if effective != combine:
            print(
                f"astrostack: notice: '{combine}' is statistically "
                f"meaningless with {len(paths)} frame(s) and needs at "
                f"least 3; falling back to 'median'.",
                file=sys.stderr,
                flush=True,
            )
            combine = effective
    if sigma_high is None:
        # Star-safe default: winsorization only needs a tight low side (CR,
        # trails, satellites) while a loose high side keeps point sources
        # that sub-pixel dither splays across neighbouring pixels.  Every
        # other method keeps the historical symmetric 3.0 default.
        sigma_high = 6.0 if combine == "winsorized-sigma" else 3.0
    if combine in {"sigma-clip", "winsorized-sigma", "weighted_sigma_clip"}:
        if len(paths) < 3:
            raise StackError(
                "Sigma clipping requires at least 3 input frames."
            )
        if (
            not math.isfinite(sigma_low)
            or not math.isfinite(sigma_high)
            or sigma_low <= 0
            or sigma_high <= 0
        ):
            raise StackError("Sigma-clipping thresholds must be finite and positive.")
        if combine == "sigma-clip" and sigma_iterations < 1:
            raise StackError("Sigma-clipping iterations must be at least 1.")
    if combine == "linear-fit":
        if len(paths) < 3:
            raise StackError(
                "Linear-fit rejection requires at least 3 input frames."
            )
        if (
            not math.isfinite(sigma_low)
            or not math.isfinite(sigma_high)
            or sigma_low <= 0
            or sigma_high <= 0
        ):
            raise StackError(
                "Linear-fit rejection thresholds must be finite and positive."
            )
        if sigma_low != sigma_high:
            raise StackError(
                "Linear-fit rejection uses one symmetric threshold; set "
                "--sigma-low and --sigma-high to the same value."
            )
        if sigma_iterations < 1:
            raise StackError(
                "Linear-fit rejection iterations must be at least 1."
            )
    if combine in {"mad", "median-sigma"}:
        if (
            not math.isfinite(sigma_low)
            or not math.isfinite(sigma_high)
            or sigma_low <= 0
            or sigma_high <= 0
        ):
            raise StackError(
                f"{combine} clipping thresholds must be finite and positive."
            )
    if combine == "percentile":
        # Siril validates percentile rejection parameters into [0, 1]
        # ("Extra parameters of percentile rejection algorithm must be
        # between 0 and 1, default is 0.2 and 0.1", src/core/command.c,
        # process_stackall): they are fractions of the per-pixel median,
        # not sigma multiples.
        for name, value in (("--sigma-low", sigma_low), ("--sigma-high", sigma_high)):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise StackError(
                    f"Percentile rejection {name} must be a fraction of the "
                    f"median within [0, 1] (Siril defaults 0.2/0.1); got "
                    f"{value!r}."
                )
    if combine == "opt_wmean":
        for name, value in (
            ("gain", opt_wmean_gain),
            ("bias", opt_wmean_bias),
            ("read_noise", opt_wmean_read_noise),
            ("kappa", opt_wmean_kappa),
        ):
            if not math.isfinite(value):
                raise StackError(
                    f"opt_wmean {name} must be a finite number; got {value!r}."
                )
        if opt_wmean_gain < 0 or opt_wmean_read_noise < 0:
            raise StackError(
                "opt_wmean gain and read_noise must be non-negative."
            )
        if opt_wmean_kappa <= 0:
            raise StackError("opt_wmean kappa must be positive.")
    if quality_from is not None and combine not in {"weighted", "weighted_sigma_clip"}:
        raise StackError(
            "--quality-from is only used with the 'weighted' or "
            "'weighted_sigma_clip' combination method."
        )
    if auto_weight and combine not in {"weighted", "weighted_sigma_clip"}:
        raise StackError(
            "--weight auto is only used with the 'weighted' or "
            "'weighted_sigma_clip' combination method."
        )
    frame_weights: np.ndarray | None = None
    weight_source: str | None = None
    if combine in {"weighted", "weighted_sigma_clip"}:
        if auto_weight:
            # --weight auto overrides --quality-from (documented in --help);
            # uniform placeholders are replaced by the auto pre-pass below,
            # so a bad/stale scores file must not fail the run either.
            weight_source = "uniform"
        elif quality_from is not None:
            scores = _load_quality_scores(quality_from, len(paths))
            frame_weights = outlier_safe_weights(scores)
            weight_source = "file"
            if not bool((scores > 0).any()):
                print(
                    f"astrostack: notice: every score in {quality_from} "
                    "is non-positive; falling back to uniform weights.",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            weight_source = "uniform"

    master_metadata: dict[str, tuple[str | None, bool | None, float | None]] = {}
    for kind, path in masters.items():
        if path is None:
            continue
        metadata = _calibration_metadata(path)
        calibration_type, dark_bias_included, _ = metadata
        expected_type = kind.upper()
        if calibration_type is not None and calibration_type != expected_type:
            raise StackError(
                f"{kind.capitalize()} option points to a {calibration_type} "
                f"master, expected {expected_type}: {path}"
            )
        if (
            kind == "dark"
            and dark_bias_included is not None
            and dark_bias_included == dark_bias_subtracted
        ):
            expected = "bias-subtracted" if dark_bias_subtracted else "bias-inclusive"
            declared = "bias-inclusive" if dark_bias_included else "bias-subtracted"
            raise StackError(
                f"Dark master metadata says it is {declared}, but "
                f"--dark-bias-subtracted requests {expected} semantics."
            )
        master_metadata[kind] = metadata

    try:
        first_header = fits.getheader(paths[0])
    except OSError:
        # Let inspect_inputs() below raise the typed, path-specific error.
        first_header = fits.Header()
    rgb_input = (
        int(first_header.get("NAXIS", 0)) == 3
        and int(first_header.get("NAXIS3", 0)) == 3
    )
    if rgb_input:
        if auto_exclude:
            print(
                "astrostack: notice: ramp auto-exclude is skipped for "
                "3-layer RGB input (P0.1).",
                file=sys.stderr,
                flush=True,
            )
            auto_exclude = False
        if register_grbg:
            raise StackError(
                "3-layer RGB input is already debayered; omit --register-grbg."
            )
        if cfa_split:
            raise StackError(
                "--cfa-split is not supported for 3-layer RGB input."
            )
        if (
            reject_saturated
            or equalize_cfa
            or dark_optim
            or rejection_map is not None
        ):
            raise StackError(
                "--reject-saturated/--equalize-cfa/--dark-optim/"
                "--rejection-map are not supported for 3-layer RGB input."
            )
        if sentinel_map is not None or sentinel_repair:
            raise StackError(
                "--sentinel-* is not supported for 3-layer RGB input."
            )
        if combine not in {
            "mean",
            "median",
            "sigma-clip",
            "winsorized-sigma",
            "weighted",
            "weighted_sigma_clip",
        }:
            raise StackError(
                f"--combine {combine} on 3-layer RGB input is not wired yet "
                "(supports mean/median/sigma-clip/winsorized-sigma/"
                "weighted/weighted_sigma_clip)."
            )
    patterns = [_bayer_pattern(path, cfa_pattern) for path in paths]
    saturation_limits = (
        {path: integer_saturation_limit(path) for path in paths}
        if reject_saturated
        else {}
    )
    if register_grbg:
        if any(pattern is None for pattern in patterns):
            raise StackError(
                "--register requires CFA metadata or an explicit --cfa-pattern "
                "override on every light frame."
            )
        for path in calibration_paths:
            pattern = _bayer_pattern(path, cfa_pattern)
            if pattern is None:
                raise StackError(
                    "CFA registration requires CFA metadata or an explicit "
                    f"override on calibration master {path}; found {pattern!r}."
                )
    if cfa_split:
        if any(pattern is None for pattern in patterns):
            raise StackError(
                "--cfa-split requires CFA metadata or an explicit "
                "--cfa-pattern override on every light frame."
            )
        for path in calibration_paths:
            pattern = _bayer_pattern(path, cfa_pattern)
            if pattern is None:
                raise StackError(
                    "CFA split stacking requires CFA metadata or an explicit "
                    f"override on calibration master {path}; found {pattern!r}."
                )
    elif (
        not register_grbg
        and not rgb_input
        and any(pattern is not None for pattern in patterns)
    ):
        raise StackError(
            "Bayer-mosaic light frames cannot be stacked as monochrome. "
            "Use --register for supported GRBG input or --cfa-split for "
            "narrowband super-pixel planes."
        )

    output_path = Path(output_path).resolve()
    if output_path in paths or output_path in calibration_paths:
        raise StackError("The output path must not overwrite an input or calibration file.")
    if output_path.exists() and not overwrite:
        raise StackError(
            f"Output already exists: {output_path}. Use --overwrite to replace it."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Pre-dispatch wall-time phases (benchmark telemetry). Each entry stays
    # 0.0 when its phase did not run; a timer is started at the phase
    # boundary and stopped immediately after the phase's work.
    _phases: dict[str, float] = {
        "phase_inspect_s": 0.0,
        "phase_filter_s": 0.0,
        "phase_ramp_gate_s": 0.0,
        "phase_weights_s": 0.0,
        "phase_normalize_s": 0.0,
        "phase_registration_s": 0.0,
        "phase_setup_s": 0.0,
        # Combine-phase timer (PR1 baseline metric, card 40 §3.4): started at
        # the tile loop below; the pre-dispatch "phases" telemetry event is
        # emitted before this phase runs, so the measured value is reported
        # via the "done" event at the end of the run.
        "phase_combine_s": 0.0,
    }
    _t_inspect = time.perf_counter()
    shape, header = inspect_inputs(
        paths, calibration_paths, allow_rgb=rgb_input
    )
    if rgb_input:
        header = header.copy()
        for _key in ("BAYERPAT", "XBAYROFF", "YBAYROFF"):
            header.remove(_key, ignore_missing=True, remove_all=True)
        header["COLORORD"] = ("RGB", "3-layer RGB input")
        header["INPUTRGB"] = (True, "3-layer RGB primary HDU")
    _phases["phase_inspect_s"] = time.perf_counter() - _t_inspect
    if register_grbg and (shape[0] % 2 or shape[1] % 2):
        raise StackError("GRBG registration requires even image width and height.")
    if cfa_split and (shape[0] % 2 or shape[1] % 2):
        raise StackError("CFA split stacking requires even image width and height.")
    # AP-21/C1b (card 56): the black/corrupt guard and the E25 gate/normalize
    # statistics ride ONE contiguous read per frame.  The gate policy is built
    # here (the gate's own condition) so the merged pass can derive both
    # statistics sets from the same array.  Verdicts still resolve at this
    # pipeline point — before --filter-*, the E25 rule, normalize and the
    # paths[0] registration reference see the frame list (the two invariants
    # of the fold: screening precedes registration; the reference is the
    # first KEPT frame).
    ramp_gate_policy_id = "ramp-v1"
    _ramp_policy = None
    if auto_exclude and shape[0] * shape[1] >= _FRAME_REJECTION_MIN_PIXELS:
        from astrostack.quality.auto_exclusion import ExclusionPolicy

        _ramp_policy = ExclusionPolicy()
        ramp_gate_policy_id = _ramp_policy.policy_id
    _t_ramp = time.perf_counter()
    try:
        from astrostack.fits_io import io_read_stats as _irs_ramp

        _io_ramp0 = _irs_ramp()
    except Exception:
        _io_ramp0 = {"calls": 0, "seconds": 0.0, "bytes": 0}
    # C2' (card 84): when the equalize_cfa gains will be needed, collect
    # the four Bayer-class medians ON the screening read (Đ4) instead of
    # re-reading every frame later; the gains cache is seeded from these at
    # its definition below.  ASTROSTACK_CFA_GAINS_RIDE=0 forces the old
    # standalone re-read (kill switch / A/B arm).
    _cfa_medians: dict[Path, dict[str, float]] = {}
    _cosmetic_mads: dict[Path, np.ndarray] = {}
    # Card 121 part 2: the AP-24 warm-site map is built HERE from the flags
    # that ride the screening read (one frame measured once).  The pilot's
    # second full read of every frame is gone; its block is now only the
    # caller's override.  Kill switch: ASTROSTACK_WARM_MAP_FOLD=0 leaves
    # the map unbuilt (the caller's warm_site_map or none).
    _warm_flags: dict[Path, np.ndarray] = {}
    _warm_flags_collect = (
        warm_site_map is None
        and os.environ.get("ASTROSTACK_WARM_MAP_FOLD", "1").strip().lower()
        not in {"0", "off", "false"}
    )
    _collect_cfa_medians = (
        equalize_cfa
        and not rgb_input
        and _cfa_gains_ride_enabled()
        and any(pattern is not None for pattern in patterns)
    )
    rejected_frames, ramp_stats_by_path = _screen_frames(
        paths, shape,
        precomputed=screening_cache,
        rgb_input=rgb_input,
        stat_policy=_ramp_policy,
        workers=workers,
        cfa_patterns=(
            {path: pattern for path, pattern in zip(paths, patterns)
             if pattern is not None}
            if _collect_cfa_medians else None
        ),
        cfa_medians_out=_cfa_medians if _collect_cfa_medians else None,
        cosmetic_mads_out=(_cosmetic_mads if not rgb_input else None),
        warm_flags_out=_warm_flags if _warm_flags_collect else None,
    )
    if rejected_frames:
        rejected_paths = {path for path, _reason in rejected_frames}
        kept = [
            (index, path, pattern)
            for index, (path, pattern) in enumerate(zip(paths, patterns))
            if path not in rejected_paths
        ]
        paths = [path for _index, path, _pattern in kept]
        patterns = [pattern for _index, _path, pattern in kept]
        if frame_weights is not None:
            frame_weights = frame_weights[
                [index for index, _path, _pattern in kept]
            ]
        if _warm_flags_collect:
            _warm_flags = {
                path: flags for path, flags in _warm_flags.items()
                if path not in rejected_paths
            }
        if not paths:
            raise StackError(
                "All input frames were rejected as black or corrupt; "
                "nothing to stack."
            )
        if (
            combine in _THREE_FRAME_COMBINE_METHODS
            and len(paths) < 3
        ):
            if allow_method_fallback:
                print(
                    f"astrostack: notice: '{combine}' needs at least 3 "
                    f"usable frames and only {len(paths)} remain after "
                    f"rejecting {len(rejected_frames)} black/corrupt "
                    "frame(s); falling back to 'median'.",
                    file=sys.stderr,
                    flush=True,
                )
                combine = "median"
            elif combine in {"sigma-clip", "winsorized-sigma", "weighted_sigma_clip"}:
                raise StackError(
                    "Sigma clipping requires at least 3 usable frames after "
                    f"rejecting {len(rejected_frames)} black/corrupt frame(s)."
                )
            else:
                raise StackError(
                    "Linear-fit rejection requires at least 3 usable frames "
                    f"after rejecting {len(rejected_frames)} black/corrupt "
                    "frame(s)."
                )
        print(
            f"{len(rejected_frames)} frames rejected (black/corrupt).",
            file=sys.stderr,
            flush=True,
        )
        _telemetry(
            {
                "event": "frames_rejected",
                "count": len(rejected_frames),
                "reasons": [
                    f"{path.name}: {reason}"
                    for path, reason in rejected_frames[:20]
                ],
            },
            output_path,
        )
    # Optional frame filters (Siril -filter-*): drop frames whose measured
    # FWHM / roundness / background fall outside the requested ranges.
    # Card 121 part 2: build the AP-24 site map from the ridden flags —
    # the algorithm forces the order (the map must exist before the tiles
    # repair) and the screening is the only pass that sees every frame
    # once.  repeat_site_map is pure and the flags are the same
    # cosmetic_correction mask (mask_only, shared class-MADs), so the
    # coordinate list is bit-identical to the old second-read route —
    # pinned by tests/test_warm_repeat_map.py.
    if _warm_flags_collect and warm_site_map is None and _warm_flags:
        from astrostack.cosmetic import (
            REPEAT_MAP_MIN_FRAMES, repeat_site_map,
        )

        _ordered_flags = [
            _warm_flags[path] for path in paths if path in _warm_flags
        ]
        if len(_ordered_flags) >= REPEAT_MAP_MIN_FRAMES:
            _built_map, _built_info = repeat_site_map(_ordered_flags)
            if _built_map.any():
                warm_site_map = _built_map
    if any(
        value is not None
        for value in (
            filter_fwhm_min, filter_fwhm_max, filter_round_min,
            filter_round_max, filter_bkg_min, filter_bkg_max,
        )
    ):
        _t_filter = time.perf_counter()
        try:
            from astrostack.quality.analyzer import analyze_fits_quality

            kept_indices = []
            for index, path in enumerate(paths):
                try:
                    report = analyze_fits_quality(path)
                except Exception:
                    kept_indices.append(index)
                    continue
                fwhm = report.median_fwhm_px
                rnd = report.median_ellipticity
                bkg = report.background_median
                ok = True
                if filter_fwhm_min is not None and (fwhm is None or fwhm < filter_fwhm_min):
                    ok = False
                if filter_fwhm_max is not None and (fwhm is None or fwhm > filter_fwhm_max):
                    ok = False
                if filter_round_min is not None and (rnd is None or rnd < filter_round_min):
                    ok = False
                if filter_round_max is not None and (rnd is None or rnd > filter_round_max):
                    ok = False
                if filter_bkg_min is not None and (bkg is None or bkg < filter_bkg_min):
                    ok = False
                if filter_bkg_max is not None and (bkg is None or bkg > filter_bkg_max):
                    ok = False
                if ok:
                    kept_indices.append(index)
            if kept_indices and len(kept_indices) != len(paths):
                paths = [paths[i] for i in kept_indices]
                patterns = [patterns[i] for i in kept_indices]
                if frame_weights is not None:
                    frame_weights = frame_weights[kept_indices]
                print(
                    f"astrostack: frame filters kept {len(paths)} of "
                    f"{len(kept_indices) + (len(paths) - len(kept_indices))} frames.",
                    file=sys.stderr,
                    flush=True,
                )
            if not paths:
                raise StackError("All frames were removed by --filter-* thresholds.")
        except StackError:
            raise
        except Exception as exc:
            print(f"astrostack: frame filtering skipped: {exc}", file=sys.stderr, flush=True)
        _phases["phase_filter_s"] = time.perf_counter() - _t_filter
    # E25 dawn-ramp auto-exclusion gate (card 41 PR3, adjudication ruling 3):
    # runs AFTER the --filter-* block and BEFORE the normalize pre-pass and
    # reference selection, splicing paths/patterns/frame_weights exactly like
    # that block does — so the IKSS normalize statistics, the auto-weight
    # pre-pass and the paths[0] registration reference only ever see kept
    # frames.  Non-destructive: every verdict is logged; --keep-ramp-frames
    # audits without excluding.  Frames below the black/corrupt check's own
    # 32x32 statistics floor are gate-exempt by the same convention
    # (_frame_rejection_reason: "content statistics are not meaningful for
    # tiny test or probe frames") — a 1/4 downsample of a 2x2 probe frame
    # holds one sample and no ramp rule is defined over it.
    ramp_gate_excluded: list[tuple[str, str, float, float]] = []
    ramp_norm_cache: tuple[np.ndarray, np.ndarray] | None = None
    gate_stats: list | None = None
    if _ramp_policy is not None:
        try:
            # C1b (card 56): the gate's per-frame statistics were already
            # computed by the merged screening pass on the same contiguous
            # read as the black/corrupt guard (the old collect_ramp_stats
            # submission here was a second whole-frame read of every frame).
            # Rebuilt against the CURRENT paths: --filter-* may have spliced
            # since screening, and kept_indices below index into this list.
            gate_stats = [ramp_stats_by_path[path] for path in paths]
        except StackError:
            raise
        except Exception as exc:
            # No silent fallback (doctrine 26 rule 5): a gate that cannot
            # deliver its statistics must stop the run loudly, never degrade
            # to warn-only exclusion (adjudication 25 §3).
            raise StackError(f"auto-exclusion gate failed: {exc}") from exc
    # P1.4: the full-image normalization pre-pass and the auto-weight pre-pass
    # are independent CPU/I-O passes over the same frame set — run them
    # concurrently so one full read of the set is hidden behind the other.
    # When the E25 gate already measured the kept frames' 1/4 downsample,
    # the normalize stats come from that cache and no second full read of
    # the set happens (card 41 §B.1 dedup).
    _norm_future = None
    if normalize != "none":
        _t_norm = time.perf_counter()
        if gate_stats is not None and not normalize.endswith("-rgb"):
            # E25 dedup: the merged screening pass (card 56 / C1b) already
            # measured every kept frame's 1/4 downsample ON the guard's read
            # and cached the per-channel median/MAD pairs; normalize consumes
            # that cache at the P1.1 site below — no second full read, no
            # second dispatch.
            # rgb modes bypass: the gate pools the CFA mosaic into one
            # scalar per frame, which cannot feed per-channel coefficients.
            pass
        elif normalize.endswith("-rgb"):
            # R5: rgb coefficients are estimated at the P1.1 join site below
            # (same thread-pool helper as the mono estimator) — no pre-pass
            # future so the mono estimator never runs needlessly.
            pass
        else:
            try:
                _norm_pool = ThreadPoolExecutor(max_workers=1)
                _norm_future = _norm_pool.submit(
                    _estimate_frame_normalization, paths, shape, workers
                )
            except Exception:
                _norm_future = None
    if combine in {"weighted", "weighted_sigma_clip"} and weight_source == "uniform":
        if auto_weight:
            # Auto-weight pre-pass (Siril parity P1.2): measure each *kept*
            # frame's star count / FWHM / SNR on a center crop, robustly
            # normalize + MAD-clamp, and optionally zero the weakest frames
            # via a percentile clip.  Runs on the CPU pool; I/O is bounded
            # by the same _OpenFitsLimiter as the rest of the stack.
            _t_weights = time.perf_counter()
            auto_kwargs = {
                "clip_percentile": weight_auto_clip,
                "telemetry_path": output_path,
            }
            if rgb_input:
                # Only RGB runs add the keyword: existing 2D wrappers and
                # monkeypatched pre-passes keep their historical signature.
                auto_kwargs["rgb_input"] = True
            frame_weights, auto_raw_scores = _compute_auto_weights(
                paths,
                shape,
                **auto_kwargs,
            )
            _phases["phase_weights_s"] = time.perf_counter() - _t_weights
            weight_source = "auto"
            n_zeroed = int((frame_weights == 0.0).sum())
            print(
                f"astrostack: auto-weight: median raw score "
                f"{np.median(auto_raw_scores):.4g}; "
                f"{n_zeroed}/{len(paths)} frame(s) zero-weighted by the "
                f"{weight_auto_clip:g}% clip.",
                file=sys.stderr,
                flush=True,
            )
            _telemetry(
                {
                    "event": "weights_auto",
                    "n_frames": len(paths),
                    "zeroed": n_zeroed,
                    "clip_percentile": weight_auto_clip,
                    "scores": [round(float(s), 6) for s in auto_raw_scores],
                },
                output_path,
            )
        else:
            frame_weights = np.ones(len(paths), dtype=np.float64)
            print(
                f"astrostack: notice: --combine {combine} uses uniform "
                "weights because no --quality-from file was given; every "
                "usable frame contributes equally.",
                file=sys.stderr,
                flush=True,
            )
    # E25 gate resolution (card 41 §B): join the concurrent gate stats pass,
    # decide exclusions, and splice the frame list BEFORE normalize and
    # reference selection consume it.  The join happens after the auto-weight
    # pre-pass completed, so the two independent I/O pre-passes overlapped
    # (P1.4).  Auto-weight above ran over the pre-splice set; excluded frames
    # are typically a small tail, and their weights are sliced off here.
    if gate_stats is not None:
        try:
            from astrostack.quality.auto_exclusion import decide_exclusions

            ramp_stats = gate_stats
            decision = decide_exclusions(
                stats=ramp_stats, policy=_ramp_policy, apply=not keep_ramp_frames
            )
            gated = [v for v in decision.verdicts if v.verdict != "KEEP"]
            for v in gated:
                print(
                    f"astrostack: auto-exclude [{v.rule}] {v.name}: "
                    f"median {v.median:.6g} = {v.ratio_vs_ref:.2f}x series "
                    f"median M*={decision.m_star:.6g}",
                    file=sys.stderr,
                    flush=True,
                )
            if gated:
                applied = "kept (override)" if keep_ramp_frames else "excluded"
                print(
                    f"astrostack: auto-exclusion [{decision.policy_id}] "
                    f"{applied} {len(gated)} of {len(paths)} frame(s) "
                    f"(M*={decision.m_star:.6g}, "
                    f"r2={'fired' if decision.r2_fired else 'silent'}).",
                    file=sys.stderr,
                    flush=True,
                )
                _telemetry(
                    {
                        "event": "frames_auto_excluded",
                        "count": len(gated),
                        "policy": decision.policy_id,
                        "m_star": round(float(decision.m_star), 6),
                        "keep_ramp_frames": bool(keep_ramp_frames),
                        "r2_fired": decision.r2_fired,
                        "r2_onset": decision.r2_onset,
                        "window_rho": (
                            None if decision.window_rho is None
                            else round(float(decision.window_rho), 6)
                        ),
                        "reasons": [
                            {
                                "name": v.name,
                                "median": round(float(v.median), 6),
                                "ratio_vs_ref": (
                                    round(float(v.ratio_vs_ref), 6)
                                    if math.isfinite(v.ratio_vs_ref)
                                    else None
                                ),
                                "rule": v.rule,
                            }
                            for v in gated
                        ],
                    },
                    output_path,
                )
            ramp_gate_excluded = [
                (v.name, v.rule, float(v.median), float(v.ratio_vs_ref))
                for v in gated
            ]
            if gated and not keep_ramp_frames:
                kept_indices = list(decision.kept_indices)
                paths = [paths[i] for i in kept_indices]
                patterns = [patterns[i] for i in kept_indices]
                if frame_weights is not None:
                    frame_weights = frame_weights[kept_indices]
                # R48/A1 (research 47 §2.1): the E25 splice must re-check the
                # same minimum-3-frames contract the black/corrupt splice
                # enforces above (that block had the re-check, this splice
                # did not — the asymmetry IS the bug).  Without it, a series
                # that reaches the gate at exactly 3 usable frames and loses
                # one more to R1/R2 stacks silently with n=2: sigma-clip's
                # 2-sample sigma makes |dev|/sigma == 1 for every sample, so
                # "rejection" degenerates into a plain 2-frame mean while the
                # header still claims SIGLOW/SIGHIGH/SIGITER, and
                # linear-fit/winsorized crash LATE, after registration.
                # Same demotion/raise contract, same notice style.
                if (
                    combine in _THREE_FRAME_COMBINE_METHODS
                    and len(paths) < 3
                ):
                    if allow_method_fallback:
                        print(
                            f"astrostack: notice: '{combine}' needs at least 3 "
                            f"usable frames and only {len(paths)} remain after "
                            "the auto-exclusion gate excluded "
                            f"{len(gated)} frame(s); falling back to 'median'.",
                            file=sys.stderr,
                            flush=True,
                        )
                        combine = "median"
                    elif combine in {"sigma-clip", "winsorized-sigma", "weighted_sigma_clip"}:
                        raise StackError(
                            "Sigma clipping requires at least 3 usable frames "
                            "after the auto-exclusion gate excluded "
                            f"{len(gated)} frame(s)."
                        )
                    else:
                        raise StackError(
                            "Linear-fit rejection requires at least 3 usable "
                            "frames after the auto-exclusion gate excluded "
                            f"{len(gated)} frame(s)."
                        )
            # Normalize dedup (card 41 §B.1): the gate pass already read the
            # 1/4 downsample of every KEPT frame; hand its per-channel
            # median/MAD pairs to the normalize site below so it never
            # re-reads the set.  Same reference-degeneracy contract as
            # _estimate_frame_normalization (non-finite reference -> None).
            kept_stats = [ramp_stats[i] for i in decision.kept_indices]
            if kept_stats:
                loc = np.stack([np.asarray(s.locations, dtype=np.float64) for s in kept_stats])
                scl = np.stack([np.asarray(s.scales, dtype=np.float64) for s in kept_stats])
                if loc.ndim == 2 and loc.shape[1] == 1:
                    loc = loc[:, 0]
                    scl = scl[:, 0]
                if np.isfinite(loc[0]).all() and np.isfinite(scl[0]).all():
                    ramp_norm_cache = (loc, scl)
        except StackError:
            raise
        except Exception as exc:
            # No silent fallback (doctrine 26 rule 5): a crashed gate that
            # proceeded would be warn-only exclusion — exactly what the
            # adjudication forbids.  Per-frame read failures are already
            # NaN statistics inside frame_stats_from_data; anything escaping
            # here is a gate failure and must stop the run loudly.
            raise StackError(f"auto-exclusion gate failed: {exc}") from exc
        _phases["phase_ramp_gate_s"] = time.perf_counter() - _t_ramp
    if reference_path is not None and len(paths) >= 2:
        _ref_target = Path(reference_path)
        _ref_idx = next(
            (
                i for i, p in enumerate(paths)
                if p == _ref_target or p.name == _ref_target.name
            ),
            None,
        )
        if _ref_idx is not None and _ref_idx > 0:
            _order = [_ref_idx] + [i for i in range(len(paths)) if i != _ref_idx]
            paths = [paths[i] for i in _order]
            patterns = [patterns[i] for i in _order]
            if frame_weights is not None:
                frame_weights = frame_weights[_order]
            if ramp_norm_cache is not None:
                ramp_norm_cache = (
                    ramp_norm_cache[0][_order],
                    ramp_norm_cache[1][_order],
                )
            if _norm_future is not None:
                try:
                    _norm_future.cancel()
                except Exception:
                    pass
                _norm_future = None
            print(
                f"astrostack: registration reference anchored to midpoint frame {paths[0].name}",
                file=sys.stderr,
                flush=True,
            )
    try:
        _io_ramp1 = _irs_ramp()
        _phases["phase_ramp_read_calls"] = _io_ramp1["calls"] - _io_ramp0["calls"]
        _phases["phase_ramp_read_s"] = round(
            _io_ramp1["seconds"] - _io_ramp0["seconds"], 3)
        _phases["phase_ramp_read_mb"] = round(
            (_io_ramp1["bytes"] - _io_ramp0["bytes"]) / 1e6, 1)
    except Exception:
        pass
    # P1.1: global full-image normalization (Siril -norm=addscale class).
    # Replaces per-tile statistics with per-frame location/scale estimated
    # once on 1/4-downsampled full reads, so a sky gradient cannot create
    # grid seams where two tiles of the same frame were normalized against
    # different backgrounds. Falls back to the historical per-tile helper
    # (with a notice) if the estimate is unavailable.
    norm_coeffs = None
    normalize_global = True
    if normalize != "none":
        try:
            if normalize.endswith("-rgb"):
                # R5: per-channel coefficients. The E25 gate cache pools the
                # CFA mosaic into one scalar per frame — unusable here, so
                # the rgb stats always compute fresh from the Bayer sites.
                norm_coeffs = _estimate_frame_normalization_cfa(
                    paths, shape, workers=workers
                )
            elif ramp_norm_cache is not None:
                # E25 dedup: stats measured by the gate's shared 1/4-downsample
                # pass over the kept frames (card 41 §B.1) — no re-read.
                norm_coeffs = ramp_norm_cache
            elif _norm_future is not None:
                norm_coeffs = _norm_future.result()
            else:
                norm_coeffs = _estimate_frame_normalization(
                    paths, shape, workers=workers
                )
            if norm_coeffs is not None:
                _telemetry(
                    {
                        "event": "normalize_stats",
                        "mode": normalize,
                        "n_frames": len(paths),
                        "locations": [
                            round(float(v), 4) for v in norm_coeffs[0].ravel()
                        ][:32],
                        "scales": [
                            round(float(v), 4) for v in norm_coeffs[1].ravel()
                        ][:32],
                    },
                    output_path,
                )
            else:
                normalize_global = False
                print(
                    "astrostack: notice: full-image normalization stats are "
                    "not computable (reference frame degenerate); falling "
                    "back to per-tile normalization.",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as exc:
            norm_coeffs = None
            normalize_global = False
            print(
                f"astrostack: notice: full-image normalization skipped "
                f"({exc}); falling back to per-tile normalization.",
                file=sys.stderr,
                flush=True,
            )
    if _norm_future is not None:
        _norm_pool.shutdown(wait=True)
    if normalize != "none":
        # Wall time spans submission -> result collection, so when the
        # auto-weight pre-pass runs concurrently it overlaps phase_weights_s;
        # both are honest wall times (they do not sum to serialized cost).
        _phases["phase_normalize_s"] = time.perf_counter() - _t_norm

    # R50 (research 47 A3 / §2.3): equalize_cfa gains are WHOLE-FRAME
    # per-frame statistics.  Estimate them once per frame — full read,
    # 1/4-downsampled per-parity-class medians, the CFA analogue of the
    # IKSS sampling above — and hand the same gains to every tile of that
    # frame.  Estimating them per tile instead made the gains tile-dependent
    # (nebula corner vs sky corner): tile-grid colour steps and destroyed
    # spatial channel structure.  The cache is per-run (never module-level:
    # tests and resume overwrite frame files between runs) and the provider
    # is shared by every equalize route below (per-frame tile prep, planes
    # prep, fused GPU batch, CUDA identity batch, device-warp batch).
    # Concurrent first-touch may compute the same frame twice — the result
    # is deterministic, setdefault keeps one entry, and the loser is
    # garbage-collected.
    # C2' (card 84): seed from the class medians collected on the C1b
    # screening read — no frame is re-read for its gains (Chronos Đ4).
    # Frames the pass did not cover (gate off, rgb_input, tiny) fall back
    # to the lazy whole-frame reader in _frame_cfa_gains below — the values
    # are bit-identical (same _cfa_class_medians on the same pixels).
    cfa_gain_cache: dict[Path, dict[str, float] | None] = {
        path: _cfa_gains_from_medians(medians, "green")
        for path, medians in _cfa_medians.items()
    }
    cfa_gain_lock = threading.Lock()

    # Card 89: per-frame colour-class floors for the cosmetic gates —
    # whole-frame statistics (the window-local statistic made the hot/warm
    # thresholds depend on the tile geometry: the S27-remainder root cause,
    # card 88 s2c).  The screening pass computes them ON its read (Đ4);
    # frames it did not cover fall back to one lazy whole-frame read per
    # run.  Semantics: the floors describe the RAW frame — with a flat the
    # calibrated noise is scaled per pixel (documented edge; flats are a
    # distinct regime in this product — card 54 disables equalize_cfa when
    # a flat exists).
    cosmetic_mad_cache: dict[Path, np.ndarray] = {
        path: mads for path, mads in _cosmetic_mads.items()
    }
    cosmetic_mad_lock = threading.Lock()

    raw_pool = RawFramePool(paths, shape, _read_tile, rgb_input=rgb_input)
    _raw_pool_finalizer = weakref.finalize(raw_pool, raw_pool.close)

    def _full_frame_reader(path: Path) -> np.ndarray:
        return raw_pool.get_full(path, preserve_uint16=True)

    def _region_reader(
        path: Path,
        y_start: int,
        y_end: int,
        x_start: int = 0,
        x_end: int | None = None,
        *,
        preserve_uint16: bool = False,
    ) -> np.ndarray:
        return raw_pool.read_region(
            path,
            y_start,
            y_end,
            x_start,
            x_end,
            preserve_uint16=preserve_uint16,
        )

    def _frame_cosmetic_class_mads(path: Path) -> np.ndarray:
        with cosmetic_mad_lock:
            if path in cosmetic_mad_cache:
                return cosmetic_mad_cache[path]
        from astrostack.cosmetic import _class_mads_from

        raw_arr = _full_frame_reader(path)
        mads = _class_mads_from(
            raw_arr
            if getattr(raw_arr, "dtype", None) == np.uint16
            else np.asarray(raw_arr, dtype=np.float32)
        )
        with cosmetic_mad_lock:
            return cosmetic_mad_cache.setdefault(path, mads)

    def _frame_cfa_gains(
        path: Path, pattern: str | None
    ) -> dict[str, float] | None:
        if pattern is None:
            return None
        with cfa_gain_lock:
            if path in cfa_gain_cache:
                return cfa_gain_cache[path]
        gains = _estimate_frame_cfa_gains(
            path, pattern, shape, image_reader=_full_frame_reader
        )
        with cfa_gain_lock:
            return cfa_gain_cache.setdefault(path, gains)

    # ---- Split-half sentinel setup (DESIGN_SENTINEL_STACKING) ----
    # The sentinel is a pure observer on the prepared frame stream: the
    # main combiners are untouched, so the stack output is byte-identical
    # with and without it (Step-4 batch invariance holds by construction).
    sentinel_active = sentinel_map is not None or sentinel_repair
    sentinel_off = False
    sentinel_groups: np.ndarray | None = None
    sentinel_grouping_label = ""
    sentinel_map_path: Path | None = None
    z_trig = DEFAULT_Z_TRIG if sentinel_k is None else float(sentinel_k)
    cap_percent = DEFAULT_CAP_PERCENT if sentinel_cap is None else float(sentinel_cap)
    sentinel_weights: np.ndarray | None = None
    if sentinel_active:
        if sentinel_repair and drizzle:
            raise StackError(
                "--sentinel-repair cannot run with --drizzle: the repair "
                "pass must update the rejection sidecar before the drizzle "
                "pass consumes it. Run --sentinel-repair without --drizzle."
            )
        sentinel_map_path = (
            Path(sentinel_map).resolve()
            if sentinel_map is not None
            else sentinel_sidecar_path(output_path)
        )
        if (
            sentinel_map_path in paths
            or sentinel_map_path == output_path
            or sentinel_map_path in calibration_paths
        ):
            raise StackError(
                "The sentinel-map path must not collide with an input, "
                "calibration, or output file."
            )
        sentinel_map_path.parent.mkdir(parents=True, exist_ok=True)
        weights_for_deal = (
            frame_weights
            if sentinel_grouping == "wbal"
            and combine in {"weighted", "weighted_sigma_clip"}
            and frame_weights is not None
            else None
        )
        if sentinel_seed is not None:
            seed = int(sentinel_seed)
        else:
            seed = grouping_seed(
                [
                    (fingerprint["path"], fingerprint["size"], fingerprint["mtime_ns"])
                    for fingerprint in (
                        _file_fingerprint(path) for path in paths
                    )
                ],
                sentinel_grouping,
            )
        sentinel_groups, group_info = build_sentinel_groups(
            len(paths),
            weights_for_deal,
            mode=sentinel_grouping,
            seed=seed,
        )
        sentinel_grouping_label = (
            f"{group_info['mode']}/seed={group_info['seed']}"
        )
        if min(group_info["n_a"], group_info["n_b"]) < 3:
            # DESIGN 1c: fewer than 3 frames in either group -> sentinel
            # disabled, sidecar written all-NaN, no analysis (telemetry
            # event sentinel_off).
            sentinel_off = True
            _telemetry(
                {
                    "event": "sentinel_off",
                    "n_frames": len(paths),
                    "n_a": group_info["n_a"],
                    "n_b": group_info["n_b"],
                },
                output_path,
            )
        elif sentinel_grouping == "wbal" and weights_for_deal is not None:
            sentinel_weights = np.asarray(frame_weights, dtype=np.float64)
        elif sentinel_grouping == "wbal":
            # Weighted deal requested without weighted combine: the greedy
            # deal already degenerated to the plain random deal.
            sentinel_weights = None
        # The sentinel accumulators must mirror the MAIN combiner's
        # weighting semantics: only the weighted combine families apply
        # per-frame weights (sigma-clip ignores them by design), so only
        # those accumulate (sum w*x, sum w) moments.
        if combine not in {"weighted", "weighted_sigma_clip"}:
            sentinel_weights = None
        _telemetry(
            {
                "event": "sentinel_groups",
                "mode": group_info["mode"],
                "seed": group_info["seed"],
                "n_a": group_info["n_a"],
                "n_b": group_info["n_b"],
                "excluded": group_info["excluded"],
            },
            output_path,
        )
    if combine != requested_combine:
        _telemetry(
            {
                "event": "method_fallback",
                "requested": requested_combine,
                "used": combine,
                "frames": len(paths),
            },
            output_path,
        )
    light_exposures = [_calibration_metadata(path)[2] for path in paths]
    known_exposures = [value for value in light_exposures if value is not None]
    if known_exposures and len(known_exposures) != len(paths):
        raise StackError(
            "Light-frame exposure metadata is missing from some inputs; "
            "cannot verify matched exposures."
        )
    for path, exposure in zip(paths[1:], light_exposures[1:]):
        if exposure is not None and not math.isclose(
            known_exposures[0],
            exposure,
            rel_tol=1e-3,
            abs_tol=1e-6,
        ):
            raise StackError(
                f"Light exposure mismatch for {path}: {exposure:g}s does not "
                f"match {known_exposures[0]:g}s. Exposure normalization is "
                "not implemented."
            )
    total_exposure = sum(known_exposures) if known_exposures else None
    dark_scale = 1.0
    dark_metadata = master_metadata.get("dark")
    if dark_metadata is not None and dark_metadata[2] is not None:
        dark_exposure = dark_metadata[2]
        for path, light_exposure in zip(paths, light_exposures):
            if light_exposure is not None and not math.isclose(
                dark_exposure,
                light_exposure,
                rel_tol=1e-3,
                abs_tol=1e-6,
            ):
                if dark_exposure > 0:
                    dark_scale = light_exposure / dark_exposure
    masters_dark_scale = dark_scale
    # Dark optimization pre-pass (card 38 §4): after the masters load and
    # the E25 splice above (the k0 set is the KEPT frame set), before the
    # tile loop.  One 1/4-downsampled full-frame read per frame; the pure
    # golden-section core raises on degenerate frames (no silent path).
    dark_scales: dict[Path, float] | None = None
    dark_optim_policy_id = "darkopt-v1"
    dark_optim_evals = 0
    dark_optim_stats: tuple[float, float, float] | None = None
    if dark_optim:
        _t_dopt = time.perf_counter()
        from astrostack.quality.dark_optimization import DarkOptimParams

        dopt_params = DarkOptimParams()
        dark_optim_policy_id = dopt_params.policy_id
        k0_values, dark_optim_evals = _estimate_dark_optim_scales(
            paths,
            masters["dark"],
            shape,
            bias_path=masters["bias"],
            params=dopt_params,
            workers=workers,
        )
        dark_scales = dict(zip(paths, k0_values))
        k0_min = float(min(k0_values))
        k0_median = float(np.median(k0_values))
        k0_max = float(max(k0_values))
        dark_optim_stats = (k0_min, k0_median, k0_max)
        print(
            f"astrostack: dark-optim [{dark_optim_policy_id}]: per-frame "
            f"k0 median {k0_median:.6g} (min {k0_min:.6g}, max {k0_max:.6g}) "
            f"over {len(paths)} frame(s); {dark_optim_evals} objective "
            "evaluations.",
            file=sys.stderr,
            flush=True,
        )
        if masters_dark_scale != 1.0:
            # Both policies engaged: per-frame k0 REPLACES the single
            # exposure-ratio scalar (card 38 §4 — Siril -opt semantics: the
            # fitted scale absorbs the exposure/temperature mismatch per
            # frame).  Loud about which won and why; the exposure ratio
            # stays the default whenever --dark-optim is off.
            print(
                f"astrostack: notice: --dark-optim replaced the "
                f"exposure-ratio dark scale {masters_dark_scale:.6g} with "
                "per-frame k0 values (Siril calibrate -opt semantics: the "
                "fitted scale already absorbs the exposure/temperature "
                "mismatch per frame).",
                file=sys.stderr,
                flush=True,
            )
        _telemetry(
            {
                "event": "dark_optim",
                "policy": dark_optim_policy_id,
                "k0_median": round(k0_median, 6),
                "k0_min": round(k0_min, 6),
                "k0_max": round(k0_max, 6),
                "frames": len(paths),
                "objective_evals": dark_optim_evals,
                "exposure_ratio_suppressed": masters_dark_scale != 1.0,
            },
            output_path,
        )
        _phases["phase_dark_optim_s"] = time.perf_counter() - _t_dopt

    def _frame_dark_scale(path: Path) -> float:
        """Per-frame dark scale: dark-optim k0 when engaged, else the
        single exposure-ratio scalar (card 38 §4 hook contract)."""
        if dark_scales is not None:
            return dark_scales[path]
        return dark_scale
    explicit_device = device
    device_info: dict | None = None
    tile_mb_auto = tile_mb is None
    _t_setup = time.perf_counter()
    if device == "auto":
        from astrostack.device import detect_device

        device_info = detect_device()
        device = str(device_info.get("device", "cpu"))
        if device == "cpu" and os.environ.get(
            "ASTROSTACK_GPU", "auto"
        ).strip().lower() in ("0", "false", "off", "no"):
            # Loud CPU posture (PR4+5): the user's ASTROSTACK_GPU=0 escape
            # resolved auto to the CPU backend — say so on stderr instead
            # of silently stacking on CPU.
            print(
                "astrostack: ASTROSTACK_GPU=0 — running the CPU backend.",
                file=sys.stderr,
                flush=True,
            )
    if device == "cpu" and explicit_device != "auto":
        # Explicit CPU request: state it, and state that no CUDA context is
        # created.  Without this line a CPU run is indistinguishable from a
        # silent GPU fallback in the log (audit 2026-11-10: an agent measured
        # 5.8 GB of VRAM during a "--backend cpu" stack and could not tell
        # whether the stacker or the neighbouring training run owned it).
        print(
            f"astrostack: --backend {explicit_device} — CPU backend, "
            "no CUDA context will be created.",
            file=sys.stderr,
            flush=True,
        )
    try:
        backend = create_backend(device)
    except BackendError:
        if explicit_device == "auto" and device == "cuda":
            print(
                "astrostack: CUDA backend unavailable; continuing on CPU.",
                file=sys.stderr,
                flush=True,
            )
            device = "cpu"
            backend = create_backend("cpu")
        else:
            raise
    if tile_mb is None or workers in (None, 0):
        try:
            from astrostack.device import adaptive_config

            adaptive = adaptive_config(device_info)
        except Exception:
            adaptive = {}
        if tile_mb is None:
            tile_mb = int(adaptive.get("recommended_tile_mb") or 128)
        if workers in (None, 0):
            threads = adaptive.get("threads")
            workers = (
                max(1, int(threads))
                if threads
                else max(1, (os.cpu_count() or 2) - 1)
            )
    # Plan item 9 perf wiring (card 33, minimal grid/batch scope): resolve
    # the frozen planner grid BEFORE the run scope opens below, so the
    # first-run collect latch survives ``begin_run``'s reset.  With the
    # default cache-gated auto and a cold cache this is a no-op probe
    # collect — legacy sizing (byte-identical run).  The OOM-halving ladder
    # downstream keeps working unchanged: it halves the (possibly
    # plan-applied) tile and logs every attempt.
    _plan_tile_mb, _plan_batch_pin, _plan_event = _perf_resolve_plan_grid(
        shape=shape,
        n_frames=len(paths),
        stages=_perf_pipeline_stages(
            combine=combine,
            register_grbg=register_grbg,
            cfa_split=cfa_split,
            drizzle=drizzle,
        ),
        device=device,
        device_info=device_info,
        tile_mb_auto=tile_mb_auto,
    )
    _plan_batch_prev = None
    if _plan_batch_pin is not None:
        _plan_batch_prev = os.environ.get("ASTROSTACK_CUDA_BATCH")
        os.environ["ASTROSTACK_CUDA_BATCH"] = str(_plan_batch_pin)
    if _plan_tile_mb is not None:
        tile_mb = _plan_tile_mb
    if _plan_event is not None:
        _telemetry(_plan_event, output_path)
    vram_free_mb = 0
    if device == "cuda":
        try:
            vram_free_mb = int(backend.available_memory() // (1024 * 1024))
        except Exception:
            vram_free_mb = int((device_info or {}).get("vram_free_mb", 0) or 0)
        if vram_free_mb > 0 and tile_mb > 0.5 * vram_free_mb:
            print(
                f"astrostack: warning: --tile-mb {tile_mb} exceeds half of "
                f"the free VRAM ({vram_free_mb} MiB); consider a smaller "
                "--tile-mb.",
                file=sys.stderr,
                flush=True,
            )
    elif explicit_device == "cpu" and not tile_mb_auto and tile_mb > 256:
        print(
            f"astrostack: warning: --tile-mb {tile_mb} is a large working "
            "budget for CPU stacking; reduce it if the run becomes "
            "memory-bound.",
            file=sys.stderr,
            flush=True,
        )
    _phases["phase_setup_s"] = time.perf_counter() - _t_setup
    registration_workers = (
        _cpu_worker_count()
        if workers == 1 and device == "cuda"
        else workers
    )
    _t_reg = time.perf_counter()
    registration_cache_path = _registration_cache_path(output_path)
    if (
        registration_cache_path == output_path
        or registration_cache_path in paths
        or registration_cache_path in calibration_paths
    ):
        raise StackError(
            "The registration-cache path must not collide with an input, "
            "calibration, or output file."
        )
    registrations: list[RegistrationEstimate]
    if register_grbg or rgb_input:
        # Persisted registration estimates (DESIGN 3 step 1): the JSON
        # sidecar is keyed by per-frame fingerprints + a registration-only
        # config hash, so a repeat/resume run reuses measured offsets and
        # the targeted repair pass aligns pixel-identically to the main
        # pass.  Any mismatch (edited frame, changed settings) recomputes
        # and rewrites — never silently applies stale offsets (S3-2).
        registration_cache_hash = _registration_cache_config(
            paths,
            shape=shape,
            model=registration_model,
            saturation_limits=saturation_limits if reject_saturated else {},
            cfa_patterns={
                path: pattern for path, pattern in zip(paths, patterns)
                if pattern is not None
            },
            warm_fraction=warm_fraction,
            min_quality=registration_min_quality,
            rgb_input=rgb_input,
        )
        registrations = _load_registration_cache(
            registration_cache_path,
            config_hash=registration_cache_hash,
            n_frames=len(paths),
        ) or []
        if registrations:
            print(
                "astrostack: reusing persisted registration estimates "
                f"({registration_cache_path.name}).",
                file=sys.stderr,
                flush=True,
            )
            _telemetry(
                {"event": "registration_cache", "hit": True}, output_path
            )
        else:
            registrations = _estimate_registrations(
                paths,
                shape,
                rgb_input=rgb_input,
                model=registration_model,
                saturation_limits=saturation_limits if reject_saturated else {},
                cfa_patterns={
                    path: pattern for path, pattern in zip(paths, patterns)
                    if pattern is not None
                },
                warm_fraction=warm_fraction,
                workers=min(registration_workers, 8),
                use_gpu=isinstance(backend, CudaBackend),
                # Cards 89/90: share the per-frame colour-class floors with
                # the engine cache — one computation per frame per run.
                cosmetic_mads_for=_frame_cosmetic_class_mads,
                min_quality=registration_min_quality,
                on_telemetry=lambda event: _telemetry(event, output_path),
                image_reader=_full_frame_reader,
            )
            _write_registration_cache(
                registration_cache_path,
                config_hash=registration_cache_hash,
                shape=shape,
                estimates=registrations,
            )
    else:
        registrations = [
            RegistrationEstimate(
                source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                response=1.0,
                method="IDENTITY",
                dx=0.0,
                dy=0.0,
            )
            for _ in paths
        ]
    _phases["phase_registration_s"] = time.perf_counter() - _t_reg
    # Release the CuPy pool cache the registration pre-pass may have filled
    # (device-side cosmetic/debayer batches): cached blocks count against
    # device-free, so tile sizing below would see ~0 free VRAM and shrink
    # to absurd budgets (observed: available_memory() 91 MB after a 150-frame
    # registered pre-pass, ~0 on larger sets -> "cannot hold one pixel").
    try:
        if isinstance(backend, CudaBackend):
            backend._cp.get_default_memory_pool().free_all_blocks()
    except Exception as exc:
        # Not fatal, but never silent: the cached blocks still count as used,
        # so tile sizing sees less free VRAM and shrinks the tile budget.
        print(
            "astrostack: could not release the CUDA memory pool "
            f"({type(exc).__name__}: {exc}); tile sizing may under-use VRAM.",
            file=sys.stderr,
            flush=True,
        )
        _telemetry(
            {
                "event": "vram_pool_free_failed",
                "reason": f"{type(exc).__name__}: {exc}",
            },
            output_path,
        )
    jobs = list(zip(paths, registrations, patterns))
    _telemetry(
        {
            "event": "phases",
            "n_frames": len(paths),
            "n_jobs": len(jobs),
            "method": combine,
            "device": device,
            **_phases,
            **{f"hot_{k}_s": round(v, 3) for k, v in _HOT.items()},
            **{f"hotbk_{k}_s": round(v, 3) for k, v in _HOTBK.items()},
        },
        output_path,
    )
    _telemetry(
        {
            "event": "dispatch",
            "device": device,
            "tile_mb": int(tile_mb),
            "workers": int(workers),
            "vram_free_mb": vram_free_mb,
        },
        output_path,
    )
    stack_shape = (shape[0] // 2, shape[1] // 2) if cfa_split else shape
    if rejection_map is not None and not (
        drizzle and Path(rejection_map).is_file()
    ):
        mask_generating = True
    else:
        mask_generating = False
    if sentinel_active and not sentinel_off:
        # The sentinel observer adds two float64 (sum, sumsq) planes plus a
        # count plane per group per channel (DESIGN 2a: ~28-40 B/sample vs
        # the frame cube's 4-6 B) — shrink the tile area so the extra
        # accumulator planes fit the same budget (measured in the S4
        # overhead gate).
        sentinel_tile_mb = max(1.0, tile_mb * 0.55)
    else:
        sentinel_tile_mb = tile_mb
    if drizzle:
        # The drizzle pass holds the output block (2 float64 arrays at
        # scale**2 pixels) plus one aligned frame tile at a time; size the
        # tile grid with a reduced budget so the scatter temporaries fit.
        drizzle_budget = max(1, int(sentinel_tile_mb * 2 // 5))
        rows_per_tile, columns_per_tile = _stack_tile_shape(
            stack_shape,
            tile_rows,
            drizzle_budget,
            backend,
            channels=3,
            frame_count=len(paths),
            robust=mask_generating,
        )
    else:
        rows_per_tile, columns_per_tile = _stack_tile_shape(
            stack_shape,
            tile_rows,
            sentinel_tile_mb,
            backend,
            channels=3 if (register_grbg or cfa_split or rgb_input) else 1,
            frame_count=len(paths),
            robust=combine in _TILE_BUFFERING_COMBINE_METHODS
            or (mask_generating and combine in {"sigma-clip", "winsorized-sigma"}),
        )
    if drizzle:
        drizzle_out_h = int(math.floor(stack_shape[0] * drizzle_scale + 0.5))
        drizzle_out_w = int(math.floor(stack_shape[1] * drizzle_scale + 0.5))
        output_shape = (3, drizzle_out_h, drizzle_out_w)
    else:
        output_shape = (
            (3, *stack_shape)
            if (register_grbg or cfa_split or rgb_input)
            else shape
        )

    flat_mean: float | None = None
    if masters["flat"] is not None:
        flat_sum = 0.0
        flat_count = 0
        flat_path_resolved = masters["flat"]
        bias_path_resolved = masters["bias"]
        flat_rows = _tile_height(
            shape[1],
            tile_rows,
            tile_mb,
            backend,
        )
        for y_start in range(0, shape[0], flat_rows):
            y_end = min(shape[0], y_start + flat_rows)
            flat_tile = _read_tile(flat_path_resolved, y_start, y_end)
            bias_tile = (
                None if bias_path_resolved is None
                else _read_tile(bias_path_resolved, y_start, y_end)
            )
            tile_sum, tile_count = backend.flat_statistics(flat_tile, bias_tile)
            flat_sum += tile_sum
            flat_count += tile_count
        if flat_count == 0 or not math.isfinite(flat_sum) or flat_sum <= 0:
            raise StackError(
                "Flat master has no finite positive pixels after bias correction."
            )
        flat_mean = flat_sum / flat_count

    for key in ("BSCALE", "BZERO", "BLANK", "CHECKSUM", "DATASUM"):
        header.remove(key, ignore_missing=True, remove_all=True)
    header["NSTACK"] = (len(paths), "Number of input frames")
    header["NFRAMES"] = (len(paths), "Number of input frames")
    header["NCOMBINE"] = (len(paths), "Number of combined frames")
    try:
        from astrostack.fits_meta import (
            stamp_photometric_timing_header,
            summarize_fits_files_timing,
        )

        _timing_meta = summarize_fits_files_timing(paths)
        if _timing_meta is not None:
            stamp_photometric_timing_header(header, _timing_meta)
    except Exception:
        pass
    if ramp_gate_excluded:
        # E25 ramp gate provenance (card 41 §B.3): non-destructive audit —
        # excluded frame names ride wrapped HISTORY lines beside NEXCL/EXCLPOL.
        # The --keep-ramp-frames override excluded nothing, so NEXCL must not
        # claim exclusions: EXCLPOL + a RAMPKEPT history line audit it instead.
        excluded_names = [name for name, _rule, _m, _r in ramp_gate_excluded]
        header["EXCLPOL"] = (ramp_gate_policy_id, "Auto-exclusion policy id")
        if keep_ramp_frames:
            header.add_history(
                "AstroStack: the E25 ramp gate flagged "
                f"{len(excluded_names)} frame(s) but --keep-ramp-frames "
                "kept every frame in the stack."
            )
        else:
            header["NEXCL"] = (
                len(excluded_names),
                "Frames auto-excluded (E25 ramp gate)",
            )
            for line in _wrap_name_history("EXCLUDED:", excluded_names):
                header.add_history(line)
    method_names = COMBINE_HEADER_CODES
    if drizzle:
        header["STACKMTH"] = ("DRIZZLE", "Stack combination method")
        header["DRIZZLE"] = (True, "Drizzled output")
        header["DRIZSC"] = (
            drizzle_scale,
            "Drizzle output pixel scale relative to input",
        )
        header["DRZPFR"] = (
            drizzle_pixfrac,
            "Drizzle drop pixfrac in (0, 1]",
        )
        header["DRZKRN"] = (
            drizzle_kernel,
            "Drizzle redistribution kernel",
        )
        header.add_history(
            "AstroStack drizzled the registered frames onto a "
            f"{drizzle_scale:g}x supersampled grid (pixfrac "
            f"{drizzle_pixfrac:g}); frames were gathered at their natural "
            "registration dither offsets; skipped samples from a rejection "
            "map were zeroed before the kernel."
        )
    else:
        header["STACKMTH"] = (method_names[combine], "Stack combination method")
    # Provenance gap closed for pilot.run (card 51 M2): ``normalize`` decided the
    # pixel scaling of every frame, yet nothing in the header said which one ran,
    # so a master could not be audited without re-running it.  Header-only change:
    # no pixel depends on this key.
    header["NORMALIZ"] = (str(normalize), "Frame normalization before combine")
    if warm_site_map is not None:
        header["WARMAP"] = (
            int(np.count_nonzero(warm_site_map)),
            "AP-24 repeat-site warm/hot repairs applied (sites)",
        )
    header["STACKDEV"] = (backend.name.upper(), "Processing backend")
    header["WARPCON"] = (WARP_CONTRACT, "Registration warp contract")
    if paths:
        header["REFFRAME"] = (paths[0].name, "Registration & normalization reference frame")
    if wcs_header:
        # Card 34 WCS bootstrap (task items 2+3): the caller solves the
        # reference frame and passes the WCSBOOT/WCS key block from
        # ``registration.wcs_bootstrap.wcs_to_header``; keys land verbatim
        # on the stack header.  No WCS here means NO WCS keys — a failed
        # bootstrap must never emit a stale or partial WCS.
        for key, value in wcs_header.items():
            header[key.upper()] = value
    header["BIASCOR"] = (masters["bias"] is not None, "Bias master applied")
    header["DARKCOR"] = (masters["dark"] is not None, "Dark master applied")
    header["FLATCOR"] = (masters["flat"] is not None, "Flat master applied")
    if dark_optim_stats is not None:
        # Card 38 §4 provenance: policy id on a typed card, per-frame k0
        # min/median/max on HISTORY (task contract; per-frame values would
        # need N cards, the stats pin the run).
        k0_min, k0_median, k0_max = dark_optim_stats
        header["DRKOPT"] = (
            dark_optim_policy_id,
            "Dark optimization policy id",
        )
        header.add_history(
            f"AstroStack dark-optim: per-frame dark scale k0 "
            f"min/median/max = {k0_min:.6g}/{k0_median:.6g}/{k0_max:.6g} "
            f"over {len(paths)} frame(s), {dark_optim_evals} golden-section "
            "objective evaluations (Siril calibrate -opt parity)."
        )
        if masters_dark_scale != 1.0:
            header.add_history(
                f"AstroStack dark-optim replaced the exposure-ratio dark "
                f"scale {masters_dark_scale:.6g} with the per-frame k0 fit."
            )
    if virtual_dither:
        header["VDITHER"] = (
            True,
            "Sub-pixel dither mixes FPN on identity frames",
        )
    if equalize_cfa:
        header["EQCFA"] = (
            True,
            "CFA gains equalized per frame (Siril parity)",
        )
        header.add_history(
            "AstroStack: each frame's WHOLE-FRAME raw CFA colour-class "
            "medians (1/4-downsampled full read) were rescaled to the "
            "green reference level before cosmetic correction and debayer "
            "(Siril calibrate -equalize_cfa parity; research 47 A3/R50)."
        )
    if total_exposure is not None:
        header["TOTALEXP"] = (
            total_exposure,
            "Summed input exposure time in seconds",
        )
        header.add_history(
            "AstroStack combined frames; pixel values retain per-frame "
            "signal scale while TOTALEXP records summed acquisition time."
        )
    elif len(paths) > 1:
        header.remove("TOTALEXP", ignore_missing=True, remove_all=True)
    if combine == "sigma-clip":
        header["SIGLOW"] = (sigma_low, "Lower sigma clipping threshold")
        header["SIGHIGH"] = (sigma_high, "Upper sigma clipping threshold")
        header["SIGITER"] = (sigma_iterations, "Sigma clipping iterations")
        header.add_history(
            "AstroStack sigma-clipped each registered pixel with repeated "
            "source reads; no frame cube scratch file was created."
        )
    elif combine == "winsorized-sigma":
        header["SIGLOW"] = (sigma_low, "Lower sigma clipping threshold")
        header["SIGHIGH"] = (sigma_high, "Upper sigma clipping threshold")
        header["WINSOR"] = (True, "Median-centered Winsorized sigma rejection")
        header["WINSK"] = (1.5, "Winsorization limit in sigma units")
        header["SIGCORR"] = (1.134, "Winsorized sigma correction factor")
        header["SIGTOL"] = (0.0005, "Sigma convergence tolerance")
        header["SIGMIN"] = (5, "Minimum samples retained after rejection")
        header["WITMAX"] = (1000, "Maximum sigma refinements per tile")
        header.add_history(
            "AstroStack used exact per-pixel medians and Winsorized sample "
            "standard deviation; each sigma refinement converges within "
            "0.0005 of the preceding estimate; samples are clipped until "
            "stable while retaining at least five samples."
        )
    elif combine == "median":
        header.add_history(
            "AstroStack combined frames with an exact per-tile median; "
            "every frame of each tile was buffered in memory, so peak "
            "memory scales with frame count and tile size."
        )
    elif combine == "weighted":
        header["WHTSRC"] = (
            (weight_source or "uniform").upper(),
            "Per-frame weight source (FILE, UNIFORM or AUTO)",
        )
        # --weight auto overrides --quality-from, so the file is only recorded
        # when it actually supplied the weights (tests pin this).
        if quality_from is not None and weight_source == "file":
            header["WHTFILE"] = (quality_from.name, "Quality scores JSON file")
        if weight_source == "auto":
            header["WHCLIP"] = (
                weight_auto_clip,
                "Auto-weight percentile clip (0 disables)",
            )
        if frame_weights is not None and len(paths) <= 32:
            header.add_history(
                "AstroStack weighted mean used per-frame weights: "
                + ", ".join(f"{weight:.6g}" for weight in frame_weights)
                + "."
            )
        else:
            header.add_history(
                "AstroStack combined frames with a per-frame weighted mean; "
                "per-pixel sums honour sample validity."
            )
    elif combine == "weighted_sigma_clip":
        header["WHTSRC"] = (
            (weight_source or "uniform").upper(),
            "Per-frame weight source (FILE, UNIFORM or AUTO)",
        )
        if quality_from is not None and weight_source == "file":
            header["WHTFILE"] = (quality_from.name, "Quality scores JSON file")
        if weight_source == "auto":
            header["WHCLIP"] = (
                weight_auto_clip,
                "Auto-weight percentile clip (0 disables)",
            )
        header["fromSCLIP"] = (1, "Weighted sigma clip rejection active")
        header["SIGLOW"] = (
            sigma_low,
            "Lower weighted-sigma-clip rejection threshold",
        )
        header["SIGHIGH"] = (
            sigma_high,
            "Upper weighted-sigma-clip rejection threshold",
        )
        header.add_history(
            "AstroStack rejected per-pixel outliers with robust median+MAD "
            "statistics, then combined the surviving samples with a "
            "per-frame weighted mean (crisp frames dominate)."
        )
    elif combine == "opt_wmean":
        header["WMEANG"] = (
            opt_wmean_gain,
            "Gain for the shot-noise variance model (ADU/e-)",
        )
        header["WMEANB"] = (
            opt_wmean_bias,
            "Bias pedestal for the shot-noise variance model",
        )
        header["WMEANRN"] = (
            opt_wmean_read_noise,
            "Read noise (ADU) for the variance model",
        )
        header["WMEANK"] = (
            opt_wmean_kappa,
            "Winsorized rejection kappa (robust MAD units)",
        )
        header.add_history(
            "AstroStack winsorized per-pixel outliers beyond +/- kappa * "
            "1.4826 * MAD (samples replaced by the boundary value, never "
            "deleted), then combined with per-pixel inverse-variance "
            "weights w = 1 / (read_noise^2 + gain*(x + bias)) - the "
            "optimal weighted mean under the stated noise model (Zackay & "
            "Ofek proper coaddition)."
        )
    elif combine == "linear-fit":
        header["LINSIG"] = (
            sigma_low,
            "Linear-fit rejection threshold in sigma",
        )
        header["LINITER"] = (
            sigma_iterations,
            "Linear-fit rejection iterations",
        )
        header.add_history(
            "AstroStack rejected samples deviating from a per-pixel linear "
            "fit across the frame index, then averaged the inliers; the "
            "rejection ran per tile on buffered frame samples."
        )
    elif combine == "mad":
        header["SIGLOW"] = (sigma_low, "Lower MAD rejection scale (raw MAD)")
        header["SIGHIGH"] = (sigma_high, "Upper MAD rejection scale (raw MAD)")
        header.add_history(
            "AstroStack used Siril-exact MAD clipping (rejection_float.c: "
            "iterative raw-MAD scale around the running median, N-r>4 "
            "rejection budget, survivor mean; no 1.4826 normalisation)."
        )
    elif combine == "median-sigma":
        header["SIGLOW"] = (sigma_low, "Lower median-sigma rejection threshold")
        header["SIGHIGH"] = (
            sigma_high,
            "Upper median-sigma rejection threshold",
        )
        header.add_history(
            "AstroStack used Siril-exact median sigma clipping "
            "(rejection_float.c SIGMEDIAN: outliers replaced by the running "
            "median until stable, then all samples averaged)."
        )
    elif combine == "percentile":
        header["PCTLOW"] = (
            sigma_low,
            "Percentile rejection as a fraction of the median",
        )
        header["PCTHIGH"] = (
            sigma_high,
            "Percentile rejection as a fraction of the median",
        )
        header.add_history(
            "AstroStack used Siril-exact percentile clipping "
            "(rejection_float.c percentile_clipping: single pass rejecting "
            "samples further than low/high fractions of the per-pixel "
            "median; zero-median pixels fall back to the median)."
        )
    if reject_saturated:
        header["SATREJ"] = (True, "Integer-ceiling samples excluded")
        header.add_history(
            "AstroStack: integer-ceiling samples were excluded before "
            "calibration and CFA interpolation."
        )
    if warm_fraction > 0:
        header["COSMWARM"] = (
            warm_fraction,
            "Warm-pixel repair fraction of the sigma-gated hot level",
        )
        header.add_history(
            f"AstroStack: warm pixels above median + {warm_fraction:g} * "
            "(hot - median) were repaired pre-debayer (same-colour median)."
        )
    if cfa_split:
        header.remove("BAYERPAT", ignore_missing=True, remove_all=True)
        header["CFASPLIT"] = (
            True,
            "Independent R/G/B super-pixel planes stacked",
        )
        header["COLORORD"] = ("RGB", "Super-pixel plane order")
        header["DEBAYER"] = (
            "CFA-SPLIT",
            "Bayer split into planes; no cross-colour interpolation",
        )
        header.add_history(
            "AstroStack: Bayer CFA was split into independent R/G/B "
            "super-pixel planes at half mosaic resolution; no pixel was "
            "interpolated across colour sites."
        )
    if register_grbg:
        header.remove("BAYERPAT", ignore_missing=True, remove_all=True)
        header["COLORORD"] = ("RGB", "Debayered channel order")
        # Provenance: the lattice estimator can replace phase shifts without
        # changing --registration-model, so read the method actually recorded
        # on the estimates.  A header that says PHASE while every HISTORY
        # line says LATTICE is a reproducibility bug (2026-11-11 Eagle audit).
        reg_method = "ECC" if registration_model == "similarity" else "PHASE"
        if any(getattr(est, "method", "") == "LATTICE" for est in registrations):
            reg_method = "LATTICE"
        elif any(getattr(est, "reg_state", "") == "override" for est in registrations):
            # Card 48: a phase shift the star-support gate replaced is no longer
            # a phase result.  Same lesson as the 2026-11-11 LATTICE audit — the
            # header must describe what the pixels actually got.
            reg_method = "PHASE+SUPPORT"
        header["REGMETH"] = (
            reg_method,
            "Registration estimation method",
        )
        header["REGMODEL"] = (
            # AP-6 / S31 honesty: an auto-switched session must say so.  The
            # estimates carry what actually ran — when the caller asked for
            # translation and the star pre-pass answered, the pixels are STAR.
            "AUTO->STAR"
            if (registration_model == "translation" and any(
                str(getattr(est, "method", "")).upper() == "STAR"
                for est in registrations))
            else registration_model.upper(),
            "Registration transform model (AUTO->STAR = AP-6 auto switch)",
        )
        header["REGMAP"] = (
            "OUTPUT-TO-SOURCE",
            "Pixel-coordinate mapping recorded in HISTORY",
        )
        header["DEBAYER"] = (
            "CFA-SPLIT" if cfa_split else "BILINEAR",
            "Bayer handling before registration/stacking",
        )
        if cfa_split:
            header.add_history(
                f"AstroStack: Bayer CFA was split into independent super-pixel "
                f"planes before {registration_model} registration and stacking."
            )
        else:
            header.add_history(
                f"AstroStack: Bayer CFA was normalized and bilinearly debayered to RGB before "
                f"{registration_model} registration and stacking."
            )
        for index, (path, estimate) in enumerate(zip(paths, registrations)):
            source_name = path.name.encode("ascii", errors="backslashreplace").decode(
                "ascii"
            )
            first_prefix = f"REGFILE {index:04d} "
            continuation_prefix = f"REGFILE {index:04d}+ "
            first_size = 72 - len(first_prefix)
            continuation_size = 72 - len(continuation_prefix)
            header.add_history(first_prefix + source_name[:first_size])
            source_name = source_name[first_size:]
            while source_name:
                header.add_history(
                    continuation_prefix + source_name[:continuation_size]
                )
                source_name = source_name[continuation_size:]
            header.add_history(
                f"REG {index:04d} method={estimate.method} "
                f"dx={estimate.dx:.4f} dy={estimate.dy:.4f} "
                f"response={estimate.response:.5f}"
            )
            if estimate.reg_state == "override":
                # Only a *replaced* shift gets a line: "unreliable" frames are
                # culled before they reach the header, and "unmeasured"/"ok"
                # would grow the HISTORY blob of every healthy run.
                header.add_history(
                    f"REG {index:04d} support={estimate.support:.3f} "
                    f"state={estimate.reg_state}"
                )
            header.add_history(
                f"REG {index:04d} map0="
                f"{estimate.source_map[0][0]:.7f},"
                f"{estimate.source_map[0][1]:.7f},"
                f"{estimate.source_map[0][2]:.4f}"
            )
            header.add_history(
                f"REG {index:04d} map1="
                f"{estimate.source_map[1][0]:.7f},"
                f"{estimate.source_map[1][1]:.7f},"
                f"{estimate.source_map[1][2]:.4f}"
            )
        if not drizzle and registrations:
            try:
                from astrostack.fits_meta import inscribed_coverage_border_from_maps

                _reg_maps = [
                    (
                        (
                            float(est.source_map[0][0]),
                            float(est.source_map[0][1]),
                            float(est.source_map[0][2]),
                        ),
                        (
                            float(est.source_map[1][0]),
                            float(est.source_map[1][1]),
                            float(est.source_map[1][2]),
                        ),
                    )
                    for est in registrations
                ]
                _cl, _cr, _ct, _cb = inscribed_coverage_border_from_maps(
                    _reg_maps, int(stack_shape[-2]), int(stack_shape[-1])
                )
                header["CROPTOP"] = (_ct, "Safe 85%-coverage inscribed crop top px")
                header["CROPBOT"] = (_cb, "Safe 85%-coverage inscribed crop bottom px")
                header["CROPLEFT"] = (_cl, "Safe 85%-coverage inscribed crop left px")
                header["CROPRIGHT"] = (_cr, "Safe 85%-coverage inscribed crop right px")
            except Exception:
                pass
    header.add_history(
        "AstroStack: non-finite pixels were excluded from frame combination."
    )
    if masters["dark"] is not None:
        dark_description = (
            "bias-subtracted"
            if dark_bias_subtracted
            else "bias-inclusive, exposure-matched"
        )
        header.add_history(f"AstroStack dark master treated as {dark_description}.")
    if masters["flat"] is not None:
        header.add_history(
            "AstroStack flat normalized by the mean of finite positive "
            "bias-corrected pixels."
        )

    work_path, state_path, staged_path = _checkpoint_paths(output_path)
    checkpoint_temp_path = state_path.with_suffix(".tmp")
    total_tiles = math.ceil(stack_shape[0] / rows_per_tile) * math.ceil(
        stack_shape[1] / columns_per_tile
    )
    work_size = math.prod(output_shape) * np.dtype(np.float32).itemsize
    config_hash = _checkpoint_config(
        paths,
        masters,
        output_path,
        output_shape=output_shape,
        rows_per_tile=rows_per_tile,
        columns_per_tile=columns_per_tile,
        backend=backend,
        dark_bias_subtracted=dark_bias_subtracted,
        register_grbg=register_grbg,
        rgb_input=rgb_input,
        registration_model=registration_model,
        combine=combine,
        sigma_low=sigma_low,
        sigma_high=sigma_high,
        sigma_iterations=sigma_iterations,
        reject_saturated=reject_saturated,
        warm_fraction=warm_fraction,
        cfa_split=cfa_split,
        rejection_map=rejection_map,
        drizzle=drizzle,
        drizzle_scale=drizzle_scale,
        drizzle_pixfrac=drizzle_pixfrac,
        drizzle_kernel=drizzle_kernel,
        quality_weights=(
            None
            if combine not in {"weighted", "weighted_sigma_clip"}
            or frame_weights is None
            else {
                "source": weight_source,
                "values": [float(weight) for weight in frame_weights],
            }
        ),
        equalize_cfa=equalize_cfa,
        registration_min_quality=registration_min_quality,
        virtual_dither=virtual_dither,
        opt_wmean_gain=opt_wmean_gain,
        opt_wmean_bias=opt_wmean_bias,
        opt_wmean_read_noise=opt_wmean_read_noise,
        opt_wmean_kappa=opt_wmean_kappa,
        sentinel=(
            None
            if not sentinel_active
            else {
                "map": str(sentinel_map_path),
                "repair": bool(sentinel_repair),
                "k": z_trig,
                "cap": cap_percent,
                "grouping": sentinel_grouping,
                "seed": (
                    -1
                    if sentinel_groups is None
                    else int(
                        sentinel_grouping_label.rsplit("seed=", 1)[-1]
                    )
                ),
            }
        ),
    )
    try:
        free_bytes = shutil.disk_usage(output_path.parent).free
    except OSError as exc:
        raise StackError(
            f"Could not check free space on the output volume: {exc}"
        ) from exc
    required_bytes = work_size + 1024 * 1024
    if not resume:
        required_bytes += work_size
    if mask_generating:
        required_bytes += len(paths) * stack_shape[0] * stack_shape[1]
    if sentinel_active and not sentinel_off:
        # Sentinel planes (z_raw/sigma_frame/m_full float32 + per-group
        # counts uint16) are disk-backed beside the work image.
        required_bytes += 16 * stack_shape[0] * stack_shape[1]
    if free_bytes < required_bytes:
        raise StackError(
            f"Insufficient free space beside the output: stacking needs about "
            f"{required_bytes / (1024 ** 3):.2f} GiB free for the disk-backed "
            f"work image and staged FITS file, but only "
            f"{free_bytes / (1024 ** 3):.2f} GiB is available."
        )
    staged_output: Path | None = None
    result_map: np.memmap | None = None
    checkpoint_completed = False
    started = time.monotonic()

    sentinel_z_work: np.memmap | None = None
    sentinel_n_work: np.memmap | None = None
    sentinel_work_path: Path | None = None
    if sentinel_active and not sentinel_off:
        # Sentinel plane file: z_raw / sigma_frame / m_full float32 plus
        # per-pixel per-group finite counts uint16 — one global (H, W)
        # layout written band-by-band during the main pass, so the
        # post-stack analysis sees trails contiguous across tile
        # boundaries (DESIGN 1d; the tile-boundary problem is solved by
        # ordering, not stitching).
        sentinel_work_path = output_path.parent / (
            f".astrostack-{_sidecar_token(output_path)}.sentinel.dat"
        )
        sentinel_plane_bytes = 3 * stack_shape[0] * stack_shape[1] * 4
        sentinel_work_size = (
            sentinel_plane_bytes + 2 * stack_shape[0] * stack_shape[1] * 2
        )

    mask_manager: AtomicMemmap | None = None
    mask_hdul: fits.HDUList | None = None
    mask_map: np.ndarray | None = None
    rejection_fits_path: Path | None = None
    if rejection_map is not None:
        mask_path = Path(rejection_map).resolve()
        if mask_path in paths or mask_path == output_path or mask_path in calibration_paths:
            raise StackError(
                "The rejection-map path must not collide with an input, "
                "calibration, or output file."
            )
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        mask_shape = (len(paths), stack_shape[0], stack_shape[1])
        read_only = drizzle and mask_path.is_file()
        if read_only and _is_fits_file(mask_path):
            # A FITS rejection image (see _write_rejection_map_fits) is
            # consumed read-only by the drizzle pass: (3, H, W) or (H, W)
            # float32 maps collapse the per-frame mask, so a pixel flagged
            # 1.0 is rejected in every frame; an (N, H, W) cube keeps the
            # per-frame decisions. NaN entries are never-sampled and are
            # not treated as rejections.
            mask_hdul = fits.open(mask_path, memmap=True)
            try:
                data = np.asarray(mask_hdul[0].data)
            except Exception as exc:
                mask_hdul.close()
                mask_hdul = None
                raise StackError(
                    f"Could not read rejection-map FITS {mask_path}: {exc}"
                ) from exc
            if data.ndim == 2:
                if data.shape != stack_shape:
                    mask_hdul.close()
                    mask_hdul = None
                    raise StackError(
                        f"Rejection map {mask_path} has shape {data.shape}; "
                        f"expected {(stack_shape[0], stack_shape[1])} for this stack."
                    )
                mask_map = np.broadcast_to(data == 1.0, mask_shape)
            elif data.ndim == 3 and data.shape[0] == 3:
                if data.shape[1:] != stack_shape:
                    mask_hdul.close()
                    mask_hdul = None
                    raise StackError(
                        f"Rejection map {mask_path} has shape {data.shape}; "
                        f"expected (3, {stack_shape[0]}, {stack_shape[1]})."
                    )
                mask_map = np.broadcast_to(
                    np.any(data == 1.0, axis=0), mask_shape
                )
            elif data.ndim == 3 and data.shape == mask_shape:
                mask_map = data == 1.0
            else:
                mask_hdul.close()
                mask_hdul = None
                raise StackError(
                    f"Rejection map {mask_path} has shape {data.shape}; "
                    f"expected ({len(paths)}, {stack_shape[0]}, "
                    f"{stack_shape[1]}), (3, {stack_shape[0]}, "
                    f"{stack_shape[1]}), or ({stack_shape[0]}, "
                    f"{stack_shape[1]})."
                )
        else:
            if read_only:
                mode = "r"
            elif resume and mask_path.is_file():
                mode = "r+"
            else:
                mode = "w+"
            mask_manager = AtomicMemmap(
                mask_path,
                dtype=np.uint8,
                shape=mask_shape,
                mode=mode,
                cleanup_on_error=not read_only,
            )
            # Register BEFORE __enter__: an enter failure or an error
            # between enter and the main try must still reach the
            # outer finally (R2 — the old code leaked the handle on the
            # shape-mismatch early exit).
            mask_map = mask_manager.__enter__()
            if read_only and mask_map.shape != mask_shape:
                mask_manager.__exit__(ValueError, ValueError, None)
                mask_manager = None
                mask_map = None
                raise StackError(
                    f"Rejection map {mask_path} has shape {mask_map.shape}; "
                    f"expected {mask_shape} for this stack."
                )
        if not read_only:
            rejection_fits_path = _rejection_map_fits_path(mask_path)
            if (
                rejection_fits_path == output_path
                or rejection_fits_path in paths
                or rejection_fits_path in calibration_paths
            ):
                raise StackError(
                    "The rejection-map FITS path must not collide with an "
                    "input, calibration, or output file."
                )

    try:
        if resume:
            completed_tiles, saturation_pixels = _load_checkpoint(
                state_path,
                work_path,
                config_hash=config_hash,
                work_size=work_size,
                total_tiles=total_tiles,
            )
            result_map = AtomicMemmap(
                work_path, dtype=np.float32, shape=output_shape,
                mode="r+", order="C", cleanup_on_error=False,
            ).__enter__()
            print(
                f"Resuming from tile {completed_tiles + 1}/{total_tiles}.",
                flush=True,
            )
        else:
            sidecars = (work_path, state_path, checkpoint_temp_path, staged_path)
            if sentinel_work_path is not None:
                sidecars = sidecars + (sentinel_work_path,)
            if any(path.exists() for path in sidecars):
                if not overwrite:
                    raise StackError(
                        "An incomplete stack checkpoint already exists. Use "
                        "--resume to continue or --overwrite to start fresh."
                    )
                for path in sidecars:
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass
            completed_tiles = 0
            saturation_pixels = []
            result_map = AtomicMemmap(
                work_path, dtype=np.float32, shape=output_shape,
                mode="w+", order="C", cleanup_on_error=False,
            ).__enter__()
            _write_checkpoint(
                state_path,
                config_hash=config_hash,
                completed_tiles=completed_tiles,
                saturation_pixels=saturation_pixels,
            )
        if sentinel_active and not sentinel_off:
            if resume:
                if (
                    not sentinel_work_path.is_file()
                    or sentinel_work_path.stat().st_size != sentinel_work_size
                ):
                    raise StackError(
                        "The sentinel work file is missing or stale; "
                        "--resume with the sentinel enabled needs the work "
                        "file of the interrupted run. Start fresh with "
                        "--overwrite."
                    )
                sentinel_z_work = AtomicMemmap(
                    sentinel_work_path,
                    dtype=np.float32,
                    mode="r+",
                    shape=(3, *stack_shape),
                    cleanup_on_error=False,
                ).__enter__()
                sentinel_n_work = AtomicMemmap(
                    sentinel_work_path,
                    dtype=np.uint16,
                    mode="r+",
                    offset=sentinel_plane_bytes,
                    shape=(2, *stack_shape),
                    cleanup_on_error=False,
                ).__enter__()
            else:
                # Preallocate the plane file, then map both views r+ — two
                # w+ memmaps on one file truncate each other on Windows.
                with open(sentinel_work_path, "wb") as plane_file:
                    plane_file.truncate(sentinel_work_size)
                sentinel_z_work = AtomicMemmap(
                    sentinel_work_path,
                    dtype=np.float32,
                    mode="r+",
                    shape=(3, *stack_shape),
                    cleanup_on_error=False,
                ).__enter__()
                sentinel_n_work = AtomicMemmap(
                    sentinel_work_path,
                    dtype=np.uint16,
                    mode="r+",
                    offset=sentinel_plane_bytes,
                    shape=(2, *stack_shape),
                    cleanup_on_error=False,
                ).__enter__()

        tile_stacker = _make_tile_combiner(
            backend=backend,
            method=combine,
            sigma_low=sigma_low,
            sigma_high=sigma_high,
            sigma_iterations=sigma_iterations,
            frame_weights=frame_weights,
            record_rejection=mask_generating,
            opt_wmean_gain=opt_wmean_gain,
            opt_wmean_bias=opt_wmean_bias,
            opt_wmean_read_noise=opt_wmean_read_noise,
            opt_wmean_kappa=opt_wmean_kappa,
            telemetry_path=output_path,
        )
        wsc_rejected_total = 0
        wsc_total_samples = 0
        # Per-tile winsorized rejection reporting for opt_wmean (the
        # combiner is reused across tiles, so rejection counts are tracked
        # as deltas; the fallback path can replace the combiner mid-run).
        opt_prev_rej = 0
        opt_prev_tot = 0
        opt_prev_combiner: object | None = None
        # PR1 semi-fused device warp (card 39): explicit use_device_warp
        # predicate, never exception-selected. The fused-branch eligibility
        # gate mirrors aligned_frame_tiles' CUDA fused branch exactly;
        # structural blockers (when eligible) are reported loudly once.
        warp_eligible = (
            isinstance(backend, CudaBackend)
            and register_grbg
            # Card 86: any affine-producing registration model is fine —
            # the kernel consumes output->source maps, not translations.
            and registration_model in ("translation", "star", "similarity")
            and not reject_saturated
            and not cfa_split
            and not drizzle
            and shape[0] * shape[1] >= 2_000_000
            and len({pattern for _path, _estimate, pattern in jobs}) == 1
            and _all_source_maps_usable(jobs)
        )
        warp_block_reason: str | None = None
        if warp_eligible:
            # card 162 tap 3b (user): the normalize_active block is LIFTED.
            # The host order is warp -> normalize (the normalization wraps the
            # ALIGNED tile source), and the device path keeps exactly that
            # order (prep -> warp -> D2H -> normalize -> combine), so the math
            # sequence is unchanged; the difference is the warp KERNEL
            # (keys-cubic device vs cv2.INTER_CUBIC host) and the parity gate
            # is max_abs_diff / RMS / FWHM / delta_e_sky + the edge check.
            if sentinel_z_work is not None:
                warp_block_reason = "sentinel_active"
            elif combine not in ("mean", "sigma-clip", "opt_wmean"):
                warp_block_reason = "combiner_unsupported"
            elif mask_generating:
                warp_block_reason = "rejection_mask_sidecar_host_path"
        use_device_warp = (
            warp_eligible
            and warp_block_reason is None
            and _device_warp_enabled()
        )
        if warp_block_reason is not None:
            _telemetry(
                {
                    "event": "gpu_warp_kernel",
                    "mode": "cpu_cv2_fallback",
                    "reason": warp_block_reason,
                    "batch": 0,
                    "frames": 0,
                    "identity_frames": 0,
                    "compile_ms": None,
                    "launches": 0,
                    "warp_contract": WARP_CONTRACT,
                },
                output_path,
            )
        if register_grbg:
            # PR4+5 warp-contract unification provenance (card 39 §1; digest
            # 34 four-contract finding): every registration resample route
            # now runs the single master Keys a=-0.75 contract.  The
            # converted routes are listed once per run so the deliberate
            # contract change is loud in telemetry, never silent.
            _telemetry(
                {
                    "event": "warp_contract_unified",
                    "contract": WARP_CONTRACT,
                    "routes_converted": [
                        "fused_fallback_batch",
                        "per_frame_tile",
                    ],
                    "device_warp_active": use_device_warp,
                },
                output_path,
            )
        warp_latched_off = False
        # PR4+5: latch for the fused fallback branch's device Keys warp —
        # a permanent NVRTC compile failure disables the branch's device
        # warp for the rest of the run (one loud event, then host Keys).
        fused_warp_latched_off = False
        tile_bounds = (
            (
                y_start,
                min(stack_shape[0], y_start + rows_per_tile),
                x_start,
                min(stack_shape[1], x_start + columns_per_tile),
            )
            for y_start in range(0, stack_shape[0], rows_per_tile)
            for x_start in range(0, stack_shape[1], columns_per_tile)
        )
        # Combine phase begins here (card 40 §3.4): everything from the tile
        # loop through the final accumulator write is the combine phase the
        # PR1 "combine >=2x" gate measures. Sentinel analysis and the staged
        # FITS write stay separate (sentinel_analysis.wall_s, done.elapsed_s).
        # Card 33 §4.1: ONE run scope brackets the tile loop so per-op
        # decisions resolve memoized inside it (perf item 9; the P1+ wiring
        # resolves through registry.resolve — nothing does yet, the scope
        # only freezes hysteresis + resets the first-run collect latch).
        # Opened via begin_run/end_run instead of ``with run_scope():`` to
        # keep this ~1.1k-line loop's indentation untouched (surgical-diff
        # contract); run_scope() is exactly begin_run + try/finally
        # end_run.  Known limitation: an exception escaping the loop skips
        # end_run — harmless today (nothing resolves outside a scope and
        # the next begin_run resets), revisited by the resolve-wiring PR.
        _perf_scope_open = False
        try:
            from astrostack.perf.registry import begin_run as _perf_begin_run

            _perf_begin_run()
            _perf_scope_open = True
        except Exception:
            _perf_scope_open = False
        _t_combine = time.perf_counter()
        for tile_index, (tile_y_start, tile_y_end, x_start, x_end) in enumerate(
            tile_bounds,
            start=1,
        ):
            if tile_index <= completed_tiles:
                continue
            _assert_tile_ownership(
                tile_index,
                tile_y_start,
                tile_y_end,
                x_start,
                x_end,
                stack_shape,
                rows_per_tile,
                columns_per_tile,
            )
            if tile_stacker is not opt_prev_combiner:
                opt_prev_combiner = tile_stacker
                opt_prev_rej = getattr(tile_stacker, "rejected_samples", 0)
                opt_prev_tot = getattr(tile_stacker, "total_samples", 0)
            tile_saturation_counts = {path: 0 for path in paths}
            chunk_rows = tile_y_end - tile_y_start
            halvings = 0
            cpu_fallback = False
            sub_y_start = tile_y_start
            # Per-tile device-warp gate + opt_wmean VRAM pre-gate
            # (card 39 §3.4): projected buffered peak > 0.8x available
            # halves chunk_rows once, else loud fallback for this tile.
            warp_tile_active = (
                use_device_warp
                and not warp_latched_off
                and isinstance(backend, CudaBackend)
            )
            if warp_tile_active and combine == "opt_wmean":
                try:
                    warp_available = int(0.8 * backend.available_memory())
                    if (
                        _warp_buffer_projected_bytes(
                            len(paths), tile_y_end - tile_y_start, x_end - x_start
                        )
                        > warp_available
                    ):
                        chunk_rows = max(1, chunk_rows // 2)
                        if (
                            _warp_buffer_projected_bytes(
                                len(paths), chunk_rows, x_end - x_start
                            )
                            > warp_available
                        ):
                            warp_tile_active = False
                            warp_latched_off = True
                            _telemetry(
                                {
                                    "event": "gpu_warp_kernel",
                                    "mode": "cpu_cv2_fallback",
                                    "reason": "warp_device_buffer_overflow",
                                    "batch": 0,
                                    "frames": 0,
                                    "identity_frames": 0,
                                    "compile_ms": None,
                                    "launches": 0,
                                    "warp_contract": WARP_CONTRACT,
                                },
                                output_path,
                            )
                except (BackendError, RuntimeError):
                    warp_tile_active = False
            elif warp_tile_active and combine == "sigma-clip":
                try:
                    # Trim fragmented CuPy free blocks BEFORE querying free VRAM
                    # so available_memory() does not under-estimate and shrink
                    # chunk_rows down from ~108 to ~34 (Chronos VRAM pool fix).
                    try:
                        _cp_pool = backend._cp.get_default_memory_pool()
                        if (
                            _cp_pool.total_bytes() - _cp_pool.used_bytes()
                            > 128 * 1024 * 1024
                        ):
                            _cp_pool.free_all_blocks()
                    except Exception:
                        pass
                    # Card 165 Tap 3 / Card 167: cap the device warp buffer to
                    # <= 768 MiB and chunk_rows <= 512 (keeping total peak
                    # CuPy pool <= 2 GiB on 8 GB GPUs) instead of overflowing
                    # on a full band and falling back to host D2H + accumulate.
                    _sigma_vram_budget = min(
                        768 * 1024 * 1024,
                        int(0.55 * backend.available_memory()),
                    )
                    _bytes_per_row = 4 * 3 * len(paths) * (x_end - x_start)
                    _max_rows = _sigma_vram_budget // max(1, _bytes_per_row)
                    if _max_rows >= 1:
                        chunk_rows = min(chunk_rows, _max_rows, 512)
                    else:
                        warp_tile_active = False
                        warp_latched_off = True
                        _telemetry(
                            {
                                "event": "gpu_warp_kernel",
                                "mode": "cpu_cv2_fallback",
                                "reason": "warp_device_buffer_overflow",
                                "batch": 0,
                                "frames": 0,
                                "identity_frames": 0,
                                "compile_ms": None,
                                "launches": 0,
                                "warp_contract": WARP_CONTRACT,
                            },
                            output_path,
                        )
                except (BackendError, RuntimeError):
                    warp_tile_active = False

            def aligned_frame_tiles() -> Iterable[np.ndarray]:
                # Per-frame deterministic sub-pixel dither (indexed by unique
                # input path) for identity-transform frames — see
                # _virtual_dither_offset.
                _dither_by_path = {
                    _job_path: _virtual_dither_offset(_i)
                    for _i, (_job_path, _est, _pat) in enumerate(jobs)
                } if virtual_dither else {}
                nonlocal stack_pass, fused_warp_latched_off
                count_saturations = stack_pass == 0
                stack_pass += 1

                if (
                    isinstance(backend, CudaBackend)
                    and register_grbg
                    # Card 86: mirror of warp_eligible above (see its note).
                    and registration_model in ("translation", "star", "similarity")
                    and not reject_saturated
                    and shape[0] * shape[1] >= 2_000_000
                    and len({pattern for _path, _estimate, pattern in jobs}) == 1
                    and _all_source_maps_usable(jobs)
                ):
                    source_maps = [
                        np.asarray(estimate.source_map, dtype=np.float32)
                        for _path, estimate, _pattern in jobs
                    ]
                    (
                        source_x_start,
                        source_x_end,
                        source_y_start,
                        source_y_end,
                    ) = _fused_source_bounds(
                        source_maps, x_start, x_end, y_start, y_end, shape
                    )
                    batch_size = backend.recommended_batch_size(
                        (source_y_end - source_y_start, source_x_end - source_x_start)
                    )
                    # PR4+5 warp-contract unification: this fallback branch
                    # warps through the SAME Keys a=-0.75 kernel as the
                    # semi-fused device band (card 39 §1) — the retired
                    # B-spline fused_grbg_batch wrapper is gone (digest 34
                    # contract C4).  Affine rows [a0..a5, fdx, fdy] in
                    # GLOBAL output coordinates replace the eager per-frame
                    # host maps; the host two-remap cv2 chain is rebuilt
                    # lazily only on the loud CPU fallback.  The virtual
                    # dither stays the per-frame offset added after the
                    # affine minus origin — the kernel clamps dithered rows
                    # into the mosaic exactly like the former host np.clip.
                    acoeffs = np.zeros((len(jobs), 8), dtype=np.float32)
                    for _i, (_jp, _je, _jt) in enumerate(jobs):
                        acoeffs[_i, :6] = source_maps[_i].reshape(6)
                    clamp_bounds = (
                        np.float32(-source_x_start),
                        np.float32(shape[1] - 1 - source_x_start),
                        np.float32(-source_y_start),
                        np.float32(shape[0] - 1 - source_y_start),
                    )
                    cp = backend._cp
                    bias_tile = (
                        None
                        if masters["bias"] is None
                        else _read_tile(
                            masters["bias"], source_y_start, source_y_end,
                            source_x_start, source_x_end,
                        )
                    )
                    dark_tile = (
                        None
                        if masters["dark"] is None
                        else _read_tile(
                            masters["dark"], source_y_start, source_y_end,
                            source_x_start, source_x_end,
                        )
                    )
                    flat_tile = (
                        None
                        if masters["flat"] is None
                        else _read_tile(
                            masters["flat"], source_y_start, source_y_end,
                            source_x_start, source_x_end,
                        )
                    )
                    _warp_launches = 0
                    _identity_frames = 0
                    for batch_start in range(0, len(jobs), batch_size):
                        batch_jobs = jobs[batch_start:batch_start + batch_size]
                        _t_read = time.perf_counter()
                        if raw_pool.all_cached([job[0] for job in batch_jobs]):
                            raw_frames = raw_pool.read_regions_batch(
                                [job[0] for job in batch_jobs],
                                source_y_start, source_y_end,
                                source_x_start, source_x_end,
                                preserve_uint16=True,
                            )
                        else:
                            with ThreadPoolExecutor(
                                max_workers=min(registration_workers, len(batch_jobs), _OPEN_FITS_LIMIT.capacity)
                            ) as executor:
                                raw_frames = list(
                                    executor.map(
                                        lambda job: _region_reader(
                                            job[0], source_y_start, source_y_end,
                                            source_x_start, source_x_end,
                                            preserve_uint16=True,
                                        ),
                                        batch_jobs,
                                    )
                                )
                        _HOT["read"] += time.perf_counter() - _t_read
                        _batch_cfa_gains = (
                            [
                                _frame_cfa_gains(_jp, _jpat)
                                for _jp, _je, _jpat in batch_jobs
                            ]
                            if equalize_cfa
                            else None
                        )
                        a_batch = acoeffs[
                            batch_start:batch_start + len(batch_jobs)
                        ]
                        if virtual_dither:
                            # Identity transforms (tracked mount, no measured
                            # shift): apply the deterministic sub-pixel dither
                            # per frame so the remap mixes FPN like real
                            # dithering does.  Real registrations already mix
                            # neighbours through resampling — no dither there.
                            # The kernel clamps dithered rows into the
                            # mosaic via clamp_bounds (edge pixels have no
                            # neighbour beyond the border).
                            for _b, (_jp, _je, _jt) in enumerate(batch_jobs):
                                if _is_identity_map(_je.source_map):
                                    _fdx, _fdy = _virtual_dither_offset(
                                        batch_start + _b
                                    )
                                    a_batch[_b, 6] = np.float32(_fdx)
                                    a_batch[_b, 7] = np.float32(_fdy)
                                    _identity_frames += 1
                        _t_hp = time.perf_counter()
                        rgb_dev = backend.fused_grbg_prep_batch(
                            np.stack(raw_frames, axis=0),
                            bias=bias_tile,
                            dark=dark_tile,
                            dark_bias_subtracted=dark_bias_subtracted,
                            flat=flat_tile,
                            flat_mean=flat_mean,
                            pattern=batch_jobs[0][2] or "GRBG",
                            warm_fraction=warm_fraction,
                            # Card 89: whole-frame colour-class floors per
                            # frame (the batch holds sub-frame windows).
                            class_mads=np.stack([
                                _frame_cosmetic_class_mads(_jp)
                                for _jp, _je, _jt in batch_jobs
                            ]),
                            cfa_gains=_batch_cfa_gains,
                        )
                        # PR1b cosmetic-stage telemetry for the device prep,
                        # same caller-owns-transport split as the semi-fused
                        # band path so both routes report the GPU stage.
                        _prep_cosmetic = getattr(
                            backend, "last_prep_cosmetic", None
                        )
                        if _prep_cosmetic is not None:
                            _telemetry(
                                {
                                    "event": "gpu_prep_cosmetic",
                                    **_prep_cosmetic,
                                    "frames": len(paths),
                                },
                                output_path,
                            )
                        processed = None
                        _HOT["prep"] += time.perf_counter() - _t_hp
                        if _device_warp_enabled() and not fused_warp_latched_off:
                            try:
                                _t_hw = time.perf_counter()
                                warped_dev = backend.warp_device_batch(
                                    rgb_dev,
                                    _h2d_timed(cp, a_batch),
                                    out_shape=(y_end - y_start, x_end - x_start),
                                    x_start=x_start,
                                    y_start=y_start,
                                    off_x=source_x_start,
                                    off_y=source_y_start,
                                    clamp_bounds=clamp_bounds,
                                )
                                _HOT["warp_dev"] += time.perf_counter() - _t_hw
                                _t_hdd = time.perf_counter()
                                processed = cp.asnumpy(warped_dev)
                                _HOT["d2h"] += time.perf_counter() - _t_hdd
                                del warped_dev, rgb_dev
                                _warp_launches += 1
                            except (
                                BackendError,
                                RuntimeError,
                                MemoryError,
                                ValueError,
                            ) as _warp_exc:
                                # Loud fallback (doctrine 5): the device
                                # Keys warp failed — surface one telemetry
                                # event, then finish this batch on the host
                                # two-remap chain below.  Never silent.
                                # A permanent compile failure latches the
                                # device warp off for the rest of the run
                                # (same one-loud-fallback-per-run shape as
                                # the semi-fused band); transient device
                                # errors keep retrying per batch, loudly.
                                _reason_lines = str(_warp_exc).strip().splitlines()
                                _reason = (
                                    _reason_lines[0][:120] if _reason_lines else ""
                                )
                                if "NVRTC could not compile" in _reason:
                                    _reason = "nvrtc_compile_failed"
                                    fused_warp_latched_off = True
                                elif "warp_device_buffer_overflow" in _reason:
                                    _reason = "warp_device_buffer_overflow"
                                else:
                                    _reason = f"warp_device_error: {_reason}"
                                _telemetry(
                                    {
                                        "event": "gpu_warp_kernel",
                                        "mode": "cpu_cv2_fallback",
                                        "reason": _reason,
                                        "batch": len(batch_jobs),
                                        "frames": len(paths),
                                        "identity_frames": 0,
                                        "compile_ms": None,
                                        "launches": 0,
                                        "warp_contract": WARP_CONTRACT,
                                    },
                                    output_path,
                                )
                        if processed is None:
                            # ASTROSTACK_WARP_DEVICE=0 posture or loud
                            # fallback above: finish the device-prepped
                            # batch on the host Keys two-remap chain — the
                            # same kernel cv2.INTER_CUBIC evaluates.  No
                            # B-spline route remains (PR4+5 unification).
                            rgb_host = cp.asnumpy(rgb_dev)
                            del rgb_dev
                            _t_hwc = time.perf_counter()
                            processed = _cpu_keys_warp_batch(
                                rgb_host,
                                a_batch,
                                out_shape=(y_end - y_start, x_end - x_start),
                                x_start=x_start,
                                y_start=y_start,
                                off_x=source_x_start,
                                off_y=source_y_start,
                                clamp_bounds=clamp_bounds,
                            )
                            del rgb_host
                        for frame in processed:
                            yield frame
                    if _warp_launches:
                        # Per-band device-warp event (same shape as the
                        # semi-fused band's) so the fallback branch's Keys
                        # warp engagement is visible in telemetry.
                        try:
                            from astrostack.gpu import (
                                warp_kernels as _warp_kernels,
                            )

                            _w_compile_ms = _warp_kernels.warp_compile_ms()
                        except Exception:
                            _w_compile_ms = None
                        _telemetry(
                            {
                                "event": "gpu_warp_kernel",
                                "mode": "rawmodule",
                                "reason": None,
                                "batch": batch_size,
                                "frames": len(paths),
                                "identity_frames": _identity_frames,
                                "compile_ms": _w_compile_ms,
                                "launches": _warp_launches,
                                "warp_contract": WARP_CONTRACT,
                            },
                            output_path,
                        )
                    return

                if (
                    isinstance(backend, CudaBackend)
                    and not register_grbg
                    and not cfa_split
                ):
                    raw_frames = []
                    bias_tile = None
                    dark_tile = None
                    flat_tile = None
                    batch_size = backend.recommended_batch_size(
                        (y_end - y_start, x_end - x_start)
                    )
                    for batch_start in range(0, len(jobs), batch_size):
                        batch_jobs = jobs[batch_start:batch_start + batch_size]
                        _t_read = time.perf_counter()
                        with ThreadPoolExecutor(
                            max_workers=min(registration_workers, len(batch_jobs), _OPEN_FITS_LIMIT.capacity)
                        ) as executor:
                            raw_frames = list(
                                executor.map(
                                    lambda job: _read_tile(
                                        job[0], y_start, y_end, x_start, x_end
                                    ),
                                    batch_jobs,
                                )
                            )
                        _HOT["read"] += time.perf_counter() - _t_read
                        _t_calib_read = time.perf_counter()
                        if masters["bias"] is not None:
                            bias_tile = _read_tile(
                                masters["bias"], y_start, y_end, x_start, x_end
                            )
                        if masters["dark"] is not None:
                            dark_tile = _read_tile(
                                masters["dark"], y_start, y_end, x_start, x_end
                            )
                        if masters["flat"] is not None:
                            flat_tile = _read_tile(
                                masters["flat"], y_start, y_end, x_start, x_end
                            )
                        _HOT["read"] += time.perf_counter() - _t_calib_read
                        calibrated = backend.calibrate_batch(
                            np.stack(raw_frames, axis=0),
                            bias=bias_tile,
                            dark=dark_tile,
                            dark_bias_subtracted=dark_bias_subtracted,
                            flat=flat_tile,
                            flat_mean=flat_mean,
                        )
                        for index, (path, _estimate, _pattern) in enumerate(batch_jobs):
                            frame = calibrated[index]
                            limit = saturation_limits.get(path)
                            if reject_saturated and limit is not None:
                                saturated = raw_frames[index] >= limit
                                if count_saturations:
                                    active_saturation_counts[path] += int(
                                        np.count_nonzero(saturated)
                                    )
                                frame = frame.copy()
                                frame[saturated] = np.nan
                            yield frame
                    return

                if (
                    isinstance(backend, CudaBackend)
                    and cfa_split
                    and workers > 1
                    and all(
                        np.allclose(
                            np.asarray(e.source_map),
                            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                        )
                        for _path, e, _pattern in jobs
                    )
                ):
                    # Batched CUDA path for unregistered CFA tiles: the raw
                    # mosaics are read in parallel, calibrated and cosmically
                    # corrected on the GPU as one batch (one upload, one
                    # download), then split into super-pixel planes with the
                    # identity shortcut — no per-frame GPU round-trips, no
                    # resampling.  Falls back to the generic per-frame path
                    # when any estimate is a real registration transform.
                    from astrostack.cosmetic import _cosmetic_gpu_batch
                    from astrostack.cfa import split_cfa_planes

                    bias_tile = (
                        None
                        if masters["bias"] is None
                        else _read_tile(
                            masters["bias"], y_start, y_end, x_start, x_end
                        )
                    )
                    dark_tile = (
                        None
                        if masters["dark"] is None
                        else _read_tile(
                            masters["dark"], y_start, y_end, x_start, x_end
                        )
                    )
                    flat_tile = (
                        None
                        if masters["flat"] is None
                        else _read_tile(
                            masters["flat"], y_start, y_end, x_start, x_end
                        )
                    )
                    # The output cell grid is at half mosaic resolution: out
                    # cell i covers mosaic rows (2i, 2i+1).  The identity
                    # source region is therefore exactly 2x the tile, like
                    # the per-frame corner transform (clamped to the mosaic,
                    # padded to even extents for split_cfa_planes).  After
                    # splitting, plane cell p covers mosaic cells 2p/2p+1,
                    # so out row i maps to plane row i - y0 // 2.
                    y0 = min(shape[0], 2 * y_start)
                    y1 = min(shape[0], 2 * y_end)
                    x0 = min(shape[1], 2 * x_start)
                    x1 = min(shape[1], 2 * x_end)
                    y0 -= y0 & 1
                    y1 += y1 & 1
                    x0 -= x0 & 1
                    x1 += x1 & 1
                    # Batch size scales with free VRAM.  The fused cosmetic
                    # pass materialises ≈8 batch-sized intermediates (8-
                    # neighbour stack, medians, gates), so budget ≈12× the
                    # frame footprint per batch and keep a sane 8..24 cap.
                    frame_bytes = (y1 - y0) * (x1 - x0) * np.dtype(np.float32).itemsize
                    _BATCH = max(
                        8,
                        min(24, int(backend.available_memory() // (12 * max(1, frame_bytes)))),
                    )
                    with ThreadPoolExecutor(
                        max_workers=min(registration_workers, len(jobs), _OPEN_FITS_LIMIT.capacity)
                    ) as executor:
                        for batch_start in range(0, len(jobs), _BATCH):
                            batch_end = min(batch_start + _BATCH, len(jobs))
                            batch_jobs = jobs[batch_start:batch_end]
                            raw_frames = list(
                                executor.map(
                                    lambda job: _cached_read_tile(
                                        job[0], y0, y1, x0, x1
                                    ),
                                    batch_jobs,
                                )
                            )
                            if equalize_cfa:
                                # Siril -equalize_cfa parity: per-frame class
                                # gains on the host, BEFORE calibration and
                                # the batched cosmetic pass — matching the
                                # generic _prepare_aligned_planes ordering.
                                # R50 (research 47 §2.3): WHOLE-FRAME
                                # per-frame gains (never re-measured from
                                # this batch's tiles).  This route reads via
                                # _cached_read_tile, whose LRU returns the
                                # CACHED object — so gains apply to a COPY
                                # (in-place here would double-gain the cache
                                # entry on the next identical region read).
                                for _b, (job_path, _je, job_pattern) in enumerate(
                                    batch_jobs
                                ):
                                    raw_frames[_b] = _apply_cfa_gains(
                                        raw_frames[_b],
                                        job_pattern,
                                        _frame_cfa_gains(job_path, job_pattern),
                                    )
                            corrected, _ = _cosmetic_gpu_batch(
                                backend.calibrate_batch(
                                    np.stack(raw_frames, axis=0),
                                    bias=bias_tile,
                                    dark=dark_tile,
                                    dark_bias_subtracted=dark_bias_subtracted,
                                    flat=flat_tile,
                                    flat_mean=flat_mean,
                                ),
                                8.0,
                                warm_fraction,
                            )
                            for index, (path, _estimate, pattern) in enumerate(batch_jobs):
                                frame = corrected[index]
                                limit = saturation_limits.get(path)
                                if reject_saturated and limit is not None:
                                    if count_saturations:
                                        active_saturation_counts[path] += int(
                                            np.count_nonzero(raw_frames[index] >= limit)
                                        )
                                    frame = np.where(raw_frames[index] >= limit, np.nan, frame)
                                planes = split_cfa_planes(frame, pattern)
                                out = np.full(
                                    (y_end - y_start, x_end - x_start, 3),
                                    np.nan,
                                    dtype=np.float32,
                                )
                                offset_y = y0 // 2
                                offset_x = x0 // 2
                                for channel, name in enumerate(("R", "G", "B")):
                                    plane = planes[name]
                                    r0 = max(0, y_start - offset_y)
                                    r1 = min(plane.shape[0], y_end - offset_y)
                                    c0 = max(0, x_start - offset_x)
                                    c1 = min(plane.shape[1], x_end - offset_x)
                                    if r1 > r0 and c1 > c0:
                                        out[
                                            r0 - (y_start - offset_y): r1 - (y_start - offset_y),
                                            c0 - (x_start - offset_x): c1 - (x_start - offset_x),
                                            channel,
                                        ] = plane[r0:r1, c0:c1]
                                yield out
                    return

                def prepare(job):
                    path, estimate, pattern = job
                    frame_dither = (
                        _dither_by_path.get(path)
                        if virtual_dither and _is_identity_map(estimate.source_map)
                        else None
                    )
                    if cfa_split:
                        return _prepare_aligned_planes(
                            path,
                            estimate,
                            y_start,
                            y_end,
                            x_start,
                            x_end,
                            shape,
                            backend=backend,
                            masters=masters,
                            dark_bias_subtracted=dark_bias_subtracted,
                            flat_mean=flat_mean,
                            saturation_limit=saturation_limits.get(path),
                            saturation_counts=(
                                active_saturation_counts if count_saturations else None
                            ),
                            cfa_pattern=pattern,
                            warm_fraction=warm_fraction,
                            warm_site_map=warm_site_map,
                            dark_scale=_frame_dark_scale,
                            equalize_cfa=equalize_cfa,
                            cfa_gains_for=_frame_cfa_gains,
                        )
                    return _prepare_aligned_tile(
                        path,
                        estimate,
                        y_start,
                        y_end,
                        x_start,
                        x_end,
                        shape,
                        backend=backend,
                        masters=masters,
                        dark_bias_subtracted=dark_bias_subtracted,
                        flat_mean=flat_mean,
                        reject_saturated=reject_saturated,
                        saturation_limit=saturation_limits.get(path),
                        saturation_counts=(
                            active_saturation_counts if count_saturations else None
                        ),
                        register_grbg=register_grbg,
                        cfa_pattern=pattern,
                        rgb_input=rgb_input,
                        warm_fraction=warm_fraction,
                        dark_scale=_frame_dark_scale,
                        equalize_cfa=equalize_cfa,
                        cfa_gains_for=_frame_cfa_gains,
                        cosmetic_mads_for=_frame_cosmetic_class_mads,
                        frame_dither=frame_dither,
                        region_reader=_region_reader,
                    )

                if workers == 1:
                    for job in jobs:
                        yield prepare(job)
                else:
                    with ThreadPoolExecutor(max_workers=min(workers, _OPEN_FITS_LIMIT.capacity)) as executor:
                        for frame in executor.map(prepare, jobs):
                            yield frame

            def _stack_band_device_warp(
                band_y_start: int, band_y_end: int
            ) -> tuple[np.ndarray, int, int]:
                """PR1 semi-fused device band: prep -> Keys warp -> combine.

                Card 39 §2.2: raw tiles are read per batch exactly like the
                fused host branch, but the warped RGB never leaves the
                device — the streaming accumulators or the buffered device
                N-buffer consume it directly.  Returns
                ``(stacked_tile_host, identity_frames, launches, batch)``.
                """
                cp = backend._cp
                # card 164 (user): the device-combine path used to skip the
                # global normalisation entirely (a +3 % production bug).  The
                # fold below applies the SAME per-frame, per-channel affine
                # the host combiner applies, right after the warp and before
                # the combine -- one implementation via normalization_affine.
                norm_s = norm_t = None
                if normalize != "none":
                    if norm_coeffs is None:
                        raise BackendError(
                            "normalize_device_unsupported: per-tile "
                            "normalisation has no device fold -- falling "
                            "back to the host combiner (card 164, never "
                            "silently skip the normalisation again)")
                    _loc, _scl = norm_coeffs
                    norm_s, norm_t = normalization_affine(_loc, _scl, normalize)
                source_maps = [
                    np.asarray(estimate.source_map, dtype=np.float32)
                    for _path, estimate, _pattern in jobs
                ]
                (
                    source_x_start,
                    source_x_end,
                    source_y_start,
                    source_y_end,
                ) = _fused_source_bounds(
                    source_maps, x_start, x_end, band_y_start, band_y_end, shape
                )
                out_h = band_y_end - band_y_start
                out_w = x_end - x_start
                batch_size = backend.recommended_batch_size(
                    (source_y_end - source_y_start, source_x_end - source_x_start)
                )
                # (F, 8) affine rows [a0..a5, fdx, fdy]: the backward map in
                # GLOBAL output coordinates.  The virtual dither stays a
                # separate per-frame offset (added after the affine minus
                # origin) so the fp32 rounding order matches the host maps
                # bit for bit; the kernel clamps dithered rows into the
                # mosaic exactly like the host np.clip.
                acoeffs = np.zeros((len(jobs), 8), dtype=np.float32)
                identity_frames = 0
                for _i, (_jp, _je, _jt) in enumerate(jobs):
                    _sm = source_maps[_i]
                    acoeffs[_i, :6] = _sm.reshape(6)
                    if virtual_dither and _is_identity_map(_je.source_map):
                        _fdx, _fdy = _virtual_dither_offset(_i)
                        acoeffs[_i, 6] = np.float32(_fdx)
                        acoeffs[_i, 7] = np.float32(_fdy)
                        identity_frames += 1
                clamp_bounds = (
                    np.float32(-source_x_start),
                    np.float32(shape[1] - 1 - source_x_start),
                    np.float32(-source_y_start),
                    np.float32(shape[0] - 1 - source_y_start),
                )
                if combine in ("opt_wmean", "sigma-clip"):
                    try:
                        _cp_pool = cp.get_default_memory_pool()
                        if (
                            _cp_pool.total_bytes() - _cp_pool.used_bytes()
                            > 128 * 1024 * 1024
                        ):
                            _cp_pool.free_all_blocks()
                    except Exception:
                        pass
                if combine == "opt_wmean":
                    if (
                        _warp_buffer_projected_bytes(
                            len(jobs), out_h, out_w
                        )
                        > int(0.8 * backend.available_memory())
                    ):
                        raise BackendError("warp_device_buffer_overflow")
                    warp_buffer = cp.empty(
                        (len(jobs), out_h, out_w, 3), dtype=cp.float32
                    )
                    filled = 0
                elif combine == "sigma-clip":
                    _sigma_buf_bytes = 4 * 3 * len(jobs) * out_h * out_w
                    _sigma_vram_limit = min(
                        768 * 1024 * 1024,
                        int(0.75 * backend.available_memory()),
                    )
                    if _sigma_buf_bytes > _sigma_vram_limit:
                        raise BackendError("warp_device_buffer_overflow")
                    warp_buffer = cp.empty(
                        (len(jobs), out_h, out_w, 3), dtype=cp.float32
                    )
                    filled = 0
                else:
                    warp_buffer = None
                if combine == "mean":
                    acc = backend.create_accumulator((out_h, out_w, 3))
                else:
                    acc = None
                _t_calib_read = time.perf_counter()
                bias_tile = (
                    None
                    if masters["bias"] is None
                    else _read_tile(
                        masters["bias"], source_y_start, source_y_end,
                        source_x_start, source_x_end,
                    )
                )
                dark_tile = (
                    None
                    if masters["dark"] is None
                    else _read_tile(
                        masters["dark"], source_y_start, source_y_end,
                        source_x_start, source_x_end,
                    )
                )
                flat_tile = (
                    None
                    if masters["flat"] is None
                    else _read_tile(
                        masters["flat"], source_y_start, source_y_end,
                        source_x_start, source_x_end,
                    )
                )
                _HOT["read"] += time.perf_counter() - _t_calib_read
                acoeffs_dev = _h2d_timed(cp, acoeffs)
                if norm_s is not None:
                    norm_s_dev = cp.asarray(norm_s, dtype=cp.float32)
                    norm_t_dev = cp.asarray(norm_t, dtype=cp.float32)
                    if norm_s_dev.ndim == 1:
                        norm_s_dev = norm_s_dev[:, None, None, None]
                        norm_t_dev = norm_t_dev[:, None, None, None]
                    else:
                        norm_s_dev = norm_s_dev[:, None, None, :]
                        norm_t_dev = norm_t_dev[:, None, None, :]
                else:
                    norm_s_dev = None
                    norm_t_dev = None
                launches = 0
                for batch_start in range(0, len(jobs), batch_size):
                    batch_jobs = jobs[batch_start:batch_start + batch_size]
                    _t_read = time.perf_counter()
                    if raw_pool.all_cached([job[0] for job in batch_jobs]):
                        raw_frames = raw_pool.read_regions_batch(
                            [job[0] for job in batch_jobs],
                            source_y_start, source_y_end,
                            source_x_start, source_x_end,
                            preserve_uint16=True,
                        )
                    else:
                        with ThreadPoolExecutor(
                            max_workers=min(registration_workers, len(batch_jobs), _OPEN_FITS_LIMIT.capacity)
                        ) as executor:
                            raw_frames = list(
                                executor.map(
                                    lambda job: _region_reader(
                                        job[0], source_y_start, source_y_end,
                                        source_x_start, source_x_end,
                                        preserve_uint16=True,
                                    ),
                                    batch_jobs,
                                )
                            )
                    _HOT["read"] += time.perf_counter() - _t_read
                    _batch_cfa_gains = (
                        [
                            _frame_cfa_gains(job_path, job_pattern)
                            for job_path, _je, job_pattern in batch_jobs
                        ]
                        if equalize_cfa
                        else None
                    )
                    _t_bp = time.perf_counter()
                    rgb_dev = backend.fused_grbg_prep_batch(
                        np.stack(raw_frames, axis=0),
                        bias=bias_tile,
                        dark=dark_tile,
                        dark_bias_subtracted=dark_bias_subtracted,
                        flat=flat_tile,
                        flat_mean=flat_mean,
                        pattern=batch_jobs[0][2] or "GRBG",
                        warm_fraction=warm_fraction,
                        # Card 89: whole-frame colour-class floors per frame
                        # (the band holds sub-frame windows).
                        class_mads=np.stack([
                            _frame_cosmetic_class_mads(_jp)
                            for _jp, _je, _jt in batch_jobs
                        ]),
                        cfa_gains=_batch_cfa_gains,
                    )
                    # PR1b (card 42): cosmetic-stage telemetry for the device
                    # prep (payload computed by the backend; this caller owns
                    # the transport so the event lands in the run's telemetry
                    # file, same split as the card-39 warp event).
                    _prep_cosmetic = getattr(
                        backend, "last_prep_cosmetic", None
                    )
                    if _prep_cosmetic is not None:
                        _telemetry(
                            {
                                "event": "gpu_prep_cosmetic",
                                **_prep_cosmetic,
                                "frames": len(paths),
                            },
                            output_path,
                        )
                    _HOT["prep"] += time.perf_counter() - _t_bp
                    _i0 = batch_start
                    _i1 = _i0 + len(batch_jobs)
                    a_batch = acoeffs_dev[_i0:_i1]
                    _t_bw = time.perf_counter()
                    warped = backend.warp_device_batch(
                        rgb_dev,
                        a_batch,
                        out_shape=(out_h, out_w),
                        x_start=x_start,
                        y_start=band_y_start,
                        off_x=source_x_start,
                        off_y=source_y_start,
                        clamp_bounds=clamp_bounds,
                    )
                    launches += 1
                    _HOT["warp_dev"] += time.perf_counter() - _t_bw
                    _t_bc = time.perf_counter()
                    if norm_s_dev is not None:
                        warped = warped * norm_s_dev[_i0:_i1] + norm_t_dev[_i0:_i1]
                    if warp_buffer is not None:
                        n1 = filled + warped.shape[0]
                        warp_buffer[filled:n1] = warped
                        filled = n1
                        del warped
                    else:
                        backend.add_frame_batch_device(acc, warped)
                        del warped
                    _HOT["combine"] += time.perf_counter() - _t_bc
                del rgb_dev, acoeffs_dev
                if norm_s_dev is not None:
                    del norm_s_dev, norm_t_dev
                if combine == "mean":
                    stacked = backend.finish(acc)
                elif combine == "sigma-clip":
                    _t_sc = time.perf_counter()
                    _device_moments = hasattr(backend, "finish_moments_device") and hasattr(
                        backend, "clip_bounds_device"
                    )
                    if _device_moments:
                        center_dev = spread_dev = None
                        final_host: np.ndarray | None = None
                        for _pass in range(sigma_iterations + 1):
                            acc = backend.create_moment_accumulator(
                                (out_h, out_w, 3)
                            )
                            can_clip = lower = upper = None
                            if center_dev is not None and spread_dev is not None:
                                can_clip, lower, upper = backend.clip_bounds_device(
                                    center_dev, spread_dev, sigma_low, sigma_high
                                )
                            for _n0 in range(0, len(jobs), batch_size):
                                backend.add_moment_batch_device(
                                    acc,
                                    warp_buffer[_n0:_n0 + batch_size],
                                    center=None,
                                    spread=None,
                                    sigma_low=sigma_low,
                                    sigma_high=sigma_high,
                                    can_clip=can_clip,
                                    lower=lower,
                                    upper=upper,
                                )
                            del can_clip, lower, upper
                            if _pass < sigma_iterations:
                                center_dev, spread_dev, _enough_dev = (
                                    backend.finish_moments_device(acc)
                                )
                                del _enough_dev
                            else:
                                final_host, _ = backend.finish_moments(acc)
                                del center_dev, spread_dev
                                center_dev = spread_dev = None
                            del acc
                        del warp_buffer
                        stacked = final_host
                    else:
                        center: np.ndarray | None = None
                        spread: np.ndarray | None = None
                        final: np.ndarray | None = None
                        for _pass in range(sigma_iterations + 1):
                            acc = backend.create_moment_accumulator(
                                (out_h, out_w, 3)
                            )
                            for _n0 in range(0, len(jobs), batch_size):
                                backend.add_moment_batch_device(
                                    acc,
                                    warp_buffer[_n0:_n0 + batch_size],
                                    center=center,
                                    spread=spread,
                                    sigma_low=sigma_low,
                                    sigma_high=sigma_high,
                                )
                            center, spread = backend.finish_moments(acc)
                            final = center
                            del acc
                        del warp_buffer
                        stacked = final
                    _HOT["combine"] += time.perf_counter() - _t_sc
                else:
                    combined_dev, rej, tot = backend.opt_wmean_combine_device(
                        warp_buffer,
                        kappa=opt_wmean_kappa,
                        gain=opt_wmean_gain,
                        bias=opt_wmean_bias,
                        read_noise=opt_wmean_read_noise,
                    )
                    tile_stacker.rejected_samples += rej
                    tile_stacker.total_samples += tot
                    stacked = cp.asnumpy(combined_dev)
                    del combined_dev, warp_buffer
                try:
                    _cp_pool = cp.get_default_memory_pool()
                    if _cp_pool.free_bytes() > 256 * 1024 * 1024:
                        _cp_pool.free_all_blocks()
                except Exception:
                    pass
                return stacked, identity_frames, launches, batch_size

            while sub_y_start < tile_y_end:
                y_start = sub_y_start
                y_end = min(tile_y_end, sub_y_start + chunk_rows)
                band_shape = (
                    (y_end - y_start, x_end - x_start, 3)
                    if (register_grbg or cfa_split or rgb_input)
                    else (y_end - y_start, x_end - x_start)
                )
                stack_pass = 0
                band_counts = {path: 0 for path in paths}
                # Fresh per attempt: a retried band recounts exactly.
                active_saturation_counts = band_counts
                # Fresh per attempt for the same reason: an OOM retry
                # rebuilds the sentinel accumulators and re-observes the
                # band from its first row.
                sentinel_band_acc: SentinelBandAccumulator | None = None
                sentinel_pass_cell = [0]
                if sentinel_z_work is not None:
                    sentinel_band_acc = SentinelBandAccumulator(
                        band_shape,
                        sentinel_groups,
                        sentinel_weights,
                    )
                need_mask_buffer = mask_generating or combine == "weighted_sigma_clip"
                band_mask = None
                mask2d = None
                if need_mask_buffer:
                    if register_grbg or cfa_split:
                        band_mask = np.zeros(
                            (
                                len(paths),
                                y_end - y_start,
                                x_end - x_start,
                                3,
                            ),
                            dtype=bool,
                        )
                    else:
                        band_mask = np.zeros(
                            (len(paths), y_end - y_start, x_end - x_start),
                            dtype=bool,
                        )
                try:
                    from astrostack.gpu import pool_guard

                    with pool_guard(label=f"tile-{tile_index}") as pool_stats:
                        frame_source = aligned_frame_tiles
                        if normalize != "none":
                            if norm_coeffs is not None:
                                norm_locations, norm_scales = norm_coeffs
                                frame_source = lambda: _apply_frame_normalization(
                                    aligned_frame_tiles(),
                                    norm_locations,
                                    norm_scales,
                                    normalize,
                                )
                            else:
                                frame_source = lambda: _normalize_aligned_tiles(
                                    aligned_frame_tiles(), normalize
                                )
                        if sentinel_band_acc is not None:
                            # The sentinel observes exactly what the main
                            # combiner consumes (post-calibration/cosmetic/
                            # debayer/normalize/align).  Two-pass methods
                            # (sigma-clip) drain the source per iteration;
                            # only the FIRST pass is observed — unclipped
                            # samples, as the design requires.  The
                            # observer never modifies frames, so the stack
                            # output is byte-identical with/without it.
                            base_frame_source = frame_source
                            sentinel_accumulator = sentinel_band_acc
                            pass_cell = sentinel_pass_cell

                            def observing_frame_source(
                                _base=base_frame_source,
                                _acc=sentinel_accumulator,
                                _cell=pass_cell,
                            ):
                                pass_index = _cell[0]
                                _cell[0] += 1
                                for frame_index, frame in enumerate(_base()):
                                    if pass_index == 0:
                                        _acc.observe(frame_index, frame)
                                    yield frame

                            frame_source = observing_frame_source
                        run_kwargs = {"shape": band_shape, "frame_count": len(paths)}
                        if not isinstance(tile_stacker, TileStacker):
                            run_kwargs["rejection_mask"] = band_mask
                        stacked_tile = None
                        if warp_tile_active and isinstance(backend, CudaBackend):
                            # PR1 semi-fused device band (card 39 §2.2).
                            # OOM propagates to the outer halving handler;
                            # every other device failure falls back loudly
                            # to the host fused branch below.
                            try:
                                (
                                    stacked_tile,
                                    _w_identity,
                                    _w_launches,
                                    _w_batch,
                                ) = _stack_band_device_warp(y_start, y_end)
                                try:
                                    from astrostack.gpu import (
                                        warp_kernels as _warp_kernels,
                                    )

                                    _w_compile_ms = _warp_kernels.warp_compile_ms()
                                except Exception:
                                    _w_compile_ms = None
                                _telemetry(
                                    {
                                        "event": "gpu_warp_kernel",
                                        "mode": "rawmodule",
                                        "reason": None,
                                        "batch": _w_batch,
                                        "frames": len(paths),
                                        "identity_frames": _w_identity,
                                        "compile_ms": _w_compile_ms,
                                        "launches": _w_launches,
                                        "warp_contract": WARP_CONTRACT,
                                    },
                                    output_path,
                                )
                            except StackError:
                                raise
                            except CudaOutOfMemoryError:
                                raise
                            except (BackendError, RuntimeError) as _warp_exc:
                                _reason_lines = (
                                    str(_warp_exc).strip().splitlines()
                                )
                                _reason = (
                                    _reason_lines[0][:120] if _reason_lines else ""
                                )
                                if "NVRTC could not compile" in _reason:
                                    _reason = "nvrtc_compile_failed"
                                elif "warp_device_buffer_overflow" in _reason:
                                    _reason = "warp_device_buffer_overflow"
                                else:
                                    _reason = f"warp_device_error: {_reason}"
                                _telemetry(
                                    {
                                        "event": "gpu_warp_kernel",
                                        "mode": "cpu_cv2_fallback",
                                        "reason": _reason,
                                        "batch": 0,
                                        "frames": 0,
                                        "identity_frames": 0,
                                        "compile_ms": None,
                                        "launches": 0,
                                        "warp_contract": WARP_CONTRACT,
                                    },
                                    output_path,
                                )
                                warp_tile_active = False
                                warp_latched_off = True
                                stacked_tile = None
                        if stacked_tile is None:
                            stacked_tile = tile_stacker.run(frame_source, **run_kwargs)
                        if sentinel_band_acc is not None:
                            (
                                band_z_raw,
                                band_sigma_frame,
                                band_m_full,
                                band_n_a,
                                band_n_b,
                                _band_stats,
                            ) = sentinel_band_acc.finish()
                            sentinel_z_work[0, y_start:y_end, x_start:x_end] = band_z_raw
                            sentinel_z_work[1, y_start:y_end, x_start:x_end] = band_sigma_frame
                            sentinel_z_work[2, y_start:y_end, x_start:x_end] = band_m_full
                            sentinel_n_work[0, y_start:y_end, x_start:x_end] = band_n_a
                            sentinel_n_work[1, y_start:y_end, x_start:x_end] = band_n_b
                    if pool_stats.get("used_mb"):
                        _telemetry(
                            {"event": "gpu_pool", "tile": tile_index, **pool_stats},
                            output_path,
                        )
                    if band_mask is not None:
                        mask2d = (
                            band_mask.any(axis=-1)
                            if band_mask.ndim == 4
                            else band_mask
                        )
                        if mask_generating and mask_map is not None:
                            mask_map[:, y_start:y_end, x_start:x_end] = (
                                mask2d.astype(np.uint8)
                            )
                    if drizzle:
                        block = _drizzle_tile(
                            region=(y_start, y_end, x_start, x_end),
                            jobs=jobs,
                            shape=shape,
                            backend=backend,
                            masters=masters,
                            dark_bias_subtracted=dark_bias_subtracted,
                            flat_mean=flat_mean,
                            reject_saturated=reject_saturated,
                            saturation_limits=saturation_limits,
                            warm_fraction=warm_fraction,
                            warm_site_map=warm_site_map,
                            dark_scale=_frame_dark_scale,
                            frame_weights=(
                                frame_weights
                                if combine in {"weighted", "weighted_sigma_clip"}
                                else None
                            ),
                            rejection_map=mask_map,
                            scale=drizzle_scale,
                            pixfrac=drizzle_pixfrac,
                            kernel=drizzle_kernel,
                            norm_locations=(
                                norm_coeffs[0] if norm_coeffs is not None else None
                            ),
                            norm_scales=(
                                norm_coeffs[1] if norm_coeffs is not None else None
                            ),
                            normalize_mode=normalize,
                            rgb_input=rgb_input,
                            region_reader=_region_reader,
                        )
                        band_ky0 = int(math.floor(y_start * drizzle_scale + 0.5))
                        band_ky1 = int(math.floor(y_end * drizzle_scale + 0.5))
                        band_kx0 = int(math.floor(x_start * drizzle_scale + 0.5))
                        band_kx1 = int(math.floor(x_end * drizzle_scale + 0.5))
                        result_map[:, band_ky0:band_ky1, band_kx0:band_kx1] = block
                    elif register_grbg or cfa_split or rgb_input:
                        result_map[:, y_start:y_end, x_start:x_end] = np.moveaxis(
                            stacked_tile, -1, 0
                        )
                    else:
                        result_map[y_start:y_end, x_start:x_end] = stacked_tile
                    result_map.flush()
                    if mask_map is not None and mask_generating:
                        mask_map.flush()
                except Exception as exc:
                    is_oom = _is_out_of_memory(exc)
                    if not is_oom:
                        # A non-OOM failure while the CUDA backend is active
                        # (kernel compile error, transient device failure,
                        # ...) degrades to the CPU backend; a programming or
                        # user-input error still propagates.
                        if (
                            _is_programming_error(exc)
                            or cpu_fallback
                            or device != "cuda"
                        ):
                            raise
                    elif (
                        not cpu_fallback
                        and halvings < _OOM_MAX_HALVINGS
                        and (y_end - y_start) > 1
                    ):
                        halvings += 1
                        chunk_rows = max(1, chunk_rows // 2)
                        try:
                            if isinstance(backend, CudaBackend):
                                backend._cp.get_default_memory_pool().free_all_blocks()
                        except Exception:
                            pass
                        print(
                            f"astrostack: out of memory while stacking tile "
                            f"{tile_index}; retrying with {chunk_rows}-row "
                            "chunks.",
                            file=sys.stderr,
                            flush=True,
                        )
                        _telemetry(
                            {
                                "event": "oom_fallback",
                                "attempt": halvings,
                                "tile_mb": max(1, int(tile_mb) >> halvings),
                            },
                            output_path,
                        )
                        continue
                    if cpu_fallback or device != "cuda":
                        raise
                    if is_oom:
                        print(
                            "astrostack: CUDA out of memory; falling back to "
                            "the CPU backend for the remaining stack.",
                            file=sys.stderr,
                            flush=True,
                        )
                        fallback_event = "oom_fallback"
                    else:
                        print(
                            "astrostack: CUDA backend failure; falling back "
                            "to the CPU backend for the remaining stack.",
                            file=sys.stderr,
                            flush=True,
                        )
                        fallback_event = "gpu_fallback"
                    _telemetry(
                        {
                            "event": fallback_event,
                            "attempt": halvings + 1,
                            "tile_mb": int(tile_mb),
                            "device": "cpu",
                        },
                        output_path,
                    )
                    backend = CpuBackend()
                    try:
                        from astrostack.device import optimal_threads

                        workers = max(1, int(optimal_threads()))
                    except Exception:
                        workers = _cpu_worker_count()
                    tile_stacker = _make_tile_combiner(
                        backend=backend,
                        method=combine,
                        sigma_low=sigma_low,
                        sigma_high=sigma_high,
                        sigma_iterations=sigma_iterations,
                        frame_weights=frame_weights,
                        record_rejection=mask_generating,
                        opt_wmean_gain=opt_wmean_gain,
                        opt_wmean_bias=opt_wmean_bias,
                        opt_wmean_read_noise=opt_wmean_read_noise,
                        opt_wmean_kappa=opt_wmean_kappa,
                        telemetry_path=output_path,
                    )
                    header["STACKDEV"] = ("CPU", "Processing backend")
                    cpu_fallback = True
                    chunk_rows = tile_y_end - tile_y_start
                    halvings = 0
                    continue
                if band_mask is not None and combine == "weighted_sigma_clip":
                    wsc_rejected_total += int(mask2d.sum())
                    wsc_total_samples += int(mask2d.size)
                for frame_path, count in band_counts.items():
                    tile_saturation_counts[frame_path] += count
                sub_y_start = y_end
            saturation_pixels.append(sum(tile_saturation_counts.values()))
            _write_checkpoint(
                state_path,
                config_hash=config_hash,
                completed_tiles=tile_index,
                saturation_pixels=saturation_pixels,
            )
            completed_tiles = tile_index
            tile_suffix = ""
            if isinstance(tile_stacker, _OptWMeanTileCombiner):
                tile_rej = tile_stacker.rejected_samples - opt_prev_rej
                tile_tot = tile_stacker.total_samples - opt_prev_tot
                opt_prev_rej += tile_rej
                opt_prev_tot += tile_tot
                if tile_tot > 0:
                    tile_suffix = (
                        f" (winsorized rejection "
                        f"{100.0 * tile_rej / tile_tot:.3f}%)"
                    )
            print(
                f"Processed tile {tile_index}/{total_tiles}{tile_suffix}",
                flush=True,
            )

        _phases["phase_combine_s"] = time.perf_counter() - _t_combine
        if _perf_scope_open:
            try:
                from astrostack.perf.registry import end_run as _perf_end_run

                _perf_end_run()
            except Exception:
                pass

        if combine == "weighted_sigma_clip" and wsc_total_samples > 0:
            _telemetry(
                {
                    "event": "wsc",
                    "rejected_fraction": round(
                        min(1.0, wsc_rejected_total / wsc_total_samples), 6
                    ),
                    "n_frames": len(paths),
                },
                output_path,
            )
        if (
            combine == "opt_wmean"
            and isinstance(tile_stacker, _OptWMeanTileCombiner)
            and tile_stacker.total_samples > 0
        ):
            _telemetry(
                {
                    "event": "opt_wmean",
                    "rejected_fraction": round(
                        min(
                            1.0,
                            tile_stacker.rejected_samples
                            / tile_stacker.total_samples,
                        ),
                        6,
                    ),
                    "n_frames": len(paths),
                    "kappa": opt_wmean_kappa,
                    "gain": opt_wmean_gain,
                    "bias": opt_wmean_bias,
                    "read_noise": opt_wmean_read_noise,
                },
                output_path,
            )
        if reject_saturated:
            header["SATPIX"] = (
                sum(saturation_pixels),
                "Saturated input samples excluded",
            )
            header.add_history(
                "AstroStack counted saturated input samples once, excluding "
                "repeated sigma-clipping passes."
            )
        result_map.flush()
        result_map._mmap.close()
        del result_map
        result_map = None

        # ---- Sentinel analysis + targeted repair (post-stack) ----
        # Runs BEFORE the staged FITS is written so the output, the
        # rejection sidecar (REJN/REJPCT), and the sentinel sidecar all
        # reflect any repair.  A flood-level confirmed mask aborts here,
        # before any output exists (RISK_AUDIT S3-1: never silently skip
        # or silently widen thresholds).
        sentinel_info: dict | None = None
        sentinel_z_final: np.ndarray | None = None
        sentinel_mask_u8: np.ndarray | None = None
        sentinel_sigma_pred: np.ndarray | None = None
        repair_stats: dict | None = None
        if sentinel_active:
            _t_sentinel = time.perf_counter()
            header["SENT"] = (1, "Split-half sentinel computed")
            header["SENTK"] = (float(z_trig), "Sentinel trigger threshold")
            header["SENTCAP"] = (
                float(cap_percent), "Sentinel repair budget cap (% of frame)"
            )
            header["SENTGRP"] = (
                sentinel_grouping_label, "Sentinel grouping mode + seed"
            )
            if sentinel_map_path is not None:
                header["SENTFILE"] = (
                    sentinel_map_path.name, "Sentinel z-map sidecar"
                )
            if sentinel_off:
                sentinel_z_final = np.full(stack_shape, np.nan, dtype=np.float32)
                sentinel_mask_u8 = np.zeros(stack_shape, dtype=np.uint8)
                sentinel_info = {
                    "n_frames": len(paths),
                    "n_a": 0,
                    "n_b": 0,
                    "grouping": sentinel_grouping_label,
                    "z_trig": float(z_trig),
                    "cap_percent": float(cap_percent),
                    "repaired": False,
                    "detrend_box": DEFAULT_DETREND_BOX,
                }
            else:
                sentinel_z_final, sentinel_sigma_pred, _floor_stats = finalize_z(
                    np.asarray(sentinel_z_work[0]),
                    np.asarray(sentinel_z_work[1]),
                    np.asarray(sentinel_z_work[2]),
                    np.asarray(sentinel_n_work[0]),
                    np.asarray(sentinel_n_work[1]),
                )
                # Protected science mask (DESIGN 1b): dilated FDR star
                # cores + non-finite coverage, at final-stack noise
                # (sigma_pred/2 for a balanced split).  Protected pixels
                # never vote in the Hough and are never repaired.
                stack_for_protection = np.memmap(
                    work_path, mode="r", dtype=np.float32,
                    shape=output_shape, order="C",
                )
                try:
                    protected_mask = build_protected_mask(stack_for_protection)
                finally:
                    stack_for_protection._mmap.close()
                    del stack_for_protection
                frame_pixels = stack_shape[0] * stack_shape[1]
                cap_pixels = int(round(frame_pixels * cap_percent / 100.0))
                analysis = analyze_sentinel(
                    sentinel_z_final,
                    protected_mask,
                    z_trig=z_trig,
                    cap_pixels=cap_pixels,
                    level_map=np.asarray(sentinel_z_work[2]),
                    sigma_map=np.asarray(sentinel_z_work[1]),
                )
                sentinel_mask_u8 = analysis.mask.astype(np.uint8)
                confirmed_px = int(analysis.stats.get("confirmed_pixels", 0))
                if analysis.stats.get("budget_exceeded"):
                    _telemetry(
                        {
                            "event": "sentinel_budget_skip",
                            "confirmed_pixels": confirmed_px,
                            "cap_pixels": cap_pixels,
                            "repair": bool(sentinel_repair),
                        },
                        output_path,
                    )
                    if sentinel_repair:
                        raise StackError(
                            f"Sentinel confirmed mask covers {confirmed_px} px "
                            f"({100.0 * confirmed_px / max(1, frame_pixels):.3f}% "
                            "of the frame), above the --sentinel-cap "
                            f"{cap_percent:g}% repair budget. Aborting before "
                            "repair: raise --sentinel-cap, raise --sentinel-k, "
                            "or fix the calibration."
                        )
                _telemetry(
                    {
                        "event": "sentinel_analysis",
                        **{
                            key: analysis.stats.get(key)
                            for key in (
                                "trigger_pixels", "candidates", "accepted",
                                "confirmed_pixels", "budget_exceeded",
                            )
                        },
                        "n_segments": len(analysis.segments),
                        "wall_s": round(time.perf_counter() - _t_sentinel, 3),
                    },
                    output_path,
                )
                if sentinel_repair and confirmed_px:
                    if normalize != "none" and norm_coeffs is None:
                        raise StackError(
                            "Sentinel repair needs the global per-frame "
                            "normalization coefficients; the main pass fell "
                            "back to per-tile normalization, which the "
                            "repair pass cannot reproduce. Re-run without "
                            "--sentinel-repair or investigate the "
                            "normalization warning above."
                        )
                    from astrostack.repair import (
                        RepairContext,
                        run_targeted_repair,
                    )

                    repair_dither: dict[int, tuple[float, float]] = {}
                    fused_dither_path = bool(
                        virtual_dither
                        and register_grbg
                        and registration_model == "translation"
                        and not reject_saturated
                        and shape[0] * shape[1] >= 2_000_000
                        and device == "cuda"
                        and len({pattern for pattern in patterns}) == 1
                    )
                    if fused_dither_path:
                        if cpu_fallback:
                            raise StackError(
                                "Sentinel repair is unsupported after a "
                                "mid-run CUDA->CPU fallback: identity-frame "
                                "dither handling differs between the fused "
                                "and per-frame paths, so repaired samples "
                                "could not be aligned pixel-identically."
                            )
                        repair_dither = {
                            index: _virtual_dither_offset(index)
                            for index, estimate in enumerate(registrations)
                            if _is_identity_map(estimate.source_map)
                        }
                    repair_backend = CpuBackend()
                    repair_context = RepairContext(
                        paths=paths,
                        estimates=registrations,
                        patterns=patterns,
                        image_shape=shape,
                        channels=bool(register_grbg or cfa_split),
                        cfa_split=cfa_split,
                        register_grbg=register_grbg,
                        backend=repair_backend,
                        masters=masters,
                        dark_bias_subtracted=dark_bias_subtracted,
                        flat_mean=flat_mean,
                        saturation_limits=saturation_limits,
                        reject_saturated=reject_saturated,
                        warm_fraction=warm_fraction,
                        dark_scale=_frame_dark_scale,
                        equalize_cfa=equalize_cfa,
                        cfa_gains_for=_frame_cfa_gains,
                        normalize=normalize,
                        norm_locations=(
                            None if norm_coeffs is None else norm_coeffs[0]
                        ),
                        norm_scales=(
                            None if norm_coeffs is None else norm_coeffs[1]
                        ),
                        dither_offsets=repair_dither,
                        make_combiner=lambda: _make_tile_combiner(
                            backend=repair_backend,
                            method=combine,
                            sigma_low=sigma_low,
                            sigma_high=sigma_high,
                            sigma_iterations=sigma_iterations,
                            frame_weights=frame_weights,
                            record_rejection=False,
                            opt_wmean_gain=opt_wmean_gain,
                            opt_wmean_bias=opt_wmean_bias,
                            opt_wmean_read_noise=opt_wmean_read_noise,
                            opt_wmean_kappa=opt_wmean_kappa,
                            telemetry_path=output_path,
                        ),
                        frame_weights=frame_weights,
                    )
                    repair_map = np.memmap(
                        work_path, mode="r+", dtype=np.float32,
                        shape=output_shape, order="C",
                    )
                    try:
                        repair_stats = run_targeted_repair(
                            repair_context,
                            confirmed_mask=analysis.mask,
                            sigma_pred=sentinel_sigma_pred,
                            result_map=repair_map,
                            mask_map=mask_map if mask_generating else None,
                            channels_first=bool(register_grbg or cfa_split),
                        )
                    finally:
                        repair_map.flush()
                        repair_map._mmap.close()
                        del repair_map
                    _telemetry(
                        {
                            "event": "sentinel_repair",
                            **{
                                key: value
                                for key, value in repair_stats.items()
                                if key != "offender_indices"
                            },
                            "offender_frames": repair_stats["offender_indices"],
                        },
                        output_path,
                    )
                    header["SENTREP"] = (1, "Sentinel targeted repair ran")
                    header["SENTNPX"] = (
                        int(repair_stats["n_pixels"]), "Repaired pixels"
                    )
                    header["SENTFRM"] = (
                        ",".join(
                            str(index)
                            for index in repair_stats["offender_indices"]
                        )[:60],
                        "Offender frame indices (0-based, repair)",
                    )
                sentinel_info = {
                    "n_frames": len(paths),
                    "n_a": int(np.count_nonzero(np.asarray(sentinel_groups) == 0)),
                    "n_b": int(np.count_nonzero(np.asarray(sentinel_groups) == 1)),
                    "grouping": sentinel_grouping_label,
                    "z_trig": float(z_trig),
                    "cap_percent": float(cap_percent),
                    "repaired": repair_stats is not None,
                    "repaired_pixels": int((repair_stats or {}).get("n_pixels", 0)),
                    "offender_frames": ",".join(
                        str(index)
                        for index in (repair_stats or {}).get(
                            "offender_indices", []
                        )
                    ),
                    "detrend_box": DEFAULT_DETREND_BOX,
                }

        staged_output = staged_path
        try:
            staged_output.unlink()
        except FileNotFoundError:
            pass
        output_data = np.memmap(
            work_path, mode="r", dtype=np.float32, shape=output_shape, order="C"
        )
        rejection_fits_pending: (
            tuple[Path, list[np.ndarray], int, float] | None
        ) = None
        if mask_map is not None and mask_generating:
            # Coverage (never-sampled pixels) comes from the stack result at
            # the mask's resolution; the drizzle output grid is supersampled
            # and does not align, so drizzle runs treat every pixel as sampled.
            coverage = output_data if not drizzle else None
            planes, n_rejected, pct = _prepare_rejection_map_fits(
                mask_map,
                coverage,
                combine,
                3 if (register_grbg or cfa_split) else 1,
            )
            rejection_fits_pending = (
                rejection_fits_path,
                planes,
                n_rejected,
                pct,
            )
        output_hdu = fits.PrimaryHDU(data=output_data, header=header)
        output_hdu.header.add_history(
            f"AstroStack elapsed time: {time.monotonic() - started:.2f} seconds."
        )
        try:
            try:
                output_hdu.writeto(staged_output, overwrite=True, checksum=True)
            except (OSError, ValueError) as exc:
                raise StackError(f"Could not write staged FITS output: {exc}") from exc
        finally:
            output_data._mmap.close()
            del output_hdu
            del output_data

        try:
            if overwrite:
                os.replace(staged_output, output_path)
            else:
                os.link(staged_output, output_path)
                os.unlink(staged_output)
        except FileExistsError as exc:
            raise StackError(
                f"Output appeared during processing; refusing to replace: {output_path}"
            ) from exc
        except OSError as exc:
            raise StackError(f"Could not finalize output {output_path}: {exc}") from exc
        staged_output = None
        checkpoint_completed = True
        if rejection_fits_pending is not None:
            fits_path, planes, n_rejected, pct = rejection_fits_pending
            try:
                _write_rejection_map_fits(
                    fits_path, planes, n_rejected, pct, combine
                )
            except (OSError, ValueError) as exc:
                raise StackError(
                    f"Could not write rejection-map FITS {fits_path}: {exc}"
                ) from exc
        if (
            sentinel_active
            and sentinel_z_final is not None
            and sentinel_map_path is not None
        ):
            try:
                write_sentinel_fits(
                    sentinel_map_path,
                    sentinel_z_final,
                    sentinel_mask_u8,
                    info=sentinel_info or {},
                    groups=sentinel_groups,
                )
            except (OSError, ValueError) as exc:
                raise StackError(
                    f"Could not write sentinel sidecar {sentinel_map_path}: {exc}"
                ) from exc
        _telemetry(
            {
                "event": "hot_loop",
                **{f"hot_{k}_s": round(v, 3) for k, v in _HOT.items()},
                **{f"hotbk_{k}_s": round(v, 3) for k, v in _HOTBK.items()},
            },
            output_path,
        )
        _telemetry(
            {
                "event": "done",
                "elapsed_s": round(time.monotonic() - started, 3),
                # Measured after the tile loop (post-registration), so it is
                # reported here instead of the pre-dispatch "phases" event.
                "phase_combine_s": round(_phases["phase_combine_s"], 6),
            },
            output_path,
        )
    finally:
        # R2: flush failures must not leak handles nor mask a pending
        # exception — flush loudly only when the body succeeded; close
        # unconditionally so the memmap handles never leak (Windows).
        pending_exc = sys.exc_info()[0] is not None
        try:
            _raw_pool_finalizer.detach()
        except Exception:
            pass
        raw_pool.close()
        # R3: restore the batch-plan env override BEFORE returning
        # (or unwinding) — a leaked pinned batch makes every later
        # CUDA batch-size pin in-process order-dependent.
        if _plan_batch_prev is not None:
            os.environ["ASTROSTACK_CUDA_BATCH"] = _plan_batch_prev
        elif _plan_batch_pin is not None:
            os.environ.pop("ASTROSTACK_CUDA_BATCH", None)
        if result_map is not None:
            try:
                result_map.flush()
            except Exception:
                if not pending_exc:
                    raise
            result_map._mmap.close()
            del result_map
        for _work in (sentinel_z_work, sentinel_n_work):
            if _work is not None:
                try:
                    _work.flush()
                except Exception:
                    if not pending_exc:
                        raise
                _work._mmap.close()
        sentinel_z_work = None
        sentinel_n_work = None
        if mask_manager is not None:
            mask_manager.__exit__(*sys.exc_info())
            mask_manager = None
        if mask_hdul is not None:
            try:
                mask_hdul.close()
            except Exception as exc:
                print(
                    "astrostack: could not close the rejection-map FITS "
                    f"handle ({type(exc).__name__}: {exc}); the sidecar may "
                    "stay locked on Windows.",
                    file=sys.stderr,
                    flush=True,
                )
            mask_hdul = None
        _unlink_best_effort(staged_path, label="staged output")
        if checkpoint_completed:
            for temporary_path, label in (
                (work_path, "stack work file"),
                (state_path, "checkpoint state"),
                (checkpoint_temp_path, "checkpoint temp"),
                (sentinel_work_path, "sentinel work file"),
            ):
                if temporary_path is None:
                    continue
                _unlink_best_effort(temporary_path, label=label)
        elif not state_path.exists():
            _unlink_best_effort(work_path, label="stack work file")
            if sentinel_work_path is not None:
                _unlink_best_effort(
                    sentinel_work_path, label="sentinel work file"
                )

    return StackResult(
        kept_paths=tuple(paths),
        registrations=tuple(registrations) if register_grbg else None,
        normalize_global=normalize_global,
    )