"""Shared FITS discovery, validation, and tiled reads."""

from __future__ import annotations

import logging
import math
import os
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Sequence

import numpy as np
from astropy.io import fits

from astrostack.errors import StackError
from astrostack.atomic_memmap import AtomicMemmap, atomic_memmap

logger = logging.getLogger(__name__)


class OpenFitsLimiter:
    """Bound concurrent readonly ``fits.open`` calls (Windows handle pressure).

    On Windows each open FITS consumes a file handle; a large frame list
    read through several helpers must not hold unbounded handles at once.
    Capacity comes from ``ASTROSTACK_MAX_OPEN`` (default 96).
    """

    def __init__(self, capacity: int | None = None) -> None:
        if capacity is None:
            try:
                capacity = int(os.environ.get("ASTROSTACK_MAX_OPEN", "96"))
            except ValueError:
                capacity = 96
        self.capacity = max(1, capacity)
        self._semaphore = threading.BoundedSemaphore(self.capacity)

    def __enter__(self) -> "OpenFitsLimiter":
        self._semaphore.acquire()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._semaphore.release()


# One limiter per process: every FITS read goes through open_fits() so the
# whole pipeline shares a single handle budget.
OPEN_FITS_LIMIT = OpenFitsLimiter()


@contextmanager
def open_fits(path: Path, *, memmap: bool = False, limit: bool = True,
              do_not_scale: bool = False):
    """Open a FITS file under the shared file-descriptor budget.

    All modules must open FITS through this helper instead of calling
    ``fits.open`` directly: an 800-frame stack otherwise opens handles
    outside the budget and Windows answers "Too many open files".
    """
    guard = OPEN_FITS_LIMIT if limit else nullcontext()
    with guard:
        with fits.open(
            Path(path), mode="readonly", memmap=memmap,
            do_not_scale_image_data=do_not_scale,
        ) as hdus:
            yield hdus


def discover_fits_files(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        raise StackError(f"Input directory does not exist: {input_dir}")
    files = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".fits", ".fit", ".fts"}
    )
    if not files:
        raise StackError(f"No FITS files found in: {input_dir}")
    return files


_RAW_META_CACHE: dict = {}
_RAW_META_LOCK = threading.Lock()

_BITPIX_DTYPES = {
    8: np.dtype(">u1"),   # FITS BITPIX=8 is unsigned (the standard)
    16: np.dtype(">i2"),
    32: np.dtype(">i4"),
    64: np.dtype(">i8"),
    -32: np.dtype(">f4"),
    -64: np.dtype(">f8"),
}


def _raw_window_meta(path: Path):
    """Raw-read metadata for :func:`read_tile`'s fast path (card 82), or
    None when the file's header is outside the supported subset.

    Supported: NAXIS == 2, BSCALE == 1, no BLANK masking, plain integer
    or float BITPIX with the standard pseudo-unsigned BZERO.  Anything
    else returns None and read_tile keeps the astropy path — a
    correctness branch, not a failure.  Metadata is computed with ONE
    astropy open per (path, size, mtime) and cached; every window read
    afterwards is a raw seek+read + numpy conversion (GIL-free during
    the I/O — measured: the astropy ``.section`` machinery held the GIL
    enough that 31 producer workers barely overlapped).

    The conversion semantics are pinned elementwise against astropy in
    ``tests/test_fast_read_tile.py`` — the astropy path is the live
    oracle.
    """
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_size, st.st_mtime_ns)
    with _RAW_META_LOCK:
        if key in _RAW_META_CACHE:
            _IO_STATS["header_hits"] += 1
            return _RAW_META_CACHE[key]
        _IO_STATS["header_opens"] += 1
    meta = None
    try:
        with open_fits(path, memmap=False) as hdus:
            header = hdus[0].header
            bitpix = int(header["BITPIX"])
            bscale = float(header.get("BSCALE", 1.0))
            bzero = float(header.get("BZERO", 0.0))
            naxis = int(header.get("NAXIS", 0))
            pseudo = bitpix > 0 and bzero == float(2 ** (bitpix - 1))
            if (
                naxis == 2
                and "BLANK" not in header
                and bscale == 1.0
                and bitpix in _BITPIX_DTYPES
                and (bzero == 0.0 or pseudo)
            ):
                dtype = _BITPIX_DTYPES[bitpix]
                meta = {
                    "offset": int(hdus[0]._data_offset),
                    "width": int(header["NAXIS1"]),
                    "height": int(header["NAXIS2"]),
                    "itemsize": dtype.itemsize,
                    "dtype": dtype,
                    "bzero": bzero,
                }
    except Exception:
        meta = None
    with _RAW_META_LOCK:
        _RAW_META_CACHE[key] = meta
    return meta


#: Card 158 (user): how many times the engine really READS a FITS file --
#: the black box that hid "repeated source reads" under streamed=true.
#: One perf_counter pair per call (negligible against the FITS decode).
#:
#: CARD 159 CONTRACT: ``seconds`` is CUMULATIVE THREAD-TIME, not wall --
#: read_tile runs on the engine's worker pool, so summing per-call seconds
#: across threads double-counts wall overlap (this is why 80 calls x 16.6 MB
#: = 1.33 GB in 24.8 s looked like "only 53 MB/s" -- much of it is FITS
#: open/header-parse/endian-swap CPU work AND parallel overlap).
_IO_STATS = {"calls": 0, "seconds": 0.0, "bytes": 0,
             "header_opens": 0, "header_hits": 0}


def io_read_stats() -> dict:
    """Cumulative read_tile cost (card 158).  ``reset`` by assigning a copy."""
    return dict(_IO_STATS)


def io_read_stats_reset() -> None:
    _IO_STATS["calls"] = 0
    _IO_STATS["seconds"] = 0.0
    _IO_STATS["bytes"] = 0


def read_tile(
    path: Path,
    y_start: int,
    y_end: int,
    x_start: int = 0,
    x_end: int | None = None,
) -> np.ndarray:
    import time as _time

    _t0 = _time.perf_counter()
    try:
        out = _read_tile_inner(path, y_start, y_end, x_start, x_end)
        _IO_STATS["calls"] += 1
        _IO_STATS["seconds"] += _time.perf_counter() - _t0
        _IO_STATS["bytes"] += int(getattr(out, "nbytes", 0))
        return out
    except Exception:
        _IO_STATS["calls"] += 1
        _IO_STATS["seconds"] += _time.perf_counter() - _t0
        raise


def _read_tile_inner(
    path: Path,
    y_start: int,
    y_end: int,
    x_start: int = 0,
    x_end: int | None = None,
) -> np.ndarray:
    try:
        meta = _raw_window_meta(path)
        if meta is None:
            with open_fits(path, memmap=False) as hdus:
                x_slice = slice(x_start, x_end)
                return np.asarray(
                    hdus[0].section[y_start:y_end, x_slice],
                    dtype=np.float32,
                )
        x_stop = meta["width"] if x_end is None else x_end
        if not (0 <= y_start < y_end <= meta["height"]):
            raise IndexError(
                f"rows {y_start}:{y_end} outside 0:{meta['height']}")
        if not (0 <= x_start <= x_stop <= meta["width"]):
            raise IndexError(
                f"columns {x_start}:{x_stop} outside 0:{meta['width']}")
        rows = y_end - y_start
        width = meta["width"]
        item = meta["itemsize"]
        need = rows * width * item
        # Per-call open is REQUIRED: a cached handle would hold the file
        # against os.replace/astropy-overwrite on Windows (delete-share),
        # breaking the atomic-write contract (S32) — measured attempt and
        # refuted, card 94.
        with open(path, "rb") as stream:
            stream.seek(meta["offset"] + y_start * width * item)
            buf = stream.read(need)
        if len(buf) != need:
            raise OSError(f"short read: {len(buf)} of {need} bytes")
        raw = np.frombuffer(buf, dtype=meta["dtype"]).reshape(rows, width)
        raw = raw[:, x_start:x_stop]
        if meta["dtype"].kind == "f":
            return raw.astype(np.float32)
        return (raw.astype(np.float64) + meta["bzero"]).astype(np.float32)
    except (OSError, ValueError, IndexError) as exc:
        raise StackError(
            f"Could not read tile rows {y_start}:{y_end}, columns "
            f"{x_start}:{x_end} from {path}: {exc}"
        ) from exc


def read_rgb_tile(
    path: Path,
    y_start: int,
    y_end: int,
    x_start: int = 0,
    x_end: int | None = None,
) -> np.ndarray:
    """Read one channels-last ``(rows, cols, 3)`` tile from a 3-layer FITS.

    The primary HDU is channels-first ``(3, H, W)``; each channel is read
    through its own section so a 100 GB sequence never loads a full frame
    into host memory.
    """
    try:
        with open_fits(path, memmap=False) as hdus:
            hdu = hdus[0]
            shape = hdu.shape
            if shape is None or len(shape) != 3 or int(shape[0]) != 3:
                raise StackError(
                    f"{path} is not a 3-layer RGB primary HDU: {shape!r}."
                )
            x_slice = slice(x_start, x_end)
            return np.stack(
                [
                    np.asarray(
                        hdu.section[channel, y_start:y_end, x_slice],
                        dtype=np.float32,
                    )
                    for channel in range(3)
                ],
                axis=-1,
            )
    except (OSError, ValueError, IndexError) as exc:
        if isinstance(exc, StackError):
            raise
        raise StackError(
            f"Could not read RGB tile rows {y_start}:{y_end}, columns "
            f"{x_start}:{x_end} from {path}: {exc}"
        ) from exc


def read_rgb_channel(
    path: Path,
    channel: int,
    y_start: int,
    y_end: int,
    x_start: int = 0,
    x_end: int | None = None,
) -> np.ndarray:
    """Read one 2D channel from a 3-layer RGB FITS (registration/guard)."""
    if channel not in (0, 1, 2):
        raise StackError(f"RGB channel must be 0, 1 or 2, got {channel!r}.")
    try:
        with open_fits(path, memmap=False) as hdus:
            hdu = hdus[0]
            shape = hdu.shape
            if shape is None or len(shape) != 3 or int(shape[0]) != 3:
                raise StackError(
                    f"{path} is not a 3-layer RGB primary HDU: {shape!r}."
                )
            x_slice = slice(x_start, x_end)
            return np.asarray(
                hdu.section[channel, y_start:y_end, x_slice],
                dtype=np.float32,
            )
    except (OSError, ValueError, IndexError) as exc:
        if isinstance(exc, StackError):
            raise
        raise StackError(
            f"Could not read RGB channel {channel} rows {y_start}:{y_end}, "
            f"columns {x_start}:{x_end} from {path}: {exc}"
        ) from exc


def read_tile_strided(
    path: Path,
    *,
    step: int = 4,
    y_start: int = 0,
    y_end: int | None = None,
    x_start: int = 0,
    x_end: int | None = None,
    x_step: int | None = None,
) -> np.ndarray:
    """Read a strided sample of the primary HDU without materialising it.

    Same downsample as slicing the full array (``[::step, ::step]`` for 2-D,
    ``[:, ::step, ::step]`` for channels-first 3-D), but FITS section indexing
    only transfers the requested pixels.  Used by the global normalization
    stats, whose 1/4 sample is the reference contract.

    ``x_step=None`` decimates columns by ``step`` (the historical
    default); ``x_step=1`` keeps every column (row-only decimation) —
    the Bayer per-channel stats need both column parities of the
    decimated rows.
    """
    if step < 1:
        raise StackError(f"step must be >= 1, got {step}")
    try:
        with open_fits(path, memmap=True, do_not_scale=True) as hdus:
            hdu = hdus[0]
            shape = hdu.shape
            if not shape:
                raise StackError(f"{path} has no primary image data")
            y_slice = slice(y_start, y_end, step)
            x_slice = slice(
                x_start, x_end, step if x_step is None else x_step
            )
            # Read every step-th ROW at full width (sequential FITS IO), then
            # decimate columns in memory.  Per-pixel strided section access
            # was measured 3.35 s/frame on a 4K mosaic (FITS strides skip
            # row-by-row), far worse than the full read it replaced.
            if len(shape) == 3:
                raw = hdu.section[:, y_slice, :]
            else:
                raw = hdu.section[y_slice, :]
            values = np.asarray(raw)[..., x_slice]
            bscale = float(hdu.header.get("BSCALE", 1.0))
            bzero = float(hdu.header.get("BZERO", 0.0))
            if bscale != 1.0 or bzero != 0.0:
                values = values.astype(np.float64) * bscale + bzero
            return np.asarray(values, dtype=np.float32)
    except StackError:
        raise
    except (OSError, ValueError, IndexError) as exc:
        raise StackError(
            f"Could not read strided tile rows {y_start}:{y_end}, columns "
            f"{x_start}:{x_end}, step {step} from {path}: {exc}"
        ) from exc


def integer_saturation_limit(path: Path) -> float:
    try:
        with open_fits(path, memmap=True) as hdus:
            header = hdus[0].header
            bitpix = int(header["BITPIX"])
            bscale = float(header.get("BSCALE", 1.0))
            bzero = float(header.get("BZERO", 0.0))
    except (OSError, ValueError, KeyError) as exc:
        raise StackError(f"Could not read saturation metadata from {path}: {exc}") from exc
    if bitpix not in (8, 16):
        raise StackError(
            f"--reject-saturated supports only 8-bit and 16-bit integer FITS "
            f"frames; {path} has BITPIX={bitpix}."
        )
    if not math.isfinite(bscale) or bscale <= 0 or not math.isfinite(bzero):
        raise StackError(
            f"--reject-saturated requires finite BZERO and positive BSCALE in {path}."
        )
    raw_max = 2**bitpix - 1 if bitpix == 8 else 2 ** (bitpix - 1) - 1
    saturation_limit = bzero + bscale * raw_max
    if not math.isfinite(saturation_limit):
        raise StackError(f"Invalid integer saturation ceiling in {path}.")
    return saturation_limit


def detect_cfa_pattern(
    header: fits.Header,
    override: str | None = None,
    image_shape: tuple[int, ...] | None = None,
) -> str | None:
    """Detect Bayer CFA pattern from FITS header.

    An explicit ``override`` is intended for cameras/files whose headers do
    not preserve CFA metadata.  Without metadata or an override, return
    ``None`` rather than guessing from the camera name.
    """
    valid_patterns = {"RGGB", "GRBG", "BGGR", "GBRG"}
    if override is not None:
        pattern = str(override).strip().upper()
        if pattern not in valid_patterns:
            raise StackError(
                f"Invalid CFA override {override!r}; expected one of "
                f"{', '.join(sorted(valid_patterns))}."
            )
        return pattern

    # Check common keywords.  Offsets are applied below, even when BAYERPAT
    # is present; Siril treats them as coordinates into the declared tile.
    raw_bayer = header.get('BAYERPAT', header.get('COLORTYP', ''))
    bayerpat = '' if raw_bayer is None else str(raw_bayer).strip().upper()
    if bayerpat not in ('RGGB', 'GRBG', 'BGGR', 'GBRG'):
        bayerpat = ''

    # ZWO/Siril-compatible offset aliases.  If only offsets are supplied,
    # retain the historical RGGB default; otherwise do not guess a CFA.
    offset_keys = (
        ("XBAYROFF", "YBAYROFF"),
        ("BAYOFFX", "BAYOFFY"),
        ("BAYER_XOFFSET", "BAYER_YOFFSET"),
    )
    xbayroff = ybayroff = 0
    offsets_present = False
    for x_key, y_key in offset_keys:
        if x_key in header or y_key in header:
            xbayroff = int(header.get(x_key, 0)) % 2
            ybayroff = int(header.get(y_key, 0)) % 2
            offsets_present = True
            break
    if not bayerpat and offsets_present:
        bayerpat = "RGGB"
    if not bayerpat:
        return None

    pattern = _adjust_bayer_pattern_offset(bayerpat, xbayroff, ybayroff)
    row_order = str(header.get("ROWORDER", header.get("ROW_ORDER", ""))).strip().upper()
    if row_order in {"BOTTOM-UP", "BOTTOMUP", "FLIPY", "Y-FLIP"}:
        height = int(image_shape[-2]) if image_shape and len(image_shape) >= 2 else 0
        pattern = _adjust_bayer_pattern_offset(
            _flip_bayer_rows(pattern, odd_height=bool(height % 2)),
            0,
            0,
        )
    return pattern


def _adjust_bayer_pattern_offset(pattern: str, x_offset: int, y_offset: int) -> str:
    """Apply a sensor tile offset using Siril's row/column semantics."""
    x_map = {"RGGB": "GRBG", "GRBG": "RGGB", "BGGR": "GBRG", "GBRG": "BGGR"}
    y_map = {"RGGB": "GBRG", "GBRG": "RGGB", "BGGR": "GRBG", "GRBG": "BGGR"}
    if x_offset % 2:
        pattern = x_map[pattern]
    if y_offset % 2:
        pattern = y_map[pattern]
    return pattern


def _flip_bayer_rows(pattern: str, *, odd_height: bool) -> str:
    """Return the pattern seen after a bottom-up row-order conversion.

    Mirrors Siril's ``adjust_Bayer_pattern_orientation``: the row swap
    happens only for an even image height; an odd height cancels the swap.
    """
    rows = (pattern[:2], pattern[2:])
    if odd_height:
        return "".join(rows)
    return "".join((rows[1], rows[0]))


def inspect_inputs(
    paths: Sequence[Path],
    calibration_paths: Sequence[Path] = (),
    *,
    allow_rgb: bool = False,
) -> tuple[tuple[int, int], fits.Header]:
    expected_shape: tuple[int, int] | None = None
    first_header: fits.Header | None = None

    input_set = set(paths)
    for path in (*paths, *calibration_paths):
        try:
            with open_fits(path, memmap=True) as hdus:
                hdu = hdus[0]
                shape = hdu.shape
                if shape is None:
                    raise StackError(
                        f"{path} has no image data in its primary HDU."
                    )
                if len(shape) == 2:
                    current_shape = (int(shape[0]), int(shape[1]))
                elif allow_rgb and len(shape) == 3 and int(shape[0]) == 3:
                    # 3-layer RGB cube (channels-first, FITS NAXIS3=3).
                    current_shape = (int(shape[1]), int(shape[2]))
                else:
                    raise StackError(
                        f"{path} must contain a 2D image or a 3-layer RGB "
                        "cube in its primary HDU."
                    )
                if expected_shape is None:
                    expected_shape = current_shape
                    first_header = hdu.header.copy()
                elif current_shape != expected_shape:
                    kind = "Input frame" if path in input_set else "Calibration master"
                    raise StackError(
                        f"{kind} dimensions do not match: {path} is "
                        f"{current_shape}, expected {expected_shape}."
                    )
        except (OSError, ValueError) as exc:
            if isinstance(exc, StackError):
                raise
            raise StackError(f"Could not inspect FITS file {path}: {exc}") from exc

    if expected_shape is None or first_header is None:
        raise StackError("No FITS input frames were provided.")
    return expected_shape, first_header


def find_fits_files(directory: Path) -> list[Path]:
    """List FITS files in a directory (case-insensitive, de-duplicated).

    Unlike :func:`discover_fits_files` this never raises: it returns an
    empty list for missing directories or directories without FITS files.
    A single case-insensitive pass avoids the double-counting that happens
    on Windows when globbing ``*.fit`` and ``*.FIT`` separately.

    Excludes temporary files (fitsview_tmp*, .*) and astrostack_output folders.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower() in {".fits", ".fit", ".fts"}
            and not path.name.startswith(".")
            and not path.name.startswith("fitsview_tmp")
        ),
        key=lambda p: p.name.lower(),
    )
