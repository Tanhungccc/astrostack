"""Shared FITS discovery, validation, and tiled reads."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from astropy.io import fits

from astrostack.errors import StackError

logger = logging.getLogger(__name__)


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


def read_tile(
    path: Path,
    y_start: int,
    y_end: int,
    x_start: int = 0,
    x_end: int | None = None,
) -> np.ndarray:
    try:
        with fits.open(path, mode="readonly", memmap=False) as hdus:
            x_slice = slice(x_start, x_end)
            return np.asarray(
                hdus[0].section[y_start:y_end, x_slice],
                dtype=np.float32,
            )
    except (OSError, ValueError, IndexError) as exc:
        raise StackError(
            f"Could not read tile rows {y_start}:{y_end}, columns "
            f"{x_start}:{x_end} from {path}: {exc}"
        ) from exc


def integer_saturation_limit(path: Path) -> float:
    try:
        with fits.open(path, mode="readonly", memmap=True) as hdus:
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

    # Check common keywords
    raw_bayer = header.get('BAYERPAT', header.get('COLORTYP', ''))
    bayerpat = '' if raw_bayer is None else str(raw_bayer).strip().upper()
    if bayerpat in ('RGGB', 'GRBG', 'BGGR', 'GBRG'):
        return bayerpat

    # ZWO ASI cameras often use ROWORDER/COLORDER. Only treat these
    # keywords when they are actually present in the header, otherwise a
    # plain monochrome/RGB frame would be misclassified as a Bayer mosaic.
    if 'XBAYROFF' in header or 'YBAYROFF' in header:
        xbayroff = int(header.get('XBAYROFF', 0))
        ybayroff = int(header.get('YBAYROFF', 0))
        if (xbayroff, ybayroff) == (0, 0):
            return 'RGGB'
        elif (xbayroff, ybayroff) == (1, 0):
            return 'GRBG'
        elif (xbayroff, ybayroff) == (0, 1):
            return 'BGGR'
        elif (xbayroff, ybayroff) == (1, 1):
            return 'GBRG'

    return None


def inspect_inputs(
    paths: Sequence[Path],
    calibration_paths: Sequence[Path] = (),
) -> tuple[tuple[int, int], fits.Header]:
    expected_shape: tuple[int, int] | None = None
    first_header: fits.Header | None = None

    input_set = set(paths)
    for path in (*paths, *calibration_paths):
        try:
            with fits.open(path, mode="readonly", memmap=True) as hdus:
                hdu = hdus[0]
                shape = hdu.shape
                if shape is None or len(shape) != 2:
                    raise StackError(
                        f"{path} must contain a 2D image in its primary HDU."
                    )
                current_shape = (int(shape[0]), int(shape[1]))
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
