"""Out-of-core construction of FITS calibration masters."""

from __future__ import annotations

from astrostack.fits_io import open_fits

import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from astropy.io import fits

from astrostack.atomic_memmap import AtomicMemmap
from astrostack.backends import BackendError, CpuBackend, CudaBackend, create_backend
from astrostack.errors import StackError
from astrostack.fits_io import (
    inspect_inputs,
    integer_saturation_limit,
    read_tile,
)


_CALIBRATION_TYPES = {"bias", "dark", "flat"}
_EXPOSURE_KEYS = ("EXPTIME", "EXPOSURE")


def _master_tile_shape(
    image_shape: tuple[int, int],
    frame_count: int,
    *,
    tile_mb: int,
    tile_rows: int | None,
    backend: CpuBackend | CudaBackend,
) -> tuple[int, int]:
    if tile_mb < 1:
        raise StackError("--tile-mb must be at least 1.")
    if tile_rows is not None and tile_rows < 1:
        raise StackError("--tile-rows must be at least 1.")

    budget = tile_mb * 1024 * 1024
    if isinstance(backend, CudaBackend):
        budget = min(budget, max(1, backend.available_memory() // 2))

    height, width = image_shape
    bytes_per_sample = 12
    pixels = budget // (frame_count * bytes_per_sample)
    if pixels < 1:
        raise StackError(
            "The frame count and tile memory budget leave less than one pixel "
            "for median combination; increase --tile-mb or use mean combination."
        )

    row_limit = min(height, tile_rows or height)
    tile_width = min(width, max(1, pixels))
    tile_height = min(row_limit, max(1, pixels // tile_width))
    return tile_height, tile_width


def _read_headers(
    paths: Sequence[Path],
    kind: str,
) -> tuple[list[fits.Header], tuple[int, int]]:
    shape, first_header = inspect_inputs(paths)
    headers = [first_header]
    for path in paths[1:]:
        try:
            with open_fits(path, memmap=True) as hdus:
                headers.append(hdus[0].header.copy())
        except (OSError, ValueError) as exc:
            raise StackError(f"Could not inspect FITS header {path}: {exc}") from exc

    consistent_keys = ["BAYERPAT", "BUNIT", "INSTRUME", "GAIN"]
    if kind == "flat":
        consistent_keys.append("FILTER")
    for key in consistent_keys:
        reference = first_header.get(key)
        for path, header in zip(paths[1:], headers[1:]):
            if header.get(key) != reference:
                raise StackError(
                    f"Calibration inputs have inconsistent {key} metadata: "
                    f"{path} has {header.get(key)!r}, expected {reference!r}."
                )
    for path, header in zip(paths, headers):
        existing_master_type = header.get("CALTYPE")
        if existing_master_type is not None:
            raise StackError(
                f"Calibration input {path} is already marked as a "
                f"{existing_master_type} master; combine raw calibration frames "
                "to avoid unequal weighting."
            )
    return headers, shape


def _validate_matching_exposures(
    headers: Sequence[fits.Header],
    paths: Sequence[Path],
    kind: str,
) -> None:
    exposures: list[float | None] = []
    for header in headers:
        value = next((header[key] for key in _EXPOSURE_KEYS if key in header), None)
        if value is None:
            exposures.append(None)
            continue
        try:
            exposure = float(value)
        except (TypeError, ValueError) as exc:
            raise StackError(
                f"{kind.capitalize()} exposure metadata is not numeric: {value!r}."
            ) from exc
        if not math.isfinite(exposure) or exposure <= 0:
            raise StackError(
                f"{kind.capitalize()} exposure must be finite and positive: {value!r}."
            )
        exposures.append(exposure)

    if any(exposure is not None for exposure in exposures):
        if any(exposure is None for exposure in exposures):
            raise StackError(
                f"{kind.capitalize()} frames must all provide EXPTIME or EXPOSURE metadata "
                "when any frame provides it."
            )
        reference = exposures[0]
        if reference is None:
            raise StackError(
                f"Could not determine the reference {kind} exposure."
            )
        for path, exposure in zip(paths[1:], exposures[1:]):
            if exposure is None:
                raise StackError(
                    f"{kind.capitalize()} exposure metadata is missing from {path}."
                )
            if not math.isclose(reference, exposure, rel_tol=1e-3, abs_tol=1e-6):
                raise StackError(
                    f"{kind.capitalize()} exposure mismatch in {path}: {exposure:g}s; "
                    f"expected approximately {reference:g}s."
                )


def create_master(
    input_paths: Sequence[Path],
    output_path: Path,
    *,
    kind: str,
    combine: str = "median",
    device: str = "cpu",
    tile_mb: int = 128,
    tile_rows: int | None = None,
    dark_bias_subtracted: bool = False,
    reject_saturated: bool = False,
    overwrite: bool = False,
) -> None:
    """Create a tiled mean/median calibration master from FITS frames."""
    if kind not in _CALIBRATION_TYPES:
        raise StackError(f"Unsupported calibration master type: {kind!r}.")
    if combine not in {"median", "mean"}:
        raise StackError("Calibration combination must be 'median' or 'mean'.")
    if dark_bias_subtracted and kind != "dark":
        raise StackError(
            "--dark-bias-subtracted is only valid when creating a dark master."
        )

    paths = [Path(path).resolve() for path in input_paths]
    if not paths:
        raise StackError("No calibration FITS frames were provided.")
    if len(set(paths)) != len(paths):
        raise StackError("The calibration input list contains duplicate file paths.")
    if any(not path.is_file() for path in paths):
        missing = next(path for path in paths if not path.is_file())
        raise StackError(f"Calibration FITS file does not exist: {missing}")

    output_path = Path(output_path).resolve()
    if output_path in paths:
        raise StackError("The master output must not overwrite an input frame.")
    if output_path.exists() and not overwrite:
        raise StackError(
            f"Output already exists: {output_path}. Use --overwrite to replace it."
        )
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StackError(f"Could not prepare output directory: {exc}") from exc

    headers, shape = _read_headers(paths, kind)
    if kind in {"dark", "flat"}:
        _validate_matching_exposures(headers, paths, kind)
    saturation_limits = (
        {path: integer_saturation_limit(path) for path in paths}
        if reject_saturated
        else {}
    )

    backend = create_backend(device)
    if combine == "median":
        tile_height, tile_width = _master_tile_shape(
            shape,
            len(paths),
            tile_mb=tile_mb,
            tile_rows=tile_rows,
            backend=backend,
        )
    else:
        budget = tile_mb * 1024 * 1024
        if tile_mb < 1:
            raise StackError("--tile-mb must be at least 1.")
        if tile_rows is not None and tile_rows < 1:
            raise StackError("--tile-rows must be at least 1.")
        if isinstance(backend, CudaBackend):
            budget = min(budget, max(1, backend.available_memory() // 2))
        tile_height = min(
            shape[0],
            tile_rows or shape[0],
            max(1, budget // (shape[1] * 64)),
        )
        tile_width = shape[1]

    scratch_bytes = (
        len(paths) * shape[0] * shape[1] * np.dtype(np.float32).itemsize
        if combine == "median"
        else 0
    )
    output_bytes = shape[0] * shape[1] * np.dtype(np.float32).itemsize
    required_bytes = scratch_bytes + 2 * output_bytes + 8 * 1024 * 1024
    try:
        free_bytes = shutil.disk_usage(output_path.parent).free
    except OSError as exc:
        raise StackError(f"Could not check output disk space: {exc}") from exc
    if free_bytes < required_bytes:
        raise StackError(
            f"Insufficient free space beside the output: need approximately "
            f"{required_bytes / (1024**3):.2f} GiB for scratch and staged output, "
            f"have {free_bytes / (1024**3):.2f} GiB."
        )

    for key in (
        "BSCALE",
        "BZERO",
        "BLANK",
        "CHECKSUM",
        "DATASUM",
        "CALTYPE",
        "CALMETH",
        "NCOMBINE",
        "CALDEV",
        "DBIASINC",
    ):
        headers[0].remove(key, ignore_missing=True, remove_all=True)
    header = headers[0]
    header["CALTYPE"] = (kind.upper(), "Calibration master type")
    header["CALMETH"] = (combine.upper(), "Frame combination method")
    header["NCOMBINE"] = (len(paths), "Number of calibration frames")
    header["CALDEV"] = (backend.name.upper(), "Combination backend")
    if kind == "dark":
        header["DBIASINC"] = (
            not dark_bias_subtracted,
            "Dark master includes bias signal",
        )
    if reject_saturated:
        header["SATREJ"] = (True, "Integer-ceiling samples excluded")
        header.add_history(
            "AstroStack: integer-ceiling samples were excluded during "
            "calibration master combination."
        )
    header.add_history(
        f"AstroStack: {kind.upper()} master generated from {len(paths)} FITS frames "
        f"using {combine.upper()} combination."
    )
    if combine == "median":
        header.add_history(
            "AstroStack: median master construction used disk-backed float32 "
            "scratch storage and bounded image tiles."
        )

    try:
        output_temp_handle = tempfile.NamedTemporaryFile(
            prefix=".astrostack-master-",
            suffix=".dat",
            dir=output_path.parent,
            delete=False,
        )
    except OSError as exc:
        raise StackError(f"Could not create temporary master output: {exc}") from exc
    output_temp_path = Path(output_temp_handle.name)
    output_temp_handle.close()
    scratch_path: Path | None = None
    staged_output: Path | None = None
    result_map: np.memmap | None = None
    source_map: np.memmap | None = None
    started = time.monotonic()

    try:
        with AtomicMemmap(
            output_temp_path,
            dtype=np.float32,
            shape=shape,
            mode="w+",
            order="C",
        ) as result_map:
            if combine == "median":
                scratch_handle = tempfile.NamedTemporaryFile(
                    prefix=".astrostack-master-input-",
                    suffix=".dat",
                    dir=output_path.parent,
                    delete=False,
                )
                scratch_path = Path(scratch_handle.name)
                scratch_handle.close()
                read_rows = max(
                    1,
                    min(
                        shape[0],
                        tile_rows or shape[0],
                        tile_mb * 1024 * 1024 // max(1, shape[1] * 8),
                    ),
                )
                with AtomicMemmap(
                    scratch_path,
                    dtype=np.float32,
                    shape=(len(paths), *shape),
                    mode="w+",
                    order="C",
                ) as source_map_w:
                    for frame_index, path in enumerate(paths):
                        for y_start in range(0, shape[0], read_rows):
                            y_end = min(shape[0], y_start + read_rows)
                            frame_tile = read_tile(
                                path,
                                y_start,
                                y_end,
                            )
                            if reject_saturated:
                                frame_tile[
                                    frame_tile >= saturation_limits[path]
                                ] = np.nan
                            source_map_w[frame_index, y_start:y_end, :] = frame_tile
                        print(
                            f"Staged calibration frame {frame_index + 1}/{len(paths)}",
                            flush=True,
                        )
                # w+ scratch flushed/closed loudly by context; reopen read-only.
                source_map_r = np.memmap(
                    scratch_path,
                    mode="r",
                    dtype=np.float32,
                    shape=(len(paths), *shape),
                    order="C",
                )
                try:
                    total_tiles = math.ceil(shape[0] / tile_height) * math.ceil(
                        shape[1] / tile_width
                    )
                    tile_index = 0
                    for y_start in range(0, shape[0], tile_height):
                        y_end = min(shape[0], y_start + tile_height)
                        for x_start in range(0, shape[1], tile_width):
                            x_end = min(shape[1], x_start + tile_width)
                            tile_stack = np.array(
                                source_map_r[:, y_start:y_end, x_start:x_end],
                                dtype=np.float32,
                                copy=True,
                            )
                            result_map[y_start:y_end, x_start:x_end] = backend.median(
                                tile_stack
                            )
                            tile_index += 1
                            if (
                                tile_index == 1
                                or tile_index == total_tiles
                                or tile_index % 100 == 0
                            ):
                                print(
                                    f"Combined master tile {tile_index}/{total_tiles}",
                                    flush=True,
                                )
                finally:
                    source_map_r._mmap.close()
                    del source_map_r
            else:
                total_tiles = math.ceil(shape[0] / tile_height)
                for tile_index, y_start in enumerate(
                    range(0, shape[0], tile_height),
                    start=1,
                ):
                    y_end = min(shape[0], y_start + tile_height)
                    accumulator = backend.create_accumulator(
                        (y_end - y_start, shape[1])
                    )
                    try:
                        for path in paths:
                            frame_tile = read_tile(path, y_start, y_end)
                            if reject_saturated:
                                frame_tile[
                                    frame_tile >= saturation_limits[path]
                                ] = np.nan
                            backend.add_frame(
                                accumulator,
                                frame_tile,
                            )
                        result_map[y_start:y_end, :] = backend.finish(accumulator)
                    finally:
                        backend.release(accumulator)
                    print(
                        f"Combined master tile {tile_index}/{total_tiles}",
                        flush=True,
                    )

        # result_map w+ flushed/closed loudly by context; read back for FITS.
        staged_handle = tempfile.NamedTemporaryFile(
            prefix=".astrostack-master-output-",
            suffix=".fits",
            dir=output_path.parent,
            delete=False,
        )
        staged_output = Path(staged_handle.name)
        staged_handle.close()
        output_data = np.memmap(
            output_temp_path,
            mode="r",
            dtype=np.float32,
            shape=shape,
            order="C",
        )
        output_hdu = fits.PrimaryHDU(data=output_data, header=header)
        output_hdu.header.add_history(
            f"AstroStack elapsed time: {time.monotonic() - started:.2f} seconds."
        )
        try:
            output_hdu.writeto(staged_output, overwrite=True, checksum=True)
        except (OSError, ValueError) as exc:
            raise StackError(f"Could not write calibration master: {exc}") from exc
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
            raise StackError(
                f"Could not finalize master output {output_path}: {exc}"
            ) from exc
        staged_output = None
    except MemoryError as exc:
        raise BackendError(
            "Calibration master exceeded available memory; reduce --tile-mb "
            "or --tile-rows."
        ) from exc
    except OSError as exc:
        raise StackError(f"Calibration master disk I/O failed: {exc}") from exc
    finally:
        for temporary_path in (output_temp_path, scratch_path, staged_output):
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass
