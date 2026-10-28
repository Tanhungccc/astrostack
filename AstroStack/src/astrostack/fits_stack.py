"""Out-of-core FITS mean stacking."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from astropy.io import fits

from astrostack.backends import CpuBackend, CudaBackend, create_backend
from astrostack.cfa import (
    RegistrationEstimate,
    convert_pattern_to_grbg,
    debayer_grbg_bilinear,
    estimate_similarity,
    estimate_translation,
    grbg_green_superpixels,
)
from astrostack.errors import StackError
from astrostack.fits_io import (
    detect_cfa_pattern,
    inspect_inputs,
    integer_saturation_limit,
    read_tile as _read_tile,
)
from astrostack.pipeline import (
    TileOperation,
    TilePipeline,
    TileRegion,
    TileStacker,
)
from astrostack.color_calib import color_calibrate


def _read_image(path: Path, shape: tuple[int, int]) -> np.ndarray:
    return _read_tile(path, 0, shape[0])


def _bayer_pattern(path: Path, override: str | None = None) -> str | None:
    try:
        with fits.open(path, mode="readonly", memmap=True) as hdus:
            return detect_cfa_pattern(hdus[0].header, override=override)
    except (OSError, ValueError) as exc:
        raise StackError(f"Could not inspect Bayer metadata in {path}: {exc}") from exc


def _calibration_metadata(path: Path) -> tuple[str | None, bool | None, float | None]:
    try:
        with fits.open(path, mode="readonly", memmap=True) as hdus:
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


def _estimate_registrations(
    paths: Sequence[Path],
    shape: tuple[int, int],
    *,
    model: str,
    saturation_limits: dict[Path, float],
    cfa_patterns: dict[Path, str],
) -> list[RegistrationEstimate]:
    def read_green(path: Path) -> np.ndarray:
        mosaic = _read_image(path, shape)
        mosaic = convert_pattern_to_grbg(mosaic, cfa_patterns[path])
        if path in saturation_limits:
            valid = np.isfinite(mosaic) & (mosaic < saturation_limits[path])
            return grbg_green_superpixels(mosaic, valid)
        return grbg_green_superpixels(mosaic)

    reference = read_green(paths[0])
    estimates = [
        RegistrationEstimate(
            source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            response=1.0,
            method="IDENTITY",
            dx=0.0,
            dy=0.0,
        )
    ]
    for path in paths[1:]:
        moving = read_green(path)
        if model == "similarity":
            estimate = estimate_similarity(
                reference,
                moving,
                reference_valid=np.isfinite(reference),
                moving_valid=np.isfinite(moving),
            )
        else:
            estimate = estimate_translation(reference, moving)
        estimates.append(estimate)
        print(
            f"Registration {path.name} ({estimate.method}): "
            f"dx={estimate.dx:.3f}, dy={estimate.dy:.3f}, "
            f"quality={estimate.response:.3f}",
            flush=True,
        )
    return estimates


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
) -> np.ndarray:
    height, width = image_shape
    output_region = TileRegion(image_shape, y_start, y_end, x_start, x_end)
    if register_grbg:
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
        min_source_x = float(np.min(source_corners[:, 0]))
        max_source_x = float(np.max(source_corners[:, 0]))
        min_source_y = float(np.min(source_corners[:, 1]))
        max_source_y = float(np.max(source_corners[:, 1]))
        source_x_start = max(0, math.floor(min_source_x) - 2)
        source_x_start -= source_x_start % 2
        source_x_end = min(width, math.ceil(max_source_x) + 3)
        if source_x_end < width and source_x_end % 2:
            source_x_end += 1
        source_y_start = max(0, math.floor(min_source_y) - 2)
        source_y_start -= source_y_start % 2
        source_y_end = min(height, math.ceil(max_source_y) + 3)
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
        if reject_saturated and saturation_limit is not None
        else None
    )
    if saturation_mask is not None and saturation_counts is not None:
        saturation_counts[path] += int(np.count_nonzero(saturation_mask))
    source_region = TileRegion(
        image_shape,
        source_y_start,
        source_y_end,
        source_x_start,
        source_x_end,
    )
    operations = [
        TileOperation(
            "calibration",
            lambda tile, _region: backend.calibrate_frame(
                tile,
                bias=bias_tile,
                dark=dark_tile,
                dark_bias_subtracted=dark_bias_subtracted,
                flat=flat_tile,
                flat_mean=flat_mean,
            ),
        )
    ]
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

    if register_grbg:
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
            if reject_saturated:
                aligned = np.empty(output_region.shape + (3,), dtype=np.float32)
                for channel in range(3):
                    channel_values = rgb_source[:, :, channel]
                    channel_valid = np.isfinite(channel_values).astype(np.float32)
                    numerator = cv2.remap(
                        np.where(np.isfinite(channel_values), channel_values, 0.0),
                        map_x,
                        map_y,
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    )
                    weights = cv2.remap(
                        channel_valid,
                        map_x,
                        map_y,
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    )
                    np.divide(
                        numerator,
                        weights,
                        out=aligned[:, :, channel],
                        where=weights > 0,
                    )
                    aligned[:, :, channel][weights <= 0] = np.nan
            else:
                aligned = cv2.remap(
                    rgb_source,
                    map_x,
                    map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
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
        output_region.shape + (3,) if register_grbg else output_region.shape
    )
    return TilePipeline(operations).run(
        frame_tile,
        source_region,
        expected_shape=expected_shape,
    )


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

    bytes_per_pixel = 64 * channels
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
    bytes_per_sample = 96 if isinstance(backend, CudaBackend) else 64
    pixels = budget // max(1, frame_count * bytes_per_sample * channels)
    if pixels < 1:
        raise StackError(
            "The frame count and tile budget cannot hold one pixel of "
            "Winsorized sigma working data. Increase --tile-mb or use another "
            "combination method."
        )

    row_limit = min(height, requested_rows or height)
    tile_width = min(width, max(1, pixels))
    tile_height = min(row_limit, max(1, pixels // tile_width))
    return tile_height, tile_width


def _checkpoint_paths(output_path: Path) -> tuple[Path, Path, Path]:
    token = hashlib.sha256(str(output_path).encode("utf-8")).hexdigest()[:20]
    work_path = output_path.parent / f".astrostack-{token}.work.dat"
    state_path = output_path.parent / f".astrostack-{token}.checkpoint.json"
    staged_path = output_path.parent / f".astrostack-{token}.staged.fits"
    return work_path, state_path, staged_path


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
    registration_model: str,
    combine: str,
    sigma_low: float,
    sigma_high: float,
    sigma_iterations: int,
    reject_saturated: bool,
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
        "combine": combine,
        "sigma_low": sigma_low,
        "sigma_high": sigma_high,
        "sigma_iterations": sigma_iterations,
        "reject_saturated": reject_saturated,
    }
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


def stack_fits(
    input_paths: Sequence[Path],
    output_path: Path,
    *,
    device: str = "cpu",
    tile_mb: int = 128,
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
    sigma_high: float = 3.0,
    sigma_iterations: int = 3,
    reject_saturated: bool = False,
    overwrite: bool = False,
    resume: bool = False,
) -> None:
    """Calibrate and combine FITS frames with optional Bayer registration."""
    paths = [Path(path).resolve() for path in input_paths]
    masters = {
        "bias": None if bias_path is None else Path(bias_path).resolve(),
        "dark": None if dark_path is None else Path(dark_path).resolve(),
        "flat": None if flat_path is None else Path(flat_path).resolve(),
    }
    calibration_paths = [path for path in masters.values() if path is not None]
    if not paths:
        raise StackError("No input FITS frames were provided.")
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
    if registration_model not in {"translation", "similarity"}:
        raise StackError(
            "Registration model must be 'translation' or 'similarity'."
        )
    if registration_model != "translation" and not register_grbg:
        raise StackError("--registration-model requires --register.")
    if combine not in {"mean", "sigma-clip", "winsorized-sigma"}:
        raise StackError(
            "Stack combination must be 'mean', 'sigma-clip', or "
            "'winsorized-sigma'."
        )
    if combine in {"sigma-clip", "winsorized-sigma"}:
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
    elif any(pattern is not None for pattern in patterns):
        raise StackError(
            "Bayer-mosaic light frames cannot be stacked as monochrome. "
            "Use --register for supported GRBG input."
        )

    output_path = Path(output_path).resolve()
    if output_path in paths or output_path in calibration_paths:
        raise StackError("The output path must not overwrite an input or calibration file.")
    if output_path.exists() and not overwrite:
        raise StackError(
            f"Output already exists: {output_path}. Use --overwrite to replace it."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    shape, header = inspect_inputs(paths, calibration_paths)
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
                raise StackError(
                    f"Dark exposure mismatch for {path}: light is "
                    f"{light_exposure:g}s, dark master is {dark_exposure:g}s. "
                    "Exposure scaling is not implemented."
                )
    backend = create_backend(device)
    if register_grbg and (shape[0] % 2 or shape[1] % 2):
        raise StackError("GRBG registration requires even image width and height.")
    rows_per_tile, columns_per_tile = _stack_tile_shape(
        shape,
        tile_rows,
        tile_mb,
        backend,
        channels=3 if register_grbg else 1,
        frame_count=len(paths),
        robust=combine == "winsorized-sigma",
    )
    registrations = (
        _estimate_registrations(
            paths,
            shape,
            model=registration_model,
            saturation_limits=saturation_limits if reject_saturated else {},
            cfa_patterns={
                path: pattern for path, pattern in zip(paths, patterns)
                if pattern is not None
            },
        )
        if register_grbg
        else [
            RegistrationEstimate(
                source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                response=1.0,
                method="IDENTITY",
                dx=0.0,
                dy=0.0,
            )
            for _ in paths
        ]
    )
    output_shape = (3, *shape) if register_grbg else shape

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
    method_names = {
        "mean": "MEAN",
        "sigma-clip": "SIGMA-CLIP",
        "winsorized-sigma": "WINSOR",
    }
    header["STACKMTH"] = (method_names[combine], "Stack combination method")
    header["STACKDEV"] = (backend.name.upper(), "Processing backend")
    header["BIASCOR"] = (masters["bias"] is not None, "Bias master applied")
    header["DARKCOR"] = (masters["dark"] is not None, "Dark master applied")
    header["FLATCOR"] = (masters["flat"] is not None, "Flat master applied")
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
    if reject_saturated:
        header["SATREJ"] = (True, "Integer-ceiling samples excluded")
        header.add_history(
            "AstroStack: integer-ceiling samples were excluded before "
            "calibration and CFA interpolation."
        )
    if register_grbg:
        header.remove("BAYERPAT", ignore_missing=True, remove_all=True)
        header["COLORORD"] = ("RGB", "Debayered channel order")
        header["REGMETH"] = (
            "ECC" if registration_model == "similarity" else "PHASE",
            "Registration estimation method",
        )
        header["REGMODEL"] = (
            registration_model.upper(),
            "Registration transform model",
        )
        header["REGMAP"] = (
            "OUTPUT-TO-SOURCE",
            "Pixel-coordinate mapping recorded in HISTORY",
        )
        header["DEBAYER"] = ("BILINEAR", "Bayer bilinear interpolation")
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
    total_tiles = math.ceil(shape[0] / rows_per_tile) * math.ceil(
        shape[1] / columns_per_tile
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
        registration_model=registration_model,
        combine=combine,
        sigma_low=sigma_low,
        sigma_high=sigma_high,
        sigma_iterations=sigma_iterations,
        reject_saturated=reject_saturated,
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

    try:
        if resume:
            completed_tiles, saturation_pixels = _load_checkpoint(
                state_path,
                work_path,
                config_hash=config_hash,
                work_size=work_size,
                total_tiles=total_tiles,
            )
            result_map = np.memmap(
                work_path, mode="r+", dtype=np.float32, shape=output_shape, order="C"
            )
            print(
                f"Resuming from tile {completed_tiles + 1}/{total_tiles}.",
                flush=True,
            )
        else:
            sidecars = (work_path, state_path, checkpoint_temp_path, staged_path)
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
            result_map = np.memmap(
                work_path, mode="w+", dtype=np.float32, shape=output_shape, order="C"
            )
            _write_checkpoint(
                state_path,
                config_hash=config_hash,
                completed_tiles=completed_tiles,
                saturation_pixels=saturation_pixels,
            )

        tile_stacker = TileStacker(
            backend=backend,
            method=combine,
            sigma_low=sigma_low,
            sigma_high=sigma_high,
            sigma_iterations=sigma_iterations,
        )
        tile_bounds = (
            (
                y_start,
                min(shape[0], y_start + rows_per_tile),
                x_start,
                min(shape[1], x_start + columns_per_tile),
            )
            for y_start in range(0, shape[0], rows_per_tile)
            for x_start in range(0, shape[1], columns_per_tile)
        )
        for tile_index, (y_start, y_end, x_start, x_end) in enumerate(
            tile_bounds,
            start=1,
        ):
            if tile_index <= completed_tiles:
                continue
            tile_shape = (
                (y_end - y_start, x_end - x_start, 3)
                if register_grbg
                else (y_end - y_start, x_end - x_start)
            )

            stack_pass = 0
            tile_saturation_counts = {path: 0 for path in paths}

            def aligned_frame_tiles() -> Iterable[np.ndarray]:
                nonlocal stack_pass
                count_saturations = stack_pass == 0
                stack_pass += 1
                for path, estimate, pattern in zip(paths, registrations, patterns):
                    yield _prepare_aligned_tile(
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
                            tile_saturation_counts if count_saturations else None
                        ),
                        register_grbg=register_grbg,
                        cfa_pattern=pattern,
                    )

            stacked_tile = tile_stacker.run(
                aligned_frame_tiles,
                shape=tile_shape,
                frame_count=len(paths),
            )
            if register_grbg:
                result_map[:, y_start:y_end, x_start:x_end] = np.moveaxis(
                    stacked_tile, -1, 0
                )
            else:
                result_map[y_start:y_end, x_start:x_end] = stacked_tile
            result_map.flush()
            saturation_pixels.append(sum(tile_saturation_counts.values()))
            _write_checkpoint(
                state_path,
                config_hash=config_hash,
                completed_tiles=tile_index,
                saturation_pixels=saturation_pixels,
            )
            completed_tiles = tile_index
            print(f"Processed tile {tile_index}/{total_tiles}", flush=True)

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

        staged_output = staged_path
        try:
            staged_output.unlink()
        except FileNotFoundError:
            pass
        output_data = np.memmap(
            work_path, mode="r", dtype=np.float32, shape=output_shape, order="C"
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
    finally:
        if result_map is not None:
            result_map.flush()
            result_map._mmap.close()
            del result_map
        for temporary_path in (staged_path,):
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
        if checkpoint_completed:
            for temporary_path in (
                work_path,
                state_path,
                checkpoint_temp_path,
            ):
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass
        elif not state_path.exists():
            try:
                work_path.unlink()
            except FileNotFoundError:
                pass
