"""Conservative, non-generative background and noise post-processing."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from astrostack.errors import StackError


def _channel_section(
    hdu: fits.PrimaryHDU,
    channel: int,
    y_start: int,
    y_end: int,
    x_start: int,
    x_end: int,
) -> np.ndarray:
    return np.asarray(
        hdu.section[channel, y_start:y_end, x_start:x_end],
        dtype=np.float32,
    )


def _robust_noise_sigma(patches: list[np.ndarray]) -> float:
    values = np.concatenate([patch.ravel() for patch in patches])
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise StackError(
            "Too few finite background samples to estimate image noise."
        )
    center = float(np.median(values))
    sigma = float(np.median(np.abs(values - center)) / 0.6744897501960817)
    if not math.isfinite(sigma):
        raise StackError("Could not estimate finite background noise.")
    return sigma


def _fit_background_surface(
    hdu: fits.PrimaryHDU,
    channel: int,
    image_shape: tuple[int, int],
) -> tuple[np.ndarray, float]:
    height, width = image_shape
    patch_size = min(64, height, width)
    row_count = max(2, min(7, height // patch_size))
    column_count = max(2, min(7, width // patch_size))
    y_starts = np.unique(
        np.linspace(0, height - patch_size, row_count).astype(np.int64)
    )
    x_starts = np.unique(
        np.linspace(0, width - patch_size, column_count).astype(np.int64)
    )
    coordinates: list[tuple[float, float]] = []
    medians: list[float] = []
    noise_patches: list[np.ndarray] = []

    for y_start in y_starts:
        for x_start in x_starts:
            patch = _channel_section(
                hdu,
                channel,
                int(y_start),
                int(y_start + patch_size),
                int(x_start),
                int(x_start + patch_size),
            )
            finite = patch[np.isfinite(patch)]
            if finite.size < patch_size * patch_size // 2:
                continue
            blur = cv2.GaussianBlur(
                np.nan_to_num(patch, nan=float(np.median(finite))),
                (0, 0),
                sigmaX=1.0,
            )
            noise_patches.append((patch - blur)[np.isfinite(patch)])
            coordinates.append(
                (
                    (float(x_start) + patch_size / 2) / max(width - 1, 1) * 2 - 1,
                    (float(y_start) + patch_size / 2) / max(height - 1, 1) * 2 - 1,
                )
            )
            medians.append(float(np.median(finite)))

    if len(medians) < 3:
        raise StackError(
            f"Channel {channel} has too few valid regions to fit a background surface."
        )

    points = np.asarray(coordinates, dtype=np.float64)
    observed = np.asarray(medians, dtype=np.float64)
    x, y = points.T
    plane_design = np.column_stack((np.ones(points.shape[0]), x, y))
    quadratic_design = np.column_stack(
        (np.ones(points.shape[0]), x, y, x * x, x * y, y * y)
    )
    design = (
        quadratic_design
        if len(medians) >= quadratic_design.shape[1]
        and np.linalg.matrix_rank(quadratic_design)
        == quadratic_design.shape[1]
        else plane_design
    )
    keep = np.ones(observed.shape, dtype=bool)
    coefficients = np.zeros(3, dtype=np.float64)
    for _ in range(8):
        if np.count_nonzero(keep) < 3:
            break
        coefficients, *_ = np.linalg.lstsq(
            design[keep],
            observed[keep],
            rcond=None,
        )
        residual = observed - design @ coefficients
        residual_center = float(np.median(residual[keep]))
        residual_sigma = float(
            np.median(np.abs(residual[keep] - residual_center))
            / 0.6744897501960817
        )
        if residual_sigma <= np.finfo(np.float64).eps:
            break
        updated_keep = np.abs(residual - residual_center) <= 2.5 * residual_sigma
        if np.array_equal(updated_keep, keep):
            break
        keep = updated_keep

    noise_sigma = _robust_noise_sigma(noise_patches)
    return coefficients, noise_sigma


def process_background_and_noise(
    input_path: Path,
    output_path: Path,
    *,
    tile_mb: int = 128,
    overwrite: bool = False,
) -> None:
    """Subtract a robust low-order background surface and gently shrink noise."""
    source = Path(input_path).resolve()
    output = Path(output_path).resolve()
    if not source.is_file():
        raise StackError(f"Input FITS file does not exist: {source}")
    if source == output:
        raise StackError("Post-processing output must not overwrite the input FITS.")
    if tile_mb < 1:
        raise StackError("--tile-mb must be at least 1.")
    if output.exists() and not overwrite:
        raise StackError(
            f"Output already exists: {output}. Use --overwrite to replace it."
        )

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with fits.open(source, mode="readonly", memmap=True) as hdus:
            hdu = hdus[0]
            shape = hdu.shape
            if shape is None or len(shape) != 3 or shape[0] != 3:
                raise StackError(
                    "Background/noise processing currently requires RGB FITS "
                    "with shape (3, height, width)."
                )
            _, height, width = shape
            coefficients: list[np.ndarray] = []
            noise_sigmas: list[float] = []
            for channel in range(3):
                channel_coefficients, noise_sigma = _fit_background_surface(
                    hdu,
                    channel,
                    (height, width),
                )
                coefficients.append(channel_coefficients)
                noise_sigmas.append(noise_sigma)

            rows_per_tile = max(
                1,
                min(height, tile_mb * 1024 * 1024 // max(width * 32, 1)),
            )
            work_handle = tempfile.NamedTemporaryFile(
                prefix=".astrostack-postprocess-",
                suffix=".dat",
                dir=output.parent,
                delete=False,
            )
            work_path = Path(work_handle.name)
            work_handle.close()
            staged_handle = tempfile.NamedTemporaryFile(
                prefix=".astrostack-postprocess-",
                suffix=".fits",
                dir=output.parent,
                delete=False,
            )
            staged_path = Path(staged_handle.name)
            staged_handle.close()
            output_map: np.memmap | None = None
            try:
                output_map = np.memmap(
                    work_path,
                    mode="w+",
                    dtype=np.float32,
                    shape=shape,
                    order="C",
                )
                for channel in range(3):
                    coefficient = coefficients[channel]
                    noise_sigma = noise_sigmas[channel]
                    for y_start in range(0, height, rows_per_tile):
                        y_end = min(height, y_start + rows_per_tile)
                        read_start = max(0, y_start - 3)
                        read_end = min(height, y_end + 3)
                        image = _channel_section(
                            hdu,
                            channel,
                            read_start,
                            read_end,
                            0,
                            width,
                        )
                        y_coordinates = (
                            np.arange(read_start, read_end, dtype=np.float32)
                            / max(height - 1, 1)
                            * 2
                            - 1
                        )
                        x_coordinates = (
                            np.arange(width, dtype=np.float32)
                            / max(width - 1, 1)
                            * 2
                            - 1
                        )
                        surface = (
                            coefficient[1] * x_coordinates[None, :]
                            + coefficient[2] * y_coordinates[:, None]
                        )
                        if coefficient.size == 6:
                            surface += (
                                coefficient[3] * x_coordinates[None, :] ** 2
                                + coefficient[4]
                                * x_coordinates[None, :]
                                * y_coordinates[:, None]
                                + coefficient[5] * y_coordinates[:, None] ** 2
                            )
                        corrected = image - surface
                        finite = np.isfinite(corrected)
                        valid_weights = cv2.GaussianBlur(
                            finite.astype(np.float32),
                            (0, 0),
                            sigmaX=1.0,
                        )
                        smoothed_values = cv2.GaussianBlur(
                            np.where(finite, corrected, 0.0).astype(np.float32),
                            (0, 0),
                            sigmaX=1.0,
                        )
                        smooth = np.zeros_like(corrected)
                        np.divide(
                            smoothed_values,
                            valid_weights,
                            out=smooth,
                            where=valid_weights > 0,
                        )
                        detail = corrected - smooth
                        star_seed = (
                            finite
                            & (np.abs(detail) >= max(4.0 * noise_sigma, 1e-12))
                        ).astype(np.uint8)
                        star_mask = cv2.dilate(
                            star_seed,
                            np.ones((7, 7), dtype=np.uint8),
                        ).astype(bool)
                        shrunk_detail = np.sign(detail) * np.maximum(
                            np.abs(detail) - 0.5 * noise_sigma,
                            0.0,
                        )
                        processed = smooth + shrunk_detail
                        processed[star_mask] = corrected[star_mask]
                        core_start = y_start - read_start
                        core_end = core_start + (y_end - y_start)
                        output_map[channel, y_start:y_end, :] = np.where(
                            finite[core_start:core_end],
                            processed[core_start:core_end],
                            np.nan,
                        )
                    output_map.flush()

                header = hdu.header.copy()
                for key in ("BSCALE", "BZERO", "BLANK", "CHECKSUM", "DATASUM"):
                    header.remove(key, ignore_missing=True, remove_all=True)
                model_names = {
                    "QUAD" if coefficient.size == 6 else "PLANE"
                    for coefficient in coefficients
                }
                model_name = model_names.pop() if len(model_names) == 1 else "ADAPT"
                header["BGPROC"] = (
                    model_name,
                    "Robust low-order background removed",
                )
                header["NOISEMTH"] = ("SOFTSHRK", "Background detail shrinkage")
                for channel, (coefficient, noise_sigma) in enumerate(
                    zip(coefficients, noise_sigmas),
                    start=1,
                ):
                    header[f"BGX{channel}"] = (
                        float(coefficient[1]),
                        f"Channel {channel} x-gradient",
                    )
                    header[f"BGY{channel}"] = (
                        float(coefficient[2]),
                        f"Channel {channel} y-gradient",
                    )
                    for key, index, label in (
                        ("BGXX", 3, "x curvature"),
                        ("BGXY", 4, "xy curvature"),
                        ("BGYY", 5, "y curvature"),
                    ):
                        header[f"{key}{channel}"] = (
                            float(coefficient[index])
                            if coefficient.size == 6
                            else 0.0,
                            f"Channel {channel} {label}",
                        )
                    header[f"NOISE{channel}"] = (
                        noise_sigma,
                        f"Channel {channel} robust noise sigma",
                    )
                header.add_history(
                    "AstroStack subtracted a robust fitted linear or quadratic "
                    "background surface while preserving the channel center level."
                )
                header.add_history(
                    "AstroStack softly shrank low-amplitude high-frequency "
                    "detail outside detected star masks; no generative model "
                    "was used."
                )
                output_hdu = fits.PrimaryHDU(data=output_map, header=header)
                output_hdu.writeto(staged_path, overwrite=True, checksum=True)
                del output_hdu
                output_map._mmap.close()
                output_map = None
                if output.exists() and overwrite:
                    os.replace(staged_path, output)
                else:
                    os.link(staged_path, output)
                    staged_path.unlink()
            finally:
                if output_map is not None:
                    output_map._mmap.close()
                for temporary_path in (work_path, staged_path):
                    try:
                        temporary_path.unlink()
                    except FileNotFoundError:
                        pass
    except StackError:
        raise
    except (OSError, ValueError, cv2.error) as exc:
        raise StackError(
            f"Could not post-process background/noise in {source}: {exc}"
        ) from exc
