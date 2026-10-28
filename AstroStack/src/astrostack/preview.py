"""Display-only FITS rendering with bounded, downsampled image reads."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.visualization import ZScaleInterval

from astrostack.errors import StackError


def create_preview(
    input_path: Path,
    output_path: Path,
    *,
    max_size: int = 1600,
    stretch: str = "linear",
    asinh_q: float = 8.0,
    overwrite: bool = False,
) -> None:
    source = Path(input_path).resolve()
    output = Path(output_path).resolve()
    if not source.is_file():
        raise StackError(f"Input FITS file does not exist: {source}")
    if source == output:
        raise StackError("The preview output must not overwrite the input FITS.")
    if output.suffix.lower() != ".png":
        raise StackError("Preview output must use the .png extension.")
    if output.exists() and not overwrite:
        raise StackError(
            f"Preview already exists: {output}. Use --overwrite to replace it."
        )
    if max_size < 64:
        raise StackError("--max-size must be at least 64 pixels.")
    if stretch not in {"linear", "asinh"}:
        raise StackError("Preview stretch must be 'linear' or 'asinh'.")
    if not math.isfinite(asinh_q) or asinh_q <= 0:
        raise StackError("--asinh-q must be finite and positive.")

    try:
        with fits.open(source, mode="readonly", memmap=False) as hdus:
            hdu = None
            for candidate in hdus:
                if getattr(candidate, "data", None) is not None:
                    hdu = candidate
                    break
            if hdu is None:
                raise StackError(f"FITS file has no image data: {source}")
            raw_data = np.asarray(hdu.data)
            from astrostack.fits_io import detect_cfa_pattern
            from astrostack.cfa import debayer_any_pattern
            pattern = detect_cfa_pattern(hdu.header)
            if pattern is not None and raw_data.ndim == 2:
                raw_data = debayer_any_pattern(raw_data.astype(np.float32), pattern)
            image_data = raw_data
            shape = image_data.shape
            if len(shape) == 2:
                height, width = shape
                channels = 1
                axis_order = "gray"
            elif len(shape) == 3 and shape[0] == 3:
                channels, height, width = shape
                axis_order = "first"
            elif len(shape) == 3 and shape[2] == 3:
                height, width, channels = shape
                axis_order = "last"
            else:
                raise StackError(
                    "Preview supports 2D grayscale FITS and 3-channel RGB FITS; "
                    f"found shape {shape}."
                )
            if height < 1 or width < 1:
                raise StackError(f"FITS image dimensions must be positive: {shape}")

            sample_step = max(1, math.ceil(max(height, width) / 1024))
            limits: list[tuple[float, float]] = []
            zscale = ZScaleInterval()
            for channel in range(channels):
                if axis_order == "gray":
                    sample = np.asarray(
                        image_data[::sample_step, ::sample_step],
                        dtype=np.float32,
                    )
                elif axis_order == "first":
                    sample = np.asarray(
                        image_data[channel, ::sample_step, ::sample_step],
                        dtype=np.float32,
                    )
                else:
                    sample = np.asarray(
                        image_data[::sample_step, ::sample_step, channel],
                        dtype=np.float32,
                    )
                finite_sample = sample[np.isfinite(sample)]
                if finite_sample.size < 2:
                    raise StackError(
                        f"FITS channel {channel} has too few finite pixels to preview."
                    )
                lower, upper = zscale.get_limits(finite_sample)
                if not math.isfinite(float(lower)) or not math.isfinite(float(upper)):
                    raise StackError(
                        f"Could not determine display limits for FITS channel {channel}."
                    )
                if upper <= lower:
                    lower = float(np.min(finite_sample))
                    upper = float(np.max(finite_sample))
                if upper <= lower:
                    raise StackError(
                        f"FITS channel {channel} has no displayable contrast."
                    )
                limits.append((float(lower), float(upper)))

            scale = max(1, math.ceil(max(height, width) / max_size))
            preview_height = math.ceil(height / scale)
            preview_width = math.ceil(width / scale)
            preview = np.empty(
                (preview_height, preview_width, channels), dtype=np.float32
            )
            for output_y, source_y in enumerate(range(0, height, scale)):
                source_y_end = min(height, source_y + scale)
                for channel, (lower, upper) in enumerate(limits):
                    if axis_order == "gray":
                        tile = image_data[source_y:source_y_end, 0:width]
                    elif axis_order == "first":
                        tile = image_data[
                            channel, source_y:source_y_end, 0:width
                        ]
                    else:
                        tile = image_data[
                            source_y:source_y_end, 0:width, channel
                        ]
                    resized = cv2.resize(
                        np.asarray(tile, dtype=np.float32),
                        (preview_width, 1),
                        interpolation=cv2.INTER_AREA,
                    ).reshape(preview_width)
                    normalized = np.clip(
                        (resized - lower) / (upper - lower), 0.0, 1.0
                    )
                    if stretch == "asinh":
                        normalized = (
                            np.arcsinh(asinh_q * normalized)
                            / np.arcsinh(asinh_q)
                        )
                    preview[output_y, :, channel] = np.nan_to_num(
                        normalized, nan=0.0, posinf=1.0, neginf=0.0
                    )
    except StackError:
        raise
    except (OSError, ValueError, cv2.error) as exc:
        raise StackError(f"Could not create preview from {source}: {exc}") from exc

    image = np.rint(np.clip(preview * 255.0, 0.0, 255.0)).astype(np.uint8)
    encoded_image = (
        cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        if channels == 1
        else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )
    success, encoded = cv2.imencode(".png", encoded_image)
    if not success:
        raise StackError(f"Could not encode preview image for {source}.")

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(encoded.tobytes())
    except OSError as exc:
        raise StackError(f"Could not write preview image {output}: {exc}") from exc
