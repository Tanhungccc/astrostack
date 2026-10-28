"""CFA-aware preprocessing for astronomical sensor data."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from astrostack.errors import StackError


def convert_pattern_to_grbg(mosaic: np.ndarray, pattern: str) -> np.ndarray:
    """Convert any Bayer pattern to GRBG layout."""
    pattern = pattern.upper()
    if pattern == 'GRBG':
        return mosaic

    h, w = mosaic.shape
    if h % 2 or w % 2:
        raise StackError("CFA mosaic dimensions must be even")

    tiles = mosaic.reshape(h//2, 2, w//2, 2).transpose(0, 2, 1, 3)

    pattern_map = {
        'RGGB': [2, 0, 3, 1],
        'BGGR': [1, 3, 0, 2],
        'GBRG': [0, 2, 1, 3],
    }

    if pattern not in pattern_map:
        raise StackError(f"Unknown Bayer pattern: {pattern}")

    idx = pattern_map[pattern]
    flat = tiles.reshape(h//2, w//2, 4)
    reordered = np.empty_like(flat)
    reordered[:, :, 0] = flat[:, :, idx[0]]
    reordered[:, :, 1] = flat[:, :, idx[1]]
    reordered[:, :, 2] = flat[:, :, idx[2]]
    reordered[:, :, 3] = flat[:, :, idx[3]]

    result = reordered.reshape(h//2, w//2, 2, 2).transpose(0, 2, 1, 3).reshape(h, w)
    return np.ascontiguousarray(result, dtype=mosaic.dtype)


@dataclass(frozen=True)
class RegistrationEstimate:
    """Map output/reference sensor coordinates to source sensor coordinates."""

    source_map: tuple[tuple[float, float, float], tuple[float, float, float]]
    response: float
    method: str
    dx: float
    dy: float


def grbg_green_superpixels(
    mosaic: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    if mosaic.ndim != 2 or mosaic.shape[0] % 2 or mosaic.shape[1] % 2:
        raise StackError("GRBG registration requires an even-sized 2D CFA image.")
    values = mosaic.astype(np.float32, copy=False)
    green_a = values[0::2, 0::2]
    green_b = values[1::2, 1::2]
    if valid_mask is None:
        return (green_a + green_b) * 0.5
    valid = np.asarray(valid_mask, dtype=bool)
    if valid.shape != values.shape:
        raise StackError("The CFA validity mask must match the mosaic dimensions.")
    valid_a = valid[0::2, 0::2] & np.isfinite(green_a)
    valid_b = valid[1::2, 1::2] & np.isfinite(green_b)
    count = valid_a.astype(np.float32) + valid_b
    total = np.where(valid_a, green_a, 0) + np.where(valid_b, green_b, 0)
    result = np.full(green_a.shape, np.nan, dtype=np.float32)
    np.divide(total, count, out=result, where=count > 0)
    return result


def estimate_translation(
    reference_green: np.ndarray,
    moving_green: np.ndarray,
) -> RegistrationEstimate:
    if reference_green.shape != moving_green.shape or reference_green.ndim != 2:
        raise StackError("Registration images must be same-size 2D arrays.")
    if min(reference_green.shape) < 32:
        raise StackError("Registration requires at least 32 Bayer superpixels per axis.")

    def prepare(image: np.ndarray) -> np.ndarray:
        values = image.astype(np.float32, copy=True)
        invalid = ~np.isfinite(values)
        if np.all(invalid):
            raise StackError("Registration image contains no valid green CFA samples.")
        if np.any(invalid):
            valid_values = values[~invalid]
            fill = float(np.median(valid_values))
            values[invalid] = fill
            values = cv2.inpaint(
                values,
                invalid.astype(np.uint8) * 255,
                inpaintRadius=3,
                flags=cv2.INPAINT_TELEA,
            )
        background = cv2.GaussianBlur(values, (0, 0), sigmaX=3.0)
        highpass = values - background
        lower, upper = np.percentile(highpass, (0.5, 99.5))
        if not math.isfinite(float(lower)) or not math.isfinite(float(upper)):
            raise StackError("Registration image has no finite contrast.")
        highpass = np.clip(highpass, lower, upper)
        highpass -= np.mean(highpass, dtype=np.float64)
        return np.ascontiguousarray(highpass, dtype=np.float32)

    reference = prepare(reference_green)
    moving = prepare(moving_green)
    window = cv2.createHanningWindow(
        (reference.shape[1], reference.shape[0]),
        cv2.CV_32F,
    )
    shift, response = cv2.phaseCorrelate(reference, moving, window)
    dx, dy = shift
    if not np.isfinite((dx, dy, response)).all() or response <= 0:
        raise StackError(
            f"Could not determine a reliable translation (response={response!r})."
        )
    dx *= 2.0
    dy *= 2.0
    if (
        abs(dx) > reference_green.shape[1] * 0.5
        or abs(dy) > reference_green.shape[0] * 0.5
    ):
        raise StackError(
            "Estimated translation exceeds the supported 25% frame size; "
            "check the input order or choose a closer reference frame."
        )
    return RegistrationEstimate(
        source_map=((1.0, 0.0, dx), (0.0, 1.0, dy)),
        response=float(response),
        method="PHASE",
        dx=dx,
        dy=dy,
    )


def estimate_similarity(
    reference_green: np.ndarray,
    moving_green: np.ndarray,
    *,
    reference_valid: np.ndarray | None = None,
    moving_valid: np.ndarray | None = None,
) -> RegistrationEstimate:
    """Estimate bounded rotation/scale/translation using phase-initialized ECC."""
    if reference_green.shape != moving_green.shape or reference_green.ndim != 2:
        raise StackError("Registration images must be same-size 2D arrays.")
    if min(reference_green.shape) < 32:
        raise StackError("Registration requires at least 32 Bayer superpixels per axis.")
    if reference_valid is not None and reference_valid.shape != reference_green.shape:
        raise StackError("Reference registration mask dimensions do not match.")
    if moving_valid is not None and moving_valid.shape != moving_green.shape:
        raise StackError("Moving registration mask dimensions do not match.")

    def prepare(
        image: np.ndarray,
        valid_mask: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(image, dtype=np.float32)
        valid = np.isfinite(values)
        if valid_mask is not None:
            valid &= valid_mask
        if np.count_nonzero(valid) < 16:
            raise StackError("Too few valid samples for similarity registration.")
        filled = values.copy()
        filled[~valid] = float(np.median(values[valid]))
        if np.any(~valid):
            filled = cv2.inpaint(
                filled,
                (~valid).astype(np.uint8) * 255,
                inpaintRadius=3,
                flags=cv2.INPAINT_TELEA,
            )
        highpass = filled - cv2.GaussianBlur(filled, (0, 0), sigmaX=3.0)
        lower, upper = np.percentile(highpass[valid], (0.5, 99.5))
        if not math.isfinite(float(lower)) or not math.isfinite(float(upper)):
            raise StackError("Registration image has no finite contrast.")
        if upper <= lower:
            raise StackError("Registration image has insufficient contrast.")
        normalized = np.clip(highpass, lower, upper)
        normalized -= np.mean(normalized, dtype=np.float64)
        standard_deviation = float(np.std(normalized[valid]))
        if not math.isfinite(standard_deviation) or standard_deviation == 0:
            raise StackError("Registration image has insufficient contrast.")
        normalized /= standard_deviation
        return (
            np.ascontiguousarray(normalized, dtype=np.float32),
            valid.astype(np.uint8) * 255,
        )

    reference_image, _ = prepare(reference_green, reference_valid)
    moving_image, moving_mask = prepare(moving_green, moving_valid)
    translation = estimate_translation(reference_green, moving_green)
    initial_warp = np.array(
        [
            [1.0, 0.0, translation.dx / 2.0],
            [0.0, 1.0, translation.dy / 2.0],
        ],
        dtype=np.float32,
    )
    try:
        response, affine_map = cv2.findTransformECC(
            reference_image,
            moving_image,
            initial_warp,
            cv2.MOTION_AFFINE,
            (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                150,
                1e-7,
            ),
            moving_mask,
            5,
        )
    except cv2.error as exc:
        raise StackError(
            "Similarity registration could not converge; use translation mode "
            "or inspect the frame overlap and signal."
        ) from exc
    if not math.isfinite(float(response)) or response < 0.05:
        raise StackError(
            f"Similarity registration confidence is too low ({response!r}); "
            "inspect the frame overlap and signal."
        )
    if not np.isfinite(affine_map).all():
        raise StackError("Similarity registration produced a non-finite transform.")

    try:
        left, singular_values, right = np.linalg.svd(affine_map[:, :2])
    except np.linalg.LinAlgError as exc:
        raise StackError("Could not validate the similarity transform.") from exc
    rotation_matrix = left @ right
    if np.linalg.det(rotation_matrix) < 0:
        left[:, -1] *= -1
        rotation_matrix = left @ right
    scale = float(np.mean(singular_values))
    rotation = math.degrees(
        math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    )
    if not 0.9 <= scale <= 1.1 or abs(rotation) > 5:
        raise StackError(
            f"Estimated transform is outside supported limits "
            f"(scale={scale:.4f}, rotation={rotation:.3f} deg; "
            "limits are 0.90-1.10 and +/-5 deg)."
        )
    projected_linear = scale * rotation_matrix
    linear_error = float(
        np.linalg.norm(affine_map[:, :2] - projected_linear)
        / max(np.linalg.norm(affine_map[:, :2]), 1e-12)
    )
    if linear_error > 0.02:
        raise StackError(
            "Similarity registration found significant shear or distortion; "
            "this model supports rotation and uniform scale only."
        )
    source_map = np.column_stack((projected_linear, affine_map[:, 2]))
    sensor_translation_x = float(source_map[0, 2] * 2)
    sensor_translation_y = float(source_map[1, 2] * 2)
    if (
        abs(sensor_translation_x) > reference_green.shape[1]
        or abs(sensor_translation_y) > reference_green.shape[0]
    ):
        raise StackError(
            "Estimated translation exceeds the supported 25% frame size; "
            "check the input order or choose a closer reference frame."
        )
    source_map = (
        (
            float(source_map[0, 0]),
            float(source_map[0, 1]),
            sensor_translation_x,
        ),
        (
            float(source_map[1, 0]),
            float(source_map[1, 1]),
            sensor_translation_y,
        ),
    )
    center_x = reference_green.shape[1] - 0.5
    center_y = reference_green.shape[0] - 0.5
    dx = (
        source_map[0][0] * center_x
        + source_map[0][1] * center_y
        + source_map[0][2]
        - center_x
    )
    dy = (
        source_map[1][0] * center_x
        + source_map[1][1] * center_y
        + source_map[1][2]
        - center_y
    )
    max_center_shift_x = reference_green.shape[1] * 0.5
    max_center_shift_y = reference_green.shape[0] * 0.5
    if abs(dx) > max_center_shift_x or abs(dy) > max_center_shift_y:
        raise StackError(
            "Estimated translation exceeds the supported 25% frame size; "
            "check the input order or choose a closer reference frame."
        )
    return RegistrationEstimate(
        source_map=source_map,
        response=float(response),
        method="ECC",
        dx=dx,
        dy=dy,
    )


def debayer_any_pattern(
    mosaic: np.ndarray,
    pattern: str,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Debayer any Bayer pattern to RGB.

    Args:
        mosaic: 2D CFA mosaic (float32)
        pattern: 'RGGB', 'GRBG', 'BGGR', or 'GBRG'
        valid_mask: Optional mask of valid pixels

    Returns:
        RGB image (H, W, 3) float32
    """
    grbg = convert_pattern_to_grbg(mosaic, pattern)
    return debayer_grbg_bilinear(grbg, valid_mask)


def debayer_grbg_bilinear(
    mosaic: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return RGB float pixels from an even-sized GRBG mosaic."""
    if mosaic.ndim != 2 or mosaic.shape[0] % 2 or mosaic.shape[1] % 2:
        raise StackError("GRBG debayering requires an even-sized 2D CFA image.")

    values = np.asarray(mosaic, dtype=np.float32)
    if valid_mask is not None:
        valid = np.array(valid_mask, dtype=bool, copy=True)
        if valid.shape != values.shape:
            raise StackError("The CFA validity mask must match the mosaic dimensions.")
        valid &= np.isfinite(values)
        padded = np.pad(values, 1, mode="reflect")
        padded_valid = np.pad(valid, 1, mode="reflect")
        center = padded[1:-1, 1:-1]
        center_valid = padded_valid[1:-1, 1:-1]
        left, right = padded[1:-1, :-2], padded[1:-1, 2:]
        up, down = padded[:-2, 1:-1], padded[2:, 1:-1]
        diagonal_values = (
            padded[:-2, :-2], padded[:-2, 2:],
            padded[2:, :-2], padded[2:, 2:],
        )
        left_valid, right_valid = padded_valid[1:-1, :-2], padded_valid[1:-1, 2:]
        up_valid, down_valid = padded_valid[:-2, 1:-1], padded_valid[2:, 1:-1]
        diagonal_valid = (
            padded_valid[:-2, :-2], padded_valid[:-2, 2:],
            padded_valid[2:, :-2], padded_valid[2:, 2:],
        )

        def valid_mean(
            samples: tuple[np.ndarray, ...],
            masks: tuple[np.ndarray, ...],
        ) -> np.ndarray:
            total = np.zeros(values.shape, dtype=np.float32)
            count = np.zeros(values.shape, dtype=np.uint8)
            for sample, sample_valid in zip(samples, masks):
                np.add(total, sample, out=total, where=sample_valid)
                np.add(count, sample_valid, out=count, casting="unsafe")
            result = np.full(values.shape, np.nan, dtype=np.float32)
            np.divide(total, count, out=result, where=count != 0)
            return result

        measured = np.where(center_valid, center, np.nan)
        horizontal = valid_mean((left, right), (left_valid, right_valid))
        vertical = valid_mean((up, down), (up_valid, down_valid))
        diagonal = valid_mean(diagonal_values, diagonal_valid)
    else:
        measured = values
        padded = np.pad(values, 1, mode="reflect")
        center = padded[1:-1, 1:-1]
        left = padded[1:-1, :-2]
        right = padded[1:-1, 2:]
        up = padded[:-2, 1:-1]
        down = padded[2:, 1:-1]
        diagonal = (
            padded[:-2, :-2]
            + padded[:-2, 2:]
            + padded[2:, :-2]
            + padded[2:, 2:]
        ) * 0.25
        horizontal = (left + right) * 0.5
        vertical = (up + down) * 0.5

    even_rows = np.arange(values.shape[0])[:, None] % 2 == 0
    even_columns = np.arange(values.shape[1])[None, :] % 2 == 0
    red_sites = even_rows & ~even_columns
    blue_sites = ~even_rows & even_columns
    green_even_even = even_rows & even_columns
    green_odd_odd = ~even_rows & ~even_columns
    green_sites = green_even_even | green_odd_odd

    red = np.where(
        red_sites,
        measured,
        np.where(
            green_even_even,
            horizontal,
            np.where(green_odd_odd, vertical, diagonal),
        ),
    )
    green = np.where(
        green_sites,
        measured,
        np.where(red_sites, horizontal, vertical),
    )
    blue = np.where(
        blue_sites,
        measured,
        np.where(
            green_even_even,
            vertical,
            np.where(green_odd_odd, horizontal, diagonal),
        ),
    )
    return np.stack((red, green, blue), axis=-1).astype(np.float32, copy=False)
