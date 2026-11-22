"""Sampled, non-destructive quality measurements for FITS images."""

from __future__ import annotations

from astrostack.fits_io import open_fits

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

# Card 109: astropy.wcs (-> astropy.coordinates, 169 modules) is imported
# inside the celestial-WCS check only — flows that never touch WCS stay
# clean of the coordinates machinery.

from astrostack.errors import StackError


@dataclass(frozen=True)
class QualityReport:
    """Measured image properties; these values do not modify image pixels."""

    path: str
    image_shape: tuple[int, ...]
    sampled_patch_count: int
    sampled_finite_fraction: float
    background_median: float
    noise_sigma: float
    contrast_p99_minus_p01: float
    detected_sources: int
    median_fwhm_px: float | None
    median_ellipticity: float | None
    center_ra_deg: float | None
    center_dec_deg: float | None
    patch_mae: dict | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class _PatchMeasurements:
    background: float
    noise_sigma: float
    contrast: float
    source_count: int
    fwhm_values: tuple[float, ...]
    ellipticity_values: tuple[float, ...]


def _luminance_sampled(
    hdu: fits.PrimaryHDU,
    shape: tuple[int, ...],
    step: int,
) -> np.ndarray:
    """Luminance of a strided (bounded) read of the image.

    Mirrors ``_luminance`` weights for a 3-plane RGB or plain 2D HDU.
    """
    if len(shape) == 2:
        return np.asarray(hdu.section[::step, ::step]).astype(np.float32)
    r = np.asarray(hdu.section[0, ::step, ::step]).astype(np.float32)
    g = np.asarray(hdu.section[1, ::step, ::step]).astype(np.float32)
    b = np.asarray(hdu.section[2, ::step, ::step]).astype(np.float32)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)


def _patch_mae_summary(
    hdu: fits.PrimaryHDU,
    shape: tuple[int, ...],
    *,
    max_dim: int = 1024,
) -> dict | None:
    """Per-patch MAE statistics of a Gaussian-reconstructed luminance.

    Reports ``mean`` / ``p95`` of the per-patch MAE map and the fraction of
    image pixels flagged by the quality mask (``mask_coverage``).  The
    reconstruction is the ``simple_reconstruct`` fallback; when the model
    reconstruction is unavailable the MAE still quantifies local deviation
    from a smooth scene (defects, gradients, artifacts).  NaN pixels are
    filled with the global robust level before scoring; a fully non-finite
    image returns None.
    """
    height, width = shape[-2:]
    step = max(1, (max(height, width) + max_dim - 1) // max_dim)
    lum = _luminance_sampled(hdu, shape, step)
    finite = np.isfinite(lum)
    if not finite.any():
        return None
    img = np.where(finite, lum, float(np.median(lum[finite]))).astype(np.float32)

    from astrostack.quality_eval.patch_mae import (
        make_quality_mask,
        patch_mae_score,
        simple_reconstruct,
    )

    reconstructed = simple_reconstruct(img, sigma=2.0)
    score = patch_mae_score(img, reconstructed)
    if score.size == 0:
        return {"mean": None, "p95": None, "mask_coverage": 0.0, "map_shape": [0, 0]}
    finite_scores = score[np.isfinite(score)]
    mask = make_quality_mask(img, reconstructed)
    return {
        "mean": float(np.mean(finite_scores)) if finite_scores.size else 0.0,
        "p95": float(np.percentile(finite_scores, 95)) if finite_scores.size else 0.0,
        "mask_coverage": float(mask.sum()) / float(mask.size) if mask.size else 0.0,
        "map_shape": [int(score.shape[0]), int(score.shape[1])],
    }


def _sample_starts(length: int, patch_size: int) -> tuple[int, ...]:
    if length <= patch_size:
        return (0,)
    if length < patch_size * 2:
        return ((length - patch_size) // 2,)
    if length < patch_size * 3:
        return (0, length - patch_size)
    return tuple(
        sorted({0, (length - patch_size) // 2, length - patch_size})
    )


def _luminance(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    finite = np.isfinite(image).all(axis=0)
    luminance = (
        image[0] * np.float32(0.2126)
        + image[1] * np.float32(0.7152)
        + image[2] * np.float32(0.0722)
    )
    return np.where(finite, luminance, np.nan).astype(np.float32, copy=False)


def _measure_sources(
    image: np.ndarray,
    residual: np.ndarray,
    noise_sigma: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    height, width = residual.shape
    if height < 24 or width < 24:
        return (), ()

    finite_residual = residual[np.isfinite(residual)]
    signal_scale = max(float(np.max(np.abs(finite_residual))), 1.0)
    threshold = max(5.0 * noise_sigma, np.finfo(np.float32).eps * signal_scale)
    maximum = cv2.dilate(residual, np.ones((9, 9), dtype=np.uint8))
    candidates = np.argwhere(
        (residual >= maximum - np.finfo(np.float32).eps * signal_scale)
        & (residual > threshold)
    )
    if candidates.size == 0:
        return (), ()

    strengths = residual[candidates[:, 0], candidates[:, 1]]
    candidate_order = np.argsort(strengths)[::-1][:300]
    radius = 6
    visited: list[tuple[int, int]] = []
    fwhm_values: list[float] = []
    ellipticity_values: list[float] = []
    offsets_y, offsets_x = np.mgrid[-radius : radius + 1, -radius : radius + 1]

    for candidate_index in candidate_order:
        center_y, center_x = (int(value) for value in candidates[candidate_index])
        if (
            center_y < radius
            or center_y >= height - radius
            or center_x < radius
            or center_x >= width - radius
        ):
            continue
        if any(
            (center_x - seen_x) ** 2 + (center_y - seen_y) ** 2 <= radius**2
            for seen_x, seen_y in visited
        ):
            continue
        visited.append((center_x, center_y))

        cutout = image[
            center_y - radius : center_y + radius + 1,
            center_x - radius : center_x + radius + 1,
        ]
        border = np.concatenate(
            (cutout[0, :], cutout[-1, :], cutout[1:-1, 0], cutout[1:-1, -1])
        )
        local_background = float(np.median(border))
        weights = np.maximum(cutout - local_background - 0.5 * noise_sigma, 0.0)
        total_weight = float(np.sum(weights, dtype=np.float64))
        if not np.isfinite(total_weight) or total_weight <= 0:
            continue

        mean_x = float(np.sum(weights * offsets_x) / total_weight)
        mean_y = float(np.sum(weights * offsets_y) / total_weight)
        centered_x = offsets_x - mean_x
        centered_y = offsets_y - mean_y
        covariance = np.array(
            [
                [
                    np.sum(weights * centered_x * centered_x) / total_weight,
                    np.sum(weights * centered_x * centered_y) / total_weight,
                ],
                [
                    np.sum(weights * centered_x * centered_y) / total_weight,
                    np.sum(weights * centered_y * centered_y) / total_weight,
                ],
            ],
            dtype=np.float64,
        )
        eigenvalues = np.linalg.eigvalsh(covariance)
        major_variance = float(eigenvalues[-1])
        minor_variance = float(eigenvalues[0])
        if major_variance <= 0 or minor_variance < 0:
            continue

        fwhm = 2.354820045 * np.sqrt((major_variance + minor_variance) / 2.0)
        ellipticity = 1.0 - np.sqrt(minor_variance / major_variance)
        if 0.8 <= fwhm <= 20.0 and ellipticity <= 0.95:
            fwhm_values.append(float(fwhm))
            ellipticity_values.append(float(ellipticity))

    return tuple(fwhm_values), tuple(ellipticity_values)


def _measure_patch(image: np.ndarray) -> _PatchMeasurements | None:
    finite = np.isfinite(image)
    finite_values = image[finite]
    if finite_values.size == 0:
        return None

    background = float(np.median(finite_values))
    filled = np.where(finite, image, background).astype(np.float32, copy=False)
    smooth_background = cv2.GaussianBlur(filled, (0, 0), sigmaX=6.0)
    residual = filled - smooth_background
    residual_values = residual[finite]
    residual_center = float(np.median(residual_values))
    noise_sigma = float(
        np.median(np.abs(residual_values - residual_center)) / 0.6744897501960817
    )
    if not np.isfinite(noise_sigma):
        raise StackError("Could not estimate finite image noise.")

    low, high = np.percentile(finite_values, (1, 99))
    fwhm_values, ellipticity_values = _measure_sources(
        image,
        residual,
        noise_sigma,
    )
    return _PatchMeasurements(
        background=background,
        noise_sigma=noise_sigma,
        contrast=float(high - low),
        source_count=len(fwhm_values),
        fwhm_values=fwhm_values,
        ellipticity_values=ellipticity_values,
    )


def _center_coordinates(
    header: fits.Header,
    image_shape: tuple[int, int],
) -> tuple[float | None, float | None]:
    try:
        from astropy.wcs import WCS

        wcs = WCS(header, naxis=2)
        if not wcs.has_celestial:
            return None, None
        height, width = image_shape
        ra, dec = wcs.celestial.pixel_to_world_values(
            (width - 1) / 2,
            (height - 1) / 2,
        )
    except (TypeError, ValueError) as exc:
        raise StackError(f"Could not read celestial WCS from FITS header: {exc}") from exc

    ra_degrees = float(ra)
    dec_degrees = float(dec)
    if not np.isfinite((ra_degrees, dec_degrees)).all():
        raise StackError("FITS celestial WCS returned non-finite center coordinates.")
    return ra_degrees, dec_degrees


def analyze_fits_quality(
    input_path: Path,
    *,
    sample_size: int = 256,
) -> QualityReport:
    """Measure background, noise, stellar PSFs, and optional existing WCS.

    At most nine bounded image patches are read, so the full FITS image is
    never materialized in memory. Astrometry is reported only when valid
    celestial WCS metadata already exists in the input header.
    """
    source = Path(input_path).resolve()
    if not source.is_file():
        raise StackError(f"Input FITS file does not exist: {source}")
    if (
        isinstance(sample_size, bool)
        or not isinstance(sample_size, int)
        or not 24 <= sample_size <= 1024
    ):
        raise StackError(
            "Quality sample size must be an integer between 24 and 1024 pixels."
        )

    # uint16 frames with BZERO/BSCALE/BLANK cannot be memory-mapped
    # (astropy refuses); probe once and fall back to a buffered read so
    # --filter-* actually measures real Seestar raws instead of silently
    # keeping every frame (the per-frame except in the filter blocks
    # would hide this — doctrine 26 rule 5).
    memmap = True
    try:
        hdus_probe = open_fits(source, memmap=True)
        entered_probe = hdus_probe.__enter__()
        try:
            # The BZERO refusal fires on SECTION ACCESS, not on enter —
            # touch one pixel so the probe observes the real failure.
            _ = entered_probe[0].section[0:1, 0:1]
        finally:
            hdus_probe.__exit__(None, None, None)
    except ValueError as memmap_exc:
        if "memory-mapped" not in str(memmap_exc):
            raise
        memmap = False
    try:
        with open_fits(source, memmap=memmap) as hdus:
            hdu = hdus[0]
            shape = hdu.shape
            if shape is None or len(shape) not in (2, 3):
                raise StackError(
                    "Quality analysis requires a 2D monochrome or 3-plane RGB "
                    "primary FITS image."
                )
            if len(shape) == 3 and shape[0] != 3:
                raise StackError(
                    "Quality analysis supports RGB FITS data with shape "
                    "(3, height, width)."
                )

            height, width = shape[-2:]
            if height < 1 or width < 1:
                raise StackError("FITS image dimensions must be positive.")
            patch_size = min(sample_size, height, width)
            measurements: list[_PatchMeasurements] = []
            sampled_patch_count = 0
            sampled_finite_pixels = 0
            sampled_pixels = 0
            for y_start in _sample_starts(height, patch_size):
                for x_start in _sample_starts(width, patch_size):
                    if len(shape) == 2:
                        patch = np.asarray(
                            hdu.section[
                                y_start : y_start + patch_size,
                                x_start : x_start + patch_size,
                            ],
                            dtype=np.float32,
                        )
                    else:
                        patch = np.asarray(
                            hdu.section[
                                :,
                                y_start : y_start + patch_size,
                                x_start : x_start + patch_size,
                            ],
                            dtype=np.float32,
                        )
                    image = _luminance(patch)
                    sampled_patch_count += 1
                    sampled_finite_pixels += int(np.count_nonzero(np.isfinite(image)))
                    sampled_pixels += int(image.size)
                    result = _measure_patch(image)
                    if result is not None:
                        measurements.append(result)

            if not measurements:
                raise StackError(
                    "No finite pixels were found in the sampled image regions."
                )

            all_fwhm = [
                value for result in measurements for value in result.fwhm_values
            ]
            all_ellipticity = [
                value for result in measurements for value in result.ellipticity_values
            ]
            ra_degrees, dec_degrees = _center_coordinates(
                hdu.header,
                (height, width),
            )
            patch_mae = _patch_mae_summary(hdu, shape)

            return QualityReport(
                path=str(source),
                image_shape=tuple(int(value) for value in shape),
                sampled_patch_count=sampled_patch_count,
                sampled_finite_fraction=sampled_finite_pixels / sampled_pixels,
                background_median=float(
                    np.median([result.background for result in measurements])
                ),
                noise_sigma=float(
                    np.median([result.noise_sigma for result in measurements])
                ),
                contrast_p99_minus_p01=float(
                    np.median([result.contrast for result in measurements])
                ),
                detected_sources=sum(result.source_count for result in measurements),
                median_fwhm_px=(
                    float(np.median(all_fwhm)) if all_fwhm else None
                ),
                median_ellipticity=(
                    float(np.median(all_ellipticity))
                    if all_ellipticity
                    else None
                ),
                center_ra_deg=ra_degrees,
                center_dec_deg=dec_degrees,
                patch_mae=patch_mae,
            )
    except StackError:
        raise
    except (OSError, ValueError, cv2.error) as exc:
        raise StackError(f"Could not analyze FITS quality in {source}: {exc}") from exc
