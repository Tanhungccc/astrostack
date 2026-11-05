"""CFA-aware preprocessing for astronomical sensor data."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os

import cv2
import numpy as np

from astrostack.errors import StackError

logger = logging.getLogger(__name__)

try:
    from astrostack.rcd import debayer_grbg_rcd
except Exception:  # pragma: no cover
    def debayer_grbg_rcd(mosaic, valid_mask=None):
        raise StackError("RCD module unavailable")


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


def _fft_backend() -> str:
    """Select the FFT engine: pyFFTW > SciPy > numpy (all optional).

    ``ASTROSTACK_FFT`` (numpy|scipy|pyfftw) forces one for testing.  pyFFTW
    is never a hard dependency; SciPy is a declared runtime dependency and is
    used when importable because its pocketfft is several times faster than
    numpy's for the frame-sized rfft2 transforms.
    """
    forced = os.environ.get("ASTROSTACK_FFT", "").strip().lower()
    if forced in ("numpy", "scipy", "pyfftw"):
        return forced
    try:
        import pyfftw  # noqa: F401

        return "pyfftw"
    except Exception:
        pass
    try:
        from scipy import fft as _scipy_fft  # noqa: F401

        return "scipy"
    except Exception:
        return "numpy"


def _rfft2(array: np.ndarray, fft_backend: str | None = None) -> np.ndarray:
    if fft_backend is None:
        fft_backend = _fft_backend()
    if fft_backend == "pyfftw":
        import pyfftw.interfaces.numpy_fft as _pyfftw_fft

        return _pyfftw_fft.rfft2(array)
    if fft_backend == "scipy":
        from scipy import fft as _scipy_fft

        return _scipy_fft.rfft2(array)
    return np.fft.rfft2(array)


def _irfft2(
    spectrum: np.ndarray,
    shape: tuple[int, int],
    *,
    fft_backend: str | None = None,
) -> np.ndarray:
    if fft_backend is None:
        fft_backend = _fft_backend()
    if fft_backend == "pyfftw":
        import pyfftw.interfaces.numpy_fft as _pyfftw_fft

        return _pyfftw_fft.irfft2(spectrum, s=shape)
    if fft_backend == "scipy":
        from scipy import fft as _scipy_fft

        return _scipy_fft.irfft2(spectrum, s=shape)
    return np.fft.irfft2(spectrum, s=shape)


def _phase_shift(
    reference: np.ndarray,
    moving: np.ndarray,
) -> tuple[float, float, float]:
    """Estimate the integer translation of ``moving`` relative to ``reference``.

    ``cv2.phaseCorrelate`` only refines the peak with a separable parabola,
    which biases smooth, band-limited star fields by up to 35 % of a pixel
    (audit finding A5).  The peak is refined here with a 3-point parabola on a
    Fourier-upsampled correlation surface (Guizar-Sicairos et al., 2008), and
    the reported precision follows the peak shape rather than a per-axis fit.
    """
    return _phase_shift_core(reference, moving)


def _phase_shift_core(
    reference: np.ndarray,
    moving: np.ndarray,
    *,
    fft_backend: str | None = None,
) -> tuple[float, float, float]:
    height, width = reference.shape
    surface = _correlation_surface(reference, moving, fft_backend=fft_backend)
    peak_y, peak_x = np.unravel_index(np.argmax(surface), surface.shape)
    peak = float(surface[peak_y, peak_x])
    mean = float(np.mean(surface))
    spread = float(np.std(surface))
    if not np.isfinite((peak, mean, spread)).all() or spread <= 0:
        raise StackError("Could not determine a reliable translation.")
    response = (peak - mean) / spread
    if response <= 0:
        raise StackError(
            f"Could not determine a reliable translation (response={response!r})."
        )
    refined_x, refined_y = _refine_peak(surface, peak_x, peak_y)
    if not np.isfinite((refined_x, refined_y)).all():
        raise StackError("Translation refinement produced a non-finite shift.")
    # The correlation surface is periodic: report the smallest signed shift.
    refined_x = (refined_x + width / 2.0) % width - width / 2.0
    refined_y = (refined_y + height / 2.0) % height - height / 2.0
    return refined_x, refined_y, float(response)


def _phase_shift_fftw(
    reference: np.ndarray,
    moving: np.ndarray,
) -> tuple[float, float, float]:
    """``_phase_shift`` routed through pyFFTW (requires pyfftw installed)."""
    if _fft_backend() != "pyfftw":
        try:
            import pyfftw  # noqa: F401
        except Exception as exc:
            raise StackError("pyFFTW is not installed; _phase_shift_fftw unavailable") from exc
    return _phase_shift_core(reference, moving, fft_backend="pyfftw")


def _correlation_surface(
    reference: np.ndarray,
    moving: np.ndarray,
    *,
    fft_backend: str | None = None,
) -> np.ndarray:
    """Return the phase-only cross-correlation surface of two images.

    ``surface[i, j]`` is the correlation at a cyclic shift of ``(i, j)`` pixels,
    so an image that moved by ``(dx, dy)`` peaks at ``(dy, dx)``.
    """
    spectra = np.conj(_rfft2(reference, fft_backend)) * _rfft2(
        moving, fft_backend
    )
    magnitude = np.abs(spectra)
    spectra = np.divide(
        spectra,
        magnitude,
        out=np.zeros_like(spectra),
        where=magnitude > 0,
    )
    return _irfft2(spectra, reference.shape, fft_backend=fft_backend)


def _parabolic_offset(values: np.ndarray) -> float:
    """Sub-sample peak offset of three samples, in units of the sample step."""
    left, centre, right = (float(value) for value in values)
    denominator = left - 2.0 * centre + right
    if denominator == 0.0:
        return 0.0
    return float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))


def _refine_peak(
    surface: np.ndarray,
    integer_dx: int,
    integer_dy: int,
    *,
    order: int = 256,
    half_width: float = 1.0,
) -> tuple[float, float]:
    """Refine an integer correlation peak by resampling its 1-D profiles.

    The phase-correlation peak of a smooth, band-limited star field is a broad
    lobe, so a three-point parabola on the integer grid under-estimates the
    shift by up to 35 % of a pixel (finding A5).  The row and column through
    the peak are instead resampled with the DFT at ``order`` points per pixel
    and the maximum is polished with a parabola on that fine grid.
    """
    height, width = surface.shape
    centre_y = int(round(integer_dy)) % height
    centre_x = int(round(integer_dx)) % width
    offsets = np.arange(-half_width, half_width + 1e-9, 1.0 / order)

    row = np.roll(surface[centre_y, :], -centre_x)
    column = np.roll(surface[:, centre_x], -centre_y)
    row_fine = _resample_1d(row, offsets)
    column_fine = _resample_1d(column, offsets)

    row_peak = int(np.argmax(row_fine))
    column_peak = int(np.argmax(column_fine))
    sub_x = _parabolic_offset(
        row_fine[max(0, row_peak - 1) : row_peak + 2]
    ) / order
    sub_y = _parabolic_offset(
        column_fine[max(0, column_peak - 1) : column_peak + 2]
    ) / order
    return (
        integer_dx + offsets[row_peak] + sub_x,
        integer_dy + offsets[column_peak] + sub_y,
    )


def _resample_1d(values: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Sample a periodic 1-D signal at fractional sample offsets."""
    count = values.size
    frequencies = np.fft.fftfreq(count)
    spectra = np.fft.fft(values)
    kernel = np.exp(2j * np.pi * np.outer(offsets, frequencies))
    return np.real(kernel @ spectra)


def _prepare_phase_image(image: np.ndarray) -> np.ndarray:
    """High-pass, zero-mean float32 registration image (shared by estimators).

    NO clipping here — measured failure mode: any percentile/MAD clip of the
    high-pass (0.5/99.5, symmetric MAD, even 99.999 upper) flattens the
    brightest star cores into top-hats, the common background/vignetting
    zero-lag correlation wins, and large true shifts (measured: 60 px on
    Seestar frames) are reported as (0, 0) — the stack then smears every star
    into a 40-px trail.  The phase-only correlation is scale-invariant, so
    outliers are harmless; only zero-mean is required.
    """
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
    highpass -= np.mean(highpass, dtype=np.float64)
    return np.ascontiguousarray(highpass, dtype=np.float32)


def estimate_translation(
    reference_green: np.ndarray,
    moving_green: np.ndarray,
) -> RegistrationEstimate:
    if reference_green.shape != moving_green.shape or reference_green.ndim != 2:
        raise StackError("Registration images must be same-size 2D arrays.")
    if min(reference_green.shape) < 32:
        raise StackError("Registration requires at least 32 Bayer superpixels per axis.")

    reference = _prepare_phase_image(reference_green)
    moving = _prepare_phase_image(moving_green)
    dx, dy, response = _phase_shift(reference, moving)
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


def _coarse_peak(
    reference: np.ndarray,
    moving: np.ndarray,
    *,
    fft_backend: str | None = None,
) -> tuple[float, float, float]:
    """Integer phase-correlation peak (cheap guidance for the hierarchical stage).

    The coarse stage only has to localize the true peak within the fine
    window, so the subpixel refinement of ``_phase_shift_core`` is skipped.
    """
    surface = _correlation_surface(reference, moving, fft_backend=fft_backend)
    mean = float(np.mean(surface))
    spread = float(np.std(surface))
    peak_y, peak_x = np.unravel_index(np.argmax(surface), surface.shape)
    response = (float(surface[peak_y, peak_x]) - mean) / spread
    if not np.isfinite((peak_x, peak_y, response)).all() or spread <= 0 or response <= 0:
        raise StackError("Coarse registration stage could not find a reliable peak.")
    return float(peak_x), float(peak_y), float(response)


def estimate_translation_hierarchical(
    reference_green: np.ndarray,
    moving_green: np.ndarray,
    *,
    window: int = 8,
    coarse_scale: int = 4,
    refine_order: int = 32,
    fft_backend: str | None = None,
) -> RegistrationEstimate:
    """Two-stage translation estimate: coarse 1/4-scale guide + full-res refine.

    Stage 1 runs phase correlation on ``coarse_scale``-downsampled green
    superpixels (1/4 by default) at a few percent of the full cost.  Stage 2
    computes the full-resolution correlation surface but selects the integer
    peak only inside a ``(2*window+1)**2`` neighborhood of the coarse
    prediction (default +/-8 px), then refines it with the same DFT
    upsampling as ``estimate_translation`` (``refine_order`` samples per
    pixel).  Results agree with the single-stage estimator well inside
    0.5 px while doing a fraction of the Fourier work.

    A strong zero-lag correlation (static sensor pattern; seen on real
    Seestar frames) overrides the window peak so the estimator agrees with
    the established single-stage behavior on degenerate frames.
    """
    if reference_green.shape != moving_green.shape or reference_green.ndim != 2:
        raise StackError("Registration images must be same-size 2D arrays.")
    if min(reference_green.shape) < 32:
        raise StackError("Registration requires at least 32 Bayer superpixels per axis.")
    if window < 1 or coarse_scale < 2:
        raise StackError("Hierarchical registration requires window >= 1 and coarse_scale >= 2.")
    height, width = reference_green.shape
    n_pixels = height * width

    reference = _prepare_phase_image(reference_green)
    moving = _prepare_phase_image(moving_green)

    # Stage 1: coarse phase correlation on the downsampled superpixel.
    coarse_width = max(1, width // coarse_scale)
    coarse_height = max(1, height // coarse_scale)
    ref_coarse = cv2.resize(reference, (coarse_width, coarse_height), interpolation=cv2.INTER_AREA)
    mov_coarse = cv2.resize(moving, (coarse_width, coarse_height), interpolation=cv2.INTER_AREA)
    try:
        dx_coarse, dy_coarse, coarse_response = _coarse_peak(
            ref_coarse, mov_coarse, fft_backend=fft_backend
        )
    except StackError:
        # Degenerate coarse stage: fall back to the exact single-stage path.
        return estimate_translation(reference_green, moving_green)
    dx0 = float(dx_coarse) * coarse_scale
    dy0 = float(dy_coarse) * coarse_scale

    # Stage 2: full-resolution surface; peak search restricted to the window.
    surface = _correlation_surface(reference, moving, fft_backend=fft_backend)
    mean = float(np.mean(surface))
    spread = float(np.std(surface))
    if not np.isfinite((mean, spread)).all() or spread <= 0:
        raise StackError("Could not determine a reliable translation.")

    py0 = int(round(dy0)) % height
    px0 = int(round(dx0)) % width
    xs = (np.arange(-window, window + 1) + px0) % width
    ys = (np.arange(-window, window + 1) + py0) % height
    origin_in_window = 0 in xs and 0 in ys

    win = surface[np.ix_(ys, xs)]
    wy, wx = np.unravel_index(np.argmax(win), win.shape)
    peak_value = float(win[wy, wx])

    use_origin = False
    if not origin_in_window:
        origin_window = surface[
            np.ix_((np.arange(-1, 2)) % height, (np.arange(-1, 2)) % width)
        ]
        if float(np.max(origin_window)) > peak_value:
            use_origin = True

    if use_origin:
        chosen_value = float(np.max(origin_window))
        integer_x = integer_y = 0
    else:
        chosen_value = peak_value
        integer_x = int(xs[wx])
        integer_y = int(ys[wy])
    response = (chosen_value - mean) / spread
    if response <= 0:
        raise StackError(
            f"Could not determine a reliable translation (response={response!r})."
        )

    refined_x, refined_y = _refine_peak(surface, integer_x, integer_y, order=refine_order)
    if not np.isfinite((refined_x, refined_y)).all():
        raise StackError("Translation refinement produced a non-finite shift.")
    refined_x = (refined_x + width / 2.0) % width - width / 2.0
    refined_y = (refined_y + height / 2.0) % height - height / 2.0

    if abs(refined_x) > width * 0.5 or abs(refined_y) > height * 0.5:
        raise StackError(
            "Estimated translation exceeds the supported 25% frame size; "
            "check the input order or choose a closer reference frame."
        )
    if n_pixels >= 2_000_000:
        logger.info(
            "hierarchical registration: coarse=(%.2f,%.2f) fine=(%.3f,%.3f) "
            "response=%.2f (window=%d, scale=%d)",
            dx_coarse, dy_coarse, refined_x, refined_y, response, window, coarse_scale,
        )
    return RegistrationEstimate(
        source_map=((1.0, 0.0, refined_x), (0.0, 1.0, refined_y)),
        response=float(response),
        method="PHASE_HIER",
        dx=refined_x,
        dy=refined_y,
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
            [1.0, 0.0, translation.dx],
            [0.0, 1.0, translation.dy],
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


def split_cfa_planes(
    mosaic: np.ndarray,
    pattern: str,
) -> dict[str, np.ndarray]:
    """Split a raw CFA mosaic into independent R / G / B planes (no mixing).

    Narrowband semantics live here: H-alpha photons land (almost) only on R
    sites and OIII photons on G/B sites, so each returned plane is the map
    of ONE band family.  Unlike debayer interpolation, a hot pixel can only
    pollute its own plane — it is never smeared into the other two colours
    before stacking/calibration decisions are made.

    Returns ``{"R": (H/2, W/2), "G": (H/2, W/2) x2 averaged, "B": (H/2, W/2)}``
    float32 planes.  G averages its two parities (photon-preserving mean of
    the same band).
    """
    values = np.asarray(mosaic, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] % 2 or values.shape[1] % 2:
        raise ValueError("split_cfa_planes requires an even-sized 2D mosaic.")
    pattern = str(pattern).strip().upper()
    if pattern not in {"RGGB", "GRBG", "BGGR", "GBRG"}:
        raise ValueError(f"Unknown Bayer pattern: {pattern!r}.")

    h, w = values.shape
    cells = values.reshape(h // 2, 2, w // 2, 2)
    # cell order: (row parity, col parity) -> offset inside 2x2 tile.
    layout = {
        "RGGB": {"R": (0, 0), "G1": (0, 1), "G2": (1, 0), "B": (1, 1)},
        "GRBG": {"G1": (0, 0), "R": (0, 1), "B": (1, 0), "G2": (1, 1)},
        "GBRG": {"G1": (0, 0), "B": (0, 1), "R": (1, 0), "G2": (1, 1)},
        "BGGR": {"B": (0, 0), "G1": (0, 1), "G2": (1, 0), "R": (1, 1)},
    }[pattern]
    get = lambda name: cells[:, layout[name][0], :, layout[name][1]].astype(np.float32)
    g = (get("G1") + get("G2")) * 0.5  # same band: mean preserves photons
    return {"R": get("R"), "G": g, "B": get("B")}


def hoo_combine(
    planes: dict[str, np.ndarray],
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    delta: float = 1.0,
) -> np.ndarray:
    """Recombine cleaned narrowband planes into HOO-style RGB.

    ``R' = R`` (H-alpha), ``G' = a*G + b*B``, ``B' = c*G + d*B`` (OIII).
    Identity defaults reproduce the measured bands; tune the weights for
    taste.  NaN propagates (no invented signal).
    """
    r = np.asarray(planes["R"], dtype=np.float32)
    g = np.asarray(planes["G"], dtype=np.float32)
    b = np.asarray(planes["B"], dtype=np.float32)
    out_r = r
    out_g = float(alpha) * g + float(beta) * b
    out_b = float(gamma) * g + float(delta) * b
    return np.stack([out_r, out_g, out_b], axis=-1).astype(np.float32, copy=False)



def convert_pattern_to_rggb(mosaic, pattern):
    pattern = str(pattern).upper()
    if pattern == 'RGGB':
        return mosaic
    h, w = mosaic.shape
    if h % 2 or w % 2:
        raise StackError('CFA mosaic dimensions must be even')
    tiles = mosaic.reshape(h//2, 2, w//2, 2).transpose(0, 2, 1, 3)
    pattern_map = {'GRBG': [1, 0, 3, 2], 'BGGR': [3, 1, 2, 0], 'GBRG': [2, 0, 3, 1]}
    if pattern not in pattern_map:
        raise StackError(f'Unknown Bayer pattern: {pattern}')
    idx = pattern_map[pattern]
    flat = tiles.reshape(h//2, w//2, 4)
    reordered = np.empty_like(flat)
    reordered[:, :, 0] = flat[:, :, idx[0]]
    reordered[:, :, 1] = flat[:, :, idx[1]]
    reordered[:, :, 2] = flat[:, :, idx[2]]
    reordered[:, :, 3] = flat[:, :, idx[3]]
    result = reordered.reshape(h//2, w//2, 2, 2).transpose(0, 2, 1, 3).reshape(h, w)
    return np.ascontiguousarray(result, dtype=mosaic.dtype)


def debayer_rggb_vng(mosaic, valid_mask=None):
    if mosaic.ndim != 2 or mosaic.shape[0] % 2 or mosaic.shape[1] % 2:
        raise StackError('RGGB VNG debayering requires an even-sized 2D CFA image.')
    values = np.asarray(mosaic, dtype=np.float32).copy()
    if valid_mask is not None:
        valid = np.array(valid_mask, dtype=bool, copy=True)
        if valid.shape != values.shape:
            raise StackError('The CFA validity mask must match the mosaic dimensions.')
        values = np.where(valid, values, np.nan)
    h, w = values.shape
    padded = np.pad(values, 2, mode='reflect')
    left = padded[2:-2, 1:-3]
    right = padded[2:-2, 3:-1]
    left2 = padded[2:-2, 0:-4]
    right2 = padded[2:-2, 4:]
    up = padded[1:-3, 2:-2]
    down = padded[3:-1, 2:-2]
    up2 = padded[0:-4, 2:-2]
    down2 = padded[4:, 2:-2]
    diag = (padded[1:-3, 1:-3] + padded[1:-3, 3:-1]
            + padded[3:-1, 1:-3] + padded[3:-1, 3:-1]) * 0.25
    dH = np.abs(left - right) + np.abs(2.0 * values - left2 - right2)
    dV = np.abs(up - down) + np.abs(2.0 * values - up2 - down2)
    g_interp = np.where(
        dH < dV,
        (left + right) * 0.5 + (2.0 * values - left2 - right2) * 0.25,
        np.where(
            dV < dH,
            (up + down) * 0.5 + (2.0 * values - up2 - down2) * 0.25,
            (left + right + up + down) * 0.25,
        ),
    )
    even_rows = np.arange(h)[:, None] % 2 == 0
    even_cols = np.arange(w)[None, :] % 2 == 0
    r_sites = even_rows & even_cols
    b_sites = ~even_rows & ~even_cols
    g_sites = even_rows ^ even_cols
    g_even_odd = even_rows & ~even_cols
    g_odd_even = ~even_rows & even_cols
    measured = values
    red = np.where(r_sites, measured,
                   np.where(g_even_odd, (left + right) * 0.5,
                            np.where(g_odd_even, (up + down) * 0.5, diag)))
    blue = np.where(b_sites, measured,
                    np.where(g_even_odd, (up + down) * 0.5,
                             np.where(g_odd_even, (left + right) * 0.5, diag)))
    green = np.where(g_sites, measured, g_interp)
    if valid_mask is not None:
        valid = np.array(valid_mask, dtype=bool)
        red = np.where(valid, red, np.nan)
        green = np.where(valid, green, np.nan)
        blue = np.where(valid, blue, np.nan)
    return np.stack((red, green, blue), axis=-1).astype(np.float32, copy=False)


def debayer_any_pattern(
    mosaic: np.ndarray,
    pattern: str,
    valid_mask: np.ndarray | None = None,
    method: str = "bilinear",
) -> np.ndarray:
    """Debayer any Bayer pattern to RGB.

    Args:
        mosaic: 2D CFA mosaic (float32)
        pattern: 'RGGB', 'GRBG', 'BGGR', or 'GBRG'
        valid_mask: Optional mask of valid pixels

    Returns:
        RGB image (H, W, 3) float32
    """
    method = str(method).lower()
    if method == "vng":
        rggb = convert_pattern_to_rggb(mosaic, pattern)
        return debayer_rggb_vng(rggb, valid_mask)
    grbg = convert_pattern_to_grbg(mosaic, pattern)
    if method == "rcd":
        return debayer_grbg_rcd(grbg, valid_mask)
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
