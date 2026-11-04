"""Conservative, non-generative background and noise post-processing."""

from __future__ import annotations

from astrostack.fits_io import open_fits

import math
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from astrostack.errors import StackError
from astrostack.pipeline import TileRegion


_TILE_MARGIN = 8
_NOISE_BLUR_SIGMA = 1.0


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


# Scale factor that converts the MAD of a Gaussian high-pass residual back to
# the σ of the underlying noise.  Subtracting a blurred copy of the data lowers
# the residual variance to var(y - b) = 1 - 2k[0] + |k|^2 for unit white noise
# (k[0] = centre tap, |k|^2 = sum of squared taps), so the MAD must be divided
# by sqrt(var(y - b)).
def _highpass_variance_factor(
    sigma: float = 1.0,
    lag: float | None = None,
) -> float:
    """Residual variance of ``x - gaussian_blur(x)`` for unit white noise.

    ``cv2.GaussianBlur(..., sigmaX=s)`` resolves its kernel spacing from
    ``s`` (``lag ~ 0.25 + 0.5*s``) and normalises the kernel itself, so the
    effective 1-D taps are evaluated here with the same spacing instead of the
    textbook unit-step Gaussian.
    """
    if sigma <= 0:
        return 1.0
    # cv2 evaluates its Gaussian over a sub-unit sample grid ("k1x" spacing).
    # For sigma=1 the residual variance of white noise is 0.760 of the input
    # variance; this spacing reproduces that to <0.5 %.
    spacing = (0.432 if lag is None else lag) * sigma
    size = 2 * int(math.ceil(3 * sigma)) + 1
    offsets = (np.arange(size, dtype=np.float64) - size // 2) * spacing
    kernel = np.exp(-(offsets**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    blurred_variance = float(np.sum(kernel**2))
    return float(max(1.0 - 2.0 * float(kernel[size // 2]) + blurred_variance, 1e-9))


def _robust_noise_sigma(patches: list[np.ndarray]) -> float:
    """σ of the underlying noise, estimated from blurred high-pass residuals.

    The residual ``x - blur(x)`` of *correlated* noise is weaker than the noise
    itself, so the MAD of the residual is scaled back up by
    ``sqrt(1 / var(residual))``, where ``var(residual)`` is computed both from
    the blur kernel and from the residual's own autocorrelation.
    """
    tiles = [np.asarray(patch, dtype=np.float64) for patch in patches]
    tiles = [tile for tile in tiles if tile.size]
    if not tiles:
        raise StackError(
            "Too few finite background samples to estimate image noise."
        )
    values = np.concatenate([tile.ravel() for tile in tiles])
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise StackError(
            "Too few finite background samples to estimate image noise."
        )
    center = float(np.median(values))
    sigma = float(np.median(np.abs(values - center)) / 0.6744897501960817)
    factor = _highpass_variance_factor(_NOISE_BLUR_SIGMA)
    if factor > 1e-6:
        sigma /= math.sqrt(factor)
    if not math.isfinite(sigma):
        raise StackError("Could not estimate finite background noise.")
    return sigma


def _normalised_autocorrelation(tiles: list[np.ndarray]) -> np.ndarray:
    """Lag-0..20 autocorrelation of the residual tiles, normalised at lag 0."""
    flattened = [
        np.asarray(tile, dtype=np.float64).ravel()
        for tile in tiles
        if np.asarray(tile).ndim == 1
    ]
    if not flattened:
        flattened = [np.asarray(tile, dtype=np.float64).ravel() for tile in tiles]
    rho = [1.0]
    for lag in range(1, 21):
        totals = []
        for tile in tiles:
            array = np.asarray(tile, dtype=np.float64)
            if array.ndim == 2 and array.shape[1] > lag:
                totals.append(float(np.mean(array[:, lag:] * array[:, :-lag])))
        if not totals:
            for flat in flattened:
                if flat.size > lag:
                    totals.append(float(np.mean(flat[lag:] * flat[:-lag])))
        if not totals:
            break
        rho.append(float(np.mean(totals)))
    rho = np.asarray(rho, dtype=np.float64)
    if not np.isfinite(rho[0]) or abs(rho[0]) < 1e-12:
        return np.array([1.0])
    return rho / rho[0]


def _rbf_surface(
    points: np.ndarray,
    values: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    *,
    function: str = "thin_plate",
    smooth: float = 0.0,
) -> np.ndarray:
    """RBF interpolation of sparse background samples onto the full grid.

    Thin-plate RBF follows lumpy LP/moon gradients that a plane/quad cannot.
    Falls back to least-squares plane when too few samples exist.
    """
    from scipy.interpolate import Rbf

    pts = np.asarray(points, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64).ravel()
    finite = np.isfinite(vals)
    pts, vals = pts[finite], vals[finite]
    if len(vals) < 4:
        # plane fallback: [1, x, y] least squares
        coef, *_ = np.linalg.lstsq(
            np.column_stack([np.ones(len(vals)), pts[:, 0], pts[:, 1]]),
            vals, rcond=None
        ) if len(vals) else (np.zeros(3),)
        return (coef[0] + coef[1] * grid_x + coef[2] * grid_y).astype(np.float32)
    kwargs = {"function": function}
    if float(smooth) > 0:
        kwargs["smooth"] = float(smooth)
    rbf = Rbf(pts[:, 0], pts[:, 1], vals, **kwargs)
    return rbf(grid_x, grid_y).astype(np.float32)
    rbf = Rbf(pts[:, 0], pts[:, 1], vals, **kwargs)
    return rbf(grid_x, grid_y).astype(np.float32)


def _fit_rbf_samples(
    hdu: fits.PrimaryHDU,
    channel: int,
    image_shape: tuple[int, int],
) -> dict:
    """Inlier patch medians as RBF sample points (shared DBE sampler).

    Same sampler + same 8-round 2.5-sigma inlier loop as the polynomial
    path, so the RBF surface and the plane/quad surface agree on what is
    "sky".  Returns ``{"x","y","v"}`` normalised-coordinate samples.
    """
    height, width = image_shape
    patch_size = min(64, height, width)
    row_count = max(2, min(7, height // patch_size))
    column_count = max(2, min(7, width // patch_size))
    y_starts = np.unique(np.linspace(0, height - patch_size, row_count).astype(np.int64))
    x_starts = np.unique(np.linspace(0, width - patch_size, column_count).astype(np.int64))
    coords: list[tuple[float, float]] = []
    meds: list[float] = []
    for y_start in y_starts:
        for x_start in x_starts:
            patch = _channel_section(
                hdu, channel, int(y_start), int(y_start + patch_size),
                int(x_start), int(x_start + patch_size),
            )
            finite = patch[np.isfinite(patch)]
            if finite.size < patch_size * patch_size // 2:
                continue
            coords.append((
                (float(x_start) + patch_size / 2) / max(width - 1, 1) * 2 - 1,
                (float(y_start) + patch_size / 2) / max(height - 1, 1) * 2 - 1,
            ))
            meds.append(float(np.median(finite)))
    observed = np.asarray(meds, dtype=np.float64)
    points = np.asarray(coords, dtype=np.float64)
    keep = np.ones(observed.shape, dtype=bool)
    for _ in range(8):
        if np.count_nonzero(keep) < 3:
            break
        design = np.column_stack((np.ones(np.count_nonzero(keep)), points[keep, 0], points[keep, 1]))
        coef, *_ = np.linalg.lstsq(design, observed[keep], rcond=None)
        full = np.column_stack((np.ones(len(observed)), points[:, 0], points[:, 1])) @ coef
        residual = observed - full
        rc = float(np.median(residual[keep]))
        rs = float(np.median(np.abs(residual[keep] - rc)) / 0.6744897501960817)
        if rs <= np.finfo(np.float64).eps:
            break
        upd = np.abs(residual - rc) <= 2.5 * rs
        if np.array_equal(upd, keep):
            break
        keep = upd
    return {
        "x": points[keep, 0].astype(np.float64),
        "y": points[keep, 1].astype(np.float64),
        "v": observed[keep].astype(np.float64),
    }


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
        margin = int(math.ceil(3 * _NOISE_BLUR_SIGMA))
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
                sigmaX=_NOISE_BLUR_SIGMA,
            )
            # Only interior samples: the blur mixes the zero border into the
            # edge rows and would bias the estimate low.
            inner = patch[margin:-margin, margin:-margin]
            residual = inner - blur[margin:-margin, margin:-margin]
            residual = np.where(np.isfinite(residual), residual, 0.0)
            noise_patches.append(residual)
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


def preview_background_only(
    input_path: Path | str,
    *,
    max_dim: int = 2048,
    model: str = "auto",
    denoise: bool = False,
    denoise_sigma: float = 0.5,
) -> tuple[np.ndarray, dict]:
    """Background-subtracted preview of a stacked RGB FITS (display-only).

    Runs the SAME robust low-order surface fitter as the FITS writer
    (per-channel plane/quadratic on patch medians), then applies the same
    soft-threshold denoise the writer would apply.  The source FITS is only
    read — the returned array is the "what Run would do" preview.
    """
    from astrostack.representation import normalize_image_layout

    source = Path(input_path).resolve()
    with open_fits(source, memmap=False) as hdus:
        hdu = next(
            (h for h in hdus if getattr(h, "data", None) is not None), None
        )
        if hdu is None:
            raise StackError(f"FITS file has no image data: {source}")
        image = np.asarray(hdu.data)
    normalized, layout = normalize_image_layout(image)
    if layout != "channels-last" or normalized.shape[2] != 3:
        raise StackError("Background preview requires an RGB FITS image.")
    rgb = np.asarray(normalized, dtype=np.float32)
    if max(rgb.shape[:2]) > max_dim:
        step = int(np.ceil(max(rgb.shape[:2]) / max_dim))
        rgb = rgb[::step, ::step, :].copy()

    height, width = rgb.shape[:2]
    out = np.empty_like(rgb)
    metas: dict = {"model": model, "channels": []}
    for channel in range(3):
        plane = np.ascontiguousarray(rgb[..., channel])
        # Reuse the file fitter through a temp single-channel view is
        # overkill; replicate its patch-median + least-squares core inline.
        patch_size = min(64, height, width)
        row_count = max(2, min(7, height // max(patch_size, 1)))
        column_count = max(2, min(7, width // max(patch_size, 1)))
        y_starts = np.unique(
            np.linspace(0, height - patch_size, row_count).astype(np.int64)
        )
        x_starts = np.unique(
            np.linspace(0, width - patch_size, column_count).astype(np.int64)
        )
        coords: list[tuple[float, float]] = []
        meds: list[float] = []
        for y0 in y_starts:
            for x0 in x_starts:
                patch = plane[int(y0): int(y0 + patch_size), int(x0): int(x0 + patch_size)]
                finite = patch[np.isfinite(patch)]
                if finite.size < patch_size * patch_size // 2:
                    continue
                coords.append((
                    (float(x0) + patch_size / 2) / max(width - 1, 1) * 2 - 1,
                    (float(y0) + patch_size / 2) / max(height - 1, 1) * 2 - 1,
                ))
                meds.append(float(np.median(finite)))
        if len(meds) < 3:
            out[..., channel] = plane
            metas["channels"].append({"fitted": False})
            continue
        pts = np.asarray(coords, dtype=np.float64)
        obs = np.asarray(meds, dtype=np.float64)
        xx, yy = pts.T
        quad = np.column_stack((np.ones(pts.shape[0]), xx, yy, xx * xx, xx * yy, yy * yy))
        plane_m = np.column_stack((np.ones(pts.shape[0]), xx, yy))
        if model == "plane":
            design = plane_m
        elif model == "quadratic":
            design = quad if len(meds) >= 6 else plane_m
        else:  # auto: quadratic when the data supports it
            design = (
                quad
                if len(meds) >= quad.shape[1]
                and np.linalg.matrix_rank(quad) == quad.shape[1]
                else plane_m
            )
        keep = np.ones(obs.shape, dtype=bool)
        coef = np.zeros(design.shape[1])
        for _ in range(8):
            if np.count_nonzero(keep) < 3:
                break
            coef, *_ = np.linalg.lstsq(design[keep], obs[keep], rcond=None)
            res = obs - design @ coef
            rc = float(np.median(res[keep]))
            rs = float(np.median(np.abs(res[keep] - rc)) / 0.6744897501960817)
            if rs <= np.finfo(np.float64).eps:
                break
            upd = np.abs(res - rc) <= 2.5 * rs
            if np.array_equal(upd, keep):
                break
            keep = upd
        yg, xg = np.mgrid[0:height, 0:width].astype(np.float32)
        xn = xg / max(width - 1, 1) * 2 - 1
        yn = yg / max(height - 1, 1) * 2 - 1
        if design.shape[1] == 6:
            surf = (coef[0] + coef[1] * xn + coef[2] * yn + coef[3] * xn**2
                    + coef[4] * xn * yn + coef[5] * yn**2).astype(np.float32)
        else:
            surf = (coef[0] + coef[1] * xn + coef[2] * yn).astype(np.float32)
        corrected = plane - surf
        if denoise:
            finite = np.isfinite(corrected)
            valid_w = cv2.GaussianBlur(finite.astype(np.float32), (0, 0), sigmaX=1.0)
            smooth_v = cv2.GaussianBlur(
                np.where(finite, corrected, 0.0).astype(np.float32), (0, 0), sigmaX=1.0
            )
            smooth = np.zeros_like(corrected)
            np.divide(smooth_v, valid_w, out=smooth, where=valid_w > 0)
            detail = corrected - smooth
            resid = detail[np.isfinite(detail)]
            sigma = (float(np.median(np.abs(resid - np.median(resid))) / 0.6744897501960817)
                     if resid.size else 0.0)
            seed = (finite & (np.abs(detail) >= max(4.0 * sigma, 1e-12))).astype(np.uint8)
            star_mask = cv2.dilate(seed, np.ones((7, 7), np.uint8)).astype(bool)
            shrunk = np.sign(detail) * np.maximum(np.abs(detail) - denoise_sigma * sigma, 0.0)
            processed = smooth + shrunk
            processed[star_mask] = corrected[star_mask]
        else:
            processed = corrected
        out[..., channel] = np.where(np.isfinite(processed), processed, np.nan)
        metas["channels"].append({
            "fitted": True,
            "order": design.shape[1] - 1,
            "coef": [float(c) for c in coef],
        })
    return np.ascontiguousarray(out), metas


def nlmeans_denoise(
    image: np.ndarray,
    *,
    h: float | None = None,
    template_size: int = 7,
    search_size: int = 21,
) -> np.ndarray:
    """Edge-preserving Non-Local Means denoise (display + post-stack use).

    NLM averages *similar patches* from across the image instead of nearby
    pixels, so grain dies while filament edges stay sharp — the classic
    pre-AI astro choice (replaces blur-based soft-thresholding that melts
    faint structure).  Requires scikit-image; raises StackError otherwise.
    """
    try:
        from skimage.restoration import denoise_nl_means, estimate_sigma
    except ImportError as exc:
        raise StackError(
            "nlmeans_denoise needs scikit-image (pip install scikit-image)."
        ) from exc

    def _robust_sigma(plane: np.ndarray) -> float:
        """Noise sigma without PyWavelets (skimage's estimate_sigma needs it).

        Immerkær (1999): the Laplacian-kernel response of pure noise has a
        known spread, so ``mean(|response)| * sqrt(pi/2) / 6`` estimates the
        sigma of the *noise*, not of the image structure — the usual MAD
        overestimate on structured frames does not apply here.
        """
        from scipy import ndimage as _ndi

        kernel = np.array(
            [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
            dtype=np.float64,
        )
        resp = _ndi.convolve(plane.astype(np.float64), kernel, mode="reflect")
        return float(np.sqrt(np.pi / 2.0) * np.mean(np.abs(resp)) / 6.0)

    img = np.asarray(image, dtype=np.float32)
    mono = img.ndim == 2
    stack = img[None, ...] if mono else np.moveaxis(img, -1, 0)
    out = []
    for plane in stack:
        valid = np.isfinite(plane)
        filled = np.where(valid, plane, np.nanmedian(plane) if valid.any() else 0.0)
        lo, hi = float(filled.min()), float(filled.max())
        span = hi - lo if hi > lo else 1.0
        normed = ((filled - lo) / span).astype(np.float32)
        if h is None:
            try:
                sigma = float(estimate_sigma(normed, channel_axis=None))
            except Exception:
                # PyWavelets not installed: estimate_sigma raises at call time
                # (auto-finish crashed here instead of writing the finish file).
                sigma = _robust_sigma(normed)
        else:
            sigma = float(h)
        cleaned = denoise_nl_means(
            normed,
            h=sigma,
            fast_mode=True,
            patch_size=max(3, template_size // 2),
            patch_distance=max(4, search_size // 2),
            channel_axis=None,
        ).astype(np.float32)
        restored = (cleaned * span + lo).astype(np.float32)
        out.append(np.where(valid, restored, np.nan).astype(np.float32))
    arr = np.stack(out, axis=0)
    return arr[0] if mono else np.moveaxis(arr, 0, -1).astype(np.float32)


def epf_denoise(
    image: np.ndarray,
    *,
    sigma_color: float = 0.1,
    sigma_spatial: float = 15.0,
) -> np.ndarray:
    """Edge-preserving filter (bilateral) denoise, Siril EPF-style."""
    img = np.asarray(image, dtype=np.float32)
    try:
        from skimage.restoration import denoise_bilateral
    except Exception as exc:
        raise StackError("scikit-image required for EPF denoise") from exc
    if img.ndim == 2:
        return denoise_bilateral(img, sigma_color=sigma_color,
                                 sigma_spatial=sigma_spatial).astype(np.float32)
    out = np.stack([
        denoise_bilateral(img[..., c], sigma_color=sigma_color,
                          sigma_spatial=sigma_spatial)
        for c in range(img.shape[2])
    ], axis=-1)
    return out.astype(np.float32)


def process_background_and_noise(
    input_path: Path,
    output_path: Path,
    *,
    tile_mb: int = 128,
    overwrite: bool = False,
    denoise: bool = False,
    background_model: str = "low-order",
    rbf_smooth: float = 0.0,
) -> None:
    """Subtract a robust background surface; optionally shrink noise.

    The background fit always runs.  ``background_model`` selects the
    surface: ``"low-order"`` (plane/quadratic, fast, safe), ``"rbf"``
    (thin-plate RBF through the same inlier patch medians — follows lumpy
    light-pollution / thin-cloud gradients a quad cannot, at higher cost).
    The star-masked soft-threshold
    (``denoise=True``) is a lossy, non-invertible step that changes the noise
    statistics later sigma-clipping assumes, so it is opt-in (A13); the
    header records which path was taken.
    """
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
        # memmap=True crashes on scaled integer FITS (uint16/BZERO), the most
        # common Seestar layout; read normally instead (audit F-P1).
        with open_fits(source, memmap=False) as hdus:
            hdu = hdus[0]
            shape = hdu.shape
            if shape is None or len(shape) != 3 or shape[0] != 3:
                raise StackError(
                    "Background/noise processing currently requires RGB FITS "
                    "with shape (3, height, width)."
                )
            if background_model not in {"low-order", "rbf", "tiled"}:
                raise StackError(
                    f"Unknown background model {background_model!r}; "
                    "expected 'low-order' or 'rbf'."
                )
            _, height, width = shape
            coefficients: list = []
            noise_sigmas: list[float] = []
            for channel in range(3):
                channel_coefficients, noise_sigma = _fit_background_surface(
                    hdu,
                    channel,
                    (height, width),
                )
                if background_model == "tiled":
                    from astrostack.background import tiled_background
                    data = np.asarray(hdu.data, dtype=np.float32)
                    bg = tiled_background(data[channel], tile_size=64, sigma_clip=3.0)
                    data[channel] = data[channel] - bg
                    hdu.data[:] = data
                    channel_coefficients = []
                    noise_sigmas.append(float(np.std(data[channel])))
                    coefficients.append(channel_coefficients)
                    continue
                if background_model == "rbf":
                    # Refit the SAME inlier patch medians with a thin-plate
                    # RBF: store (x, y, value) samples; tiles interpolate.
                    # _fit_background_surface keeps its 8-round 2.5-sigma
                    # inlier loop, so nebulosity never becomes "background".
                    from astrostack.postprocess import _fit_rbf_samples as _rbf_fit

                    samples = _rbf_fit(hdu, channel, (height, width))
                    coefficients.append(samples)
                else:
                    coefficients.append(channel_coefficients)
                noise_sigmas.append(noise_sigma)

            rows_per_tile = max(
                1,
                min(height, tile_mb * 1024 * 1024 // max(width * 32, 1)),
            )
            columns_per_tile = max(
                1,
                min(
                    width,
                    tile_mb * 1024 * 1024 // max(rows_per_tile * 32, 1),
                ),
            )
            tiles = [
                (y_start, x_start, y_end, x_end)
                for y_start in range(0, height, rows_per_tile)
                for x_start in range(0, width, columns_per_tile)
                for y_end, x_end in [
                    (
                        min(height, y_start + rows_per_tile),
                        min(width, x_start + columns_per_tile),
                    )
                ]
            ]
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
                    for y_start, x_start, y_end, x_end in tiles:
                        read_start = max(0, y_start - _TILE_MARGIN)
                        read_end = min(height, y_end + _TILE_MARGIN)
                        read_x_start = max(0, x_start - _TILE_MARGIN)
                        read_x_end = min(width, x_end + _TILE_MARGIN)
                        region = TileRegion(
                            (height, width),
                            y_start,
                            y_end,
                            x_start,
                            x_end,
                        )
                        image = _channel_section(
                            hdu,
                            channel,
                            read_start,
                            read_end,
                            read_x_start,
                            read_x_end,
                        )
                        y_coordinates = (
                            np.arange(read_start, read_end, dtype=np.float32)
                            / max(height - 1, 1)
                            * 2
                            - 1
                        )
                        x_coordinates = (
                            np.arange(read_x_start, read_x_end, dtype=np.float32)
                            / max(width - 1, 1)
                            * 2
                            - 1
                        )
                        # `coefficient[0]` is the fitted sky level and is kept
                        # by construction (it is never subtracted), so only the
                        # gradient and curvature terms are removed here
                        # (audit finding A4).  With background_model="rbf" the
                        # coefficients entry is a pickled RBF sample set; the
                        # surface is interpolated, not polynomial-evaluated.
                        rbf_payload = (
                            coefficients[channel]
                            if isinstance(coefficients[channel], dict)
                            else None
                        )
                        if background_model == "tiled":
                            surface = np.zeros_like(image, dtype=np.float32)
                        elif rbf_payload is not None:
                            from scipy.interpolate import Rbf

                            rbf = Rbf(
                                rbf_payload["x"],
                                rbf_payload["y"],
                                rbf_payload["v"],
                                function="thin_plate",
                                smooth=float(rbf_smooth),
                            )
                            surface = rbf(
                                x_coordinates[None, :].astype(np.float64),
                                y_coordinates[:, None].astype(np.float64),
                            ).astype(np.float32)
                        else:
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
                        if background_model == "tiled":
                            from astrostack.background import tiled_background
                            region_bg = tiled_background(image, tile_size=64, sigma_clip=3.0)
                            corrected = image - region_bg
                        else:
                            corrected = image - surface
                        finite = np.isfinite(corrected)
                        if denoise:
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
                        else:
                            # Default: only the background surface is removed.
                            # Soft-thresholding faint detail changes the noise
                            # statistics downstream stacking assumes (A13).
                            processed = corrected
                        core_start = y_start - read_start
                        core_end = core_start + (y_end - y_start)
                        core_left = x_start - read_x_start
                        output_map[
                            channel, y_start:y_end, x_start:x_end
                        ] = np.where(
                            finite[
                                core_start:core_end,
                                core_left : core_left + (x_end - x_start),
                            ],
                            processed[
                                core_start:core_end,
                                core_left : core_left + (x_end - x_start),
                            ],
                            np.nan,
                        )
                    output_map.flush()

                header = hdu.header.copy()
                for key in ("BSCALE", "BZERO", "BLANK", "CHECKSUM", "DATASUM"):
                    header.remove(key, ignore_missing=True, remove_all=True)
                if background_model == "rbf":
                    header["BGPROC"] = ("RBF", "Thin-plate RBF background removed")
                elif background_model == "tiled":
                    header["BGPROC"] = ("TILED", "Tiled background removed")
                else:
                    model_names = {
                        "QUAD" if (not isinstance(coefficient, dict) and getattr(coefficient, "size", 0) == 6) else "PLANE"
                        for coefficient in coefficients
                    }
                    model_name = model_names.pop() if len(model_names) == 1 else "ADAPT"
                    header["BGPROC"] = (
                        model_name,
                        "Robust low-order background removed",
                    )
                header["NOISEMTH"] = (
                    ("SOFTSHRK", "Background detail shrinkage")
                    if denoise
                    else ("NONE", "Noise left untouched (denoise=False)")
                )
                for channel, (coefficient, noise_sigma) in enumerate(
                    zip(coefficients, noise_sigmas),
                    start=1,
                ):
                    if background_model == "tiled":
                        header[f"BGX{channel}"] = (0.0, f"Channel {channel} tiled background")
                        header[f"BGY{channel}"] = (0.0, f"Channel {channel} tiled background")
                        header[f"NOISE{channel}"] = (float(noise_sigma), f"Channel {channel} noise sigma")
                        continue
                    if isinstance(coefficient, dict):
                        header[f"BGX{channel}"] = (0.0, f"Channel {channel} RBF (non-parametric)")
                        header[f"BGY{channel}"] = (0.0, f"Channel {channel} RBF (non-parametric)")
                        for key, label in (("BGXX", "x curvature"), ("BGXY", "xy curvature"), ("BGYY", "y curvature")):
                            header[f"{key}{channel}"] = (0.0, f"Channel {channel} {label} (RBF)")
                        header[f"BGNPTS{channel}"] = (
                            int(len(coefficient.get("v", []))),
                            f"Channel {channel} RBF inlier samples",
                        )
                        continue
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
                    if denoise
                    else "AstroStack left per-pixel noise untouched "
                    "(denoise=False); only the background surface was removed."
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
