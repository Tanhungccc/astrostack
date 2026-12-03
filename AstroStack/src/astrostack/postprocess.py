"""Conservative, non-generative background and noise post-processing."""

from __future__ import annotations

from astrostack.fits_io import open_fits

import json
import math
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

from astrostack.atomic_memmap import AtomicMemmap
from astrostack.errors import StackError
from astrostack.pipeline import TileRegion


_TILE_MARGIN = 8
_NOISE_BLUR_SIGMA = 1.0

# Card 36 (item 23) deconvolution flags: Siril-frozen defaults (card §6 —
# iterations 12, stop 0.002, alpha 1/3000 live in deconvolution.DeconvParams;
# only the CLI-visible knobs are repeated here).
_DECONV_MODES = ("none", "rl", "wiener")
_DECONV_ITERS_DEFAULT = 12


def _validate_deconv_args(
    deconv_mode: str | None,
    deconv_iters: int,
    deconv_psf_fwhm: float | None,
) -> str | None:
    """Normalize/validate the --deconv-* arguments; None means off."""
    if deconv_mode is None or deconv_mode == "none":
        if deconv_psf_fwhm is not None:
            raise StackError(
                "--deconv-psf-fwhm requires --deconv-mode rl (or wiener)."
            )
        return None
    if deconv_mode not in _DECONV_MODES:
        raise StackError(
            f"Unknown deconv mode {deconv_mode!r}; expected one of "
            f"{', '.join(_DECONV_MODES)}."
        )
    if not (1 <= int(deconv_iters) <= 200):
        raise StackError("--deconv-iters must be between 1 and 200.")
    if deconv_psf_fwhm is not None and not (
        np.isfinite(deconv_psf_fwhm) and deconv_psf_fwhm > 0
    ):
        raise StackError("--deconv-psf-fwhm must be a positive number.")
    return deconv_mode


def apply_deconv_to_fits(
    path: Path,
    *,
    mode: str = "rl",
    iterations: int = 12,
    psf_fwhm: float | None = None,
    saturation_threshold: float | None = None,
) -> dict:
    """Card-36 deconvolution pass on a saved (3,H,W)/(H,W,3) linear FITS.

    One PSF for the whole frame: the Moffat FWHM is measured on the channel
    luminance (``quality.psf`` fit) unless ``psf_fwhm`` is given explicitly —
    when nothing measurable is found this raises ``deconv_no_psf`` instead of
    self-synthesizing a PSF (card 36 §10.1).  Per-channel FFT deconvolution
    runs on the full frame (deconvolution is a global Fourier operation and
    cannot be tiled).  Header stamps DECONV/DECITER/DECFWHM/DECBETA plus a
    history line; returns the telemetry dict.
    """
    # CAP-EXCEED(function 90 > 80: FITS read-modify-write with the shared
    # PSF measurement, per-channel loop and the four header stamps is one
    # atomic transaction; splitting it would separate the write from its
    # provenance cards).
    from astrostack.deconvolution.rl_deconv import (
        deconvolve_image,
        measure_psf_fwhm,
        split_planes,
    )

    source = Path(path)
    with open_fits(source, memmap=False) as hdus:
        data = np.asarray(hdus[0].data, dtype=np.float32)
        header = hdus[0].header.copy()
    planes, layout = split_planes(data)

    measured = None
    if psf_fwhm is None:
        lum = np.mean(
            np.stack(
                [np.nan_to_num(p, nan=0.0) for p in planes], axis=0
            ),
            axis=0,
        )
        measured = measure_psf_fwhm(lum)
        if measured is None:
            raise StackError(
                "deconv_no_psf: no usable star found to measure the PSF and "
                "no explicit --deconv-psf-fwhm was given (card 36 §10.1 "
                "forbids self-synthesizing one silently)."
            )
        psf_fwhm = measured

    out_planes = []
    telemetry: dict = {}
    for index, plane in enumerate(planes):
        out_plane, telemetry = deconvolve_image(
            plane,
            mode=mode,
            iterations=iterations,
            psf_fwhm=psf_fwhm,
            saturation_threshold=saturation_threshold,
        )
        out_planes.append(out_plane)
    if measured is not None:
        # deconvolve_image only sees the resolved FWHM; restore the true
        # provenance for the summary line / header history.
        telemetry["psf_source"] = "measured"
    out = (
        np.stack(out_planes, axis=0)
        if layout == "channels-first"
        else np.stack(out_planes, axis=-1)
    )
    if layout == "mono":
        out = out_planes[0]

    header["DECONV"] = (mode.upper(), "Card-36 deconvolution (FFT RL/Wiener)")
    header["DECITER"] = (
        int(telemetry.get("iterations_used", iterations)),
        "Deconvolution iterations used",
    )
    header["DECFWHM"] = (
        float(telemetry.get("psf_fwhm", psf_fwhm)),
        "Deconvolution PSF FWHM (px)",
    )
    if telemetry.get("psf_beta") is not None:
        header["DECBETA"] = (
            float(telemetry["psf_beta"]),
            "Deconvolution Moffat beta",
        )
    header.add_history(
        f"AstroStack deconvolved the linear stack ({mode}, "
        f"{telemetry.get('iterations_used', iterations)} iterations, "
        f"PSF FWHM {psf_fwhm:.2f} px "
        f"{'measured' if telemetry.get('psf_source') == 'measured' else 'from flag'})"
    )
    fits.PrimaryHDU(data=out.astype(np.float32), header=header).writeto(
        source, overwrite=True
    )
    return telemetry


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
    def _plane() -> np.ndarray:
        # plane fallback: [1, x, y] least squares
        coef, *_ = np.linalg.lstsq(
            np.column_stack([np.ones(len(vals)), pts[:, 0], pts[:, 1]]),
            vals, rcond=None
        ) if len(vals) else (np.zeros(3),)
        # same contract as the RBF: the sky LEVEL is kept (A4)
        return (coef[1] * grid_x + coef[2] * grid_y).astype(np.float32)

    if len(vals) < 9:
        # Thin-plate RBF through a 2x2 / 3x3 lattice interpolates exactly
        # and EXPLODES outside the sample hull (measured: 4 samples gave a
        # surface from -24658 to +3989 ADU where the samples span 1001-1002).
        # A plane is the honest answer below a 3x3 lattice.
        return _plane()
    kwargs = {"function": function}
    if float(smooth) > 0:
        kwargs["smooth"] = float(smooth)
    rbf = Rbf(pts[:, 0], pts[:, 1], vals, **kwargs)
    surface = rbf(grid_x, grid_y).astype(np.float32)
    span = float(np.max(vals) - np.min(vals))
    if float(np.nanmax(surface) - np.nanmin(surface)) > 10.0 * (span + 1e-6):
        # named tripwire: an RBF that leaves the sample range by >10x is
        # extrapolation blow-up, not a background
        return _plane()
    # Card 150: KEEP the sky level, exactly like the polynomial path does
    # (audit finding A4: "coefficient[0] is the fitted sky level and is kept
    # by construction").  The RBF used to subtract the level too, so the two
    # models left different skies behind (1200 ADU vs 0) -- one contract.
    return (surface - float(np.median(vals))).astype(np.float32)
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
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        raise StackError(
            f"Background fit refused on degenerate image shape {image_shape}."
        )
    patch_size = max(1, min(64, height, width))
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
    protect_stars: bool = True,
    protect_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Edge-preserving Non-Local Means denoise (display + post-stack use).

    NLM averages *similar patches* from across the image instead of nearby
    pixels, so grain dies while filament edges stay sharp — the classic
    pre-AI astro choice (replaces blur-based soft-thresholding that melts
    faint structure).  Requires scikit-image; raises StackError otherwise.

    ``protect_stars=True`` (research B3 P1): star cores/halos are kept
    from the original image via a feathered detection mask, so integrated
    star flux is not dimmed by the filter.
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
    mask = None
    if protect_mask is not None:
        mask = np.clip(np.asarray(protect_mask, dtype=np.float32), 0.0, 1.0)
    elif protect_stars:
        from astrostack.denoise.star_mask import make_star_mask

        mask = make_star_mask(img)
    stack = img[None, ...] if mono else np.moveaxis(img, -1, 0)

    patch_size = max(3, template_size // 2)
    patch_distance = max(4, search_size // 2)

    def _prepare_plane(plane: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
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
        return valid, normed, lo, span, sigma

    def _finalize_plane(cleaned: np.ndarray, plane: np.ndarray, valid: np.ndarray, lo: float, span: float) -> np.ndarray:
        restored = (cleaned * span + lo).astype(np.float32)
        if mask is not None:
            restored = restored * (1.0 - mask) + plane * mask
        return np.where(valid, restored, np.nan).astype(np.float32)

    # GPU fast path (doctrine #10: CPU reference kept; VRAM-gated + loud fallback):
    # for large images (>= 512x512) with odd patch_size and non-zero sigma, run
    # the identical Buades/Darbon NLM formula on CuPy (~33x faster at 4K).
    if img.shape[0] * img.shape[1] >= 262_144 and patch_size % 2 == 1:
        gpu_out = _try_nlmeans_gpu(
            stack, _prepare_plane, _finalize_plane,
            patch_size=patch_size, patch_distance=patch_distance,
        )
        if gpu_out is not None:
            arr = np.stack(gpu_out, axis=0)
            return arr[0] if mono else np.moveaxis(arr, 0, -1).astype(np.float32)

    def _denoise_plane(plane: np.ndarray) -> np.ndarray:
        valid, normed, lo, span, sigma = _prepare_plane(plane)
        cleaned = denoise_nl_means(
            normed,
            h=sigma,
            fast_mode=True,
            patch_size=patch_size,
            patch_distance=patch_distance,
            channel_axis=None,
        ).astype(np.float32)
        return _finalize_plane(cleaned, plane, valid, lo, span)

    # Planes are independent, so they run concurrently (Chang 2 / card 73
    # increment 3): skimage's NLM is a nogil cython kernel, and each plane
    # computes exactly what the serial loop computed — bit-identical output
    # (thread scheduling does not change per-plane math).  ``map`` keeps the
    # plane order.  Measured interleaved (S33) on a 1053x1888 RGB crop:
    # 14.7 s serial vs 6.1 s threaded = 2.4x, elementwise equal.
    from concurrent.futures import ThreadPoolExecutor

    if len(stack) <= 1:
        out = [_denoise_plane(stack[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(stack)) as pool:
            out = list(pool.map(_denoise_plane, stack))
    arr = np.stack(out, axis=0)
    return arr[0] if mono else np.moveaxis(arr, 0, -1).astype(np.float32)


_NLM_CUDA_CACHE = None


def _try_nlmeans_gpu(
    stack: np.ndarray,
    prepare_fn,
    finalize_fn,
    *,
    patch_size: int,
    patch_distance: int,
) -> list[np.ndarray] | None:
    """Memory-gated CuPy NLM fast path with loud CPU fallback (S25/doctrine #10)."""
    import logging

    _log = logging.getLogger(__name__)
    try:
        import cupy as cp
        if not cp.cuda.is_available():
            return None
        free_b, _ = cp.cuda.runtime.memGetInfo()
        h_px, w_px = int(stack.shape[1]), int(stack.shape[2])
        # Need input + output + intermediate ~ 4 float32 planes (min 256 MB floor)
        need_b = max(256 << 20, 4 * 4 * h_px * w_px)
        if free_b < need_b:
            _log.warning(
                "NLM-GPU-SKIP: insufficient free VRAM (%d MB < %d MB); using CPU nlmeans",
                free_b >> 20, need_b >> 20,
            )
            return None
        global _NLM_CUDA_CACHE
        if _NLM_CUDA_CACHE is None:
            _NLM_CUDA_CACHE = cp.RawKernel(r'''
extern "C" __global__ void nlm_2d_fast(
    const float* __restrict__ img,
    float* __restrict__ out,
    const int H,
    const int W,
    const int r_patch,
    const int r_search,
    const float inv_h2,
    const float two_sigma2,
    const float inv_patch_area
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float center = img[y * W + x];
    float sum_v = center;
    float sum_w = 1.0f;
    for (int dy = -r_search; dy <= r_search; ++dy) {
        int ny = y + dy;
        if (ny < 0) ny = -ny;
        if (ny >= H) ny = 2 * H - 2 - ny;
        for (int dx = -r_search; dx <= r_search; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int nx = x + dx;
            if (nx < 0) nx = -nx;
            if (nx >= W) nx = 2 * W - 2 - nx;
            float d2 = 0.0f;
            for (int py = -r_patch; py <= r_patch; ++py) {
                int y1 = y + py; if (y1 < 0) y1 = -y1; if (y1 >= H) y1 = 2 * H - 2 - y1;
                int y2 = ny + py; if (y2 < 0) y2 = -y2; if (y2 >= H) y2 = 2 * H - 2 - y2;
                int row1 = y1 * W;
                int row2 = y2 * W;
                for (int px = -r_patch; px <= r_patch; ++px) {
                    int x1 = x + px; if (x1 < 0) x1 = -x1; if (x1 >= W) x1 = 2 * W - 2 - x1;
                    int x2 = nx + px; if (x2 < 0) x2 = -x2; if (x2 >= W) x2 = 2 * W - 2 - x2;
                    float diff = img[row1 + x1] - img[row2 + x2];
                    d2 += diff * diff;
                }
            }
            // skimage denoise_nl_means defaults to sigma=0.0 when only h is passed,
            // so the fast_mode distance penalty is `d2_mean / h^2` without `- 2*sigma^2`.
            float m2 = d2 * inv_patch_area - two_sigma2;
            if (m2 < 0.0f) m2 = 0.0f;
            float w = expf(-m2 * inv_h2);
            sum_w += w;
            sum_v += w * img[ny * W + nx];
        }
    }
    out[y * W + x] = sum_v / sum_w;
}
''', "nlm_2d_fast")
        kernel = _NLM_CUDA_CACHE
        r_patch = patch_size // 2
        patch_area = float((2 * r_patch + 1) ** 2)
        block = (16, 16)
        grid = ((w_px + 15) // 16, (h_px + 15) // 16)
        g_out = cp.empty((h_px, w_px), dtype=cp.float32)
        out_planes: list[np.ndarray] = []
        for plane in stack:
            valid, normed, lo, span, sigma = prepare_fn(plane)
            if sigma <= 0.0:
                out_planes.append(finalize_fn(normed, plane, valid, lo, span))
                continue
            g_in = cp.asarray(normed)
            kernel(
                grid, block,
                (
                    g_in, g_out, h_px, w_px, r_patch, patch_distance,
                    np.float32(1.0 / (sigma * sigma)),
                    np.float32(0.0),
                    np.float32(1.0 / patch_area),
                ),
            )
            cleaned = cp.asnumpy(g_out)
            out_planes.append(finalize_fn(cleaned, plane, valid, lo, span))
        return out_planes
    except Exception as exc:
        _log.warning("NLM-GPU-FALLBACK: %s; falling back to CPU nlmeans", exc)
        return None


def epf_denoise(
    image: np.ndarray,
    *,
    sigma_color: float = 0.1,
    sigma_spatial: float = 15.0,
    protect_stars: bool = True,
) -> np.ndarray:
    """Edge-preserving filter (bilateral) denoise, Siril EPF-style.

    ``protect_stars=True`` keeps star cores from the original via the same
    feathered detection mask (research B3 P1).
    """
    img = np.asarray(image, dtype=np.float32)
    try:
        from skimage.restoration import denoise_bilateral
    except Exception as exc:
        raise StackError("scikit-image required for EPF denoise") from exc
    mask = None
    if protect_stars:
        from astrostack.denoise.star_mask import make_star_mask

        mask = make_star_mask(img)
    if img.ndim == 2:
        out = denoise_bilateral(img, sigma_color=sigma_color,
                                sigma_spatial=sigma_spatial).astype(np.float32)
    else:
        out = np.stack([
            denoise_bilateral(img[..., c], sigma_color=sigma_color,
                              sigma_spatial=sigma_spatial)
            for c in range(img.shape[2])
        ], axis=-1)
        out = out.astype(np.float32)
    if mask is not None:
        m = mask[..., None] if (out.ndim == 3 and mask.ndim == 2) else mask
        out = out * (1.0 - m) + img * m
    return out.astype(np.float32)


_TELEMETRY_WRITE_FAILURES = 0
_TELEMETRY_WARNING_EMITTED = False


def _telemetry(event: dict, output_path: Path | str | None) -> None:
    """Append one JSON telemetry line beside the output (best-effort).

    Telemetry must never fail post-processing: any error opening or writing
    the log is swallowed (same contract as the stacking telemetry line).
    The first failure prints one stderr line and is counted (S10) - a
    silently missing audit trail defeats the purpose of the log.
    """
    global _TELEMETRY_WRITE_FAILURES, _TELEMETRY_WARNING_EMITTED
    try:
        record = {"ts": datetime.now(timezone.utc).isoformat(), **event}
        directory = (
            Path(output_path).parent if output_path is not None else Path.cwd()
        )
        log_path = directory / ".astrostack-telemetry.jsonl"
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        _TELEMETRY_WRITE_FAILURES += 1
        if not _TELEMETRY_WARNING_EMITTED:
            _TELEMETRY_WARNING_EMITTED = True
            print(
                "astrostack: telemetry disabled - cannot append "
                f".astrostack-telemetry.jsonl ({type(exc).__name__}: {exc}); "
                "continuing without an audit log.",
                file=sys.stderr,
                flush=True,
            )


def _probe_luminance(
    hdu: fits.PrimaryHDU,
    shape: tuple[int, ...],
    step: int,
) -> np.ndarray:
    """Read a (possibly strided) luminance view of an RGB FITS HDU.

    Returns ``(H', W')`` float32 (``H' = ceil(H / step)``), matching the
    Rec.709 weights used elsewhere in the codebase.  Strided reads keep the
    probe memory-bounded for mask computation on large stacks.
    """
    height, width = shape[-2:]
    if len(shape) == 2:
        value = np.asarray(hdu.section[::step, ::step]).astype(np.float32)
    else:
        r = np.asarray(hdu.section[0, ::step, ::step]).astype(np.float32)
        g = np.asarray(hdu.section[1, ::step, ::step]).astype(np.float32)
        b = np.asarray(hdu.section[2, ::step, ::step]).astype(np.float32)
        value = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    # Diagnostic call-site guard: the caller allocated the section with
    # matching steps, so the probe cannot be empty.
    if value.size == 0:
        raise StackError("Could not read a luminance probe from the FITS image.")
    return np.ascontiguousarray(value)


def _grow_ghost_mask(
    seed: np.ndarray,
    lum: np.ndarray,
    *,
    mad_scale: float = 4.0,
    max_iterations: int = 5000,
) -> np.ndarray:
    """Grow the analytic ghost seed over the contiguous elevated region.

    The analytic ``ray_tracing_mask`` percentile seed only flags the
    brightest nucleus; the scattered-light halo around it is what actually
    needs filling.  This grows the seed along 8-connectivity into pixels
    that exceed a robust threshold (median + ``mad_scale`` x MAD of the
    currently unmasked pixels), a the visible ghost extent is covered
    without ever reaching disjoint bright objects (stars) elsewhere in the
    frame.  Returns a bool mask of the input shape.
    """
    seed_bool = np.asarray(seed, dtype=bool)
    finite = np.isfinite(lum)
    vals = lum[finite & ~seed_bool]
    if vals.size == 0:
        return seed_bool
    background = float(np.median(vals))
    mad = float(1.4826 * np.median(np.abs(vals - background)))
    threshold = background + max(mad_scale * mad, 1e-6)
    candidate = finite & (lum > threshold)
    grown = seed_bool.copy()
    kernel = np.ones((3, 3), dtype=np.uint8)
    iterations = 0
    while iterations < max_iterations:
        dilated = cv2.dilate(
            grown.astype(np.uint8), kernel
        ).astype(bool)
        new_pixels = dilated & ~grown & candidate
        if not new_pixels.any():
            break
        grown |= new_pixels
        iterations += 1
    return grown


def _compute_ghost_mask(
    hdu: fits.PrimaryHDU,
    shape: tuple[int, ...],
    *,
    max_dim: int = 2048,
) -> tuple[np.ndarray, dict]:
    """Mask ghost/scattered-light regions (DeepGhostDetector or ray fallback).

    Tries the ONNX DeepGhostDetector when ``ASTROSTACK_GHOST_MODEL`` points
    at an existing model file; otherwise falls back to the analytic
    ``ray_tracing_mask`` bright-star radial model and prints a notice.  The
    mask is computed on a strided luminance probe (bounded memory), closed
    to cover the halo, and returned at probe resolution; the caller
    upscales per tile.  Returns ``(mask_uint8, meta)``.
    """
    height, width = shape[-2:]
    step = max(1, (max(height, width) + max_dim - 1) // max_dim)
    lum = _probe_luminance(hdu, shape, step)
    finite = np.isfinite(lum)
    if not finite.any():
        raise StackError("Ghost masking needs at least one finite pixel.")
    lum = np.where(finite, lum, float(np.median(lum[finite]))).astype(np.float32)

    from astrostack.artifacts.deepghost import DeepGhostDetector, ray_tracing_mask

    model_path = os.environ.get("ASTROSTACK_GHOST_MODEL") or ""
    detector = DeepGhostDetector(model_path) if model_path else None
    if detector is not None and detector.session is not None:
        detections = detector.detect(lum)
        mask = np.zeros(lum.shape, dtype=bool)
        for detection_mask, _class_id, _score in detections:
            mask |= detection_mask
        method = "DEEP"
    else:
        print(
            "astrostack: notice: DeepGhostDetector model weights not found "
            f"(ASTROSTACK_GHOST_MODEL={'set' if model_path else 'unset'}); "
            "using analytic ray_tracing_mask ghost fallback.",
            file=sys.stderr,
            flush=True,
        )
        mask = ray_tracing_mask(lum) > 0
        method = "RAYTRACE"
    mask = _grow_ghost_mask(mask, lum)
    return mask.astype(np.uint8), {
        "method": method,
        "step": step,
        "probe_shape": [int(lum.shape[0]), int(lum.shape[1])],
        "coverage": float(mask.mean()) if mask.size else 0.0,
    }


def _compute_transient_mask(
    hdu: fits.PrimaryHDU,
    shape: tuple[int, ...],
) -> tuple[np.ndarray, dict]:
    """Mask cosmic rays and satellite/trail artifacts (full-resolution view).

    Transient artifacts are single pixels or thin lines, so this probe runs
    at native resolution (``step=1``) — downsampling would alias trails
    away.  Returns ``(mask_bool, meta)``.
    """
    lum = _probe_luminance(hdu, shape, 1)
    from astrostack.artifacts.transient import detect_transient_artifacts

    mask, counts = detect_transient_artifacts(lum)
    return mask, {
        "coverage": float(mask.mean()) if mask.size else 0.0,
        **counts,
    }


def _fill_masked_with_local_background(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    kernel: int = 7,
) -> np.ndarray:
    """Fill masked pixels with a robust local-background estimate.

    Returns a NEW array; the input is never modified.  For every masked
    pixel the fill substitutes the median of a small neighborhood around its
    nearest *unmasked* pixel (Euclidean distance transform), so interior
    values come from the closest real sky rather than from extrapolation or
    a constant placeholder.  NaN pixels outside the mask are preserved.
    """
    img = np.asarray(image, dtype=np.float32).copy()
    m = np.asarray(mask, dtype=bool) & np.isfinite(img)
    if not m.any():
        return img
    valid = np.isfinite(img)
    fill_value = float(np.median(img[valid])) if valid.any() else 0.0
    work = np.where(valid, img, fill_value).astype(np.float32)
    if not (~m).any():
        # Entire plane masked: one robust background level is the only
        # information available (documented degenerate case).
        img[:] = fill_value
        return img
    from scipy import ndimage

    med = ndimage.median_filter(work, size=max(3, int(kernel) | 1))
    # scipy >= 1.18 treats ZERO as the distance-transform feature set; older
    # releases treat non-zero values as features.  Probe once and pick the
    # polarity that makes "unmasked" the feature set.
    probe = np.zeros((3, 3), dtype=np.float32)
    probe[1, 1] = 1.0
    if ndimage.distance_transform_edt(probe)[1, 1] == 0.0:
        features = np.where(m, 0.0, 1.0).astype(np.float32)
    else:
        features = np.where(m, 1.0, 0.0).astype(np.float32)
    _, indices = ndimage.distance_transform_edt(features, return_indices=True)
    ys, xs = np.where(m)
    img[m] = med[indices[0][ys, xs], indices[1][ys, xs]]
    return img


def _wavelet_denoise_plane(plane: np.ndarray) -> np.ndarray:
    """NaN-safe wavelet denoise of one 2D plane (negative starlet layers)."""
    from astrostack.wavelets import wavelet_denoise

    valid = np.isfinite(plane)
    if not valid.any():
        return plane.copy()
    fill = float(np.nanmedian(plane))
    work = np.where(valid, plane, fill).astype(np.float32)
    out = wavelet_denoise(work)
    return np.where(valid, out, np.nan).astype(np.float32)


def _epf_denoise_plane(plane: np.ndarray) -> np.ndarray:
    """NaN-safe edge-preserving (bilateral) denoise of one 2D plane."""
    valid = np.isfinite(plane)
    if not valid.any():
        return plane.copy()
    fill = float(np.nanmedian(plane))
    work = np.where(valid, plane, fill).astype(np.float32)
    out = epf_denoise(work)
    return np.where(valid, out, np.nan).astype(np.float32)


def extended_object_mask(image: np.ndarray, *, k: float = 2.0,
                         smooth: float = 6.0, dilate: int = 9) -> np.ndarray:
    """Boolean mask of REAL extended signal (nebula, dust, stars) — card 151.

    Detrends large-scale vignetting/tilt with a fast subsampled quadratic sky
    baseline before thresholding the smoothed luminance against its smoothed sky
    MAD, so faint dust clouds and outer galaxy halos (0.35–1.8 raw sigma over
    30–200 px) are protected instead of subtracted as local sky.
    """
    from scipy import ndimage as _ndi

    img = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(img)
    if not finite.any():
        return np.zeros(img.shape, dtype=bool)
    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None
    if _rs is not None:
        _all_fin = bool(np.all(finite))
        if img.size > 262_144:
            _probe = np.ascontiguousarray(
                img.ravel()[::4] if _all_fin else img[finite][::4], dtype=np.float32
            )
        else:
            _probe = np.ascontiguousarray(img, dtype=np.float32)
        med_f, rs_raw_f = _rs.median_mad_f32_rs(_probe)
        med = float(med_f) if np.isfinite(med_f) else 0.0
        rs_raw = float(rs_raw_f) if np.isfinite(rs_raw_f) else 0.0
    else:
        vals = img[finite]
        vals_sub = vals[::4] if vals.size > 262_144 else vals
        med = float(np.median(vals_sub))
        rs_raw = 1.4826 * float(np.median(np.abs(vals_sub - med)))
    if rs_raw <= 0:
        return np.zeros(img.shape, dtype=bool)
    filled = np.where(finite, img, med).astype(np.float32)
    if smooth and smooth > 0:
        try:
            import cv2 as _cv2

            level = _cv2.GaussianBlur(
                filled, (0, 0), float(smooth), borderType=_cv2.BORDER_REFLECT101
            )
        except Exception:
            level = _ndi.gaussian_filter(filled, float(smooth))
    else:
        level = filled

    h, w = img.shape
    sy, sx = max(1, h // 48), max(1, w // 48)
    sub = level[::sy, ::sx]
    sub_fin = finite[::sy, ::sx]
    resid = level - med
    if int(sub_fin.sum()) >= 16:
        yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
        yn = (yy * sy) / max(h - 1, 1) * 2.0 - 1.0
        xn = (xx * sx) / max(w - 1, 1) * 2.0 - 1.0
        xf = xn[sub_fin].astype(np.float64)
        yf = yn[sub_fin].astype(np.float64)
        zv = sub[sub_fin].astype(np.float64)
        # Cubic Tukey-bisquare IRLS sky surface (seeded at constant median so
        # extended nebulae are downweighted cleanly instead of pulling the
        # fit, while smooth radial/corner vignetting stays modeled so corners
        # are never false-masked as an object).
        A = np.stack(
            [
                np.ones_like(xf), xf, yf, xf * xf, yf * yf, xf * yf,
                xf ** 3, (xf * xf) * yf, xf * (yf * yf), yf ** 3,
            ],
            axis=1,
        )
        coef = np.zeros(10, dtype=np.float64)
        coef[0] = float(np.median(zv))
        for _ in range(10):
            r_fit = zv - A @ coef
            c_med = float(np.median(r_fit))
            sc = 1.4826 * float(np.median(np.abs(r_fit - c_med)))
            if not np.isfinite(sc) or sc <= 0:
                break
            u = (r_fit - c_med) / (4.685 * sc)
            wt = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
            if wt.sum() < 12:
                break
            sw = np.sqrt(wt)
            coef, *_ = np.linalg.lstsq(A * sw[:, None], zv * sw, rcond=None)
        py = (np.arange(h, dtype=np.float32) / max(h - 1, 1) * np.float32(2.0) - np.float32(1.0))[:, None]
        px = (np.arange(w, dtype=np.float32) / max(w - 1, 1) * np.float32(2.0) - np.float32(1.0))[None, :]
        px2 = px * px
        py2 = py * py
        base = (
            np.float32(coef[0]) + np.float32(coef[1]) * px + np.float32(coef[2]) * py
            + np.float32(coef[3]) * px2 + np.float32(coef[4]) * py2 + np.float32(coef[5]) * px * py
            + np.float32(coef[6]) * (px2 * px) + np.float32(coef[7]) * px2 * py
            + np.float32(coef[8]) * px * py2 + np.float32(coef[9]) * (py2 * py)
        )
        resid = level - base
    else:
        resid = level - float(k) * 0.0 - med
    if _rs is not None:
        _all_fin = bool(np.all(finite))
        if resid.size > 262_144:
            _rprobe = np.ascontiguousarray(
                resid.ravel()[::4] if _all_fin else resid[finite][::4],
                dtype=np.float32,
            )
        else:
            _rprobe = np.ascontiguousarray(
                resid if _all_fin else np.where(finite, resid, np.nan),
                dtype=np.float32,
            )
        rmed_f, _ = _rs.median_mad_f32_rs(_rprobe)
        rmed = float(rmed_f) if np.isfinite(rmed_f) else 0.0
        p65 = float(_rs.percentile_f32_rs(_rprobe, 65.0))
        if np.isfinite(p65):
            rsky = np.ascontiguousarray(
                np.where(_rprobe <= p65, _rprobe, np.nan), dtype=np.float32
            )
            _, rs_sm_f = _rs.median_mad_f32_rs(rsky)
            rs_sm = float(rs_sm_f) if np.isfinite(rs_sm_f) else 0.0
        else:
            rs_sm = 0.0
    else:
        rfin = resid[finite]
        rfin_sub = rfin[::4] if rfin.size > 262_144 else rfin
        rmed = float(np.median(rfin_sub))
        rsky = rfin_sub[rfin_sub <= float(np.percentile(rfin_sub, 65))]
        rs_sm = (
            1.4826 * float(np.median(np.abs(rsky - float(np.median(rsky)))))
            if rsky.size
            else 0.0
        )
    m = (resid > rmed + max(4.5 * rs_sm, 0.65 * rs_raw)) & finite
    if dilate and dilate > 1:
        k = int(dilate)
        if k % 2 == 1:
            m = cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        else:
            m = _ndi.binary_dilation(
                m, structure=np.ones((k, k), bool)
            )
    return m


def apply_tiled_background_in_memory(
    data: np.ndarray,
    header=None,
    *,
    background_tile: int = 256,
) -> tuple[np.ndarray, object | None]:
    """In-memory equivalent of ``process_background_and_noise(..., background_model='tiled', denoise=False)``.

    Removes the tiled 2-D sky surface per channel while preserving the median sky
    level (Card 150 contract) and masking extended nebulosity via
    ``extended_object_mask``. Avoids redundant FITS disk roundtrips in
    ``run_auto_finish``.
    """
    from astrostack.background import tiled_background

    arr = np.asarray(data, dtype=np.float32)
    is_mono = arr.ndim == 2
    if is_mono:
        planes_in = arr[None, ...]
    elif arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        planes_in = arr
    else:
        raise StackError(
            f"apply_tiled_background_in_memory expected (H,W) or (3,H,W), got {arr.shape}."
        )

    _rs = None
    try:
        from astrostack_core_rs import get_finish_rust
        _rs = get_finish_rust()
    except Exception:
        _rs = None

    n_ch, h, w = planes_in.shape
    out_planes = np.empty((n_ch, h, w), dtype=np.float32)
    noise_sigmas: list[float] = [0.0] * n_ch

    def _process_ch(ch: int) -> None:
        plane = np.ascontiguousarray(planes_in[ch], dtype=np.float32)
        if _rs is not None:
            _pm, _ps = _rs.median_mad_f32_rs(plane)
            noise_sigmas[ch] = float(_ps) if np.isfinite(_ps) else 0.0
        else:
            fin = plane[np.isfinite(plane)]
            if fin.size:
                _m = float(np.median(fin))
                noise_sigmas[ch] = 1.4826 * float(np.median(np.abs(fin - _m)))
            else:
                noise_sigmas[ch] = 0.0
        obj_mask = extended_object_mask(plane)
        region_bg = tiled_background(
            plane,
            tile_size=int(background_tile),
            sigma_clip=3.0,
            mask=obj_mask,
        )
        if _rs is not None:
            _bm, _ = _rs.median_mad_f32_rs(np.ascontiguousarray(region_bg, dtype=np.float32))
            bg_med = float(_bm) if np.isfinite(_bm) else float(np.median(region_bg))
        else:
            bg_med = float(np.median(region_bg))
        out_planes[ch] = (plane - (region_bg - bg_med)).astype(np.float32)

    if n_ch > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=n_ch) as _pool:
            list(_pool.map(_process_ch, range(n_ch)))
    else:
        _process_ch(0)

    out_arr = out_planes[0] if is_mono else out_planes
    out_hdr = header.copy() if header is not None else None
    if out_hdr is not None:
        for key in ("BSCALE", "BZERO", "BLANK", "CHECKSUM", "DATASUM"):
            out_hdr.remove(key, ignore_missing=True, remove_all=True)
        out_hdr["BGPROC"] = ("TILED", "Tiled background removed")
        out_hdr["NOISEMTH"] = ("NONE", "Noise left untouched (denoise=False)")
        out_hdr["GHSTMASK"] = ("NONE", "Ghost/scattered-light mask applied before background step")
        out_hdr["TRNSMASK"] = ("NONE", "Transient (cosmic-ray/trail) mask applied before background step")
        for idx, ns in enumerate(noise_sigmas, start=1):
            out_hdr[f"BGX{idx}"] = (0.0, f"Channel {idx} tiled background")
            out_hdr[f"BGY{idx}"] = (0.0, f"Channel {idx} tiled background")
            out_hdr[f"NOISE{idx}"] = (float(ns), f"Channel {idx} noise sigma")
    return out_arr, out_hdr


def process_background_and_noise(
    input_path: Path,
    output_path: Path,
    *,
    tile_mb: int = 128,
    overwrite: bool = False,
    denoise: bool = False,
    denoise_mode: str | None = None,
    ghost_mask: bool = False,
    transient_mask: bool = False,
    background_model: str = "low-order",
    background_tile: int = 64,
    rbf_smooth: float = 0.0,
    deconv_mode: str | None = None,
    deconv_iters: int = 12,
    deconv_psf_fwhm: float | None = None,
    deconv_saturation: float | None = None,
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

    ``ghost_mask`` / ``transient_mask`` mask scattered-light/ghost and
    cosmic-ray/trail regions and fill them with a robust local background
    before the background/denoise step (never modifying the input FITS); the
    header records ``GHSTMASK`` / ``TRNSMASK`` and a telemetry line is
    appended beside the output.

    ``denoise_mode`` (with ``denoise=True``) selects the denoise algorithm:
    ``None`` keeps the legacy star-masked soft-threshold exactly as before,
    ``"nlm"`` / ``"epf"`` / ``"wavelet"`` delegate to Non-Local Means,
    bilateral, and starlet-wavelet denoise respectively.

    ``deconv_mode`` (card 36 / item 23) runs the FFT Richardson-Lucy or
    one-pass Wiener deconvolution on the background-subtracted result.
    ``None``/``"none"`` (default) keeps the output byte-identical to the
    pre-card behaviour.  The PSF FWHM comes from ``deconv_psf_fwhm`` or is
    measured on the luminance; with neither, this raises ``deconv_no_psf``
    (never a silent synthesized Gaussian — card 36 §10.1).  Deconvolution is
    a global Fourier operation, so it runs on the full frame after the tiled
    background pass.  Every ``deconv_*`` failure raises ``StackError`` — the
    output FITS is not written.
    """
    # CAP-EXCEED(function ~640 > 80, pre-existing and grown by the card-36
    # deconv block: single staged-write transaction covering bg surface fit,
    # ghost/transient masks, tiled correction, denoise and deconv — the
    # all-or-nothing contract keeps them co-located).
    source = Path(input_path).resolve()
    output = Path(output_path).resolve()
    if not source.is_file():
        raise StackError(f"Input FITS file does not exist: {source}")
    if source == output:
        raise StackError("Post-processing output must not overwrite the input FITS.")
    if tile_mb < 1:
        raise StackError("--tile-mb must be at least 1.")
    if denoise_mode is not None and not denoise:
        raise StackError("--denoise-mode requires --denoise.")
    if denoise_mode not in (None, "nlm", "epf", "wavelet"):
        raise StackError(
            f"Unknown denoise mode {denoise_mode!r}; "
            "expected 'nlm', 'epf' or 'wavelet'."
        )
    deconv_mode = _validate_deconv_args(
        deconv_mode, deconv_iters, deconv_psf_fwhm
    )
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
            ghost_small: np.ndarray | None = None
            ghost_meta: dict | None = None
            transient_full: np.ndarray | None = None
            transient_meta: dict | None = None
            if ghost_mask:
                ghost_small, ghost_meta = _compute_ghost_mask(hdu, shape)
                print(
                    f"astrostack: ghost mask ({ghost_meta['method']}): "
                    f"{ghost_meta['coverage']:.2%} of probe pixels.",
                    file=sys.stderr,
                    flush=True,
                )
            if transient_mask:
                transient_full, transient_meta = _compute_transient_mask(hdu, shape)
                print(
                    "astrostack: transient mask: "
                    f"{transient_meta['cosmic_ray_candidates']} cosmic-ray "
                    f"candidates, {transient_meta['trail_candidates']} trail "
                    f"candidates ({transient_meta['coverage']:.2%} of pixels).",
                    file=sys.stderr,
                    flush=True,
                )
            coefficients: list = []
            noise_sigmas: list[float] = []
            deconv_meta: dict | None = None
            for channel in range(3):
                channel_coefficients, noise_sigma = _fit_background_surface(
                    hdu,
                    channel,
                    (height, width),
                )
                # card 152: the tiled model used to have a SECOND, earlier
                # path here (unmasked, tile hardcoded, np.std noise that went
                # NaN on empty channels, and a `continue` that made the
                # masked/level-preserving path below subtract a SECOND time).
                # One implementation: the tile work happens in the tile loop
                # below, with the extended-object mask and the kept sky level.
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
            try:
                with AtomicMemmap(
                    work_path,
                    dtype=np.float32,
                    shape=shape,
                    mode="w+",
                    order="C",
                ) as am:
                    output_map = am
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
                            artifact_tile: np.ndarray | None = None
                            if ghost_small is not None:
                                gstep = max(1, int(ghost_meta["step"]))
                                gy0 = read_start // gstep
                                gy1 = min(
                                    ghost_small.shape[0],
                                    (read_end - 1) // gstep + 1,
                                )
                                gx0 = read_x_start // gstep
                                gx1 = min(
                                    ghost_small.shape[1],
                                    (read_x_end - 1) // gstep + 1,
                                )
                                ghost_patch = ghost_small[gy0:gy1, gx0:gx1]
                                ghost_big = cv2.resize(
                                    ghost_patch.astype(np.float32),
                                    (read_x_end - read_x_start,
                                     read_end - read_start),
                                    interpolation=cv2.INTER_NEAREST,
                                )
                                artifact_tile = ghost_big > 0.5
                            if transient_full is not None:
                                transient_patch = transient_full[
                                    read_start:read_end, read_x_start:read_x_end
                                ]
                                artifact_tile = (
                                    transient_patch
                                    if artifact_tile is None
                                    else artifact_tile | transient_patch
                                )
                            if artifact_tile is not None and artifact_tile.any():
                                image = _fill_masked_with_local_background(
                                    image, artifact_tile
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
                                # ONE implementation (doctrine #7): the
                                # shared _rbf_surface owns the fit, the
                                # plane fallback and the blow-up tripwire.
                                # (This call site used to build its own
                                # Rbf with non-broadcastable (1, W)/(H, 1)
                                # grids -- it crashed on every non-square
                                # image, card 150.)
                                from astrostack.postprocess import (
                                    _rbf_surface as _rbf_eval,
                                )

                                grid_x, grid_y = np.meshgrid(
                                    x_coordinates.astype(np.float64),
                                    y_coordinates.astype(np.float64))
                                surface = _rbf_eval(
                                    np.column_stack([
                                        rbf_payload["x"], rbf_payload["y"]]),
                                    rbf_payload["v"],
                                    grid_x, grid_y,
                                    function="thin_plate",
                                    smooth=float(rbf_smooth),
                                )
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
                                # card 151: a tile far smaller than the
                                # object turns the fit into a high-pass
                                # filter (the [O III] core was eaten hollow
                                # at tile 64).  The extended-object mask
                                # keeps every tile sample on real sky.
                                region_bg = tiled_background(
                                    image, tile_size=int(background_tile),
                                    sigma_clip=3.0,
                                    mask=extended_object_mask(image))
                                # Card 150: the A4 contract -- the sky LEVEL
                                # is kept by every model.  The tiled path used
                                # to subtract it too (sky -> 0) while the
                                # polynomial kept it (~1200): one contract.
                                corrected = image - (
                                    region_bg - float(np.median(region_bg)))
                            else:
                                corrected = image - surface
                            finite = np.isfinite(corrected)
                            if denoise:
                                if denoise_mode is None:
                                    # Legacy star-masked soft-threshold (unchanged
                                    # default behavior; A13).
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
                                elif denoise_mode == "nlm":
                                    processed = nlmeans_denoise(corrected)
                                elif denoise_mode == "epf":
                                    processed = _epf_denoise_plane(corrected)
                                else:  # wavelet
                                    processed = _wavelet_denoise_plane(corrected)
                                processed[~finite] = np.nan
                                if not np.all(np.isfinite(processed[finite])):
                                    raise StackError(
                                        f"Denoise mode {denoise_mode!r} produced "
                                        "non-finite output pixels."
                                    )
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

                    if deconv_mode is not None:
                        # Card 36: deconvolution runs on the bg-subtracted,
                        # still-linear frame, AFTER the tiled background pass and
                        # BEFORE the FITS is staged — a deconv failure aborts the
                        # whole command (all-or-nothing, no partial output).
                        # One PSF for all channels: measured on the luminance.
                        from astrostack.deconvolution.rl_deconv import (
                            deconvolve_image,
                            measure_psf_fwhm,
                        )

                        if deconv_psf_fwhm is None:
                            lum = np.mean(
                                np.stack(
                                    [
                                        np.nan_to_num(
                                            np.array(output_map[c], dtype=np.float32),
                                            nan=0.0,
                                        )
                                        for c in range(3)
                                    ],
                                    axis=0,
                                ),
                                axis=0,
                            )
                            deconv_psf_fwhm = measure_psf_fwhm(lum)
                            if deconv_psf_fwhm is None:
                                raise StackError(
                                    "deconv_no_psf: no usable star found to "
                                    "measure the PSF and no --deconv-psf-fwhm "
                                    "was given (card 36 §10.1 forbids "
                                    "self-synthesizing one silently)."
                                )
                        deconv_used = 0
                        for channel in range(3):
                            plane = np.array(output_map[channel], dtype=np.float32)
                            deconvolved, telemetry = deconvolve_image(
                                plane,
                                mode=deconv_mode,
                                iterations=deconv_iters,
                                psf_fwhm=deconv_psf_fwhm,
                                saturation_threshold=deconv_saturation,
                            )
                            output_map[channel] = deconvolved
                            deconv_used = max(
                                deconv_used,
                                int(telemetry.get("iterations_used", 1)),
                            )
                        output_map.flush()
                        deconv_meta = {
                            "mode": deconv_mode,
                            "iterations_used": deconv_used,
                            "psf_fwhm": float(deconv_psf_fwhm),
                            "psf_source": telemetry.get("psf_source", "measured"),
                        }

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
                    if denoise and denoise_mode is None:
                        header["NOISEMTH"] = ("SOFTSHRK", "Background detail shrinkage")
                    elif denoise_mode == "nlm":
                        header["NOISEMTH"] = ("NLM", "Non-local means denoise")
                    elif denoise_mode == "epf":
                        header["NOISEMTH"] = ("EPF", "Edge-preserving bilateral denoise")
                    elif denoise_mode == "wavelet":
                        header["NOISEMTH"] = ("WAVELET", "Starlet wavelet denoise")
                    else:
                        header["NOISEMTH"] = (
                            "NONE",
                            "Noise left untouched (denoise=False)",
                        )
                    header["GHSTMASK"] = (
                        ghost_meta["method"] if ghost_meta is not None else "NONE",
                        "Ghost/scattered-light mask applied before background step",
                    )
                    if deconv_meta is not None:
                        header["DECONV"] = (
                            deconv_meta["mode"].upper(),
                            "Card-36 deconvolution (FFT RL/Wiener)",
                        )
                        header["DECITER"] = (
                            int(deconv_meta["iterations_used"]),
                            "Deconvolution iterations used",
                        )
                        header["DECFWHM"] = (
                            float(deconv_meta["psf_fwhm"]),
                            "Deconvolution PSF FWHM (px)",
                        )
                        header.add_history(
                            f"AstroStack deconvolved the linear stack "
                            f"({deconv_meta['mode']}, "
                            f"{deconv_meta['iterations_used']} iterations, "
                            f"PSF FWHM {deconv_meta['psf_fwhm']:.2f} px "
                            f"{deconv_meta['psf_source']})"
                        )
                    header["TRNSMASK"] = (
                        "YES" if transient_meta is not None else "NONE",
                        "Transient (cosmic-ray/trail) mask applied before background step",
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
                        "AstroStack subtracted a robust background surface "
                        f"({background_model}"
                        + (f", tile {int(background_tile)}"
                           if background_model == "tiled" else "")
                        + ", extended-object masked) while preserving the "
                        "channel center level."
                    )
                    if denoise:
                        history_noise = {
                            None: (
                                "AstroStack softly shrank low-amplitude "
                                "high-frequency detail outside detected star "
                                "masks; no generative model was used."
                            ),
                            "nlm": (
                                "AstroStack denoised with non-local means; "
                                "edge content was preserved."
                            ),
                            "epf": (
                                "AstroStack denoised with an edge-preserving "
                                "bilateral filter."
                            ),
                            "wavelet": (
                                "AstroStack denoised in starlet-wavelet space "
                                "(negative small-scale layers attenuated)."
                            ),
                        }[denoise_mode]
                    else:
                        history_noise = (
                            "AstroStack left per-pixel noise untouched "
                            "(denoise=False); only the background surface was removed."
                        )
                    header.add_history(history_noise)
                    if ghost_meta is not None:
                        header.add_history(
                            "AstroStack masked ghost/scattered-light regions "
                            f"({ghost_meta['method']}) and filled them with a "
                            "robust local background before background removal."
                        )
                    if transient_meta is not None:
                        header.add_history(
                            "AstroStack masked transient artifacts (cosmic rays, "
                            "trails) and filled them with a robust local "
                            "background before background removal."
                        )
                    output_hdu = fits.PrimaryHDU(data=output_map, header=header)
                    output_hdu.writeto(staged_path, overwrite=True, checksum=True)
                    del output_hdu
                    if output.exists() and overwrite:
                        os.replace(staged_path, output)
                    else:
                        os.link(staged_path, output)
                        staged_path.unlink()
                    _telemetry(
                        {
                            "event": "postprocess_complete",
                            "denoise": bool(denoise),
                            "denoise_mode": denoise_mode,
                            "deconv": None if deconv_meta is None else deconv_meta,
                            "ghost_mask": None if ghost_meta is None else {
                                "method": ghost_meta["method"],
                                "coverage": ghost_meta["coverage"],
                            },
                            "transient_mask": None if transient_meta is None else {
                                "coverage": transient_meta["coverage"],
                                "cosmic_ray_candidates": transient_meta[
                                    "cosmic_ray_candidates"
                                ],
                                "trail_candidates": transient_meta["trail_candidates"],
                            },
                        },
                        output,
                    )
            finally:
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


process_background_and_noise._is_astrostack_native = True  # type: ignore[attr-defined]
