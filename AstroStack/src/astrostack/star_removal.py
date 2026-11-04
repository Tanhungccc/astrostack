"""Self-contained algorithmic star removal (no external model downloads).

Implements a classical StarNet-style replacement: stars are detected as
robust-thresholded local maxima over a median-filter background estimate,
each star's PSF is fit on a local patch with an isotropic Moffat profile
(``scipy.optimize.curve_fit``; Gaussian fallback from patch moments when the
fit fails or is degenerate), and the fitted profiles are subtracted from the
image.  Outside the fitted patches every pixel is left bit-identical, so a
starless or empty field is returned verbatim.

The module is deliberately self-contained (numpy + scipy only) and degrades
gracefully: all-NaN input, starless fields, and degenerate fits never raise.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import ndimage
from scipy.optimize import curve_fit

__all__ = ["remove_stars"]

# Duplicate-suppression radius in pixels (keep the brightest of two maxima
# closer than this).
_MIN_SEPARATION = 5.0
# Median-filter footprint for the background estimate (odd).
_BACKGROUND_FILTER_SIZE = 31
# Local-maximum footprint (odd).
_MAXIMA_FILTER_SIZE = 7
# Patch half-size bounds for the per-star PSF fit.
_PATCH_HALF_DEFAULT = 8
_PATCH_HALF_MAX = 16
# Floor for the Gaussian-fallback width when the patch moments are empty.
_FALLBACK_SIGMA = 1.6


def _robust_noise_sigma(values: np.ndarray) -> float:
    """MAD-based robust noise scale (units of the input array)."""
    finite = np.isfinite(values)
    if not finite.any():
        return 0.0
    v = values[finite]
    center = float(np.median(v))
    mad = float(np.median(np.abs(v - center)))
    return mad / 0.6744897501960817


def _patch_moments(work, cy, cx, bg_level, radius: float = 3.0):
    """Weighted centroid + isotropic sigma of the bright core near (cy, cx).

    ``work`` is a 2-D float array (NaN-free).  Returns ``(cx, cy, sigma)``
    where the centroid is clamped to the array bounds and the sigma is a
    robust (variance-mean) estimate of the core width.
    """
    height, width = work.shape
    y0 = max(0, int(cy - radius))
    y1 = min(height, int(cy + radius) + 1)
    x0 = max(0, int(cx - radius))
    x1 = min(width, int(cx + radius) + 1)
    sub = work[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    w = np.clip(sub - bg_level, 0.0, None)
    total = float(w.sum())
    if total <= 0.0:
        return float(cx), float(cy), _FALLBACK_SIGMA
    cx_f = float((w * xx).sum() / total)
    cy_f = float((w * yy).sum() / total)
    var_x = float((w * (xx - cx_f) ** 2).sum() / total)
    var_y = float((w * (yy - cy_f) ** 2).sum() / total)
    sigma = math.sqrt(max(0.5 * (var_x + var_y), 0.25))
    return cx_f, cy_f, min(max(sigma, 0.5), 12.0)


def _fit_star_geometry(patch, yc, xc, psf_model, psf_beta):
    """Fit an isotropic PSF to a star patch; None when no star is present.

    ``patch`` is the 2-D array around the detected maximum (may contain NaN),
    ``yc``/``xc`` the patch-local coordinates of the detection.  Returns a
    dict ``{"kind": "moffat"|"gaussian", "A":..., "alpha"/"sigma":...,
    "xc":..., "yc":..., "B":...}`` or ``None`` when the patch is unusable.
    A failed or degenerate ``curve_fit`` falls back to a Gaussian estimate
    from the patch moments.
    """
    height, width = patch.shape
    finite = np.isfinite(patch)
    if finite.sum() < 0.5 * finite.size:
        return None
    fill = float(np.median(patch[finite]))
    work = np.where(finite, patch, fill).astype(np.float64)
    bg0 = float(np.percentile(work, 5))
    peak = float(np.max(work))
    a0 = peak - bg0
    if a0 <= 1e-9:
        return None
    cx0 = min(max(xc, 0.0), width - 1.0)
    cy0 = min(max(yc, 0.0), height - 1.0)
    _, _, sigma0 = _patch_moments(work, cy0, cx0, bg0)
    xx, yy = np.mgrid[0:height, 0:width].astype(np.float64)

    if psf_model == "moffat":
        alpha0 = max(sigma0 * 1.1, 0.3)

        def profile(xy, A, alpha, beta, xctr, yctr, B):
            x, y = xy
            r2 = (x - xctr) ** 2 + (y - yctr) ** 2
            return A / (1.0 + r2 / (alpha * alpha)) ** beta + B

        p0 = [a0, alpha0, float(psf_beta), cx0, cy0, bg0]
        lo = [0.0, 0.05, 0.5, cx0 - 2.5, cy0 - 2.5, -np.inf]
        hi = [np.inf, np.inf, 10.0, cx0 + 2.5, cy0 + 2.5, np.inf]
    else:  # gaussian
        sigma0 = max(sigma0, 0.3)

        def profile(xy, A, sig, xctr, yctr, B):
            x, y = xy
            r2 = (x - xctr) ** 2 + (y - yctr) ** 2
            return A * np.exp(-0.5 * r2 / (sig * sig)) + B

        p0 = [a0, sigma0, cx0, cy0, bg0]
        lo = [0.0, 0.05, cx0 - 2.5, cy0 - 2.5, -np.inf]
        hi = [np.inf, np.inf, cx0 + 2.5, cy0 + 2.5, np.inf]

    popt = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            with np.errstate(all="ignore"):
                popt, _pcov = curve_fit(
                    profile,
                    (xx.ravel(), yy.ravel()),
                    work.ravel(),
                    p0=p0,
                    bounds=(lo, hi),
                    maxfev=4000,
                )
        except Exception:
            popt = None
    if popt is not None and np.all(np.isfinite(popt)) and popt[0] > 0.0:
        if psf_model == "moffat":
            if popt[1] > 0.0:
                return {
                    "kind": "moffat",
                    "A": float(popt[0]),
                    "alpha": float(popt[1]),
                    "beta": float(popt[2]),
                    "xc": float(popt[3]),
                    "yc": float(popt[4]),
                    "B": float(popt[5]),
                }
        elif popt[1] > 0.0:
            return {
                "kind": "gaussian",
                "A": float(popt[0]),
                "sigma": float(popt[1]),
                "xc": float(popt[2]),
                "yc": float(popt[3]),
                "B": float(popt[4]),
            }
    # Degenerate fit -> Gaussian fallback from the patch moments.
    return {
        "kind": "gaussian",
        "A": a0,
        "sigma": max(sigma0, 0.3),
        "xc": cx0,
        "yc": cy0,
        "B": bg0,
    }


def _star_shape(geom, xx, yy):
    """Normalized PSF shape (peak 1.0) evaluated on the patch grid."""
    if geom["kind"] == "moffat":
        r2 = (xx - geom["xc"]) ** 2 + (yy - geom["yc"]) ** 2
        return 1.0 / (1.0 + r2 / (geom["alpha"] ** 2)) ** geom["beta"]
    r2 = (xx - geom["xc"]) ** 2 + (yy - geom["yc"]) ** 2
    return np.exp(-0.5 * r2 / (geom["sigma"] ** 2))


def _refit_amplitude(patch, shape, finite):
    """Least-squares amplitude + pedestal for a fixed PSF shape.

    Solves ``patch ≈ A * shape + B`` on the finite pixels (closed form).
    Returns ``(A, B)`` or None when the design collapses.
    """
    s = np.where(finite, shape, 0.0).astype(np.float64)
    w = np.where(finite, patch, 0.0).astype(np.float64)
    n = float(finite.sum())
    s_sum = float(s.sum())
    s2_sum = float((s * s).sum())
    sw_sum = float((s * w).sum())
    w_sum = float(w.sum())
    det = s2_sum * n - s_sum * s_sum
    if det <= 1e-12:
        return None
    a = (sw_sum * n - s_sum * w_sum) / det
    b = (s2_sum * w_sum - s_sum * sw_sum) / det
    return float(a), float(b)


def remove_stars(
    image: np.ndarray,
    *,
    sigma: float = 5.0,
    min_star_flux: float = 1e-3,
    psf_model: str = "moffat",
    psf_beta: float = 2.5,
    max_stars: int = 2000,
    return_star_map: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Remove stars from an RGB or mono float32 image by PSF subtraction.

    Parameters
    ----------
    image : (3, H, W) or (H, W) array (float32; NaN tolerated).  Channels
       -first layout, matching the CLI stack output.
    sigma : detection threshold in robust (MAD) noise units above the local
        median-filter background.
    min_star_flux : minimum fitted star amplitude (peak above background) for
        a star to be subtracted in a given plane.
    psf_model : "moffat" (default) or "gaussian".
    psf_beta : initial Moffat beta (also the curve_fit start point).
    max_stars : cap on the number of stars processed (brightest kept).
    return_star_map : also return a float32 star map of the same shape (1.0
        where a star profile was subtracted, else 0.0).

    Returns
    -------
    The star-free image (float32, same shape).  With ``return_star_map=True``
    returns ``(image, star_map)``.  Empty/starless fields return a bit-
    identical copy; all-NaN input is returned unchanged (never raises).
    """
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3:
        stack = arr
        mono = False
        lum = (
            0.2126 * stack[0] + 0.7152 * stack[1] + 0.0722 * stack[2]
        ).astype(np.float32)
    elif arr.ndim == 2:
        stack = arr[None, ...]
        mono = True
        lum = stack[0]
    else:
        raise ValueError("remove_stars expects (3,H,W) RGB or (H,W) mono input")

    finite_lum = np.isfinite(lum)
    if not finite_lum.any():
        out = arr.copy()
        if return_star_map:
            return out, np.zeros_like(out)
        return out

    # ---- detection: median background, robust noise, local maxima --------
    background_level = float(np.median(lum[finite_lum]))
    work = np.where(finite_lum, lum, background_level).astype(np.float32)
    bg = ndimage.median_filter(
        work, size=_BACKGROUND_FILTER_SIZE, mode="nearest"
    )
    noise_sigma = _robust_noise_sigma(work - bg)
    threshold = bg + sigma * noise_sigma
    local_max = ndimage.maximum_filter(
        work, size=_MAXIMA_FILTER_SIZE, mode="nearest"
    )
    candidates = finite_lum & (work >= local_max) & (work > threshold)
    ys, xs = np.nonzero(candidates)
    if ys.size == 0:
        out = arr.copy()
        if return_star_map:
            return out, np.zeros_like(out)
        return out

    peaks = work[ys, xs].astype(np.float64)
    order = np.argsort(peaks)[::-1]
    kept_y: list[int] = []
    kept_x: list[int] = []
    min_sep2 = _MIN_SEPARATION ** 2
    for idx in order:
        y = int(ys[idx])
        x = int(xs[idx])
        if all((y - y2) ** 2 + (x - x2) ** 2 >= min_sep2
               for y2, x2 in zip(kept_y, kept_x)):
            kept_y.append(y)
            kept_x.append(x)
            if len(kept_y) >= max_stars:
                break
    if not kept_y:
        out = arr.copy()
        if return_star_map:
            return out, np.zeros_like(out)
        return out

    # ---- per-star PSF fit + subtraction on the local patch ----------------
    out = stack.copy()
    used = np.zeros_like(stack, dtype=bool)
    star_map = np.zeros_like(stack) if return_star_map else None
    height, width = stack.shape[1], stack.shape[2]

    for yc, xc in zip(kept_y, kept_x):
        h0 = _PATCH_HALF_DEFAULT
        y0 = max(0, yc - h0)
        y1 = min(height, yc + h0 + 1)
        x0 = max(0, xc - h0)
        x1 = min(width, xc + h0 + 1)
        geom = _fit_star_geometry(
            lum[y0:y1, x0:x1],
            float(yc - y0),
            float(xc - x0),
            psf_model,
            psf_beta,
        )
        if geom is None:
            continue
        scale = geom["alpha"] if geom["kind"] == "moffat" else geom["sigma"]
        h = int(min(max(math.ceil(3.0 * scale), _PATCH_HALF_DEFAULT),
                    _PATCH_HALF_MAX))
        if h != h0:
            y0 = max(0, yc - h)
            y1 = min(height, yc + h + 1)
            x0 = max(0, xc - h)
            x1 = min(width, xc + h + 1)
            geom = _fit_star_geometry(
                lum[y0:y1, x0:x1],
                float(yc - y0),
                float(xc - x0),
                psf_model,
                psf_beta,
            )
            if geom is None:
                continue
        patch_h = y1 - y0
        patch_w = x1 - x0
        xx, yy = np.mgrid[0:patch_h, 0:patch_w].astype(np.float64)
        shape = _star_shape(geom, xx, yy)

        for p in range(stack.shape[0]):
            patch = stack[p][y0:y1, x0:x1]
            finite = np.isfinite(patch)
            if not finite.any():
                continue
            refit = _refit_amplitude(patch, shape, finite)
            if refit is None:
                continue
            amplitude, _pedestal = refit
            if not (amplitude > 0.0) or amplitude < min_star_flux:
                continue
            profile = amplitude * shape
            mask = finite & (profile > max(noise_sigma * 0.5, 1e-9))
            if not mask.any():
                continue
            region = out[p][y0:y1, x0:x1]
            region[mask] = region[mask] - profile[mask]
            used[p][y0:y1, x0:x1] |= mask
            if star_map is not None:
                star_map[p][y0:y1, x0:x1][mask] = 1.0

    # Clamp only where a star profile was subtracted: every pixel outside the
    # fitted patches stays bit-identical to the input.
    np.maximum(out, 0.0, out=out, where=used)
    if mono:
        out = out[0]
        if star_map is not None:
            star_map = star_map[0]
    if return_star_map:
        return out, star_map
    return out
