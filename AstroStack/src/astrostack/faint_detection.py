"""Scientific faint-source detection primitives (opt-in, standalone).

Three building blocks used by ``star_recovery.recover_suppressed_stars`` in
``detect_mode="psf_fdr"`` (SExtractor-style mesh background, PSF-matched
filter, Benjamini-Hochberg FDR), plus the default PSF kernel and its
effective footprint area.  Everything here is pure numpy/scipy: it is
directly testable without any FITS/GUI machinery.

References (see reports/acceptance_825/RESEARCH_FAINT_SIGNAL.md section 2):
- SExtractor background: Bertin & Arnouts 1996; manual (mesh, mode estimator
  2.5*med - 1.5*mean, kappa-sigma clip, bicubic spline interpolation, median
  filter applied to the mesh MAP, not the data).
- Matched filter: SEP (Barbary) ``T = C^-1 S / sqrt(S^T C^-1 S)`` for a
  diagonal noise covariance — the significance of a PSF-shaped source
  measured with the full kernel footprint.
- Benjamini-Hochberg FDR (1995) with an effective family size (number of
  independent resolution elements N_pix / psf_area, capped by candidates).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, signal
from scipy.stats import norm

__all__ = [
    "mesh_background",
    "psf_matched_significance",
    "fdr_threshold",
    "default_psf_kernel",
    "psf_area",
]

# SExtractor mode-estimator constants.
_MODE_FALLBACK_RATIO = 0.3  # |mean-median|/std >= this -> use the median
_KAPPA = 3.0                # kappa-sigma clipping threshold
_MAX_CLIP_ITERS = 10
_MIN_CELL_SURVIVORS = 8     # minimum clipped pixels for a mesh cell value


def _cell_stats(values) -> tuple[float, float, float, float] | None:
    """Robust cell statistics after kappa-sigma clipping.

    Iteratively clips at ``_KAPPA`` robust sigmas (MAD-based) around the
    median, up to ``_MAX_CLIP_ITERS`` times.  Returns ``(mean, median, std,
    mode)`` of the clipped sample, where the mode uses the SExtractor
    estimator ``2.5*median - 1.5*mean`` and falls back to the median when the
    clipped distribution is too skewed (``|mean-median|/std >= 0.3``) or the
    mode is non-finite.  ``None`` when nothing finite survives.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    center = float(np.median(v))
    for _ in range(_MAX_CLIP_ITERS):
        mad = float(np.median(np.abs(v - center)))
        scale = 1.4826 * mad
        if scale <= 0.0:
            break
        keep = np.abs(v - center) <= _KAPPA * scale
        if int(keep.sum()) == v.size:
            break
        v = v[keep]
        center = float(np.median(v))
    if v.size == 0:
        return None
    mean = float(v.mean())
    med = float(np.median(v))
    std = float(v.std(ddof=0)) if v.size > 1 else 0.0
    if std > 0.0 and abs(mean - med) / std >= _MODE_FALLBACK_RATIO:
        mode = med
    else:
        mode = 2.5 * med - 1.5 * mean
    if not np.isfinite(mode):
        mode = med
    return mean, med, std, mode


def _nan_median_filter(mesh: np.ndarray, size: int) -> np.ndarray:
    """Median filter of a mesh map that ignores NaN cells (simple windowed
    median; mesh grids are small enough for a direct loop)."""
    nr, nc = mesh.shape
    size = int(size)
    half = size // 2
    out = np.full((nr, nc), np.nan, dtype=np.float64)
    for j in range(nr):
        j0, j1 = max(0, j - half), min(nr, j + half + 1)
        for i in range(nc):
            i0, i1 = max(0, i - half), min(nc, i + half + 1)
            win = mesh[j0:j1, i0:i1]
            win = win[np.isfinite(win)]
            if win.size:
                out[j, i] = float(np.median(win))
    return out


def _fill_nan_nearest(arr: np.ndarray) -> np.ndarray:
    """Fill NaN entries with the nearest non-NaN value (distance transform)."""
    arr = np.asarray(arr, dtype=np.float64)
    bad = ~np.isfinite(arr)
    if not bad.any():
        return arr
    if bad.all():
        fallback = float(np.nanmedian(arr)) if np.isfinite(arr).any() else 0.0
        return np.full_like(arr, fallback)
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return arr[tuple(idx)]


def mesh_background(image: np.ndarray, box: int = 64, filter_size: int = 3) -> np.ndarray:
    """SExtractor-style mesh background model (float64, same shape as input).

    - The image is divided into ``box`` x ``box`` cells; each cell's value is
      the clipped-sample mode (see ``_cell_stats``) — a large object (star,
      annulus/nebula knot) occupies only a minority of a cell and must not
      pull the background, and the skew fallback guards the mode estimator
      on strongly asymmetric cell populations.
    - The mesh MAP (not the data) is median-filtered with a
      ``filter_size`` x ``filter_size`` window (NaN-aware).
    - Residual hole cells are filled from the nearest valid cell, then the
      mesh is interpolated to full resolution with bicubic splines
      (``ndimage.map_coordinates`` order 3, constant ``"nearest"``
      extrapolation beyond the outermost mesh centres — SExtractor-style).
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("mesh_background expects a 2D image")
    h, w = img.shape
    box = max(int(box), 1)
    nr = int(np.ceil(h / box))
    nc = int(np.ceil(w / box))
    mesh = np.full((nr, nc), np.nan, dtype=np.float64)
    for j in range(nr):
        y0, y1 = j * box, min(h, (j + 1) * box)
        for i in range(nc):
            x0, x1 = i * box, min(w, (i + 1) * box)
            st = _cell_stats(img[y0:y1, x0:x1])
            if st is None:
                continue
            mode = st[3]
            # Require the clipped sample to be a credible population.
            n_valid = int(np.isfinite(img[y0:y1, x0:x1]).sum())
            if n_valid < _MIN_CELL_SURVIVORS:
                continue
            if np.isfinite(mode) and (
                np.abs(mode - float(np.median(img[y0:y1, x0:x1])))
                <= 0.5 * _KAPPA * max(1.4826 * float(
                    np.median(np.abs(img[y0:y1, x0:x1] - float(
                        np.median(img[y0:y1, x0:x1]))))), 1e-9)
            ):
                mesh[j, i] = mode
    filt = _nan_median_filter(mesh, filter_size)
    bg_mesh = _fill_nan_nearest(filt)
    ys = np.clip(np.arange(h, dtype=np.float64) / box, 0.0, nr - 1.0)
    xs = np.clip(np.arange(w, dtype=np.float64) / box, 0.0, nc - 1.0)
    order = 3 if (nr >= 4 and nc >= 4) else (1 if (nr >= 2 and nc >= 2) else 0)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    coords = np.stack([gy.ravel(), gx.ravel()])
    out = ndimage.map_coordinates(
        bg_mesh, coords, order=order, mode="nearest", prefilter=True
    ).reshape(h, w)
    return out


def psf_matched_significance(
    resid: np.ndarray,
    sigma_map: np.ndarray,
    kernel: np.ndarray,
) -> np.ndarray:
    """PSF-matched significance (matched-filter SNR) map, ``z_mf``.

    Convolves the residual with the unit-flux kernel ``k`` and divides by the
    noise propagated through the kernel::

        z_mf = (k (*) resid) / sqrt( (k^2 (*) sigma_map^2) )

    For locally constant noise this reduces to the standard normalization
    ``(k (*) resid) / (sigma * sqrt(sum k^2))`` — the SEP matched filter
    ``T = C^-1 S / sqrt(S^T C^-1 S)`` for a diagonal noise covariance
    ``C = diag(sigma^2)``.  This is the correct significance of a PSF-shaped
    source measured with the full kernel footprint: a Gaussian PSF of width
    ``sigma_g`` gains ``sigma_g * sqrt(pi)`` over the single peak pixel.
    """
    resid = np.asarray(resid, dtype=np.float64)
    sigma_map = np.asarray(sigma_map, dtype=np.float64)
    if resid.shape != sigma_map.shape:
        raise ValueError("resid and sigma_map must have the same shape")
    kern = np.asarray(kernel, dtype=np.float64)
    if kern.ndim != 2:
        raise ValueError("kernel must be a 2D array")
    kern = kern / max(float(kern.sum()), 1e-12)
    conv = signal.convolve2d(resid, kern, mode="same", boundary="symm")
    var_conv = signal.convolve2d(sigma_map**2, kern**2, mode="same", boundary="symm")
    return conv / np.sqrt(var_conv + 1e-12)


def fdr_threshold(
    z_values,
    q: float = 0.05,
    m_eff: int | None = None,
    multiplicity: int = 1,
) -> float:
    """Benjamini-Hochberg FDR threshold on z-scores.

    ``p_i = 1 - Phi(z_i)^multiplicity`` — the valid one-sided upper-tail null
    probability for a candidate that is the strongest of ``multiplicity``
    independent pixel draws (a local-maximum search over a PSF footprint); for
    ``multiplicity=1`` this reduces to ``Phi(-z_i)``.  BH rejects the largest
    set with ``p_(k) <= q*k/m``.  The family size ``m`` defaults to the
    number of tested z values; pass ``m_eff`` (e.g. the number of independent
    resolution elements, ``N_pix / psf_area``) — the family size never drops
    below the candidate count, which is what keeps the procedure conservative
    on a dense noise field.  Returns the z cutoff: all candidates with
    ``z >= cutoff`` are kept.  Returns ``inf`` when nothing passes.
    """
    z = np.asarray(z_values, dtype=np.float64)
    z = z[np.isfinite(z)]
    n = int(z.size)
    if n == 0:
        return float("inf")
    m = int(m_eff) if (m_eff is not None and int(m_eff) >= n) else n
    if m < 1:
        m = n
    mult = max(int(multiplicity), 1)
    p = 1.0 - norm.cdf(z) ** mult
    p = np.clip(p, 1e-300, 1.0)  # keep -ppf finite for exact-zero p
    p.sort()
    cut = None
    for k in range(n, 0, -1):
        if p[k - 1] <= q * k / m:
            cut = p[k - 1]
            break
    if cut is None:
        return float("inf")
    return float(-norm.ppf(cut))


def default_psf_kernel(sigma: float = 1.0, radius: int = 4) -> np.ndarray:
    """Default unit-flux Gaussian kernel (PSF model for faint stars).

    ``sigma ~ 1 px`` with a 9x9 footprint approximates the compact stars this
    pipeline recovers; the kernel is normalized to unit flux so the matched
    filter measures source flux in the same units as the residual field.
    """
    sigma = float(sigma)
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(np.float64)
    k = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma))
    k /= k.sum()
    return k


def psf_area(kernel: np.ndarray, frac: float = 0.01) -> float:
    """Effective PSF footprint area (px) inside a kernel.

    The number of pixels whose kernel weight exceeds ``frac`` of the peak —
    used as the family-size divisor for the FDR resolution-element correction
    (``m_eff = N_pix / psf_area``, capped by the candidate count).
    """
    k = np.asarray(kernel, dtype=np.float64)
    if k.size == 0:
        return 1.0
    return max(float((k > frac * k.max()).sum()), 1.0)
