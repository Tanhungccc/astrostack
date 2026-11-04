"""1-Click AI Auto-Optimize: non-destructive macro pipeline for a LINEAR stacked FITS master.

The pipeline runs five deterministic, keyword-controllable steps on an
already-stacked master FITS and writes a new file; the input is never
modified::

  1. auto_crop      — detect empty/black (or all-NaN) border rows/cols and
                      crop them away with a small margin (noise-tolerant).
  2. abe            — auto background extraction: robust per-cell background
                      estimate (darkest-quantile median + iterative sigma
                      clip, excluding stars/nebulosity) on a coarse grid,
                      fitted by a low-order 2D polynomial (numpy lstsq).
                      If the fit degenerates, falls back to subtracting the
                      global per-channel median.
  3. color calibration — reuses ``astrostack.color_calib.color_calibrate``
                      (background neutralization + star white balance).  If
                      it cannot be applied (mono / non-RGB data) it is
                      skipped gracefully with a CALIBFAIL header note.
  3.5 speckle calm  — deterministic speckle-calming denoise
                      (``_calm_speckle``, ``denoise_speckle=True``): a 2-px
                      median filter + very light gaussian (sigma 0.6) calms
                      single-frame speckle around recovered stars while the
                      original pixel values are restored at star-core sites
                      (luminance above sky + 8*MAD), so cores stay
                      bit-identical.
  4. smart_stretch  — arcsinh / MTF / GHS stretch with a virtual star mask:
                      bright pixels above a threshold keep a gentler
                      (identity) gain.  The stretch curve is monotonic
                      non-decreasing; output is never clipped below 0.
                      The histogram window is anchored on a ROBUST SKY
                      estimate by default (``window="sky"``: lo = sky
                      median, hi = sky median + ``sky_sigma`` * MAD) so the
                      faint nebula occupies a visible band even when the
                      bright percentile tail is dominated by recovered
                      stars; ``window="percentile"`` keeps the legacy
                      1st/99.9th-percentile limits.
  5. rl deconv      — optional Richardson-Lucy deconvolution
                      (``astrostack.deconvolution.apply_rl_deconvolution``)
                      with conservative defaults.  If the step produces any
                      inf or >5% NaN it is discarded and the previous
                      stretch result is kept (AIOPE5="fallback").

Output: ``<output_dir>/<stem>_AI_optimized.fits`` in channels-first
``(3, H, W)`` layout.  Provenance header cards: ``AIOPTPIPE=1``,
``AIOPE1..AIOPE5`` (per-step status: ok/skip/fallback), ``AIOWIN``
(stretch window mode: SKY / PERCENTILE), ``AIOSPEK`` (speckle-calming
step status) and the crop bbox ``CROPY0/1``, ``CROPX0/1``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, maximum_filter, median_filter

from astrostack.deconvolution import apply_rl_deconvolution
from astrostack.stretch import asinh_curve, ghs_curve, luminance, mtf_curve

__all__ = ["auto_optimize", "auto_crop", "abe_background_subtract", "smart_stretch"]


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _read_master(path: Path) -> tuple[np.ndarray, object, str]:
    """Read a master FITS into a channels-last float32 (H, W, 3) array.

    Returns ``(rgb, header, layout)``; ``layout`` is one of ``"mono"``,
    ``"channels_first"``, ``"channels_last"``.  Mono masters are replicated
    to three planes so the pipeline can run; color calibration is skipped
    for them (channels mismatch).
    """
    from astropy.io import fits

    with fits.open(path, mode="readonly", memmap=False) as hdul:
        hdu = next((h for h in hdul if getattr(h, "data", None) is not None), None)
        if hdu is None:
            raise ValueError(f"No image data in {path}")
        header = hdu.header.copy()
        data = np.asarray(hdu.data, dtype=np.float32)

    if data.ndim == 2:
        rgb = np.stack([data, data, data], axis=-1)
        layout = "mono"
    elif data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3:
        rgb = np.moveaxis(data, 0, -1)
        layout = "channels_first"
    elif data.ndim == 3 and data.shape[-1] == 3:
        rgb = data
        layout = "channels_last"
    else:
        raise ValueError(
            f"Unsupported master shape {data.shape}: expected (3,H,W) or (H,W,3)"
        )
    return rgb, header, layout


def _write_output(out_path: Path, rgb: np.ndarray, header: object, *, overwrite: bool) -> None:
    """Write the channels-first (3,H,W) FITS with provenance cards."""
    from astropy.io import fits

    out_data = np.moveaxis(np.asarray(rgb, dtype=np.float32), -1, 0)
    fits.PrimaryHDU(data=out_data, header=header).writeto(out_path, overwrite=overwrite)


# ---------------------------------------------------------------------------
# Step 1: auto-crop
# ---------------------------------------------------------------------------

def auto_crop(
    rgb: np.ndarray,
    margin: int = 8,
    max_fraction_removed: float = 0.9,
) -> tuple[np.ndarray, tuple[int, int, int, int], bool]:
    """Crop empty/black (or all-NaN) border rows/cols, tolerating small noise.

    A row/column counts as border when its NaN-safe median luminance is at or
    below ``3 * MAD`` (global robust noise floor).  Only the sides that
    actually contain a border run are shrunk further by ``margin``.
    Returns ``(cropped, bbox, changed)`` with bbox = (y0, y1, x0, x1).
    """
    h, w = rgb.shape[:2]
    bbox_orig = (0, h, 0, w)
    lum = luminance(rgb)
    finite = lum[np.isfinite(lum)]
    if finite.size < 64:
        return rgb, bbox_orig, False

    # Border rows/cols are empty/black: their max is ~0 (or tiny noise)
    # while interior rows always exceed a small fraction of the image peak.
    # A global MAD threshold would misclassify interior rows under a steep
    # background gradient, so we threshold on the row/col MAX instead.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        rowmax = np.nanmax(lum, axis=1)
        colmax = np.nanmax(lum, axis=0)
    peak = float(np.nanpercentile(lum, 99.9)) if finite.size else 0.0
    thr = max(1e-6, 1e-3 * peak)
    row_bad = ~np.isfinite(rowmax) | (rowmax <= thr)
    col_bad = ~np.isfinite(colmax) | (colmax <= thr)

    y0, y1 = 0, h
    while y0 < y1 and row_bad[y0]:
        y0 += 1
    while y1 > y0 and row_bad[y1 - 1]:
        y1 -= 1
    x0, x1 = 0, w
    while x0 < x1 and col_bad[x0]:
        x0 += 1
    while x1 > x0 and col_bad[x1 - 1]:
        x1 -= 1

    m = max(0, int(margin))
    y0 = min(y0 + (m if y0 > 0 else 0), h)
    y1 = max(y1 - (m if y1 < h else 0), 0)
    x0 = min(x0 + (m if x0 > 0 else 0), w)
    x1 = max(x1 - (m if x1 < w else 0), 0)

    # Sanity: never drop below a tiny image, never remove ~everything.
    if (y1 - y0) < 4 or (x1 - x0) < 4 or (
        (y1 - y0) * (x1 - x0) < (1.0 - max_fraction_removed) * h * w
    ):
        return rgb, bbox_orig, False

    bbox = (y0, y1, x0, x1)
    changed = bbox != bbox_orig
    return rgb[y0:y1, x0:x1], bbox, changed


# ---------------------------------------------------------------------------
# Step 2: ABE (auto background extraction)
# ---------------------------------------------------------------------------

def _cell_background(cell: np.ndarray, sigma: float) -> tuple[float | None, float]:
    """Robust background of one grid cell: median of the darkest quantile,
    then iterative sigma clip.  Returns (bg, weight); bg=None when the cell
    has too few valid pixels to estimate."""
    vals = cell[np.isfinite(cell)]
    if vals.size < 16:
        return None, 0.0
    low = vals[vals <= np.percentile(vals, 25)]
    if low.size < 16:
        low = vals
    med = float(np.median(low))
    mad = float(np.median(np.abs(low - med))) * 1.4826
    if mad <= 0.0:
        mad = float(np.std(low)) or 1e-9
    keep = low[np.abs(low - med) <= max(sigma, 0.0) * mad]
    if keep.size == 0:
        keep = low
    return float(np.median(keep)), float(keep.size)


def _fit_surface(
    values: list[float],
    xs: list[float],
    ys: list[float],
    weights: list[float],
    order: int = 2,
):
    """Fit a low-order 2D polynomial via numpy lstsq on normalized coords.

    Returns an evaluator ``f(xx, yy) -> ndarray`` or None when the fit
    degenerates (too few samples, ill-conditioned, non-finite solution).
    """
    n = len(values)
    if n < 5:
        return None
    X = np.asarray(xs, dtype=np.float64)
    Y = np.asarray(ys, dtype=np.float64)
    x0, y0 = float(np.mean(X)), float(np.mean(Y))
    sx = float(np.max(np.abs(X - x0))) or 1.0
    sy = float(np.max(np.abs(Y - y0))) or 1.0
    Xn = (X - x0) / sx
    Yn = (Y - y0) / sy

    cols = [np.ones(n), Xn, Yn]
    if order >= 2:
        cols += [Xn**2, Xn * Yn, Yn**2]
    if order >= 3:
        cols += [Xn**3, Xn**2 * Yn, Xn * Yn**2, Yn**3]
    A = np.column_stack(cols)
    cond = np.linalg.cond(A)
    if not np.isfinite(cond) or cond > 1e12:
        return None

    V = np.asarray(values, dtype=np.float64)
    W = np.sqrt(np.maximum(np.asarray(weights, dtype=np.float64), 1e-6))
    sol, *_ = np.linalg.lstsq(A * W[:, None], V * W, rcond=None)
    if not np.all(np.isfinite(sol)):
        return None

    def evaluate(xx, yy):
        xxn = (np.asarray(xx, dtype=np.float64) - x0) / sx
        yyn = (np.asarray(yy, dtype=np.float64) - y0) / sy
        res = sol[0] + sol[1] * xxn + sol[2] * yyn
        if order >= 2:
            res += sol[3] * xxn**2 + sol[4] * xxn * yyn + sol[5] * yyn**2
        if order >= 3:
            res += (
                sol[6] * xxn**3
                + sol[7] * xxn**2 * yyn
                + sol[8] * xxn * yyn**2
                + sol[9] * yyn**3
            )
        return res

    return evaluate


def abe_background_subtract(
    rgb: np.ndarray,
    grid_shape: tuple[int, int] = (8, 8),
    order: int = 2,
    sigma: float = 2.5,
) -> tuple[np.ndarray, dict] | None:
    """Subtract a smooth 2D polynomial background fitted on a coarse grid.

    Returns ``(out, info)`` or None — the caller then falls back to the
    global per-channel median subtraction.
    """
    h, w = rgb.shape[:2]
    gh = max(2, min(int(grid_shape[0]), h))
    gw = max(2, min(int(grid_shape[1]), w))
    # Degenerate input (e.g. an all-NaN master): percentiles over an empty
    # finite set raise inside numpy — report None so the caller's fallback
    # (global median subtraction) handles it instead of aborting.
    for c in range(3):
        if np.isfinite(rgb[..., c]).sum() < 64:
            return None
    ys = np.linspace(0, h, gh + 1).astype(int)
    xs = np.linspace(0, w, gw + 1).astype(int)

    cells: list[list[float]] = [[], [], []]
    cx_all: list[list[float]] = [[], [], []]
    cy_all: list[list[float]] = [[], [], []]
    wt_all: list[list[float]] = [[], [], []]
    for i in range(gh):
        y0, y1 = ys[i], ys[i + 1]
        cy = 0.5 * (y0 + y1)
        for j in range(gw):
            x0, x1 = xs[j], xs[j + 1]
            cx = 0.5 * (x0 + x1)
            cell = rgb[y0:y1, x0:x1, :]
            for c in range(3):
                bg, wt = _cell_background(cell[..., c], sigma)
                if bg is None:
                    continue
                cells[c].append(bg)
                cx_all[c].append(cx)
                cy_all[c].append(cy)
                wt_all[c].append(wt)

    surfaces = []
    scale = []
    for c in range(3):
        vals = rgb[..., c][np.isfinite(rgb[..., c])]
        lo = float(np.percentile(vals, 0.1))
        hi = float(np.percentile(vals, 99.9))
        scale.append(max(hi - lo, 1e-9))
        evaluator = _fit_surface(cells[c], cx_all[c], cy_all[c], wt_all[c], order=order)
        if evaluator is None:
            return None
        yy, xx = np.mgrid[0:h, 0:w]
        surf = evaluator(xx, yy).astype(np.float32)
        # Degeneracy guard: the surface must be finite and cannot exceed the
        # data range by a huge factor.  The 0.1–99.9 percentile spread is
        # small on uncalibrated pedestal-dominated frames, so the bound must
        # be generous (50x) or a legitimate smooth sky gradient (on the
        # order of the pedestal itself) would be rejected.
        if not np.all(np.isfinite(surf)) or np.max(np.abs(surf)) > 50.0 * scale[c]:
            return None
        surfaces.append(surf)

    background = np.stack(surfaces, axis=-1)
    out = rgb - background
    # Conservative clipping guard (uncalibrated pedestal-dominated frames):
    # if the smooth background exceeds the sky in dim areas the subtraction
    # clips a large fraction to 0.  Scale each channel's surface down until
    # at least `min_positive_frac` of samples stay positive.
    clip_scale = [1.0, 1.0, 1.0]
    for c in range(3):
        frac = float((out[..., c] > 0).mean())
        if frac < 0.98 and np.isfinite(background[..., c]).all():
            # Bisect the surface scale so exactly the requested fraction of
            # samples stays positive (robust to heavy-tail noise that a
            # percentile shortcut would miss).
            lo, hi = 0.0, 1.0
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                if float((rgb[..., c] - mid * background[..., c] > 0).mean()) >= 0.98:
                    lo = mid
                else:
                    hi = mid
            lam = lo
            out[..., c] = rgb[..., c] - lam * background[..., c]
            clip_scale[c] = round(float(lam), 6)
    np.clip(out, 0.0, None, out=out)
    info = {
        "grid_shape": (gh, gw),
        "order": order,
        "sigma": sigma,
        "surface_rms": float(np.sqrt(np.mean(background**2))),
        "clip_scale": clip_scale,
    }
    return out.astype(np.float32), info


def _subtract_global_median(rgb: np.ndarray) -> np.ndarray:
    """Fallback: subtract the robust per-channel median (clip at 0)."""
    out = rgb.astype(np.float32, copy=True)
    for c in range(3):
        vals = rgb[..., c][np.isfinite(rgb[..., c])]
        if vals.size:
            out[..., c] -= float(np.median(vals))
    np.clip(out, 0.0, None, out=out)
    return out


# ---------------------------------------------------------------------------
# Robust sky estimate (shared by the speckle-calm step and the sky window)
# ---------------------------------------------------------------------------

def _robust_sky_stats(lum: np.ndarray, stride: int = 4) -> tuple[float, float]:
    """Robust sky estimate of a luminance plane: ``(median, MAD)``.

    MAD is scaled by 1.4826 so it approximates the Gaussian standard
    deviation ("sigma-equivalent").  The luminance is subsampled with the
    given ``stride`` for speed — median and MAD are order statistics and
    insensitive to decimation, so a stride-4 grid keeps the estimate
    accurate at a fraction of the cost on large masters.
    """
    s = max(1, int(stride))
    sub = np.asarray(lum, dtype=np.float32)[::s, ::s]
    finite = sub[np.isfinite(sub)]
    if finite.size < 256:  # tiny image: use every pixel instead
        finite = np.asarray(lum, dtype=np.float32)[np.isfinite(lum)]
    if finite.size == 0:
        return 0.0, 1.0
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med))) * 1.4826
    if not np.isfinite(med):
        med = 0.0
    if not np.isfinite(mad) or mad <= 0.0:
        mad = float(np.std(finite))
    if not np.isfinite(mad) or mad <= 0.0:
        mad = 1e-9
    return med, mad


# ---------------------------------------------------------------------------
# Step 3.5: speckle-calming denoise (pre-stretch)
# ---------------------------------------------------------------------------

def _calm_speckle(
    rgb: np.ndarray,
    core_sigma: float = 8.0,
    median_size: int = 2,
    blur_sigma: float = 0.6,
    fill_sigma: float = 10.0,
) -> np.ndarray:
    """Calm single-frame speckle around recovered stars without blurring
    real star cores or the nebula.

    Star-recovered stacks carry speckle clusters (~15-25 px of noisy
    remnants) that survive stacking.  Each channel passes through a tiny
    rank filter (median, ``median_size`` px) and a very light gaussian
    (``blur_sigma``) — enough to smooth speckle, far too gentle to blur
    star cores or large-scale nebulosity — and the ORIGINAL values are
    restored at star-core sites: pixels whose luminance exceeds
    ``sky + core_sigma * MAD`` (sigma-equivalent) in the input.  Cores
    therefore stay bit-identical while their noisy surroundings and the
    sky floor are gently calmed.

    The smoothing input is core-free: core pixels are first filled with a
    local background estimate (masked normalized convolution over the
    non-core pixels, ``fill_sigma``; deterministic, no RNG).  Without this
    a 15-25 px speckle cluster feeds core energy through the small median
    window and the gaussian smears it into the very neighbourhood the pass
    is supposed to calm.  Non-finite pixels are restored verbatim.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        return rgb.copy()
    L = luminance(rgb)
    finite = L[np.isfinite(L)]
    if finite.size < 64:
        # Degenerate / all-NaN input: nothing to estimate from — pass through.
        return rgb.copy()

    sky_med, sky_mad = _robust_sky_stats(L)
    core_mask = np.isfinite(L) & (
        L > sky_med + max(float(core_sigma), 0.0) * sky_mad
    )
    nonfinite = ~np.isfinite(rgb)

    # Working copy with non-finite pixels parked at the sky level; they are
    # restored verbatim at the end (np.where keeps their original values).
    safe = np.where(nonfinite, np.float32(sky_med), rgb)

    smoothed = np.empty_like(rgb, dtype=np.float32)
    if core_mask.any():
        # Local background through the core regions: normalised convolution
        # of the non-core pixels.  Bridges 15-25 px speckle clusters and
        # saturated star cores so no core energy reaches the smooth pass.
        valid = ~core_mask
        w = gaussian_filter(valid.astype(np.float32), sigma=max(1.0, float(fill_sigma)))
        w_safe = np.maximum(w, 1e-6)
        for c in range(3):
            num = gaussian_filter(
                np.where(valid, safe[..., c], 0.0), sigma=max(1.0, float(fill_sigma))
            )
            bg = num / w_safe
            bg = np.where(w > 1e-3, bg, np.float32(sky_med))
            filled = np.where(core_mask, bg, safe[..., c])
            sm = median_filter(filled, size=max(1, int(median_size)), mode="nearest")
            smoothed[..., c] = gaussian_filter(sm, sigma=max(0.1, float(blur_sigma)))
    else:
        for c in range(3):
            sm = median_filter(safe[..., c], size=max(1, int(median_size)), mode="nearest")
            smoothed[..., c] = gaussian_filter(sm, sigma=max(0.1, float(blur_sigma)))

    restore = core_mask[..., None] | nonfinite
    out = np.where(restore, rgb, smoothed)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Step 4: smart stretch
# ---------------------------------------------------------------------------

def smart_stretch(
    rgb: np.ndarray,
    method: str = "asinh",
    stretch_factor: float = 6.0,
    midtones: float = 0.18,
    shadows_percentile: float = 1.0,
    highlights_percentile: float = 99.9,
    star_percentile: float = 99.7,
    star_mask_size: int = 15,
    star_halo: int = 21,
    mask_blur_sigma: float = 1.5,
    window: str = "percentile",
    sky_sigma: float = 16.0,
    sky_floor_sigma: float = 0.0,
) -> np.ndarray:
    """Stretch faint detail up while protecting bright stars.

    Histogram limits normalise the data; the stretch curve (asinh / MTF /
    GHS, all monotonic non-decreasing on [0, 1]) is applied to the
    luminance.  A virtual star mask (local maxima above ``star_percentile``,
    dilated and blurred) makes bright pixels keep the identity gain, i.e. a
    gentler stretch.  Output is remapped to the original ADU range and
    never clipped below 0.

    ``window`` selects how the limits are derived:

    - ``"percentile"`` — legacy behaviour: 1st and 99.9th percentile of the
      luminance.  On star-recovered data the bright tail is dominated by
      recovered stars, which pushes ``hi`` far up and crushes the faint
      nebula toward black.  Pixel values above ``hi`` keep their original
      ADU (no data loss above the white point).
    - ``"sky"`` — robust sky-anchored limits, computed on a stride-4
      subsampled grid in MAD (sigma-equivalent) units above the sky median:
      ``lo`` = sky median + ``sky_floor_sigma`` * MAD (noise floor),
      ``hi`` = sky median + ``sky_sigma`` * MAD (white point).
      ``sky_floor_sigma`` optionally pins a noise floor above the sky
      (``lo`` = sky median + ``sky_floor_sigma`` * MAD); 0.0 (default)
      recovers the plain ``lo = sky median`` anchor.  NOTE: a hard floor
      larger than ~1 sigma clips most of the sky to a single value, and
      downstream auto-display estimators (mode-of-sky-hump pedestal, GHS
      symmetry point) misread that clip spike and crush the nebula — keep
      the floor at 0 unless the display path is known to tolerate it.
      Everything above ``hi`` — stars and recovered-star speckle — saturates
      at ``hi`` in the OUTPUT (acceptable: the star mask identity gain keeps
      the halo unstretched, so cores stay clean flat white instead of
      curve-stretched garbage).  Compressing the tail is what makes the faint
      nebula occupy a visible band for any downstream display normalisation;
      keeping the original star ADU would leave the display percentile in
      the star tail and the nebula crushed.
      If the sky estimate degenerates (flat / non-finite image), the
      percentile limits are used as fallback.
    """
    window = str(window).lower()
    if window not in ("percentile", "sky"):
        raise ValueError(
            f"Unknown window mode: {window!r} (expected 'percentile' or 'sky')"
        )

    L = luminance(rgb)
    finite = L[np.isfinite(L)]
    if finite.size < 64:
        # Degenerate / all-NaN master: no usable histogram to derive limits
        # from — keep the pre-stretch image untouched instead of aborting
        # the whole pipeline (caller records the step as a fallback).
        return np.asarray(rgb, dtype=np.float32).copy()

    lo: float | None = None
    hi: float | None = None
    if window == "sky":
        sky_med, sky_mad = _robust_sky_stats(L)
        floor = max(float(sky_floor_sigma), 0.0)
        lo = float(sky_med) + floor * float(sky_mad)
        hi = float(sky_med) + max(float(sky_sigma), 1.0) * float(sky_mad)
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            lo = None  # degenerate sky estimate -> percentile fallback
    if lo is None:
        lo = float(np.percentile(finite, shadows_percentile))
        hi = float(np.percentile(finite, highlights_percentile))
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        lo, hi = float(np.min(finite)), float(np.max(finite))
    if hi <= lo:
        hi = lo + 1.0

    norm = np.clip((L - lo) / (hi - lo), 0.0, 1.0)
    if method == "asinh":
        curve = asinh_curve(norm, stretch_factor)
    elif method == "mtf":
        curve = mtf_curve(norm, midtones)
    elif method == "ghs":
        curve = ghs_curve(norm, stretch_factor, symmetry_point=0.05)
    else:
        raise ValueError(f"Unknown stretch method: {method!r}")

    # Virtual star mask: local maxima above the threshold, dilated + blurred.
    thresh = float(np.percentile(finite, star_percentile))
    peaks = (L == maximum_filter(L, size=max(3, int(star_mask_size)))) & (
        L > thresh
    ) & np.isfinite(L)
    if peaks.any():
        halo = binary_dilation(peaks, iterations=max(1, int(star_halo) // 2))
        b = gaussian_filter(halo.astype(np.float32), sigma=max(0.5, float(mask_blur_sigma)))
    else:
        b = np.zeros_like(L, dtype=np.float32)

    final_norm = (1.0 - b) * curve + b * norm
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(norm > 1e-9, final_norm / np.maximum(norm, 1e-9), 0.0)

    scaled = np.empty_like(rgb, dtype=np.float32)
    # Sky window: saturate the output tail at hi (see docstring) — the
    # original star ADU would keep any downstream display percentile in the
    # star tail and the nebula crushed.  Percentile window: legacy behaviour,
    # values above hi keep their original ADU.
    v_hi = 1.0 if window == "sky" else None
    for c in range(3):
        v = np.clip((rgb[..., c] - lo) / (hi - lo), 0.0, v_hi)
        scaled[..., c] = v * gain
    out = lo + scaled * (hi - lo)
    np.clip(out, 0.0, None, out=out)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Step 5: optional RL deconvolution with corruption fallback
# ---------------------------------------------------------------------------

def _deconv_step(
    stretched: np.ndarray,
    iterations: int,
    psf_size: int,
    nan_tolerance: float = 0.05,
) -> np.ndarray | None:
    """Apply RL deconvolution; return None when the result is corrupted."""
    try:
        candidate = apply_rl_deconvolution(
            stretched, iterations=int(iterations), psf_size=int(psf_size)
        )
    except Exception:
        return None
    if candidate is None or candidate.shape != stretched.shape:
        return None
    nan_frac = float(np.isnan(candidate).mean())
    if bool(np.isinf(candidate).any()) or nan_frac > nan_tolerance:
        return None
    return candidate.astype(np.float32)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def auto_optimize(
    input_path,
    output_dir,
    *,
    crop_margin: int = 8,
    enable_deconv: bool = True,
    sigma: float = 2.5,
    grid_shape: tuple[int, int] = (8, 8),
    abe_order: int = 2,
    stretch_method: str = "asinh",
    stretch_factor: float = 6.0,
    midtones: float = 0.18,
    star_percentile: float = 99.7,
    shadows_percentile: float = 1.0,
    highlights_percentile: float = 99.9,
    window: str = "sky",
    sky_sigma: float = 16.0,
    sky_floor_sigma: float = 0.0,
    denoise_speckle: bool = True,
    deconv_iterations: int = 10,
    deconv_psf_size: int = 15,
    overwrite: bool = True,
) -> dict:
    """Run the full 1-click AI auto-optimize pipeline on a LINEAR master FITS.

    ``window="sky"`` (default) anchors the smart-stretch histogram limits on
    a robust sky estimate: black point at sky + ``sky_floor_sigma`` * MAD
    (default 0 = the sky median itself), white point at sky +
    ``sky_sigma`` * MAD — the faint nebula stays visible on star-recovered
    data and the star tail saturates at the white point.
    ``window="percentile"`` restores the legacy 1st/99.9th-percentile
    limits.  ``denoise_speckle=True`` (default) runs the pre-stretch
    speckle-calming pass (``_calm_speckle``) that smooths recovered-star
    speckle while keeping real star cores bit-identical.

    Returns a summary dict with keys: ``output_path`` (Path), ``crop_bbox``
    (y0, y1, x0, x1), ``steps`` ({aiope1..aiope5: ok/skip/fallback,
    aiospek: ok/skip}), ``layout``, ``calib_note`` and ``calibrated``
    (False when color calibration was skipped).
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    rgb, header, layout = _read_master(input_path)
    steps: dict[str, str] = {}

    # --- 1. auto-crop -----------------------------------------------------
    cropped, bbox, changed = auto_crop(rgb, margin=crop_margin)
    steps["aiope1"] = "ok" if changed else "skip"

    # --- 2. ABE -----------------------------------------------------------
    abe_result = abe_background_subtract(
        cropped, grid_shape=grid_shape, order=abe_order, sigma=sigma
    )
    if abe_result is None:
        abe_sub = _subtract_global_median(cropped)
        steps["aiope2"] = "fallback"
    else:
        abe_sub, _abe_info = abe_result
        steps["aiope2"] = "ok"

    # --- 3. photometric color calibration ----------------------------------
    calibrated = abe_sub
    calib_note: str | None = None
    if layout == "mono":
        calib_note = "mono master: channels mismatch, color calibration skipped"
        steps["aiope3"] = "skip"
    else:
        from astrostack.color_calib import color_calibrate

        try:
            res = color_calibrate(calibrated, n_stars=200, enable_fallback=True)
            calibrated = np.asarray(res.rgb, dtype=np.float32)
            steps["aiope3"] = "ok"
        except Exception as exc:  # graceful skip with header note
            calib_note = f"color_calibrate failed: {exc}"
            steps["aiope3"] = "skip"

    # --- 3.5 speckle-calming denoise (pre-stretch) ---------------------------
    if denoise_speckle:
        calibrated = _calm_speckle(calibrated)
        steps["aiospek"] = "ok"
    else:
        steps["aiospek"] = "skip"

    # --- 4. smart stretch ---------------------------------------------------
    stretched = smart_stretch(
        calibrated,
        method=stretch_method,
        stretch_factor=stretch_factor,
        midtones=midtones,
        shadows_percentile=shadows_percentile,
        highlights_percentile=highlights_percentile,
        star_percentile=star_percentile,
        window=window,
        sky_sigma=sky_sigma,
        sky_floor_sigma=sky_floor_sigma,
    )
    steps["aiope4"] = "ok"

    # --- 5. optional RL deconvolution --------------------------------------
    final = stretched
    if not enable_deconv:
        steps["aiope5"] = "skip"
    else:
        candidate = _deconv_step(stretched, deconv_iterations, deconv_psf_size)
        if candidate is None:
            steps["aiope5"] = "fallback"
        else:
            final = candidate
            steps["aiope5"] = "ok"

    # --- output -------------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{input_path.stem}_AI_optimized.fits"
    header["AIOPTPIPE"] = "1"
    header["AIOPE1"] = steps["aiope1"]
    header["AIOPE2"] = steps["aiope2"]
    header["AIOPE3"] = steps["aiope3"]
    header["AIOPE4"] = steps["aiope4"]
    header["AIOPE5"] = steps["aiope5"]
    header["AIOWIN"] = "SKY" if str(window).lower() == "sky" else "PERCENTILE"
    header["AIOSPEK"] = steps.get("aiospek", "skip")
    header["CROPY0"] = int(bbox[0])
    header["CROPY1"] = int(bbox[1])
    header["CROPX0"] = int(bbox[2])
    header["CROPX1"] = int(bbox[3])
    if steps["aiope3"] == "skip":
        header["CALIBFAIL"] = "1"
    _write_output(out_path, final, header, overwrite=overwrite)

    return {
        "output_path": out_path,
        "crop_bbox": bbox,
        "steps": steps,
        "layout": layout,
        "calib_note": calib_note,
        "calibrated": steps["aiope3"] == "ok",
    }
