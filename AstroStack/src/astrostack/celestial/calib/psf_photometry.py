"""Forced PSF photometry at catalog positions (card 44 §2.5).

Measured lesson (card 43 §12): on bright-background nebula fields
(NGC 7293, peak/background ≈ 1.1) plain aperture + annulus photometry
floods and the PCC fit collapses (scatter ≈ 46 in ratio units).  Siril
wins that field with PSF minimisation at catalog positions
(``photometric_cc.c:437 psf_get_minimisation``).  This module reimplements
the same idea cleanly: **forced** photometry — the projected catalog
position seeds a small centroid refinement, then a fixed-σ Gaussian +
constant background is fitted per channel by linear least squares with
one outlier-clip pass.  Background is a fitted parameter, so bright
nebular backgrounds do not bias the flux the way a median annulus does.

Noise for the S/N gate is robust (1.4826·MAD of the fit residuals inside
the fitting window), so large-scale nebular structure outside the PSF
core does not masquerade as measurement noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PSFPhotParams:
    """Parameters with sources (card 44 §2.5)."""

    half_box: int = 25  # cutout half-size; covers centroid search + fit window
    psf_sigma_px: float = 1.6  # typical Seestar FWHM ≈ 3.7"/3.74 ≈ 1.5-2 px;
    # engines estimating per-image sigma override this.
    fit_radius_sigma: float = 4.0  # Gaussian fit window = ±4σ around centre:
    # tight enough that nebular gradients stay nearly constant inside.
    max_shift_px: float = 4.0  # reject if refined centre drifts further
    # (WCS error budget: header-WCS NGC 7293 median offset ~1 px, card 43 §12).
    clip_sigma: float = 3.0  # one neighbour-clip pass on the residual
    min_amplitude_snr: float = 3.0  # amplitude S/N gate (A / robust MAD noise);
    # measured 2026-11-15 on NGC 7293: a mag-9 star has amp/noise ≈ 3.5
    # (contrast ~50 units over bg noise 13) — gate 5 starved the field to
    # 3 stars; the robust median fit handles the surviving noise.


@dataclass
class PSFPhotResult:
    """Per-star fluxes and flags (rows parallel to the input positions)."""

    fluxes: np.ndarray  # (N, 3), NaN where unusable
    flags: list[list[str]] = field(default_factory=list)


def _gaussian_basis(shape: tuple[int, int], cx: float, cy: float, sigma: float) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return np.exp(-r2 / (2.0 * sigma * sigma))


def _refine_centroid(cutout_sum: np.ndarray, cx: float, cy: float, max_shift: float) -> tuple[float, float, bool]:
    """Quadratic-weighted centroid in a ±3 px window around (cx, cy).

    Returns (x, y, moved_ok).  Falls back to the seeded position when the
    window is background-dominated (peak ≈ background on nebula fields),
    which is exactly the forced-photometry contract.
    """
    h, w = cutout_sum.shape
    r = 3
    x0, y0 = int(round(cx)), int(round(cy))
    if not (r <= x0 < w - r and r <= y0 < h - r):
        return cx, cy, False
    win = cutout_sum[y0 - r : y0 + r + 1, x0 - r : x0 + r + 1].astype(float)
    win -= np.median(win)
    np.clip(win, 0.0, None, out=win)
    total = win.sum()
    if total <= 1e-12:
        return cx, cy, False
    yy, xx = np.mgrid[0 : win.shape[0], 0 : win.shape[1]]
    nx, ny = x0 - r + float((win * xx).sum() / total), y0 - r + float((win * yy).sum() / total)
    if np.hypot(nx - cx, ny - cy) > max_shift:
        return cx, cy, False
    return nx, ny, True


def _fit_star_channel(
    cutout: np.ndarray, gx: float, gy: float, sigma: float,
    fit_half: int, clip_sigma: float,
) -> tuple[float, float, float] | None:
    """Gaussian + background-plane linear fit inside ±fit_half.

    Basis ``[G, 1, x, y]`` — the fitted plane absorbs nebular gradients
    inside the window (measured 2026-11-15: a constant background left the
    Helix master's strong gradient in the residuals, inflating the robust
    noise and starving the S/N gate).  Returns (amp, bg, noise) with
    ``noise`` = robust residual scale 1.4826·MAD.
    """
    sub3 = np.asarray(cutout, float)
    if sub3.ndim == 3:
        sub3 = sub3[..., 0]
    h, w = sub3.shape
    x0, y0 = int(round(gx)), int(round(gy))
    r = min(fit_half, min(x0, y0, w - 1 - x0, h - 1 - y0))
    if r < 3:
        return None
    sub = sub3[y0 - r : y0 + r + 1, x0 - r : x0 + r + 1]
    g_basis = _gaussian_basis(sub.shape[:2], gx - (x0 - r), gy - (y0 - r), sigma)
    yy, xx = np.mgrid[0 : sub.shape[0], 0 : sub.shape[1]]
    A = np.stack(
        [g_basis.ravel(), np.ones(g_basis.size),
         xx.ravel().astype(float), yy.ravel().astype(float)],
        axis=1,
    )
    y = sub.ravel()
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    keep = resid <= clip_sigma * max(float(np.std(resid)), 1e-12)
    if keep.sum() >= 0.5 * y.size:
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        resid = y[keep] - A[keep] @ coef
    amp, bg = float(coef[0]), float(coef[1])
    mad = float(np.median(np.abs(resid - np.median(resid))))
    return amp, bg, 1.4826 * mad


def forced_psf_photometry(
    rgb: np.ndarray, xs: np.ndarray, ys: np.ndarray, params: PSFPhotParams | None = None
) -> PSFPhotResult:
    """Measure flux at given pixel positions (catalog-forced, card 44 §2.5).

    Args:
        rgb: (H, W, 3) linear image.
        xs, ys: projected catalog positions (pixels, 0-indexed).
        params: PSF/box parameters.

    Returns:
        PSFPhotResult with fluxes (N, 3) — NaN rows where measurement
        failed — and per-star flag lists.  Callers gate on the flags.

    Flux convention: ``A · 2πσ²`` where A is the fitted Gaussian amplitude
    (closed-form linear model, no nonlinear optimiser — measure-first).
    """
    p = params or PSFPhotParams()
    rgb = np.asarray(rgb, float)
    H, W = rgb.shape[:2]
    hb = p.half_box
    fit_half = max(6, int(round(p.fit_radius_sigma * p.psf_sigma_px)))
    n = len(xs)
    fluxes = np.full((n, 3), np.nan)
    flags: list[list[str]] = []
    for i in range(n):
        fl: list[str] = []
        cx, cy = int(round(float(xs[i]))), int(round(float(ys[i])))
        if not (hb <= cx < W - hb and hb <= cy < H - hb):
            flags.append(["near_edge"])
            continue
        cutout = rgb[cy - hb : cy + hb + 1, cx - hb : cx + hb + 1, :]
        gx, gy, _ = _refine_centroid(
            cutout.sum(axis=2), cx - (cx - hb), cy - (cy - hb), p.max_shift_px
        )
        star_flux = np.empty(3)
        ok = True
        for ch in range(3):
            fitted = _fit_star_channel(
                cutout[..., ch], gx, gy, p.psf_sigma_px, fit_half, p.clip_sigma
            )
            if fitted is None:
                ok = False
                fl.append("fit_window_outside")
                break
            amp, _bg, noise = fitted
            if amp <= 0.0:
                ok = False
                fl.append("nonpositive_amplitude")
                break
            if noise <= 0.0:
                noise = max(abs(_bg) * 1e-3, 1e-12)
            if amp / noise < p.min_amplitude_snr:
                ok = False
                fl.append("low_snr")
                break
            star_flux[ch] = amp * 2.0 * np.pi * p.psf_sigma_px**2
        if not ok:
            flags.append(fl)
            continue
        fluxes[i] = star_flux
        flags.append(fl)
    return PSFPhotResult(fluxes=fluxes, flags=flags)


def estimate_psf_sigma(
    rgb: np.ndarray, xs: np.ndarray, ys: np.ndarray,
    *, params: PSFPhotParams | None = None,
    sigma_grid: np.ndarray | None = None, max_stars: int = 30,
) -> float:
    """Per-image PSF σ estimate from the brightest catalog positions.

    For up to ``max_stars`` positions, fits Gaussian+background over a σ
    grid (1.0–6.0 px, median image sampling of the canon masters) and
    returns the median best-σ.  Used by the v2 engine so a hard-coded
    1.6 px cannot starve the 4K masters (measured 2026-11-15: NGC 7293
    recovered 2/900 stars with fixed σ=1.6 — the mosaic PSF is broader).
    """
    p = params or PSFPhotParams()
    rgb = np.asarray(rgb, float)
    H, W = rgb.shape[:2]
    hb = p.half_box
    if sigma_grid is None:
        sigma_grid = np.arange(1.0, 6.01, 0.25)
    best: list[float] = []
    for i in range(min(max_stars, len(xs))):
        cx, cy = int(round(float(xs[i]))), int(round(float(ys[i])))
        if not (hb <= cx < W - hb and hb <= cy < H - hb):
            continue
        cutout = rgb[cy - hb : cy + hb + 1, cx - hb : cx + hb + 1, :]
        gx, gy, _ = _refine_centroid(
            cutout.sum(axis=2), cx - (cx - hb), cy - (cy - hb), p.max_shift_px
        )
        best_sigma, best_cost = None, None
        for sg in sigma_grid:
            fitted = _fit_star_channel(
                cutout.sum(axis=2), gx, gy, float(sg), max(6, int(4 * sg)), p.clip_sigma
            )
            if fitted is None or fitted[0] <= 0:
                continue
            cost = fitted[2] / fitted[0]  # robust noise per unit amplitude
            if best_cost is None or cost < best_cost:
                best_cost, best_sigma = cost, float(sg)
        if best_sigma is not None:
            best.append(best_sigma)
    if not best:
        return p.psf_sigma_px
    return float(np.median(best))


def forced_aperture_plane_photometry(
    rgb: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    params: PSFPhotParams | None = None,
    *,
    saturation_threshold: float | None = None,
) -> PSFPhotResult:
    """Curve-of-growth aperture photometry over a fitted local background plane.

    Audit finding (2026-12-03, M 45 / M 33 vs GAIA-WB): forcing one shared fixed
    ``psf_sigma_px`` Gaussian across R, G, B channels systematically
    underestimates wider-PSF R and B wings relative to the denser-sampled
    Bayer-G core when ``estimate_psf_sigma`` selects ``1.0-1.25 px`` (pulling
    both ``R/G`` and ``B/G`` gains up ~12-15%, tinting Pleiades haloes lavender).

    This method refines the centroid around ``(xs, ys)``, fits a local linear
    sky/nebula plane ``[1, dx, dy]`` on a clipped outer annulus
    ``[r_ap + 1.5, r_ap + 6.5]`` (preserving NGC 7293 bright sloping-background
    immunity), rejects saturated stars (``peak >= sat_cut``), and integrates
    background-subtracted star flux inside ``r_ap = max(4.5, 3.0 * sigma_px)``.
    """
    p = params or PSFPhotParams()
    arr = np.asarray(rgb, dtype=np.float64)
    H, W = arr.shape[:2]
    r_ap = max(5.0, 3.0 * float(p.psf_sigma_px))
    r_in = r_ap + 2.0
    r_out = r_in + 5.0
    hb = max(int(p.half_box), int(np.ceil(r_out)) + 2)
    if saturation_threshold is not None:
        sat_cut = float(saturation_threshold)
    else:
        arr_max = float(np.nanmax(arr)) if np.isfinite(arr).any() else 0.0
        sat_cut = 55000.0 if arr_max > 20000.0 else float("inf")

    n = len(xs)
    fluxes = np.full((n, 3), np.nan, dtype=np.float64)
    flags: list[list[str]] = []
    win_n = 2 * hb + 1
    yy_base, xx_base = np.mgrid[0:win_n, 0:win_n].astype(np.float64)

    for i in range(n):
        cx, cy = int(round(float(xs[i]))), int(round(float(ys[i])))
        if not (hb <= cx < W - hb and hb <= cy < H - hb):
            flags.append(["near_edge"])
            continue
        cut = arr[cy - hb : cy + hb + 1, cx - hb : cx + hb + 1, :]
        if not np.isfinite(cut).all():
            flags.append(["non_finite"])
            continue
        gx, gy, _ = _refine_centroid(cut.sum(axis=2), float(hb), float(hb), p.max_shift_px)
        dx = xx_base - gx
        dy = yy_base - gy
        rr2 = dx * dx + dy * dy
        ap = rr2 <= (r_ap * r_ap)
        n_ap = int(ap.sum())
        if n_ap < 9:
            flags.append(["fit_window_outside"])
            continue
        if float(np.max(cut[ap])) >= sat_cut:
            flags.append(["saturated"])
            continue
        ann = (rr2 >= (r_in * r_in)) & (rr2 <= (r_out * r_out))
        n_ann = int(ann.sum())
        if n_ann < 20:
            flags.append(["fit_window_outside"])
            continue

        A = np.column_stack([np.ones(n_ann, dtype=np.float64), dx[ann], dy[ann]])
        Ap = np.column_stack([np.ones(n_ap, dtype=np.float64), dx[ap], dy[ap]])
        Y_ann = cut[ann]  # (n_ann, 3)
        Y_ap = cut[ap]    # (n_ap, 3)
        coef_all, *_ = np.linalg.lstsq(A, Y_ann, rcond=None)
        res_all = Y_ann - A @ coef_all

        star_flux = np.empty(3, dtype=np.float64)
        ok = True
        fl: list[str] = []
        for ch in range(3):
            res = res_all[:, ch]
            med_r = float(np.median(res))
            mad = max(1.4826 * float(np.median(np.abs(res - med_r))), 1e-12)
            keep = res <= float(p.clip_sigma) * mad
            if int(keep.sum()) >= max(12, n_ann // 2) and not keep.all():
                c_ch, *_ = np.linalg.lstsq(A[keep], Y_ann[keep, ch], rcond=None)
                res_k = Y_ann[keep, ch] - A[keep] @ c_ch
                med_k = float(np.median(res_k))
                mad = max(1.4826 * float(np.median(np.abs(res_k - med_k))), 1e-12)
            else:
                c_ch = coef_all[:, ch]
            bg_ap = Ap @ c_ch
            flux = float((Y_ap[:, ch] - bg_ap).sum())
            if flux <= 0.0:
                ok = False
                fl.append("nonpositive_amplitude")
                break
            snr = flux / max(np.sqrt(float(n_ap)) * mad, 1e-12)
            if snr < float(p.min_amplitude_snr):
                ok = False
                fl.append("low_snr")
                break
            star_flux[ch] = flux
        if not ok:
            flags.append(fl)
            continue
        fluxes[i] = star_flux
        flags.append(fl)
    return PSFPhotResult(fluxes=fluxes, flags=flags)


__all__ = [
    "PSFPhotParams",
    "PSFPhotResult",
    "forced_psf_photometry",
    "forced_aperture_plane_photometry",
    "estimate_psf_sigma",
]
