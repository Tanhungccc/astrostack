r"""Stage 3 QA — PSF measurement that cannot flatter the wrong side.

Two rules the repo already paid for (AGENTS gotchas, cards 47/50/52) are
enforced here rather than trusted:

* **Never compare metrics taken on planes of different sampling.**  Everything
  in this module works on the caller's array as-is; the head-to-head helper
  :func:`compare_reconstructions` refuses inputs whose shapes differ.
* **NaN is a state, not a value** (lesson S22): every reduction runs on finite
  samples and reports ``nan_fraction``.

The width estimator is the *pixel-free* Moffat of PSFEx (Bertin et al. 2010,
A&A 508, 943, §3.4): the model is integrated over each pixel with
Gauss-Legendre nodes instead of sampled at its centre, which is what makes the
fitted FWHM honest on **undersampled** data — exactly the regime ZEPHYR exists
for, where a sampled model biases FWHM low and a stretched Gaussian biases it
high.  The moments estimator (fixed 9x9 window, card 47) is kept as the cheap
cross-check because it needs no optimizer and cannot fail to converge.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from zephyr.types import MoffatPSF, ReconReport, ZephyrError, robust_sky_stats

__all__ = [
    "find_stars",
    "moments_psf",
    "fit_moffat_pixel_free",
    "halo_depth",
    "measure_ringing",
    "recon_report",
    "compare_reconstructions",
    "phot_aperture_correction",
    "PROFILE_METRICS",
]

# 3x3 Gauss-Legendre nodes/weights per pixel axis (nodes on [-1/2, 1/2]).
_GL_ORDER = 3
_GLX, _GLW = np.polynomial.legendre.leggauss(_GL_ORDER)
_GLX = 0.5 * _GLX
_GLW = 0.5 * _GLW
FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))     # 2.35482
MIN_SEPARATION_PX = 20.0     # card 47 isolation rule, scaled to these crops
EDGE_MARGIN_PX = 10.0
FIXED_WINDOW = 9             # card 47: cross-channel-comparable moment window
K_DETECT = 8.0               # star = local max above sky + K * sigma


def _local_maxima(img: np.ndarray, sky: float, sigma: float) -> np.ndarray:
    """8-neighbourhood local maxima above ``sky + K_DETECT * sigma``."""
    a = np.asarray(img, dtype=np.float64)
    peak = a.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            peak = np.maximum(peak, np.roll(np.roll(a, dy, 0), dx, 1))
    hits = (a >= peak) & (a > sky + K_DETECT * sigma)
    h, w = a.shape
    hits[: int(EDGE_MARGIN_PX)] = False
    hits[h - int(EDGE_MARGIN_PX):] = False
    hits[:, : int(EDGE_MARGIN_PX)] = False
    hits[:, w - int(EDGE_MARGIN_PX):] = False
    return hits


def find_stars(image: np.ndarray, sky: float | None = None,
               sigma: float | None = None, ceiling: float | None = None):
    """Isolated, non-saturating star positions (card 47 anti-self-deception).

    Returns an array of ``(row, col)`` with mutual distance
    ``>= MIN_SEPARATION_PX`` so a PSF measurement never sees a neighbour.
    """
    a = np.asarray(image, dtype=np.float64)
    if a.ndim != 2:
        raise ZephyrError(f"find_stars needs (H, W), got {a.shape}")
    st = robust_sky_stats(a)
    sky = st.median if sky is None else float(sky)
    sigma = max(st.sigma, 1e-12) if sigma is None else float(sigma)
    hits = _local_maxima(a, sky, sigma)
    ys, xs = np.nonzero(hits)
    if ys.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    order = np.argsort(-a[ys, xs])
    ys, xs = ys[order], xs[order]
    keep_y: list[int] = []
    keep_x: list[int] = []
    for y, x in zip(ys, xs):
        if ceiling is not None and a[y, x] >= 0.98 * float(ceiling):
            continue
        ok = True
        for ky, kx in zip(keep_y, keep_x):
            if (ky - y) ** 2 + (kx - x) ** 2 < MIN_SEPARATION_PX ** 2:
                ok = False
                break
        if ok:
            keep_y.append(int(y))
            keep_x.append(int(x))
    return np.stack([np.asarray(keep_y, dtype=np.int64),
                     np.asarray(keep_x, dtype=np.int64)], axis=1)


def moments_psf(image: np.ndarray, positions: np.ndarray, sky: float | None = None,
                sample_step: float = 1.0):
    r"""Card-47 fixed-window second moments: FWHM, elongation, centroid, flux.

    ``flux`` is the sky-subtracted sum over the window (the quantity drizzle
    claims to conserve), ``fwhm`` is the Gaussian equivalent
    ``2 sqrt(2 ln2) sqrt(lam_major)`` of the largest second moment.

    ``sample_step`` is the output pixel size in **input** pixels (drizzle at
    ``S = 2`` -> ``sample_step = 2``).  Widths come back divided by it, so a
    supersampled master and a native one are compared in the same unit; without
    it the fixed ``FIXED_WINDOW`` moment box is only ``9/S`` input pixels wide
    and truncates a star that is perfectly resolved on the native grid, which
    reads as *sharper than truth* (measured: FWHM 4.38 vs 5.36 at S=2 before
    this normalization existed).
    """
    a = np.asarray(image, dtype=np.float64)
    st = robust_sky_stats(a)
    sky = st.median if sky is None else float(sky)
    step = float(sample_step)
    if step <= 0.0 or not np.isfinite(step):
        raise ZephyrError(f"sample_step must be > 0, got {sample_step!r}")
    r = int(math.ceil(FIXED_WINDOW * max(step, 1.0))) // 2
    h, w = a.shape
    rows: list[list[float]] = []
    for y, x in np.asarray(positions, dtype=np.int64):
        if not (r <= y < h - r and r <= x < w - r):
            continue
        box = a[y - r:y + r + 1, x - r:x + r + 1] - sky
        finite = np.isfinite(box)
        if not finite.any():
            continue
        z = np.where(finite, box, 0.0)
        z = np.clip(z, 0.0, None)
        tot = z.sum()
        if tot <= 0.0:
            continue
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        cx = float((z * xx).sum() / tot)
        cy = float((z * yy).sum() / tot)
        mxx = float((z * (xx - cx) ** 2).sum() / tot)
        myy = float((z * (yy - cy) ** 2).sum() / tot)
        mxy = float((z * (xx - cx) * (yy - cy)).sum() / tot)
        tr = mxx + myy
        det = mxx * myy - mxy * mxy
        disc = max(tr * tr / 4.0 - det, 0.0)
        lam_hi = tr / 2.0 + math.sqrt(disc)
        lam_lo = max(tr / 2.0 - math.sqrt(disc), 1e-12)
        rows.append([
            FWHM_PER_SIGMA * math.sqrt(lam_hi) / step,
            FWHM_PER_SIGMA * math.sqrt(lam_lo) / step,
            math.sqrt(lam_hi / lam_lo),
            float(x) + cx, float(y) + cy, float(tot),
            float(np.max(box)) if box.size else 0.0,
        ])
    if not rows:
        return {}
    arr = np.asarray(rows, dtype=np.float64)
    med = np.median(arr, axis=0)
    n = arr.shape[0]
    se = 1.2533 * np.median(np.abs(arr - med), axis=0) / math.sqrt(max(n, 1))
    return {
        "fwhm_px": float(med[0]), "fwhm_se": float(se[0]),
        "fwhm_minor": float(med[1]), "elongation": float(med[2]),
        "n_stars": int(n), "centroid_x": float(med[3]), "centroid_y": float(med[4]),
        "flux": float(med[5]), "peak": float(med[6]),
    }


def _moffat_grid(params: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Box-integrated elliptical Moffat over a whole crop (PSFEx eq. 22-24).

    Each pixel value is the mean of the model over ``3x3`` Gauss-Legendre nodes
    inside the pixel square, i.e. the *exact* integral to ``1e-13`` for a
    smooth model — sampling at the pixel centre would bias FWHM low on
    undersampled data, which is the regime this engine exists for.
    """
    amp, bg, xc, yc, e, theta, beta, eta = params
    ct, stt = math.cos(theta), math.sin(theta)
    scale = math.sqrt(4.0 * (2.0 ** (1.0 / beta) - 1.0)) / eta
    wy = 1.0 / max(e, 1e-6)
    out = np.zeros(gx.shape, dtype=np.float64)
    weight = 0.0
    for xi, wi in zip(_GLX, _GLW):
        for yi, wj in zip(_GLX, _GLW):
            dx = (gx + xi) - xc
            dy = (gy + yi) - yc
            xr = scale * (ct * dx + stt * dy * wy)
            yr = scale * (-stt * dx + ct * dy * wy)
            out += (wi * wj) * amp * (1.0 + xr * xr + yr * yr) ** (-beta)
            weight += wi * wj
    return out / weight + bg


def fit_moffat_pixel_free(
    image: np.ndarray, y0: int, x0: int, half: int = 6, beta0: float = 2.5,
    eta0: float | None = None, noise_sigma: float | None = None,
) -> MoffatPSF:
    r"""Least-squares elliptical Moffat with exact pixel integration.

    Parameters: ``amp, bg, xc, yc, e(=b/a), theta, beta, eta`` with
    ``eta = FWHM_mean`` in pixels, so ``fwhm_px = eta`` directly
    (PSFEx: ``FWHM = (W_max + W_min)/2``, ``e = W_min/W_max``).
    ``noise_sigma`` sets the chi-square scale; it defaults to the frame MAD
    because a box centred on a star has no usable sky of its own.  A failed
    convergence raises — a QA number that silently returns NaN is how card
    47's starless master got approved.
    """
    from scipy.optimize import least_squares

    a = np.asarray(image, dtype=np.float64)
    h, w = a.shape
    if not (half <= y0 < h - half and half <= x0 < w - half):
        raise ZephyrError(f"star at ({y0},{x0}) is closer than {half} px to the edge")
    yy, xx = np.mgrid[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1]
    data = a[y0 - half:y0 + half + 1, x0 - half:x0 + half + 1]
    if not np.all(np.isfinite(data)):
        raise ZephyrError("Moffat fit refuses NaN inside the fitting box")
    eta = 2.5 if eta0 is None else float(eta0)
    p0 = np.array([max(float(np.max(data)) - float(np.median(a)), 1e-6),
                   float(np.median(a)), float(x0), float(y0), 0.9, 0.0, beta0, eta])
    flat_d = data.ravel()
    scale = float(robust_sky_stats(a).sigma) if noise_sigma is None else float(noise_sigma)
    scale = max(scale, 1e-12)

    def resid(p: np.ndarray) -> np.ndarray:
        return (_moffat_grid(p, xx, yy) - data).ravel() / scale

    lo = [0.0, -np.inf, x0 - 3, y0 - 3, 0.05, -np.pi, 0.7, 0.4]
    hi = [np.inf, np.inf, x0 + 3, y0 + 3, 1.0, np.pi, 20.0, 12.0]
    try:
        sol = least_squares(resid, p0, bounds=(lo, hi), max_nfev=2000)
    except Exception as exc:  # noqa: BLE001 - surfaced as a domain error
        raise ZephyrError(f"Moffat fit at ({y0},{x0}) failed: {exc}") from exc
    if sol.status <= 0:
        raise ZephyrError(f"Moffat fit at ({y0},{x0}) did not converge: {sol.message}")
    amp, bg, xc, yc, e, theta, beta, etaf = sol.x
    chi2 = float(np.sum(sol.fun ** 2)) / max(len(flat_d) - len(p0), 1)
    flux = float(np.sum(_moffat_grid(sol.x, xx, yy) - bg))
    return MoffatPSF(
        fwhm_px=etaf, fwhm_major=etaf, fwhm_minor=etaf * e,
        ellipticity=1.0 - e, theta_rad=theta, beta=beta, amplitude=amp,
        background=bg, xc=xc, yc=yc, flux=flux, chi2_red=chi2,
    )


def halo_depth(image: np.ndarray, y: int, x: int, sky: float, peak: float,
               r_in: int = 4, r_out: int = 9) -> float:
    r"""Deepest negative annulus around a star, as a fraction of its peak.

    This is the artifact the source report attacks Lanczos-4 for ("vành tối
    nhân tạo quanh sao sáng"): an undershoot *relative to what the star itself
    is doing*, so it is comparable across brightnesses and across ADU scales
    (card 50: Siril's master lives at ~[0,1], ours at ~1200 ADU).
    """
    a = np.asarray(image, dtype=np.float64)
    h, w = a.shape
    lo = np.inf
    for dy in range(-r_out, r_out + 1):
        for dx in range(-r_out, r_out + 1):
            rad = math.hypot(dy, dx)
            if not (r_in <= rad <= r_out):
                continue
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and np.isfinite(a[yy, xx]):
                lo = min(lo, float(a[yy, xx]))
    if not np.isfinite(lo):
        return math.nan
    return float(max(sky - lo, 0.0) / max(peak, 1e-12))


def measure_ringing(image: np.ndarray, edge_value: float, sky: float,
                    width: int = 12) -> dict:
    """Overshoot / undershoot around the strongest step in ``image``.

    ``edge_value`` is the expected jump; the metric is reported **relative to
    the jump**, because that is what a dark halo around a star looks like in
    practice (card 02 §1.2: "vành tối nhân tạo quanh sao sáng").
    """
    a = np.asarray(image, dtype=np.float64)
    gy, gx = np.gradient(a)
    mag = np.hypot(gx, gy)
    iy, ix = np.unravel_index(int(np.argmax(mag)), mag.shape)
    lo = max(iy - width, 0)
    hi = min(iy + width + 1, a.shape[0])
    band = a[lo:hi, max(ix - 2, 0):min(ix + 3, a.shape[1])]
    jump = abs(float(edge_value))
    if jump <= 0.0:
        raise ZephyrError("edge_value must be non-zero")
    return {
        "row": iy, "col": ix,
        "overshoot": float(max(band.max() - (sky + jump), band.max() - sky - jump, 0.0)) / jump,
        "undershoot": float(max(sky - band.min(), 0.0)) / jump,
        "peak_to_peak_pct": float((band.max() - band.min()) / jump),
    }


PROFILE_METRICS = (
    "fwhm_px", "elongation", "flux_error_pct", "centroid_bias_px", "rmse",
    "undershoot_pct", "overshoot_pct", "psnr", "n_stars", "sigma_sky",
)


def recon_report(
    name: str, out: np.ndarray, truth: np.ndarray, *, sky: float | None = None,
    edge: dict | None = None, halo_at: tuple[int, int] | None = None,
    sample_step: float = 1.0, border_crop: int = 10,
) -> ReconReport:
    """Full metric set for one reconstruction against its ground truth."""
    a = np.asarray(out, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    if a.shape != t.shape:
        raise ZephyrError(f"shape mismatch {a.shape} vs {t.shape} (card 52: never "
                          "compare masters with different canvases)")
    st = robust_sky_stats(t)
    sky = st.median if sky is None else float(sky)
    stars = find_stars(t, sky=sky, sigma=st.sigma)
    m_out = moments_psf(a, stars, sky=sky, sample_step=sample_step) or {}
    m_true = moments_psf(t, stars, sky=sky, sample_step=sample_step) or {}
    flux_out = float(np.nansum(np.clip(a - sky, 0, None)))
    flux_true = float(np.nansum(np.clip(t - sky, 0, None)))
    mse = float(np.nanmean((a - t) ** 2))
    # INTERIOR error is the comparable one (council R2, attack 1): Siril's
    # calloc'd zero-fill border (opencv.cpp:135-143) put 98.9 % of a rival's
    # MSE in a 10 px rim, inverting a whole head-to-head table. Both numbers
    # are kept; the interior one is the kernel's own.
    c = int(border_crop)
    inner = (slice(c, -c), slice(c, -c)) if min(a.shape) > 2 * c + 4 else (Ellipsis,)
    mse_inner = float(np.nanmean((a - t)[inner] ** 2))
    peak = float(np.nanmax(t) - sky)
    psnr = 20.0 * math.log10(peak) - 10.0 * math.log10(mse) if mse > 0 else math.inf
    finite = np.isfinite(a) & np.isfinite(t)
    bias = math.nan
    if m_out and m_true:
        bias = math.hypot(m_out["centroid_x"] - m_true["centroid_x"],
                          m_out["centroid_y"] - m_true["centroid_y"])
    ring = measure_ringing(a, edge["jump"], sky) if edge else {}
    if halo_at is not None:
        peak_t = float(np.nanmax(t) - sky)
        halo = halo_depth(a, int(halo_at[0]), int(halo_at[1]), sky, peak_t)
    else:
        halo = math.nan
    return ReconReport(
        name=name,
        fwhm_px=float(m_out.get("fwhm_px", math.nan)),
        elongation=float(m_out.get("elongation", math.nan)),
        flux_error_pct=100.0 * (flux_out / flux_true - 1.0) if flux_true else math.nan,
        rmse=math.sqrt(mse),
        overshoot=float(ring.get("overshoot", math.nan)),
        undershoot=float(ring.get("undershoot", math.nan)),
        psnr=psnr,
        n_stars=int(m_out.get("n_stars", 0)),
        extra={
            "fwhm_truth": float(m_true.get("fwhm_px", math.nan)),
            "fwhm_se": float(m_out.get("fwhm_se", math.nan)),
            "centroid_bias_px": bias,
            "halo_depth": halo,
            "rmse_interior": math.sqrt(mse_inner),
            "sigma_sky": float(robust_sky_stats(a).sigma),
            "nan_fraction": float(1.0 - finite.mean()),
        },
    )


def compare_reconstructions(candidates: dict[str, np.ndarray], truth: np.ndarray,
                            *, sky: float | None = None, edge: dict | None = None,
                            halo_at: tuple[int, int] | None = None,
                            sample_step: float = 1.0,
                            order_by: str = "rmse") -> list[ReconReport]:
    """Rank reconstructions of the *same* field; refuses unequal canvases."""
    reports = [recon_report(n, img, truth, sky=sky, edge=edge, halo_at=halo_at,
                            sample_step=sample_step)
               for n, img in candidates.items()]
    key = order_by
    if key not in PROFILE_METRICS:
        raise ZephyrError(f"order_by must be one of {PROFILE_METRICS}")
    def _v(r: ReconReport) -> float:
        if key in r.extra:
            return float(r.extra[key])
        return float(getattr(r, key))
    return sorted(reports, key=_v)


def phot_aperture_correction(
    fwhm_px: float,
    radius_px: float,
    scale: float = 1.0,
    pixfrac: float = 0.8,
    beta: float = 3.5,
    phases: tuple = (0.0, 0.25, 0.5, 0.75),
) -> float:
    r"""Aperture correction for a drizzle master (card 04 §7.3.2, R4).

    The engine's drop is a **gather**: each output pixel ends up a weighted
    average of the input samples whose shrunk square covers it (``drizzle_accumulate``).
    For one frame on an integer-aligned grid the drop never reaches the
    neighbouring output pixel and the master is bit-exact — the broadening a
    real master shows comes from **stacking dithered frames**: sub-pixel
    offsets make the drops straddle pixels and the average smooths the PSF
    (R4 measured −5.0 % enclosed flux at r = 3 output px for S = 1).  The
    correction is therefore measured on the thing photometry meets: a master
    stacked from one frame per point of the sub-pixel dither grid ``phases``,
    each frame carrying the star at that offset and registered back by the
    applied shift.

    .. math:: C(r) = \frac{F_{\mathrm{ideal}}(r)/F_{\mathrm{ideal}}(\infty)}
                          {F_{\mathrm{master}}(r)/F_{\mathrm{master}}(\infty)},

    both enclosed fractions on the OUTPUT grid at the same aperture radius;
    correct aperture photometry on a ZEPHYR master by ``value * C(r)`` times
    the usual total-flux calibration.  The FRACTION form makes C independent
    of the engine's pixel-flux convention (``units="counts"`` divides values by
    ``S^2`` — flux per output pixel; ``units="cps"`` keeps surface brightness),
    which is exactly where a first version of this function invented a
    spurious ``C = 4.03`` at ``S = 2`` by mixing the two conventions.
    MEASURED through the real engine, not derived — the effective kernel is
    the composite of warp interpolation and the dither-dependent gather.
    The answer varies a few per cent with the user's real dither pattern;
    ``phases`` is the documented stand-in for it.

    ``fwhm_px`` and ``radius_px`` are in OUTPUT pixels.  The star is a Moffat
    of ``beta``; both apertures are centred on each image's own weighted
    centroid so no coordinate mapping between the grids is assumed.
    """
    for name, v in (("fwhm_px", fwhm_px), ("radius_px", radius_px),
                    ("scale", scale)):
        if not math.isfinite(v) or v <= 0.0:
            raise ZephyrError(f"{name} must be finite and > 0, got {v!r}")
    if scale < 1.0:
        raise ZephyrError(f"scale must be >= 1, got {scale!r}")
    if not (0.0 < pixfrac <= 1.0):
        raise ZephyrError(f"pixfrac must be in (0, 1], got {pixfrac!r}")
    if not math.isfinite(beta) or beta <= 1.0:
        raise ZephyrError(f"beta must be finite and > 1, got {beta!r}")
    if not phases:
        raise ZephyrError("phases must be non-empty")

    from zephyr.drizzle import zephyr_stack
    from zephyr.types import ZephyrConfig

    a_in = fwhm_px / scale / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    a_out = fwhm_px / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))

    def moffat_in(dx, dy):
        return (1.0 + (dx * dx + dy * dy) / (a_in * a_in)) ** (-beta)

    half_in = int(math.ceil((8.0 * fwhm_px + radius_px) / scale)) + 4
    n_in = 2 * half_in + 1
    c_in = (n_in - 1) / 2.0
    yy, xx = np.mgrid[0:n_in, 0:n_in]
    # kernel measurement, not calibration: the normalization/equalize stages
    # are orthogonal to the drop broadening this function measures
    params = ZephyrConfig(scale=scale, pixfrac=pixfrac, blot_gate=False,
                          steering_infill=False, cfa_luminance_guide=False,
                          frame_norm="none", equalize_cfa=False,
                          self_flat=False)
    dither = [(phx, phy) for phy in phases for phx in phases]
    frames = [moffat_in(xx - (c_in + dx), yy - (c_in + dy)) for dx, dy in dither]
    applied = [(-dx, -dy) for dx, dy in dither]
    master = zephyr_stack(frames, applied, params).image[0]
    cys, cxs = np.indices(master.shape)

    def _centre(img):
        w = np.nan_to_num(np.clip(img, 0.0, None), nan=0.0)
        tot = float(w.sum())
        return float((w * cxs).sum() / tot), float((w * cys).sum() / tot)

    mcx, mcy = _centre(master)
    # the truth is rendered on the OUTPUT grid, so its sigma is in OUTPUT
    # units (fwhm_px) — using the input-grid scale here understated the
    # reference star by S and fabricated a spurious S-dependence of C
    truth = (1.0 + ((cxs - mcx) ** 2 + (cys - mcy) ** 2) / (a_out * a_out)) ** (-beta)
    tcx, tcy = _centre(truth)

    def _aperture(img, cx, cy):
        r2 = (cxs - cx) ** 2 + (cys - cy) ** 2
        # NaN (uncovered output border) is a state, not a value: it stays out
        # of the enclosed fraction instead of poisoning the sum
        return float(np.nansum(img[r2 <= radius_px * radius_px]))

    f_master_r = _aperture(master, mcx, mcy)
    f_master_all = float(np.nansum(np.clip(master, 0.0, None)))
    f_truth_r = _aperture(truth, tcx, tcy)
    f_truth_all = float(np.nansum(np.clip(truth, 0.0, None)))
    if not math.isfinite(f_master_r) or f_master_r <= 0.0 or f_master_all <= 0.0:
        raise ZephyrError("master enclosed flux is not positive")
    return (f_truth_r / f_truth_all) / (f_master_r / f_master_all)


class SkyTilt:
    """Result of :func:`sky_tilt` (absolute, not ratio — see its docstring)."""

    __slots__ = ("tilt_adu", "tilt_pct", "se_adu", "se_pct", "sky", "n_tiles")

    def __init__(self, tilt_adu, tilt_pct, se_adu, se_pct, sky, n_tiles):
        self.tilt_adu = tilt_adu
        self.tilt_pct = tilt_pct
        self.se_adu = se_adu
        self.se_pct = se_pct
        self.sky = sky
        self.n_tiles = n_tiles

    def __repr__(self):
        return (f"SkyTilt(tilt={self.tilt_adu:.3f} ADU ({self.tilt_pct:.4f}%) "
                f"+- {self.se_adu:.3f} ADU, sky={self.sky:.1f}, "
                f"n={self.n_tiles})")


def sky_tilt(plane, *, tiles: int = 16, n_boot: int = 200, seed: int = 20261118):
    r"""Absolute sky TILT of a plane: least-squares gradient over sky tiles.

    Why absolute (ADU and % of sky WITH a standard error) and not the old
    ``bg_gradient_pct`` ratio alone: the ratio row proved unstable across
    pipeline rounds (0.055..0.081 — a spread larger than the differences it
    was meant to adjudicate) because its plane fit mixed nebula tiles with sky
    and had no uncertainty attached.  A measurement without an SE cannot
    decide close calls, and a ratio without the absolute value hides that
    both engines carry the SAME real sky tilt of the raw data.

    The fit spans the tile CENTRES (the same span convention as
    ``beauty_metrics._bg_gradient``, so the numbers stay comparable), the tiles
    are the darkest half (the sky, not the target, defines the background —
    the ``delta_e_sky`` rule), and the SE is a bootstrap over the sky tiles
    (resample with replacement, refit, std of the tilt).  The magnitude of a
    noisy gradient is biased upward; the bootstrap SE is exactly what tells
    you whether two such magnitudes differ.
    """
    arr = np.asarray(plane, dtype=np.float64)
    if arr.ndim != 2:
        raise ZephyrError(f"sky_tilt needs a 2-D plane, got {arr.shape}")
    H, W = arr.shape
    ys = np.linspace(0, H, tiles + 1).astype(int)
    xs = np.linspace(0, W, tiles + 1).astype(int)
    rows = []
    for i in range(tiles):
        for j in range(tiles):
            blk = arr[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if blk.size:
                v = float(np.nanmedian(blk))
                if np.isfinite(v):
                    rows.append((i, j, v))
    if len(rows) < 6:
        raise ZephyrError(f"sky_tilt: only {len(rows)} finite tiles")
    vals = np.array([r[2] for r in rows])
    ii_all = np.array([r[0] for r in rows], dtype=np.float64)
    jj_all = np.array([r[1] for r in rows], dtype=np.float64)
    span = float(tiles - 1)          # tile-centre span, beauty convention
    # DETREND-then-cut on the RESIDUALS, one-sided bright: selecting tiles on
    # the response itself (darkest-half) truncates the regression and shrinks
    # the slope toward 0 (measured: 0.418 vs a true 0.720 ADU); and the cut
    # side matters — sources are BRIGHT, an illumination corner is dark and
    # must stay.
    A_all = np.stack([np.ones_like(ii_all), ii_all, jj_all], axis=1)
    coef0, *_ = np.linalg.lstsq(A_all, vals, rcond=None)
    resid = vals - A_all @ coef0
    med_r = float(np.median(resid))
    mad_r = float(np.median(np.abs(resid - med_r))) + 1e-30
    keep = resid <= med_r + 2.5 * mad_r
    if int(keep.sum()) < 6:
        raise ZephyrError("sky_tilt: fewer than 6 sky tiles after the cut")
    ii = ii_all[keep]
    jj = jj_all[keep]
    b = vals[keep]
    A = np.stack([np.ones_like(ii), ii, jj], axis=1)

    def fit_tilt(ai, aj, ab):
        M = np.stack([np.ones_like(ai), ai, aj], axis=1)
        coef, *_ = np.linalg.lstsq(M, ab, rcond=None)
        return float(np.hypot(coef[1], coef[2]) * span)

    tilt = fit_tilt(ii, jj, b)
    sky = float(np.median(b))
    rng = np.random.default_rng(seed)
    n = b.size
    boot = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[k] = fit_tilt(ii[idx], jj[idx], b[idx])
    se = float(np.std(boot, ddof=1))
    scale = 100.0 / sky if sky > 0 else float("nan")
    return SkyTilt(tilt, tilt * scale, se, se * scale, sky, int(n))
