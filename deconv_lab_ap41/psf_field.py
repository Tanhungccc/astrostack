"""AP-41 Stage 1 Lab — Spatially-Varying 2D Poly2 + Ridge PSF Field Estimator.

Reuses AstroStack's RAM-resident quality tools (detect_and_refine_stars,
extract_star_image, fit_moffat_psf) stratified across a 3x3 grid so bright
center stars or bright nebula knots cannot starve corner PSF sampling.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import least_squares

from astrostack.quality.psf import compute_fwhm_moffat, fit_moffat_psf
from astrostack.quality.star_detection import detect_and_refine_stars, extract_star_image


@dataclass(frozen=True)
class PSFStarSample:
    x: float
    y: float
    u: float
    v: float
    cell: tuple[int, int]
    fwhm_iso: float
    beta: float
    ab: float
    theta_rad: float
    e1: float
    e2: float
    r2: float
    snr: float


@dataclass(frozen=True)
class SpatialPSFField:
    width: int
    height: int
    beta_med: float
    coef_fwhm: np.ndarray  # (6,) for [1, u, v, u^2, v^2, uv]
    coef_e1: np.ndarray    # (6,)
    coef_e2: np.ndarray    # (6,)
    fwhm_center: float
    fwhm_corners_mean: float
    ab_corners_mean: float
    cell_counts: dict[tuple[int, int], int]
    samples: tuple[PSFStarSample, ...]
    fallback_mode: str     # "poly2_full" | "poly2_ridge_sparse" | "skip_no_psf"
    median_r2: float
    fwhm_bounds: tuple[float, float] = (1.4, 14.0)

    def eval_at_px(self, x: float, y: float) -> tuple[float, float, float, float]:
        """Return (fwhm_iso, ab, theta_rad, beta) at pixel coordinate (x, y)."""
        u = 2.0 * float(x) / max(self.width, 1) - 1.0
        v = 2.0 * float(y) / max(self.height, 1) - 1.0
        phi = np.array([1.0, u, v, u * u, v * v, u * v], dtype=np.float64)
        lo_f, hi_f = self.fwhm_bounds
        fwhm = float(np.clip(phi @ self.coef_fwhm, lo_f, hi_f))
        e1 = float(phi @ self.coef_e1)
        e2 = float(phi @ self.coef_e2)
        emag = min(0.85, math.hypot(e1, e2))
        ab = math.sqrt((1.0 + emag) / max(1.0 - emag, 1e-6))
        theta = 0.5 * math.atan2(e2, e1)
        return fwhm, ab, theta, float(self.beta_med)


def fit_moffat_widened(
    star_data: np.ndarray,
    center: tuple[float, float],
    *,
    beta_max: float = 10.0,
) -> tuple[bool, float, float, float]:
    """Radial Moffat fit allowing configurable beta_max (e.g. 10.0 vs 15.0)."""
    if abs(beta_max - 10.0) < 1e-6:
        fit = fit_moffat_psf(star_data, center, robust=True)
        return bool(fit.success), float(fit.fwhm), float(fit.parameters.get("beta", 4.765)), float(fit.r_squared)

    h, w = star_data.shape
    cx, cy = center
    yy, xx = np.ogrid[:h, :w]
    rr = np.hypot(xx - cx, yy - cy).ravel()
    zz = np.asarray(star_data, dtype=np.float64).ravel()

    bg0 = float(np.percentile(star_data, 25))
    amp0 = max(float(np.max(star_data)) - bg0, 1e-6)
    p0 = np.array([amp0, 2.5, 4.0, bg0], dtype=np.float64)
    lb = np.array([0.0, 0.4, 1.2, -np.inf], dtype=np.float64)
    ub = np.array([np.inf, max(w / 2.0, 3.0), float(beta_max), np.max(star_data) + abs(bg0) + 1.0], dtype=np.float64)

    def resid(p):
        amp, alpha, beta, bg = p
        pred = amp / (1.0 + (rr / alpha) ** 2) ** beta + bg
        return pred - zz

    try:
        res = least_squares(resid, p0, bounds=(lb, ub), loss="soft_l1", f_scale=max(amp0 * 0.05, 1e-4), max_nfev=120)
        amp, alpha, beta, bg = res.x
        pred = amp / (1.0 + (rr / alpha) ** 2) ** beta + bg
        ss_res = float(np.sum((zz - pred) ** 2))
        ss_tot = float(np.sum((zz - np.mean(zz)) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        fwhm = float(compute_fwhm_moffat(alpha, beta))
        return bool(res.success and np.isfinite(fwhm) and np.isfinite(r2)), fwhm, float(beta), float(r2)
    except Exception:
        return False, float("nan"), 4.765, 0.0


def _measure_2nd_moment_shape(
    stamp: np.ndarray,
    center: tuple[float, float],
    bg: float,
    bg_sig: float,
) -> tuple[bool, float, float, float, float]:
    """Weighted 2nd-moment shape matching AstroStack quality_score convention."""
    h, w = stamp.shape
    yy, xx = np.mgrid[:h, :w]
    rr = np.hypot(xx - center[0], yy - center[1])
    resid = stamp - bg
    mask = (rr <= 7.0) & (resid > 2.0 * bg_sig)
    if int(np.count_nonzero(mask)) < 6:
        return False, 1.0, 0.0, 0.0, 0.0
    w_m = np.where(mask, resid, 0.0)
    w_sum = float(np.sum(w_m))
    if w_sum <= 0.0:
        return False, 1.0, 0.0, 0.0, 0.0
    mx = float(np.sum(w_m * xx) / w_sum)
    my = float(np.sum(w_m * yy) / w_sum)
    ixx = float(np.sum(w_m * (xx - mx) ** 2) / w_sum)
    iyy = float(np.sum(w_m * (yy - my) ** 2) / w_sum)
    ixy = float(np.sum(w_m * (xx - mx) * (yy - my)) / w_sum)
    tr = ixx + iyy
    if tr <= 1e-9:
        return False, 1.0, 0.0, 0.0, 0.0
    diff = ixx - iyy
    disc = math.sqrt(max(0.0, diff * diff + 4.0 * ixy * ixy))
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc)
    if lam2 <= 1e-9 or lam1 <= 0.0:
        return False, 1.0, 0.0, 0.0, 0.0
    ab = math.sqrt(lam1 / lam2)
    theta = 0.5 * math.atan2(2.0 * ixy, diff)
    e1 = diff / tr
    e2 = (2.0 * ixy) / tr
    return True, ab, theta, e1, e2


def estimate_spatial_psf_field(
    plane: np.ndarray,
    *,
    sat_ref: Optional[float] = None,
    max_per_cell: int = 30,
    beta_max: float = 10.0,
    ridge_lambda: float = 1e-2,
    drop_cells: tuple[tuple[int, int], ...] = (),
) -> SpatialPSFField:
    """Measure isolated stars across a 3x3 grid in RAM and fit Poly2 + Ridge."""
    lum = np.asarray(plane, dtype=np.float64)
    h, w = lum.shape
    fin = np.isfinite(lum)
    if not fin.any():
        return SpatialPSFField(
            width=w, height=h, beta_med=4.765,
            coef_fwhm=np.zeros(6), coef_e1=np.zeros(6), coef_e2=np.zeros(6),
            fwhm_center=0.0, fwhm_corners_mean=0.0, ab_corners_mean=1.0,
            cell_counts={(r, c): 0 for r in range(3) for c in range(3)},
            samples=(), fallback_mode="skip_no_psf", median_r2=0.0,
        )

    if sat_ref is None:
        max_v = float(np.nanmax(lum[fin]))
        sat_ref = 65535.0 if max_v > 100.0 else max(1.0, float(np.nanpercentile(lum[fin], 99.999)))

    global_bg = float(np.nanmedian(lum[fin]))
    fill_lum = np.where(fin, lum, global_bg).astype(np.float32)
    margin = 18

    samples: list[PSFStarSample] = []
    cell_counts: dict[tuple[int, int], int] = {(r, c): 0 for r in range(3) for c in range(3)}

    for r in range(3):
        y0 = max(margin, (r * h) // 3)
        y1 = min(h - margin, ((r + 1) * h) // 3)
        for c in range(3):
            if (r, c) in drop_cells:
                continue
            x0 = max(margin, (c * w) // 3)
            x1 = min(w - margin, ((c + 1) * w) // 3)
            if y1 - y0 < 32 or x1 - x0 < 32:
                continue
            sub = fill_lum[y0:y1, x0:x1]
            sub_fin = fin[y0:y1, x0:x1]
            if float(np.mean(sub_fin)) < 0.25:
                continue
            s_med = float(np.median(sub))
            s_mad = float(1.4826 * np.median(np.abs(sub - s_med)))
            s_max = float(np.percentile(sub, 99.95))
            denom = max(s_max - s_med, s_mad * 20.0, 1e-6)
            sub_norm = np.clip((sub - s_med) / denom, 0.0, 2.0).astype(np.float32)

            stars = detect_and_refine_stars(
                sub_norm, sigma=2.0, threshold=3.5, min_separation=12, max_stars=65, refine=True
            )
            for st in stars:
                if cell_counts[(r, c)] >= max_per_cell:
                    break
                gx = x0 + float(st.x)
                gy = y0 + float(st.y)
                ix, iy = int(round(gx)), int(round(gy))
                if ix < margin or ix >= w - margin or iy < margin or iy >= h - margin:
                    continue
                if not np.all(fin[iy - 10 : iy + 11, ix - 10 : ix + 11]):
                    continue
                stamp, center = extract_star_image(lum, gx, gy, size=21)
                if stamp.shape != (21, 21):
                    continue
                yy, xx = np.mgrid[:21, :21]
                rr = np.hypot(xx - center[0], yy - center[1])
                ann = stamp[(rr >= 7.5) & (rr <= 10.5)]
                if ann.size < 20:
                    continue
                bg = float(np.median(ann))
                bg_sig = max(float(1.4826 * np.median(np.abs(ann - bg))), 1e-9)
                core = stamp[rr <= 3.5]
                peak = float(np.max(core))
                snr = (peak - bg) / bg_sig
                if snr < 18.0 or peak >= 0.86 * sat_ref:
                    continue
                if int(np.count_nonzero((core - bg) > 0.96 * (peak - bg))) >= 4:
                    continue
                blend_ring = stamp[(rr >= 5.5) & (rr <= 9.0)]
                if float(np.percentile(blend_ring, 95) - bg) > 0.28 * (peak - bg):
                    continue

                ok_m, fwhm_m, beta_m, r2_m = fit_moffat_widened(stamp, center, beta_max=beta_max)
                if not (ok_m and 1.2 <= fwhm_m <= 14.0 and r2_m >= 0.72):
                    continue
                ok_s, ab, theta, e1, e2 = _measure_2nd_moment_shape(stamp, center, bg, bg_sig)
                if not ok_s:
                    continue

                samples.append(
                    PSFStarSample(
                        x=gx,
                        y=gy,
                        u=2.0 * gx / max(w, 1) - 1.0,
                        v=2.0 * gy / max(h, 1) - 1.0,
                        cell=(r, c),
                        fwhm_iso=fwhm_m,
                        beta=beta_m,
                        ab=ab,
                        theta_rad=theta,
                        e1=e1,
                        e2=e2,
                        r2=r2_m,
                        snr=snr,
                    )
                )
                cell_counts[(r, c)] += 1

    return _fit_field_from_samples(samples, cell_counts, w, h, beta_max, ridge_lambda)


def synthesize_anisotropic_moffat(
    fwhm_iso: float,
    ab: float,
    theta_rad: float,
    beta: float,
    *,
    size: int = 27,
) -> np.ndarray:
    """Normalized odd 2D elliptical Moffat PSF kernel matching (fwhm_iso, ab, theta, beta)."""
    if size % 2 == 0:
        size += 1
    ab_c = float(np.clip(ab, 1.0, 2.5))
    fwhm_maj = float(fwhm_iso) * math.sqrt(ab_c)
    fwhm_min = float(fwhm_iso) / math.sqrt(ab_c)
    den = 2.0 * math.sqrt(2.0 ** (1.0 / max(float(beta), 1.5)) - 1.0)
    a_maj = max(fwhm_maj / den, 0.25)
    a_min = max(fwhm_min / den, 0.25)

    half = size // 2
    ax = np.arange(-half, half + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    ct = math.cos(theta_rad)
    st = math.sin(theta_rad)
    xr = xx * ct + yy * st
    yr = -xx * st + yy * ct
    r2 = (xr / a_maj) ** 2 + (yr / a_min) ** 2
    ker = (1.0 + r2) ** (-float(beta))
    s = float(ker.sum())
    if not np.isfinite(s) or s <= 0.0:
        out = np.zeros((size, size), dtype=np.float32)
        out[half, half] = 1.0
        return out
    return (ker / s).astype(np.float32)


def _fit_field_from_samples(
    samples: list[PSFStarSample],
    cell_counts: dict[tuple[int, int], int],
    w: int,
    h: int,
    beta_max: float,
    ridge_lambda: float,
) -> SpatialPSFField:
    if len(samples) < 5:
        return SpatialPSFField(
            width=w, height=h, beta_med=4.765,
            coef_fwhm=np.zeros(6), coef_e1=np.zeros(6), coef_e2=np.zeros(6),
            fwhm_center=0.0, fwhm_corners_mean=0.0, ab_corners_mean=1.0,
            cell_counts=cell_counts, samples=tuple(samples),
            fallback_mode="skip_no_psf",
            median_r2=float(np.median([s.r2 for s in samples])) if samples else 0.0,
        )
    med_r2 = float(np.median([s.r2 for s in samples]))
    if med_r2 < 0.70:
        return SpatialPSFField(
            width=w, height=h, beta_med=4.765,
            coef_fwhm=np.zeros(6), coef_e1=np.zeros(6), coef_e2=np.zeros(6),
            fwhm_center=0.0, fwhm_corners_mean=0.0, ab_corners_mean=1.0,
            cell_counts=cell_counts, samples=tuple(samples),
            fallback_mode="skip_no_psf", median_r2=med_r2,
        )
    corners = [(0, 0), (0, 2), (2, 0), (2, 2)]
    n_sparse = sum(1 for k in corners if cell_counts[k] < 3)
    sparse = n_sparse >= 1
    mode = "poly2_ridge_sparse" if sparse else "poly2_full"

    u = np.array([s.u for s in samples], dtype=np.float64)
    v = np.array([s.v for s in samples], dtype=np.float64)
    A = np.column_stack([np.ones_like(u), u, v, u * u, v * v, u * v])
    y_f = np.array([s.fwhm_iso for s in samples], dtype=np.float64)
    y_e1 = np.array([s.e1 for s in samples], dtype=np.float64)
    y_e2 = np.array([s.e2 for s in samples], dtype=np.float64)
    wt = np.sqrt(np.clip(np.array([s.snr for s in samples], dtype=np.float64), 18.0, 200.0))
    Aw = A * wt[:, None]
    if n_sparse >= 2:
        reg_diag = np.array([0.0, 0.5, 0.5, 2.0, 2.0, 8.0]) * (ridge_lambda * len(samples) * 18.0)
    elif sparse:
        reg_diag = np.array([0.0, 0.25, 0.25, 1.0, 1.0, 1.0]) * (ridge_lambda * len(samples) * 8.0)
    else:
        reg_diag = np.array([0.0, 0.25, 0.25, 1.0, 1.0, 1.0]) * (ridge_lambda * len(samples))

    ATA = Aw.T @ Aw + np.diag(reg_diag)
    c_f = np.linalg.solve(ATA, Aw.T @ (y_f * wt))
    c_e1 = np.linalg.solve(ATA, Aw.T @ (y_e1 * wt))
    c_e2 = np.linalg.solve(ATA, Aw.T @ (y_e2 * wt))
    fwhm_bounds = (1.4, 14.0)
    if sparse:
        cell_meds = [
            float(np.median([s.fwhm_iso for s in samples if s.cell == k]))
            for k, cnt in cell_counts.items()
            if cnt >= 3
        ]
        obs_hi = (max(cell_meds) * (1.06 if n_sparse >= 2 else 1.12)) if cell_meds else float(np.percentile(y_f, 90))
        obs_lo = (min(cell_meds) * 0.92) if cell_meds else float(np.percentile(y_f, 10))
        fwhm_bounds = (max(1.4, obs_lo), min(14.0, obs_hi))
        cv = [float(np.array([1.0, uc, vc, uc*uc, vc*vc, uc*vc]) @ c_f) for uc, vc in [(-1,-1),(1,-1),(-1,1),(1,1)]]
        if max(cv) > obs_hi or min(cv) < obs_lo:
            reg_t = np.array([0.0, 2.0, 2.0, 6.0, 6.0, 12.0]) * (ridge_lambda * len(samples) * 24.0)
            c_f = np.linalg.solve(Aw.T @ Aw + np.diag(reg_t), Aw.T @ (y_f * wt))

    beta_med = float(np.clip(np.median([s.beta for s in samples]), 2.2, float(beta_max)))
    cf, cab = [], []
    for uc, vc in [(-0.75, -0.75), (0.75, -0.75), (-0.75, 0.75), (0.75, 0.75)]:
        phi = np.array([1.0, uc, vc, uc * uc, vc * vc, uc * vc], dtype=np.float64)
        cf.append(float(np.clip(phi @ c_f, fwhm_bounds[0], fwhm_bounds[1])))
        em = min(0.85, math.hypot(float(phi @ c_e1), float(phi @ c_e2)))
        cab.append(math.sqrt((1.0 + em) / max(1.0 - em, 1e-6)))
    return SpatialPSFField(
        width=w, height=h, beta_med=beta_med,
        coef_fwhm=c_f, coef_e1=c_e1, coef_e2=c_e2,
        fwhm_center=float(c_f[0]), fwhm_corners_mean=float(np.mean(cf)),
        ab_corners_mean=float(np.mean(cab)), cell_counts=cell_counts,
        samples=tuple(samples), fallback_mode=mode, median_r2=med_r2,
        fwhm_bounds=fwhm_bounds,
    )


def estimate_rgb_psf_fields(
    hwc: np.ndarray,
    *,
    sat_ref: Optional[float] = None,
    max_per_cell: int = 30,
    beta_max: float = 10.0,
    ridge_lambda: float = 1e-2,
) -> tuple[SpatialPSFField, tuple[SpatialPSFField, SpatialPSFField, SpatialPSFField]]:
    """Estimate Luminance field + per-channel (R, G, B) fields reusing detected star positions."""
    lum = (0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]).astype(np.float64)
    lum_fld = estimate_spatial_psf_field(
        lum, sat_ref=sat_ref, max_per_cell=max_per_cell, beta_max=beta_max, ridge_lambda=ridge_lambda
    )
    if lum_fld.fallback_mode == "skip_no_psf":
        return lum_fld, (lum_fld, lum_fld, lum_fld)

    h, w = lum.shape
    fin = np.isfinite(hwc).all(axis=2)
    if sat_ref is None:
        max_v = float(np.nanmax(hwc[fin]))
        sat_ref = 65535.0 if max_v > 100.0 else max(1.0, float(np.nanpercentile(hwc[fin], 99.999)))

    ch_fields: list[SpatialPSFField] = []
    yy, xx = np.mgrid[:21, :21]
    for ch in range(3):
        plane = hwc[..., ch].astype(np.float64)
        ch_samples: list[PSFStarSample] = []
        ch_counts: dict[tuple[int, int], int] = {(r, c): 0 for r in range(3) for c in range(3)}
        for s in lum_fld.samples:
            if ch_counts[s.cell] >= 12:
                continue
            stamp, ctr = extract_star_image(plane, s.x, s.y, size=21)
            if stamp.shape != (21, 21) or not np.all(np.isfinite(stamp)):
                continue
            rr = np.hypot(xx - ctr[0], yy - ctr[1])
            ann = stamp[(rr >= 7.5) & (rr <= 10.5)]
            bg = float(np.median(ann))
            bg_sig = max(float(1.4826 * np.median(np.abs(ann - bg))), 1e-9)
            core = stamp[rr <= 3.5]
            peak = float(np.max(core))
            snr = (peak - bg) / bg_sig
            if snr < 14.0 or peak >= 0.88 * sat_ref:
                continue
            if int(np.count_nonzero((core - bg) > 0.96 * (peak - bg))) >= 4:
                continue
            ok_m, fwhm_m, beta_m, r2_m = fit_moffat_widened(stamp, ctr, beta_max=beta_max)
            if not (ok_m and 1.2 <= fwhm_m <= 14.0 and r2_m >= 0.70):
                continue
            ok_s, ab, theta, e1, e2 = _measure_2nd_moment_shape(stamp, ctr, bg, bg_sig)
            if not ok_s:
                continue
            ch_samples.append(
                PSFStarSample(
                    x=s.x, y=s.y, u=s.u, v=s.v, cell=s.cell,
                    fwhm_iso=fwhm_m, beta=beta_m, ab=ab, theta_rad=theta,
                    e1=e1, e2=e2, r2=r2_m, snr=snr,
                )
            )
            ch_counts[s.cell] += 1
        fld_c = _fit_field_from_samples(ch_samples, ch_counts, w, h, beta_max, ridge_lambda)
        ch_fields.append(lum_fld if fld_c.fallback_mode == "skip_no_psf" else fld_c)

    return lum_fld, (ch_fields[0], ch_fields[1], ch_fields[2])
