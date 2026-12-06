"""AP-41 Production Module — Spatially-Varying Poly2+Ridge PSF Deconvolution.

Layer-aware OLA Target-PSF Wavelet-RL (CPU+Rust via ``astrostack_core_rs.deconv``
with pure Python/NumPy/SciPy fallbacks matching ``<= 1e-4`` parity).
Respects ``AP-40`` scene regimes, ``SKIP_NYQUIST``, ``SKIP_UNCERTAIN``,
``SKIP_NO_PSF``, sparse-corner Ridge stabilization, and Chronos D4 (0 extra disk reads).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import logging
import math
import time
from typing import Any, Optional

import cv2
import numpy as np
from scipy.fft import irfft2 as sp_irfft2, next_fast_len, rfft2 as sp_rfft2
from scipy.optimize import least_squares

from astrostack.deconvolution.rl_deconv import tv_weighting
from astrostack.quality.psf import compute_fwhm_moffat, fit_moffat_psf
from astrostack.quality.star_detection import detect_and_refine_stars, extract_star_image

log = logging.getLogger(__name__)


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
    coef_fwhm: np.ndarray
    coef_e1: np.ndarray
    coef_e2: np.ndarray
    fwhm_center: float
    fwhm_corners_mean: float
    ab_corners_mean: float
    cell_counts: dict[tuple[int, int], int]
    samples: tuple[PSFStarSample, ...]
    fallback_mode: str          # "poly2_full" | "poly2_ridge_sparse" | "skip_no_psf"
    median_r2: float
    fwhm_bounds: tuple[float, float] = (1.4, 14.0)
    backend: str = "python"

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


@dataclass(frozen=True)
class OLAConfig:
    mode: str = "target_psf"
    target_c: float = 0.80
    fwhm_floor: float = 2.02
    tile: int = 384
    overlap: int = 48
    pad: int = 24
    iterations: int = 14
    iters_per_ch: Optional[tuple[int, int, int]] = None
    reg_lambda: float = 1.0 / 900.0
    stop_criterion: float = 0.0005
    snr_gate_lo: float = 1.8
    snr_gate_hi: float = 4.5
    snr_dilate_ksize: int = 11
    snr_blur_sigma: float = 2.3
    sat_frac_ref: float = 0.85
    bright_damp: bool = True
    wavelet_grain_snr_hi: float = 14.0
    wavelet_grain_ksize: int = 3
    wavelet_grain_sigma: float = 0.85


@dataclass(frozen=True)
class SpatialDeconvResult:
    image: np.ndarray
    starless_image: Optional[np.ndarray]
    ap41_mode: str              # SPLIT_LAYER | SINGLE_LAYER | SKIP_NYQUIST | SKIP_UNCERTAIN | SKIP_NO_PSF | SKIP_MONO | SKIP_PINNED
    skip_reason: str
    psf_mode: str
    fwhm_in_center: float
    fwhm_in_corners: float
    ab_in_corners: float
    fwhm_out_center: float
    fwhm_out_corners: float
    ab_out_corners: float
    ab_reduction_pct: float
    backend: str
    elapsed_s: float
    psf_s: float
    ola_s: float
    lum_field: Optional[SpatialPSFField] = None
    rgb_fields: Optional[tuple[SpatialPSFField, SpatialPSFField, SpatialPSFField]] = None
    prep_s: float = 0.0
    measure_after_s: float = 0.0
    peak_vram_mb: float = 0.0
    fallback_reason: str = ""

    def as_audit_dict(self) -> dict[str, Any]:
        return {
            "ap41_mode": self.ap41_mode,
            "skip_reason": self.skip_reason,
            "psf_mode": self.psf_mode,
            "fwhm_in_center": round(float(self.fwhm_in_center), 3),
            "fwhm_in_corners": round(float(self.fwhm_in_corners), 3),
            "ab_in_corners": round(float(self.ab_in_corners), 3),
            "fwhm_out_center": round(float(self.fwhm_out_center), 3),
            "fwhm_out_corners": round(float(self.fwhm_out_corners), 3),
            "ab_out_corners": round(float(self.ab_out_corners), 3),
            "ab_reduction_pct": round(float(self.ab_reduction_pct), 1),
            "backend": self.backend,
            "elapsed_s": round(float(self.elapsed_s), 3),
            "psf_s": round(float(self.psf_s), 3),
            "prep_s": round(float(self.prep_s), 3),
            "ola_s": round(float(self.ola_s), 3),
            "measure_after_s": round(float(self.measure_after_s), 3),
            "peak_vram_mb": round(float(self.peak_vram_mb), 1),
            "fallback_reason": self.fallback_reason,
        }

    def as_dict(self) -> dict[str, Any]:
        return self.as_audit_dict()


def ap41_header_cards(res: SpatialDeconvResult) -> dict[str, tuple[Any, str]]:
    """Standard FITS header provenance cards for AP-41 deconvolution."""
    return {
        "AP41MODE": (str(res.ap41_mode)[:68], "AP-41 spatial PSF deconv execution mode"),
        "AP41BKND": (str(res.backend)[:68], "AP-41 execution backend (cupy/rust/python)"),
        "AP41FWHI": (round(float(res.fwhm_in_corners), 3), "AP-41 corner mean FWHM before deconv (px)"),
        "AP41FWHO": (round(float(res.fwhm_out_corners), 3), "AP-41 corner mean FWHM after deconv (px)"),
        "AP41ABRN": (round(float(res.ab_reduction_pct), 1), "AP-41 corner ellipticity reduction pct"),
        "AP41SKIP": (str(res.skip_reason or "none")[:68], "AP-41 skip/fallback reason"),
    }


def _get_rust_deconv():
    try:
        from astrostack_core_rs import get_deconv_rust

        return get_deconv_rust()
    except Exception:
        return None


def _field_from_rs_dict(d: dict[str, Any]) -> SpatialPSFField:
    cc_list = list(d["cell_counts"])
    cell_counts = {(i // 3, i % 3): int(cc_list[i]) for i in range(9)}
    samples = tuple(
        PSFStarSample(
            x=float(row[0][0]),
            y=float(row[0][1]),
            u=float(row[0][2]),
            v=float(row[0][3]),
            cell=(int(row[1][0]), int(row[1][1])),
            fwhm_iso=float(row[2][0]),
            beta=float(row[2][1]),
            ab=float(row[2][2]),
            theta_rad=float(row[2][3]),
            e1=float(row[2][4]),
            e2=float(row[2][5]),
            r2=float(row[2][6]),
            snr=float(row[2][7]),
        )
        for row in d["samples"]
    )
    fb = d["fwhm_bounds"]
    return SpatialPSFField(
        width=int(d["width"]),
        height=int(d["height"]),
        beta_med=float(d["beta_med"]),
        coef_fwhm=np.asarray(d["coef_fwhm"], dtype=np.float64),
        coef_e1=np.asarray(d["coef_e1"], dtype=np.float64),
        coef_e2=np.asarray(d["coef_e2"], dtype=np.float64),
        fwhm_center=float(d["fwhm_center"]),
        fwhm_corners_mean=float(d["fwhm_corners_mean"]),
        ab_corners_mean=float(d["ab_corners_mean"]),
        cell_counts=cell_counts,
        samples=samples,
        fallback_mode=str(d["fallback_mode"]),
        median_r2=float(d["median_r2"]),
        fwhm_bounds=(float(fb[0]), float(fb[1])),
        backend="rust",
    )


# ── Python Fallback PSF Estimator ────────────────────────────────────────────

def _fit_moffat_widened_py(
    star_data: np.ndarray,
    center: tuple[float, float],
    *,
    beta_max: float = 10.0,
) -> tuple[bool, float, float, float]:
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
        return amp / (1.0 + (rr / alpha) ** 2) ** beta + bg - zz

    try:
        res = least_squares(resid, p0, bounds=(lb, ub), loss="soft_l1", f_scale=max(amp0 * 0.05, 1e-4), max_nfev=120)
        amp, alpha, beta, bg = res.x
        pred = amp / (1.0 + (rr / alpha) ** 2) ** beta + bg
        r2 = 1.0 - float(np.sum((zz - pred) ** 2)) / (float(np.sum((zz - np.mean(zz)) ** 2)) + 1e-12)
        fwhm = float(compute_fwhm_moffat(alpha, beta))
        return bool(res.success and np.isfinite(fwhm) and np.isfinite(r2)), fwhm, float(beta), float(r2)
    except Exception:
        return False, float("nan"), 4.765, 0.0


def _measure_2nd_moment_shape_py(
    stamp: np.ndarray,
    center: tuple[float, float],
    bg: float,
    bg_sig: float,
) -> tuple[bool, float, float, float, float]:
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


def _fit_field_from_samples_py(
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
        cv = [float(np.array([1.0, uc, vc, uc * uc, vc * vc, uc * vc]) @ c_f) for uc, vc in [(-1, -1), (1, -1), (-1, 1), (1, 1)]]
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
        fwhm_bounds=fwhm_bounds, backend="python",
    )


def _estimate_spatial_psf_field_py(
    plane: np.ndarray,
    *,
    sat_ref: Optional[float] = None,
    max_per_cell: int = 30,
    beta_max: float = 10.0,
    ridge_lambda: float = 1e-2,
    drop_cells: tuple[tuple[int, int], ...] = (),
) -> SpatialPSFField:
    lum = np.asarray(plane, dtype=np.float64)
    h, w = lum.shape
    fin = np.isfinite(lum)
    if not fin.any():
        return _fit_field_from_samples_py([], {(r, c): 0 for r in range(3) for c in range(3)}, w, h, beta_max, ridge_lambda)
    if sat_ref is None:
        max_v = float(np.nanmax(lum[fin]))
        sat_ref = 65535.0 if max_v > 100.0 else max(1.0, float(np.nanpercentile(lum[fin], 99.999)))
    global_bg = float(np.nanmedian(lum[fin]))
    fill_lum = np.where(fin, lum, global_bg).astype(np.float32)
    margin = 18
    samples: list[PSFStarSample] = []
    cell_counts: dict[tuple[int, int], int] = {(r, c): 0 for r in range(3) for c in range(3)}
    yy, xx = np.mgrid[:21, :21]

    for r in range(3):
        y0, y1 = max(margin, (r * h) // 3), min(h - margin, ((r + 1) * h) // 3)
        for c in range(3):
            if (r, c) in drop_cells:
                continue
            x0, x1 = max(margin, (c * w) // 3), min(w - margin, ((c + 1) * w) // 3)
            if y1 - y0 < 32 or x1 - x0 < 32 or float(np.mean(fin[y0:y1, x0:x1])) < 0.25:
                continue
            sub = fill_lum[y0:y1, x0:x1]
            s_med = float(np.median(sub))
            s_mad = float(1.4826 * np.median(np.abs(sub - s_med)))
            s_max = float(np.percentile(sub, 99.95))
            sub_norm = np.clip((sub - s_med) / max(s_max - s_med, s_mad * 20.0, 1e-6), 0.0, 2.0).astype(np.float32)
            stars = detect_and_refine_stars(sub_norm, sigma=2.0, threshold=3.5, min_separation=12, max_stars=65, refine=True)
            for st in stars:
                if cell_counts[(r, c)] >= max_per_cell:
                    break
                gx, gy = x0 + float(st.x), y0 + float(st.y)
                ix, iy = int(round(gx)), int(round(gy))
                if ix < margin or ix >= w - margin or iy < margin or iy >= h - margin:
                    continue
                if not np.all(fin[iy - 10 : iy + 11, ix - 10 : ix + 11]):
                    continue
                stamp, center = extract_star_image(lum, gx, gy, size=21)
                if stamp.shape != (21, 21):
                    continue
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
                ok_m, fwhm_m, beta_m, r2_m = _fit_moffat_widened_py(stamp, center, beta_max=beta_max)
                if not (ok_m and 1.2 <= fwhm_m <= 14.0 and r2_m >= 0.72):
                    continue
                ok_s, ab, theta, e1, e2 = _measure_2nd_moment_shape_py(stamp, center, bg, bg_sig)
                if not ok_s:
                    continue
                samples.append(
                    PSFStarSample(
                        x=gx, y=gy, u=2.0 * gx / max(w, 1) - 1.0, v=2.0 * gy / max(h, 1) - 1.0,
                        cell=(r, c), fwhm_iso=fwhm_m, beta=beta_m, ab=ab, theta_rad=theta,
                        e1=e1, e2=e2, r2=r2_m, snr=snr,
                    )
                )
                cell_counts[(r, c)] += 1
    return _fit_field_from_samples_py(samples, cell_counts, w, h, beta_max, ridge_lambda)


def estimate_psf_field_poly2(
    image_or_plane: np.ndarray,
    *,
    sat_ref: Optional[float] = None,
    max_per_cell: int = 30,
    beta_max: float = 10.0,
    ridge_lambda: float = 1e-2,
    drop_cells: tuple[tuple[int, int], ...] = (),
) -> SpatialPSFField:
    """Measure isolated stars on a stratified 3x3 grid and fit Poly2 + Ridge."""
    arr = np.asarray(image_or_plane, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] == 3 and arr.shape[2] != 3:
            arr = np.moveaxis(arr, 0, -1)
        plane = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float32)
    else:
        plane = arr
    rs = _get_rust_deconv()
    if rs is not None and hasattr(rs, "estimate_psf_grid"):
        res_d = rs.estimate_psf_grid(
            np.ascontiguousarray(plane, dtype=np.float32),
            max_per_cell=int(max_per_cell),
            beta_max=float(beta_max),
            ridge_lambda=float(ridge_lambda),
            sat_ref=sat_ref,
            drop_cells=list(drop_cells) if drop_cells else None,
        )
        return _field_from_rs_dict(res_d["lum"])
    return _estimate_spatial_psf_field_py(
        plane, sat_ref=sat_ref, max_per_cell=max_per_cell,
        beta_max=beta_max, ridge_lambda=ridge_lambda, drop_cells=drop_cells,
    )


def estimate_rgb_psf_fields(
    hwc: np.ndarray,
    *,
    sat_ref: Optional[float] = None,
    max_per_cell: int = 30,
    rgb_max_per_cell: int = 12,
    beta_max: float = 10.0,
    ridge_lambda: float = 1e-2,
) -> tuple[SpatialPSFField, tuple[SpatialPSFField, SpatialPSFField, SpatialPSFField]]:
    """Estimate Luminance + (R, G, B) Poly2 PSF fields in one RAM pass."""
    arr = np.asarray(hwc, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.moveaxis(arr, 0, -1)

    rs = _get_rust_deconv()
    if rs is not None and hasattr(rs, "estimate_psf_grid"):
        res_d = rs.estimate_psf_grid(
            np.ascontiguousarray(arr, dtype=np.float32),
            max_per_cell=int(max_per_cell),
            rgb_max_per_cell=int(rgb_max_per_cell),
            beta_max=float(beta_max),
            ridge_lambda=float(ridge_lambda),
            sat_ref=sat_ref,
        )
        lum_fld = _field_from_rs_dict(res_d["lum"])
        rgb_list = res_d.get("rgb") or [res_d["lum"], res_d["lum"], res_d["lum"]]
        return lum_fld, (
            _field_from_rs_dict(rgb_list[0]),
            _field_from_rs_dict(rgb_list[1]),
            _field_from_rs_dict(rgb_list[2]),
        )

    lum = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float64)
    lum_fld = _estimate_spatial_psf_field_py(
        lum, sat_ref=sat_ref, max_per_cell=max_per_cell, beta_max=beta_max, ridge_lambda=ridge_lambda
    )
    if lum_fld.fallback_mode == "skip_no_psf":
        return lum_fld, (lum_fld, lum_fld, lum_fld)

    fin = np.isfinite(arr).all(axis=2)
    if sat_ref is None:
        max_v = float(np.nanmax(arr[fin]))
        sat_ref = 65535.0 if max_v > 100.0 else max(1.0, float(np.nanpercentile(arr[fin], 99.999)))
    w, h = lum_fld.width, lum_fld.height
    yy, xx = np.mgrid[:21, :21]
    ch_fields: list[SpatialPSFField] = []
    for ch in range(3):
        plane = arr[..., ch].astype(np.float64)
        ch_samples: list[PSFStarSample] = []
        ch_counts: dict[tuple[int, int], int] = {(r, c): 0 for r in range(3) for c in range(3)}
        for s in lum_fld.samples:
            if ch_counts[s.cell] >= rgb_max_per_cell:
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
            ok_m, fwhm_m, beta_m, r2_m = _fit_moffat_widened_py(stamp, ctr, beta_max=beta_max)
            if not (ok_m and 1.2 <= fwhm_m <= 14.0 and r2_m >= 0.70):
                continue
            ok_s, ab, theta, e1, e2 = _measure_2nd_moment_shape_py(stamp, ctr, bg, bg_sig)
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
        fld_c = _fit_field_from_samples_py(ch_samples, ch_counts, w, h, beta_max, ridge_lambda)
        ch_fields.append(lum_fld if fld_c.fallback_mode == "skip_no_psf" else fld_c)
    return lum_fld, (ch_fields[0], ch_fields[1], ch_fields[2])


# ── Python Fallback OLA Wavelet-RL Core ──────────────────────────────────────

def estimate_sky_and_noise(hwc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = hwc.shape
    fin = np.isfinite(hwc).all(axis=2)
    sky_grid_h, sky_grid_w = 12, 16
    g_med = np.array([float(np.nanmedian(hwc[::4, ::4, c])) if fin.any() else 0.0 for c in range(3)], dtype=np.float32)
    safe = np.where(fin[..., None], hwc, g_med[None, None, :]).astype(np.float32)

    coarse = np.zeros((sky_grid_h, sky_grid_w, 3), dtype=np.float32)
    for r in range(sky_grid_h):
        y0, y1 = (r * h) // sky_grid_h, ((r + 1) * h) // sky_grid_h
        for c in range(sky_grid_w):
            x0, x1 = (c * w) // sky_grid_w, ((c + 1) * w) // sky_grid_w
            blk_f = fin[y0:y1:2, x0:x1:2]
            if np.count_nonzero(blk_f) >= 16:
                for ch in range(3):
                    coarse[r, c, ch] = float(np.percentile(safe[y0:y1:2, x0:x1:2, ch][blk_f], 20.0))
            else:
                coarse[r, c, :] = g_med
    for ch in range(3):
        coarse[..., ch] = cv2.GaussianBlur(coarse[..., ch], (3, 3), sigmaX=0.9, borderType=cv2.BORDER_REPLICATE)
    sky_2d = np.empty_like(safe)
    for ch in range(3):
        sky_2d[..., ch] = cv2.resize(coarse[..., ch], (w, h), interpolation=cv2.INTER_CUBIC)

    sub_int = safe[h // 10 : (9 * h) // 10 : 2, w // 10 : (9 * w) // 10 : 2, :]
    sig_sky = np.zeros(3, dtype=np.float32)
    for ch in range(3):
        dx = sub_int[:, 1:, ch] - sub_int[:, :-1, ch]
        dy = sub_int[1:, :, ch] - sub_int[:-1, :, ch]
        d_all = np.concatenate([dx.ravel(), dy.ravel()])
        sig_sky[ch] = max(1.4826 * float(np.median(np.abs(d_all))) / 1.4142135, 1e-6)
    return sky_2d, sig_sky


def synthesize_anisotropic_moffat(fwhm_iso: float, ab: float, theta_rad: float, beta: float, *, size: int = 27) -> np.ndarray:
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
    ct, st = math.cos(theta_rad), math.sin(theta_rad)
    xr, yr = xx * ct + yy * st, -xx * st + yy * ct
    ker = (1.0 + (xr / a_maj) ** 2 + (yr / a_min) ** 2) ** (-float(beta))
    s = float(ker.sum())
    if not np.isfinite(s) or s <= 0.0:
        out = np.zeros((size, size), dtype=np.float32)
        out[half, half] = 1.0
        return out
    return (ker / s).astype(np.float32)


def _factor_relative_kernel_py(psf_meas: np.ndarray, psf_tgt: np.ndarray, iters: int = 50) -> np.ndarray:
    p_m = np.maximum(np.asarray(psf_meas, dtype=np.float64), 0.0)
    p_m /= max(float(p_m.sum()), 1e-12)
    p_t = np.maximum(np.asarray(psf_tgt, dtype=np.float64), 0.0)
    p_t /= max(float(p_t.sum()), 1e-12)
    ksize = p_m.shape[0]
    fft_sz = next_fast_len(ksize * 2)
    pad = fft_sz // 2 - ksize // 2
    em = np.zeros((fft_sz, fft_sz), dtype=np.float64)
    em[:ksize, :ksize] = p_t
    em = np.roll(em, (-(ksize // 2), -(ksize // 2)), axis=(0, 1))
    otf_t = sp_rfft2(em)
    otf_t_conj = np.conj(otf_t)
    half = ksize // 2
    ax = np.arange(-half, half + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    k_rel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * 0.7 ** 2))
    k_rel /= k_rel.sum()
    y_emb = np.zeros((fft_sz, fft_sz), dtype=np.float64)
    y_emb[pad : pad + ksize, pad : pad + ksize] = p_m
    est = np.zeros((fft_sz, fft_sz), dtype=np.float64)
    est[pad : pad + ksize, pad : pad + ksize] = k_rel
    eps = 1e-9
    for _ in range(iters):
        conv = sp_irfft2(sp_rfft2(est) * otf_t, s=(fft_sz, fft_sz))
        ratio = np.where(conv > eps, y_emb / (conv + eps), 0.0)
        corr = sp_irfft2(sp_rfft2(ratio) * otf_t_conj, s=(fft_sz, fft_sz))
        est = np.maximum(est * corr, 0.0)
        sub = est[pad : pad + ksize, pad : pad + ksize].copy()
        s = float(sub.sum())
        est.fill(0.0)
        if s > eps:
            est[pad : pad + ksize, pad : pad + ksize] = sub / s
        else:
            est[pad + half, pad + half] = 1.0
            break
    out = est[pad : pad + ksize, pad : pad + ksize].astype(np.float32)
    s_out = float(out.sum())
    if s_out <= 0.0:
        out = np.zeros((ksize, ksize), dtype=np.float32)
        out[half, half] = 1.0
        return out
    return (out / s_out).astype(np.float32)


@lru_cache(maxsize=16)
def _taper_weights_2d(height: int, width: int, kh: int, kw: int) -> np.ndarray:
    rows = np.arange(height, dtype=np.float64)
    cols = np.arange(width, dtype=np.float64)
    wy, wx = np.ones(height, dtype=np.float64), np.ones(width, dtype=np.float64)
    top, bottom = rows < kh, rows > height - kh
    left, right = cols < kw, cols > width - kw
    wy[top] = np.sin(rows[top] * np.pi / (2 * kh - 1)) ** 2
    wy[bottom] = np.sin((height - 1 - rows[bottom]) * np.pi / (2 * kh - 1)) ** 2
    wx[left] = np.sin(cols[left] * np.pi / (2 * kw - 1)) ** 2
    wx[right] = np.sin((width - 1 - cols[right]) * np.pi / (2 * kw - 1)) ** 2
    return (wy[:, None] * wx[None, :]).astype(np.float32)


def _otf_fast(kernel: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    kh, kw = kernel.shape
    em = np.zeros(shape, dtype=np.float32)
    em[:kh, :kw] = kernel
    em = np.roll(em, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return sp_rfft2(em, workers=1)


def _ellipse_kernel(ksize: int) -> np.ndarray:
    k = int(ksize) | 1
    r = k // 2
    if r <= 0:
        return np.ones((1, 1), dtype=np.uint8)
    ax = np.arange(-r, r + 1, dtype=np.float64)
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    inv_r2 = 1.0 / float(r * r)
    return (((xx * xx + yy * yy) * inv_r2) <= (1.0 + 1e-6)).astype(np.uint8)


def _deconvolve_spatial_ola_py(
    hwc_in: np.ndarray,
    psf_field: SpatialPSFField,
    cfg: OLAConfig,
    *,
    is_stars_only: bool = False,
    protect_mask_2d: Optional[np.ndarray] = None,
    sky_bg_override: Optional[np.ndarray] = None,
    sig_sky_override: Optional[np.ndarray] = None,
    per_channel_fields: Optional[tuple[SpatialPSFField, SpatialPSFField, SpatialPSFField]] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    t_start = time.perf_counter()
    arr = np.asarray(hwc_in, dtype=np.float32)
    h, w, _ = arr.shape
    fin = np.isfinite(arr).all(axis=2)

    if sky_bg_override is not None and sig_sky_override is not None:
        sky_2d = np.asarray(sky_bg_override, dtype=np.float32)
        sig_sky = np.asarray(sig_sky_override, dtype=np.float32)
    elif is_stars_only:
        sky_2d = np.zeros_like(arr, dtype=np.float32)
        _, sig_sky = estimate_sky_and_noise(arr)
    else:
        sky_2d, sig_sky = estimate_sky_and_noise(arr)
    t_bg = time.perf_counter()

    g_fill = np.where(fin[..., None], arr, sky_2d).astype(np.float32)
    rel = g_fill - sky_2d
    y_zero = np.maximum(rel, 0.0).astype(np.float32)

    max_v = float(np.max(g_fill))
    sat_ref = (0.95 * max_v if max_v >= 40000.0 else 65535.0) if max_v > 100.0 else max(1.0, float(np.percentile(g_fill[::2, ::2, :], 99.999)))
    sat_2d = np.max(g_fill, axis=2) >= float(cfg.sat_frac_ref) * sat_ref
    if np.any(sat_2d):
        sat_dil = cv2.dilate(sat_2d.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        sat_halo = cv2.dilate(sat_2d.astype(np.uint8), _ellipse_kernel(17))
        alpha_sat = cv2.GaussianBlur(sat_halo.astype(np.float32), (21, 21), sigmaX=4.5, borderType=cv2.BORDER_REPLICATE)
    else:
        sat_dil, alpha_sat = sat_2d, None
    valid_w_full = np.where(sat_dil | (~fin), 0.0, 1.0).astype(np.float32)

    sig_lum = float(0.2126 * sig_sky[0] + 0.7152 * sig_sky[1] + 0.0722 * sig_sky[2])
    rel_lum = 0.2126 * y_zero[..., 0] + 0.7152 * y_zero[..., 1] + 0.0722 * y_zero[..., 2]

    dk = int(cfg.snr_dilate_ksize) | 1
    ker_dil = _ellipse_kernel(dk)
    w_sig_3 = np.empty_like(y_zero)
    for c in range(3):
        sm_c = cv2.dilate(cv2.GaussianBlur(y_zero[..., c], (5, 5), sigmaX=1.0), ker_dil)
        sm_c = cv2.GaussianBlur(sm_c, (dk, dk), sigmaX=float(cfg.snr_blur_sigma), borderType=cv2.BORDER_REPLICATE)
        lo_c, hi_c = float(cfg.snr_gate_lo) * float(sig_sky[c]), float(cfg.snr_gate_hi) * float(sig_sky[c])
        ttc = np.clip((sm_c - lo_c) / max(hi_c - lo_c, 1e-6), 0.0, 1.0)
        w_sig_3[..., c] = (ttc * ttc * (3.0 - 2.0 * ttc)).astype(np.float32)

    sm_lum = np.max(w_sig_3, axis=2)
    if alpha_sat is not None:
        w_sig_3 = w_sig_3 * (np.float32(1.0) - np.clip(alpha_sat, 0.0, 1.0))[..., None]
    if protect_mask_2d is not None:
        w_sig_3 = w_sig_3 * (1.0 - np.clip(protect_mask_2d.astype(np.float32), 0.0, 1.0))[..., None]

    tile, ov, pad = min(int(cfg.tile), h, w), min(int(cfg.overlap), min(int(cfg.tile), h, w) // 3), int(cfg.pad)
    if cfg.bright_damp:
        damp_src = rel_lum if is_stars_only else np.maximum(
            rel_lum - cv2.GaussianBlur(rel_lum, (31, 31), sigmaX=6.5, borderType=cv2.BORDER_REPLICATE), np.float32(0.0)
        )
        sm_bright = cv2.dilate(damp_src, _ellipse_kernel(15))
        sm_bright = cv2.GaussianBlur(sm_bright, (15, 15), sigmaX=3.0, borderType=cv2.BORDER_REPLICATE)
        fb = np.clip((sm_bright - 100.0 * sig_lum) / max(800.0 * sig_lum, 1.0), 0.0, 1.0)
        sb_full = (fb * fb * (3.0 - 2.0 * fb)).astype(np.float32)
        step_full = (np.float32(1.0) - np.float32(0.78) * sb_full).astype(np.float32)
        sb_ext = np.pad(sb_full, ((pad, pad), (pad, pad)), mode="edge")
        step_ext = np.pad(step_full, ((pad, pad), (pad, pad)), mode="edge")
    else:
        sb_ext, step_ext = None, None

    def _starts(length: int) -> list[int]:
        if length <= tile:
            return [0]
        step = max(tile - ov, 16)
        pts = list(range(0, length - tile + 1, step))
        if pts[-1] != length - tile:
            pts.append(length - tile)
        return pts

    def _rcos(n: int) -> np.ndarray:
        wt = np.ones(n, dtype=np.float32)
        if ov > 0:
            ov_c = min(ov, n // 2)
            ramp = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ov_c) + 0.5) / ov_c))
            wt[:ov_c] = np.maximum(ramp, 1e-3)
            wt[-ov_c:] = np.maximum(ramp[::-1], 1e-3)
        return wt

    ys, xs = _starts(h), _starts(w)
    win2d = (_rcos(tile)[:, None] * _rcos(tile)[None, :]).astype(np.float32)
    accum, w_sum = np.zeros_like(y_zero, dtype=np.float32), np.zeros((h, w), dtype=np.float32)
    y_ext = np.pad(y_zero, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    vw_ext = np.pad(valid_w_full, ((pad, pad), (pad, pad)), mode="edge")
    wsig_ext = np.pad(sm_lum > 0.25, ((pad, pad), (pad, pad)), mode="edge")

    ref_fld = per_channel_fields[1] if per_channel_fields is not None else psf_field
    shared_tgt_fwhm = max(float(cfg.fwhm_floor), float(cfg.target_c) * float(ref_fld.fwhm_center))

    def _tile_ker(fld: SpatialPSFField, cx: float, cy: float) -> np.ndarray:
        fl, abl, th, bm = fld.eval_at_px(cx, cy)
        ks = int(np.clip(int(math.ceil(4.2 * max(fl, 3.0))) | 1, 15, 39))
        pm = synthesize_anisotropic_moffat(fl, abl, th, bm, size=ks)
        if cfg.mode == "classic_rl":
            return pm
        teff = min(shared_tgt_fwhm, max(1.75, 0.96 * fl))
        if fl <= teff + 0.04 and abl <= 1.04:
            ident = np.zeros((ks, ks), dtype=np.float32)
            ident[ks // 2, ks // 2] = 1.0
            return ident
        return _factor_relative_kernel_py(pm, synthesize_anisotropic_moffat(teff, 1.0, 0.0, bm, size=ks), iters=50)

    t_ola0 = time.perf_counter()
    iters_list = []
    for y0 in ys:
        y1, ey0, ey1 = y0 + tile, y0, y0 + tile + 2 * pad
        for x0 in xs:
            x1, ex0, ex1 = x0 + tile, x0, x0 + tile + 2 * pad
            act_p = wsig_ext[ey0:ey1, ex0:ex1]
            if not np.any(act_p):
                accum[y0:y1, x0:x1, :] += y_zero[y0:y1, x0:x1, :] * win2d[..., None]
                w_sum[y0:y1, x0:x1] += win2d
                continue
            cx, cy = x0 + 0.5 * tile, y0 + 0.5 * tile
            if per_channel_fields is None:
                k0 = _tile_ker(psf_field, cx, cy)
                kernels_3 = [k0, k0, k0]
            else:
                kernels_3 = [_tile_ker(per_channel_fields[c], cx, cy) for c in range(3)]
            p_in3 = y_ext[ey0:ey1, ex0:ex1, :]
            vw_p = vw_ext[ey0:ey1, ex0:ex1]
            p_step = step_ext[ey0:ey1, ex0:ex1] if step_ext is not None else None
            p_sb = sb_ext[ey0:ey1, ex0:ex1] if sb_ext is not None else None

            ks_max = max(k.shape[0] for k in kernels_3)
            half = ks_max // 2
            nk, skip_ch = [], []
            for k in kernels_3:
                kh = k.shape[0]
                if kh < ks_max:
                    kb = np.zeros((ks_max, ks_max), dtype=np.float32)
                    off = (ks_max - kh) // 2
                    kb[off : off + kh, off : off + kh] = k
                else:
                    kb = k.astype(np.float32, copy=False)
                s_k = float(kb.sum())
                kb = (kb / s_k).astype(np.float32) if s_k > 0.0 else kb
                nk.append(kb)
                skip_ch.append(abs(float(kb[ks_max // 2, ks_max // 2]) - 1.0) < 1e-4 and float(kb.sum()) <= 1.0001)
            if all(skip_ch):
                p_dec3, used = p_in3, 0
            else:
                hp, wp, _ = p_in3.shape
                dmax = np.array([float(np.max(p_in3[..., c])) for c in range(3)], dtype=np.float32)
                if np.all(dmax <= 1e-7):
                    p_dec3, used = p_in3, 0
                else:
                    dmax_safe = np.maximum(dmax, np.float32(1e-7))
                    fft_h, fft_w = next_fast_len(hp + 2 * half), next_fast_len(wp + 2 * half)
                    rb_h, rb_w = fft_h - hp - half, fft_w - wp - half
                    f_pad = np.empty((3, fft_h, fft_w), dtype=np.float32)
                    for c in range(3):
                        f_pad[c] = np.pad((p_in3[..., c] / dmax_safe[c]).astype(np.float32), ((half, rb_h), (half, rb_w)), mode="edge")
                    w_pad = np.pad(vw_p.astype(np.float32), ((half, rb_h), (half, rb_w)), mode="edge")
                    otf_3 = np.stack([_otf_fast(nk[c], (fft_h, fft_w)) for c in range(3)], axis=0)
                    otf_conj = np.conj(otf_3)
                    tw = _taper_weights_2d(fft_h, fft_w, ks_max, ks_max)
                    for _ in range(2):
                        bl = sp_irfft2(sp_rfft2(f_pad, axes=(-2, -1), workers=2) * otf_3, s=(fft_h, fft_w), axes=(-2, -1), workers=2)
                        f_pad = tw[None, :, :] * f_pad + (1.0 - tw[None, :, :]) * bl
                    f_pad = np.maximum(f_pad, np.float32(0.0))
                    w_fft = sp_rfft2(w_pad, workers=1)[None, :, :]
                    norm_den = np.maximum(sp_irfft2(w_fft * otf_conj, s=(fft_h, fft_w), axes=(-2, -1), workers=2), np.float32(1e-4)).astype(np.float32)
                    est = np.maximum(f_pad, np.float32(1e-7)).astype(np.float32)
                    real_lam, eps = np.float32(0.5 * float(cfg.reg_lambda)), np.float32(1e-7)
                    step_pad = np.pad(p_step.astype(np.float32), ((half, rb_h), (half, rb_w)), mode="edge") if p_step is not None else None
                    lam_pad = real_lam * (np.float32(1.0) + np.float32(8.0) * np.pad(p_sb.astype(np.float32), ((half, rb_h), (half, rb_w)), mode="edge")) if p_sb is not None else real_lam
                    ch_iters = cfg.iters_per_ch if cfg.iters_per_ch is not None else (int(cfg.iterations),) * 3
                    act_pad = np.pad(act_p, ((half, rb_h), (half, rb_w)), mode="constant", constant_values=False)
                    wf_pad, w_valid_m = w_pad[None, :, :] * f_pad, (w_pad > 0.01)[None, :, :]
                    used = 0
                    for it in range(max(ch_iters)):
                        used = it + 1
                        conv = np.maximum(sp_irfft2(sp_rfft2(est, axes=(-2, -1), workers=2) * otf_3, s=(fft_h, fft_w), axes=(-2, -1), workers=2), eps)
                        ratio = np.where(w_valid_m, wf_pad / conv, np.float32(0.0)).astype(np.float32)
                        num = sp_irfft2(sp_rfft2(ratio, axes=(-2, -1), workers=2) * otf_conj, s=(fft_h, fft_w), axes=(-2, -1), workers=2)
                        corr = np.where(norm_den > np.float32(0.02), num / norm_den, np.float32(1.0)).astype(np.float32)
                        upd = est.copy()
                        for c in range(3):
                            if it >= ch_iters[c] or skip_ch[c] or dmax[c] <= 1e-7:
                                continue
                            tv = np.float32(1.0) - lam_pad * tv_weighting(est[c])
                            cand = np.maximum(est[c] * (corr[c] / np.where(np.abs(tv) > eps, tv, np.float32(1.0))), np.float32(0.0))
                            upd[c] = est[c] + step_pad * (cand - est[c]) if step_pad is not None else cand
                        if cfg.stop_criterion > 0.0 and it >= 3:
                            max_rel = 0.0
                            for c in range(3):
                                if it >= ch_iters[c] or skip_ch[c] or dmax[c] <= 1e-7:
                                    continue
                                if np.any(act_pad):
                                    diff = float(np.mean(np.abs(upd[c, act_pad] - est[c, act_pad])))
                                    ref = float(np.mean(est[c, act_pad])) + 1e-6
                                else:
                                    diff = float(np.mean(np.abs(upd[c] - est[c])))
                                    ref = float(np.mean(est[c])) + 1e-6
                                max_rel = max(max_rel, diff / ref)
                            est = upd
                            if max_rel < cfg.stop_criterion:
                                break
                        else:
                            est = upd
                    p_dec3 = np.empty_like(p_in3, dtype=np.float32)
                    for c in range(3):
                        p_dec3[..., c] = p_in3[..., c] if (skip_ch[c] or dmax[c] <= 1e-7) else est[c, half : half + hp, half : half + wp] * dmax_safe[c]

            iters_list.append(used)
            accum[y0:y1, x0:x1, :] += p_dec3[pad : pad + tile, pad : pad + tile, :] * win2d[..., None]
            w_sum[y0:y1, x0:x1] += win2d

    t_ola_end = time.perf_counter()
    delta = (accum / np.maximum(w_sum[..., None], 1e-6)) - rel
    if float(cfg.wavelet_grain_snr_hi) > float(cfg.snr_gate_hi):
        gk = int(cfg.wavelet_grain_ksize) | 1
        delta_sm = cv2.GaussianBlur(delta, (gk, gk), sigmaX=float(cfg.wavelet_grain_sigma), borderType=cv2.BORDER_REPLICATE)
        sm_raw = cv2.GaussianBlur(rel_lum, (5, 5), sigmaX=1.0, borderType=cv2.BORDER_REPLICATE)
        tg = np.clip((sm_raw - float(cfg.snr_gate_hi) * sig_lum) / max((float(cfg.wavelet_grain_snr_hi) - float(cfg.snr_gate_hi)) * sig_lum, 1e-6), 0.0, 1.0)
        delta = delta_sm + (tg * tg * (3.0 - 2.0 * tg)).astype(np.float32)[..., None] * (delta - delta_sm)
    out = (sky_2d + rel + w_sig_3 * delta).astype(np.float32)
    if alpha_sat is not None:
        out = alpha_sat[..., None] * g_fill + (np.float32(1.0) - alpha_sat[..., None]) * out
    if max_v > 100.0:
        hi_mask = fin[..., None] & (out > np.float32(55000.0))
        if np.any(hi_mask):
            out[hi_mask] = np.float32(55000.0) + np.float32(9500.0) * np.tanh((out[hi_mask] - np.float32(55000.0)) / np.float32(9500.0))
    if not fin.all():
        out[~fin] = np.nan
    return out, {
        "n_tiles": len(ys) * len(xs),
        "mean_iters": float(np.mean(iters_list)) if iters_list else 0.0,
        "sky_bg_s": round(t_bg - t_start, 4),
        "ola_s": round(t_ola_end - t_ola0, 4),
        "sig_sky": [round(float(s), 3) for s in sig_sky],
        "target_fwhm": round(float(shared_tgt_fwhm), 3),
    }


def _deconvolve_spatial_ola(
    hwc_in: np.ndarray,
    psf_field: SpatialPSFField,
    cfg: OLAConfig,
    *,
    is_stars_only: bool = False,
    protect_mask_2d: Optional[np.ndarray] = None,
    sky_bg_override: Optional[np.ndarray] = None,
    sig_sky_override: Optional[np.ndarray] = None,
    per_channel_fields: Optional[tuple[SpatialPSFField, SpatialPSFField, SpatialPSFField]] = None,
) -> tuple[np.ndarray, dict[str, Any], str]:
    rs = _get_rust_deconv()
    if rs is not None and hasattr(rs, "deconvolve_spatial_ola"):
        it_tuple = tuple(int(v) for v in (cfg.iters_per_ch or (cfg.iterations, cfg.iterations, cfg.iterations)))
        prot_arg = np.ascontiguousarray(protect_mask_2d, dtype=np.float32) if protect_mask_2d is not None else None
        sky_arg = np.ascontiguousarray(sky_bg_override, dtype=np.float32) if sky_bg_override is not None else None
        sig_arg = [float(x) for x in sig_sky_override] if sig_sky_override is not None else None
        out_arr, info = rs.deconvolve_spatial_ola(
            np.ascontiguousarray(hwc_in, dtype=np.float32),
            psf_field,
            psf_rgb=list(per_channel_fields) if per_channel_fields is not None else None,
            classic_rl=(cfg.mode == "classic_rl"),
            target_c=float(cfg.target_c),
            fwhm_floor=float(cfg.fwhm_floor),
            tile=int(cfg.tile),
            overlap=int(cfg.overlap),
            pad=int(cfg.pad),
            iters_per_ch=it_tuple,
            reg_lambda=float(cfg.reg_lambda),
            stop_criterion=float(cfg.stop_criterion),
            snr_gate_lo=float(cfg.snr_gate_lo),
            snr_gate_hi=float(cfg.snr_gate_hi),
            snr_dilate_ksize=int(cfg.snr_dilate_ksize),
            snr_blur_sigma=float(cfg.snr_blur_sigma),
            sat_frac_ref=float(cfg.sat_frac_ref),
            bright_damp=bool(cfg.bright_damp),
            wavelet_grain_snr_hi=float(cfg.wavelet_grain_snr_hi),
            wavelet_grain_ksize=int(cfg.wavelet_grain_ksize),
            wavelet_grain_sigma=float(cfg.wavelet_grain_sigma),
            is_stars_only=bool(is_stars_only),
            protect_mask_2d=prot_arg,
            sky_bg_override=sky_arg,
            sig_sky_override=sig_arg,
        )
        return np.asarray(out_arr, dtype=np.float32), dict(info), "rust"
    out_arr, info = _deconvolve_spatial_ola_py(
        hwc_in, psf_field, cfg,
        is_stars_only=is_stars_only, protect_mask_2d=protect_mask_2d,
        sky_bg_override=sky_bg_override, sig_sky_override=sig_sky_override,
        per_channel_fields=per_channel_fields,
    )
    return out_arr, info, "python"


# ── High-level AP-41 Pipeline Coordinator ────────────────────────────────────

def compute_adaptive_rgb_iters(rgb_flds: tuple[SpatialPSFField, SpatialPSFField, SpatialPSFField]) -> tuple[int, int, int]:
    """Concave chromatic-excess iteration schedule anchored to G-channel target."""
    tgt_ref = max(2.02, 0.80 * float(rgb_flds[1].fwhm_center))
    g_f = max(float(rgb_flds[1].fwhm_center), 1.5)
    it_l: list[int] = []
    for c in range(3):
        ex = (float(rgb_flds[c].fwhm_center) / g_f) - 1.0
        v = round(11.0 + 27.0 * (ex ** 0.55)) if ex >= 0.0 else round(11.0 + 12.0 * ex)
        v = round(v * ((g_f / max(tgt_ref, 1.5)) / 1.25) ** 0.8)
        it_l.append(int(np.clip(v, 10, 23)))
    if it_l[0] > 22 and g_f > 4.0:
        it_l[0] = 22
    return (it_l[0], it_l[1], it_l[2])


def deconvolve_spatially_varying(
    image: np.ndarray,
    *,
    scene_class: Optional[str] = None,
    starless_lin: Optional[np.ndarray] = None,
    stars_lin: Optional[np.ndarray] = None,
    measure_after: bool = False,
    use_gpu: bool = True,
) -> SpatialDeconvResult:
    """Layer-aware AP-41 spatial PSF deconvolution on linear RAM image.

    - Preserves original layout ((H, W, 3) or (3, H, W)) and finite/NaN borders.
    - When ``starless_lin`` and ``stars_lin`` are supplied, executes ``SPLIT_LAYER``.
    - Otherwise executes ``SINGLE_LAYER`` Sky-Isolated OLA.
    - Uses batched CuPy GPU acceleration when available and ``use_gpu=True``,
      falling back loudly to Rust CPU (or Python) on GPU disable/absence/OOM.
    - Never touches disk (Chronos D4 == 0 extra disk reads).
    """
    t0 = time.perf_counter()
    arr = np.asarray(image, dtype=np.float32)
    ch_first = arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3
    if arr.ndim != 3 or (not ch_first and arr.shape[2] != 3):
        return SpatialDeconvResult(
            image=arr.copy(), starless_image=starless_lin, ap41_mode="SKIP_MONO",
            skip_reason="mono_or_invalid_shape", psf_mode="skip_no_psf",
            fwhm_in_center=0.0, fwhm_in_corners=0.0, ab_in_corners=1.0,
            fwhm_out_center=0.0, fwhm_out_corners=0.0, ab_out_corners=1.0,
            ab_reduction_pct=0.0, backend="none",
            elapsed_s=float(time.perf_counter() - t0), psf_s=0.0, ola_s=0.0,
        )

    hwc = np.moveaxis(arr, 0, -1) if ch_first else arr
    fin = np.isfinite(hwc).all(axis=2)
    nan_frac = 1.0 - float(np.mean(fin)) if fin.size else 1.0

    def _ret(out_hwc: np.ndarray, **kw) -> SpatialDeconvResult:
        out_final = np.moveaxis(out_hwc, -1, 0) if ch_first else out_hwc
        return SpatialDeconvResult(image=np.asarray(out_final, dtype=np.float32), **kw)

    if str(scene_class or "").upper() == "UNCERTAIN" or nan_frac > 0.5:
        return _ret(
            hwc.copy(),
            starless_image=starless_lin,
            ap41_mode="SKIP_UNCERTAIN",
            skip_reason="ap40_uncertain_or_nan" if nan_frac <= 0.5 else f"nan_fraction={nan_frac:.2f}",
            psf_mode="skip_no_psf",
            fwhm_in_center=0.0, fwhm_in_corners=0.0, ab_in_corners=1.0,
            fwhm_out_center=0.0, fwhm_out_corners=0.0, ab_out_corners=1.0,
            ab_reduction_pct=0.0, backend="none",
            elapsed_s=float(time.perf_counter() - t0), psf_s=0.0, ola_s=0.0,
        )

    t_psf0 = time.perf_counter()
    lum_fld, rgb_flds = estimate_rgb_psf_fields(hwc, beta_max=10.0)
    psf_s = float(time.perf_counter() - t_psf0)

    if lum_fld.fallback_mode == "skip_no_psf":
        return _ret(
            hwc.copy(),
            starless_image=starless_lin,
            ap41_mode="SKIP_NO_PSF",
            skip_reason=f"insufficient_psf_stars(n={len(lum_fld.samples)},r2={lum_fld.median_r2:.2f})",
            psf_mode="skip_no_psf",
            fwhm_in_center=0.0, fwhm_in_corners=0.0, ab_in_corners=1.0,
            fwhm_out_center=0.0, fwhm_out_corners=0.0, ab_out_corners=1.0,
            ab_reduction_pct=0.0, backend=lum_fld.backend,
            elapsed_s=float(time.perf_counter() - t0), psf_s=psf_s, ola_s=0.0,
            lum_field=lum_fld, rgb_fields=rgb_flds,
        )

    g_c, b_c = float(rgb_flds[1].fwhm_center), float(rgb_flds[2].fwhm_center)
    is_nyquist = (g_c <= 2.15 and lum_fld.fwhm_corners_mean <= 2.30) or min(g_c, b_c) <= 1.85
    if is_nyquist:
        return _ret(
            hwc.copy(),
            starless_image=starless_lin,
            ap41_mode="SKIP_NYQUIST",
            skip_reason=f"nyquist_floor(G={g_c:.2f},corners={lum_fld.fwhm_corners_mean:.2f})",
            psf_mode=lum_fld.fallback_mode,
            fwhm_in_center=lum_fld.fwhm_center, fwhm_in_corners=lum_fld.fwhm_corners_mean, ab_in_corners=lum_fld.ab_corners_mean,
            fwhm_out_center=lum_fld.fwhm_center, fwhm_out_corners=lum_fld.fwhm_corners_mean, ab_out_corners=lum_fld.ab_corners_mean,
            ab_reduction_pct=0.0, backend=lum_fld.backend,
            elapsed_s=float(time.perf_counter() - t0), psf_s=psf_s, ola_s=0.0,
            lum_field=lum_fld, rgb_fields=rgb_flds,
        )

    iters_rgb = compute_adaptive_rgb_iters(rgb_flds)
    ola_s = 0.0
    prep_s = 0.0
    peak_vram_mb = 0.0
    fallback_reason = ""
    backend_used = lum_fld.backend
    sl_out_final: Optional[np.ndarray] = None
    lin_dec: Optional[np.ndarray] = None
    ap41_mode = "SINGLE_LAYER"

    from astrostack.ai.spatial_deconv_gpu import (
        deconvolve_single_layer_gpu,
        deconvolve_split_layer_gpu,
        gpu_deconv_available,
    )

    gpu_ok, gpu_why = gpu_deconv_available(use_gpu=bool(use_gpu))
    if not gpu_ok and not use_gpu:
        fallback_reason = gpu_why
    elif not gpu_ok:
        fallback_reason = gpu_why

    if starless_lin is not None and stars_lin is not None:
        sl_arr = np.asarray(starless_lin, dtype=np.float32)
        sl_ch_first = sl_arr.ndim == 3 and sl_arr.shape[0] == 3 and sl_arr.shape[2] != 3
        sl_hwc = np.moveaxis(sl_arr, 0, -1) if sl_ch_first else sl_arr
        cfg_stars = OLAConfig(
            mode="target_psf", target_c=0.80, fwhm_floor=2.02,
            tile=384, overlap=48, pad=24, iterations=14, iters_per_ch=iters_rgb,
            reg_lambda=1.0 / 900.0, stop_criterion=0.0005,
            snr_gate_lo=1.8, snr_gate_hi=4.5, snr_dilate_ksize=11, snr_blur_sigma=2.3,
            sat_frac_ref=0.85, bright_damp=True, wavelet_grain_snr_hi=14.0,
        )
        cfg_sl = OLAConfig(
            mode="target_psf", target_c=0.84, fwhm_floor=2.15,
            tile=384, overlap=48, pad=24, iterations=5, iters_per_ch=(5, 5, 5),
            reg_lambda=1.0 / 320.0, stop_criterion=0.002,
            snr_gate_lo=5.0, snr_gate_hi=10.0, snr_dilate_ksize=7, snr_blur_sigma=1.4,
            sat_frac_ref=0.85, bright_damp=False, wavelet_grain_snr_hi=45.0,
            wavelet_grain_ksize=5, wavelet_grain_sigma=1.25,
        )
        if gpu_ok:
            try:
                lin_dec, sl_dec, info_g = deconvolve_split_layer_gpu(
                    hwc, sl_hwc, lum_fld, rgb_flds, cfg_stars, cfg_sl, scene_class=scene_class
                )
                ola_s = float(info_g.get("ola_s", 0.0))
                prep_s = float(info_g.get("prep_s", 0.0))
                peak_vram_mb = float(info_g.get("peak_vram_mb", 0.0))
                backend_used = "cupy"
                ap41_mode = "SPLIT_LAYER"
                sl_out_final = np.moveaxis(sl_dec, -1, 0) if sl_ch_first else sl_dec
            except Exception as _gpu_exc:
                log.warning("AP-41b CuPy GPU SPLIT_LAYER fallback to CPU (%s: %s)", type(_gpu_exc).__name__, _gpu_exc)
                fallback_reason = f"gpu_fallback:{type(_gpu_exc).__name__}"
                lin_dec = None

        if lin_dec is None:
            t_cpu0 = time.perf_counter()
            st_diff = np.where(fin[..., None], hwc - sl_hwc, np.nan).astype(np.float32)
            stars_pos = np.where(fin[..., None], np.maximum(st_diff, 0.0), np.nan).astype(np.float32)
            stars_neg = np.where(fin[..., None], np.minimum(st_diff, 0.0), 0.0).astype(np.float32)

            sky_2d, sig_sky = estimate_sky_and_noise(sl_hwc)
            max_raw_v = float(np.nanmax(hwc[fin]))
            sat_ref_raw = (0.95 * max_raw_v if max_raw_v >= 40000.0 else 65535.0) if max_raw_v > 100.0 else max(1.0, float(np.nanpercentile(hwc[fin], 99.999)))
            raw_sat = (np.max(np.nan_to_num(hwc, nan=0.0), axis=2) >= 0.82 * sat_ref_raw).astype(np.uint8)
            if np.any(raw_sat):
                raw_halo = cv2.dilate(raw_sat, _ellipse_kernel(17))
                sat_prot_2d = cv2.GaussianBlur(raw_halo.astype(np.float32), (21, 21), sigmaX=4.5, borderType=cv2.BORDER_REPLICATE)
            else:
                sat_prot_2d = None

            stars_dec, info_st, b_st = _deconvolve_spatial_ola(
                stars_pos, lum_fld, cfg_stars,
                is_stars_only=True, protect_mask_2d=sat_prot_2d,
                sky_bg_override=np.zeros_like(sky_2d), sig_sky_override=sig_sky,
                per_channel_fields=rgb_flds,
            )

            sat_ref_sl = 65535.0 if max_raw_v > 100.0 else max(1.0, float(np.nanpercentile(hwc[fin], 99.999)))
            sl_rel = np.maximum(np.nan_to_num(sl_hwc, nan=0.0) - sky_2d, 0.0)
            sl_lum = 0.2126 * sl_rel[..., 0] + 0.7152 * sl_rel[..., 1] + 0.0722 * sl_rel[..., 2]
            protect_2d = None
            if scene_class == "HDR_CORE":
                core_thr = max(0.35 * sat_ref_sl, float(np.percentile(sl_lum, 99.6)))
                pm = np.clip((sl_lum - 0.65 * core_thr) / max(0.35 * core_thr, 1e-6), 0.0, 1.0).astype(np.float32)
                protect_2d = cv2.GaussianBlur(pm, (15, 15), sigmaX=4.0, borderType=cv2.BORDER_REPLICATE)
            elif scene_class == "REFLECTION_CLUSTER":
                halo_thr = max(0.06 * sat_ref_sl, float(np.percentile(sl_lum, 99.0)))
                pm = np.clip((sl_lum - 0.5 * halo_thr) / max(0.5 * halo_thr, 1e-6), 0.0, 1.0).astype(np.float32)
                pm = cv2.dilate(pm, np.ones((15, 15), np.uint8))
                protect_2d = cv2.GaussianBlur(pm, (21, 21), sigmaX=6.0, borderType=cv2.BORDER_REPLICATE)

            sl_dec, info_sl, _ = _deconvolve_spatial_ola(
                sl_hwc, lum_fld, cfg_sl,
                is_stars_only=False, protect_mask_2d=protect_2d,
                sky_bg_override=sky_2d, sig_sky_override=sig_sky,
                per_channel_fields=rgb_flds,
            )

            lin_dec = np.where(fin[..., None], sl_dec + stars_dec + stars_neg, np.nan).astype(np.float32)
            if max_raw_v > 100.0:
                hi_m = fin[..., None] & (lin_dec > np.float32(55000.0))
                if np.any(hi_m):
                    lin_dec[hi_m] = np.float32(55000.0) + np.float32(9500.0) * np.tanh((lin_dec[hi_m] - np.float32(55000.0)) / np.float32(9500.0))

            ola_s = float(info_st.get("ola_s", 0.0)) + float(info_sl.get("ola_s", 0.0))
            prep_s = max(0.0, float(time.perf_counter() - t_cpu0) - ola_s)
            backend_used = b_st
            ap41_mode = "SPLIT_LAYER"
            sl_out_final = np.moveaxis(sl_dec, -1, 0) if sl_ch_first else sl_dec
    else:
        cfg_single = OLAConfig(
            mode="target_psf", target_c=0.80, fwhm_floor=2.02,
            tile=384, overlap=48, pad=24, iterations=14, iters_per_ch=iters_rgb,
            reg_lambda=1.0 / 800.0, stop_criterion=0.0005,
            snr_gate_lo=3.8, snr_gate_hi=8.5, snr_dilate_ksize=11, snr_blur_sigma=2.3,
            sat_frac_ref=0.85, bright_damp=True, wavelet_grain_snr_hi=35.0,
            wavelet_grain_ksize=5, wavelet_grain_sigma=1.1,
        )
        if gpu_ok:
            try:
                lin_dec, info_g = deconvolve_single_layer_gpu(hwc, lum_fld, rgb_flds, cfg_single)
                ola_s = float(info_g.get("ola_s", 0.0))
                prep_s = float(info_g.get("prep_s", 0.0))
                peak_vram_mb = float(info_g.get("peak_vram_mb", 0.0))
                backend_used = "cupy"
                ap41_mode = "SINGLE_LAYER"
            except Exception as _gpu_exc:
                log.warning("AP-41b CuPy GPU SINGLE_LAYER fallback to CPU (%s: %s)", type(_gpu_exc).__name__, _gpu_exc)
                fallback_reason = f"gpu_fallback:{type(_gpu_exc).__name__}"
                lin_dec = None

        if lin_dec is None:
            t_cpu0 = time.perf_counter()
            lin_dec, info_s, backend_used = _deconvolve_spatial_ola(
                hwc, lum_fld, cfg_single, is_stars_only=False, per_channel_fields=rgb_flds,
            )
            ola_s = float(info_s.get("ola_s", 0.0))
            prep_s = max(0.0, float(time.perf_counter() - t_cpu0) - ola_s)
            ap41_mode = "SINGLE_LAYER"

    f_out_c, f_out_corn, ab_out_corn = lum_fld.fwhm_center, lum_fld.fwhm_corners_mean, lum_fld.ab_corners_mean
    ab_red_pct = 0.0
    measure_after_s = 0.0
    if measure_after:
        t_ma0 = time.perf_counter()
        out_fld = estimate_psf_field_poly2(lin_dec, beta_max=10.0)
        measure_after_s = float(time.perf_counter() - t_ma0)
        if out_fld.fallback_mode != "skip_no_psf":
            f_out_c = out_fld.fwhm_center
            f_out_corn = out_fld.fwhm_corners_mean
            ab_out_corn = out_fld.ab_corners_mean
            if lum_fld.ab_corners_mean > 1.005:
                ab_red_pct = 100.0 * (lum_fld.ab_corners_mean - ab_out_corn) / max(lum_fld.ab_corners_mean - 1.0, 1e-6)

    return _ret(
        lin_dec,
        starless_image=sl_out_final,
        ap41_mode=ap41_mode,
        skip_reason="",
        psf_mode=lum_fld.fallback_mode,
        fwhm_in_center=lum_fld.fwhm_center,
        fwhm_in_corners=lum_fld.fwhm_corners_mean,
        ab_in_corners=lum_fld.ab_corners_mean,
        fwhm_out_center=f_out_c,
        fwhm_out_corners=f_out_corn,
        ab_out_corners=ab_out_corn,
        ab_reduction_pct=ab_red_pct,
        backend=backend_used,
        elapsed_s=float(time.perf_counter() - t0),
        psf_s=psf_s,
        ola_s=ola_s,
        lum_field=lum_fld,
        rgb_fields=rgb_flds,
        prep_s=prep_s,
        measure_after_s=measure_after_s,
        peak_vram_mb=peak_vram_mb,
        fallback_reason=fallback_reason,
    )
