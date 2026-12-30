"""Noise-consistent physical ADU synthetic generator for AP-36b v2 Starless Separation.

Physics invariant:
    B_adu = physical ADU sky (40..120 ADU) + diverse LP/IRCUT nebulae (5..1800 ADU) + Hard Negatives
    N_adu = shared Poisson/read noise realization (sig ~ 0.5..3.5 ADU, mild Bayer correlation)
    S_adu = additive real Seestar S30 Pro PSFs (faint 4 sigma -> saturated 50k-65k+ ADU)

    Target_lin = clip(B_adu + N_adu, 0, 65535)
    Input_lin  = clip(B_adu + S_adu + N_adu, 0, 65535)

Both Target_lin and Input_lin pass through the IDENTICAL inference
``calibrate_hdr_asinh_domain(Input_lin)`` + ``clip(linear_to_asinh_unit, 0, 1)``,
so train and holdout inference match 1-to-1 with zero out-of-distribution drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from starless_lab_v1.domain import (
    AsinhDomainParams,
    DEFAULT_ASINH_SOFTNESS,
    calibrate_hdr_asinh_domain,
    linear_to_asinh_unit,
    make_dual_range_input,
)

SENSOR_CEIL_ADU = 65535.0


def _fbm_surface(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Multi-scale smooth astrophotography nebula/dust texture in [0, 1]."""
    acc = np.zeros((h, w), dtype=np.float32)
    weight_sum = 0.0
    for grid, wgt in ((4, 0.50), (9, 0.30), (19, 0.14), (39, 0.06)):
        coarse = rng.normal(0.0, 1.0, size=(grid, grid)).astype(np.float32)
        up = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += wgt * up
        weight_sum += wgt
    acc /= max(weight_sum, 1e-6)
    acc = acc - float(np.min(acc))
    mx = float(np.max(acc))
    if mx > 1e-6:
        acc = acc / mx
    return acc.astype(np.float32)


def _procedural_sersic_galaxy_adu(
    rng: np.random.Generator,
    h: int,
    w: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate an elliptical/spiral Sersic galaxy core in physical ADU + Hard Negative mask."""
    cy = float(rng.uniform(0.22 * h, 0.78 * h))
    cx = float(rng.uniform(0.22 * w, 0.78 * w))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta = float(rng.uniform(0.0, np.pi))
    dx = xx - cx
    dy = yy - cy
    xr = dx * np.cos(theta) + dy * np.sin(theta)
    yr = -dx * np.sin(theta) + dy * np.cos(theta)
    q = float(rng.uniform(0.45, 0.92))
    r_ell = np.sqrt(xr * xr + (yr / q) ** 2 + 1e-4)
    r_eff = float(rng.uniform(9.0, 28.0))
    n_ser = float(rng.uniform(1.0, 3.2))
    bn = 1.9992 * n_ser - 0.3271
    amp = float(rng.uniform(55.0, 620.0))
    prof = amp * np.exp(-bn * (np.power(np.maximum(r_ell / r_eff, 1e-3), 1.0 / n_ser) - 1.0))
    prof = np.clip(prof, 0.0, 1600.0).astype(np.float32)

    tint_core = np.array([1.15, 1.00, 0.78], dtype=np.float32)
    tint_disk = np.array([0.92, 1.00, 1.08], dtype=np.float32)
    blend = np.clip(prof / max(float(np.max(prof)), 1e-4), 0.0, 1.0)[..., None]
    rgb = prof[..., None] * (blend * tint_core[None, None, :] + (1.0 - blend) * tint_disk[None, None, :])
    hn_mask = (prof > 0.10 * amp).astype(np.float32)
    return rgb.astype(np.float32), hn_mask


def _synthesize_background_adu(
    rng: np.random.Generator,
    h: int,
    w: int,
    hn_bank: np.ndarray,
    *,
    force_palette: str | None = None,
    force_galaxy_hn: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize physical ADU sky + diverse LP/IRCUT nebulae + Hard Negatives."""
    sky_adu = float(rng.uniform(40.0, 120.0))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx = float(rng.uniform(-4.0, 4.0))
    gy = float(rng.uniform(-4.0, 4.0))
    bg = np.full((h, w, 3), sky_adu, dtype=np.float32)
    bg += (gx * (xx / max(w, 1) - 0.5) + gy * (yy / max(h, 1) - 0.5))[..., None]

    hn_mask = np.zeros((h, w), dtype=np.float32)
    neb_roll = float(rng.random())
    if force_palette is not None or neb_roll < 0.78:
        neb1 = np.power(_fbm_surface(rng, h, w), float(rng.uniform(1.3, 2.5)))
        neb2 = np.power(_fbm_surface(rng, h, w), float(rng.uniform(1.5, 2.7)))
        dust_fbm = np.power(_fbm_surface(rng, h, w), 1.6)
        if force_palette == "reflection":
            pal = "reflection"
        else:
            u_pal = float(rng.random())
            if u_pal < 0.30:
                pal = "halpha"
            elif u_pal < 0.55:
                pal = "oiii_dual"
            elif u_pal < 0.82:
                pal = "reflection"
            else:
                pal = "cirrus"

        if pal == "halpha":
            # Deep saturated H-alpha emission + subtle OIII core filaments
            amp1 = float(rng.uniform(18.0, 420.0))
            amp2 = float(rng.uniform(6.0, 140.0))
            bg += amp1 * neb1[..., None] * np.array([2.35, 0.32, 0.40], dtype=np.float32)[None, None, :]
            bg += amp2 * neb2[..., None] * np.array([0.25, 1.05, 1.32], dtype=np.float32)[None, None, :]
        elif pal == "oiii_dual":
            # Teal OIII + deep H-alpha rim (Helix / Cygnus / Veil LP dual-band)
            amp1 = float(rng.uniform(14.0, 260.0))
            amp2 = float(rng.uniform(18.0, 320.0))
            bg += amp1 * neb1[..., None] * np.array([0.22, 1.05, 1.35], dtype=np.float32)[None, None, :]
            bg += amp2 * neb2[..., None] * np.array([2.40, 0.35, 0.35], dtype=np.float32)[None, None, :]
        elif pal == "reflection":
            # Rich Pleiades / Iris blue reflection veil + dark dust absorption lanes
            amp1 = float(rng.uniform(24.0, 260.0))
            bg += amp1 * neb1[..., None] * np.array([0.48, 0.86, 1.55], dtype=np.float32)[None, None, :]
            dust_att = np.clip(1.0 - float(rng.uniform(0.15, 0.50)) * dust_fbm, 0.35, 1.0)
            bg = sky_adu + (bg - sky_adu) * dust_att[..., None]
        else:
            # Broadband brown/warm Milky Way dust & faint cirrus
            amp1 = float(rng.uniform(10.0, 120.0))
            bg += amp1 * neb1[..., None] * np.array([1.15, 0.96, 0.82], dtype=np.float32)[None, None, :]

    if force_galaxy_hn or (force_palette != "reflection" and float(rng.random()) < 0.36):
        if hn_bank.shape[0] > 0 and float(rng.random()) < 0.55:
            idx = int(rng.integers(0, hn_bank.shape[0]))
            patch = hn_bank[idx]
            ph, pw = patch.shape[:2]
            if ph >= h and pw >= w:
                y0 = int(rng.integers(0, max(1, ph - h + 1)))
                x0 = int(rng.integers(0, max(1, pw - w + 1)))
                sub = patch[y0 : y0 + h, x0 : x0 + w, :]
            else:
                sub = cv2.resize(patch, (w, h), interpolation=cv2.INTER_LINEAR)
            k_rot = int(rng.integers(0, 4))
            sub = np.rot90(sub, k=k_rot).copy()
            if float(rng.random()) < 0.5:
                sub = np.fliplr(sub).copy()
            scale_hn = float(rng.uniform(35.0, 480.0))
            bg += scale_hn * sub
            lum_hn = 0.2126 * sub[..., 0] + 0.7152 * sub[..., 1] + 0.0722 * sub[..., 2]
            lum_sm = cv2.GaussianBlur(np.maximum(lum_hn - float(np.percentile(lum_hn, 15.0)), 0.0), (0, 0), sigmaX=4.0)
            hn_thr = max(0.20, 0.32 * float(np.max(lum_sm)))
            hn_mask = np.maximum(hn_mask, (lum_sm > hn_thr).astype(np.float32))
        else:
            gal_rgb, gal_m = _procedural_sersic_galaxy_adu(rng, h, w)
            bg += gal_rgb
            hn_mask = np.maximum(hn_mask, gal_m)

    return np.clip(bg, 5.0, 5000.0).astype(np.float32), hn_mask.astype(np.float32)


def _apply_radial_coma_distortion(
    rng: np.random.Generator,
    stamp: np.ndarray,
    cx: float,
    cy: float,
    h: int,
    w: int,
) -> np.ndarray:
    """Inject realistic Seestar radial corner ellipticity/coma (a/b ≈ 1.15–1.30)."""
    dx = cx - 0.5 * float(w)
    dy = cy - 0.5 * float(h)
    r_frac = float(np.hypot(dx, dy) / max(np.hypot(0.5 * w, 0.5 * h), 1.0))
    if r_frac < 0.30 and float(rng.random()) < 0.70:
        return stamp
    ps = stamp.shape[0]
    c = 0.5 * float(ps - 1)
    theta = float(np.arctan2(dy, dx)) if (abs(dx) + abs(dy)) > 1.0 else float(rng.uniform(0.0, np.pi))
    ab = float(rng.uniform(1.15, 1.30))
    sx = float(np.sqrt(ab))
    sy = float(1.0 / sx)
    ct, st = float(np.cos(theta)), float(np.sin(theta))
    R = np.array([[ct, -st], [st, ct]], dtype=np.float32)
    S = np.array([[sx, 0.0], [0.0, sy]], dtype=np.float32)
    A = R @ S @ R.T
    t = np.array([c, c], dtype=np.float32) - A @ np.array([c, c], dtype=np.float32)
    M = np.column_stack([A, t]).astype(np.float32)
    warped = cv2.warpAffine(stamp, M, (ps, ps), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if float(rng.random()) < 0.75:
        coma_shift = float(rng.uniform(0.6, 1.4))
        M_c = np.array([[1.0, 0.0, coma_shift * ct], [0.0, 1.0, coma_shift * st]], dtype=np.float32)
        fan = cv2.warpAffine(warped, M_c, (ps, ps), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        warped = np.maximum(warped, 0.28 * fan).astype(np.float32)
    return warped


def _place_real_s30pro_stars_adu(
    rng: np.random.Generator,
    h: int,
    w: int,
    psf_bank: np.ndarray,
    *,
    sig_adu: float = 1.5,
    extreme_mode: str = "normal",
    psf_tiers: np.ndarray | None = None,
    super_psf_bank: np.ndarray | None = None,
    trap_anchor: tuple[int, int] | None = None,
    feature_anchor: tuple[int, int] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Place physical-ADU Seestar S30 Pro PSF stars + Racine/Filter Halo bright stars."""
    anchor_pt = feature_anchor if feature_anchor is not None else trap_anchor
    stars = np.zeros((h, w, 3), dtype=np.float32)
    core_mask = np.zeros((h, w), dtype=np.float32)
    apron_mask = np.zeros((h, w), dtype=np.float32)
    sat_donut_mask = np.zeros((h, w), dtype=np.float32)
    n_stars = int(rng.integers(45, 280)) if h >= 320 else int(rng.integers(32, 200))
    ps = psf_bank.shape[1]
    half = ps // 2
    corner_pool = (
        np.where(psf_tiers == "corner")[0]
        if (psf_tiers is not None and len(psf_tiers) == psf_bank.shape[0])
        else np.empty(0, dtype=np.int64)
    )

    def _stamp_one(
        cx: int,
        cy: int,
        flux_adu: float,
        col: np.ndarray,
        *,
        force_coma: bool = False,
    ) -> None:
        if force_coma and corner_pool.size > 0 and float(rng.random()) < 0.65:
            p_idx = int(corner_pool[int(rng.integers(0, corner_pool.size))])
        else:
            p_idx = int(rng.integers(0, psf_bank.shape[0]))
        stamp = psf_bank[p_idx]
        rot = int(rng.integers(0, 4))
        if rot:
            stamp = np.rot90(stamp, k=rot)
        if float(rng.random()) < 0.5:
            stamp = np.fliplr(stamp)

        if force_coma or float(rng.random()) < 0.25:
            stamp = _apply_radial_coma_distortion(rng, stamp, float(cx), float(cy), h, w)

        dx = float(rng.uniform(-0.5, 0.5))
        dy = float(rng.uniform(-0.5, 0.5))
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        stamp_s = cv2.warpAffine(stamp, M, (ps, ps), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

        y0, y1 = max(0, cy - half), min(h, cy + half + 1)
        x0, x1 = max(0, cx - half), min(w, cx + half + 1)
        sy0, sy1 = y0 - (cy - half), y1 - (cy - half)
        sx0, sx1 = x0 - (cx - half), x1 - (cx - half)
        add = stamp_s[sy0:sy1, sx0:sx1, :] * (flux_adu * col[None, None, :])
        stars[y0:y1, x0:x1, :] += add

        star_l = np.max(add, axis=2)
        pk_local = max(float(np.max(star_l)), 1e-3)
        core_thr = max(18.0 * sig_adu, 0.14 * pk_local)
        wing_thr = max(4.0, 2.0 * sig_adu)
        is_core = (star_l >= core_thr).astype(np.float32)
        is_wing = ((star_l >= wing_thr) & (star_l < core_thr)).astype(np.float32)
        core_mask[y0:y1, x0:x1] = np.maximum(core_mask[y0:y1, x0:x1], is_core)
        apron_mask[y0:y1, x0:x1] = np.maximum(apron_mask[y0:y1, x0:x1], is_wing)

    def _stamp_super_bright(
        cx: int,
        cy: int,
        flux_mult_sat: float,
        col: np.ndarray,
        *,
        faint_wing_seestar: bool = False,
    ) -> None:
        """Render super-bright star (Alcyone / 52 Cygni) via Racine r^-alpha + filter halo + sensor clip."""
        use_real = (
            (not faint_wing_seestar)
            and super_psf_bank is not None
            and super_psf_bank.shape[0] > 0
            and float(rng.random()) < 0.55
        )
        if use_real:
            sp_idx = int(rng.integers(0, super_psf_bank.shape[0]))
            sp = super_psf_bank[sp_idx]
            rot = int(rng.integers(0, 4))
            if rot:
                sp = np.rot90(sp, k=rot)
            if float(rng.random()) < 0.5:
                sp = np.fliplr(sp)
            sh = sp.shape[0] // 2
            y0, y1 = max(0, cy - sh), min(h, cy + sh + 1)
            x0, x1 = max(0, cx - sh), min(w, cx + sh + 1)
            sy0, sy1 = y0 - (cy - sh), y1 - (cy - sh)
            sx0, sx1 = x0 - (cx - sh), x1 - (cx - sh)
            f_adu = float(flux_mult_sat * SENSOR_CEIL_ADU)
            sat_add = sp[sy0:sy1, sx0:sx1, :] * (f_adu * col[None, None, :])
            yy_h, xx_h = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            rr_h = np.hypot(yy_h - cy, xx_h - cx)
            by0, by1, bx0, bx1 = y0, y1, x0, x1
        else:
            r_box = 60
            by0, by1 = max(0, cy - r_box), min(h, cy + r_box + 1)
            bx0, bx1 = max(0, cx - r_box), min(w, cx + r_box + 1)
            yy_h, xx_h = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
            rr_h = np.hypot(yy_h - cy, xx_h - cx)
            if faint_wing_seestar:
                # Match Seestar S50 bright star profile (e.g. C34_LP 52 Cygni: 65k saturated core
                # dropping to +35..+140 ADU optical apron at r=10..24 px).
                r_c = float(rng.uniform(1.8, 2.6))
                moffat = np.power(1.0 + (rr_h / r_c) ** 2, -2.5).astype(np.float32)
                alpha_r = float(rng.uniform(2.3, 2.8))
                r_w = float(rng.uniform(2.6, 4.4))
                racine = float(rng.uniform(0.006, 0.026)) * np.power(1.0 + (rr_h / r_w) ** 2, -0.5 * alpha_r).astype(np.float32)
                eta = float(rng.uniform(0.0008, 0.0045))
                r_h = float(rng.uniform(11.0, 20.0))
                s_h = float(rng.uniform(4.0, 7.5))
            else:
                r_c = float(rng.uniform(2.2, 3.6))
                moffat = np.power(1.0 + (rr_h / r_c) ** 2, -2.2).astype(np.float32)
                alpha_r = float(rng.uniform(2.1, 2.5))
                r_w = float(rng.uniform(4.5, 8.5))
                racine = float(rng.uniform(0.04, 0.14)) * np.power(1.0 + (rr_h / r_w) ** 2, -0.5 * alpha_r).astype(np.float32)
                eta = float(rng.uniform(0.004, 0.022))
                r_h = float(rng.uniform(16.0, 32.0))
                s_h = float(rng.uniform(5.0, 10.0))
            filter_halo = eta * np.exp(-((rr_h - r_h) ** 2) / (2.0 * s_h * s_h)).astype(np.float32)
            taper = np.clip((58.0 - rr_h) / 10.0, 0.0, 1.0).astype(np.float32)
            psf_tot = ((1.0 - eta) * (moffat + racine) + filter_halo) * taper
            sat_add = (float(flux_mult_sat * SENSOR_CEIL_ADU) * psf_tot)[..., None] * col[None, None, :]

        stars[by0:by1, bx0:bx1, :] += sat_add
        tot_box = np.max(sat_add, axis=2)
        is_sat_core = (tot_box >= 0.45 * SENSOR_CEIL_ADU).astype(np.float32)
        is_wing_halo = (
            ((tot_box >= max(2.5, 1.3 * sig_adu)) & (tot_box < 0.45 * SENSOR_CEIL_ADU))
            | ((rr_h >= 6.0) & (rr_h <= 42.0) & (tot_box >= max(1.5, 1.0 * sig_adu)))
        ).astype(np.float32)
        core_mask[by0:by1, bx0:bx1] = np.maximum(core_mask[by0:by1, bx0:bx1], is_sat_core)
        apron_mask[by0:by1, bx0:bx1] = np.maximum(apron_mask[by0:by1, bx0:bx1], is_wing_halo)
        donut_ring = ((rr_h >= 6.0) & (rr_h <= 40.0) & (tot_box >= max(1.5, 1.0 * sig_adu))).astype(np.float32)
        sat_donut_mask[by0:by1, bx0:bx1] = np.maximum(sat_donut_mask[by0:by1, bx0:bx1], donut_ring)

    for _ in range(n_stars):
        u_col = float(rng.random())
        if u_col < 0.30:
            col = np.array([0.78, 0.94, 1.25], dtype=np.float32)
        elif u_col < 0.72:
            col = np.array([0.98, 1.00, 0.98], dtype=np.float32)
        else:
            col = np.array([1.35, 0.96, 0.58], dtype=np.float32)

        u_flux = float(rng.random())
        if u_flux < 0.76:
            f_lo = max(8.0, 4.0 * sig_adu)
            f_hi = max(f_lo * 2.0, 80.0 * sig_adu)
            flux_adu = float(np.exp(rng.uniform(np.log(f_lo), np.log(f_hi))))
        elif u_flux < 0.94:
            flux_adu = float(np.exp(rng.uniform(np.log(120.0), np.log(1800.0))))
        else:
            flux_adu = float(np.exp(rng.uniform(np.log(1800.0), np.log(28000.0))))
        _stamp_one(
            int(rng.integers(0, w)),
            int(rng.integers(0, h)),
            flux_adu,
            col,
            force_coma=(extreme_mode == "corner_coma"),
        )

    # Pleiades / 52 Cygni: super-bright saturated stars (F in [1.5..45] I_sat) with Racine r^-alpha wings + filter halo
    if extreme_mode == "pleiades":
        if anchor_pt is not None:
            cx0, cy0 = anchor_pt
        else:
            cx0 = int(rng.integers(max(48, w // 6), max(49, w - w // 6)))
            cy0 = int(rng.integers(max(48, h // 6), max(49, h - h // 6)))
        if float(rng.random()) < 0.60:
            # Alcyone-like tight saturated cluster (2-4 stars spaced 6-18 px apart on reflection cloud)
            n_cl = int(rng.integers(2, 5))
            base_col = (
                np.array([0.78, 0.94, 1.28], dtype=np.float32)
                if float(rng.random()) < 0.85
                else np.array([1.28, 0.98, 0.70], dtype=np.float32)
            )
            for k_c in range(n_cl):
                if k_c == 0:
                    sx, sy = cx0, cy0
                    f_mult = float(np.exp(rng.uniform(np.log(3.5), np.log(45.0))))
                else:
                    ang_c = float(rng.uniform(0.0, 2.0 * np.pi))
                    sep_c = float(rng.uniform(6.0, 18.0))
                    sx = int(np.clip(round(cx0 + sep_c * np.cos(ang_c)), 24, w - 25))
                    sy = int(np.clip(round(cy0 + sep_c * np.sin(ang_c)), 24, h - 25))
                    f_mult = float(np.exp(rng.uniform(np.log(1.2), np.log(16.0))))
                col_j = base_col * rng.uniform(0.90, 1.10, size=3).astype(np.float32)
                _stamp_super_bright(sx, sy, flux_mult_sat=f_mult, col=col_j, faint_wing_seestar=(float(rng.random()) < 0.35))
                yy_o, xx_o = np.mgrid[max(0, sy - 42) : min(h, sy + 43), max(0, sx - 42) : min(w, sx + 43)].astype(np.float32)
                rr_o = np.hypot(yy_o - sy, xx_o - sx)
                ov_ring = ((rr_o >= 8.0) & (rr_o <= 40.0)).astype(np.float32)
                apron_mask[max(0, sy - 42) : min(h, sy + 43), max(0, sx - 42) : min(w, sx + 43)] = np.maximum(
                    apron_mask[max(0, sy - 42) : min(h, sy + 43), max(0, sx - 42) : min(w, sx + 43)],
                    ov_ring,
                )
        else:
            n_bright = int(rng.integers(1, 3))
            for idx_b in range(n_bright):
                cx = cx0 if idx_b == 0 else int(rng.integers(max(44, w // 6), max(45, w - w // 6)))
                cy = cy0 if idx_b == 0 else int(rng.integers(max(44, h // 6), max(45, h - h // 6)))
                col = (
                    np.array([0.78, 0.94, 1.28], dtype=np.float32)
                    if float(rng.random()) < 0.85
                    else np.array([1.28, 0.98, 0.70], dtype=np.float32)
                )
                f_mult = float(np.exp(rng.uniform(np.log(1.5), np.log(45.0))))
                _stamp_super_bright(cx, cy, flux_mult_sat=f_mult, col=col, faint_wing_seestar=(float(rng.random()) < 0.35))
        # 2-4 satellite small/medium stars directly on halo slope (r = 15..45 px) around primary Alcyone-like star
        n_sat_comp = int(rng.integers(2, 5))
        for _ in range(n_sat_comp):
            ang_s = float(rng.uniform(0.0, 2.0 * np.pi))
            dist_s = float(rng.uniform(15.0, 45.0))
            sx_s = int(np.clip(round(cx0 + dist_s * np.cos(ang_s)), 8, w - 9))
            sy_s = int(np.clip(round(cy0 + dist_s * np.sin(ang_s)), 8, h - 9))
            col_s = (
                np.array([0.82, 0.95, 1.22], dtype=np.float32)
                if float(rng.random()) < 0.65
                else np.array([1.26, 0.98, 0.68], dtype=np.float32)
            )
            f_sat_comp = float(np.exp(rng.uniform(np.log(450.0), np.log(9500.0))))
            _stamp_one(sx_s, sy_s, f_sat_comp, col_s)
    elif extreme_mode == "cyg52":
        n_bright = int(rng.integers(1, 3))
        for idx_c in range(n_bright):
            if idx_c == 0 and anchor_pt is not None:
                cx, cy = anchor_pt
            else:
                cx = int(rng.integers(max(44, w // 6), max(45, w - w // 6)))
                cy = int(rng.integers(max(44, h // 6), max(45, h - h // 6)))
            col = np.array([1.38, 0.95, 0.52], dtype=np.float32)
            faint_s50 = float(rng.random()) < 0.72
            f_mult = float(np.exp(rng.uniform(np.log(1.5), np.log(5.5)))) if faint_s50 else float(np.exp(rng.uniform(np.log(3.2), np.log(48.0))))
            _stamp_super_bright(cx, cy, flux_mult_sat=f_mult, col=col, faint_wing_seestar=faint_s50)

    # Trapezium: 3-6 tight crisp/bright O/B blue-white stars (4-8 px apart) ON the brightest asymmetric H-a peak
    elif extreme_mode == "trapezium":
        if anchor_pt is not None:
            cx0, cy0 = anchor_pt
        else:
            cx0 = int(rng.integers(max(32, w // 4), max(33, w - w // 4)))
            cy0 = int(rng.integers(max(32, h // 4), max(33, h - h // 4)))
        n_trap = int(rng.integers(3, 7))
        for idx_t in range(n_trap):
            ang = float(idx_t * (2.0 * np.pi / n_trap) + rng.uniform(-0.35, 0.35))
            dist = float(rng.uniform(4.0, 8.5)) if idx_t > 0 else 0.0
            tx = int(np.clip(round(cx0 + dist * np.cos(ang)), 4, w - 5))
            ty = int(np.clip(round(cy0 + dist * np.sin(ang)), 4, h - 5))
            col = np.array([0.70, 0.92, 1.34], dtype=np.float32)
            _stamp_one(tx, ty, flux_adu=float(rng.uniform(6000.0, 52000.0)), col=col)

    # Dilate explicit shoulder ring around every star core (disjoint from core_mask!)
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    dil_core = cv2.dilate((core_mask > 0.5).astype(np.uint8), k_ring).astype(np.float32)
    apron_mask = np.maximum(apron_mask, dil_core)
    apron_mask = np.clip(apron_mask * (1.0 - core_mask), 0.0, 1.0).astype(np.float32)
    star_mask = np.clip(np.maximum(core_mask, apron_mask), 0.0, 1.0).astype(np.float32)
    return stars.astype(np.float32), star_mask, apron_mask, sat_donut_mask


@dataclass(frozen=True)
class SynthSample:
    input_asinh: np.ndarray  # (6, H, W) Dual-Range: 3-ch y_asinh + 3-ch unclipped y_hdr_log
    target_asinh: np.ndarray  # (3, H, W)
    star_mask: np.ndarray  # (1, H, W)
    hard_neg_mask: np.ndarray  # (1, H, W)
    star_apron_mask: np.ndarray  # (1, H, W)
    sat_donut_mask: np.ndarray  # (1, H, W)


def generate_synthetic_sample(
    rng: np.random.Generator,
    psf_bank: np.ndarray,
    hn_bank: np.ndarray,
    *,
    patch_size: int = 384,
    domain: AsinhDomainParams | None = None,
    psf_tiers: np.ndarray | None = None,
    super_psf_bank: np.ndarray | None = None,
    force_extreme_mode: str | None = None,
    force_galaxy_hn: bool = False,
) -> SynthSample:
    """Create one physical-ADU Dual-Range 6-ch synthetic sample mapped via ``calibrate_hdr_asinh_domain``."""
    h = w = int(patch_size)
    sig_adu = float(rng.uniform(0.55, 3.20))
    shot_gain = float(rng.uniform(0.06, 0.32))

    if force_extreme_mode is not None:
        extreme_mode = str(force_extreme_mode)
    else:
        u_ext = float(rng.random())
        if u_ext < 0.16:
            extreme_mode = "pleiades"
        elif u_ext < 0.30:
            extreme_mode = "cyg52"
        elif u_ext < 0.46:
            extreme_mode = "trapezium"
        elif u_ext < 0.60:
            extreme_mode = "corner_coma"
        else:
            extreme_mode = "normal"

    pal_override = "reflection" if extreme_mode == "pleiades" else ("halpha" if extreme_mode == "cyg52" else None)
    bg_lin, hn_mask = _synthesize_background_adu(
        rng,
        h,
        w,
        hn_bank,
        force_palette=pal_override,
        force_galaxy_hn=force_galaxy_hn,
    )

    trap_anchor: tuple[int, int] | None = None
    if extreme_mode == "trapezium":
        # Multi-lobe asymmetric HDR nebula core + crisp dark dust absorption lanes (NO round star-like blob!)
        lobe1 = np.power(_fbm_surface(rng, h, w), 1.5)
        lobe2 = np.power(_fbm_surface(rng, h, w), 2.1)
        dust_lane = np.power(_fbm_surface(rng, h, w), 1.3)
        yy_n, xx_n = np.mgrid[0:h, 0:w].astype(np.float32)
        theta = float(rng.uniform(0.0, np.pi))
        rot_coord = (yy_n - 0.5 * h) * np.sin(theta) + (xx_n - 0.5 * w) * np.cos(theta)
        ridge = np.exp(-(rot_coord / max(22.0, 0.16 * h)) ** 2).astype(np.float32)
        filament = np.clip(0.55 * lobe1 + 0.45 * lobe2 * (0.4 + 0.8 * ridge), 0.0, 1.0)
        filament = filament * np.clip(1.0 - 0.65 * np.power(dust_lane, 2.0), 0.25, 1.0)
        # Keep away from outer edges so stars sit right atop peak asymmetric core
        edge_fade = np.clip(np.minimum(np.minimum(yy_n, h - 1 - yy_n), np.minimum(xx_n, w - 1 - xx_n)) / 18.0, 0.0, 1.0)
        neb_asym = np.clip(filament * (0.35 + 0.65 * edge_fade), 0.0, 1.0).astype(np.float32)

        hdr_amp = float(rng.uniform(350.0, 2200.0))
        hdr_ha = hdr_amp * np.array([1.98, 0.36, 0.42], dtype=np.float32)[None, None, :]
        hdr_o3 = (0.42 * hdr_amp) * np.array([0.28, 1.02, 1.25], dtype=np.float32)[None, None, :]
        blend_o3 = np.clip(lobe2, 0.0, 1.0)[..., None]
        bg_lin = np.clip(
            bg_lin + neb_asym[..., None] * ((1.0 - 0.45 * blend_o3) * hdr_ha + 0.45 * blend_o3 * hdr_o3),
            5.0,
            6000.0,
        ).astype(np.float32)
        hn_mask = np.maximum(hn_mask, (neb_asym > 0.24).astype(np.float32))
        ty_pk, tx_pk = np.unravel_index(np.argmax(neb_asym), neb_asym.shape)
        trap_anchor = (int(np.clip(tx_pk, 24, w - 25)), int(np.clip(ty_pk, 24, h - 25)))
    elif extreme_mode == "cyg52":
        # Thin/broad Veil-like H-a + [OIII] filamentary wisps directly underneath a super-bright K/M star
        yy_n, xx_n = np.mgrid[0:h, 0:w].astype(np.float32)
        th_f = float(rng.uniform(0.0, np.pi))
        u_rot = (yy_n - 0.5 * h) * np.sin(th_f) + (xx_n - 0.5 * w) * np.cos(th_f)
        warp_f = _fbm_surface(rng, h, w) * 34.0
        broad_veil = float(rng.random()) < 0.55
        w_str1 = float(rng.uniform(6.0, 14.0)) if broad_veil else float(rng.uniform(3.0, 7.5))
        w_str2 = float(rng.uniform(6.0, 14.0)) if broad_veil else float(rng.uniform(4.5, 9.5))
        str1 = np.exp(-(((u_rot + warp_f - 0.5 * float(rng.uniform(-40.0, 40.0))) / w_str1) ** 2)).astype(np.float32)
        str2 = np.exp(-(((u_rot - 0.8 * warp_f + float(rng.uniform(14.0, 42.0))) / w_str2) ** 2)).astype(np.float32)
        knot_mod = np.clip(0.45 + 0.75 * _fbm_surface(rng, h, w), 0.30, 1.2)
        ha_strand = (str1 * knot_mod).astype(np.float32)
        o3_strand = (str2 * knot_mod).astype(np.float32)
        amp_f = float(rng.uniform(55.0, 320.0))
        fil_rgb = (
            (amp_f * ha_strand)[..., None] * np.array([1.95, 0.34, 0.36], dtype=np.float32)[None, None, :]
            + (0.55 * amp_f * o3_strand)[..., None] * np.array([0.25, 0.92, 1.15], dtype=np.float32)[None, None, :]
        )
        bg_lin = np.clip(bg_lin + fil_rgb, 5.0, 4500.0).astype(np.float32)
        hn_mask = np.maximum(hn_mask, (ha_strand > 0.45).astype(np.float32))
        interior_mask = np.zeros_like(ha_strand, dtype=bool)
        interior_mask[44 : max(45, h - 44), 44 : max(45, w - 44)] = True
        masked_ha = np.where(interior_mask, ha_strand, -1.0)
        fy_pk, fx_pk = np.unravel_index(int(np.argmax(masked_ha)), masked_ha.shape)
        trap_anchor = (int(fx_pk), int(fy_pk))
    elif extreme_mode == "pleiades":
        # Smooth continuous blue reflection nebula passing directly underneath Alcyone's saturated core
        yy_n, xx_n = np.mgrid[0:h, 0:w].astype(np.float32)
        cx_r = int(rng.integers(max(48, w // 4), max(49, 3 * w // 4)))
        cy_r = int(rng.integers(max(48, h // 4), max(49, 3 * h // 4)))
        sig_r = float(rng.uniform(32.0, 72.0))
        refl_blob = np.exp(-((yy_n - cy_r) ** 2 + (xx_n - cx_r) ** 2) / (2.0 * sig_r * sig_r)).astype(np.float32)
        refl_blob *= np.clip(0.65 + 0.55 * _fbm_surface(rng, h, w), 0.4, 1.2)
        amp_r = float(rng.uniform(35.0, 220.0))
        bg_lin = np.clip(
            bg_lin + (amp_r * refl_blob)[..., None] * np.array([0.45, 0.85, 1.55], dtype=np.float32)[None, None, :],
            5.0,
            4500.0,
        ).astype(np.float32)
        hn_mask = np.maximum(hn_mask, (refl_blob > 0.35).astype(np.float32))
        trap_anchor = (cx_r, cy_r)

    stars_lin, star_mask, apron_mask, sat_donut_mask = _place_real_s30pro_stars_adu(
        rng,
        h,
        w,
        psf_bank,
        sig_adu=sig_adu,
        extreme_mode=extreme_mode,
        psf_tiers=psf_tiers,
        super_psf_bank=super_psf_bank,
        feature_anchor=trap_anchor,
    )

    raw_noise = rng.normal(0.0, 1.0, size=(h, w, 3)).astype(np.float32)
    corr_noise = cv2.GaussianBlur(raw_noise, (0, 0), sigmaX=0.55)
    corr_noise = 0.65 * corr_noise + 0.35 * raw_noise
    bg_rel = np.maximum(bg_lin - float(np.median(bg_lin)), 0.0)
    noise_bg = corr_noise * np.sqrt(sig_adu ** 2 + shot_gain * bg_rel)

    target_lin = np.clip(bg_lin + noise_bg, 0.0, SENSOR_CEIL_ADU).astype(np.float32)
    raw_input_lin = bg_lin + stars_lin + noise_bg
    # Simulate SPCC-V2 / GAIA-WB asymmetric per-channel saturation ceilings (R_ceil < G_ceil < B_ceil,
    # ratios 0.68..0.95) on cyg52 (100%) and part of pleiades (55%): core clips channel-inverted
    # while r = 6..16 px wings remain unsaturated with true K/M warm color R > G > B.
    if extreme_mode == "cyg52" or (extreme_mode == "pleiades" and float(rng.random()) < 0.72):
        b_ceil = float(rng.uniform(0.76, 1.0)) * SENSOR_CEIL_ADU
        r_ratio = float(rng.uniform(0.64, 0.88))
        g_ratio = float(rng.uniform(max(r_ratio + 0.02, 0.68), 0.95))
        ceil_rgb = np.array([b_ceil * r_ratio, b_ceil * g_ratio, b_ceil], dtype=np.float32)
        input_lin = np.clip(raw_input_lin, 0.0, ceil_rgb[None, None, :]).astype(np.float32)
    else:
        input_lin = np.clip(raw_input_lin, 0.0, SENSOR_CEIL_ADU).astype(np.float32)

    dom = domain or calibrate_hdr_asinh_domain(
        target_lin,
        softness=DEFAULT_ASINH_SOFTNESS,
        min_scale=200.0,
    )
    inp_dual = make_dual_range_input(input_lin, dom)
    tgt_a = linear_to_asinh_unit(target_lin, dom, clip_unit=True)
    tgt_a = np.minimum(tgt_a, inp_dual[:, :, :3])

    return SynthSample(
        input_asinh=np.moveaxis(inp_dual, -1, 0).astype(np.float32),
        target_asinh=np.moveaxis(tgt_a, -1, 0).astype(np.float32),
        star_mask=star_mask[None, ...].astype(np.float32),
        hard_neg_mask=hn_mask[None, ...].astype(np.float32),
        star_apron_mask=apron_mask[None, ...].astype(np.float32),
        sat_donut_mask=sat_donut_mask[None, ...].astype(np.float32),
    )


class StarlessSynthDataset(Dataset):
    """On-the-fly PyTorch Dataset backed by S30 Pro PSF, 129px Super-PSF, and 384px HN bank."""

    def __init__(
        self,
        bank_npz: Path,
        *,
        length: int = 1800,
        patch_size: int = 384,
        seed: int = 42,
        deterministic: bool = False,
    ) -> None:
        data = np.load(bank_npz, allow_pickle=False)
        self.psfs = np.asarray(data["psfs"], dtype=np.float32)
        self.super_psfs = np.asarray(data["super_psfs"], dtype=np.float32) if "super_psfs" in data.files else None
        self.psf_tiers = np.asarray(data["tiers"]) if "tiers" in data.files else None
        self.hns = np.asarray(data["hard_negatives"], dtype=np.float32)
        self.length = int(length)
        self.patch_size = int(patch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.deterministic = bool(deterministic)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.deterministic:
            s_seed = self.seed + idx
        else:
            s_seed = int(np.random.SeedSequence([self.seed, self.epoch, idx]).generate_state(1)[0])
        rng = np.random.default_rng(s_seed)
        sample = generate_synthetic_sample(
            rng,
            self.psfs,
            self.hns,
            patch_size=self.patch_size,
            psf_tiers=self.psf_tiers,
            super_psf_bank=self.super_psfs,
        )
        return {
            "input": torch.from_numpy(sample.input_asinh),
            "target": torch.from_numpy(sample.target_asinh),
            "star_mask": torch.from_numpy(sample.star_mask),
            "hard_neg_mask": torch.from_numpy(sample.hard_neg_mask),
            "star_apron_mask": torch.from_numpy(sample.star_apron_mask),
            "sat_donut_mask": torch.from_numpy(sample.sat_donut_mask),
        }
