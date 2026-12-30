"""Real Seestar S30 Pro PSF & Galaxy Hard-Negative Library Builder.

Strictly enforces object-level isolation:
  - TRAIN sources: M 16 (Eagle), MilkyWay (IC 4665), M 33 (galaxy), NGC 7023 (Iris), M 87 (galaxy)
  - HOLDOUT sources (NEVER touched by extraction): M 45, M 42, NGC 7293.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable

from astropy.io import fits
import cv2
import numpy as np


from starless_lab_v1.domain import ensure_adu_scale


TRAIN_MASTERS: tuple[tuple[str, str, str], ...] = (
    ("M16", "nebula", r"D:\tapcode\datasets\astro_masters\Eagle_master_v3.fits"),
    ("IC4665", "starfield", r"D:\tapcode\datasets\astro_masters\MilkyWay_master_v3.fits"),
    ("M33", "galaxy", r"D:\tapcode\datasets\astro_masters\M33_fresh.fits"),
    ("M33_deep", "galaxy", r"D:\tapcode\datasets\astro_masters\m33_987_fused_kappa_star.fits"),
    ("NGC7023", "reflection", r"D:\tapcode\datasets\astro_masters\ngc7023_821_fused_kappa_star.fits"),
    ("M87", "galaxy", r"D:\tapcode\datasets\astro_masters\M87_master_v3.fits"),
    # Cloud USAC S30 Pro linear masters (LP + IRCUT twin coverage, zero Holdout overlap)
    ("M8_deep", "nebula", r"D:\tapcode\datasets\astro_masters_cloud\M_8_442x10sec_T41degC_2026-05-22.fit"),
    ("M8_lp73", "nebula", r"D:\tapcode\datasets\astro_masters_cloud\Stacked_73_M_8_10.0s_LP_20260721-203511.fit"),
    ("M8_lp52", "nebula", r"D:\tapcode\datasets\astro_masters_cloud\Stacked_52_M_8_10.0s_LP_20260724-201402.fit"),
    ("M20", "nebula", r"D:\tapcode\datasets\astro_masters_cloud\Stacked_209_M_20_10.0s_LP_20260721-213001.fit"),
    ("M17_lp38", "nebula", r"D:\tapcode\datasets\astro_masters_cloud\Stacked_38_M_17_10.0s_LP_20260725-000010.fit"),
    ("M17_lp30", "nebula", r"D:\tapcode\datasets\astro_masters_cloud\Stacked_30_M_17_10.0s_LP_20260724-203226.fit"),
    ("M27", "nebula", r"D:\tapcode\datasets\astro_masters_cloud\M_27_57f_LP_astrostack.fit"),
    ("NGC2237", "nebula", r"D:\tapcode\datasets\astro_masters_cloud\NGC_2237_55f_LP_astrostack.fit"),
    ("NGC6888", "nebula", r"D:\tapcode\datasets\astro_masters_cloud\NGC_6888_14f_LP_astrostack.fit"),
    ("M1", "nebula", r"D:\tapcode\datasets\astro_masters_cloud\Stacked_9_M_1_10.0s_LP_20261107-233144.fit"),
    ("C6", "nebula", r"D:\tapcode\datasets\astro_masters_cloud\Stacked_25_C_6_10.0s_IRCUT_20260724-195413.fit"),
    ("IC4592", "reflection", r"D:\tapcode\datasets\astro_masters_cloud\IC_4592_60f_IRCUT_astrostack.fit"),
    ("M31", "galaxy", r"D:\tapcode\datasets\astro_masters_cloud\M_31_1548x10sec_T40degC_2026-07-23.fit"),
    ("M84", "galaxy", r"D:\tapcode\datasets\astro_masters_cloud\M_84_60f_IRCUT_astrostack.fit"),
)

HOLDOUT_OBJECT_IDS: frozenset[str] = frozenset({"M45", "M42", "NGC7293", "C34", "NGC6960", "C33"})

PSF_PATCH_SIZE = 41  # 41x41 odd stamp centered on star peak (radius 20 px)
SUPER_PSF_SIZE = 129  # 129x129 stamp for super-bright stars + Racine r^-alpha & filter haloes
HN_PATCH_SIZE = 384


@dataclass(frozen=True)
class BankManifest:
    n_psfs: int
    n_super_psfs: int
    n_psfs_by_tier: dict[str, int]
    n_psfs_by_source: dict[str, int]
    n_hard_negatives: int
    n_hard_negatives_by_source: dict[str, int]
    train_sources: tuple[str, ...]
    holdout_excluded: tuple[str, ...]


def _load_hwc(path: Path) -> np.ndarray:
    with fits.open(path, memmap=False) as hdul:
        arr = np.asarray(hdul[0].data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.moveaxis(arr, 0, -1)
    return np.ascontiguousarray(ensure_adu_scale(arr), dtype=np.float32)


def _extract_star_stamps_from_master(
    obj_id: str,
    hwc: np.ndarray,
    *,
    max_stamps: int = 180,
) -> tuple[list[np.ndarray], list[str], list[float]]:
    """Extract clean isolated S30 Pro PSF stamps (41x41x3 normalized to peak G=1)."""
    h, w, _ = hwc.shape
    half = PSF_PATCH_SIZE // 2
    fin = np.isfinite(hwc).all(axis=2)
    med = np.array([float(np.nanmedian(hwc[..., c])) for c in range(3)], dtype=np.float32)
    safe = np.where(fin[..., None], hwc, med[None, None, :]).astype(np.float32)

    lum = 0.2126 * safe[..., 0] + 0.7152 * safe[..., 1] + 0.0722 * safe[..., 2]
    sm = cv2.resize(lum, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
    bg_l = cv2.resize(cv2.medianBlur(sm, 5), (w, h), interpolation=cv2.INTER_LINEAR)
    hp_raw = lum - bg_l
    hp = cv2.GaussianBlur(hp_raw, (0, 0), sigmaX=1.2)
    sky_sub = hp[::2, ::2]
    sky_sub = sky_sub[sky_sub <= np.percentile(sky_sub, 70.0)]
    sig_psf = max(1.4826 * float(np.median(np.abs(sky_sub - np.median(sky_sub)))), 1e-3)
    raw_sub = hp_raw[::2, ::2]
    raw_sub = raw_sub[np.abs(raw_sub) <= np.percentile(np.abs(raw_sub), 70.0)]
    pix_sig = max(1.4826 * float(np.median(np.abs(raw_sub - np.median(raw_sub)))), sig_psf)

    det = (hp > 25.0 * sig_psf).astype(np.uint8)
    n_l, _, st, cen = cv2.connectedComponentsWithStats(det, 8)
    sat_limit = 56000.0 if float(np.max(safe)) > 20000.0 else float("inf")

    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    rr = np.hypot(yy, xx)
    sky_ann = (rr >= 14.0) & (rr <= 19.0)
    neighbor_ann = (rr >= 6.0) & (rr <= 16.0)
    noise_check_ann = (rr >= 10.0) & (rr <= 16.0)

    candidates: list[tuple[float, str, np.ndarray]] = []
    for i in range(1, n_l):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 5 or area > 350:
            continue
        cx, cy = int(round(cen[i, 0])), int(round(cen[i, 1]))
        if cx < half + 4 or cy < half + 4 or cx >= w - half - 4 or cy >= h - half - 4:
            continue
        if not fin[cy - half : cy + half + 1, cx - half : cx + half + 1].all():
            continue
        patch = safe[cy - half : cy + half + 1, cx - half : cx + half + 1, :]
        if float(np.max(patch)) >= sat_limit:
            continue

        bg_c = np.median(patch[sky_ann], axis=0).astype(np.float32)
        sub = patch - bg_c[None, None, :]
        g_pk = float(np.max(sub[half - 2 : half + 3, half - 2 : half + 3, 1]))
        # Strict pixel-SNR gate (>= 70x pixel noise) so outer wings never amplify into confetti
        if g_pk < 70.0 * pix_sig:
            continue

        # Ensure RGB channels are genuinely coherent star light (reject single-channel hot clusters)
        r_pk = float(np.max(sub[half - 2 : half + 3, half - 2 : half + 3, 0]))
        b_pk = float(np.max(sub[half - 2 : half + 3, half - 2 : half + 3, 2]))
        if min(r_pk, b_pk) < 0.25 * g_pk:
            continue

        sub_pos = np.maximum(sub, 0.0)
        sub_l = 0.2126 * sub_pos[..., 0] + 0.7152 * sub_pos[..., 1] + 0.0722 * sub_pos[..., 2]
        pk_l = float(np.max(sub_l[half - 2 : half + 3, half - 2 : half + 3]))
        if float(np.max(sub_l[neighbor_ann])) > 0.12 * pk_l:
            continue

        # Outer-annulus cleanliness check (reject stamps with lumpy noise/confetti speckles in wings)
        ann_noise = float(np.std(sub[noise_check_ann]))
        if ann_noise > 0.015 * g_pk:
            continue

        # Ellipticity & FWHM check on inner core (r <= 4):
        # Allow mild radial corner coma/ellipticity (disc/tr <= 0.40 -> a/b up to ~1.5)
        # on outer corners (radial_frac >= 0.45) so v2 learns to remove corner coma stars.
        core_m = rr <= 4.0
        w_m = sub_l * core_m
        s_w = float(np.sum(w_m))
        if s_w <= 0:
            continue
        m_xx = float(np.sum(w_m * (xx ** 2)) / s_w)
        m_yy = float(np.sum(w_m * (yy ** 2)) / s_w)
        m_xy = float(np.sum(w_m * (xx * yy)) / s_w)
        tr = max(m_xx + m_yy, 1e-6)
        disc = max(0.0, (m_xx - m_yy) ** 2 + 4.0 * m_xy * m_xy)
        ellip = float(np.sqrt(disc) / tr)
        r_img = float(np.hypot(cx - 0.5 * w, cy - 0.5 * h))
        r_max = max(float(np.hypot(0.5 * w, 0.5 * h)), 1.0)
        is_corner_star = (r_img / r_max) >= 0.45 and ellip >= 0.12
        if ellip > (0.40 if is_corner_star else 0.30):
            continue
        # Reject single-pixel hot artifacts (r_second_moment must be >= 0.7 px -> FWHM >= 1.6 px)
        if np.sqrt(0.5 * tr) < 0.75:
            continue

        # Smooth radial SNR soft-threshold beyond r=5 px: keeps genuine smooth PSF wing/halo
        # while clamping any residual pixel sky-noise speckles strictly to 0.
        stamp = (sub_pos / max(g_pk, 1e-6)).astype(np.float32)
        bg_err = max(ann_noise / max(g_pk, 1e-6), 1e-4)
        radial_keep = np.ones_like(rr, dtype=np.float32)
        for r_bin in range(4, half + 1):
            ring = (rr >= r_bin - 0.5) & (rr < r_bin + 0.5)
            if ring.any():
                med_ring = float(np.median(stamp[ring]))
                snr_ring = (med_ring - 1.8 * bg_err) / max(2.5 * bg_err, 1e-5)
                radial_keep[ring] = float(np.clip(snr_ring, 0.0, 1.0))
        radial_keep = cv2.GaussianBlur(radial_keep, (0, 0), sigmaX=1.0)
        radial_keep = np.where(rr <= 4.0, 1.0, radial_keep)
        taper = np.clip((18.0 - rr) / 4.0, 0.0, 1.0).astype(np.float32)
        stamp = np.clip(stamp * (radial_keep * taper)[..., None], 0.0, 1.5).astype(np.float32)

        if obj_id in ("M33", "M33_deep", "M87", "M31", "M84") and g_pk < 150.0 * pix_sig:
            continue

        if is_corner_star:
            tier = "corner"
        else:
            tier = "bright" if g_pk >= 400.0 * pix_sig else ("medium" if g_pk >= 140.0 * pix_sig else "faint")
        candidates.append((g_pk, tier, stamp))

    # Spread across tiers evenly up to max_stamps
    candidates.sort(key=lambda t: t[0], reverse=True)
    by_tier: dict[str, list[tuple[float, np.ndarray]]] = {"bright": [], "medium": [], "faint": [], "corner": []}
    for pk, tier, st_arr in candidates:
        by_tier[tier].append((pk, st_arr))

    selected: list[np.ndarray] = []
    tiers_out: list[str] = []
    peaks_out: list[float] = []
    per_tier_cap = max(1, max_stamps // 4)
    for tier in ("bright", "medium", "faint", "corner"):
        pool = by_tier[tier]
        if not pool:
            continue
        idxs = np.linspace(0, len(pool) - 1, min(len(pool), per_tier_cap), dtype=int)
        for idx in idxs:
            pk, arr_s = pool[int(idx)]
            selected.append(arr_s)
            tiers_out.append(tier)
            peaks_out.append(float(pk))
    return selected, tiers_out, peaks_out


def _extract_galaxy_hard_negatives(
    obj_id: str,
    role: str,
    hwc: np.ndarray,
    *,
    max_patches: int = 16,
) -> list[np.ndarray]:
    """Extract star-cleaned extended nebula/galaxy core patches (256x256x3 relative above sky).

    Targets extended features (> 10 px scale: galaxy nuclei, spiral HII knots,
    reflection dust knots, pillar heads) where NAFNet MUST retain 100% signal.
    """
    if role not in ("galaxy", "reflection", "nebula"):
        return []
    h, w, _ = hwc.shape
    fin = np.isfinite(hwc).all(axis=2)
    sky = np.array([float(np.nanpercentile(hwc[..., c], 15.0)) for c in range(3)], dtype=np.float32)
    safe = np.where(fin[..., None], hwc, sky[None, None, :]).astype(np.float32)
    rel = np.maximum(safe - sky[None, None, :], 0.0).astype(np.float32)

    # Suppress sharp pinpoint & bright field stars while preserving extended smooth galaxy/nebula cores.
    lum = 0.2126 * rel[..., 0] + 0.7152 * rel[..., 1] + 0.0722 * rel[..., 2]
    med15 = cv2.medianBlur(cv2.resize(lum, (w // 4, h // 4), interpolation=cv2.INTER_AREA), 3)
    med15_full = cv2.resize(med15, (w, h), interpolation=cv2.INTER_LINEAR)
    hp = lum - med15_full
    sig = max(1.4826 * float(np.median(np.abs(hp[::4, ::4]))), 1e-3)
    star_spikes = cv2.dilate((hp > 6.5 * sig).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    clean_rel = rel.copy()
    for c in range(3):
        sm_c = cv2.medianBlur(cv2.resize(rel[..., c], (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA), 5)
        bg_c = cv2.resize(sm_c, (w, h), interpolation=cv2.INTER_LINEAR)
        clean_rel[..., c] = np.where(star_spikes, np.minimum(rel[..., c], bg_c), rel[..., c])

    # Score candidate 384x384 windows around extended surface brightness structure
    ps = HN_PATCH_SIZE
    stride = 112
    scored: list[tuple[float, int, int]] = []
    clean_lum = 0.2126 * clean_rel[..., 0] + 0.7152 * clean_rel[..., 1] + 0.0722 * clean_rel[..., 2]
    dx_clean = clean_lum[:, 1:] - clean_lum[:, :-1]
    sig_clean = max(1.4826 * float(np.median(np.abs(dx_clean[::2, ::2]))) / 1.4142135, 1e-3)
    smooth_l = cv2.GaussianBlur(clean_lum, (0, 0), sigmaX=5.0)
    for y0 in range(32, h - ps - 32, stride):
        for x0 in range(32, w - ps - 32, stride):
            if not fin[y0 : y0 + ps, x0 : x0 + ps].all():
                continue
            win = smooth_l[y0 : y0 + ps, x0 : x0 + ps]
            score = float(np.percentile(win, 98.5) - np.percentile(win, 20.0))
            if score > max(4.5 * sig, 6.0 * sig_clean):
                scored.append((score, y0, x0))
    scored.sort(reverse=True)

    from scipy.ndimage import median_filter

    patches: list[np.ndarray] = []
    used_centers: list[tuple[int, int]] = []
    for _, y0, x0 in scored:
        if any(abs(y0 - uy) < 96 and abs(x0 - ux) < 96 for uy, ux in used_centers):
            continue
        p = clean_rel[y0 : y0 + ps, x0 : x0 + ps, :]
        p_norm = float(np.percentile(p, 99.5))
        if p_norm <= 1e-3:
            continue
        norm_p = (p / p_norm).astype(np.float32)
        p_lum = (0.2126 * norm_p[..., 0] + 0.7152 * norm_p[..., 1] + 0.0722 * norm_p[..., 2]).astype(np.float32)
        # Strict anti-star-leak gate: reject any HN patch containing residual sharp star spikes (FWHM < 4 px)
        med9 = median_filter(p_lum, size=9)
        hp_res = np.maximum(p_lum - med9, 0.0)
        dog = cv2.GaussianBlur(p_lum, (0, 0), 1.0) - cv2.GaussianBlur(p_lum, (0, 0), 3.0)
        if float(np.percentile(hp_res, 99.95)) > 0.22 or int(np.sum((dog > 0.22) & (hp_res > 0.18))) >= 2:
            continue
        # Reject featureless noisy background glow or pure linear sky-gradient ramps
        p_dx = p_lum[:, 1:] - p_lum[:, :-1]
        p_sig = max(1.4826 * float(np.median(np.abs(p_dx))) / 1.4142135, 1e-4)
        p_sm = cv2.GaussianBlur(p_lum, (0, 0), sigmaX=5.0)
        if (float(np.percentile(p_sm, 98.5)) - float(np.percentile(p_sm, 25.0))) < 5.0 * p_sig:
            continue
        sm_grid = cv2.resize(p_sm, (16, 16), interpolation=cv2.INTER_AREA).ravel()
        gy, gx = np.mgrid[0:16, 0:16].astype(np.float32)
        design = np.stack([np.ones(256, dtype=np.float32), gx.ravel(), gy.ravel()], axis=1)
        coef, _, _, _ = np.linalg.lstsq(design, sm_grid, rcond=None)
        detrend = sm_grid - design @ coef
        if (float(np.percentile(detrend, 98.0)) - float(np.percentile(detrend, 20.0))) < 5.0 * p_sig:
            continue
        patches.append(norm_p)
        used_centers.append((y0, x0))
        if len(patches) >= max_patches:
            break
    return patches


def _extract_super_bright_stamps(
    hwc: np.ndarray,
    *,
    max_stamps: int = 10,
) -> list[np.ndarray]:
    """Extract 129x129 real Seestar S30 Pro super-bright PSF stamps (Racine wings + filter halo)."""
    h, w, _ = hwc.shape
    half = SUPER_PSF_SIZE // 2
    fin = np.isfinite(hwc).all(axis=2)
    med = np.array([float(np.nanmedian(hwc[..., c])) for c in range(3)], dtype=np.float32)
    safe = np.where(fin[..., None], hwc, med[None, None, :]).astype(np.float32)
    lum = 0.2126 * safe[..., 0] + 0.7152 * safe[..., 1] + 0.0722 * safe[..., 2]
    sm = cv2.resize(lum, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
    bg_l = cv2.resize(cv2.medianBlur(sm, 5), (w, h), interpolation=cv2.INTER_LINEAR)
    hp = lum - bg_l
    sub_hp = hp[::4, ::4]
    sig = max(1.4826 * float(np.median(np.abs(sub_hp - np.median(sub_hp)))), 1.0)
    det = (hp > max(4000.0, 220.0 * sig)).astype(np.uint8)
    n_l, _, st, cen = cv2.connectedComponentsWithStats(det, 8)
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    rr = np.hypot(yy, xx)
    sky_ann = (rr >= 50.0) & (rr <= 62.0)

    cands: list[tuple[float, np.ndarray]] = []
    for i in range(1, n_l):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 20 or area > 2400:
            continue
        cx, cy = int(round(cen[i, 0])), int(round(cen[i, 1]))
        if cx < half + 4 or cy < half + 4 or cx >= w - half - 4 or cy >= h - half - 4:
            continue
        if not fin[cy - half : cy + half + 1, cx - half : cx + half + 1].all():
            continue
        patch = safe[cy - half : cy + half + 1, cx - half : cx + half + 1, :]
        bg_c = np.percentile(patch[sky_ann], 25.0, axis=0).astype(np.float32)
        sub = np.maximum(patch - bg_c[None, None, :], 0.0)
        g_pk = float(np.max(sub[half - 4 : half + 5, half - 4 : half + 5, 1]))
        if g_pk < 15000.0:
            continue
        stamp = (sub / max(g_pk, 1e-3)).astype(np.float32)
        # Smooth radial wing clamp cleanly at far annulus + outer edge taper
        wing_err = float(np.std(stamp[(rr >= 50.0) & (rr <= 60.0)]))
        r_keep = np.ones_like(rr, dtype=np.float32)
        for rb in range(12, half + 1):
            ring = (rr >= rb - 0.5) & (rr < rb + 0.5)
            if ring.any():
                med_r = float(np.median(stamp[ring]))
                r_keep[ring] = float(np.clip((med_r - 1.6 * wing_err) / max(2.5 * wing_err, 1e-4), 0.0, 1.0))
        r_keep = cv2.GaussianBlur(r_keep, (0, 0), sigmaX=1.5)
        r_keep = np.where(rr <= 12.0, 1.0, r_keep)
        taper = np.clip((62.0 - rr) / 8.0, 0.0, 1.0).astype(np.float32)
        stamp = np.clip(stamp * (r_keep * taper)[..., None], 0.0, 1.25).astype(np.float32)
        cands.append((g_pk, stamp))

    cands.sort(key=lambda t: t[0], reverse=True)
    return [s for _, s in cands[:max_stamps]]


def build_psf_and_hard_negative_bank(
    output_dir: Path,
    *,
    sources: Iterable[tuple[str, str, str]] = TRAIN_MASTERS,
) -> tuple[Path, BankManifest]:
    """Build and cache S30 Pro PSF stamps, 129x129 super-bright wings, and 384x384 hard negatives."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "s30pro_psf_and_hn_bank.npz"
    manifest_path = output_dir / "s30pro_bank_manifest.json"

    all_psfs: list[np.ndarray] = []
    all_super_psfs: list[np.ndarray] = []
    all_tiers: list[str] = []
    psf_by_src: dict[str, int] = {}
    hn_patches: list[np.ndarray] = []
    hn_by_src: dict[str, int] = {}
    used_sources: list[str] = []

    super_sources = {"IC4592", "M8_deep", "M8_lp73", "M20", "NGC2237", "M17_lp38", "M16", "NGC7023"}

    for obj_id, role, raw_path in sources:
        if obj_id.upper() in HOLDOUT_OBJECT_IDS or any(h in obj_id.upper() for h in HOLDOUT_OBJECT_IDS):
            raise ValueError(f"Holdout leakage blocked: {obj_id} cannot enter PSF/HN bank")
        p = Path(raw_path)
        if not p.is_file():
            continue
        used_sources.append(f"{obj_id}:{p.name}")
        hwc = _load_hwc(p)
        stamps, tiers, _ = _extract_star_stamps_from_master(obj_id, hwc, max_stamps=120)
        all_psfs.extend(stamps)
        all_tiers.extend(tiers)
        psf_by_src[obj_id] = len(stamps)

        if obj_id in super_sources:
            all_super_psfs.extend(_extract_super_bright_stamps(hwc, max_stamps=8))

        hns = _extract_galaxy_hard_negatives(obj_id, role, hwc, max_patches=10)
        hn_patches.extend(hns)
        hn_by_src[obj_id] = len(hns)

    if not all_psfs:
        raise RuntimeError("No PSF stamps extracted from any configured TRAIN source")

    tier_counts = {t: all_tiers.count(t) for t in ("bright", "medium", "faint", "corner")}
    psf_arr = np.stack(all_psfs, axis=0).astype(np.float32)
    super_arr = (
        np.stack(all_super_psfs, axis=0).astype(np.float32)
        if all_super_psfs
        else np.zeros((0, SUPER_PSF_SIZE, SUPER_PSF_SIZE, 3), dtype=np.float32)
    )
    hn_arr = (
        np.stack(hn_patches, axis=0).astype(np.float32)
        if hn_patches
        else np.zeros((0, HN_PATCH_SIZE, HN_PATCH_SIZE, 3), dtype=np.float32)
    )
    np.savez_compressed(
        npz_path,
        psfs=psf_arr,
        super_psfs=super_arr,
        tiers=np.asarray(all_tiers),
        hard_negatives=hn_arr,
    )
    manifest = BankManifest(
        n_psfs=int(psf_arr.shape[0]),
        n_super_psfs=int(super_arr.shape[0]),
        n_psfs_by_tier=tier_counts,
        n_psfs_by_source=psf_by_src,
        n_hard_negatives=int(hn_arr.shape[0]),
        n_hard_negatives_by_source=hn_by_src,
        train_sources=tuple(used_sources),
        holdout_excluded=tuple(sorted(HOLDOUT_OBJECT_IDS)),
    )
    manifest_path.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")
    return npz_path, manifest
