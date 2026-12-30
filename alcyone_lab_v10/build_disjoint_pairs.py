"""Isolated linear disjoint-pair builder (A ∩ B == ∅) for Alcyone v10.

This module uses existing production AstroStack stacking & linear pre-denoise
calibration components WITHOUT modifying ``AstroStack/src/astrostack/``.

Key guarantees:
  1. Disjointness: every frame path/basename in A is verified strictly disjoint
     from B before stacking begins.
  2. Correlation preservation: noisy input A is NEVER resampled after stacking;
     high-SNR target B is star-aligned ONCE onto A's exact coordinate grid via
     ``astrostack.registration.star_alignment`` + LANCZOS4 warp, then finite-bounds
     intersected cleanly.
  3. Linear photometry integrity: both A and B stop BEFORE any denoiser or
     non-linear stretch (``Flat2D + BE(tiled) + background_neutralization(clip_negative=False)``).
  4. Comet 10P real-noise bank: detects & masks out the comet head ROI before
     slicing clean sky/starfield patches for 1.2s-4s faint dust injection.

Default heavy cache/output root sits on ``D:/tmp/alcyone_lab_v10`` per project
disk policy (never fills C:).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Sequence

import cv2
import numpy as np
from astropy.io import fits
from scipy import ndimage

# Ensure AstroStack src and alcyone_lab_v10 parent are importable when invoked standalone
_LAB_PARENT = Path(__file__).resolve().parent.parent
if str(_LAB_PARENT) not in sys.path:
    sys.path.insert(0, str(_LAB_PARENT))
_REPO_SRC = Path("D:/tapcode/AstroStack/src")
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from alcyone_lab_v10.dataset_config import (  # noqa: E402
    PairSpec,
    SplitManifest,
    create_split_manifest,
    load_manifest,
    save_manifest,
)

DEFAULT_OUT_DIR = Path("D:/tmp/alcyone_lab_v10")
DEFAULT_MANIFEST_PATH = Path("D:/tapcode/alcyone_lab_v10/manifest_v10.json")

logger = logging.getLogger("alcyone_lab_v10")


@dataclass(frozen=True)
class BuiltPairRecord:
    pair_id: str
    object_id: str
    split: str
    filter_band: str
    n_a: int
    n_b: int
    shape_hw: tuple[int, int]
    reg_rmse_px: float
    reg_inliers: int
    scale_lock_rgb: tuple[float, float, float]
    n_scale_stars: int
    a_hp_sigma: float
    b_hp_sigma: float
    noise_reduction_x: float
    pair_npz: str
    pipeline_v: int = 2


def _robust_sigma(arr: np.ndarray) -> float:
    x = np.asarray(arr, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    med = float(np.median(x))
    return float(1.4826 * np.median(np.abs(x - med)))


def hp_noise_sigma(hwc: np.ndarray) -> float:
    """High-pass 5x5 median residual sky sigma on green/luminance proxy."""
    lum = (
        0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]
        if hwc.ndim == 3
        else hwc
    ).astype(np.float32)
    valid = np.isfinite(lum)
    if not valid.any():
        return 0.0
    fill = np.where(valid, lum, float(np.median(lum[valid])))
    res = fill - ndimage.median_filter(fill, size=5)
    # Use lower 60% intensity band to avoid stars biasing sky sigma
    p60 = float(np.percentile(lum[valid], 60.0))
    sky_mask = valid & (lum <= p60)
    return _robust_sigma(res[sky_mask]) if sky_mask.any() else _robust_sigma(res[valid])


def stack_and_linear_calibrate(
    frame_paths: Sequence[Path],
    out_fits: Path,
    *,
    device: str = "auto",
    workers: int = 4,
    mode: str = "balanced",
) -> tuple[np.ndarray, fits.Header]:
    """Run AstroStack linear stack + Flat2D + BE(tiled) + pedestal neutralization.

    Stops strictly BEFORE any denoiser or non-linear stretch so Gaussian negative
    tails (``clip_negative=False``) and spatial stack noise statistics are exact.
    """
    from astrostack.ai.agent import recommend_config
    from astrostack.integration.services import (
        _apply_preflat_2d,
        coverage_border_from_history,
        open_fits,
    )
    from astrostack.pilot.plan import route_user_choices
    from astrostack.pilot.run import analyze as pilot_analyze, run as pilot_run
    from astrostack.postprocess import process_background_and_noise
    from astrostack.stretch import background_neutralization

    out_fits = Path(out_fits)
    out_fits.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="alcyone_v10_cal_"))
    try:
        raw_stack = tmp_dir / "raw_stack.fits"
        paths_list = [Path(p) for p in frame_paths]
        analysis = pilot_analyze(paths_list)
        rec = recommend_config(analysis)
        choices = {"device": device} if device else {}
        pinned_keys = {"device"} if (device and device != "auto") else set()
        recommendation, plan_pins = route_user_choices(
            rec, choices, pinned_keys, mode=None,
        )
        _ = pilot_run(
            paths_list,
            raw_stack,
            analysis=analysis,
            recommendation=recommendation,
            pinned=plan_pins,
            services=None,
            overwrite=True,
            resume=False,
            on_self_check="record",
        )
        stack_path = raw_stack
        with open_fits(stack_path, memmap=False) as hd:
            arr = np.asarray(hd[0].data, dtype=np.float32)
            hdr = hd[0].header.copy()

        # Exact Step 0 of services._run_auto_finish_inner: 100% coverage crop
        border = coverage_border_from_history(hdr, arr.shape[-2:])
        be_input = stack_path
        if border and any(border):
            l_px, r_px, t_px, b_px = border
            if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
                cropped = arr[:, t_px:arr.shape[1] - b_px or None, l_px:arr.shape[2] - r_px or None]
            else:
                cropped = arr[t_px:arr.shape[0] - b_px or None, l_px:arr.shape[1] - r_px or None]
            crop_fits = tmp_dir / "crop.fits"
            fits.PrimaryHDU(np.asarray(cropped, dtype=np.float32), header=hdr).writeto(
                crop_fits, overwrite=True
            )
            be_input = crop_fits

        # Exact Step 1 & 2 of services._run_auto_finish_inner: Flat2D -> BE(tiled, denoise=False)
        be_input, preflat_applied = _apply_preflat_2d(tmp_dir, be_input, logger)
        be_fits = tmp_dir / "be.fits"
        process_background_and_noise(
            be_input,
            be_fits,
            tile_mb=256,
            denoise=False,
            background_model="tiled",
            background_tile=64,
        )
        with open_fits(be_fits, memmap=False) as hd:
            be_data = np.asarray(hd[0].data, dtype=np.float32)
            hdr = hd[0].header.copy()

        hwc = (
            np.moveaxis(be_data, 0, -1)
            if (be_data.ndim == 3 and be_data.shape[0] == 3 and be_data.shape[-1] != 3)
            else be_data
        )
        # Neutralize linear pedestal cleanly preserving negative Gaussian tail
        hwc_neut, _ = background_neutralization(
            np.where(np.isfinite(hwc), hwc, np.nan),
            clip_negative=False,
        )
        hwc_neut = np.asarray(hwc_neut, dtype=np.float32)
        hdr["LINCAL"] = ("Flat2D+BE_tiled+Neut", "Alcyone v10 pre-denoise linear stage")
        hdr["PREFLAT"] = bool(preflat_applied)
        # Save channels-first FITS atomically for compatibility with AstroStack
        tmp_out = out_fits.with_suffix(".fits.tmp")
        cf = np.moveaxis(hwc_neut, -1, 0)
        fits.PrimaryHDU(np.asarray(cf, dtype=np.float32), header=hdr).writeto(
            tmp_out, overwrite=True
        )
        os.replace(tmp_out, out_fits)
        return hwc_neut, hdr
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _fit_and_apply_star_scale_lock(
    a_out: np.ndarray,
    b_out: np.ndarray,
    *,
    sat_adu: float = 45000.0,
) -> tuple[np.ndarray, tuple[float, float, float], int]:
    """Match photometric linear scale of aligned target *b_out* onto *a_out*.

    Uses wide seeing-invariant aperture (r_ap=7.0 px, annulus 10..15 px) over
    matched unsaturated stars, clamps gain within [0.50, 2.00], then locks
    sky-quantile zero-points (<=45th pct) per channel cleanly.
    """
    from astrostack.registration.star_alignment import detect_stars

    h, w = b_out.shape[:2]
    b_lum = (0.2126 * b_out[..., 0] + 0.7152 * b_out[..., 1] + 0.0722 * b_out[..., 2]).astype(
        np.float32
    )
    stars = detect_stars(np.where(np.isfinite(b_lum), b_lum, 0.0), max_stars=150)

    margin = 16
    r_ap2 = 7.0 ** 2
    r_in2 = 10.0 ** 2
    r_out2 = 15.0 ** 2

    sky_sigs = [_robust_sigma(a_out[..., c]) for c in range(3)]
    ratios_c: list[list[float]] = [[], [], []]
    n_used = 0

    for st in stars:
        cx = int(round(st.x))
        cy = int(round(st.y))
        if cx < margin or cx >= w - margin or cy < margin or cy >= h - margin:
            continue
        pa = a_out[cy - margin : cy + margin + 1, cx - margin : cx + margin + 1]
        pb = b_out[cy - margin : cy + margin + 1, cx - margin : cx + margin + 1]
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            continue
        if float(pa.max()) >= sat_adu or float(pb.max()) >= sat_adu:
            continue
        yy, xx = np.ogrid[-margin : margin + 1, -margin : margin + 1]
        d2 = (xx - (st.x - cx)) ** 2 + (yy - (st.y - cy)) ** 2
        ap_mask = d2 <= r_ap2
        ann_mask = (d2 >= r_in2) & (d2 <= r_out2)
        n_ap = int(ap_mask.sum())
        if n_ap == 0 or not ann_mask.any():
            continue

        star_ok = False
        for c in range(3):
            bg_a = float(np.median(pa[..., c][ann_mask]))
            bg_b = float(np.median(pb[..., c][ann_mask]))
            flux_a = float(np.sum(pa[..., c][ap_mask] - bg_a))
            flux_b = float(np.sum(pb[..., c][ap_mask] - bg_b))
            min_flux = max(1.0, 20.0 * max(sky_sigs[c], 0.5) * np.sqrt(n_ap))
            if flux_a > min_flux and flux_b > min_flux:
                ratios_c[c].append(flux_a / flux_b)
                star_ok = True
        if star_ok:
            n_used += 1

    all_ratios = ratios_c[0] + ratios_c[1] + ratios_c[2]
    g_global = float(np.median(all_ratios)) if len(all_ratios) >= 4 else 1.0
    g_global = float(np.clip(g_global, 0.50, 2.00))

    gains: list[float] = []
    b_scaled = b_out.copy()
    for c in range(3):
        gc = float(np.median(ratios_c[c])) if len(ratios_c[c]) >= 5 else g_global
        gc = float(np.clip(gc, 0.50, 2.00))
        if gc < 0.85 or gc > 1.25:
            logger.info("Scale Lock ch%d factor %.4f applied (transparency/addscale match)", c, gc)
        gains.append(round(gc, 5))

        fin = np.isfinite(a_out[..., c]) & np.isfinite(b_scaled[..., c])
        if fin.any():
            a_c = a_out[..., c][fin]
            b_c = b_scaled[..., c][fin]
            # Use lower 45% quantile so extended nebula/galaxy halos do not offset sky lock
            lo_a = a_c <= np.percentile(a_c, 45.0)
            lo_b = b_c <= np.percentile(b_c, 45.0)
            med_a = float(np.median(a_c[lo_a])) if lo_a.any() else float(np.median(a_c))
            med_b = float(np.median(b_c[lo_b])) if lo_b.any() else float(np.median(b_c))
            b_scaled[..., c] = (b_scaled[..., c] - med_b) * gc + med_a

    return b_scaled, (gains[0], gains[1], gains[2]), n_used


def align_target_b_onto_a(
    a_hwc: np.ndarray,
    b_hwc: np.ndarray,
    *,
    max_rmse_px: float = 0.65,
) -> tuple[np.ndarray, np.ndarray, float, int, tuple[float, float, float], int]:
    """Align high-SNR target *b_hwc* onto *a_hwc*'s grid without resampling *a_hwc*.

    Applies both sub-pixel geometry lock and photometric star-flux scale lock.
    Returns ``(a_cropped, b_aligned_cropped, rmse_px, n_inliers, scale_rgb, n_scale_stars)``.
    Raises ``RuntimeError`` if star triangle matching fails or residual exceeds
    ``max_rmse_px``.
    """
    from astrostack.registration.star_alignment import (
        build_triangle_patterns,
        compute_affine_transform,
        detect_stars,
        match_triangles,
    )

    def to_lum(img: np.ndarray) -> np.ndarray:
        l = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
        fin = np.isfinite(l)
        if not fin.all():
            med = float(np.median(l[fin])) if fin.any() else 0.0
            l = np.where(fin, l, med)
        return np.asarray(l, dtype=np.float32)

    a_lum = to_lum(a_hwc)
    b_lum = to_lum(b_hwc)
    stars_a = detect_stars(a_lum, max_stars=200)
    stars_b = detect_stars(b_lum, max_stars=200)
    if len(stars_a) < 4 or len(stars_b) < 4:
        raise RuntimeError(
            f"Too few stars for alignment: |A|={len(stars_a)}, |B|={len(stars_b)}"
        )

    tri_a = build_triangle_patterns(stars_a, max_triangles=240)
    tri_b = build_triangle_patterns(stars_b, max_triangles=240)
    matches = match_triangles(tri_a, tri_b, ratio_tolerance=0.04, angle_tolerance=0.06)
    matrix, conf = compute_affine_transform(
        stars_a, stars_b, matches, min_inliers=4, ransac_threshold=2.5
    )
    if matrix is None:
        raise RuntimeError(
            f"Star alignment failed: matches={len(matches)}, confidence={conf:.3f}"
        )

    # Fine mutual-nearest star polish on full detected star sets (sub-pixel lock)
    pts_a = np.array([[s.x, s.y] for s in stars_a], dtype=np.float64)
    pts_b = np.array([[s.x, s.y] for s in stars_b], dtype=np.float64)
    lin = matrix[:2, :2]
    trans = matrix[:2, 2]
    proj_b = pts_b @ lin.T + trans
    dists = np.linalg.norm(proj_b[:, None, :] - pts_a[None, :, :], axis=-1)
    nn_a = np.argmin(dists, axis=1)
    nn_d = dists[np.arange(len(pts_b)), nn_a]
    inlier = nn_d < 3.5
    n_inliers = int(inlier.sum())
    if n_inliers < 4:
        raise RuntimeError(f"Insufficient aligned star pairs after refinement: {n_inliers}")

    # Refit similarity/affine via least squares on tight mutual inliers
    src_in = pts_b[inlier]
    dst_in = pts_a[nn_a[inlier]]
    m_fine, _ = cv2.estimateAffinePartial2D(
        src_in, dst_in, method=cv2.LMEDS
    )
    if m_fine is None:
        m_fine = matrix[:2, :]
    err = np.linalg.norm((src_in @ m_fine[:, :2].T + m_fine[:, 2]) - dst_in, axis=1)
    rmse_px = float(np.sqrt(np.mean(err * err)))
    if rmse_px > max_rmse_px:
        raise RuntimeError(
            f"Alignment RMSE {rmse_px:.3f} px exceeds guard {max_rmse_px:.3f} px"
        )

    h, w = a_hwc.shape[:2]
    # Warp each channel of B cleanly with NaN border sentinel (A stays untouched!)
    b_warped = np.empty((h, w, 3), dtype=np.float32)
    b_safe = np.where(np.isfinite(b_hwc), b_hwc, 0.0).astype(np.float32)
    valid_b = np.isfinite(b_hwc).all(axis=-1).astype(np.float32)
    valid_w = cv2.warpAffine(
        valid_b,
        m_fine,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    for c in range(3):
        ch = cv2.warpAffine(
            b_safe[..., c],
            m_fine,
            (w, h),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        b_warped[..., c] = np.where(valid_w > 0.999, ch, np.nan)

    # Carve exact inscribed finite rectangle (0 NaN pixels anywhere)
    joint_valid = np.isfinite(a_hwc).all(axis=-1) & np.isfinite(b_warped).all(axis=-1)
    y0, y1 = 0, h
    x0, x1 = 0, w
    while y1 - y0 > 64 and x1 - x0 > 64:
        sub = joint_valid[y0:y1, x0:x1]
        if sub.all():
            break
        inv_top = int((~sub[0]).sum())
        inv_bot = int((~sub[-1]).sum())
        inv_left = int((~sub[:, 0]).sum())
        inv_right = int((~sub[:, -1]).sum())
        worst = max(inv_top, inv_bot, inv_left, inv_right)
        if worst == 0:
            # Interior isolated hole (rare 1px NaN): trim row with max NaN
            row_bad = (~sub).sum(axis=1)
            col_bad = (~sub).sum(axis=0)
            if int(row_bad.max()) >= int(col_bad.max()):
                r_idx = int(np.argmax(row_bad))
                if r_idx < (y1 - y0) // 2:
                    y0 += r_idx + 1
                else:
                    y1 = y0 + r_idx
            else:
                c_idx = int(np.argmax(col_bad))
                if c_idx < (x1 - x0) // 2:
                    x0 += c_idx + 1
                else:
                    x1 = x0 + c_idx
        elif inv_top == worst:
            y0 += 1
        elif inv_bot == worst:
            y1 -= 1
        elif inv_left == worst:
            x0 += 1
        else:
            x1 -= 1

    a_out = np.ascontiguousarray(a_hwc[y0:y1, x0:x1], dtype=np.float32)
    b_out = np.ascontiguousarray(b_warped[y0:y1, x0:x1], dtype=np.float32)

    # Match global per-channel sky zero-point on B to A cleanly (preserves true contrast)
    for c in range(3):
        fin = np.isfinite(a_out[..., c]) & np.isfinite(b_out[..., c])
        if fin.any():
            a_c = a_out[..., c][fin]
            b_c = b_out[..., c][fin]
            lo_mask = b_c <= np.percentile(b_c, 65.0)
            if lo_mask.any():
                shift = float(np.median(b_c[lo_mask]) - np.median(a_c[lo_mask]))
                b_out[..., c] -= shift

    b_out, scale_rgb, n_scale_stars = _fit_and_apply_star_scale_lock(a_out, b_out)
    return a_out, b_out, rmse_px, n_inliers, scale_rgb, n_scale_stars


def detect_comet_head_center(hwc: np.ndarray) -> tuple[int, int]:
    """Locate diffuse comet head centroid via heavy spatial smoothing of luminance."""
    lum = (
        0.2126 * hwc[..., 0] + 0.7152 * hwc[..., 1] + 0.0722 * hwc[..., 2]
        if hwc.ndim == 3
        else hwc
    ).astype(np.float32)
    fin = np.isfinite(lum)
    med = float(np.median(lum[fin])) if fin.any() else 0.0
    safe = np.where(fin, lum, med)
    # 65 px box blur suppresses stars completely and leaves the diffuse coma peak
    diffuse = ndimage.gaussian_filter(safe - med, sigma=25.0)
    cy, cx = np.unravel_index(int(np.argmax(diffuse)), diffuse.shape)
    return int(cy), int(cx)


def extract_outer_noise_patches(
    hwc: np.ndarray,
    *,
    patch_size: int = 256,
    stride: int = 256,
    comet_exclude_radius_px: int = 500,
    comet_center_yx: tuple[int, int] | None = None,
) -> tuple[list[np.ndarray], tuple[int, int]]:
    """Extract clean outer sky/starfield patches from a Comet 10P stack.

    Every patch whose bounding box intersects the circle of radius
    ``comet_exclude_radius_px`` around the detected comet head is rejected so
    only genuine S30 Pro 4K background + starfield noise remains.
    """
    h, w = hwc.shape[:2]
    cy, cx = (
        comet_center_yx
        if comet_center_yx is not None
        else detect_comet_head_center(hwc)
    )
    r2 = float(comet_exclude_radius_px ** 2)
    patches: list[np.ndarray] = []
    for y0 in range(0, h - patch_size + 1, stride):
        for x0 in range(0, w - patch_size + 1, stride):
            # Closest point on patch rectangle to comet head center (cy, cx)
            ny = min(max(cy, y0), y0 + patch_size - 1)
            nx = min(max(cx, x0), x0 + patch_size - 1)
            if (ny - cy) ** 2 + (nx - cx) ** 2 < r2:
                continue
            crop = hwc[y0 : y0 + patch_size, x0 : x0 + patch_size]
            if not np.isfinite(crop).all():
                continue
            patches.append(np.ascontiguousarray(crop, dtype=np.float32))
    return patches, (cy, cx)


def build_single_pair(
    spec: PairSpec,
    out_dir: Path,
    *,
    device: str = "auto",
    workers: int = 4,
    mode: str = "balanced",
    b_cache: dict[tuple[str, ...], Path] | None = None,
    keep_a_fits: bool = False,
) -> BuiltPairRecord:
    """Build one pixel-aligned disjoint training/eval pair ``(A, B)``."""
    spec.assert_disjoint()
    out_dir = Path(out_dir)
    pair_root = out_dir / "pairs" / spec.split
    b_cache_dir = out_dir / "b_cache"
    pair_root.mkdir(parents=True, exist_ok=True)
    b_cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = pair_root / f"{spec.pair_id}.npz"
    meta_path = pair_root / f"{spec.pair_id}.json"

    if npz_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("pipeline_v") == 2 and "scale_lock_rgb" in meta:
            meta["shape_hw"] = tuple(meta["shape_hw"])
            meta["scale_lock_rgb"] = tuple(meta["scale_lock_rgb"])
            return BuiltPairRecord(**meta)

    a_fits = pair_root / f"{spec.pair_id}_A_lin.fits"
    b_key = tuple(spec.b_frames)
    b_digest = hashlib.sha256("\n".join(b_key).encode("utf-8")).hexdigest()[:16]
    b_fits_persistent = b_cache_dir / f"{spec.object_id}_{b_digest}_B_lin.fits"

    if b_cache is not None and b_key in b_cache and b_cache[b_key].exists():
        b_fits = b_cache[b_key]
    elif b_fits_persistent.exists():
        b_fits = b_fits_persistent
    else:
        b_fits = b_fits_persistent
        b_hwc, _ = stack_and_linear_calibrate(
            [Path(p) for p in spec.b_frames],
            b_fits,
            device=device,
            workers=workers,
            mode=mode,
        )
        if b_cache is not None:
            b_cache[b_key] = b_fits
        b_fits = b_fits_persistent

    from astrostack.integration.services import open_fits
    with open_fits(b_fits, memmap=False) as hd:
        b_data = np.asarray(hd[0].data, dtype=np.float32)
    b_hwc = (
        np.moveaxis(b_data, 0, -1)
        if (b_data.ndim == 3 and b_data.shape[0] == 3 and b_data.shape[-1] != 3)
        else b_data
    )
    if b_cache is not None:
        b_cache[b_key] = b_fits

    a_hwc, _ = stack_and_linear_calibrate(
        [Path(p) for p in spec.a_frames],
        a_fits,
        device=device,
        workers=workers,
        mode=mode,
    )
    a_out, b_out, rmse_px, n_inliers, scale_rgb, n_scale_stars = align_target_b_onto_a(
        a_hwc, b_hwc
    )
    sig_a = hp_noise_sigma(a_out)
    sig_b = hp_noise_sigma(b_out)

    tmp_npz = npz_path.with_suffix(".npz.tmp")
    with open(tmp_npz, "wb") as f:
        np.savez(
            f,
            input_a=a_out,
            target_b=b_out,
            sigma_a=np.float32(sig_a),
            sigma_b=np.float32(sig_b),
            scale_lock_rgb=np.asarray(scale_rgb, dtype=np.float32),
        )
    os.replace(tmp_npz, npz_path)

    if not keep_a_fits and a_fits.exists():
        a_fits.unlink(missing_ok=True)

    rec = BuiltPairRecord(
        pair_id=spec.pair_id,
        object_id=spec.object_id,
        split=spec.split,
        filter_band=spec.filter_band,
        n_a=len(spec.a_frames),
        n_b=len(spec.b_frames),
        shape_hw=(int(a_out.shape[0]), int(a_out.shape[1])),
        reg_rmse_px=round(rmse_px, 4),
        reg_inliers=n_inliers,
        scale_lock_rgb=scale_rgb,
        n_scale_stars=n_scale_stars,
        a_hp_sigma=round(sig_a, 4),
        b_hp_sigma=round(sig_b, 4),
        noise_reduction_x=round(sig_a / max(sig_b, 1e-6), 2),
        pair_npz=str(npz_path),
    )
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(asdict(rec), indent=2), encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return rec


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Alcyone v10 isolated disjoint pair pipeline")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--write-manifest-only", action="store_true",
                    help="Verify inventory & emit manifest JSON without running stacks")
    ap.add_argument("--pair-id", type=str, default=None,
                    help="Build only this specific pair_id")
    ap.add_argument("--split", choices=("train", "holdout", "all"), default="all")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--build-noise-bank", action="store_true",
                    help="Also build outer-sky/starfield patches from Comet 10P")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    manifest: SplitManifest = (
        load_manifest(args.manifest)
        if args.manifest.exists() and not args.write_manifest_only
        else create_split_manifest()
    )
    save_manifest(manifest, args.manifest)
    logger.info(
        "Manifest saved to %s (%d objects, %d pairs, %d 10P noise-bank frames)",
        args.manifest, len(manifest.objects), len(manifest.pairs), len(manifest.noise_bank_frames),
    )
    if args.write_manifest_only:
        return 0

    b_cache: dict[tuple[str, ...], Path] = {}
    built: list[BuiltPairRecord] = []
    failures: list[dict[str, str]] = []
    for spec in manifest.pairs:
        if args.pair_id and spec.pair_id != args.pair_id:
            continue
        if args.split != "all" and spec.split != args.split:
            continue
        try:
            rec = build_single_pair(
                spec, args.out_dir, device=args.device, workers=args.workers, b_cache=b_cache
            )
            built.append(rec)
            logger.info(
                "Built %s (%s): shape=%s rmse=%.3fpx inliers=%d scale=%s sigA=%.3f sigB=%.3f (%.2fx)",
                rec.pair_id, rec.split, rec.shape_hw, rec.reg_rmse_px,
                rec.reg_inliers, rec.scale_lock_rgb, rec.a_hp_sigma, rec.b_hp_sigma,
                rec.noise_reduction_x,
            )
        except Exception as exc:
            logger.error("FAILED pair %s: %s", spec.pair_id, exc)
            failures.append({"pair_id": spec.pair_id, "error": f"{type(exc).__name__}: {exc}"})

    summary_path = Path(args.out_dir) / "pairs_build_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps({"built": [asdict(r) for r in built], "failures": failures}, indent=2),
        encoding="utf-8",
    )

    if args.build_noise_bank and manifest.noise_bank_frames:
        nb_dir = Path(args.out_dir) / "noise_bank_10p"
        nb_dir.mkdir(parents=True, exist_ok=True)
        # Partition Comet 10P across all frames into mixed 10f & 20f sky stacks
        nb_frames = [Path(p) for p in manifest.noise_bank_frames]
        chunk_specs: list[tuple[int, int]] = []
        cursor = 0
        toggle = 0
        while cursor + 10 <= len(nb_frames):
            step = 20 if (toggle % 3 != 2 and cursor + 20 <= len(nb_frames)) else 10
            chunk_specs.append((cursor, cursor + step))
            cursor += step
            toggle += 1

        total_patches = 0
        for idx, (s_i, e_i) in enumerate(chunk_specs):
            npz_out = nb_dir / f"comet10p_patches_{idx:03d}.npz"
            if npz_out.exists():
                with np.load(npz_out) as z:
                    total_patches += int(z["patches"].shape[0])
                continue
            sub = nb_frames[s_i:e_i]
            fits_out = nb_dir / f"comet10p_chunk_{idx:03d}.fits"
            hwc, _ = stack_and_linear_calibrate(
                sub, fits_out, device=args.device, workers=args.workers
            )
            patches, (cy, cx) = extract_outer_noise_patches(hwc, comet_exclude_radius_px=520)
            tmp = npz_out.with_suffix(".npz.tmp")
            with open(tmp, "wb") as f:
                np.savez(
                    f,
                    patches=np.stack(patches, axis=0) if patches else np.zeros((0, 256, 256, 3), np.float32),
                    comet_center_yx=np.array([cy, cx], dtype=np.int32),
                    n_frames=np.int32(len(sub)),
                )
            os.replace(tmp, npz_out)
            fits_out.unlink(missing_ok=True)
            total_patches += len(patches)
        logger.info("Comet 10P noise bank built: %d clean outer sky/star patches (%d chunks)", total_patches, len(chunk_specs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
