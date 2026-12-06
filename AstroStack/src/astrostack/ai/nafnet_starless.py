"""AP-36b: NAFNet Starless v3b ONNX Runtime (Dual-Range 6-ch + Re-Pass + Starless-Deep).

Provides:
- ``NAFNetStarlessSeparator`` sharing ``onnxruntime-gpu`` CUDA DLLs with Alcyone v10
  (``tile=768, overlap=32, use_tf32=0``, ``mode="edge"`` padding, and
  Bright-Star Centered Re-Pass on saturated cores within ``96 px`` of a seam).
- Invertible HDR ``asinh`` + unclipped ``log1p_hdr`` 6-channel Dual-Range transform
  accelerated in 1 parallel Rust pass via ``build_6ch_dual_range_rs`` (NumPy fallback).
- SNR-adaptive ``Starless-Deep`` GHS stretch (``P99.5`` nebula envelope when
  ``frac_active > 0.003`` and low-frequency ``30-120 px`` DoG mottle-cap via
  ``sig_eff = sqrt(sig_sky^2 + (2.5 * sig_mottle)^2)``).
- Fused parallel ``Exact Unscreen`` + ``Screen`` recomposition via
  ``exact_unscreen_recompose_rs`` (NumPy fallback).
- Zero-cost pass-through toggle (``enabled=False``) preserving single-layer output.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from astrostack.ai.alcyone_v10 import _register_ort_cuda_dlls
from astrostack.errors import StackError

try:
    import onnxruntime as ort

    _ORT_AVAILABLE = True
except ImportError:  # pragma: no cover
    ort = None  # type: ignore
    _ORT_AVAILABLE = False

DEFAULT_ASINH_SOFTNESS = 24.0
DEFAULT_ADU_CEIL = 65535.0
DEFAULT_NAFNET_MODEL_FILES = ("nafnet_starless_v3c.onnx", "nafnet_starless_v3b.onnx", "nafnet_starless.onnx")


def _get_rust_finish():
    try:
        from astrostack_core_rs import get_finish_rust

        return get_finish_rust()
    except Exception:
        return None


@dataclass(frozen=True)
class StarlessResult:
    """Output from NAFNet starless separation."""

    starless: np.ndarray
    stars: np.ndarray
    used: bool
    device: str
    reason: str


@dataclass(frozen=True)
class AsinhDomainParams:
    """Calibrated parameters for invertible ``y = asinh(k * (x - black) / scale) / asinh(k)``."""

    black: tuple[float, float, float]
    scale: float
    softness: float = DEFAULT_ASINH_SOFTNESS

    def norm_denom(self) -> float:
        return float(np.arcsinh(max(float(self.softness), 1e-3)))


@dataclass(frozen=True)
class StarlessDeepResult:
    """SNR-adaptive ``Starless-Deep`` stretch output & diagnostics."""

    image: np.ndarray
    params: object
    b0: float
    sig_sky: float
    f_neb: float
    snr_faint: float
    g_smooth: float
    delta_d: float
    sigma_out: float
    sig_mottle: float = 0.0
    sig_eff: float = 0.0
    delta_d_local: float = 0.0


@dataclass(frozen=True)
class DualRangeSeparateResult:
    """End-to-end Dual-Range AP-36c v3c separation + recomposition result."""

    starless_lin: np.ndarray
    stars_lin: np.ndarray
    starless_01: np.ndarray
    recomposed_01: np.ndarray
    deep_result: StarlessDeepResult | None
    repass_count: int
    used: bool
    device: str
    timings_s: dict[str, float]
    repaired_stars: int = 0


def resolve_nafnet_starless_model_path(model_path: Optional[str | Path] = None) -> Optional[Path]:
    """Locate NAFNet starless ONNX from explicit path, ``ASTROSTACK_NAFNET_MODEL``, or ``models/``."""
    if model_path is not None:
        p = Path(model_path)
        return p if p.is_file() else None
    env_p = os.environ.get("ASTROSTACK_NAFNET_MODEL", "").strip()
    if env_p:
        p = Path(env_p)
        return p if p.is_file() else None
    models_dir = Path(__file__).resolve().parents[1] / "models"
    for fname in DEFAULT_NAFNET_MODEL_FILES:
        cand = models_dir / fname
        if cand.is_file():
            return cand
    return None


def _smoothstep(x: float, edge0: float, edge1: float) -> float:
    t = float(np.clip((x - edge0) / max(edge1 - edge0, 1e-9), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def calibrate_hdr_asinh_domain(
    rgb_hwc: np.ndarray,
    *,
    softness: float = DEFAULT_ASINH_SOFTNESS,
    min_scale: float = 200.0,
    sky_pedestal_norm: float = 0.010,
) -> AsinhDomainParams:
    """Calibrate HDR-aware invertible ``asinh`` domain anchoring ``black`` and nebula ``scale``."""
    arr = np.asarray(rgb_hwc, dtype=np.float32)
    hwc = np.moveaxis(arr, 0, -1) if (arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3) else arr
    fin = np.isfinite(hwc).all(axis=2)
    med_rgb = tuple(float(np.nanmedian(hwc[::2, ::2, c])) if fin.any() else 0.0 for c in range(3))
    med_arr = np.asarray(med_rgb, dtype=np.float32)[None, None, :]
    safe = np.where(fin[..., None], hwc, med_arr).astype(np.float32)
    lum = (0.2126 * safe[..., 0] + 0.7152 * safe[..., 1] + 0.0722 * safe[..., 2]).astype(np.float32)
    sub = lum[::2, ::2]
    p_sky = float(np.percentile(sub, 20.0))
    sky_rgb = tuple(float(np.nanpercentile(hwc[::2, ::2, c], 20.0)) if fin.any() else 0.0 for c in range(3))
    dx_n = lum[:, 1:] - lum[:, :-1]
    sig = max(1.4826 * float(np.median(np.abs(dx_n))) / 1.4142135, 1e-6)
    sm = cv2.medianBlur(
        cv2.resize(lum, (max(8, lum.shape[1] // 4), max(8, lum.shape[0] // 4)), interpolation=cv2.INTER_AREA),
        5,
    )
    ext_max = float(np.percentile(sm - p_sky, 99.95))
    ext_high = float(np.percentile(sm - p_sky, 99.80))
    p_neb = float(np.percentile(sub - p_sky, 99.65))
    is_unit = (0.0 < float(np.max(sub)) <= 2.5) and (float(np.percentile(sub, 99.9)) <= 1.5)
    min_scale_eff = (float(min_scale) / DEFAULT_ADU_CEIL) if is_unit else float(min_scale)
    scale = float(max(ext_max * 4.8, ext_high * 5.5, p_neb * 6.0, 2600.0 * sig, min_scale_eff))
    black = tuple(m - float(sky_pedestal_norm) * scale for m in sky_rgb)
    return AsinhDomainParams(black=black, scale=scale, softness=float(softness))


def build_6ch_dual_range_chw(
    lin_hwc: np.ndarray,
    params: AsinhDomainParams,
    *,
    sky_pedestal_norm: float = 0.010,
) -> np.ndarray:
    """Build ``(6, H, W)`` float32 Dual-Range tensor (Rust 1-pass or NumPy fallback).

    Channels ``0..2`` hold ``clip(asinh(k*(x-black)/scale)/asinh(k), 0, 1)``;
    channels ``3..5`` hold unclipped ``clip(log1p(max(x-sky, 0)/s_hdr)/log1p(ceil/s_hdr), 0, 1)``.
    """
    arr = np.asarray(lin_hwc, dtype=np.float32)
    hwc = np.moveaxis(arr, 0, -1) if (arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[2] != 3) else arr
    if hwc.ndim != 3 or hwc.shape[2] != 3:
        raise StackError(f"build_6ch_dual_range_chw requires (H, W, 3), got {arr.shape}")

    sky_rgb = np.asarray(
        [params.black[c] + float(sky_pedestal_norm) * float(params.scale) for c in range(3)],
        dtype=np.float32,
    )
    ceil_ref = 1.0 if (0.0 < float(params.scale) < 10.0) else DEFAULT_ADU_CEIL
    s_hdr = float(max(0.25 * float(params.scale), 0.005 * ceil_ref))

    rs = _get_rust_finish()
    if rs is not None and hasattr(rs, "build_6ch_dual_range_rs"):
        return np.asarray(
            rs.build_6ch_dual_range_rs(
                np.ascontiguousarray(hwc, dtype=np.float32),
                sky_rgb,
                float(params.scale),
                float(s_hdr),
                float(params.softness),
                float(sky_pedestal_norm),
                float(ceil_ref),
            ),
            dtype=np.float32,
        )

    black = np.asarray(params.black, dtype=np.float32)[None, None, :]
    x_norm = np.maximum((hwc - black) / np.float32(max(params.scale, 1e-6)), 0.0)
    k = np.float32(max(params.softness, 1e-3))
    y_asinh = np.clip(np.arcsinh(k * x_norm) / np.float32(params.norm_denom()), 0.0, 1.0)
    y_asinh = np.where(np.isfinite(hwc), y_asinh, hwc)

    excess = np.maximum(hwc - sky_rgb[None, None, :], 0.0)
    log_den = np.float32(np.log1p(ceil_ref / max(s_hdr, 1e-6)))
    y_hdr = np.clip(np.log1p(excess / np.float32(max(s_hdr, 1e-6))) / log_den, 0.0, 1.0)
    y_hdr = np.where(np.isfinite(hwc), y_hdr, hwc)
    dual_hwc = np.concatenate([y_asinh, y_hdr], axis=2).astype(np.float32)
    return np.ascontiguousarray(np.moveaxis(dual_hwc, -1, 0), dtype=np.float32)


def reconstruct_linear_conservation(
    orig_linear: np.ndarray,
    starless_asinh: np.ndarray,
    params: AsinhDomainParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert ``asinh`` to ``(starless_lin, stars_lin)`` with exact ``starless + stars == orig``."""
    orig = np.asarray(orig_linear, dtype=np.float32)
    ch_first = orig.ndim == 3 and orig.shape[0] == 3 and orig.shape[2] != 3
    orig_h = np.moveaxis(orig, 0, -1) if ch_first else orig
    sl_a = np.asarray(starless_asinh, dtype=np.float32)
    sl_a_h = np.moveaxis(sl_a, 0, -1) if (sl_a.ndim == 3 and sl_a.shape[0] == 3 and sl_a.shape[2] != 3) else sl_a

    k = np.float32(max(params.softness, 1e-3))
    denom = np.float32(params.norm_denom())
    x_norm = np.sinh(np.maximum(sl_a_h, 0.0) * denom) / k
    black = np.asarray(params.black, dtype=np.float32)[None, None, :]
    sl_raw = x_norm * np.float32(max(params.scale, 1e-6)) + black
    fin = np.isfinite(orig_h)
    sl_lin = np.where(fin, np.clip(sl_raw, np.minimum(orig_h, 0.0), np.maximum(orig_h, 0.0)), np.nan).astype(np.float32)
    st_lin = np.where(fin, orig_h - sl_lin, np.nan).astype(np.float32)
    if ch_first:
        return np.moveaxis(sl_lin, -1, 0), np.moveaxis(st_lin, -1, 0)
    return sl_lin, st_lin


def exact_unscreen_recompose(
    orig_st_ref: np.ndarray,
    sl_st_anchor: np.ndarray,
    sl_st_deep: np.ndarray,
    *,
    denom_floor: float = 0.05,
) -> np.ndarray:
    """Fused ``Exact Unscreen`` + ``Screen(sl_st_deep, T_star)`` recomposition (Rust 1-pass or NumPy).

    Formula per pixel: ``T_star = clip((orig - sl_anchor) / max(1 - sl_anchor, denom_floor), 0, 1)``,
    ``out = 1 - (1 - sl_deep) * (1 - T_star)``.
    """
    orig = np.asarray(orig_st_ref, dtype=np.float32)
    anc = np.asarray(sl_st_anchor, dtype=np.float32)
    deep = np.asarray(sl_st_deep, dtype=np.float32)
    if orig.shape != anc.shape or orig.shape != deep.shape or orig.ndim != 3 or orig.shape[2] != 3:
        raise StackError(f"Expected matching (H, W, 3) arrays, got {orig.shape}, {anc.shape}, {deep.shape}")

    rs = _get_rust_finish()
    if rs is not None and hasattr(rs, "exact_unscreen_recompose_rs"):
        return np.asarray(
            rs.exact_unscreen_recompose_rs(
                np.ascontiguousarray(orig, dtype=np.float32),
                np.ascontiguousarray(anc, dtype=np.float32),
                np.ascontiguousarray(deep, dtype=np.float32),
                float(denom_floor),
            ),
            dtype=np.float32,
        )

    fin_d = np.isfinite(deep).all(axis=2)
    fin_oa = np.isfinite(orig).all(axis=2) & np.isfinite(anc).all(axis=2)
    o_c = np.clip(np.where(fin_oa[..., None], orig, 0.0), 0.0, 1.0)
    a_c = np.clip(np.where(fin_oa[..., None], anc, 0.0), 0.0, 1.0)
    den = np.maximum(np.float32(1.0) - a_c, np.float32(max(float(denom_floor), 1e-4)))
    t_star = np.where(fin_oa[..., None], np.clip((o_c - a_c) / den, 0.0, 1.0), np.float32(0.0))
    d_c = np.clip(np.where(fin_d[..., None], deep, 0.0), 0.0, 1.0)
    out = np.clip(np.float32(1.0) - (np.float32(1.0) - d_c) * (np.float32(1.0) - t_star), 0.0, 1.0).astype(np.float32)
    if not fin_d.all():
        out[~fin_d] = np.nan
    return out


def masked_lerp_01(base01: np.ndarray, alt01: np.ndarray, mask2d: np.ndarray) -> np.ndarray:
    """Blend ``clip((1 - w) * base01 + w * alt01, 0, 1)`` via Rust ``masked_lerp_01_rs`` or NumPy."""
    b = np.asarray(base01, dtype=np.float32)
    a = np.asarray(alt01, dtype=np.float32)
    m = np.asarray(mask2d, dtype=np.float32)
    if b.shape != a.shape or b.ndim != 3 or b.shape[2] != 3 or m.shape != b.shape[:2]:
        raise StackError(f"Expected base/alt (H,W,3) and mask (H,W), got {b.shape}, {a.shape}, {m.shape}")

    rs = _get_rust_finish()
    if rs is not None and hasattr(rs, "masked_lerp_01_rs"):
        return np.asarray(
            rs.masked_lerp_01_rs(
                np.ascontiguousarray(b, dtype=np.float32),
                np.ascontiguousarray(a, dtype=np.float32),
                np.ascontiguousarray(m, dtype=np.float32),
            ),
            dtype=np.float32,
        )

    fin = np.isfinite(b).all(axis=2) & np.isfinite(a).all(axis=2)
    w = np.clip(np.where(np.isfinite(m), m, np.float32(0.0)), 0.0, 1.0)[..., None].astype(np.float32)
    out = np.clip((np.float32(1.0) - w) * np.nan_to_num(b, nan=0.0) + w * np.nan_to_num(a, nan=0.0), 0.0, 1.0).astype(
        np.float32
    )
    if not fin.all():
        out[~fin] = np.nan
    return out


def _build_signal_gated_mask(
    lum: np.ndarray,
    b0: float,
    sig_eff: float,
) -> np.ndarray:
    """Build smooth macro-feathered ``M_sig in [0, 1]`` isolating real nebula/signal from sky."""
    h, w = lum.shape
    if h < 16 or w < 16:
        return np.zeros((h, w), dtype=np.float32)
    sw, sh = max(8, w // 2), max(8, h // 2)
    lum2 = cv2.resize(lum, (sw, sh), interpolation=cv2.INTER_AREA)
    lum_sm = cv2.GaussianBlur(lum2, (0, 0), sigmaX=1.5, borderType=cv2.BORDER_REPLICATE)
    thr_lo = float(b0 + 3.8 * sig_eff)
    thr_hi = float(b0 + 7.2 * sig_eff)
    active = (lum_sm > thr_lo).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(active, cv2.MORPH_OPEN, k_open)
    if not opened.any():
        return np.zeros((h, w), dtype=np.float32)
    k_keep = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    keep = cv2.dilate(opened, k_keep) > 0
    soft = np.clip((lum_sm - thr_lo) / max(thr_hi - thr_lo, 1e-6), 0.0, 1.0).astype(np.float32)
    soft = np.where(keep, soft, np.float32(0.0))
    sm2 = cv2.GaussianBlur(soft, (0, 0), sigmaX=9.0, borderType=cv2.BORDER_REPLICATE)
    m_sig = cv2.resize(sm2, (w, h), interpolation=cv2.INTER_LINEAR)
    m_sig = np.where(m_sig < 0.02, np.float32(0.0), m_sig)
    return np.clip(m_sig, 0.0, 1.0).astype(np.float32)


def _hdr_core_rolloff_weight(
    anchor_01: np.ndarray,
    delta_d: float,
) -> np.ndarray:
    """Compute smooth highlight roll-off weight in ``[0, 0.94]`` preserving red/white HDR cores."""
    if delta_d <= 1.0:
        return np.zeros(anchor_01.shape[:2], dtype=np.float32)
    alpha_hdr = 0.94 * _smoothstep(delta_d, 1.0, 1.8)
    lum_a = (
        0.2126 * anchor_01[..., 0] + 0.7152 * anchor_01[..., 1] + 0.0722 * anchor_01[..., 2]
    ).astype(np.float32)
    max_a = np.max(anchor_01, axis=2).astype(np.float32)
    val_a = (0.5 * (lum_a + max_a)).astype(np.float32)
    val_sm = cv2.GaussianBlur(val_a, (0, 0), sigmaX=2.0, borderType=cv2.BORDER_REPLICATE)
    t = np.clip((val_sm - 0.30) / (0.60 - 0.30), 0.0, 1.0)
    roll = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return (np.float32(alpha_hdr) * roll).astype(np.float32)


def _repair_wide_halo_filament_patch(
    sl_p: np.ndarray,
    fin_p: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    rr: np.ndarray,
    cx_loc: float,
    cy_loc: float,
    *,
    r_core: float = 18.0,
) -> np.ndarray:
    """Two-phase wide-halo subtraction + directional filament-aware core infill."""
    ph, pw, _ = sl_p.shape
    theta = np.arctan2(dy, dx)

    m_far = fin_p & (rr >= 56.0) & (rr <= 74.0)
    r_fade_start, r_fade_end = 56.0, 64.0
    if int(m_far.sum()) < 60:
        max_r = float(np.max(rr[fin_p])) if fin_p.any() else 48.0
        r_fade_start = max(34.0, max_r - 12.0)
        r_fade_end = max(r_fade_start + 6.0, max_r - 4.0)
        m_far = fin_p & (rr >= r_fade_start) & (rr <= max_r)
    if int(m_far.sum()) < 30:
        return sl_p

    b_far = np.percentile(sl_p[m_far], 25.0, axis=0).astype(np.float32)
    far_lum = np.mean(sl_p[m_far], axis=1)
    far_med = float(np.median(far_lum))
    dark_far = far_lum[far_lum <= far_med]
    sig_sky = max(1.4826 * float(np.median(np.abs(dark_far - far_med))) if dark_far.size else 1.0, 0.5)

    # Phase A: sorted-bin concentric P25(r) halo pedestal subtraction
    r_max_bin = float(int(np.ceil(r_fade_end + 12.0)))
    radii = np.arange(0.0, r_max_bin, 2.0, dtype=np.float32)
    r_centers = radii + 1.0
    t_fade = np.clip((radii - r_fade_start) / max(r_fade_end - r_fade_start, 1e-3), 0.0, 1.0)
    fade_w = ((0.5 * (1.0 + np.cos(np.pi * t_fade))) * (radii < r_fade_end)).astype(np.float32)

    p_a = sl_p.copy()
    fin_f = fin_p.ravel()
    rr_f = rr.ravel()[fin_f]
    bin_f = np.clip((rr_f * np.float32(0.5)).astype(np.int32), 0, len(radii) - 1)
    order_r = np.argsort(bin_f, kind="mergesort")
    bins_sorted = bin_f[order_r]
    starts = np.searchsorted(bins_sorted, np.arange(len(radii)), side="left")
    ends = np.searchsorted(bins_sorted, np.arange(len(radii)), side="right")
    sl_f = sl_p.reshape(-1, 3)[fin_f][order_r]

    for c in range(3):
        prof = np.zeros(len(radii), dtype=np.float32)
        col_c = sl_f[:, c]
        bf_c = float(b_far[c])
        for i in range(len(radii)):
            s0, s1 = int(starts[i]), int(ends[i])
            if s1 > s0:
                prof[i] = max(0.0, float(np.percentile(col_c[s0:s1], 25.0)) - bf_c)
        for j in range(len(prof) - 2, -1, -1):
            prof[j] = max(prof[j], prof[j + 1])
        prof = cv2.GaussianBlur(prof.reshape(1, -1), (1, 0), sigmaX=1.25, borderType=cv2.BORDER_REPLICATE).ravel()
        prof = prof * fade_w
        h_map = np.interp(rr.ravel(), r_centers, prof, left=prof[0], right=0.0).reshape(rr.shape).astype(np.float32)
        floor_c = np.float32(bf_c - 1.5 * sig_sky)
        sub_allowed = np.minimum(h_map, np.maximum(sl_p[..., c] - floor_c, np.float32(0.0)))
        p_a[..., c] = sl_p[..., c] - sub_allowed

    # Phase B: directional filament-aware infill over r <= r_core
    r_ref_hi = r_core + 22.0
    m_ref = fin_p & (rr >= r_core + 2.0) & (rr <= r_ref_hi)
    if int(m_ref.sum()) < 60:
        return p_a

    lum_a = np.mean(np.nan_to_num(p_a, nan=0.0), axis=2)
    med_ref = float(np.median(lum_a[m_ref]))
    mad_ref = max(1.4826 * float(np.median(np.abs(lum_a[m_ref] - med_ref))), 1.0)
    fit_mask = m_ref & (np.abs(lum_a - med_ref) <= 3.5 * mad_ref)
    if int(fit_mask.sum()) < 60:
        fit_mask = m_ref

    p98_ref = float(np.percentile(lum_a[m_ref], 98.5))
    m_dir = m_ref & (lum_a <= p98_ref + 2.0 * mad_ref)
    p25_ref = float(np.percentile(lum_a[m_dir], 25.0))
    w_ang = np.maximum(lum_a[m_dir] - p25_ref, 0.0)
    w_sum = float(np.sum(w_ang))
    if w_sum > 1e-6:
        c2 = float(np.sum(w_ang * np.cos(2.0 * theta[m_dir]))) / w_sum
        s2 = float(np.sum(w_ang * np.sin(2.0 * theta[m_dir]))) / w_sum
        theta0 = 0.5 * float(np.arctan2(s2, c2))
        aniso = float(np.clip(np.hypot(c2, s2) / 0.55, 0.0, 1.0))
    else:
        theta0, aniso = 0.0, 0.0

    nx, ny = dx / np.float32(r_ref_hi), dy / np.float32(r_ref_hi)
    design = np.stack([np.ones_like(nx), nx, ny], axis=-1)
    A = design[fit_mask].astype(np.float64)
    reg = np.diag([0.0, 1e-2, 1e-2])
    AtA = A.T @ A + reg
    i_plane = np.empty_like(p_a)
    for c in range(3):
        yv = p_a[fit_mask, c].astype(np.float64)
        cf = np.linalg.solve(AtA, A.T @ yv)
        res = yv - (A @ cf)
        mr = max(1.4826 * float(np.median(np.abs(res))), 1.0)
        wi = np.minimum(1.0, (2.0 * mr) / np.maximum(np.abs(res), 1e-6))
        Aw = A * wi[:, None]
        cf = np.linalg.solve(Aw.T @ A + reg, Aw.T @ yv)
        i_plane[..., c] = np.tensordot(design.astype(np.float64), cf, axes=([2], [0])).astype(np.float32)

    cos_t, sin_t = np.float32(np.cos(theta0)), np.float32(np.sin(theta0))
    uu = dx * cos_t + dy * sin_t
    vv = -dx * sin_t + dy * cos_t
    r_b = float(r_core + 4.0)
    v_grid = np.arange(-int(np.ceil(r_b)), int(np.ceil(r_b)) + 1, dtype=np.float32)
    neg_end = np.zeros((len(v_grid), 3), dtype=np.float32)
    pos_end = np.zeros((len(v_grid), 3), dtype=np.float32)
    offsets = np.arange(0.5, 7.5, 1.0, dtype=np.float32)
    for idx_v, vg in enumerate(v_grid):
        u_edge = float(np.sqrt(max(r_b * r_b - float(vg) * float(vg), 1.0)))
        for sgn, dst in [(-1.0, neg_end), (1.0, pos_end)]:
            us = sgn * (u_edge + offsets)
            xs = np.clip(np.rint(cx_loc + us * cos_t - vg * sin_t).astype(np.int32), 0, pw - 1)
            ys = np.clip(np.rint(cy_loc + us * sin_t + vg * cos_t).astype(np.int32), 0, ph - 1)
            dst[idx_v] = np.median(p_a[ys, xs], axis=0)

    u_lim = np.sqrt(np.maximum(np.float32(r_b * r_b) - vv * vv, np.float32(1.0)))
    t_chord = np.clip((uu + u_lim) / (2.0 * u_lim), 0.0, 1.0)
    v_clip = np.clip(vv, v_grid[0], v_grid[-1])
    i_chord = np.empty_like(p_a)
    for c in range(3):
        c_neg = np.interp(v_clip.ravel(), v_grid, neg_end[:, c]).reshape(vv.shape).astype(np.float32)
        c_pos = np.interp(v_clip.ravel(), v_grid, pos_end[:, c]).reshape(vv.shape).astype(np.float32)
        i_chord[..., c] = (1.0 - t_chord) * c_neg + t_chord * c_pos

    i_fill = np.float32(aniso) * i_chord + np.float32(1.0 - aniso) * i_plane
    q_lo, q_hi = np.percentile(p_a[m_ref], [1.0, 99.0], axis=0)
    i_fill = np.clip(i_fill, q_lo - 2.0 * mad_ref, q_hi + 2.0 * mad_ref).astype(np.float32)

    hp_p = p_a - cv2.GaussianBlur(p_a, (0, 0), sigmaX=3.5, borderType=cv2.BORDER_REPLICATE)
    rng_g = np.random.default_rng(int(round(cx_loc * 131 + cy_loc * 17)) & 0x7FFFFFFF)
    grain_raw = rng_g.normal(0.0, 1.0, size=(ph, pw, 3)).astype(np.float32)
    grain_corr = cv2.GaussianBlur(grain_raw, (0, 0), sigmaX=0.85, borderType=cv2.BORDER_REPLICATE)
    for c in range(3):
        hp_c = hp_p[fit_mask, c]
        sd_hp = float(1.4826 * np.median(np.abs(hp_c - np.median(hp_c)))) if hp_c.size else 0.0
        sd_gn = max(float(np.std(grain_corr[..., c])), 1e-6)
        i_fill[..., c] += grain_corr[..., c] * np.float32(sd_hp / sd_gn)

    t_w = np.clip((rr - (r_core - 6.0)) / 10.0, 0.0, 1.0)
    w_core = (0.5 * (1.0 + np.cos(np.pi * t_w))) * (rr < (r_core + 4.0)) * fin_p
    return np.maximum((1.0 - w_core[..., None]) * p_a + w_core[..., None] * i_fill, 0.0).astype(np.float32)


def radial_chroma_clamped_core_repair(
    sl_lin: np.ndarray,
    pre_lin: np.ndarray,
    *,
    sat_adu: float = 0.75 * 65535.0,
    peak_adu: float = 0.88 * 65535.0,
    max_candidates: int = 16,
) -> tuple[np.ndarray, int]:
    """Repair residual saturated-star scars + wide halo pedestal in linear Starless."""
    sl_arr = np.asarray(sl_lin, dtype=np.float32)
    pre_arr = np.asarray(pre_lin, dtype=np.float32)
    if sl_arr.shape != pre_arr.shape or sl_arr.ndim != 3 or sl_arr.shape[2] != 3:
        raise StackError(f"Expected matching (H,W,3) arrays, got {sl_arr.shape} vs {pre_arr.shape}")

    sub = pre_arr[::2, ::2]
    max_sub = np.max(sub, axis=2)
    if not np.any(max_sub >= float(0.70 * peak_adu)):
        return sl_arr.copy(), 0
    sat_sub = max_sub >= float(0.85 * sat_adu)

    n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(sat_sub.astype(np.uint8), connectivity=8)
    if n_labels <= 1:
        return sl_arr.copy(), 0

    h, w, _ = sl_arr.shape
    comp_ids = sorted(range(1, n_labels), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]), reverse=True)[:max_candidates]
    repaired = 0
    out: np.ndarray | None = None
    r_screen = 50
    r_patch = 80

    for cid in comp_ids:
        area_full = int(stats[cid, cv2.CC_STAT_AREA]) * 4
        if area_full < 2 or area_full > 4096:
            continue
        cx0 = float(centroids[cid, 0]) * 2.0
        cy0 = float(centroids[cid, 1]) * 2.0

        rx0, rx1 = max(0, int(round(cx0)) - 12), min(w, int(round(cx0)) + 13)
        ry0, ry1 = max(0, int(round(cy0)) - 12), min(h, int(round(cy0)) + 13)
        pre_core = pre_arr[ry0:ry1, rx0:rx1]
        max_core = np.max(np.nan_to_num(pre_core, nan=0.0), axis=2)
        if float(np.max(max_core)) < float(peak_adu):
            continue
        sat_local = max_core >= float(sat_adu)
        if int(sat_local.sum()) < 3:
            continue
        ys_l, xs_l = np.nonzero(sat_local)
        cx = float(rx0) + float(np.mean(xs_l))
        cy = float(ry0) + float(np.mean(ys_l))

        sx0, sx1 = max(0, int(np.floor(cx)) - r_screen), min(w, int(np.ceil(cx)) + r_screen + 1)
        sy0, sy1 = max(0, int(np.floor(cy)) - r_screen), min(h, int(np.ceil(cy)) + r_screen + 1)
        if (sx1 - sx0) < 32 or (sy1 - sy0) < 32:
            continue

        pre_s = pre_arr[sy0:sy1, sx0:sx1]
        pre_s_lum = np.max(pre_s, axis=2)
        sl_s = (out if out is not None else sl_arr)[sy0:sy1, sx0:sx1]
        fin_s = np.isfinite(sl_s).all(axis=2) & np.isfinite(pre_s).all(axis=2)
        yy_s, xx_s = np.mgrid[sy0:sy1, sx0:sx1]
        rr_s = np.hypot(xx_s.astype(np.float32) - np.float32(cx), yy_s.astype(np.float32) - np.float32(cy))

        m_outer = fin_s & (rr_s >= 35.0) & (rr_s <= 48.0)
        m_ring7 = fin_s & (rr_s >= 7.0) & (rr_s <= 11.0)
        m_core3 = fin_s & (rr_s <= 3.0)
        m_core8 = fin_s & (rr_s <= 8.0)
        m_ridge = fin_s & (rr_s >= 10.0) & (rr_s <= 16.0)
        if int(m_outer.sum()) < 80 or int(m_ring7.sum()) < 16 or int(m_core3.sum()) < 4:
            continue

        pre_lum = np.nan_to_num(pre_s_lum, nan=0.0)
        sl_lum = np.mean(np.nan_to_num(sl_s, nan=0.0), axis=2)
        bg_outer = float(np.median(pre_lum[m_outer]))
        core_pk = float(np.max(pre_lum[m_core3]))
        ring7_med = float(np.median(pre_lum[m_ring7]))
        sl_core_med = float(np.median(sl_lum[m_core8]))

        if core_pk < float(peak_adu):
            continue
        steepness = (core_pk - bg_outer) / max(ring7_med - bg_outer, 1.0)
        if steepness < 12.0 or sl_core_med > 0.15 * core_pk:
            continue

        outer_rgb = np.median(sl_s[m_outer], axis=0)
        core_rgb = np.median(sl_s[m_core8], axis=0)
        ridge_rgb = np.median(sl_s[m_ridge], axis=0)
        d_core = core_rgb - outer_rgb
        d_ridge = ridge_rgb - outer_rgb
        span_ridge = float(np.max(d_ridge) - np.min(d_ridge))
        has_red_bullseye = (
            float(d_ridge[0]) > 10.0
            and float(d_ridge[0]) >= float(max(d_ridge[1], d_ridge[2]))
            and span_ridge > 6.0
        )
        has_core_dip = float(np.mean(d_core)) < -8.0
        if not (has_red_bullseye or has_core_dip):
            continue

        if out is None:
            out = sl_arr.copy()
        x0, x1 = max(0, int(np.floor(cx)) - r_patch), min(w, int(np.ceil(cx)) + r_patch + 1)
        y0, y1 = max(0, int(np.floor(cy)) - r_patch), min(h, int(np.ceil(cy)) + r_patch + 1)
        sl_p = out[y0:y1, x0:x1]
        pre_p = pre_arr[y0:y1, x0:x1]
        fin_p = np.isfinite(sl_p).all(axis=2) & np.isfinite(pre_p).all(axis=2)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx = xx.astype(np.float32) - np.float32(cx)
        dy = yy.astype(np.float32) - np.float32(cy)
        rr = np.hypot(dx, dy)

        repaired_patch = _repair_wide_halo_filament_patch(
            sl_p, fin_p, dx, dy, rr, cx - float(x0), cy - float(y0), r_core=18.0
        )
        out[y0:y1, x0:x1] = np.where(fin_p[..., None], repaired_patch, sl_p)
        repaired += 1

    return (out if out is not None else sl_arr.copy()), repaired


def _measure_background_mottle_30_120(
    interior: np.ndarray,
    b0: float,
    mad0: float,
    sig_sky: float,
) -> float:
    """Measure 30-120 px DoG mottling RMS strictly on object-free sky pixels."""
    ih, iw = interior.shape
    if ih < 24 or iw < 24:
        return 0.0
    med_i = float(np.median(interior))
    sky_thr = max(b0 + 3.5 * max(sig_sky, 0.0), med_i + 2.5 * max(mad0, 0.0))
    if sky_thr <= b0:
        return 0.0
    obj_u8 = (interior > sky_thr).astype(np.uint8)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    sky_mask = cv2.dilate(obj_u8, k_dil) == 0
    if int(sky_mask.sum()) < max(64, int(0.05 * interior.size)):
        return 0.0
    sky_clean = np.where(sky_mask, interior, np.float32(b0)).astype(np.float32)
    if min(ih, iw) >= 1024:
        sh, sw = max(64, ih // 2), max(64, iw // 2)
        sc2 = cv2.resize(sky_clean, (sw, sh), interpolation=cv2.INTER_AREA)
        sm2 = cv2.resize(sky_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        g_lo = cv2.GaussianBlur(sc2, (0, 0), sigmaX=2.385, borderType=cv2.BORDER_REFLECT101)
        g_hi = cv2.GaussianBlur(sc2, (0, 0), sigmaX=9.55, borderType=cv2.BORDER_REFLECT101)
        vals = (g_lo - g_hi)[sm2]
        return float(np.sqrt(np.mean(vals * vals))) if vals.size else 0.0
    g_lo = cv2.GaussianBlur(sky_clean, (0, 0), sigmaX=4.77, borderType=cv2.BORDER_REFLECT101)
    g_hi = cv2.GaussianBlur(sky_clean, (0, 0), sigmaX=19.10, borderType=cv2.BORDER_REFLECT101)
    vals = (g_lo - g_hi)[sky_mask]
    return float(np.sqrt(np.mean(vals * vals))) if vals.size else 0.0


def stretch_starless_deep(
    starless_lin_hwc: np.ndarray,
    anchor_params,
    *,
    delta_d_max: float = 3.5,
    noise_budget: float = 0.020,
    hp_per_delta_d: float = 0.04,
    hp_floor: float = 0.66,
    border_frac: float = 0.06,
    anchor_01_cache: np.ndarray | None = None,
) -> StarlessDeepResult:
    """Apply SNR-adaptive ``Starless-Deep`` GHS stretch (P99.5 + 30-120 px mottle-cap).

    Computes ``sig_eff = sqrt(sig_sky^2 + (2.5 * sig_mottle)^2)`` and solves maximal
    ``delta_D`` via bisection under ``T'_{D_anchor + delta_D}(B0) * sig_eff <= sigma_cap``.
    """
    from astrostack.stretch import auto_ghs_stretch, ghs_payne_curve, luminance

    arr = np.asarray(starless_lin_hwc, dtype=np.float32)
    fin = np.isfinite(arr).all(axis=2)
    safe = np.nan_to_num(arr, nan=0.0).astype(np.float32)
    lum = luminance(safe).astype(np.float32, copy=False)
    h, w = lum.shape
    y0 = int(round(border_frac * h)) if h >= 24 else 0
    x0 = int(round(border_frac * w)) if w >= 24 else 0
    interior = np.ascontiguousarray(lum[y0 : max(y0 + 1, h - y0), x0 : max(x0 + 1, w - x0)], dtype=np.float32)

    rs = _get_rust_finish()
    stat_arr = np.ascontiguousarray(interior[::2, ::2], dtype=np.float32) if interior.size >= 1_500_000 else interior
    if rs is not None and stat_arr.size >= 16:
        med0, mad0 = rs.median_mad_f32_rs(stat_arr)
        mad0_f = float(mad0)
        sky_sample = stat_arr[stat_arr <= float(med0) + 2.5 * mad0_f] if mad0_f > 0.0 else stat_arr
        if sky_sample.size < 16:
            sky_sample = stat_arr
        b0_f, sig_f = rs.median_mad_f32_rs(np.ascontiguousarray(sky_sample, dtype=np.float32))
        b0, sig_sky = float(b0_f), float(sig_f)
        sig_sky_pos = max(sig_sky, 1e-6)
        frac_active = float(np.mean(stat_arr > (b0 + 3.0 * sig_sky_pos)))
        p_neb = float(rs.percentile_f32_rs(stat_arr, 99.5 if frac_active > 0.003 else 95.0))
    else:
        med0 = float(np.median(stat_arr))
        mad0_f = 1.4826 * float(np.median(np.abs(stat_arr - med0)))
        sky_sample = stat_arr[stat_arr <= med0 + 2.5 * mad0_f] if mad0_f > 0.0 else stat_arr
        if sky_sample.size < 16:
            sky_sample = stat_arr
        b0 = float(np.median(sky_sample))
        sig_sky = 1.4826 * float(np.median(np.abs(sky_sample - b0)))
        sig_sky_pos = max(sig_sky, 1e-6)
        frac_active = float(np.mean(stat_arr > (b0 + 3.0 * sig_sky_pos)))
        p_neb = float(np.percentile(stat_arr, 99.5 if frac_active > 0.003 else 95.0))

    sig_mottle = _measure_background_mottle_30_120(interior, b0, mad0_f, sig_sky)
    sig_eff = max(float(np.hypot(sig_sky, 2.5 * sig_mottle)), 1e-6)
    f_neb = max(p_neb - b0, 0.0)
    snr_faint = f_neb / sig_sky_pos
    g_smooth = _smoothstep(snr_faint, 2.0, 8.0)

    eff_budget = (
        float(max(noise_budget, 0.022))
        if float(getattr(anchor_params, "high_snr_damp", 0.0)) >= 0.20
        else float(noise_budget)
    )
    span = max(float(anchor_params.hi) - float(anchor_params.lo), 1e-6)
    h_step = max(0.05 * sig_eff, 1e-5 * span)
    xs = np.power(
        np.clip([(b0 - h_step - float(anchor_params.lo)) / span, (b0 + h_step - float(anchor_params.lo)) / span], 0.0, 1.0),
        float(anchor_params.gamma),
    )

    def _sigma_out(dd: float) -> float:
        d_eff = float(np.clip(float(anchor_params.d1) + dd, 1e-3, 10.0))
        hp_eff = float(np.clip(float(anchor_params.hp) - hp_per_delta_d * dd, hp_floor, 1.0))
        ys = ghs_payne_curve(xs, d_eff, float(anchor_params.sp1), float(anchor_params.b1), 0.0, hp_eff)
        return float(((ys[1] - ys[0]) / (2.0 * h_step)) * sig_eff)

    hi_dd = min(float(delta_d_max) * g_smooth, max(0.0, 10.0 - float(anchor_params.d1)))
    sig_out_0 = _sigma_out(0.0)
    if hi_dd <= 1e-5 or sig_out_0 >= eff_budget:
        delta_d, sig_out_final = 0.0, sig_out_0
    elif _sigma_out(hi_dd) <= eff_budget:
        delta_d, sig_out_final = hi_dd, _sigma_out(hi_dd)
    else:
        lo_d, hi_d = 0.0, hi_dd
        for _ in range(26):
            mid = 0.5 * (lo_d + hi_d)
            if _sigma_out(mid) <= eff_budget:
                lo_d = mid
            else:
                hi_d = mid
        delta_d, sig_out_final = lo_d, _sigma_out(lo_d)

    deep_params = replace(
        anchor_params,
        d1=float(np.clip(float(anchor_params.d1) + delta_d, 1e-3, 10.0)),
        hp=float(np.clip(float(anchor_params.hp) - hp_per_delta_d * delta_d, hp_floor, 1.0)),
    )
    sat_b = 1.08 if delta_d > 0.25 else 1.15
    out01 = np.clip(auto_ghs_stretch(safe, params=deep_params, sat_boost=sat_b, snr_adaptive=True), 0.0, 1.0).astype(np.float32)

    delta_d_local = 0.0
    if delta_d < 0.25 and snr_faint > 3.5:
        m_sig = _build_signal_gated_mask(lum, b0, sig_eff)
        if float(np.max(m_sig)) > 0.05:
            delta_d_local = float(min(0.55, max(0.38, 0.52 * g_smooth)))
            local_params = replace(
                anchor_params,
                d1=float(np.clip(float(anchor_params.d1) + delta_d_local, 1e-3, 10.0)),
                hp=float(np.clip(float(anchor_params.hp) - hp_per_delta_d * delta_d_local, hp_floor, 1.0)),
            )
            if delta_d <= 1e-5:
                anc_ref = out01
            elif anchor_01_cache is not None:
                anc_ref = anchor_01_cache
            else:
                anc_ref = np.clip(
                    auto_ghs_stretch(safe, params=anchor_params, sat_boost=1.15, snr_adaptive=True), 0.0, 1.0
                ).astype(np.float32)
            local_01 = np.clip(
                auto_ghs_stretch(safe, params=local_params, sat_boost=1.08, snr_adaptive=True), 0.0, 1.0
            ).astype(np.float32)
            out01 = masked_lerp_01(anc_ref, local_01, m_sig)
    elif delta_d > 1.0:
        anc_ref = (
            anchor_01_cache
            if anchor_01_cache is not None
            else np.clip(auto_ghs_stretch(safe, params=anchor_params, sat_boost=1.15, snr_adaptive=True), 0.0, 1.0).astype(
                np.float32
            )
        )
        w_hdr = _hdr_core_rolloff_weight(anc_ref, delta_d)
        if float(np.max(w_hdr)) > 1e-4:
            out01 = masked_lerp_01(out01, anc_ref, w_hdr)

    if not fin.all():
        out01[~fin] = np.nan
    return StarlessDeepResult(
        image=out01,
        params=deep_params,
        b0=b0,
        sig_sky=sig_sky,
        f_neb=f_neb,
        snr_faint=snr_faint,
        g_smooth=g_smooth,
        delta_d=delta_d,
        sigma_out=sig_out_final,
        sig_mottle=sig_mottle,
        sig_eff=sig_eff,
        delta_d_local=delta_d_local,
    )


def _find_bright_seam_clusters(
    clean_hwc: np.ndarray,
    coords: list[tuple[int, int, int, int]],
    *,
    in_channels: int,
    lin_hwc: np.ndarray | None = None,
    edge_margin_px: int = 96,
    max_repass: int = 12,
    cluster_sep_px: float = 64.0,
) -> list[tuple[int, int]]:
    """Locate up to ``max_repass`` saturated bright-star clusters < 96 px from any tile seam."""
    h, w, _ = clean_hwc.shape
    y_seams = [y for y0, y1, _, _ in coords for y in (y0, y1) if 0 < y < h]
    x_seams = [x for _, _, x0, x1 in coords for x in (x0, x1) if 0 < x < w]
    if not y_seams and not x_seams:
        return []
    near_y = (
        np.min(np.abs(np.arange(h, dtype=np.int32)[:, None] - np.asarray(sorted(set(y_seams)), dtype=np.int32)[None, :]), axis=1) < int(edge_margin_px)
        if y_seams else np.zeros(h, dtype=bool)
    )
    near_x = (
        np.min(np.abs(np.arange(w, dtype=np.int32)[:, None] - np.asarray(sorted(set(x_seams)), dtype=np.int32)[None, :]), axis=1) < int(edge_margin_px)
        if x_seams else np.zeros(w, dtype=bool)
    )
    if lin_hwc is not None:
        lin_arr = np.nan_to_num(np.asarray(lin_hwc, dtype=np.float32), nan=0.0)
        lum_pk = np.zeros((h, w), dtype=np.float32)
        sh, sw = min(h, lin_arr.shape[0]), min(w, lin_arr.shape[1])
        lum_pk[:sh, :sw] = np.max(lin_arr[:sh, :sw], axis=2)
        pk_max = float(np.max(lum_pk))
        if pk_max <= 0.70:
            return []
        thr = float(min(0.85 * pk_max, 35000.0)) if pk_max > 2000.0 else float(0.85 * pk_max)
    else:
        ref = clean_hwc[..., 3:6] if in_channels >= 6 else clean_hwc[..., :3]
        lum_pk = np.max(ref, axis=2)
        pk_max = float(np.max(lum_pk))
        if pk_max < 0.72:
            return []
        thr = float(max(0.72, 0.85 * pk_max))

    cand = (near_y[::2, None] | near_x[None, ::2]) & (lum_pk[::2, ::2] >= thr)
    if not cand.any():
        return []
    ys_c, xs_c = np.nonzero(cand)
    order = np.argsort(lum_pk[::2, ::2][ys_c, xs_c])[::-1]
    centers: list[tuple[int, int]] = []
    sep2 = float(cluster_sep_px) ** 2
    for idx in order:
        cy0, cx0 = int(ys_c[idx]) * 2, int(xs_c[idx]) * 2
        ry0, ry1 = max(0, cy0 - 2), min(h, cy0 + 3)
        rx0, rx1 = max(0, cx0 - 2), min(w, cx0 + 3)
        ly, lx = np.unravel_index(int(np.argmax(lum_pk[ry0:ry1, rx0:rx1])), (ry1 - ry0, rx1 - rx0))
        cy, cx = ry0 + int(ly), rx0 + int(lx)
        if any(((cy - py) ** 2 + (cx - px) ** 2) < sep2 for py, px in centers):
            continue
        centers.append((cy, cx))
        if len(centers) >= int(max_repass):
            break
    return centers


class NAFNetStarlessSeparator:
    """Shared ``onnxruntime-gpu`` AP-36b v3b starless separator (``use_tf32=0``, edge padding, Re-Pass)."""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        *,
        use_gpu: bool = True,
        use_tf32: int = 0,
        session: Any | None = None,
    ) -> None:
        self.last_meta: dict[str, Any] = {}
        if session is not None:
            self.session = session
            active = list(session.get_providers()) if hasattr(session, "get_providers") else ["CPUExecutionProvider"]
            self.device = "cuda" if "CUDAExecutionProvider" in active else "cpu"
            inp = session.get_inputs()[0]
            self.input_name = inp.name
            self.output_name = session.get_outputs()[0].name
            sh = getattr(inp, "shape", ())
            self.in_channels = int(sh[1]) if (len(sh) >= 2 and isinstance(sh[1], int)) else 3
            self.model_path = str(model_path or "<injected>")
            return

        if not _ORT_AVAILABLE:
            raise StackError("onnxruntime is not installed for NAFNet starless separation")
        resolved = resolve_nafnet_starless_model_path(model_path)
        if resolved is None:
            raise FileNotFoundError(
                f"NAFNet starless ONNX model not found ({model_path or 'models/nafnet_starless_v3c.onnx'})"
            )
        self.model_path = str(resolved)
        if use_gpu:
            _register_ort_cuda_dlls()

        cuda_opts = {"use_tf32": int(use_tf32), "cudnn_conv_algo_search": "HEURISTIC"}
        providers: list = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(self.model_path, providers=providers)
        active = self.session.get_providers()
        if use_gpu and "CUDAExecutionProvider" not in active:
            raise StackError("NAFNet starless CUDAExecutionProvider unavailable (no silent CPU fallback)")
        self.device = "cuda" if "CUDAExecutionProvider" in active else "cpu"
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name
        sh = getattr(inp, "shape", ())
        self.in_channels = int(sh[1]) if (len(sh) >= 2 and isinstance(sh[1], int)) else 3

    def separate_tiled(
        self,
        rgb_or_dual: np.ndarray,
        *,
        tile: int = 768,
        overlap: int = 32,
        batch_size: int = 1,
        bright_repass: bool = True,
        lin_hwc: np.ndarray | None = None,
        edge_margin_px: int = 96,
        repass_crop: int = 512,
        max_repass: int = 12,
    ) -> StarlessResult:
        """Run Hann-tiled ``mode='edge'`` ONNX inference + Bright-Star Re-Pass keeping ``starless+stars==orig``."""
        arr = np.asarray(rgb_or_dual, dtype=np.float32)
        channels_first = False
        if arr.ndim == 3 and arr.shape[0] in (3, 6) and arr.shape[2] not in (3, 6):
            channels_first = True
            hwc = np.moveaxis(arr, 0, -1)
        elif arr.ndim == 3 and arr.shape[2] in (3, 6):
            hwc = arr
        else:
            raise StackError(f"NAFNetStarlessSeparator requires 3/6-ch RGB/Dual-Range input, got {arr.shape}")
        if hwc.shape[2] != self.in_channels and hwc.shape[2] < self.in_channels:
            raise StackError(f"Model expects {self.in_channels} channels, got {hwc.shape[2]}")

        h, w, _ = hwc.shape
        hwc_in = hwc[..., : self.in_channels]
        bad = ~np.all(np.isfinite(hwc_in[..., :3]), axis=-1)
        clean_hwc = np.nan_to_num(hwc_in, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
        x_chw = np.moveaxis(clean_hwc, -1, 0)

        out_acc = np.zeros((3, h, w), dtype=np.float32)
        w_acc = np.zeros((1, h, w), dtype=np.float32)
        wy = np.maximum(np.hanning(tile).astype(np.float32), 1e-2) if h > tile else np.ones(h, dtype=np.float32)
        wx = np.maximum(np.hanning(tile).astype(np.float32), 1e-2) if w > tile else np.ones(w, dtype=np.float32)
        win_full = np.outer(wy, wx).astype(np.float32)

        step = max(tile - overlap, 64)
        ys = [0] if h <= tile else list(range(0, max(1, h - tile + 1), step))
        xs = [0] if w <= tile else list(range(0, max(1, w - tile + 1), step))
        if h > tile and ys[-1] != h - tile:
            ys.append(h - tile)
        if w > tile and xs[-1] != w - tile:
            xs.append(w - tile)
        coords = [(y0, min(y0 + tile, h), x0, min(x0 + tile, w)) for y0 in ys for x0 in xs]

        bs = max(1, int(batch_size))
        for start in range(0, len(coords), bs):
            chunk = coords[start : start + bs]
            max_h = max(c[1] - c[0] for c in chunk)
            max_w = max(c[3] - c[2] for c in chunk)
            pad_h = ((max_h + 15) // 16) * 16
            pad_w = ((max_w + 15) // 16) * 16
            b_arr = np.empty((len(chunk), self.in_channels, pad_h, pad_w), dtype=np.float32)
            for idx, (y0, y1, x0, x1) in enumerate(chunk):
                patch = x_chw[:, y0:y1, x0:x1]
                ph_e, pw_e = pad_h - (y1 - y0), pad_w - (x1 - x0)
                b_arr[idx] = np.pad(patch, ((0, 0), (0, ph_e), (0, pw_e)), mode="edge") if (ph_e or pw_e) else patch
            pred_b = self.session.run([self.output_name], {self.input_name: b_arr})[0]
            for idx, (y0, y1, x0, x1) in enumerate(chunk):
                th, tw = y1 - y0, x1 - x0
                sl_t = np.clip(pred_b[idx, :, :th, :tw], 0.0, x_chw[:3, y0:y1, x0:x1])
                w_loc = win_full[:th, :tw][None, :, :]
                out_acc[:, y0:y1, x0:x1] += sl_t * w_loc
                w_acc[:, y0:y1, x0:x1] += w_loc

        sl_chw = np.clip(out_acc / np.maximum(w_acc, 1e-6), 0.0, x_chw[:3]).astype(np.float32)
        repass_count = 0
        t_rep0 = time.perf_counter()
        if bright_repass and ((h > tile) or (w > tile)):
            centers = _find_bright_seam_clusters(
                clean_hwc,
                coords,
                in_channels=self.in_channels,
                lin_hwc=lin_hwc,
                edge_margin_px=edge_margin_px,
                max_repass=max_repass,
            )
            if centers:
                ch_crop = max(128, (min(int(repass_crop), h) // 16) * 16)
                cw_crop = max(128, (min(int(repass_crop), w) // 16) * 16)
                rep_num = np.zeros((3, h, w), dtype=np.float32)
                rep_den = np.zeros((h, w), dtype=np.float32)
                rc_bs = max(1, min(len(centers), max(bs, 2)))
                rp_boxes = [
                    (cy, cx, ry0 := max(0, min(h - ch_crop, cy - ch_crop // 2)), ry0 + ch_crop, rx0 := max(0, min(w - cw_crop, cx - cw_crop // 2)), rx0 + cw_crop)
                    for cy, cx in centers
                ]
                for r_start in range(0, len(rp_boxes), rc_bs):
                    r_chunk = rp_boxes[r_start : r_start + rc_bs]
                    r_arr = np.empty((len(r_chunk), self.in_channels, ch_crop, cw_crop), dtype=np.float32)
                    for idx, (_, _, ry0, ry1, rx0, rx1) in enumerate(r_chunk):
                        r_arr[idx] = x_chw[:, ry0:ry1, rx0:rx1]
                    r_pred = self.session.run([self.output_name], {self.input_name: r_arr})[0]
                    for idx, (cy, cx, ry0, ry1, rx0, rx1) in enumerate(r_chunk):
                        crop_sl = np.clip(r_pred[idx], 0.0, x_chw[:3, ry0:ry1, rx0:rx1])
                        yy = np.arange(ry0, ry1, dtype=np.float32)[:, None]
                        xx = np.arange(rx0, rx1, dtype=np.float32)[None, :]
                        ext_up = max(float(cy - ry0) if ry0 > 0 else 0.5 * ch_crop, 1.0)
                        ext_dn = max(float(ry1 - 1 - cy) if ry1 < h else 0.5 * ch_crop, 1.0)
                        ext_lt = max(float(cx - rx0) if rx0 > 0 else 0.5 * cw_crop, 1.0)
                        ext_rt = max(float(rx1 - 1 - cx) if rx1 < w else 0.5 * cw_crop, 1.0)
                        r_norm = np.hypot(
                            np.where(yy < cy, (cy - yy) / ext_up, (yy - cy) / ext_dn),
                            np.where(xx < cx, (cx - xx) / ext_lt, (xx - cx) / ext_rt),
                        )
                        t_tuk = np.clip((r_norm - 0.42) / (0.95 - 0.42), 0.0, 1.0)
                        w_rad = (0.5 * (1.0 + np.cos(np.pi * t_tuk))).astype(np.float32)
                        rep_num[:, ry0:ry1, rx0:rx1] += crop_sl * w_rad[None, :, :]
                        rep_den[ry0:ry1, rx0:rx1] += w_rad
                        repass_count += 1
                touched = rep_den > 1e-5
                if touched.any():
                    w_eff = np.minimum(rep_den[touched], 1.0)
                    avg_rep = rep_num[:, touched] / np.maximum(rep_den[touched], 1e-6)
                    sl_chw[:, touched] = sl_chw[:, touched] * (1.0 - w_eff) + avg_rep * w_eff

        repass_time_s = float(time.perf_counter() - t_rep0) if repass_count > 0 else 0.0
        self.last_meta = {"repass_count": repass_count, "repass_time_s": repass_time_s}

        sl_hwc = np.moveaxis(sl_chw, 0, -1).astype(np.float32)
        stars_hwc = np.clip(clean_hwc[..., :3] - sl_hwc, 0.0, 1.0).astype(np.float32)
        if np.any(bad):
            sl_hwc[bad] = np.nan
            stars_hwc[bad] = np.nan
        return StarlessResult(
            starless=np.moveaxis(sl_hwc, -1, 0) if channels_first else sl_hwc,
            stars=np.moveaxis(stars_hwc, -1, 0) if channels_first else stars_hwc,
            used=True,
            device=self.device,
            reason=f"nafnet_onnx_{self.device}",
        )

    def separate_dual_range(
        self,
        lin_rgb: np.ndarray,
        *,
        tile: int = 768,
        overlap: int = 32,
        batch_size: int = 1,
        bright_repass: bool = True,
        starless_deep: bool = False,
        scnr_amount: float = 0.6,
        wavelet_hdr_mode: str = "auto",
        deep_stretch_delta_d_max: float | None = None,
        post_separation_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]]] = None,
    ) -> DualRangeSeparateResult:
        """Execute full AP-36b v3b Dual-Range separation, Anchor/Deep GHS, and Exact Unscreen."""
        from astrostack.hdr_wavelet import gamut_ceiling_wavelet_hdr
        from astrostack.stretch import auto_ghs_params, auto_ghs_stretch, scnr_green

        arr = np.asarray(lin_rgb, dtype=np.float32)
        ch_first = arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3
        hwc = np.moveaxis(arr, 0, -1) if ch_first else arr
        if hwc.ndim != 3 or hwc.shape[2] != 3:
            raise StackError(f"Expected (H, W, 3) or (3, H, W) linear RGB, got {arr.shape}")

        h, w, _ = hwc.shape
        pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16

        t0 = time.perf_counter()
        dom = calibrate_hdr_asinh_domain(hwc, softness=DEFAULT_ASINH_SOFTNESS, min_scale=200.0)
        inp_chw = build_6ch_dual_range_chw(hwc, dom)
        if pad_h or pad_w:
            inp_chw = np.pad(inp_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
        prep_6ch_s = float(time.perf_counter() - t0)

        t1 = time.perf_counter()
        sep_res = self.separate_tiled(
            inp_chw, tile=tile, overlap=overlap, batch_size=batch_size, bright_repass=bright_repass, lin_hwc=hwc
        )
        sep_tot_s = float(time.perf_counter() - t1)
        repass_s = float(self.last_meta.get("repass_time_s", 0.0))
        onnx_main_s = max(0.0, sep_tot_s - repass_s)
        sl_asinh = np.moveaxis(sep_res.starless, 0, -1)[:h, :w, :]
        sl_lin, st_lin = reconstruct_linear_conservation(hwc, sl_asinh, dom)
        sl_lin, n_repaired = radial_chroma_clamped_core_repair(sl_lin, hwc)
        if n_repaired > 0:
            st_lin = np.where(np.isfinite(hwc), hwc - sl_lin, np.nan).astype(np.float32)

        t_post0 = time.perf_counter()
        if post_separation_fn is not None:
            hwc, sl_lin, st_lin, post_meta = post_separation_fn(hwc, sl_lin, st_lin)
            self.last_meta["post_separation"] = dict(post_meta or {})
        post_sep_s = float(time.perf_counter() - t_post0) if post_separation_fn is not None else 0.0

        fin_pre = np.isfinite(hwc).all(axis=2)
        sky_rgb = np.array(
            [float(np.nanpercentile(hwc[::4, ::4, c], 20.0)) if fin_pre.any() else 0.0 for c in range(3)],
            dtype=np.float32,
        )
        pre_safe = np.where(fin_pre[..., None], hwc, sky_rgb[None, None, :]).astype(np.float32)
        pre_anchor = auto_ghs_params(pre_safe, snr_adaptive=True)
        sl_scnr = scnr_green(np.nan_to_num(sl_lin, nan=0.0), amount=scnr_amount, mode="max")
        sl_anchor_01 = np.clip(auto_ghs_stretch(sl_scnr, params=pre_anchor, snr_adaptive=True), 0.0, 1.0).astype(np.float32)

        t2 = time.perf_counter()
        if starless_deep:
            deep_kw = {}
            if deep_stretch_delta_d_max is not None:
                deep_kw["delta_d_max"] = float(deep_stretch_delta_d_max)
            deep_res = stretch_starless_deep(
                sl_scnr, pre_anchor, anchor_01_cache=sl_anchor_01, **deep_kw
            )
        else:
            deep_res = None
        deep_s = float(time.perf_counter() - t2) if starless_deep else 0.0
        sl_base_01 = deep_res.image if deep_res is not None else sl_anchor_01

        t3 = time.perf_counter()
        _stretched_ref = auto_ghs_stretch(pre_safe, params=pre_anchor, snr_adaptive=True)
        if str(wavelet_hdr_mode or "auto").strip().lower() == "off":
            orig_st_ref = np.clip(_stretched_ref, 0.0, 1.0).astype(np.float32)
        else:
            orig_hdr = gamut_ceiling_wavelet_hdr(_stretched_ref, auto_only=True)
            orig_st_ref = np.clip(orig_hdr.image, 0.0, 1.0).astype(np.float32)
        recomposed_01 = exact_unscreen_recompose(orig_st_ref, sl_anchor_01, sl_base_01, denom_floor=0.05)
        recompose_s = float(time.perf_counter() - t3)

        if not fin_pre.all():
            sl_base_01 = np.where(fin_pre[..., None], sl_base_01, np.nan).astype(np.float32)
            recomposed_01 = np.where(fin_pre[..., None], recomposed_01, np.nan).astype(np.float32)

        return DualRangeSeparateResult(
            starless_lin=np.moveaxis(sl_lin, -1, 0) if ch_first else sl_lin,
            stars_lin=np.moveaxis(st_lin, -1, 0) if ch_first else st_lin,
            starless_01=np.moveaxis(sl_base_01, -1, 0) if ch_first else sl_base_01,
            recomposed_01=np.moveaxis(recomposed_01, -1, 0) if ch_first else recomposed_01,
            deep_result=deep_res,
            repass_count=int(self.last_meta.get("repass_count", 0)),
            used=True,
            device=self.device,
            timings_s={
                "prep_6ch_s": round(prep_6ch_s, 4),
                "onnx_main_s": round(onnx_main_s, 4),
                "repass_s": round(repass_s, 4),
                "starless_deep_ghs_s": round(deep_s, 4),
                "recompose_s": round(recompose_s, 4),
                "post_separation_s": round(post_sep_s, 4),
                "total_s": round(prep_6ch_s + onnx_main_s + repass_s + post_sep_s + deep_s + recompose_s, 4),
            },
            repaired_stars=int(n_repaired),
        )


def separate_stars_nafnet(
    rgb: np.ndarray,
    *,
    enabled: bool = False,
    model_path: Optional[str | Path] = None,
    use_gpu: bool = True,
    use_tf32: int = 0,
    session: Any | None = None,
    fallback_fn: Optional[Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]] = None,
    tile: int = 768,
    overlap: int = 32,
    bright_repass: bool = True,
) -> StarlessResult:
    """Safe toggle entry point for AP-36b NAFNet starless separation."""
    arr = np.asarray(rgb, dtype=np.float32)
    if not enabled:
        return StarlessResult(
            starless=arr.copy(),
            stars=np.zeros_like(arr, dtype=np.float32),
            used=False,
            device="none",
            reason="disabled",
        )

    if session is not None or resolve_nafnet_starless_model_path(model_path) is not None:
        sep = NAFNetStarlessSeparator(model_path=model_path, use_gpu=use_gpu, use_tf32=use_tf32, session=session)
        ch_dim = arr.shape[0] if (arr.ndim == 3 and arr.shape[0] in (3, 6) and arr.shape[2] not in (3, 6)) else arr.shape[2]
        if sep.in_channels >= 6 and ch_dim == 3:
            res = sep.separate_dual_range(arr, tile=tile, overlap=overlap, bright_repass=bright_repass)
            return StarlessResult(
                starless=res.starless_lin,
                stars=res.stars_lin,
                used=True,
                device=sep.device,
                reason=f"nafnet_dual_range_{sep.device}",
            )
        return sep.separate_tiled(arr, tile=tile, overlap=overlap, bright_repass=bright_repass)

    if fallback_fn is not None:
        sl, st = fallback_fn(arr)
        return StarlessResult(
            starless=np.asarray(sl, dtype=np.float32),
            stars=np.asarray(st, dtype=np.float32),
            used=True,
            device="cpu-fallback",
            reason="NAFNET-FALLBACK-CLASSICAL",
        )

    raise StackError("NAFNet starless enabled but no ONNX checkpoint found (set ASTROSTACK_NAFNET_MODEL)")


def recompose_sparkling_stars(
    starless: np.ndarray,
    stars: np.ndarray,
    *,
    star_stretch: float = 0.85,
    core_tightness: float = 1.15,
    screen_mix: float = 0.75,
    saturation_boost: float = 1.08,
) -> np.ndarray:
    """Recompose ``starless`` background + ``stars`` layer into crisp sparkling stars."""
    sl = np.asarray(starless, dtype=np.float32)
    st = np.asarray(stars, dtype=np.float32)
    if sl.shape != st.shape:
        raise StackError(f"starless {sl.shape} and stars {st.shape} must match")
    ch_first = sl.ndim == 3 and sl.shape[0] == 3 and sl.shape[2] != 3
    sl_h = np.moveaxis(sl, 0, -1) if ch_first else sl
    st_h = np.moveaxis(st, 0, -1) if ch_first else st

    fin = np.isfinite(sl_h) & np.isfinite(st_h)
    b = np.clip(np.where(fin, sl_h, 0.0), 0.0, 1.0)
    s_raw = np.clip(np.where(fin, st_h, 0.0), 0.0, 1.0)
    lum_s = 0.2126 * s_raw[..., 0] + 0.7152 * s_raw[..., 1] + 0.0722 * s_raw[..., 2]
    tight = float(np.clip(core_tightness, 0.6, 2.0))
    scale_s = np.where(lum_s > 1e-5, np.power(np.maximum(lum_s, 1e-5), tight - 1.0), 1.0)
    s_shaped = np.clip(s_raw * scale_s[..., None] * np.float32(star_stretch), 0.0, 1.0)

    if abs(float(saturation_boost) - 1.0) > 1e-3:
        mu_s = np.mean(s_shaped, axis=-1, keepdims=True)
        s_shaped = np.clip(mu_s + (s_shaped - mu_s) * np.float32(saturation_boost), 0.0, 1.0)

    screen = 1.0 - (1.0 - b) * (1.0 - s_shaped)
    add_clip = np.clip(b + s_shaped, 0.0, 1.0)
    mix = float(np.clip(screen_mix, 0.0, 1.0))
    out_h = np.where(fin, mix * screen + (1.0 - mix) * add_clip, sl_h).astype(np.float32)
    return np.moveaxis(out_h, -1, 0) if ch_first else out_h
