"""AP-40: Light-weight (< 5 ms) AI Scene/Regime Classifier (Chronos D4 compliant).

Architecture (Research Card 167):
  - Input: in-RAM linear master RGB array `(H, W, 3)` or `(3, H, W)` (0 extra disk
    reads) plus optional session metadata (`FILTER`, `band`, `star_density`,
    `median_fwhm`).
  - Features: 26 scale- and ADU-invariant descriptors extracted on a deterministic
    6%-interior-cropped `nearest_280` thumbnail (preserving `sig_hp` without box-blur
    aliasing — 0/24 shift flips across `{0, 3, 7, 11}` px).
  - Model: `ModelA-MLP16` (`26 -> 16 (GELU) + Skip(26->4) -> 4`, ~492 params) with
    Temperature Scaling (`T = 2.70`), confidence floor (`tau = 0.62`), diagonal
    Mahalanobis distance gate (`d_lim = 3.20`), and OOD integrity gate (`ch_diff`,
    `snr_9999`, `star_pk`, Tier-2 G-channel check, `nan_frac <= 0.50`).
  - Conservative fallback: any failing OOD check, `conf < tau`, or `band` in
    `{"unknown", "mixed"}` maps strictly to ``UNCERTAIN`` (`nafnet_starless=False`
    when unpinned, leaving default pixels bit-identical).

All numerical kernels match ``rust/astrostack_core_rs/src/finish.rs``
(``ap40_extract_and_infer_rs``) within ``<= 1e-6``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np

CLASSES: tuple[str, ...] = (
    "HDR_CORE",
    "REFLECTION_CLUSTER",
    "FAINT_EMISSION_LP",
    "COMPACT_GALAXY_STARFIELD",
)
UNCERTAIN_CLASS = "UNCERTAIN"

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "ap40_regime_mlp16.json"

_GW = 40
_GH = 24
_LONG_SIDE = 280
_LUMA_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# Precomputed 40x24 quadratic design matrix for _fast_poly_bg
_yy_bg, _xx_bg = np.mgrid[0:_GH, 0:_GW]
_xn_bg = ((_xx_bg - _GW * 0.5) / (_GW * 0.5)).ravel().astype(np.float64)
_yn_bg = ((_yy_bg - _GH * 0.5) / (_GH * 0.5)).ravel().astype(np.float64)
_POLY_A = np.stack(
    [
        np.ones_like(_xn_bg),
        _xn_bg,
        _yn_bg,
        _xn_bg * _xn_bg,
        _yn_bg * _yn_bg,
        _xn_bg * _yn_bg,
    ],
    axis=-1,
).astype(np.float64)
_EYE6 = 1e-4 * np.eye(6, dtype=np.float64)


def _gauss_kernel_1d(sigma: float) -> np.ndarray:
    rad = int(math.ceil(3.0 * sigma))
    xs = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / sigma) ** 2)
    k /= np.sum(k)
    return k.astype(np.float32)


_K15 = _gauss_kernel_1d(1.5)
_K35 = _gauss_kernel_1d(3.5)
_K40 = _gauss_kernel_1d(4.0)
_K50 = _gauss_kernel_1d(5.0)


@dataclass(frozen=True)
class SceneClassification:
    """Immutable AP-40 prediction + routing policy + provenance record."""

    scene_class: str
    raw_class: str
    probs: dict[str, float]
    confidence: float
    d_ood: float
    integrity_ok: bool
    uncertain_reasons: tuple[str, ...]
    backend: str
    elapsed_ms: float
    features: tuple[float, ...]
    enable_nafnet_starless: bool
    wavelet_hdr_mode: str
    deep_stretch_delta_d_max: float
    decided_by: str
    model_version: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "scene_class": self.scene_class,
            "raw_class": self.raw_class,
            "probs": {k: round(float(v), 6) for k, v in self.probs.items()},
            "confidence": round(float(self.confidence), 6),
            "d_ood": round(float(self.d_ood), 4),
            "integrity_ok": bool(self.integrity_ok),
            "uncertain_reasons": list(self.uncertain_reasons),
            "backend": self.backend,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "enable_nafnet_starless": bool(self.enable_nafnet_starless),
            "wavelet_hdr_mode": self.wavelet_hdr_mode,
            "deep_stretch_delta_d_max": float(self.deep_stretch_delta_d_max),
            "decided_by": self.decided_by,
            "model_version": self.model_version,
        }


@lru_cache(maxsize=2)
def _load_frozen_model(path_str: str = "") -> dict[str, Any]:
    p = Path(path_str) if path_str else MODEL_PATH
    raw = json.loads(p.read_text(encoding="utf-8"))
    sd = raw["weights"]
    w1 = np.ascontiguousarray(sd["fc1.weight"], dtype=np.float32)
    b1 = np.ascontiguousarray(sd["fc1.bias"], dtype=np.float32)
    w2 = np.ascontiguousarray(sd["fc2.weight"], dtype=np.float32)
    b2 = np.ascontiguousarray(sd["fc2.bias"], dtype=np.float32)
    ws = np.ascontiguousarray(sd["skip.weight"], dtype=np.float32)
    bs = np.ascontiguousarray(sd["skip.bias"], dtype=np.float32)
    med = np.ascontiguousarray(raw["scaler_med"], dtype=np.float32)
    scale = np.ascontiguousarray(raw["scaler_scale"], dtype=np.float32)
    return {
        "version": str(raw.get("version", "ap40_mlp16_v1")),
        "classes": tuple(raw.get("classes", CLASSES)),
        "tau": float(raw.get("tau", 0.62)),
        "d_lim": float(raw.get("d_lim", 3.20)),
        "temperature": float(raw.get("temperature", 2.70)),
        "med": med,
        "scale": scale,
        "ws": ws,
        "ws_flat": np.ascontiguousarray(ws.ravel(), dtype=np.float32),
        "bs": bs,
        "w1": w1,
        "w1_flat": np.ascontiguousarray(w1.ravel(), dtype=np.float32),
        "b1": b1,
        "w2": w2,
        "w2_flat": np.ascontiguousarray(w2.ravel(), dtype=np.float32),
        "b2": b2,
    }


def _band_flags(filt_raw: str) -> tuple[float, float]:
    s = (filt_raw or "").strip().upper()
    if any(
        k in s
        for k in ("LP", "DUAL", "DUO", "L-EXTREME", "L-ENHANCE", "ALP-T", "SV220", "CLS", "LPRO", "HA", "OIII")
    ):
        return 1.0, 0.0
    if any(k in s for k in ("IRCUT", "IR-CUT", "UVIR", "UV/IR", "CLEAR", "LUM")):
        return 0.0, 1.0
    return 0.0, 0.0


def _gauss_sep_2d(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    h, w = img.shape
    r = (k.size - 1) // 2
    pw = np.pad(img, ((0, 0), (r, r)), mode="edge")
    tmp = np.zeros_like(img, dtype=np.float32)
    for i in range(k.size):
        tmp += k[i] * pw[:, i : i + w]
    ph = np.pad(tmp, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(k.size):
        out += k[i] * ph[i : i + h, :]
    return out


def _median5x5_2d(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    p = np.pad(img, ((2, 2), (2, 2)), mode="edge")
    slices = [p[dy : dy + h, dx : dx + w] for dy in range(5) for dx in range(5)]
    return np.partition(np.stack(slices, axis=0), 12, axis=0)[12]


def _box_area_2d(img: np.ndarray, tw: int, th: int) -> np.ndarray:
    sh, sw = img.shape
    y0s = np.array([(r * sh) // th for r in range(th)])[:, None]
    y1s = np.array([max((r * sh) // th + 1, ((r + 1) * sh) // th) for r in range(th)])[:, None]
    x0s = np.array([(c * sw) // tw for c in range(tw)])[None, :]
    x1s = np.array([max((c * sw) // tw + 1, ((c + 1) * sw) // tw) for c in range(tw)])[None, :]
    cs = np.pad(img.astype(np.float64), ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    sums = cs[y1s, x1s] - cs[y0s, x1s] - cs[y1s, x0s] + cs[y0s, x0s]
    return (sums / ((y1s - y0s) * (x1s - x0s))).astype(np.float32)


def _bilinear_2d(img: np.ndarray, tw: int, th: int) -> np.ndarray:
    sh, sw = img.shape
    ys = np.clip((np.arange(th, dtype=np.float64) + 0.5) * sh / th - 0.5, 0.0, sh - 1.0)
    xs = np.clip((np.arange(tw, dtype=np.float64) + 0.5) * sw / tw - 0.5, 0.0, sw - 1.0)
    y0 = np.floor(ys).astype(np.int32)
    y1 = np.minimum(y0 + 1, sh - 1)
    wy = (ys - y0).astype(np.float32)[:, None]
    x0 = np.floor(xs).astype(np.int32)
    x1 = np.minimum(x0 + 1, sw - 1)
    wx = (xs - x0).astype(np.float32)[None, :]
    v0 = (1.0 - wx) * img[y0[:, None], x0[None, :]] + wx * img[y0[:, None], x1[None, :]]
    v1 = (1.0 - wx) * img[y1[:, None], x0[None, :]] + wx * img[y1[:, None], x1[None, :]]
    return ((1.0 - wy) * v0 + wy * v1).astype(np.float32)


def _part_qs(a: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    n = a.size
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, a
    k0 = n // 2
    k1 = max(k0, min(n - 1, int(0.95 * n)))
    k2 = max(k1, min(n - 1, int(0.999 * n)))
    k3 = max(k2, min(n - 1, int(0.9999 * n)))
    p = np.partition(a, (k0, k1, k2, k3))
    return float(p[k0]), float(p[k1]), float(p[k2]), float(p[k3]), p


def _fast_poly_bg(lum_raw: np.ndarray) -> np.ndarray:
    th, tw = lum_raw.shape
    sm = _box_area_2d(lum_raw, _GW, _GH)
    z = sm.ravel().astype(np.float64)
    k1 = int(0.65 * z.size)
    q65 = float(np.partition(z, k1)[k1])
    keep = z <= q65
    if int(np.count_nonzero(keep)) < 12:
        return np.full((th, tw), float(np.median(z)), dtype=np.float32)
    ak = _POLY_A[keep]
    coef = np.linalg.solve(ak.T @ ak + _EYE6, ak.T @ z[keep])
    res = z - _POLY_A @ coef
    k2 = int(0.75 * res.size)
    keep2 = res <= float(np.partition(res, k2)[k2])
    if int(np.count_nonzero(keep2)) >= 12:
        a2 = _POLY_A[keep2]
        coef = np.linalg.solve(a2.T @ a2 + _EYE6, a2.T @ z[keep2])
    bg_sm = (_POLY_A @ coef).reshape(_GH, _GW).astype(np.float32)
    return _bilinear_2d(bg_sm, tw, th)


def _cc8_largest_stats(mask: np.ndarray) -> tuple[int, int, int]:
    """Exact 8-connected components returning (max_area, bbox_w, bbox_h) for first max in row-major."""
    import cv2

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8, copy=False), connectivity=8)
    if n_lbl <= 1:
        return 0, 0, 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx_max = int(np.argmax(areas))
    return (
        int(areas[idx_max]),
        int(stats[1 + idx_max, cv2.CC_STAT_WIDTH]),
        int(stats[1 + idx_max, cv2.CC_STAT_HEIGHT]),
    )


def _infer_mlp16_py(features: np.ndarray, mdl: dict[str, Any]) -> tuple[np.ndarray, float]:
    s_safe = np.where(np.abs(mdl["scale"]) > 1e-12, mdl["scale"].astype(np.float64), 1e-12)
    x = np.clip((features.astype(np.float64) - mdl["med"].astype(np.float64)) / s_safe, -8.0, 8.0)
    d_ood = float(np.sqrt(np.mean(x * x)))
    h = mdl["w1"].astype(np.float64) @ x + mdl["b1"].astype(np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    h_gelu = 0.5 * h * (1.0 + np.array([math.erf(val * inv_sqrt2) for val in h], dtype=np.float64))
    z = (mdl["ws"].astype(np.float64) @ x + mdl["bs"].astype(np.float64)) + 0.5 * (
        mdl["w2"].astype(np.float64) @ h_gelu + mdl["b2"].astype(np.float64)
    )
    zz = z / max(float(mdl["temperature"]), 1e-6)
    ex = np.exp(zz - np.max(zz))
    probs = (ex / np.sum(ex)).astype(np.float32)
    return probs, d_ood


def _extract_and_infer_python(
    hwc: np.ndarray,
    is_lp: float,
    is_bb: float,
    star_density: float | None,
    median_fwhm: float,
    mdl: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float, bool, float, float, float, float]:
    h, w = hwc.shape[:2]
    y0 = int(round(0.06 * h)) if h >= 64 else 0
    x0 = int(round(0.06 * w)) if w >= 64 else 0
    y1 = min(h, max(y0 + 1, h - y0))
    x1 = min(w, max(x0 + 1, w - x0))
    crop = hwc[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    max_dim = max(ch, cw)
    if max_dim <= _LONG_SIDE:
        th, tw = ch, cw
        thumb = np.array(crop, dtype=np.float32, copy=True)
    else:
        s = float(_LONG_SIDE) / float(max_dim)
        tw = max(16, int(round(cw * s)))
        th = max(16, int(round(ch * s)))
        ys = np.minimum(ch - 1, (np.arange(th) * ch) // th)
        xs = np.minimum(cw - 1, (np.arange(tw) * cw) // tw)
        thumb = np.asarray(crop[ys[:, None], xs], dtype=np.float32)

    lum_raw = (thumb[..., 0] * 0.2126 + thumb[..., 1] * 0.7152 + thumb[..., 2] * 0.0722).astype(np.float32)
    fin = np.isfinite(lum_raw) & np.all(np.isfinite(thumb), axis=-1)
    nan_frac = 1.0 - float(np.mean(fin))
    if nan_frac > 0.5 or not fin.any():
        zero_vec = np.zeros(26, dtype=np.float32)
        probs, d_ood = _infer_mlp16_py(zero_vec, mdl)
        return zero_vec, probs, d_ood, False, 0.0, 0.0, 0.0, nan_frac

    if not fin.all():
        med_ok = float(np.median(lum_raw[fin]))
        thumb = np.where(fin[:, :, None], thumb, np.float32(med_ok))
        lum_raw = np.where(fin, lum_raw, np.float32(med_ok))

    sub_rgb = thumb[::4, ::4]
    ch_diff = float(np.max(np.abs(sub_rgb[..., 0] - sub_rgb[..., 1])) + np.max(np.abs(sub_rgb[..., 2] - sub_rgb[..., 1])))

    bg = _fast_poly_bg(lum_raw)
    lum_flat = lum_raw - bg

    g15 = _gauss_sep_2d(lum_flat, _K15)
    hp = lum_flat - g15
    hp_sub = hp.ravel()[::4]
    hp_m = float(np.partition(hp_sub, hp_sub.size // 2)[hp_sub.size // 2])
    sig_hp = max(1.4826 * float(np.partition(np.abs(hp_sub - hp_m), hp_sub.size // 2)[hp_sub.size // 2]), 1e-9)

    med_h = _median5x5_2d(lum_flat)
    hp_star = lum_flat - med_h
    med_q = _box_area_2d(med_h, max(8, tw // 4), max(8, th // 4))
    bg20 = _bilinear_2d(_gauss_sep_2d(med_q, _K50), tw, th)
    diff_bgsub = med_h - bg20

    dh_m0, d_poly95, _, _, dh_p = _part_qs(med_h.ravel()[::4])
    dh_low = dh_p[: max(1, dh_p.size // 2)]
    sig_df = max(
        1.4826 * float(np.partition(np.abs(dh_low - float(np.mean(dh_low))), dh_low.size // 2)[dh_low.size // 2])
        if dh_low.size >= 16
        else sig_hp * 0.35,
        sig_hp * 0.25,
        1e-9,
    )

    b0_f, q95, q999, q9999, _ = _part_qs(lum_flat.ravel()[::2])
    snr_9999 = max((q9999 - b0_f) / sig_hp, 0.0)
    snr_999 = max((q999 - b0_f) / sig_hp, 0.0)
    tail_conc = max(q999 - q95, 0.0) / max(q999 - b0_f, sig_hp)

    n_star6 = int(np.count_nonzero(hp_star > (6.0 * sig_hp)))
    star_pk = float(n_star6 / max(th * tw, 1))
    is_valid = bool((ch_diff > 1e-5) and (snr_9999 >= 30.0) and (star_pk >= 0.0006))
    if (ch_diff > 1e-5) and (not is_valid) and min(ch, cw) >= 128:
        g2 = crop[::2, ::2, 1]
        g2_sub = g2[::4, ::4]
        g2_sub_fin = g2_sub[np.isfinite(g2_sub)]
        g2_fin = g2[np.isfinite(g2)]
        if g2_sub_fin.size > 0 and g2_fin.size > 0:
            g2m = float(np.median(g2_sub_fin))
            g2max = float(np.max(g2_fin))
            is_valid = bool((g2max / max(abs(g2m), 1e-6)) >= 2.2 or ((abs(g2m) < 50.0) and ((g2max - g2m) / sig_hp) >= 35.0))

    d0, dq95, dq999, dq9999, _ = _part_qs(diff_bgsub.ravel()[::2])
    diff_9999 = max((dq9999 - d0) / sig_df, 0.0)
    diff_999 = max((dq999 - d0) / sig_df, 0.0)
    diff_95 = max(max((dq95 - d0) / sig_df, 0.0), max(d_poly95 - dh_m0, 0.0) / sig_df)

    tot_pos = max(float(np.sum(np.maximum(lum_flat, 0.0), dtype=np.float64)), 1e-6)
    hp_flux_frac = float(np.clip(float(np.sum(np.maximum(hp_star, 0.0), dtype=np.float64)) / tot_pos, 0.0, 1.0))

    d_snr_map = np.maximum(diff_bgsub - np.float32(d0), np.float32(0.0)) / np.float32(sig_df)
    core_diff_20sig = float(np.mean(d_snr_map >= 20.0))
    max_area, bw_c, bh_c = _cc8_largest_stats((d_snr_map >= 15.0).astype(np.uint8))
    if max_area > 0:
        largest_cc_frac = float(max_area / max(th * tw, 1))
        compactness = float(max_area / float(max(bw_c, 1) * max(bh_c, 1)))
    else:
        largest_cc_frac = 0.0
        compactness = 0.0

    n_star_peaks_pct = float(np.mean(hp_star > (8.0 * sig_hp)) * 100.0)

    py, px = np.unravel_index(int(np.argmax(med_h)), med_h.shape)
    yy, xx = np.ogrid[:th, :tw]
    rr_int = np.hypot(yy - py, xx - px).astype(np.int32)
    rmax = max(int(0.40 * min(th, tw)), 4)
    in_w = rr_int <= rmax
    rad_hist = np.bincount(rr_int[in_w], weights=np.maximum(diff_bgsub[in_w], 0.0), minlength=rmax + 1)
    tot_r = float(np.sum(rad_hist))
    if tot_r > 1e-9:
        cs = np.cumsum(rad_hist)
        r20 = float(np.searchsorted(cs, 0.20 * tot_r))
        r80 = max(float(np.searchsorted(cs, 0.80 * tot_r)), 1.0)
        radial_r20_r80 = float(r20 / r80)
    else:
        radial_r20_r80 = 0.25

    g35 = _gauss_sep_2d(lum_flat, _K35)
    g8 = _bilinear_2d(_gauss_sep_2d(_box_area_2d(lum_flat, max(8, tw // 2), max(8, th // 2)), _K40), tw, th)
    dog_fine = float(np.std(hp.ravel()[::4].astype(np.float64)) / sig_hp)
    dog_mid = float(np.std((g15 - g35).ravel()[::4].astype(np.float64)) / sig_hp)
    dog_broad = float(np.std((g35 - g8).ravel()[::4].astype(np.float64)) / sig_hp)
    dog_mottle = float(np.std((g8 - bg20).ravel()[::4].astype(np.float64)) / sig_hp)
    mid_to_broad = float(dog_mid / max(dog_broad + dog_mottle, 1e-6))

    active_diff_4 = float(np.mean(d_snr_map >= 4.0))
    active_star_20 = float(np.mean((lum_flat - np.float32(b0_f)) > (20.0 * sig_hp)))

    hw_c, hh_c = max(8, tw // 2), max(8, th // 2)
    c_sm = np.stack([_box_area_2d(thumb[..., c], hw_c, hh_c) for c in range(3)], axis=-1)
    med_rgb = np.stack([_median5x5_2d(c_sm[..., c]) for c in range(3)], axis=-1)
    flat_r = med_rgb.reshape(-1, 3)[::2]
    sky_rgb = np.partition(flat_r, flat_r.shape[0] // 4, axis=0)[flat_r.shape[0] // 4].astype(np.float32)
    rel_rgb = med_rgb - sky_rgb[None, None, :]
    d_snr_c = d_snr_map[::2, ::2][:hh_c, :hw_c]

    m_sig = d_snr_c >= 3.0
    if np.count_nonzero(m_sig) >= 4:
        pts_m = rel_rgb[m_sig]
        r_m, g_m, b_m = np.median(pts_m, axis=0).tolist()
        rg_diff = float(np.clip(r_m / max(abs(g_m), sig_df), -2.0, 6.0))
        bg_diff = float(np.clip(b_m / max(abs(g_m), sig_df), -2.0, 6.0))
        rb_halo = (b_m - r_m) / max(abs(r_m) + abs(b_m) + abs(g_m), sig_df)
    else:
        rg_diff, bg_diff, rb_halo = 1.0, 1.0, 0.0

    m_all_act = d_snr_c >= 1.5
    if np.count_nonzero(m_all_act) >= 8 and np.count_nonzero(m_sig) >= 4:
        pts_a = rel_rgb[m_all_act]
        r_a, g_a, b_a = np.median(pts_a, axis=0).tolist()
        rb_base = (b_a - r_a) / max(abs(r_a) + abs(b_a) + abs(g_a), sig_df)
        rb_contrast = float(np.clip(rb_halo - rb_base, -2.0, 2.0))
    else:
        rb_contrast = float(np.clip(rb_halo, -2.0, 2.0))

    sd_val = float(n_star6 / max((h * w) / 1e6, 0.1)) if star_density is None else float(star_density)

    vec = np.array(
        [
            math.log1p(snr_9999),
            math.log1p(snr_999),
            math.log1p(diff_9999),
            math.log1p(diff_999),
            math.log1p(diff_95),
            tail_conc,
            hp_flux_frac,
            core_diff_20sig,
            largest_cc_frac,
            n_star_peaks_pct,
            compactness,
            radial_r20_r80,
            math.log1p(max(dog_fine, 0.0)),
            math.log1p(max(dog_mid, 0.0)),
            math.log1p(max(dog_broad, 0.0)),
            math.log1p(max(dog_mottle, 0.0)),
            float(np.clip(mid_to_broad, 0.0, 10.0)),
            active_diff_4,
            active_star_20,
            rg_diff,
            bg_diff,
            rb_contrast,
            is_lp,
            is_bb,
            math.log1p(max(sd_val, 0.0)),
            math.log1p(max(float(median_fwhm), 0.0)),
        ],
        dtype=np.float32,
    )
    vec = np.nan_to_num(vec, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    probs, d_ood = _infer_mlp16_py(vec, mdl)
    return vec, probs, d_ood, is_valid, snr_9999, star_pk, ch_diff, nan_frac


def _get_rust_ap40():
    try:
        from astrostack_core_rs import get_finish_rust

        rs = get_finish_rust()
        if rs is not None and hasattr(rs, "ap40_extract_and_infer_rs"):
            return rs
    except Exception:
        pass
    return None


def _routing_for_class(scene_cls: str) -> tuple[bool, str, float]:
    """Map predicted SceneClass -> (enable_nafnet_starless, wavelet_hdr_mode, deep_stretch_delta_d_max)."""
    if scene_cls == "HDR_CORE":
        return True, "auto", 2.5
    if scene_cls == "REFLECTION_CLUSTER":
        return True, "off", 1.5
    if scene_cls == "FAINT_EMISSION_LP":
        return True, "off", 3.5
    if scene_cls == "COMPACT_GALAXY_STARFIELD":
        # M31 / M87 / M33 / C6: keep NAFNet OFF conservatively; decouple Wavelet HDR via should_engage_wavelet_hdr
        return False, "auto", 0.0
    return False, "auto", 2.5


def ap40_header_cards(sc: SceneClassification) -> dict[str, tuple[Any, str]]:
    """Return FITS header cards (`AP40CLS`, `AP40CONF`, `AP40MOD`) for provenance."""
    return {
        "AP40CLS": (str(sc.scene_class)[:68], "AP-40 scene regime classification"),
        "AP40CONF": (round(float(sc.confidence), 4), "AP-40 calibrated top-class probability"),
        "AP40MOD": (str(sc.model_version)[:68], "AP-40 scene classifier model version"),
    }


def classify_scene(
    master_rgb: np.ndarray,
    *,
    filt: str = "",
    band: str | None = None,
    regime: Mapping[str, Any] | None = None,
    star_density: float | None = None,
    median_fwhm: float | None = None,
) -> SceneClassification:
    """Classify an in-RAM linear master RGB `(H,W,3)` / `(3,H,W)` into an AP-40 SceneClass."""
    t0 = time.perf_counter()
    mdl = _load_frozen_model()

    r_info = dict(regime or {})
    r_filters = list(r_info.get("filters") or []) if r_info else []
    eff_filt = filt or (", ".join(str(x) for x in r_filters) if r_filters else "")
    if band is not None:
        eff_band = band
    elif r_info:
        r_band = str(r_info.get("band") or "").lower()
        eff_band = r_band if (r_band == "mixed" or r_filters) else None
    else:
        eff_band = None
    eff_density = star_density if star_density is not None else r_info.get("star_density_per_mpx")
    eff_fwhm = float(median_fwhm) if median_fwhm is not None else 3.5
    is_lp, is_bb = _band_flags(eff_filt)

    arr = np.asarray(master_rgb, dtype=np.float32)
    if arr.ndim == 3 and ((arr.shape[0] == 3 and arr.shape[2] != 3) or arr.shape[2] == 3):
        rust_in = arr
        hwc = np.moveaxis(arr, 0, -1) if (arr.shape[0] == 3 and arr.shape[2] != 3) else arr
    elif arr.ndim == 2:
        hwc = np.stack([arr, arr, arr], axis=-1)
        rust_in = hwc
    else:
        raise ValueError(f"classify_scene expects (H, W, 3), (3, H, W), or (H, W), got {arr.shape}")

    rs = _get_rust_ap40()
    if rs is not None:
        sd_arg = float(eff_density) if eff_density is not None else -1.0
        vec_l, probs_l, d_ood, is_valid, snr_9999, star_pk, ch_diff, nan_frac = rs.ap40_extract_and_infer_rs(
            rust_in,
            float(is_lp),
            float(is_bb),
            sd_arg,
            eff_fwhm,
            mdl["med"],
            mdl["scale"],
            mdl["ws_flat"],
            mdl["bs"],
            mdl["w1_flat"],
            mdl["b1"],
            mdl["w2_flat"],
            mdl["b2"],
            float(mdl["temperature"]),
        )
        vec = np.asarray(vec_l, dtype=np.float32)
        probs = np.asarray(probs_l, dtype=np.float32)
        backend = "rust"
    else:
        sd_arg_py = float(eff_density) if eff_density is not None else None
        vec, probs, d_ood, is_valid, snr_9999, star_pk, ch_diff, nan_frac = _extract_and_infer_python(
            hwc, float(is_lp), float(is_bb), sd_arg_py, eff_fwhm, mdl
        )
        backend = "python"

    classes = mdl["classes"]
    prob_map = {classes[i]: float(probs[i]) for i in range(4)}
    top_idx = int(np.argmax(probs))
    raw_cls = classes[top_idx]
    conf = float(probs[top_idx])

    reasons: list[str] = []
    if nan_frac > 0.5:
        reasons.append(f"nan_fraction={nan_frac:.3f}>0.50")
    if not is_valid:
        reasons.append(
            f"integrity_fail(ch_diff={ch_diff:.2e},snr9999={snr_9999:.1f},star_pk={star_pk:.5f})"
        )
    if float(d_ood) > float(mdl["d_lim"]):
        reasons.append(f"d_ood={d_ood:.2f}>{mdl['d_lim']:.2f}")
    if conf < float(mdl["tau"]):
        reasons.append(f"confidence={conf:.3f}<tau({mdl['tau']:.2f})")
    if eff_band is not None and str(eff_band).lower() in {"unknown", "mixed"}:
        reasons.append(f"band={eff_band}")

    if reasons:
        scene_cls = UNCERTAIN_CLASS
        decided_by = "ap40:uncertain-fallback"
    else:
        scene_cls = raw_cls
        decided_by = f"ap40:{scene_cls}@conf={conf:.2f}"

    enable_sl, hdr_mode, d_max = _routing_for_class(scene_cls)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SceneClassification(
        scene_class=scene_cls,
        raw_class=raw_cls,
        probs=prob_map,
        confidence=conf,
        d_ood=float(d_ood),
        integrity_ok=bool(is_valid),
        uncertain_reasons=tuple(reasons),
        backend=backend,
        elapsed_ms=float(elapsed_ms),
        features=tuple(float(v) for v in vec),
        enable_nafnet_starless=enable_sl,
        wavelet_hdr_mode=hdr_mode,
        deep_stretch_delta_d_max=d_max,
        decided_by=decided_by,
        model_version=mdl["version"],
    )
