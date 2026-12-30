"""Run AP-42 Head-to-Head Lab: Current `v3c.1-ap41-gpu` vs `finish_lab_v2` across 6 masters + 7 lossless PNGs."""
from __future__ import annotations

import json
import math
import os
import shutil
import time
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image, ImageDraw, ImageFont

import astrostack.ai.nafnet_starless as ns_mod
import astrostack.ai.spatial_deconv as sd_mod
from astrostack.integration.services import ServiceOptions, apply_services
from astrostack.qc.beauty_metrics import measure_master, star_positions_of
from finish_v2 import run_finish_lab_v2

warnings.filterwarnings("ignore")

LAB_ROOT = Path(r"D:\tapcode\finish_lab_ap42")
OUT_DIR = LAB_ROOT / "outputs"
WORK_TMP = Path(r"D:\tmp\finish_lab_ap42_work")

TARGETS = [
    {
        "key": "m42",
        "label": "M 42",
        "path": Path(r"D:\tapcode\datasets\astro_masters\M42_master_v3.fits"),
        "exp_s": 3780.0,
        "regime": None,
        "scene_cls": "HDR_CORE",
        "use_nafnet": True,
        "problem_roi": ("BOT EDGE + SKY 1:1", "bot_center"),
    },
    {
        "key": "m45",
        "label": "M 45",
        "path": Path(r"D:\tapcode\datasets\astro_masters\M45_master_v3.fits"),
        "exp_s": 1600.0,
        "regime": None,
        "scene_cls": "REFLECTION_CLUSTER",
        "use_nafnet": True,
        "problem_roi": ("LEFT SKY / MEROPE 1:1", "left_mid"),
    },
    {
        "key": "ngc7293",
        "label": "NGC 7293 (LP)",
        "path": Path(r"D:\tapcode\datasets\astro_masters\ngc7293_825_star_2key.fits"),
        "exp_s": 8250.0,
        "regime": {"filters": ["LP"], "band": "narrowband"},
        "scene_cls": "FAINT_EMISSION_LP",
        "use_nafnet": True,
        "problem_roi": ("TOP EDGE / SKY 1:1", "top_left"),
    },
    {
        "key": "m87",
        "label": "M 87",
        "path": Path(r"D:\tapcode\datasets\astro_masters\M87_master_v3.fits"),
        "exp_s": 3330.0,
        "regime": None,
        "scene_cls": "COMPACT_GALAXY_STARFIELD",
        "use_nafnet": False,
        "problem_roi": ("BOT EDGE / MOTTLE 1:1", "bot_center"),
    },
    {
        "key": "c34",
        "label": "C34_LP",
        "path": Path(r"D:\tmp\audit_5objects\after_fix\C34_LP_work.fits"),
        "exp_s": 2730.0,
        "regime": None,
        "scene_cls": "FAINT_EMISSION_LP",
        "use_nafnet": True,
        "problem_roi": ("CORNER BR / SKY 1:1", "corner_br"),
    },
    {
        "key": "ngc7023",
        "label": "NGC 7023",
        "path": Path(r"D:\tapcode\datasets\astro_masters\ngc7023_821_fused_kappa_star.fits"),
        "exp_s": 16420.0,
        "regime": {"filters": ["IRCUT"], "band": "broadband"},
        "scene_cls": "REFLECTION_CLUSTER",
        "use_nafnet": True,
        "problem_roi": ("DUST & CORNER TL 1:1", "corner_tl"),
    },
    {
        "key": "m31",
        "label": "M 31",
        "path": Path(r"D:\tapcode\datasets\astro_masters_cloud\M_31_1548x10sec_T40degC_2026-07-23.fit"),
        "exp_s": 15480.0,
        "regime": None,
        "scene_cls": "COMPACT_GALAXY_STARFIELD",
        "use_nafnet": False,
        "problem_roi": ("OUTER HALO / LEFT 1:1", "left_mid"),
    },
]


def to_hwc(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[2] != 3:
        a = np.moveaxis(a, 0, -1)
    return np.ascontiguousarray(a, dtype=np.float32)


def find_crop_box(full_hwc: np.ndarray, sub_hwc: np.ndarray) -> tuple[int, int, int, int]:
    hf, wf, _ = full_hwc.shape
    hs, ws, _ = sub_hwc.shape
    if (hs, ws) == (hf, wf):
        return 0, hf, 0, wf
    fg = np.nan_to_num(full_hwc[..., 1], nan=0.0).astype(np.float32)
    sg = np.nan_to_num(sub_hwc[..., 1], nan=0.0).astype(np.float32)
    s4 = cv2.resize(sg, (max(32, ws // 4), max(32, hs // 4)), interpolation=cv2.INTER_AREA)
    f4 = cv2.resize(fg, (max(32, wf // 4), max(32, hf // 4)), interpolation=cv2.INTER_AREA)
    th, tw = max(16, int(s4.shape[0] * 0.7)), max(16, int(s4.shape[1] * 0.7))
    ty0, tx0 = (s4.shape[0] - th) // 2, (s4.shape[1] - tw) // 2
    _, _, _, ml = cv2.minMaxLoc(cv2.matchTemplate(f4, s4[ty0 : ty0 + th, tx0 : tx0 + tw], cv2.TM_CCOEFF_NORMED))
    ey = max(0, min(hf - hs, (ml[1] - ty0) * 4))
    ex = max(0, min(wf - ws, (ml[0] - tx0) * 4))
    ph, pw = min(240, hs // 2), min(240, ws // 2)
    cy, cx = (hs - ph) // 2, (ws - pw) // 2
    tpl = sg[cy : cy + ph, cx : cx + pw]
    tz = tpl - np.mean(tpl)
    best_s, best_yx = 1e30, (ey, ex)
    for dy in range(max(0, ey - 8), min(hf - hs, ey + 8) + 1):
        for dx in range(max(0, ex - 8), min(wf - ws, ex + 8) + 1):
            c = fg[dy + cy : dy + cy + ph, dx + cx : dx + cx + pw]
            err = float(np.mean(np.abs((c - np.mean(c)) - tz)))
            if err < best_s:
                best_s, best_yx = err, (dy, dx)
    return best_yx[0], best_yx[0] + hs, best_yx[1], best_yx[1] + ws


def measure_all_axes(
    lin_hwc: np.ndarray,
    disp_01: np.ndarray,
    pts_pinned: list[tuple[float, float]],
    exp_s: float,
) -> dict[str, Any]:
    """Measure full beauty_metrics on linear output + display-domain bg, mottle_30_200, black_clip, clip99."""
    lin_hwc = to_hwc(lin_hwc)
    disp_01 = np.clip(to_hwc(disp_01), 0.0, 1.0)
    ceil_lin = 1.0 if float(np.nanmax(lin_hwc)) <= 5.0 else 65535.0
    bm_lin = measure_master(lin_hwc, exposure_s=exp_s, ceiling=ceil_lin, star_positions=pts_pinned)
    bm_01 = measure_master(disp_01, exposure_s=exp_s, ceiling=1.0, star_positions=pts_pinned)

    fin = np.isfinite(disp_01).all(axis=2)
    lum = (0.2126 * disp_01[..., 0] + 0.7152 * disp_01[..., 1] + 0.0722 * disp_01[..., 2]).astype(np.float32)
    h, w = lum.shape
    sub = lum[h // 10 : (9 * h) // 10, w // 10 : (9 * w) // 10]
    sub_rgb = disp_01[h // 10 : (9 * h) // 10, w // 10 : (9 * w) // 10, :]
    bg_med = float(np.median(sub))
    bg_p20 = float(np.percentile(sub, 20.0))

    # 30-200 px mottle (64x64 blocks across P10..P45 background)
    bs = 64
    bh, bw = sub.shape[0] // bs, sub.shape[1] // bs
    mottle_lum_01 = 0.0
    mottle_chr_01 = 0.0
    if bh >= 3 and bw >= 3:
        bl = sub[: bh * bs, : bw * bs].reshape(bh, bs, bw, bs).transpose(0, 2, 1, 3).reshape(bh * bw, bs * bs)
        b_med = np.median(bl, axis=1)
        q10, q45 = np.percentile(b_med, [10.0, 45.0])
        bg_m = (b_med >= q10) & (b_med <= q45)
        if np.count_nonzero(bg_m) >= 6:
            mottle_lum_01 = float(np.std(b_med[bg_m]))
            rg = (sub_rgb[: bh * bs, : bw * bs, 0] - sub_rgb[: bh * bs, : bw * bs, 1]).reshape(bh, bs, bw, bs).transpose(0, 2, 1, 3).reshape(bh * bw, bs * bs)
            bg_c = (sub_rgb[: bh * bs, : bw * bs, 2] - sub_rgb[: bh * bs, : bw * bs, 1]).reshape(bh, bs, bw, bs).transpose(0, 2, 1, 3).reshape(bh * bw, bs * bs)
            mottle_chr_01 = float(math.hypot(np.std(np.median(rg, axis=1)[bg_m]), np.std(np.median(bg_c, axis=1)[bg_m])))

    # Edge chroma check (bot48, top48)
    def _edge_d(slc):
        sl_l = 0.2126 * slc[..., 0] + 0.7152 * slc[..., 1] + 0.0722 * slc[..., 2]
        cut = np.percentile(sl_l, 45.0)
        ms = [float(np.median(slc[..., c][sl_l <= cut])) for c in range(3)]
        return round(max(abs(ms[0] - ms[1]), abs(ms[2] - ms[1])) * 100.0, 4)

    black_lt_001_pct = round(100.0 * float(np.mean(lum[fin] < 0.01)), 4)
    clip99_pct = round(100.0 * float(np.mean(np.max(disp_01[fin], axis=1) >= 0.99)), 5)

    return {
        "delta_e_sky_lin": round(float(bm_lin.delta_e_sky), 4),
        "bg_gradient_pct_lin": round(float(bm_lin.bg_gradient_pct), 4),
        "delta_e_sky_01": round(float(bm_01.delta_e_sky), 4),
        "bg_gradient_pct_01": round(float(bm_01.bg_gradient_pct), 4),
        "mottle_30_200_lum_pct": round(100.0 * mottle_lum_01, 4),
        "mottle_30_200_chroma_pct": round(100.0 * mottle_chr_01, 4),
        "edge_top48_chroma_pct": _edge_d(disp_01[:48, :, :]),
        "edge_bot48_chroma_pct": _edge_d(disp_01[-48:, :, :]),
        "bg_median": round(bg_med, 5),
        "bg_p20": round(bg_p20, 5),
        "black_clip_lt_001_pct": black_lt_001_pct,
        "clip99_pct": clip99_pct,
        "fwhm_px_lin": round(float(bm_lin.fwhm_px), 3) if np.isfinite(bm_lin.fwhm_px) else None,
        "elongation_lin": round(float(bm_lin.elongation), 3) if np.isfinite(bm_lin.elongation) else None,
        "fwhm_px_01": round(float(bm_01.fwhm_px), 3) if np.isfinite(bm_01.fwhm_px) else None,
        "elongation_01": round(float(bm_01.elongation), 3) if np.isfinite(bm_01.elongation) else None,
        "n_stars_lin": int(bm_lin.n_stars),
    }


def measure_round10_diagnostics(
    key: str,
    new_lin: np.ndarray,
    new_01: np.ndarray,
    old_01: np.ndarray,
    sig_multi: float,
) -> dict[str, Any]:
    """Compute Round 10 diagnostic metrics: +0/+3/+8/+20 sigma response, M 42 core RGB, NGC 7023 left profile."""
    lin = to_hwc(new_lin)
    n01 = np.clip(to_hwc(new_01), 0.0, 1.0)
    o01 = np.clip(to_hwc(old_01), 0.0, 1.0)
    fin = np.isfinite(lin).all(axis=2) & np.isfinite(n01).all(axis=2)
    l_lin = (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).astype(np.float32)
    l_n01 = (0.2126 * n01[..., 0] + 0.7152 * n01[..., 1] + 0.0722 * n01[..., 2]).astype(np.float32)
    l_o01 = (0.2126 * o01[..., 0] + 0.7152 * o01[..., 1] + 0.0722 * o01[..., 2]).astype(np.float32)

    sky_vals = l_lin[fin]
    q45 = float(np.percentile(sky_vals, 45.0)) if sky_vals.size else 0.0
    sky_med = float(np.median(sky_vals[sky_vals <= q45])) if sky_vals.size else 0.0
    s = max(float(sig_multi), 1e-7)

    bands = [("0s", -0.5, 0.5), ("+3s", 2.5, 3.5), ("+8s", 7.0, 9.0), ("+20s", 18.0, 22.0)]
    sig_resp: dict[str, dict[str, float | int | None]] = {}
    for name, lo_k, hi_k in bands:
        m = fin & (l_lin >= sky_med + lo_k * s) & (l_lin <= sky_med + hi_k * s)
        cnt = int(np.count_nonzero(m))
        sig_resp[name] = {
            "n": cnt,
            "new_lum": round(float(np.median(l_n01[m])), 4) if cnt >= 16 else None,
            "old_lum": round(float(np.median(l_o01[m])), 4) if cnt >= 16 else None,
        }

    out: dict[str, Any] = {"signal_levels": sig_resp}

    if key == "m42":
        pk_n = np.max(n01, axis=2)
        m_n = fin & (pk_n >= 0.72) & (pk_n < 0.90)
        pk_o = np.max(o01, axis=2)
        m_o = fin & (pk_o >= 0.72) & (pk_o < 0.90)
        if np.count_nonzero(m_n) >= 16:
            rgb_n = [round(float(np.median(n01[..., c][m_n])), 4) for c in range(3)]
            gb_n = round(abs(rgb_n[1] - rgb_n[2]), 4)
        else:
            rgb_n, gb_n = None, None
        if np.count_nonzero(m_o) >= 16:
            rgb_o = [round(float(np.median(o01[..., c][m_o])), 4) for c in range(3)]
            gb_o = round(abs(rgb_o[1] - rgb_o[2]), 4)
        else:
            rgb_o, gb_o = None, None
        out["m42_core_rgb"] = {
            "new_072_090_rgb": rgb_n,
            "new_abs_G_minus_B": gb_n,
            "old_072_090_rgb": rgb_o,
            "old_abs_G_minus_B": gb_o,
        }

    if key == "ngc7023":
        h, w = l_n01.shape
        y0p, y1p = int(0.2 * h), int(0.8 * h)
        bins = []
        for x0 in range(0, min(260, w), 20):
            x1 = min(x0 + 20, w)
            bins.append({
                "x": f"{x0}-{x1}",
                "new_mean_lum": round(float(np.nanmean(l_n01[y0p:y1p, x0:x1])), 5),
                "old_mean_lum": round(float(np.nanmean(l_o01[y0p:y1p, x0:x1])), 5),
            })
        n_vals = [b["new_mean_lum"] for b in bins]
        o_vals = [b["old_mean_lum"] for b in bins]
        out["ngc7023_left_profile"] = {
            "bins": bins,
            "new_max_adj_step": round(max(abs(n_vals[i + 1] - n_vals[i]) for i in range(len(n_vals) - 1)), 5),
            "old_max_adj_step": round(max(abs(o_vals[i + 1] - o_vals[i]) for i in range(len(o_vals) - 1)), 5),
        }

    return out


def _crop_coords(roi_kind: str, h: int, w: int, cs: int) -> tuple[int, int]:
    margin = 16
    if roi_kind == "center":
        return max(0, h // 2 - cs // 2), max(0, w // 2 - cs // 2)
    if roi_kind == "bot_center":
        return max(0, h - cs - 8), max(0, w // 2 - cs // 2)
    if roi_kind == "top_left":
        return margin, margin
    if roi_kind == "left_mid":
        return max(0, h // 2 - cs // 2), margin
    if roi_kind == "corner_br":
        return max(0, h - cs - margin), max(0, w - cs - margin)
    if roi_kind == "corner_tl":
        return margin, margin
    return max(0, h // 2 - cs // 2), max(0, w // 2 - cs // 2)


def export_cmp_png(
    key: str,
    label: str,
    old_01: np.ndarray,
    new_01: np.ndarray,
    m_old: dict[str, Any],
    m_new: dict[str, Any],
    problem_roi: tuple[str, str],
    out_path: Path,
) -> None:
    h, w, _ = new_01.shape
    to_u8 = lambda a: np.clip(np.nan_to_num(a, nan=0.0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    o_u8 = to_u8(old_01)
    n_u8 = to_u8(new_01)

    top_w = 1280
    top_h = max(360, int(round(h * (top_w / float(w)))))
    o_top = cv2.resize(o_u8, (top_w, top_h), interpolation=cv2.INTER_AREA)
    n_top = cv2.resize(n_u8, (top_w, top_h), interpolation=cv2.INTER_AREA)

    cs = min(440, h // 2 - 20, w // 2 - 20)
    prob_title, prob_kind = problem_roi
    cy0, cx0 = _crop_coords("center", h, w, cs)
    py0, px0 = _crop_coords(prob_kind, h, w, cs)

    pair_gap = 8
    group_gap = 36
    canvas_w = 2 * top_w + 48
    head_h = 84
    sub_h = 34
    canvas_h = head_h + top_h + 22 + sub_h + cs + 26

    canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 16, 20))
    draw = ImageDraw.Draw(canvas)
    try:
        font_lg = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 21)
        font_md = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 15)
        font_sm = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 14)
    except Exception:
        font_lg = font_md = font_sm = ImageFont.load_default()

    draw.text((18, 12), f"AP-42 Finish Redesign | {label} ({w}x{h}) | Left: v3c.1-ap41-gpu OLD | Right: finish_lab_v2 NEW", fill=(242, 246, 250), font=font_lg)
    l_old = (
        f"OLD v3c.1 | dE_lin={m_old['delta_e_sky_lin']:.3f} dE01={m_old['delta_e_sky_01']:.2f} "
        f"| motC={m_old['mottle_30_200_chroma_pct']:.3f}% | bg={m_old['bg_median']:.3f} blk<0.01={m_old['black_clip_lt_001_pct']:.2f}% "
        f"| FWHM={m_old['fwhm_px_lin']}"
    )
    l_new = (
        f"NEW finish_v2 | dE_lin={m_new['delta_e_sky_lin']:.3f} dE01={m_new['delta_e_sky_01']:.2f} "
        f"| motC={m_new['mottle_30_200_chroma_pct']:.3f}% | bg={m_new['bg_median']:.3f} blk<0.01={m_new['black_clip_lt_001_pct']:.2f}% "
        f"| FWHM={m_new['fwhm_px_lin']}"
    )
    draw.text((16, 48), l_old, fill=(255, 185, 130), font=font_md)
    draw.text((16 + top_w + 16, 48), l_new, fill=(130, 238, 175), font=font_md)

    canvas.paste(Image.fromarray(o_top), (16, head_h))
    canvas.paste(Image.fromarray(n_top), (16 + top_w + 16, head_h))

    y_bot = head_h + top_h + 18
    pair_w = 2 * cs + pair_gap
    total_w = 2 * pair_w + group_gap
    x_start = max(16, (canvas_w - total_w) // 2)

    for idx_r, (r_title, ry, rx) in enumerate([("CENTER 1:1", cy0, cx0), (prob_title, py0, px0)]):
        px = x_start + idx_r * (pair_w + group_gap)
        draw.text((px, y_bot), f"{r_title}  [Left: OLD | Right: NEW]", fill=(225, 230, 240), font=font_sm)
        yc = y_bot + sub_h
        canvas.paste(Image.fromarray(o_u8[ry : ry + cs, rx : rx + cs]), (px, yc))
        canvas.paste(Image.fromarray(n_u8[ry : ry + cs, rx : rx + cs]), (px + cs + pair_gap, yc))
        draw.rectangle([px - 1, yc - 1, px + cs, yc + cs], outline=(255, 185, 130), width=1)
        draw.rectangle([px + cs + pair_gap - 1, yc - 1, px + pair_w, yc + cs], outline=(130, 238, 175), width=1)

    canvas.save(out_path, format="PNG", optimize=False)


def export_sky_boost_25x(items: list[tuple[str, np.ndarray, np.ndarray]], out_path: Path) -> None:
    """Export +2.5x boosted background diagnostic composite across M 87, NGC 7293, M 42, M 45."""
    col_w = 1100
    gap = 18
    row_pad = 44
    head_h = 56
    panels = []
    tot_h = head_h
    for label, o_01, n_01 in items:
        h, w, _ = o_01.shape
        rh = max(320, int(round(h * (col_w / float(w)))))
        # +2.5x linear boost cleanly highlights low-level mottle, edge color stripes, and black-clip holes!
        o_b = np.clip(np.nan_to_num(o_01, nan=0.0) * 2.5 * 255.0 + 0.5, 0, 255).astype(np.uint8)
        n_b = np.clip(np.nan_to_num(n_01, nan=0.0) * 2.5 * 255.0 + 0.5, 0, 255).astype(np.uint8)
        panels.append((label, cv2.resize(o_b, (col_w, rh), interpolation=cv2.INTER_AREA), cv2.resize(n_b, (col_w, rh), interpolation=cv2.INTER_AREA), rh))
        tot_h += row_pad + rh

    canvas_w = 2 * col_w + 3 * gap
    canvas = Image.new("RGB", (canvas_w, tot_h + 16), (12, 14, 18))
    draw = ImageDraw.Draw(canvas)
    try:
        font_lg = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 22)
        font_md = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 16)
    except Exception:
        font_lg = font_md = ImageFont.load_default()

    draw.text((18, 14), "AP-42 Dark-Sky Torture Check (+2.5x Boost) | Left: v3c.1-ap41-gpu OLD | Right: finish_lab_v2 NEW", fill=(245, 248, 252), font=font_lg)
    y = head_h
    for label, o_im, n_im, rh in panels:
        draw.text((gap, y + 10), f"{label} — OLD (+2.5x)", fill=(255, 185, 130), font=font_md)
        draw.text((2 * gap + col_w, y + 10), f"{label} — NEW (+2.5x)", fill=(130, 238, 175), font=font_md)
        canvas.paste(Image.fromarray(o_im), (gap, y + row_pad))
        canvas.paste(Image.fromarray(n_im), (2 * gap + col_w, y + row_pad))
        y += row_pad + rh

    canvas.save(out_path, format="PNG", optimize=False)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(WORK_TMP, ignore_errors=True)
    WORK_TMP.mkdir(parents=True, exist_ok=True)

    summary = []
    boost_panels: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}

    for tgt in TARGETS:
        key = tgt["key"]
        print(f"\n=== AP-42 Lab: {tgt['label']} ===", flush=True)
        rdir = WORK_TMP / key
        rdir.mkdir(parents=True, exist_ok=True)
        wf = rdir / tgt["path"].name
        shutil.copyfile(tgt["path"], wf)

        with fits.open(tgt["path"], memmap=False) as hd:
            raw_full = to_hwc(hd[0].data)
            raw_hdr = hd[0].header.copy()

        # 1) Run OLD baseline (exact v3c.1-ap41-gpu) capturing linear deconv + final exported 0..1 PNG
        cap_old: dict[str, Any] = {"deconv": None}
        orig_deconv = sd_mod.deconvolve_spatially_varying

        def obs_dec(*a, **kw):
            r = orig_deconv(*a, **kw)
            cap_old["deconv"] = r
            return r

        sd_mod.deconvolve_spatially_varying = obs_dec
        t0 = time.perf_counter()
        try:
            svc = apply_services(
                wf,
                ServiceOptions(
                    auto_finish=True,
                    scene_regime_auto=True,
                    spatial_deconv=True,
                    spatial_deconv_use_gpu=True,
                    nafnet_use_gpu=True,
                    export_format="png",
                    scene_regime_info=tgt["regime"],
                ),
            )
        finally:
            sd_mod.deconvolve_spatially_varying = orig_deconv
        old_wall = time.perf_counter() - t0

        with fits.open(svc.finish_path, memmap=False) as fhd:
            fin_old_hwc = to_hwc(fhd[0].data)
        dres_old = cap_old["deconv"]
        old_lin = to_hwc(dres_old.image) if (dres_old and not str(dres_old.ap41_mode).startswith("SKIP")) else fin_old_hwc
        p_arr = np.asarray(Image.open(svc.export_paths[0]))
        old_01 = (p_arr.astype(np.float32) / 65535.0) if p_arr.dtype == np.uint16 else (p_arr.astype(np.float32) / 255.0)

        y0c, y1c, x0c, x1c = find_crop_box(raw_full, fin_old_hwc)
        raw_cropped = raw_full[y0c:y1c, x0c:x1c]
        pts = star_positions_of(raw_cropped)

        # Free temp FITS dir now before GPU v2 run
        shutil.rmtree(rdir, ignore_errors=True)

        # 2) Run NEW finish_lab_v2; if OLD cropped deeply (>12% area, e.g. M31), feed raw_full fairly then match crop!
        deep_crop = ((y1c - y0c) * (x1c - x0c)) < 0.85 * (raw_full.shape[0] * raw_full.shape[1])
        v2_input = raw_full if deep_crop else raw_cropped
        hdr_for_v2 = raw_hdr.copy()
        if not deep_crop:
            if "CRPIX1" in hdr_for_v2:
                hdr_for_v2["CRPIX1"] = float(hdr_for_v2["CRPIX1"]) - float(x0c)
            if "CRPIX2" in hdr_for_v2:
                hdr_for_v2["CRPIX2"] = float(hdr_for_v2["CRPIX2"]) - float(y0c)
        if tgt["regime"] and not str(hdr_for_v2.get("FILTER") or "").strip():
            hdr_for_v2["FILTER"] = tgt["regime"]["filters"][0]

        t1 = time.perf_counter()
        new_lin, new_01, v2_meta = run_finish_lab_v2(
            v2_input,
            hdr_for_v2,
            scene_class=tgt["scene_cls"],
            use_nafnet=tgt["use_nafnet"],
            use_ap41_gpu=True,
            target_bg=0.043,
        )
        new_wall = time.perf_counter() - t1
        if deep_crop:
            new_lin = new_lin[y0c:y1c, x0c:x1c]
            new_01 = new_01[y0c:y1c, x0c:x1c]

        # Match uint16/uint8 display quantization fairly if saving PNG
        new_u16_01 = np.round(np.clip(new_01, 0.0, 1.0) * 65535.0).astype(np.float32) / 65535.0

        m_old = measure_all_axes(old_lin, old_01, pts, tgt["exp_s"])
        m_new = measure_all_axes(new_lin, new_u16_01, pts, tgt["exp_s"])
        r10_diag = measure_round10_diagnostics(key, new_lin, new_u16_01, old_01, v2_meta.sig_multi)

        out_png = OUT_DIR / f"cmp_{key}_old_vs_new.png"
        export_cmp_png(key, tgt["label"], old_01, new_u16_01, m_old, m_new, tgt["problem_roi"], out_png)
        print(f"  [OLD] dE_lin={m_old['delta_e_sky_lin']} dE01={m_old['delta_e_sky_01']} grad01={m_old['bg_gradient_pct_01']}% motC={m_old['mottle_30_200_chroma_pct']}% bot48C={m_old['edge_bot48_chroma_pct']}% bg={m_old['bg_median']} blk<0.01={m_old['black_clip_lt_001_pct']}% FWHM={m_old['fwhm_px_lin']}", flush=True)
        print(f"  [NEW] dE_lin={m_new['delta_e_sky_lin']} dE01={m_new['delta_e_sky_01']} grad01={m_new['bg_gradient_pct_01']}% motC={m_new['mottle_30_200_chroma_pct']}% bot48C={m_new['edge_bot48_chroma_pct']}% bg={m_new['bg_median']} blk<0.01={m_new['black_clip_lt_001_pct']}% FWHM={m_new['fwhm_px_lin']} | wb={v2_meta.wb_method} wall={new_wall:.1f}s", flush=True)
        slv = r10_diag["signal_levels"]
        d20_8 = round((slv['+20s']['new_lum'] or 0.0) - (slv['+8s']['new_lum'] or 0.0), 4)
        print(f"  [SIG] +0s={slv['0s']['new_lum']} +3s={slv['+3s']['new_lum']} +8s={slv['+8s']['new_lum']} +20s={slv['+20s']['new_lum']} d(20-8)={d20_8}", flush=True)
        if v2_meta.color_pres:
            print(f"  [COLOR_GATE] {v2_meta.color_pres}", flush=True)
        if getattr(v2_meta, "stage_audit", None):
            print(f"  [STAGE_AUDIT] {v2_meta.stage_audit}", flush=True)
        if "m42_core_rgb" in r10_diag:
            print(f"  [M42_CORE] {r10_diag['m42_core_rgb']}", flush=True)
        if "ngc7023_left_profile" in r10_diag:
            lp = r10_diag["ngc7023_left_profile"]
            print(f"  [NGC7023_LEFT] old_step={lp['old_max_adj_step']} new_step={lp['new_max_adj_step']} bins={[b['new_mean_lum'] for b in lp['bins']]}", flush=True)
        print(f"  -> Wrote {out_png}", flush=True)

        if key in ("m87", "ngc7293", "m42", "m45"):
            boost_panels[key] = (tgt["label"], old_01, new_u16_01)

        summary.append({
            "key": key,
            "label": tgt["label"],
            "old_wall_s": round(old_wall, 2),
            "new_wall_s": round(new_wall, 2),
            "v2_meta": v2_meta.__dict__,
            "old_metrics": m_old,
            "new_metrics": m_new,
            "round10_diag": r10_diag,
        })

    # Export 7th PNG: cmp_sky_boost_25x.png (M 87, NGC 7293, M 42, M 45)
    boost_order = [boost_panels[k] for k in ("m87", "ngc7293", "m42", "m45") if k in boost_panels]
    boost_png = OUT_DIR / "cmp_sky_boost_25x.png"
    export_sky_boost_25x(boost_order, boost_png)
    print(f"  -> Wrote {boost_png}", flush=True)

    shutil.rmtree(WORK_TMP, ignore_errors=True)
    rep_path = OUT_DIR / "ap42_comparison.json"
    tmp_path = OUT_DIR / "ap42_comparison.json.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp_path, rep_path)
    print(f"\nDONE AP-42 Lab! Saved: {rep_path}", flush=True)


if __name__ == "__main__":
    main()
