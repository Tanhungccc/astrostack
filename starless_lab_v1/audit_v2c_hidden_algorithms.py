"""Hidden-Algorithm Cross-Interaction Audit for AP-36b v2c (Read-Only Diagnostics).

Checks 5 subtle upstream/downstream interactions without editing AstroStack/src/:
  1. R/G/B saturation ceiling mismatch & plateau radius on raw master vs post-finish `pre`
  2. SCNR (amount=0.6, mode="max") impact on Starless (C34 52 Cygni r=4..18 px & M42 Trapezium)
  3. Negative overshoot neg = max(asinh_inv(pred) - orig, 0) map before conservation clamp
  4. Exact transform inventory + single-channel ceiling hits (1 ch >= 0.99 while 2 ch < 0.85) + M42 Stars fringe check
  5. Pre-Alcyone vs Post-Alcyone 512x512 input comparison through nafnet_starless_v2c.onnx
Saves: D:\\tapcode\\starless_lab_v1\\outputs\\audit_v2c_hidden_causes.png
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("ASTROSTACK_DISABLE_RUST", "0")

import astrostack  # noqa: E402
from astrostack.ai.nafnet_starless import recompose_sparkling_stars  # noqa: E402
from astrostack.color_calib import suppress_star_chromatic_fringe  # noqa: E402
from astrostack.hdr_wavelet import gamut_ceiling_wavelet_hdr  # noqa: E402
from astrostack.integration.services import run_auto_finish  # noqa: E402
from astrostack.stretch import auto_ghs_params, auto_ghs_stretch, scnr_green  # noqa: E402
from starless_lab_v1.domain import (  # noqa: E402
    DEFAULT_ASINH_SOFTNESS,
    asinh_unit_to_linear,
    calibrate_hdr_asinh_domain,
    ghs_matched_star_stretch,
    make_dual_range_input,
    reconstruct_linear_conservation,
    suppress_stars_fringe_warm_safe,
)
from starless_lab_v1.eval_holdout_e2e import _load_hwc, _to_u8  # noqa: E402
from starless_lab_v1.eval_starless_gate import DualRangeONNXSeparator  # noqa: E402


def _label(tile: Image.Image, text: str, color=(0, 255, 160)) -> Image.Image:
    d = ImageDraw.Draw(tile)
    d.rectangle([3, 3, min(tile.width - 4, 6 * len(text) + 12), 20], fill=(0, 0, 0))
    d.text((6, 5), text, fill=color)
    return tile


def _plateau_metrics(arr: np.ndarray, cx: int, cy: int, half: int = 40) -> tuple[list[float], list[float]]:
    h, w, _ = arr.shape
    y0, y1 = max(0, cy - half), min(h, cy + half + 1)
    x0, x1 = max(0, cx - half), min(w, cx + half + 1)
    sub = arr[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(yy - cy, xx - cx)
    maxs = [float(np.nanmax(sub[..., c])) for c in range(3)]
    rads = []
    for c in range(3):
        pk = maxs[c]
        m = sub[..., c] >= 0.95 * pk
        rads.append(float(np.max(rr[m])) if m.any() else 0.0)
    return maxs, rads


def _single_ch_ceiling(arr01: np.ndarray, cy: int | None = None, cx: int | None = None, half: int = 60) -> tuple[int, float]:
    if cy is not None and cx is not None:
        h, w, _ = arr01.shape
        sub = arr01[max(0, cy - half) : min(h, cy + half), max(0, cx - half) : min(w, cx + half)]
    else:
        sub = arr01
    fin = np.isfinite(sub).all(axis=2)
    s = np.where(fin[..., None], sub, 0.0)
    s_sorted = np.sort(s, axis=2)  # [min, mid, max]
    # Strictly 1 channel >= 0.99 while BOTH remaining channels < 0.85
    hit = fin & (s_sorted[..., 2] >= 0.99) & (s_sorted[..., 1] < 0.85) & (s_sorted[..., 0] < 0.85)
    cnt = int(np.sum(hit))
    pct = float(cnt * 100.0 / max(int(np.sum(fin)), 1))
    return cnt, pct


def main() -> None:
    sep = DualRangeONNXSeparator(
        Path(r"D:\tapcode\starless_lab_v1\checkpoints\nafnet_starless_v2c.onnx"),
        use_gpu=True,
        use_tf32=0,
    )

    targets = [
        ("M45", (907, 1765), Path(r"D:\tmp\e2e_smoke\M45_master_v3.fits"), Path(r"D:\tmp\e2e_ap36b\M45_160f_M45_master_v3_finish.fits")),
        ("C34_LP", (558, 1010), Path(r"D:\tmp\audit_5objects\after_fix\C34_LP_work.fits"), Path(r"D:\tmp\e2e_ap36b\C34_LP_C34_LP_work_finish.fits")),
        ("M42", (965, 1832), Path(r"D:\tmp\e2e_smoke\M42_master_v3.fits"), Path(r"D:\tmp\e2e_ap36b\M42_378f_M42_master_v3_finish.fits")),
    ]

    # =========================================================================
    # 1. R/G/B Saturation Ceiling Mismatch & Plateau Radius (Raw Master vs Pre-AP36b Finish)
    # =========================================================================
    print("=== 1. R/G/B Saturation Ceiling & Plateau Radius (Raw Master vs Pre-AP36b Finish) ===", flush=True)
    import cv2
    import shutil

    loaded = {}
    pre_alcyone_dir = Path(r"D:\tmp\audit_pre_alcyone")
    pre_alcyone_dir.mkdir(parents=True, exist_ok=True)
    for name, (cx, cy), raw_p, pre_p in targets:
        raw = _load_hwc(raw_p)
        pre = _load_hwc(pre_p)
        loaded[name] = (cx, cy, raw, pre)
        rh, rw = raw.shape[:2]
        ph, pw = pre.shape[:2]
        if (rh, rw) == (ph, pw):
            rx, ry = cx, cy
        else:
            tmpl = np.clip((pre[::4, ::4, 1] - np.nanmedian(pre[::4, ::4, 1])) / max(np.nanstd(pre[::4, ::4, 1]), 1.0), -2.0, 20.0).astype(np.float32)
            srch = np.clip((raw[::4, ::4, 1] - np.nanmedian(raw[::4, ::4, 1])) / max(np.nanstd(raw[::4, ::4, 1]), 1.0), -2.0, 20.0).astype(np.float32)
            res_m = cv2.matchTemplate(srch, tmpl, cv2.TM_CCOEFF_NORMED)
            _, _, _, mloc = cv2.minMaxLoc(res_m)
            dx0, dy0 = int(mloc[0] * 4), int(mloc[1] * 4)
            rx, ry = dx0 + cx, dy0 + cy
            y_s0, y_s1 = max(0, ry - 12), min(rh, ry + 13)
            x_s0, x_s1 = max(0, rx - 12), min(rw, rx + 13)
            ly, lx = np.unravel_index(int(np.argmax(raw[y_s0:y_s1, x_s0:x_s1].mean(axis=2))), (y_s1 - y_s0, x_s1 - x_s0))
            rx, ry = x_s0 + int(lx), y_s0 + int(ly)
        rmax, rrad = _plateau_metrics(raw, rx, ry, half=16)
        pmax, prad = _plateau_metrics(pre, cx, cy, half=16)
        print(
            f"  {name:7s} pre@({cx},{cy}){pre.shape[:2]} vs raw@({rx},{ry}){raw.shape[:2]} | "
            f"RAW max={[round(x,1) for x in rmax]} r95%={[round(x,2) for x in rrad]} | "
            f"PRE max={[round(x,1) for x in pmax]} r95%={[round(x,2) for x in prad]}",
            flush=True,
        )

    # Run v2c full-frame on the 3 targets cleanly so we get exact sl_raw (unclamped), sl_lin, st_lin
    v2c_out = {}
    for name, (cx, cy, raw, pre) in loaded.items():
        h, w, _ = pre.shape
        ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
        dom = calibrate_hdr_asinh_domain(pre, softness=DEFAULT_ASINH_SOFTNESS, min_scale=200.0)
        inp = np.nan_to_num(make_dual_range_input(pre, dom), nan=0.0)
        inp_pad = np.pad(inp, ((0, ph), (0, pw), (0, 0)), mode="reflect") if (ph or pw) else inp
        res = sep.separate_tiled(inp_pad, tile=768, overlap=32, batch_size=1, bright_repass=True, lin_hwc=pre)
        sl_as = res.starless[:h, :w, :]
        sl_unclamped = asinh_unit_to_linear(sl_as, dom)
        sl_lin, st_lin = reconstruct_linear_conservation(pre, sl_as, dom)
        v2c_out[name] = (dom, sl_unclamped, sl_lin, st_lin)

    # =========================================================================
    # 2. Implicit Impact of SCNR (amount=0.6, mode="max") on Starless
    # =========================================================================
    print("\n=== 2. SCNR (amount=0.6, mode='max') Impact on Starless ===", flush=True)
    c34_pre = loaded["C34_LP"][3]
    _, _, c34_sl_lin, _ = v2c_out["C34_LP"]
    c34_no_scnr = np.nan_to_num(c34_sl_lin, nan=0.0)
    c34_with_scnr = scnr_green(c34_no_scnr, amount=0.6, mode="max")
    d_c34 = np.abs(c34_with_scnr - c34_no_scnr)
    cx_c, cy_c = 558, 1010
    d_c34_box = d_c34[cy_c - 60 : cy_c + 60, cx_c - 60 : cx_c + 60]
    print(
        f"  C34_LP global max|sl_scnr - sl_no_scnr|={float(np.max(d_c34)):.4f} ADU, "
        f"120x120 box max={float(np.max(d_c34_box)):.4f} ADU, changed_px(>0.01ADU)={int(np.sum(d_c34_box.max(2)>0.01))}",
        flush=True,
    )
    yy_c, xx_c = np.ogrid[: c34_pre.shape[0], : c34_pre.shape[1]]
    rr_c = np.hypot(yy_c - cy_c, xx_c - cx_c)
    for r0, r1 in [(4, 6), (6, 8), (8, 10), (10, 14), (14, 18)]:
        m = (rr_c >= r0) & (rr_c < r1)
        rgb0 = c34_no_scnr[m].mean(axis=0)
        rgb1 = c34_with_scnr[m].mean(axis=0)
        print(
            f"    C34 r={r0:2d}..{r1:2d} | NO_SCNR RGB={rgb0.round(2)} (R:G:B={rgb0[0]/rgb0[1]:.3f}:1:{rgb0[2]/rgb0[1]:.3f}) | "
            f"SCNR RGB={rgb1.round(2)} (R:G:B={rgb1[0]/rgb1[1]:.3f}:1:{rgb1[2]/rgb1[1]:.3f})",
            flush=True,
        )

    m42_pre = loaded["M42"][3]
    _, _, m42_sl_lin, _ = v2c_out["M42"]
    m42_no_scnr = np.nan_to_num(m42_sl_lin, nan=0.0)
    m42_with_scnr = scnr_green(m42_no_scnr, amount=0.6, mode="max")
    d_m42 = np.abs(m42_with_scnr - m42_no_scnr)
    tx, ty = 965, 1832
    d_m42_box = d_m42[ty - 60 : ty + 60, tx - 60 : tx + 60]
    print(
        f"  M42    global max|sl_scnr - sl_no_scnr|={float(np.max(d_m42)):.4f} ADU, "
        f"120x120 box max={float(np.max(d_m42_box)):.4f} ADU, changed_px(>0.01ADU)={int(np.sum(d_m42_box.max(2)>0.01))}",
        flush=True,
    )

    # =========================================================================
    # 3. Negative Overshoot Map: neg = max(starless_unclamped - orig_lin, 0)
    # =========================================================================
    print("\n=== 3. Non-Negative Overshoot Audit (neg = max(sl_raw - orig_lin, 0) in 120x120 box) ===", flush=True)
    for name in ("M45", "C34_LP", "M42"):
        cx, cy, _, pre = loaded[name]
        _, sl_raw, sl_lin, _ = v2c_out[name]
        box_pre = pre[cy - 60 : cy + 60, cx - 60 : cx + 60]
        box_raw = sl_raw[cy - 60 : cy + 60, cx - 60 : cx + 60]
        neg = np.maximum(box_raw - box_pre, 0.0)
        neg_pk = np.max(neg, axis=2)
        n_pos = int(np.sum(neg_pk > 0.01))
        n_1adu = int(np.sum(neg_pk > 1.0))
        pct_pos = float(n_pos * 100.0 / neg_pk.size)
        pct_1 = float(n_1adu * 100.0 / neg_pk.size)
        # Radial distribution of neg > 1 ADU relative to (cx, cy)
        byy, bxx = np.mgrid[0:120, 0:120]
        brr = np.hypot(byy - 60.0, bxx - 60.0)
        r_mean_neg = float(np.mean(brr[neg_pk > 1.0])) if n_1adu > 0 else -1.0
        r_min_neg = float(np.min(brr[neg_pk > 1.0])) if n_1adu > 0 else -1.0
        r_max_neg = float(np.max(brr[neg_pk > 1.0])) if n_1adu > 0 else -1.0
        print(
            f"  {name:7s}: neg>0.01ADU={n_pos} px ({pct_pos:.2f}%), neg>1ADU={n_1adu} px ({pct_1:.2f}%), "
            f"max_neg={float(np.max(neg_pk)):.2f} ADU, r_span(neg>1ADU)=[{r_min_neg:.1f}..{r_max_neg:.1f}] (mean={r_mean_neg:.1f} px)",
            flush=True,
        )

    # =========================================================================
    # 4. Gamut Clamping & Single-Channel Ceiling Hits (1ch >= 0.99 while other 2ch < 0.85)
    #    + Check M42 Cauliflower w/ vs w/o suppress_star_chromatic_fringe!
    # =========================================================================
    print("\n=== 4. Single-Channel Ceiling Hits & M42 Stars Fringe Separation ===", flush=True)
    for name in ("M42", "C34_LP"):
        cx, cy, _, pre = loaded[name]
        _, _, sl_lin, st_lin = v2c_out[name]
        fin_pre = np.isfinite(pre).all(axis=2)
        sky_rgb = np.array([float(np.nanpercentile(pre[::4, ::4, c], 20.0)) for c in range(3)], dtype=np.float32)
        anchor = auto_ghs_params(np.where(fin_pre[..., None], pre, sky_rgb[None, None, :]).astype(np.float32), snr_adaptive=True)

        sl_scnr = scnr_green(np.nan_to_num(sl_lin, nan=0.0), amount=0.6, mode="max")
        sl_01 = np.clip(auto_ghs_stretch(sl_scnr, params=anchor, snr_adaptive=True), 0.0, 1.0)
        pre_01 = np.clip(auto_ghs_stretch(np.nan_to_num(pre, nan=0.0), params=anchor, snr_adaptive=True), 0.0, 1.0)

        st_raw_safe = np.nan_to_num(st_lin, nan=0.0)
        st_fr_safe, _ = suppress_stars_fringe_warm_safe(st_raw_safe)
        st01_nofr = ghs_matched_star_stretch(st_raw_safe, sky_rgb, lambda img: auto_ghs_stretch(img, params=anchor, snr_adaptive=True), star_gamma=1.0)
        st01_fr = ghs_matched_star_stretch(st_fr_safe, sky_rgb, lambda img: auto_ghs_stretch(img, params=anchor, snr_adaptive=True), star_gamma=1.0)

        for lbl, arr in [
            ("Orig_GHS (full)", pre_01),
            ("Orig_GHS (120box)", pre_01[cy - 60 : cy + 60, cx - 60 : cx + 60]),
            ("Starless_01 (120box)", sl_01[cy - 60 : cy + 60, cx - 60 : cx + 60]),
            ("Stars_noFr (120box)", st01_nofr[cy - 60 : cy + 60, cx - 60 : cx + 60]),
            ("Stars_withFr (120box)", st01_fr[cy - 60 : cy + 60, cx - 60 : cx + 60]),
        ]:
            cnt, pct = _single_ch_ceiling(arr)
            print(f"  {name:7s} {lbl:22s}: single_ch_ceil={cnt} px ({pct:.3f}%)", flush=True)

        if name == "M42":
            scr_nofr = np.clip(1.0 - (1.0 - sl_01) * (1.0 - np.nan_to_num(st01_nofr, nan=0.0)), 0.0, 1.0)
            scr_fr = np.clip(1.0 - (1.0 - sl_01) * (1.0 - np.nan_to_num(st01_fr, nan=0.0)), 0.0, 1.0)
            diff_m42_fr = np.abs(scr_fr[ty - 60 : ty + 60, tx - 60 : tx + 60] - scr_nofr[ty - 60 : ty + 60, tx - 60 : tx + 60])
            print(
                f"  M42 Screen(withFr vs noFr) in 120x120: max_abs={float(np.max(diff_m42_fr)):.5f}, "
                f"std={float(np.std(scr_fr[ty-60:ty+60,tx-60:tx+60] - scr_nofr[ty-60:ty+60,tx-60:tx+60])):.5f}",
                flush=True,
            )
            m42_scr_nofr_crop = scr_nofr[ty - 80 : ty + 80, tx - 80 : tx + 80]
            m42_scr_fr_crop = scr_fr[ty - 80 : ty + 80, tx - 80 : tx + 80]
            m42_st_nofr_crop = np.nan_to_num(st01_nofr, nan=0.0)[ty - 80 : ty + 80, tx - 80 : tx + 80]
            m42_st_fr_crop = np.nan_to_num(st01_fr, nan=0.0)[ty - 80 : ty + 80, tx - 80 : tx + 80]

    # =========================================================================
    # 5. Pre-Alcyone (same BE+SPCC pipeline, finish_denoiser="none") vs Post-Alcyone (finish_denoiser="alcyone") 512x512 through v2c ONNX
    # =========================================================================
    print("\n=== 5. Exact Pre-Alcyone (finish_denoiser='none') vs Post-Alcyone 512x512 through v2c ONNX ===", flush=True)
    alcy_cmp = {}
    target_map = {t[0]: t for t in targets}
    for name in ("C34_LP", "M45"):
        cx, cy, _, pre = loaded[name]
        raw_p = target_map[name][2]
        tmp_in = pre_alcyone_dir / f"{name}_{raw_p.name}"
        if not tmp_in.is_file():
            shutil.copy2(raw_p, tmp_in)
        noalcy_p = pre_alcyone_dir / f"{tmp_in.stem}_finish.fits"
        if not noalcy_p.is_file():
            noalcy_p = run_auto_finish(tmp_in, _load_hwc(tmp_in).shape[:2], finish_scnr=0.0, finish_denoiser="none")
        pre_noalcy = _load_hwc(noalcy_p)

        h, w, _ = pre.shape
        y0, y1 = max(0, min(h - 512, cy - 256)), max(0, min(h, cy + 256))
        x0, x1 = max(0, min(w - 512, cx - 256)), max(0, min(w, cx + 256))
        if (y1 - y0) != 512:
            y0 = max(0, h - 512); y1 = h
        if (x1 - x0) != 512:
            x0 = max(0, w - 512); x1 = w
        lx, ly = cx - x0, cy - y0

        raw_crop = pre_noalcy[y0:y1, x0:x1]
        pre_crop = pre[y0:y1, x0:x1]
        anchor_c = auto_ghs_params(pre_crop, snr_adaptive=True)

        outs = {}
        for mode_lbl, img_in in [("PreAlcyone", raw_crop), ("PostAlcyone", pre_crop)]:
            dom_c = calibrate_hdr_asinh_domain(img_in, softness=DEFAULT_ASINH_SOFTNESS, min_scale=200.0)
            inp_c = np.nan_to_num(make_dual_range_input(img_in, dom_c), nan=0.0)
            r_c = sep.separate_tiled(inp_c, tile=512, overlap=0, bright_repass=False)
            sl_c, st_c = reconstruct_linear_conservation(img_in, r_c.starless, dom_c)
            sl_sc_c = scnr_green(np.nan_to_num(sl_c, nan=0.0), amount=0.6, mode="max")
            sl01_c = np.clip(auto_ghs_stretch(sl_sc_c, params=anchor_c, snr_adaptive=True), 0.0, 1.0)
            outs[mode_lbl] = (sl_c, st_c, sl01_c, img_in)

        yy_5, xx_5 = np.ogrid[:512, :512]
        rr_5 = np.hypot(yy_5 - ly, xx_5 - lx)
        print(f"  {name} 512x512 crop ({x0}:{x1},{y0}:{y1}), peak local=({lx},{ly}), shape_eq={pre_noalcy.shape == pre.shape}:", flush=True)
        for r0, r1 in [(0, 6), (6, 12), (12, 18), (18, 28), (36, 48)]:
            m = (rr_5 >= r0) & (rr_5 < r1)
            in_raw_p = outs["PreAlcyone"][3][m].mean(axis=0)
            in_fin_p = outs["PostAlcyone"][3][m].mean(axis=0)
            rgb_raw = outs["PreAlcyone"][0][m].mean(axis=0)
            rgb_fin = outs["PostAlcyone"][0][m].mean(axis=0)
            st01_raw_p = outs["PreAlcyone"][2][m].mean(axis=0)
            st01_fin_p = outs["PostAlcyone"][2][m].mean(axis=0)
            print(
                f"    r={r0:2d}..{r1:2d} | In_Pre={in_raw_p.round(0)} vs In_Post={in_fin_p.round(0)} | "
                f"Sl_Pre={rgb_raw.round(1)} (st={st01_raw_p.round(3)}) | Sl_Post={rgb_fin.round(1)} (st={st01_fin_p.round(3)})",
                flush=True,
            )
        alcy_cmp[name] = (
            outs["PreAlcyone"][2][ly - 80 : ly + 80, lx - 80 : lx + 80],
            outs["PostAlcyone"][2][ly - 80 : ly + 80, lx - 80 : lx + 80],
        )

    # Also print M42 linear nebula leak into Stars_lin inside 60x60 box around (965, 1832)
    _, _, m42_sl_lin, m42_st_lin = v2c_out["M42"]
    m42_st_box = m42_st_lin[1832 - 30 : 1832 + 30, 965 - 30 : 965 + 30]
    m42_sl_box = m42_sl_lin[1832 - 30 : 1832 + 30, 965 - 30 : 965 + 30]
    m42_pre_box = loaded["M42"][3][1832 - 30 : 1832 + 30, 965 - 30 : 965 + 30]
    print(
        f"\n  M42 Trapezium 60x60 linear ADU medians: pre={np.nanmedian(m42_pre_box, axis=(0,1)).round(1)} | "
        f"sl_lin={np.nanmedian(m42_sl_box, axis=(0,1)).round(1)} | st_lin={np.nanmedian(m42_st_box, axis=(0,1)).round(1)} "
        f"(p25 st_lin={np.nanpercentile(m42_st_box, 25, axis=(0,1)).round(1)})",
        flush=True,
    )

    out_png = Path(r"D:\tapcode\starless_lab_v1\outputs\audit_v2c_hidden_causes.png")
    pw = 320
    rows = [
        [
            ("M42 | Stars_st NO fringe", m42_st_nofr_crop),
            ("M42 | Stars_st WITH fringe", m42_st_fr_crop),
            ("M42 | Screen NO fringe", m42_scr_nofr_crop),
            ("M42 | Screen WITH fringe", m42_scr_fr_crop),
        ],
        [
            ("C34 | v2c Pre-Alcyone Starless", alcy_cmp["C34_LP"][0]),
            ("C34 | v2c Post-Alcyone Starless", alcy_cmp["C34_LP"][1]),
            ("M45 | v2c Pre-Alcyone Starless", alcy_cmp["M45"][0]),
            ("M45 | v2c Post-Alcyone Starless", alcy_cmp["M45"][1]),
        ],
    ]
    canvas = Image.new("RGB", (pw * 4 + 12, pw * 2 + 4), (30, 30, 30))
    for r_i, row in enumerate(rows):
        for c_i, (title, crop) in enumerate(row):
            im = Image.fromarray(_to_u8(crop)).resize((pw, pw), Image.Resampling.NEAREST)
            im = _label(im, title)
            canvas.paste(im, (c_i * (pw + 4), r_i * (pw + 4)))
    canvas.save(out_png)
    print(f"\nSaved hidden-causes audit PNG -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
