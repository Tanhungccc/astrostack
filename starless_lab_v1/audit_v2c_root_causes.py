"""Deep Root-Cause Audit for AP-36b v2c (Read-Only Measurements + Diagnostic PNG).

Audits 5 Checkpoint-v2c questions without altering model weights or AstroStack/src/:
  1. M42 Trapezium (965, 1832) cauliflower source (Single vs Starless vs Pre-AP36a Screen vs Post-AP36a Final)
  2. M45 Alcyone (910, 1766) & C34 52 Cygni (558, 1010) 1D radial profiles (step=2px, r=0..48px) across 6 layers
     + Pure Screen vs recompose_sparkling_stars comparison
  3. Starless-Deep two-lock audit across 4 Holdouts (P95/P98/P99/P99.5 / >B0+3*sig + g_smooth vs sigma_cap=0.020)
  4. 4K (3840x2160) millisecond profiling of prep_6ch & recompose with ASTROSTACK_DISABLE_RUST=0
"""

from __future__ import annotations

import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("ASTROSTACK_DISABLE_RUST", "0")

import astrostack  # noqa: E402
from astrostack.ai.nafnet_starless import recompose_sparkling_stars  # noqa: E402
from astrostack.hdr_wavelet import (  # noqa: E402
    atrous_b3_decompose,
    compute_gamut_ceiling_L,
    gamut_ceiling_wavelet_hdr,
    lab_to_srgb,
    should_engage_wavelet_hdr,
    srgb_to_lab,
)
from astrostack.stretch import (  # noqa: E402
    auto_ghs_params,
    auto_ghs_stretch,
    ghs_payne_curve,
    luminance,
    scnr_green,
)
from astrostack_core_rs import get_finish_rust  # noqa: E402
from starless_lab_v1.domain import (  # noqa: E402
    DEFAULT_ASINH_SOFTNESS,
    calibrate_hdr_asinh_domain,
    ghs_matched_star_stretch,
    linear_to_asinh_unit,
    make_dual_range_input,
    reconstruct_linear_conservation,
    suppress_stars_fringe_warm_safe,
)
from starless_lab_v1.eval_holdout_e2e import _load_hwc, _stretch_to_01, _to_u8  # noqa: E402
from starless_lab_v1.eval_starless_gate import DualRangeONNXSeparator  # noqa: E402


def _label(tile: Image.Image, text: str, color=(0, 255, 160)) -> Image.Image:
    d = ImageDraw.Draw(tile)
    d.rectangle([3, 3, min(tile.width - 4, 6 * len(text) + 12), 20], fill=(0, 0, 0))
    d.text((6, 5), text, fill=color)
    return tile


def _crop160(arr01: np.ndarray, cx: int, cy: int) -> np.ndarray:
    h, w = arr01.shape[:2]
    x0 = max(0, min(w - 160, int(cx) - 80))
    y0 = max(0, min(h - 160, int(cy) - 80))
    return arr01[y0 : y0 + 160, x0 : x0 + 160]


def _box_stats(arr01: np.ndarray, cx: int, cy: int, half: int = 60) -> tuple[list[float], float]:
    h, w, _ = arr01.shape
    sub = arr01[max(0, cy - half) : min(h, cy + half), max(0, cx - half) : min(w, cx + half)]
    qs = [float(np.percentile(sub, q)) for q in (0, 50, 95, 99, 100)]
    clip = float(np.mean(sub.max(axis=2) >= 0.99) * 100.0)
    return qs, clip


def _run_case_layers(pre_path: Path, pha1_path: Path, sep: DualRangeONNXSeparator) -> dict:
    pha1_lin = _load_hwc(pha1_path)
    pha1_01, _ = _stretch_to_01(pha1_lin)
    pre_lin = _load_hwc(pre_path)
    h, w, _ = pre_lin.shape
    pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16
    dom = calibrate_hdr_asinh_domain(pre_lin, softness=DEFAULT_ASINH_SOFTNESS, min_scale=200.0)
    inp = np.nan_to_num(make_dual_range_input(pre_lin, dom), nan=0.0)
    inp_pad = np.pad(inp, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect") if (pad_h or pad_w) else inp
    res = sep.separate_tiled(inp_pad, tile=768, overlap=32, batch_size=1, bright_repass=True, lin_hwc=pre_lin)
    sl_lin, st_lin = reconstruct_linear_conservation(pre_lin, res.starless[:h, :w, :], dom)

    fin_pre = np.isfinite(pre_lin).all(axis=2)
    sky_rgb = np.array(
        [float(np.nanpercentile(pre_lin[::4, ::4, c], 20.0)) if fin_pre.any() else 0.0 for c in range(3)],
        dtype=np.float32,
    )
    pre_safe = np.where(fin_pre[..., None], pre_lin, sky_rgb[None, None, :]).astype(np.float32)
    anchor = auto_ghs_params(pre_safe, snr_adaptive=True)

    sl_scnr = scnr_green(np.nan_to_num(sl_lin, nan=0.0), amount=0.6, mode="max")
    sl_01 = np.clip(auto_ghs_stretch(sl_scnr, params=anchor, snr_adaptive=True), 0.0, 1.0).astype(np.float32)

    st_clean, _ = suppress_stars_fringe_warm_safe(st_lin)
    st_01 = ghs_matched_star_stretch(
        st_clean,
        sky_rgb,
        lambda img: auto_ghs_stretch(img, params=anchor, snr_adaptive=True),
        star_gamma=1.0,
    )
    pure_screen_01 = np.clip(1.0 - (1.0 - sl_01) * (1.0 - np.nan_to_num(st_01, nan=0.0)), 0.0, 1.0).astype(np.float32)
    recomp_pre_hdr = recompose_sparkling_stars(
        sl_01, st_01, star_stretch=1.0, core_tightness=1.0, screen_mix=1.0, saturation_boost=1.0
    )
    post_hdr = gamut_ceiling_wavelet_hdr(recomp_pre_hdr, auto_only=True)
    final_01 = np.clip(post_hdr.image, 0.0, 1.0).astype(np.float32)
    return {
        "pre_lin": pre_lin,
        "sl_lin": sl_lin,
        "st_lin": st_lin,
        "sl_scnr": sl_scnr,
        "anchor": anchor,
        "pha1_01": pha1_01,
        "sl_01": sl_01,
        "st_01": np.nan_to_num(st_01, nan=0.0),
        "pure_screen_01": pure_screen_01,
        "recomp_pre_hdr": recomp_pre_hdr,
        "final_01": final_01,
        "post_hdr_engaged": bool(post_hdr.engaged),
    }


def _radial_profile(
    layers: dict[str, np.ndarray],
    cx: int,
    cy: int,
    r_max: int = 48,
    step: int = 2,
) -> tuple[list[tuple[int, int]], dict[str, np.ndarray]]:
    h, w = next(iter(layers.values())).shape[:2]
    y0, y1 = max(0, cy - r_max), min(h, cy + r_max + 1)
    x0, x1 = max(0, cx - r_max), min(w, cx + r_max + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(yy - cy, xx - cx)
    bins = [(r, r + step) for r in range(0, r_max, step)]
    out = {k: np.zeros((len(bins), 3), dtype=np.float64) for k in layers}
    for bi, (r0, r1) in enumerate(bins):
        m = (rr >= r0) & (rr < r1)
        for k, arr in layers.items():
            sub = arr[y0:y1, x0:x1][m]
            fin = np.isfinite(sub).all(axis=1)
            out[k][bi] = np.mean(sub[fin], axis=0) if fin.any() else np.nan
    return bins, out


def _print_radial_summary(title: str, bins: list[tuple[int, int]], prof: dict[str, np.ndarray]) -> None:
    print(f"\n--- {title} (step=2 px, r=0..48 px) ---", flush=True)
    hdr = "r(px) | Orig_lin(R,G,B)     | Sl_lin(R,G,B)      | St_lin(R,G,B)       | P1_st(R,G,B)      | Sl_st(R,G,B)      | St_st(R,G,B)      | PurScr(R,G,B)     | Final(R,G,B)"
    print(hdr, flush=True)
    for bi, (r0, r1) in enumerate(bins):
        def _f(v, d=1):
            return f"[{v[0]:.{d}f},{v[1]:.{d}f},{v[2]:.{d}f}]"
        print(
            f"{r0:2d}..{r1:2d} | "
            f"{_f(prof['Orig_lin'][bi],0):19s} | "
            f"{_f(prof['Sl_lin'][bi],1):18s} | "
            f"{_f(prof['St_lin'][bi],0):19s} | "
            f"{_f(prof['Single'][bi],3):17s} | "
            f"{_f(prof['Sl_st'][bi],3):17s} | "
            f"{_f(prof['St_st'][bi],3):17s} | "
            f"{_f(prof['PureScr'][bi],3):17s} | "
            f"{_f(prof['Final'][bi],3):17s}",
            flush=True,
        )
    sl_lum = 0.2126 * prof["Sl_lin"][:, 0] + 0.7152 * prof["Sl_lin"][:, 1] + 0.0722 * prof["Sl_lin"][:, 2]
    st_lum = 0.2126 * prof["St_lin"][:, 0] + 0.7152 * prof["St_lin"][:, 1] + 0.0722 * prof["St_lin"][:, 2]
    # Check center dip (r<10) vs bulge ridge (12..30) vs outer tail (36..48)
    sl_c = float(np.min(sl_lum[:5]))
    sl_c_idx = int(np.argmin(sl_lum[:5])) * 2
    sl_ridge = float(np.max(sl_lum[6:15]))
    sl_ridge_idx = (6 + int(np.argmax(sl_lum[6:15]))) * 2
    sl_out = float(np.mean(sl_lum[18:]))
    st_min_12_30 = float(np.min(st_lum[6:15]))
    st_max_diff_rec = float(np.max(np.abs(prof["Final"] - prof["PureScr"])))
    st_max_diff_ring = float(np.max(np.abs(prof["Final"][6:15] - prof["PureScr"][6:15])))
    print(
        f"  CHECK Sl_lin dip={sl_c:.1f} (@r={sl_c_idx}..{sl_c_idx+2}), "
        f"ridge(12..30)={sl_ridge:.1f} (@r={sl_ridge_idx}..{sl_ridge_idx+2}), outer(36..48)={sl_out:.1f} | "
        f"St_lin min(12..30)={st_min_12_30:.2f} | "
        f"max|Final(recomp)-PureScreen| all={st_max_diff_rec:.5f}, r=12..30={st_max_diff_ring:.5f}",
        flush=True,
    )


def _profile_4k(sep: DualRangeONNXSeparator) -> None:
    print("\n=== PART 4: 4K (3840x2160) Millisecond Profiling (ASTROSTACK_DISABLE_RUST=0) ===", flush=True)
    _rs = get_finish_rust()
    print(f"Rust finish loaded: {_rs is not None}", flush=True)
    pre_lin = _load_hwc(Path(r"D:\tmp\e2e_825f\ngc7293_825_star_2key.fits"))
    h, w, _ = pre_lin.shape
    pad_h, pad_w = (16 - h % 16) % 16, (16 - w % 16) % 16

    # Warmup
    dom = calibrate_hdr_asinh_domain(pre_lin, softness=DEFAULT_ASINH_SOFTNESS, min_scale=200.0)
    _ = make_dual_range_input(pre_lin[:768, :768], dom)
    fin_pre = np.isfinite(pre_lin).all(axis=2)
    sky_rgb = np.array([float(np.nanpercentile(pre_lin[::4, ::4, c], 20.0)) for c in range(3)], dtype=np.float32)
    pre_safe = np.where(fin_pre[..., None], pre_lin, sky_rgb[None, None, :]).astype(np.float32)
    anchor = auto_ghs_params(pre_safe, snr_adaptive=True)

    # 1. prep_6ch sub-steps
    t0 = time.perf_counter()
    dom = calibrate_hdr_asinh_domain(pre_lin, softness=DEFAULT_ASINH_SOFTNESS, min_scale=200.0)
    t1 = time.perf_counter()
    y_asinh = np.clip(linear_to_asinh_unit(pre_lin, dom, clip_unit=True), 0.0, 1.0)
    t2 = time.perf_counter()
    sky_d = (np.asarray(dom.black, dtype=np.float32) + np.float32(0.010 * dom.scale))[None, None, :]
    s_hdr = np.float32(max(0.25 * float(dom.scale), 0.005 * 65535.0))
    excess = np.maximum(pre_lin - sky_d, 0.0)
    y_hdr = np.log1p(excess / s_hdr) / np.float32(np.log1p(65535.0 / float(s_hdr)))
    y_hdr = np.where(np.isfinite(pre_lin), np.clip(y_hdr, 0.0, 1.0), pre_lin).astype(np.float32)
    t3 = time.perf_counter()
    dual = np.nan_to_num(np.concatenate([y_asinh, y_hdr], axis=2).astype(np.float32), nan=0.0)
    inp_pad = np.pad(dual, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect") if (pad_h or pad_w) else dual
    t4 = time.perf_counter()
    print(
        f"prep_6ch ({(t4-t0)*1e3:.1f} ms): calibrate_dom={(t1-t0)*1e3:.1f} ms | "
        f"asinh={(t2-t1)*1e3:.1f} ms | log1p_hdr={(t3-t2)*1e3:.1f} ms | concat+pad={(t4-t3)*1e3:.1f} ms",
        flush=True,
    )

    # Get starless/stars for recompose profiling
    res = sep.separate_tiled(inp_pad, tile=768, overlap=32, batch_size=1, bright_repass=True, lin_hwc=pre_lin)
    sl_lin, st_lin = reconstruct_linear_conservation(pre_lin, res.starless[:h, :w, :], dom)
    sl_scnr = scnr_green(np.nan_to_num(sl_lin, nan=0.0), amount=0.6, mode="max")
    sl_01 = np.clip(auto_ghs_stretch(sl_scnr, params=anchor, snr_adaptive=True), 0.0, 1.0).astype(np.float32)

    # 2. recompose sub-steps
    from astrostack.color_calib import suppress_star_chromatic_fringe

    r0 = time.perf_counter()
    st_safe = np.nan_to_num(st_lin, nan=0.0).astype(np.float32)
    st_fr, _ = suppress_star_chromatic_fringe(st_safe)
    r1 = time.perf_counter()
    sm = cv2.GaussianBlur(st_safe, (0, 0), sigmaX=2.5)
    warm_km = (
        ((sm[..., 0] > 1.05 * np.maximum(sm[..., 1], 1e-6)) & (sm[..., 2] < 0.96 * sm[..., 1]))
        | ((st_safe[..., 0] > 1.05 * np.maximum(st_safe[..., 1], 1e-6)) & (st_safe[..., 2] < st_safe[..., 1]))
    )
    st_clean = st_fr.copy()
    st_clean[..., 2] = np.where(warm_km, st_safe[..., 2], st_fr[..., 2])
    r2 = time.perf_counter()

    # ghs_matched_star_stretch sub-steps
    sky_hwc = np.broadcast_to(sky_rgb.reshape(1, 1, 3), st_clean.shape).astype(np.float32)
    g0 = time.perf_counter()
    t_sky = np.clip(auto_ghs_stretch(sky_hwc, params=anchor, snr_adaptive=True), 0.0, 0.999)
    g1 = time.perf_counter()
    sum_in = (sky_hwc + np.maximum(st_clean, 0.0)).astype(np.float32)
    g2 = time.perf_counter()
    t_sum = np.clip(auto_ghs_stretch(sum_in, params=anchor, snr_adaptive=True), 0.0, 1.0)
    g3 = time.perf_counter()
    st_01 = np.clip((t_sum - t_sky) / np.maximum(1.0 - t_sky, np.float32(1e-4)), 0.0, 1.0)
    g4 = time.perf_counter()

    rec0 = time.perf_counter()
    recomp = recompose_sparkling_stars(
        sl_01, st_01, star_stretch=1.0, core_tightness=1.0, screen_mix=1.0, saturation_boost=1.0
    )
    rec1 = time.perf_counter()

    # AP-36a auto gate + forced sub-step breakdown (simulating when engaged, e.g. M42)
    h0 = time.perf_counter()
    _eng, _cf = should_engage_wavelet_hdr(recomp)
    h1 = time.perf_counter()
    lab = srgb_to_lab(recomp)
    h2 = time.perf_counter()
    details, residual = atrous_b3_decompose(lab[..., 0], n_scales=5)
    h3 = time.perf_counter()
    _ceil = compute_gamut_ceiling_L(lab[..., 1], lab[..., 2], n_bisect=12)
    _ = lab_to_srgb(lab, clip=False)
    h4 = time.perf_counter()
    _ = gamut_ceiling_wavelet_hdr(recomp, auto_only=False)
    h5 = time.perf_counter()

    print(
        f"recompose sub-steps:\n"
        f"  suppress_stars_fringe_warm_safe = {(r2-r0)*1e3:.1f} ms "
        f"[base_fringe={(r1-r0)*1e3:.1f} ms + warm_B_guard={(r2-r1)*1e3:.1f} ms]\n"
        f"  ghs_matched_star_stretch        = {(g4-g0)*1e3:.1f} ms "
        f"[auto_ghs(sky)={(g1-g0)*1e3:.1f} ms + sum_buf={(g2-g1)*1e3:.1f} ms + auto_ghs(sky+st)={(g3-g2)*1e3:.1f} ms + ratio={(g4-g3)*1e3:.1f} ms]\n"
        f"  recompose_sparkling_stars       = {(rec1-rec0)*1e3:.1f} ms\n"
        f"  gamut_ceiling_wavelet_hdr       = auto_gate={(h1-h0)*1e3:.1f} ms | "
        f"when engaged={(h5-h4)*1e3:.1f} ms [srgb_to_lab={(h2-h1)*1e3:.1f} ms + atrous_b3={(h3-h2)*1e3:.1f} ms + ceil_and_lab2rgb={(h4-h3)*1e3:.1f} ms]",
        flush=True,
    )


def main() -> None:
    sep = DualRangeONNXSeparator(
        Path(r"D:\tapcode\starless_lab_v1\checkpoints\nafnet_starless_v2c.onnx"),
        use_gpu=True,
        use_tf32=0,
    )

    cases = {
        "M42": (
            Path(r"D:\tmp\e2e_ap36b\M42_378f_M42_master_v3_finish.fits"),
            Path(r"D:\tmp\e2e_smoke\M42_master_v3_finish.fits"),
        ),
        "M45": (
            Path(r"D:\tmp\e2e_ap36b\M45_160f_M45_master_v3_finish.fits"),
            Path(r"D:\tmp\e2e_smoke\M45_master_v3_finish.fits"),
        ),
        "NGC7293": (
            Path(r"D:\tmp\e2e_ap36b\NGC7293_825f_ngc7293_825_star_2key_finish.fits"),
            Path(r"D:\tmp\e2e_825f\ngc7293_825_star_2key_finish.fits"),
        ),
        "C34_LP": (
            Path(r"D:\tmp\e2e_ap36b\C34_LP_C34_LP_work_finish.fits"),
            Path(r"D:\tmp\audit_5objects\after_fix\C34_LP_work_finish.fits"),
        ),
    }

    data = {k: _run_case_layers(*paths, sep=sep) for k, paths in cases.items()}

    # =========================================================================
    # PART 1: M42 Trapezium (965, 1832) Cauliflower Root Cause
    # =========================================================================
    print("\n=== PART 1: M42 Trapezium (965, 1832) Cauliflower Root-Cause Audit ===", flush=True)
    m42 = data["M42"]
    tx, ty = 965, 1832
    for label, arr in [
        ("1_SingleLayer_6acc356", m42["pha1_01"]),
        ("2_v2c_Starless_st", m42["sl_01"]),
        ("3_v2c_Pure_Screen", m42["pure_screen_01"]),
        ("3b_v2c_Screen_preAP36a", m42["recomp_pre_hdr"]),
        ("4_v2c_Final_postAP36a", m42["final_01"]),
    ]:
        qs, clip = _box_stats(arr, tx, ty, half=60)
        print(f"  {label:24s}: [min,p50,p95,p99,max]={[round(x,4) for x in qs]} | clip>=0.99={clip:.2f}%", flush=True)

    b_pre = m42["recomp_pre_hdr"][ty - 60 : ty + 60, tx - 60 : tx + 60]
    b_post = m42["final_01"][ty - 60 : ty + 60, tx - 60 : tx + 60]
    b_pure = m42["pure_screen_01"][ty - 60 : ty + 60, tx - 60 : tx + 60]
    d_hdr = b_post - b_pre
    d_rec = b_pre - b_pure
    print(
        f"  |Final_postAP36a - Screen_preAP36a| in 120x120: std={float(np.std(d_hdr)):.5f}, "
        f"mean_abs={float(np.mean(np.abs(d_hdr))):.5f}, max_abs={float(np.max(np.abs(d_hdr))):.5f} | "
        f"max|recompose_sparkling - pure_screen|={float(np.max(np.abs(d_rec))):.6f}",
        flush=True,
    )

    # =========================================================================
    # PART 2: M45 Alcyone (910, 1766) & C34_LP 52 Cygni (558, 1010) 1D Radial Profiles
    # =========================================================================
    print("\n=== PART 2: 1D Concentric Radial Profiles (r = 0..48 px, step = 2 px) ===", flush=True)
    for cname, (cx0, cy0) in [("M45", (910, 1766)), ("C34_LP", (558, 1010))]:
        d = data[cname]
        sub_p = d["pre_lin"][cy0 - 25 : cy0 + 26, cx0 - 25 : cx0 + 26]
        ly, lx = np.unravel_index(int(np.argmax(sub_p.mean(axis=2))), sub_p.shape[:2])
        px, py = cx0 - 25 + int(lx), cy0 - 25 + int(ly)
        print(f"{cname}: nominal=({cx0},{cy0}), exact linear peak=({px},{py}), pre_lin peak={d['pre_lin'][py, px].round(1)}", flush=True)
        layers_map = {
            "Orig_lin": d["pre_lin"],
            "Sl_lin": d["sl_lin"],
            "St_lin": d["st_lin"],
            "Single": d["pha1_01"],
            "Sl_st": d["sl_01"],
            "St_st": d["st_01"],
            "PureScr": d["pure_screen_01"],
            "Final": d["final_01"],
        }
        bins, prof = _radial_profile(layers_map, px, py, r_max=48, step=2)
        _print_radial_summary(f"{cname} centered at ({px},{py})", bins, prof)

    # =========================================================================
    # PART 3: Starless-Deep Two-Lock Audit across 4 Holdouts
    # =========================================================================
    print("\n=== PART 3: Starless-Deep Two-Lock Audit (SNR Gate vs Noise Budget <= 0.020) ===", flush=True)
    _rs = get_finish_rust()
    print(
        f"{'Holdout':9s} | {'B0':>6s} | {'sig':>5s} | {'snrP95':>6s} | {'snrP98':>6s} | {'snrP99':>6s} | "
        f"{'snrP99.5':>8s} | {'frac>3s%':>8s} | {'snrMed>3s':>9s} | {'sigOut0':>7s} | {'cap0.02?':>8s}",
        flush=True,
    )
    for cname in ("M45", "M42", "NGC7293", "C34_LP"):
        d = data[cname]
        sl_scnr = d["sl_scnr"]
        anchor = d["anchor"]
        lum = luminance(sl_scnr).astype(np.float32, copy=False)
        hh, ww = lum.shape
        y0, x0 = int(round(0.06 * hh)), int(round(0.06 * ww))
        interior = np.ascontiguousarray(lum[y0 : hh - y0, x0 : ww - x0], dtype=np.float32)
        med0, mad0 = _rs.median_mad_f32_rs(interior)
        sky_s = np.ascontiguousarray(interior[interior <= float(med0) + 2.5 * float(mad0)], dtype=np.float32)
        b0_f, sig_f = _rs.median_mad_f32_rs(sky_s)
        b0, sig = float(b0_f), max(float(sig_f), 1e-6)

        p95 = float(_rs.percentile_f32_rs(interior, 95.0))
        p98 = float(_rs.percentile_f32_rs(interior, 98.0))
        p99 = float(_rs.percentile_f32_rs(interior, 99.0))
        p995 = float(_rs.percentile_f32_rs(interior, 99.5))
        act = interior[interior > b0 + 3.0 * sig]
        frac_3s = float(act.size * 100.0 / max(interior.size, 1))
        snr_act = float((np.median(act) - b0) / sig) if act.size > 0 else 0.0

        span = max(float(anchor.hi) - float(anchor.lo), 1e-6)
        h_step = max(0.05 * sig, 1e-5 * span)
        xs = np.power(
            np.clip([(b0 - h_step - float(anchor.lo)) / span, (b0 + h_step - float(anchor.lo)) / span], 0.0, 1.0),
            float(anchor.gamma),
        )
        ys = ghs_payne_curve(xs, float(anchor.d1), float(anchor.sp1), float(anchor.b1), 0.0, float(anchor.hp))
        sig_out0 = float(((ys[1] - ys[0]) / (2.0 * h_step)) * sig)
        cap_blk = "BLOCKED" if sig_out0 >= 0.020 else "OPEN"
        print(
            f"{cname:9s} | {b0:6.2f} | {sig:5.3f} | {(p95-b0)/sig:6.2f} | {(p98-b0)/sig:6.2f} | "
            f"{(p99-b0)/sig:6.2f} | {(p995-b0)/sig:8.2f} | {frac_3s:7.2f}% | {snr_act:9.2f} | {sig_out0:7.5f} | {cap_blk:>8s}",
            flush=True,
        )

    # =========================================================================
    # PART 4: 4K ms Profile
    # =========================================================================
    _profile_4k(sep)

    # =========================================================================
    # PART 5: Export Diagnostic 3x4 PNG (160x160 zoomed 2x -> 320x320)
    # =========================================================================
    out_png = Path(r"D:\tapcode\starless_lab_v1\outputs\audit_v2c_root_causes.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    pw = 320

    rows = [
        [
            ("M42 | Single-Layer", _crop160(data["M42"]["pha1_01"], 965, 1832)),
            ("M42 | Starless_st", _crop160(data["M42"]["sl_01"], 965, 1832)),
            ("M42 | Screen pre AP36a", _crop160(data["M42"]["recomp_pre_hdr"], 965, 1832)),
            ("M42 | Final post AP36a", _crop160(data["M42"]["final_01"], 965, 1832)),
        ],
        [
            ("M45 Alcyone | Single-Layer", _crop160(data["M45"]["pha1_01"], 910, 1766)),
            ("M45 Alcyone | Starless_st", _crop160(data["M45"]["sl_01"], 910, 1766)),
            ("M45 Alcyone | Pure Screen", _crop160(data["M45"]["pure_screen_01"], 910, 1766)),
            ("M45 Alcyone | Final (recomp)", _crop160(data["M45"]["final_01"], 910, 1766)),
        ],
        [
            ("C34 52Cyg | Single-Layer", _crop160(data["C34_LP"]["pha1_01"], 558, 1010)),
            ("C34 52Cyg | Starless_st", _crop160(data["C34_LP"]["sl_01"], 558, 1010)),
            ("C34 52Cyg | Pure Screen", _crop160(data["C34_LP"]["pure_screen_01"], 558, 1010)),
            ("C34 52Cyg | Final (recomp)", _crop160(data["C34_LP"]["final_01"], 558, 1010)),
        ],
    ]

    canvas = Image.new("RGB", (pw * 4 + 12, pw * 3 + 8), (30, 30, 30))
    for r_i, row in enumerate(rows):
        for c_i, (title, crop) in enumerate(row):
            im = Image.fromarray(_to_u8(crop)).resize((pw, pw), Image.Resampling.NEAREST)
            im = _label(im, title)
            canvas.paste(im, (c_i * (pw + 4), r_i * (pw + 4)))
    canvas.save(out_png)
    print(f"\nSaved audit PNG -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
