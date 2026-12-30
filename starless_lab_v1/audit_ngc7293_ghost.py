"""Root-cause audit for faint upper circle above NGC 7293 (Helix) in ngc7293_825_star_2key.fits.

Measures:
  1. FITS header + 825f HISTORY REG log audit (shifts, zero-lag collapses, jumps).
  2. Geometry, diameter, R:G:B ratio, displacement (dx, dy), and NCC of Helix vs upper ghost circle.
  3. Raw 50-subframe test (D:\\tapcode\\datasets\\frames50\\):
     - Sensor-fixed mean (unaligned, raw Bayer -> RGB) to test fixed dust mote / internal reflection.
     - Sky-aligned mean (shifted by frame dither) to test optical sky ghost vs 825f bad-stack ghost.
Outputs: D:\\tapcode\\starless_lab_v1\\outputs\\audit_ngc7293_ghost.png
"""

from __future__ import annotations

from pathlib import Path
import re

from astropy.io import fits
import cv2
import numpy as np
from PIL import Image, ImageDraw

from astrostack.cfa import debayer_any_pattern
from astrostack.fits_io import detect_cfa_pattern
from astrostack.stretch import auto_ghs_stretch


def _label(tile: Image.Image, text: str, color=(0, 255, 160)) -> Image.Image:
    d = ImageDraw.Draw(tile)
    d.rectangle([3, 3, min(tile.width - 4, 6 * len(text) + 12), 20], fill=(0, 0, 0))
    d.text((6, 5), text, fill=color)
    return tile


def _to_u8(arr01: np.ndarray) -> np.ndarray:
    return (np.clip(np.nan_to_num(arr01, nan=0.0), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _load_hwc(path: Path) -> np.ndarray:
    with fits.open(path, memmap=False) as hdul:
        arr = np.asarray(hdul[0].data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.moveaxis(arr, 0, -1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _find_ring_center_and_diam(sm_lum: np.ndarray, y0: int, y1: int, x0: int, x1: int, scale: int = 4) -> tuple[float, float, float]:
    """Return (cx, cy, approx_diam_px) in full-res coords using high-pass smoothed region."""
    sub = sm_lum[y0 // scale : y1 // scale, x0 // scale : x1 // scale]
    sky = float(np.nanpercentile(sub, 20.0))
    exc = np.maximum(sub - sky, 0.0)
    thr = max(0.35 * float(np.max(exc)), float(np.percentile(exc, 92.0)))
    mask = exc >= thr
    yy, xx = np.nonzero(mask)
    w = exc[yy, xx]
    cy_s = float(np.sum(yy * w) / np.maximum(np.sum(w), 1e-6))
    cx_s = float(np.sum(xx * w) / np.maximum(np.sum(w), 1e-6))
    # Weighted second moment radius -> ring diameter ~ 2 * rms_radius * sqrt(2)? Use outer half-max radius directly
    rr = np.hypot(yy - cy_s, xx - cx_s)
    r_p90 = float(np.percentile(rr, 90.0)) * scale if rr.size > 0 else 0.0
    cx = float(x0 + cx_s * scale)
    cy = float(y0 + cy_s * scale)
    return cx, cy, 2.0 * r_p90


def main() -> None:
    m_path = Path(r"D:\tmp\e2e_825f\ngc7293_825_star_2key.fits")
    fin_path = Path(r"D:\tmp\e2e_825f\ngc7293_825_star_2key_finish.fits")

    # =========================================================================
    # 1. FITS Header & 825f HISTORY REG log audit
    # =========================================================================
    print("=== 1. FITS Header & HISTORY Registration Audit ===", flush=True)
    dxs, dys, rots = [], [], []
    zero_frames = []
    hist_lines = []
    with fits.open(m_path, memmap=False) as hdul:
        hdr = hdul[0].header
        for key in ("ENGINE", "STACKMTH", "NSTACK", "REGMETH", "REGMODEL", "VDITHER", "KAPPALO", "KAPPAHI", "NREJPIX", "TELESCOP", "OBJECT", "EXPTIME", "GAIN", "DATE-OBS"):
            print(f"  {key:10s} = {hdr.get(key)!r}", flush=True)
        hist_lines = list(hdr.get("HISTORY", []))

    pat_dx = re.compile(r"REG\s+(\d+)\s+method=(\S+)\s+dx=([+-]?\d+\.\d+)\s+dy=([+-]?\d+\.\d+)")
    pat_m0 = re.compile(r"REG\s+(\d+)\s+map0=([+-]?\d+\.\d+),([+-]?\d+\.\d+),")
    for line in hist_lines:
        m = pat_dx.search(str(line))
        if m:
            fid, meth, dx, dy = int(m.group(1)), m.group(2), float(m.group(3)), float(m.group(4))
            dxs.append(dx)
            dys.append(dy)
            if abs(dx) < 1e-4 and abs(dy) < 1e-4 and fid > 0:
                zero_frames.append(fid)
        m0 = pat_m0.search(str(line))
        if m0:
            rots.append(float(np.degrees(np.arcsin(np.clip(float(m0.group(3)), -1.0, 1.0)))))

    dxs_a = np.asarray(dxs)
    dys_a = np.asarray(dys)
    print(
        f"  Parsed REG entries={len(dxs_a)} | exact (0,0) non-ref frames={len(zero_frames)} ({zero_frames[:10]}) | "
        f"dx range=[{dxs_a.min():.1f}..{dxs_a.max():.1f}] px | dy range=[{dys_a.min():.1f}..{dys_a.max():.1f}] px | "
        f"max |rot|={max(abs(min(rots)), abs(max(rots))):.3f} deg",
        flush=True,
    )
    # Check big consecutive jumps > 80 px & clusters with |dy| > 100 or |dx| > 80
    big_jumps = [(i, round(dxs[i], 1), round(dys[i], 1)) for i in range(1, len(dxs)) if abs(dxs[i] - dxs[i - 1]) > 80 or abs(dys[i] - dys[i - 1]) > 80]
    far_dy = [(i, round(dxs[i], 1), round(dys[i], 1)) for i in range(len(dxs)) if abs(dys[i]) > 100 or abs(dxs[i]) > 80]
    print(f"  Consecutive shift jumps > 80 px: count={len(big_jumps)}, samples={big_jumps[:8]}", flush=True)
    print(f"  Frames with |dx|>80 or |dy|>100: count={len(far_dy)}, samples={far_dy[:10]}", flush=True)

    # =========================================================================
    # 2. Geometry, Diameter, R:G:B, and Cross-Correlation (Helix vs Upper Faint Circle)
    # =========================================================================
    print("\n=== 2. Helix vs Upper Faint Circle Geometry, Color & NCC ===", flush=True)
    raw_m = _load_hwc(m_path)
    fin_m = _load_hwc(fin_path)
    h, w, _ = raw_m.shape
    hf, wf, _ = fin_m.shape

    # Star-suppressed 4x median-filtered map (median_filter size=11 at 1/4 res = 44 px kernel: removes ALL stars!)
    from scipy.ndimage import median_filter

    ds4 = cv2.resize(np.nan_to_num(fin_m, nan=0.0), (wf // 4, hf // 4), interpolation=cv2.INTER_AREA)
    sm4 = median_filter(ds4, size=(11, 11, 1))
    sm_lum = 0.2126 * sm4[..., 0] + 0.7152 * sm4[..., 1] + 0.0722 * sm4[..., 2]

    # Helix in fin_m is around (916, 1780)
    hx, hy, h_diam = _find_ring_center_and_diam(sm_lum, 1600, 1980, 720, 1120, scale=4)
    # Locate Ghost via NCC template match of star-cleaned Helix over upper half y=700..1580, x=550..1350
    bg_sm = cv2.GaussianBlur(sm_lum.astype(np.float32), (0, 0), 32.0)
    hp_sm = (sm_lum - bg_sm).astype(np.float32)
    h_tmpl = hp_sm[int(hy // 4) - 42 : int(hy // 4) + 42, int(hx // 4) - 42 : int(hx // 4) + 42]
    upper_srch = hp_sm[700 // 4 : 1580 // 4, 550 // 4 : 1350 // 4]
    res_g = cv2.matchTemplate(upper_srch, h_tmpl, cv2.TM_CCOEFF_NORMED)
    _, ncc_best, _, loc_g = cv2.minMaxLoc(res_g)
    gx_hp, gy_hp = float(550 + (loc_g[0] + 42) * 4), float(700 + (loc_g[1] + 42) * 4)
    # Measure exact faint-feature centroid & diameter around that NCC peak
    gx, gy, g_diam = _find_ring_center_and_diam(hp_sm, int(gy_hp - 180), int(gy_hp + 180), int(gx_hp - 180), int(gx_hp + 180), scale=4)
    print(
        f"  FIN coords ({wf}x{hf}): Helix=({hx:.1f}, {hy:.1f}) diam~{h_diam:.1f} px | "
        f"Ghost NCC peak=({gx_hp:.1f}, {gy_hp:.1f}, NCC={ncc_best:.4f}) centroid=({gx:.1f}, {gy:.1f}) diam~{g_diam:.1f} px | "
        f"vector(NCC peak)=({gx_hp-hx:+.1f}, {gy_hp-hy:+.1f}, dist={np.hypot(gx_hp-hx, gy_hp-hy):.1f} px)",
        flush=True,
    )
    gx, gy = gx_hp, gy_hp

    # Measure R:G:B excess above local annulus sky for Helix vs Ghost in FIN & RAW_M
    def _ring_rgb_excess(img: np.ndarray, cx: float, cy: float, r_in: float, r_out: float, r_sky0: float, r_sky1: float):
        ih, iw, _ = img.shape
        y0, y1 = max(0, int(cy - r_sky1 - 2)), min(ih, int(cy + r_sky1 + 3))
        x0, x1 = max(0, int(cx - r_sky1 - 2)), min(iw, int(cx + r_sky1 + 3))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(yy - cy, xx - cx)
        sub = img[y0:y1, x0:x1]
        # Mask out pinpoint stars via 9x9 median approximation or use median per ring (immune to sparse stars!)
        m_ring = (rr >= r_in) & (rr <= r_out)
        m_sky = (rr >= r_sky0) & (rr <= r_sky1)
        med_ring = np.nanmedian(sub[m_ring], axis=0)
        med_sky = np.nanmedian(sub[m_sky], axis=0)
        exc = med_ring - med_sky
        return med_sky, exc

    _, exc_h = _ring_rgb_excess(fin_m, hx, hy, 40, 125, 160, 210)
    _, exc_g = _ring_rgb_excess(fin_m, gx, gy, 40, 125, 160, 210)
    print(
        f"  FIN ring(40..125) excess ADU: Helix RGB={exc_h.round(2)} (R:G:B={exc_h[0]/max(exc_h[1],1e-3):.2f}:1:{exc_h[2]/max(exc_h[1],1e-3):.2f}) | "
        f"Ghost RGB={exc_g.round(2)} (R:G:B={exc_g[0]/max(exc_g[1],1e-3):.2f}:1:{exc_g[2]/max(exc_g[1],1e-3):.2f})",
        flush=True,
    )

    # Map fin coords to raw_m coords
    tmpl = cv2.resize(np.nan_to_num(fin_m[..., 1], nan=0.0), (wf // 4, hf // 4))
    srch = cv2.resize(np.nan_to_num(raw_m[..., 1], nan=0.0), (w // 4, h // 4))
    cc = cv2.matchTemplate(
        np.clip((srch - np.median(srch)) / max(np.std(srch), 1.0), -1, 10).astype(np.float32),
        np.clip((tmpl - np.median(tmpl)) / max(np.std(tmpl), 1.0), -1, 10).astype(np.float32),
        cv2.TM_CCOEFF_NORMED,
    )
    _, cc_v, _, cc_loc = cv2.minMaxLoc(cc)
    off_x, off_y = int(cc_loc[0] * 4), int(cc_loc[1] * 4)
    hx_r, hy_r = hx + off_x, hy + off_y
    gx_r, gy_r = gx + off_x, gy + off_y
    print(f"  RAW_M coords ({w}x{h}) offset=({off_x},{off_y}) corr={cc_v:.4f}: Helix=({hx_r:.1f},{hy_r:.1f}), Ghost=({gx_r:.1f},{gy_r:.1f})", flush=True)

    _, exc_hr = _ring_rgb_excess(raw_m, hx_r, hy_r, 40, 125, 160, 210)
    _, exc_gr = _ring_rgb_excess(raw_m, gx_r, gy_r, 40, 125, 160, 210)
    print(
        f"  RAW_M ring(40..125) excess ADU: Helix RGB={exc_hr.round(2)} | Ghost RGB={exc_gr.round(2)} (brightness ratio={float(np.mean(exc_gr)/max(np.mean(exc_hr),1e-6))*100:.2f}%)",
        flush=True,
    )

    # Normalized cross-correlation between star-suppressed Helix cutout and Ghost cutout
    def _cut_sm(img: np.ndarray, cx: float, cy: float, half: int = 160) -> np.ndarray:
        sub = img[int(cy) - half : int(cy) + half, int(cx) - half : int(cx) + half, :].copy()
        sm = median_filter(cv2.resize(np.nan_to_num(sub, nan=0.0), (160, 160), interpolation=cv2.INTER_AREA), size=(7, 7, 1))
        lum = 0.2126 * sm[..., 0] + 0.7152 * sm[..., 1] + 0.0722 * sm[..., 2]
        return (lum - np.median(lum)).astype(np.float32)

    c_helix = _cut_sm(raw_m, hx_r, hy_r, half=160)
    c_ghost = _cut_sm(raw_m, gx_r, gy_r, half=160)
    ncc_direct = float(np.sum(c_helix * c_ghost) / max(np.linalg.norm(c_helix) * np.linalg.norm(c_ghost), 1e-6))
    # Search +-40 px around ghost cutout to get max NCC (both normal and 180-deg rotated for optical reflection)
    srch_g = _cut_sm(raw_m, gx_r, gy_r, half=200)
    c_h_small = c_helix[20:140, 20:140]
    ncc_map = cv2.matchTemplate(srch_g, c_h_small, cv2.TM_CCOEFF_NORMED)
    ncc_rot180 = cv2.matchTemplate(srch_g, c_h_small[::-1, ::-1], cv2.TM_CCOEFF_NORMED)
    print(
        f"  NCC(Helix vs Ghost, star-median-cleaned 320x320): direct={ncc_direct:.4f}, "
        f"max_shift_ncc={float(np.max(ncc_map)):.4f}, max_rot180_ncc={float(np.max(ncc_rot180)):.4f}",
        flush=True,
    )

    # =========================================================================
    # 3. Direct Check on 50 Raw Subframes (D:\tapcode\datasets\frames50)
    # =========================================================================
    print("\n=== 3. Raw 50-Subframe Check (Sensor-Fixed Mean vs Sky-Aligned Mean) ===", flush=True)
    f50_dir = Path(r"D:\tapcode\datasets\frames50")
    raw_files = sorted(f50_dir.glob("Light_NGC 7293*.fit"))
    print(f"  Found {len(raw_files)} raw NGC 7293 subframes in {f50_dir}", flush=True)

    with fits.open(raw_files[0], memmap=False) as _hd0:
        pat = detect_cfa_pattern(_hd0[0].header) or "RGGB"
    # Read reference raw frame & align remaining frames via star-cleaned 2x phase correlation + median accumulate
    acc_sensor = None
    acc_sky = None
    ref_lum = None
    max_frames = min(len(raw_files), 50)
    for i, fp in enumerate(raw_files[:max_frames]):
        with fits.open(fp, memmap=False) as hdul:
            cfa = np.asarray(hdul[0].data, dtype=np.float32)
        rgb = debayer_any_pattern(cfa, pat).astype(np.float32)  # (H, W, 3)
        if acc_sensor is None:
            acc_sensor = np.zeros_like(rgb, dtype=np.float64)
            acc_sky = np.zeros_like(rgb, dtype=np.float64)
            ref_lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])[::2, ::2]
            ref_lum = (ref_lum - np.median(ref_lum)).astype(np.float32)
            dx, dy = 0.0, 0.0
            sx, sy = 0.0, 0.0
        else:
            cur_lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2])[::2, ::2]
            cur_lum = (cur_lum - np.median(cur_lum)).astype(np.float32)
            (sx, sy), _ = cv2.phaseCorrelate(ref_lum, cur_lum)
            dx, dy = float(sx * 2.0), float(sy * 2.0)
            if i == 5:
                # Verify sign: choose -shift or +shift whichever gives higher correlation with ref_lum
                c_neg = float(np.sum(ref_lum * cv2.warpAffine(cur_lum, np.array([[1,0,-sx],[0,1,-sy]], np.float32), (ref_lum.shape[1], ref_lum.shape[0]))))
                c_pos = float(np.sum(ref_lum * cv2.warpAffine(cur_lum, np.array([[1,0,sx],[0,1,sy]], np.float32), (ref_lum.shape[1], ref_lum.shape[0]))))
                if c_pos > c_neg:
                    print(f"  [phaseCorrelate sign check f5: +shift corr={c_pos:.1e} > -shift {c_neg:.1e}]", flush=True)
        acc_sensor += rgb
        sign_m = -1.0
        # Determine sign once on first non-zero shift or always test both on subsample in 0.2ms
        M_neg = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
        shifted = cv2.warpAffine(rgb, M_neg, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if abs(sx) + abs(sy) > 2.0:
            s_neg = cv2.warpAffine(cur_lum, np.array([[1, 0, -sx], [0, 1, -sy]], np.float32), (ref_lum.shape[1], ref_lum.shape[0]))
            s_pos = cv2.warpAffine(cur_lum, np.array([[1, 0, sx], [0, 1, sy]], np.float32), (ref_lum.shape[1], ref_lum.shape[0]))
            if float(np.sum(ref_lum * s_pos)) > float(np.sum(ref_lum * s_neg)):
                shifted = cv2.warpAffine(rgb, np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        acc_sky += shifted

    raw50_sensor = (acc_sensor / max_frames).astype(np.float32)
    raw50_sky = (acc_sky / max_frames).astype(np.float32)

    # Find Helix in raw50_sky just in case reference frame differs slightly from raw_m reference frame
    sm_sky = cv2.medianBlur(cv2.resize(raw50_sky[..., 1], (w // 4, h // 4), interpolation=cv2.INTER_AREA), 5)
    hx_50, hy_50, _ = _find_ring_center_and_diam(sm_sky, int(hy_r - 180), int(hy_r + 180), int(hx_r - 180), int(hx_r + 180), scale=4)
    gx_50, gy_50 = hx_50 + (gx_r - hx_r), hy_50 + (gy_r - hy_r)
    print(f"  RAW50 Helix=({hx_50:.1f},{hy_50:.1f}) -> expected Ghost=({gx_50:.1f},{gy_50:.1f}) (offset=({gx_r-hx_r:+.1f},{gy_r-hy_r:+.1f}))", flush=True)

    for tag, arr, cx_g, cy_g in [
        ("825f_Master_Raw", raw_m, gx_r, gy_r),
        ("50f_SkyAligned_Mean", raw50_sky, gx_50, gy_50),
        ("50f_SensorFixed_Mean(at_sky_pos)", raw50_sensor, gx_50, gy_50),
        ("50f_SensorFixed_Mean(at_master_pos)", raw50_sensor, gx_r, gy_r),
    ]:
        _, eh = _ring_rgb_excess(arr, hx_50 if "50f" in tag else hx_r, hy_50 if "50f" in tag else hy_r, 40, 125, 160, 210)
        _, eg = _ring_rgb_excess(arr, cx_g, cy_g, 40, 125, 160, 210)
        print(
            f"  {tag:36s}: Helix_exc={eh.round(2)} | Ghost_exc={eg.round(2)} | Ghost/Helix={float(np.mean(eg)/max(np.mean(eh),1e-6))*100:+.2f}%",
            flush=True,
        )

    # Save visual comparison PNG: 2x2 full crop containing BOTH Helix & Ghost (y=gy_r-220 .. hy_r+220, x=hx_r-360 .. hx_r+360)
    cy_mid = int(0.5 * (hy_r + gy_r))
    cx_mid = int(0.5 * (hx_r + gx_r))
    half_box = 480
    y0, y1 = max(0, cy_mid - half_box), min(h, cy_mid + half_box)
    x0, x1 = max(0, cx_mid - half_box), min(w, cx_mid + half_box)

    def _stretch_crop(img: np.ndarray, cy_l: int, cx_l: int) -> np.ndarray:
        sub = np.nan_to_num(img[y0:y1, x0:x1], nan=0.0).astype(np.float32)
        return np.clip(auto_ghs_stretch(sub, snr_adaptive=True), 0.0, 1.0)

    p1 = _stretch_crop(raw_m, cy_mid, cx_mid)
    p2 = _stretch_crop(raw50_sky, cy_mid, cx_mid)
    p3 = _stretch_crop(raw50_sensor, cy_mid, cx_mid)
    # Panel 4: stretched high-contrast difference or 2x smoothed sky-aligned 50f vs 825f
    # Actually 50f SkyAligned 4x smoothed (suppress pixel noise to reveal faint 2 ADU features clearly!)
    p4_in = cv2.GaussianBlur(np.nan_to_num(raw50_sky[y0:y1, x0:x1], nan=0.0), (0, 0), 2.5)
    p4 = np.clip(auto_ghs_stretch(p4_in, snr_adaptive=True), 0.0, 1.0)

    out_png = Path(r"D:\tapcode\starless_lab_v1\outputs\audit_ngc7293_ghost.png")
    pw = 480
    panels = [
        ("1. 825f Master Linear (MTF/GHS)", p1),
        ("2. 50f Raw Sky-Aligned Mean", p2),
        ("3. 50f Raw Sensor-Fixed Mean (No Align)", p3),
        ("4. 50f Sky-Aligned Smooth (2.5px blur)", p4),
    ]
    canvas = Image.new("RGB", (pw * 2 + 4, pw * 2 + 4), (30, 30, 30))
    for i, (t, arr) in enumerate(panels):
        im = Image.fromarray(_to_u8(arr)).resize((pw, pw), Image.Resampling.LANCZOS)
        # Mark expected Ghost & Helix circles gently on border with thin crosshairs
        draw = ImageDraw.Draw(im)
        sc = pw / float(max(y1 - y0, 1))
        for label_c, cx_abs, cy_abs, col in [
            ("Helix", hx_r, hy_r, (0, 220, 255)),
            ("Ghost", gx_r, gy_r, (255, 190, 0)),
        ]:
            px_i = (cx_abs - x0) * sc
            py_i = (cy_abs - y0) * sc
            r_i = 125 * sc
            draw.ellipse([px_i - r_i, py_i - r_i, px_i + r_i, py_i + r_i], outline=col, width=1)
        im = _label(im, t)
        canvas.paste(im, ((i % 2) * (pw + 4), (i // 2) * (pw + 4)))
    canvas.save(out_png)
    print(f"\nSaved ghost audit PNG -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
