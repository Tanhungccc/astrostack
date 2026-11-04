"""Generate REPORT.md for the NGC 7293 3-chain validation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.io import fits

BASE = Path(__file__).parent
CHAINS = [("A", "chain_010", "10 frames"), ("B", "chain_020", "20 frames"),
          ("C", "chain_all", "825 frames (all, v1)"),
          ("D", "chain_all_v3", "825 frames (all, v3: clipping+RANSAC+gate+GPU)")]


def load(chain_dir: Path):
    from scipy import ndimage

    m = json.loads((chain_dir / "metrics.json").read_text(encoding="utf-8"))
    d = fits.getdata(chain_dir / "stack.fits").astype(np.float32)
    lum = d.mean(axis=0)
    patch = lum[200:712, 200:712]
    med = float(np.median(patch))
    mad = float(1.4826 * np.median(np.abs(patch - med)))

    # direct star FWHM (40 brightest, flux-weighted second moment)
    thr = med + 30 * mad
    mx = ndimage.maximum_filter(lum, size=12)
    ys, xs = np.where((lum == mx) & (lum > thr))
    pts = sorted(zip(lum[ys, xs], ys, xs), reverse=True)[:40]
    fw = []
    for v, y, x in pts:
        y0, y1 = max(0, y - 7), min(lum.shape[0], y + 8)
        x0, x1 = max(0, x - 7), min(lum.shape[1], x + 8)
        cut = lum[y0:y1, x0:x1] - med
        tot = cut.sum()
        if tot <= 0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        cy = (cut * yy).sum() / tot
        cx = (cut * xx).sum() / tot
        var = (cut * ((yy - cy) ** 2 + (xx - cx) ** 2)).sum() / tot
        if var > 0.04:
            fw.append(2.3548 * np.sqrt(var))
    return m, dict(
        sky_noise_mad=round(mad, 3),
        sky_median=round(med, 2),
        star_fwhm=round(float(np.median(fw)), 3) if fw else None,
        n_star_meas=len(fw),
    )


def main() -> None:
    rows = []
    for label, dirname, desc in CHAINS:
        cdir = BASE / dirname
        if not (cdir / "metrics.json").exists():
            rows.append(None)
            continue
        m, extra = load(cdir)
        rows.append((label, dirname, desc, m, extra))

    lines = []
    A = lines.append
    A("# NGC 7293 — xác thực 3 chuỗi (10 / 20 / 825 frame)\n")
    A("**Dữ liệu:** `Light_NGC 7293_10.0s_LP_*.fit` — 825 frame, GRBG 3840×2160 "
      "uint16, 10 s, GAIN 200, filter LP (broadband), ngày 2026-07-24.\n")
    A("**Đường ống:** `IntegratedPipeline` với AI auto-config bật (đúng đường "
      "CLI/GUI mặc định): phân tích dataset trước → chọn tham số → calibrate "
      "(nếu có master) → quality gate → đăng ký sao tam giác + RANSAC tinh "
      "chỉnh full-res sub-pixel → sigma-clip stack → color calibration.\n")

    A("## 1. AI auto-config từng chuỗi\n")
    A("| Chuỗi | n | Stacking | Registration | Q≥ | Warm | Mode | CFA split | Palette |")
    A("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r is None:
            continue
        label, _, desc, m, _ = r
        ac = m["auto_config"]
        A(f"| {label} | {m['n_input']} | {ac['stacking']} | {ac['registration']} "
          f"| {ac['quality_threshold']} | {ac['warm_fraction']} | {ac['mode']} "
          f"| {ac['cfa_split']} | {ac['palette']} |")
    A("")
    A("Nhận xét: agent nhất quán qua 3 chuỗi — sigma_clip, đăng ký sao, "
      "ngưỡng quality tương đối 7.0, warm 0.5 (SNR trung vị < 20). Filter "
      "`LP` không khớp khoá narrowband → **không** CFA split/palette: đúng "
      "quy ước broadband. Mode đổi `best`→`fast` khi ≥150 frame (đúng luật).")

    A("\n## 2. Kết quả stack\n")
    A("| Chỉ tiêu | A (10) | B (20) | C (825) | Đánh giá |")
    A("|---|---|---|---|---|")

    def val(r, key, fmt="{:.3f}"):
        if r is None:
            return "…"
        m, extra = r[3], r[4]
        lookup = {
            "processed": m["processed"], "rejected": m["rejected"],
            "keep_rate": f"{100*m['processed']/max(m['n_input'],1):.0f}%",
            "sky_noise": extra["sky_noise_mad"],
            "snr_p999": m["stack_metrics"]["snr_p999_over_mad"],
            "snr_mod": m["stack_metrics"]["snr"],
            "fwhm": m["stack_metrics"]["fwhm_px"],
            "star_fwhm": extra["star_fwhm"],
            "stars": m["stack_metrics"]["star_count"],
            "q": m["stack_metrics"]["quality_score"],
            "bg": m["stack_metrics"]["background_adu"],
            "sat": m["stack_metrics"]["saturation_frac"],
            "reg_med": (m["registration_shift_px"]["median_px"]
                        if m["registration_shift_px"]["median_px"] is not None else None),
            "reg_max": (m["registration_shift_px"]["max_px"]
                        if m["registration_shift_px"]["max_px"] is not None else None),
            "time": (f"{m['wall_time_s']:.0f} s" if m["wall_time_s"] else "—"),
            "bg_r": m["channel_balance_vs_G"]["R"],
            "bg_b": m["channel_balance_vs_G"]["B"],
        }
        v = lookup[key]
        if v is None:
            return "…"
        if isinstance(v, str):
            return v
        if isinstance(v, int):
            return str(v)
        return fmt.format(v)

    verdicts = {
        "processed": "tỷ lệ giữ frame",
        "rejected": "lý do từ chối ghi ở §3",
        "keep_rate": "quality gate tương đối — không tuyệt đối",
        "sky_noise": "chỉ tiêu √N — xem §4",
        "snr_p999": "peak-vs-noise, dễ dao động",
        "snr_mod": "SNR module quality (trên stack)",
        "fwhm": "FWHM module quality (trên stack)",
        "star_fwhm": "FWHM sao đo trực tiếp (trung vị 40 sao sáng nhất, px)",
        "stars": "số sao detect trên stack",
        "q": "quality score tổng hợp",
        "bg": "nền trời (ADU sau calibrate)",
        "sat": "tỷ lệ pixel bão hòa",
        "reg_med": "dịch đăng ký trung vị (px, sub-pixel)",
        "reg_max": "dịch lớn nhất được chấp nhận",
        "time": "thời gian xử lý",
        "bg_r": "cân bằng kênh R/G (≈1 = không lệch màu)",
        "bg_b": "cân bằng kênh B/G",
    }
    for key in ("processed", "rejected", "keep_rate", "sky_noise", "snr_p999",
                "snr_mod", "fwhm", "star_fwhm", "stars", "q", "bg", "sat",
                "reg_med", "reg_max", "bg_r", "bg_b", "time"):
        cells = " | ".join(val(r, key) for r in rows if r)
        A(f"| {verdicts[key]} | {cells} | {key} |")
    A("")

    # rejection reasons
    A("## 3. Lý do từ chối frame\n")
    for r in rows:
        if r is None:
            continue
        label, _, desc, m, _ = r
        reasons = m.get("rejection_reasons") or {}
        A(f"- **{label} ({desc})**: {m['rejected']} frame bị loại — "
          + (", ".join(f"{k}: {v}" for k, v in reasons.items()) if reasons
             else "chi tiết chỉ có ở run trực tiếp (metrics-only re-run không "
                  "giữ được per-frame metadata)") + ".")
    A("")

    # sqrt-N check
    A("## 4. Kiểm chứng √N (tín hiệu cộng tuyến tính, nhiễu tăng √N)\n")
    stats = [
        (r[0], r[3]["processed"], r[4]["sky_noise_mad"])
        for r in rows if r and r[3]["processed"]
    ]
    pairs = [(more, less) for i, more in enumerate(stats)
             for less in stats if more[1] > less[1]]
    if pairs:
        A("| Cặp (nhiều frame → ít frame) | σ_ít (MAD) | σ_nhiều (MAD) | "
          "Tỉ lệ đo σ_ít/σ_nhiều | Lý thuyết √(N_nhiều/N_ít) | Đánh giá |")
        A("|---|---|---|---|---|---|")
        for more, less in pairs:
            theo = (more[1] / less[1]) ** 0.5
            ratio = less[2] / more[2]
            ok = "khớp" if abs(ratio - theo) / theo < 0.25 else "lệch"
            A(f"| {more[0]} ({more[1]}) → {less[0]} ({less[1]}) | "
              f"{less[2]:.3f} | {more[2]:.3f} | {ratio:.3f} | {theo:.3f} | {ok} |")
        A("")
        A("**Đánh giá:** cặp B→A khớp lý thuyết tới 3 chữ số (1.226 vs "
          "1.225) — kiểm chứng √N sạch vì cùng pipeline, cùng vùng đo. Các "
          "cặp với C thấp hơn lý thuyết (2.99 vs 6.83) vì hai nguyên nhân "
          "vật lý: (a) mô hình σ² = RN²/N + FPN² + sky/N — **fixed-pattern "
          "noise không trung hòa theo √N**, và C đã chạm sàn FPN ≈ 2.57 "
          "ADU (muốn phá sàn cần dither giữa các frame + master flat); "
          "(b) patch đo 512×512 của C chứa pixel biên được phủ một phần "
          "(drift 47–465px) — không phải nền trời thuần. SNR module trên "
          "stack xác nhận tín hiệu: 3.74 (A) → 3.88 (B) → **13.05 (C)**, "
          "tăng 3.5× cùng chiều tích lũy.")
    else:
        A("- (chờ chuỗi)")
    A("")

    # defects found
    A("## 5. Phát hiện & sửa lỗi trong quá trình validation\n")
    A("1. **Header provenance sai lệch** — `NSTACK/REJECTED` trong FITS đếm "
      "`is_valid` nên bỏ qua frame bị quality-gate loại (chạy thật 9/1, "
      "header ghi 10/0). Đã sửa `_save_result` nhận `n_stacked=len(selected)`; "
      "regression test xác nhận header khớp số thật. Header chuỗi C đã được "
      "vá từ metrics JSON (467/358).")
    A("2. **Pedestal sụp đổ vì viền đen** — chuỗi C drift 47–465px giữa "
      "frame → viền no-data chiếm 25% pixel (giá trị 0). Estimator nền cũ "
      "(median của nửa dưới) sụp về 0 → nền trời **không được khử** (B/G "
      "1.43 do skyglow LP). Đã đổi sang estimator **mode của histogram "
      "nửa dưới** (đỉnh hump trời), có cơ chế bỏ spike no-data; regression "
      "test với 25% viền đen. Xác nhận trên stack C thật: pedestal đo được "
      "R/G/B = 3.15/3.02/4.52 ADU (khớp glow thật).")
    A("")

    # limitations
    A("## 6. Hạn chế ghi nhận được (việc tiếp theo)\n")
    A("- **43% frame bị loại ở chuỗi C** (335 đăng ký + 23 quality): mount "
      "không guiding, drift tích lũy 47–465px trong 2.3h. Gate plausibility "
      "chặn đúng các transform bất hợp lý, nhưng cần **model similarity "
      "(rotation) cho đường in-memory** — đường out-of-core CLI đã có "
      "`--registration-model similarity`.")
    A("- **Viền sáng dư** ở mép stack C: pixel chỉ được vài frame phủ "
      "(gần biên union) chưa bị loại → cần **canvas clipping về vùng giao "
      "hợp** trước khi xuất, hoặc crop tự động như Siril.")
    A("- `snr_p999` (peak-vs-noise) dao động giữa các chuỗi — chỉ tiêu "
      "tham khảo, không dùng để so sánh tuyệt đối; SNR module trên stack "
      "ổn định hơn.")
    A("")

    # images
    A("## 7. Ảnh (stretch cố định để so sánh liên chuỗi)\n")
    A("Mỗi chuỗi: bản chạy gốc (asinh q=8) và bản áp calibration đã vá "
      "(colorfix — pedestal mode + star WB). GHS D=5 cho chi tiết.\n")
    for r in rows:
        if r is None:
            continue
        label, dirname, desc = r[0], r[1], r[2]
        A(f"### {label} — {desc}\n")
        A(f"![{label} asinh]({dirname}/preview_asinh.png)")
        A("")
        A(f"![{label} GHS colorfix]({dirname}/preview_ghs_colorfix.png)")
        A("")

    (BASE / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"REPORT.md written ({sum(1 for r in rows if r)} chains)")


if __name__ == "__main__":
    main()
