---
tags: [module, ai]
aliases: [ai, Alcyone, ONNX]
cap-nhat: 2026-11-16
nguon: [src/astrostack/ai/, docs/09_HANDOFF.md]
---

# ai

> [!summary] Vai trò
> Hai nhóm hoàn toàn khác nhau: (1) **agent workflow** — phân tích dataset rồi đề xuất cấu hình; (2) **denoiser** — Alcyone (train local) và ONNX (inference).

## 1. Agent workflow

```
ImageAnalyzer.analyze_dataset(dir)
 → WorkflowPlanner.generate_workflow(analysis)
 → AstroStackAgent.auto_process(...)
```

- `_classify_header` đoán loại frame (light/dark/flat/bias) từ header.
- `recommend_config(analysis)` trả giá trị cụ thể cho Processing panel.
- `auto_configure` là hook pre-stack.
- Có `acquire/release` để tránh 2 agent chạy cùng lúc.

## 2. Alcyone (denoiser tự train)

| Thành phần | Việc |
|---|---|
| `AlcyoneUNet` | U-Net 4 mức (24/48/96/192), residual noise-subtractor |
| `AlcyoneLoss` | weighted L2 + matched-filter + aperture-flux (+ distillation) |
| `synth_noise.py` | sinh cặp (noisy, clean, weight) từ mô hình cảm biến đo được |
| `train_guard.py` | tripwire sớm: loss plateau, NaN, heartbeat |
| `battery_report.py` | gộp nhiều seed |
| `real_holdout.py` | 4 hợp đồng trên field thật (M87) |

Triết lý: **không train trên ảnh thật rồi tự khen**. Train trên synthetic khớp thống kê noise, verify trên holdout thật với gate định lượng.

> [!note] Trạng thái train (kiểm kê 11-16 → A1–A6 11-17, `reports/research_20261109/PLAN_ALCYONE_FIRST.md` §14–§14.9)
> **Chưa có model đạt D1–D9. Model tốt nhất = `run_v4_s12`** (battery 5/9 · D9 faint **1,033** · master star 1,009 / faint 1,038 · M87 holdout flux +2,9 %, noise ×0,175, phantom 0). Cấu hình σ4,0/corr0,72 thắng σ2,8 ⇒ spec §12.4 phục hồi, drift v5 bị bác.
> ⚠️ **Chẩn đoán 2026-11-17 (card 58–59) — Alcyone KHÔNG ăn tín hiệu, nó dọn quá YẾU:** `removed/signal` theo band = +0,064 / −0,067 / −0,079 / −0,030 (âm = cộng thêm) ⇒ không có shrinkage bias trên M42; nhưng **noise chỉ 0,75–1,04** (M45 và Eagle **không dọn gì**), và đổi σ 4,0→5,46→10,9 **không sửa được** ⇒ bảo thủ nằm trong **training** (L2 shrink + hai số hạng loss phạt trừ flux + chỉ 2 field×1 mức σ), không phải ở contract σ. **Starlet cổ điển dọn mạnh 7× (0,109) nhưng hỏng theo field** (M45 faint **+65 %**, Eagle star **−59 %**) ⇒ "dọn mạnh" và "bảo toàn" không cùng tối ưu bằng một ngưỡng toàn cục. **Whitening bị bác**: ρ1 master thật **0,80–0,94** (không phải 0,7) ⇒ faint −96 / star 3,30. **ZWO**: 0,777 faint / 0,305 star (card 57).
> 🔎 **Khoảng trống đột phá**: chưa phương pháp nào (kể cả ZWO thương mại) đạt noise ≤0,35 + faint/star ±2–5 % trên ≥3 field. Đường đi: **AQC** (confidence học theo pixel×scale, PoC ADRC đã đưa M45 1,654→1,151) · **N2N miền frame** (chưa thử, khác bản chất cặp half-stack đã bị bác) · **σ̂ uncertainty map** · **benchmark đối ngoại**. Card 58–59 + plan §14.14.
> **Nhánh N2N (train trên cặp half-stack) đã bị bác bằng đo (plan §14.7–14.9)**: `v6_s11` **ăn 28 % bụi tinh vân** (D9 faint 0,724, P8 faint 0,54–0,60) trong khi sao thật vẫn nguyên (P6 0,999) ⇒ gate **G5+P8+D9 chặn đúng lúc**; sweep cường độ 1e-4→5e-6 cho thấy arm nhẹ chỉ **tiến về INIT** và đổi lại fwhm 1,447 (PSF nở 45 %). Cơ chế: **PSF cặp (8,3–10,0 px) ≠ PSF triển khai (7,7 px)**.
> Còn mở: **G2 null**, **G3 whiteness** (ρ1 −0,60), **P5 chroma 7,81e-3** (tol 1e-3 — nguồn lo của AP-22). Root-cause s12 chết: nvlddmkm Event 153 (driver GPU). Mọi thứ train ở `alcyone_lab/` (snapshot chỉ-đọc ghim commit, TEMP ép về D: vì ổ C 94 %) — **không đụng `src/` đang xây dở (AP-4)**; file kho `alcyone.onnx` là bản v1 canary@16 âm, **không dùng**.

## 3. ONNX / N2V

- `OnnxDenoiser.denoise_tiled`: tile + overlap + feathered blend; có `chroma` mode.
- `wavelet_chroma_denoise`: shrinkage chroma kiểu Siril/PixInsight.
- `n2v.train_n2v`: train self-supervised trên chính stack rồi export ONNX. Chỉ an toàn khi train trên đúng stack đó.

## Bẫy

> [!warning] Job train dài phải launch console-detached
> Intel Fortran RTL (MKL) abort `forrtl: error (200)` khi cửa sổ console bị đóng — đã mất 3 run. Dùng `astro_models/_launch_detached.py` + `_supervise.sh` (`DETACHED_PROCESS`). Đừng launch từ shell bạn sẽ đóng.

- `torch.onnx.export` in "✅" → cần `PYTHONUTF8=1`; `python -I` bỏ env var → `UnicodeEncodeError` cp1252.
- N2V trên stack khác distribution là OOD, có thể ăn tín hiệu mờ.
- Battery report cần nhiều seed; một seed không nói gì.

## Test bảo vệ

`test_ai_agent.py`, `test_ai_autocfg.py`, `test_alcyone_contract.py`, `test_onnx_luma.py`, `test_synth_noise.py`, `test_train_guard.py`, `test_real_holdout.py`.

## Liên kết

- [[postprocess và background]] · [[Gotchas#Vận hành]] · [[Nợ kỹ thuật và rủi ro]] · [[Bản đồ báo cáo và research]]

> [!question]- Tự kiểm tra
> 1. Vì sao train trên synthetic thay vì ảnh thật?
> 2. Ba loss của Alcyone bảo vệ điều gì?
> 3. Vì sao job train phải detached?
