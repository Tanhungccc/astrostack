---
tags: [module, ai]
aliases: [ai, Alcyone, ONNX]
cap-nhat: 2026-11-11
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
