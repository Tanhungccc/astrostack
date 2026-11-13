---
tags: [nghien-cuu, chuong-trinh]
aliases: [Chương trình 2026-11, Master triage]
cap-nhat: 2026-11-11
nguon: [reports/program_20261111/00_MASTER_TRIAGE.md]
---

# Chương trình 2026-11

> [!summary] Một câu
> Hệ không thiếu tính năng — nó thiếu **nguồn sự thật**. Triage 2026-11-11 đổi trục từ "thêm method" sang "đo đúng → sửa đúng → tối ưu".

Báo cáo gốc (ngoài vault): `AstroStack/reports/program_20261111/00_MASTER_TRIAGE.md`.

## Mục tiêu gốc — và chỗ lệch

Theo `PROJECT_HISTORY.md` + `README.md`: Windows-first CLI+GUI, out-of-core, CUDA optional, **"no AI model creates or edits image pixels"**. Theo tin nhắn của bạn: work trước → GPU → vượt Siril → AI đột phá.

Đề xuất triage khớp **G1 (work) + G3 (khoa học)**, nhưng lệch **G2 (tiện lợi)**, **G4 (vượt Siril)** và **G5 (AI)**. Đặc biệt: G6 trong README mâu thuẫn với Alcyone (denoiser sửa pixel). Cần chốt lại một câu mục tiêu — xem `06_GOAL_ALIGNMENT.md`.

## 6 phát hiện lớn

1. **122 module / 54.832 LOC**, 14 orphan, 24 module không reachable; **3 engine stacking = 27,2% LOC**.
2. **4 file tên `pipeline.py`** — không thể đoán đúng nếu chỉ nhìn tên.
3. **AstroStack phồng 6,0×** vs Siril 2,0× (float32 RGB vs float32 mono) — niềm tin "Siril phồng" bị đảo.
4. **Sigma-clip có 2 họ estimator**, lệch 9,33% pixel ở n=8; mean+std không loại nổi outlier 8σ.
5. **Alcyone chưa nối sản phẩm** (6 module test-only, `real_iters=0`); battery chạy sai σ (1,31 vs 4,0), G6 đo texture nhiễu → 3/4 FAIL của seed 11 là lỗi thước đo.
6. **Drizzle sai toán**: weight dùng chung 3 kênh (tối 3×, đã sửa), warp trước scatter, kernel alias, fill 0.

## Quyết định

- **Giữ**: tile engine, CPU path, backends protocol, CLI, preview ASIF, ONNX denoise.
- **Sửa 48h**: NaN→0 export, PNG imwrite, AtomicMemmap flush, baseline suite log.
- **Đóng băng**: M1/M2, deconv training, sentinel default, method mới, drizzle v2 code, perf.
- **Lưu trữ** (không xoá): 7 module chết + 3 hàm trùng + `StreamingStack` (~850 LOC).

## Lộ trình

| Tầng | Thời gian | Kết quả |
|---|---|---|
| P0 chặn máu | 48h | không còn silent bug tầng ra ảnh; có baseline log |
| P1 làm đúng | 2 tuần | taxonomy estimator; drizzle units/kernel/fill; battery v2 |
| P2 cấu trúc + neural | 4–6 tuần | 1 engine; tách `fits_stack`; Alcyone E2/E3 + wiring |
| P3 nhanh | sau P2 | registration prep trên device; GPU gate ≥2× |

## Liên kết

- [[Nợ kỹ thuật và rủi ro]] · [[Đo flux sao]] · [[Coding doctrine]]
- [[registration]] · [[star_recovery]] · [[sentinel]] · [[Chương trình ảnh đẹp 2026-11]]
