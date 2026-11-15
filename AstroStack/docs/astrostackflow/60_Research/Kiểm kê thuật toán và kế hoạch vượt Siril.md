---
tags: [nghien-cuu, ke-hoach]
aliases: [Kiểm kê thuật toán, Algorithm inventory, Kế hoạch vượt Siril]
cap-nhat: 2026-11-13
nguon: [reports/audit_20261112/01_stacking_audit.md, reports/audit_20261112/02_postprocess_audit.md, docs/03_PARITY/SIRIL_PARITY.md, docs/03_PARITY/SIRIL_TECHNIQUES.md, docs/08_PROGRESS.md, docs/astrostackflow/2026-11-12.md, docs/astrostackflow/2026-11-13.md]
---

# Kiểm kê thuật toán và kế hoạch vượt Siril

> [!summary] Bức tranh thật (2026-11-13)
> - **Stacking/Registration/Drizzle**: đã vá các bug nền tảng và nối nhiều mảnh quan trọng (double-warp, similarity 2θ, drizzle v2 path, 3-layer RGB, FWHM normalization core, homography core+Numba+GPU path wiring, star-triangle affine out-of-core + sign/guard). Kappa-sigma + drizzle kernel mean/median hữu dụng trên data thật; robust rotation cho star-poor alt-az và full parity/acceptance trên nhiều dataset vẫn cần theo dõi.
> - **Post-process**: BGE/PCC/SPCC/RBF/MTF/RL-MRS/deconv guard/siril parity wiring phần lớn đã có hoặc chốt theo canon/progress; AI deconv/star-removal/BM3D/background masking còn là product gaps.
> - **Lợi thế hiện có**: drizzle v2 giữ các bất biến cấu trúc (coverage/CFA/kappa-sigma/kernel/flux-conserving scaling...) — nhưng **chưa có A/B full-pipeline apples-to-apples trên cùng máy/data** để tuyên bố "vượt Siril" tổng thể.

> [!warning] Kỷ luật so sánh
> Không trích "drizzle v2 thắng Siril" nếu chưa có A/B cùng máy, cùng input, cùng metric/QA. Chỉ nêu bằng chứng cụ thể đã đo.

## 1. Bản đồ hiện có (tóm tắt)

### 1.1 Stacking / registration

| Tầng | Có gì (đã nối/ghi nhận) | Ghi chú còn lại |
|---|---|---|
| Detection | HFR/FWHM (DAOStarFinder, center ROI, bin2) | — |
| Global reg | phase (dftups+FFT real) + ECC vector hoá (P0 2026-11-12) | ECC thực dụng, chưa general homography cho mọi case field-rotation khó |
| Transform | `affine_2x3` (estimate/compose) | similarity naming + interpret đã sửa; giữ kỷ luật `(model, method)` guard |
| Out-of-core / star-triangle | affine similarity out-of-core wired (F41) + sign/guard two-key (F42) | robustness trên star-poor/alt-az khó vẫn là bài toán chất lượng |
| Distortion | homography core + Numba + GPU warp/solver wiring (P0.3a-c) | end-to-end WCS→pixel path, field validation/acceptance data thật còn cần |
| Drizzle | v2 CPU + CUDA scatter, CFA-aware, winsorized/kappa-sigma, kernel mean/median, `--drizzle-kernel`, 3-layer RGB, similarity 2θ fix | local kernel weighting (FWHM/quality) chưa phải local-FWHM weighting đầy đủ |
| Combine | mean/median/sigma/winsorized/opt_wmean... theo engine/path | coverage-aware combine/proper coadd nâng cao còn mở |
| Rejection | sigma/winsorized/kappa-sigma paths (engine-specific, parity-tracked) | giữ parity test khi thay đổi |

### 1.2 Post-process

| Bước | Trạng thái tóm tắt | Khoảng trống chính |
|---|---|---|
| Background BGE/DBE/gradient | local-median BGE + DBE/RBF paths theo canon/progress; auto sample grid inpaint/fill/SNR-aware có trong tiến độ gần đây | manual sample/mask UX parity, divide mode/background model robustness field-dependent |
| PCC/SPCC | local catalog, BV fallback, siril-parity wiring/provenance theo canon | UX parity/edge cases |
| Deconv | RL+TV, guards, MTF pre-check/PSF estimation workstreams theo canon/progress | AI deconv productization (M1/M2), full operator parity |
| Denoise | wavelet/NLM/TV/bilateral paths; ONNX hook có | BM3D product path + star mask workflow, StarNet-class star removal chưa product |
| Stretch/output | linked stretch, asinh-reinhard, 16-bit PNG, S14/S18 chốt | output bit-depth policy tổng thể, cosmetic parity liên tục |

## 2. Kế hoạch — trạng thái cập nhật (2026-11-13)

### P0 — Vá nền + vượt hẳn ở drizzle path

| # | Việc | Trạng thái | Ghi chú/gate |
|---|---|---|---|
| 0.0 | **Fix double-warp drizzle** | ✅ Done | `already_registered=True` path (2026-11-12) |
| 0.0b | **Fix similarity angle 2θ** | ✅ Done | parity + `test_drizzle_similarity_geometry.py` |
| 0.1 | **Drizzle v1→v2 stack path** | ✅ Done (core path) | `--drizzle-combine`, reuse `SigmaClipAccumulator`, CPU/GPU parity work, acceptance 825 NGC7293; tiếp tục A/B thực địa khi cần |
| 0.2a | **3-layer RGB** (register/normalize/drizzle/combine per-channel) | ✅ Done | rerun thực tế có; tint/faint-star/coverage cần đánh giá theo corpus QA |
| 0.2b | **Local FWHM normalization** | 🟡 Core done, cần validation rộng | core/CLI/parity tests có; gate "field gradient xử lý" cần chứng cứ trên nhiều dataset |
| 0.2c | **Robust rotation cho star-poor alt-az** (star-triangle affine / global transform bền) | 🟡 Partially done | F41 out-of-core + F42 sign/guard đã xong; một số case thật chạy tốt (kappa+star), nhưng robustness tổng quát vẫn là bài toán mở |
| 0.3a | **Homography in `drizzle_core.py`** | ✅ Done | invert + eval + Numba JIT affine branch |
| 0.3b | **Homography in `opencl_backend.py`** | ✅ Done | CUDA warp (affine fast / generic fallback) |
| 0.3c | **Test + benchmark homography** | ✅ Done (mức hiện tại) | synthetic/integration/bench theo progress |

### P1 — Registration/distortion & nền stacking chắc hơn

| # | Việc | Trạng thái | Ghi chú |
|---|---|---|---|
| 1.1 | WCS→pixel distortion pipeline | ⏳ Open/WIP | cần chain SIP+distortion→pixel + validation; xem [[Kế hoạch PCC, WCS và plate solving]] (P3, R-WCS-3). |
| 1.2 | Tích hợp distortion vào transform/warping | ⏳ Open/WIP | phụ thuộc 1.1 và acceptance data thật |
| 1.3 | Bench ECC vs general homography/robust global reg | ⏳ Open | dùng làm quyết định, không kết luận sớm |

### P2 — Post-processing parity sản phẩm

| # | Việc | Trạng thái | Ghi chú |
|---|---|---|---|
| 2.1 | Manual sample DBE/mask UX parity | ⏳ Open | backend pieces có phần, UX parity chưa đủ |
| 2.2 | GHS UI+engine parity (nếu chọn mục tiêu parity) | ⏳ Open | stretch/asinh-reinhard khác hướng |
| 2.3 | PCC UX parity (catalog/SPF/provenance rõ) | 🟡 Partial | core/provenance có tiến triển; UX parity còn; xem [[Kế hoạch PCC, WCS và plate solving]] (P1/P3/P5). |
| 2.4 | Background manual sample/mask + DIVIDE + banding handling | ⏳ Open | không silent fallback |

### P3 — AI/denoise/deconv + hygiene

| # | Việc | Trạng thái | Ghi chú |
|---|---|---|---|
| 3.1 | BM3D wired vào `--denoise-mode` + star mask | ⏳ Open | S |
| 3.2 | StarNet-class ONNX star removal (opt-in) | ⏳ Open | M |
| 3.3 | Noise2Void ONNX inference path (opt-in) | ⏳ Open | M/L |
| 3.4 | `mtf.py` dedup shared helper | ⏳ Open | S |
| 3.5 | RBF normalization on-the-fly (bỏ 245 MB buffer path) | ⏳ Open | M |

## 3. Chứng cứ đã có vs điều chưa được phép kết luận

- **Đã có chứng cứ**: parity/unit/integration tests cho nhiều mảnh (similarity geometry, drizzle combine, homography core paths, registration sign/guard, normalize, stretch S14/S18...), acceptance runs thực tế (NGC7293 825, NGC7023 821, M33 987 outputs/QA artifacts được ghi trong progress/daily).
- **Chưa đủ chứng cứ để claim tổng quát**: "vượt Siril full-pipeline" trên mọi dataset/field; "robust rotation star-poor alt-az solved" cho mọi case; "homography end-to-end production-ready" không cần giám sát.
- **Corpus P0.5 (2026-11-13)**: tiêu chí + 3 master/QA đã tạo để phục vụ consensus/review theo ADR 32; không thay thế A/B đầy đủ.

## Liên kết

- [[AstroStack Brain]] · [[Canon — Đã chốt]] · [[Drizzle]] · [[Drizzle integration]] · [[BGE và photometric]] · [[DBE]] · [[SPCC]] · [[PCC]] · [[Deconvolution]] · [[Registration]] · [[Nợ kỹ thuật và rủi ro]] · [[Lịch sử và tiến trình]] · [[2026-11-13]] · [[Kế hoạch PCC, WCS và plate solving]]

> [!tip] Cập nhật 2026-11-15
> Mở research chiến lược riêng: **[[Chiến lược vượt Siril]]** — scorecard có số đo
> (PCC parity ≤2% M45; NGC 7293 thua — PSF-fit photometry; Siril SPCC CLI crash headless),
> 4 trục cấu trúc, 5 lối đi, lộ trình P0→P3. Cards 43 §12 / 44 / 45 / 46.

> [!question]- Tự kiểm tra
> 1. P0.0/P0.0b/P0.1/P0.3 đã "done" ở mức nào, và bằng chứng nằm ở đâu (`docs/08_PROGRESS.md`, tests, artifacts)?
> 2. Vì sao P0.2c vẫn chỉ là "partially done" dù F41/F42 đã hoàn thành?
> 3. Điều kiện tối thiểu để phát biểu so sánh với Siril mà không vi phạm kỷ luật evidence?
