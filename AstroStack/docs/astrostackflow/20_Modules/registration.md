---
tags: [module, thuat-toan]
aliases: [registration, Registration ladder]
cap-nhat: 2026-11-16
nguon: [src/astrostack/registration/pipeline.py, src/astrostack/registration/phase.py, src/astrostack/registration/lattice.py, src/astrostack/gpu/registration_gpu.py, src/astrostack/cfa.py, reports/research_20261106/48_research_card_star_support_arbitration.md]
---

# registration

> [!summary] Ý chính
> Registration là một **thang 4 nấc**: star RANSAC → lattice (chống fixed-pattern) → WCS bootstrap → phase correlation. Nấc thấp chỉ chạy khi nấc cao thất bại. **Ngoại lệ đã đo (card 48, 2026-11-16):** ở nấc phase-translation thuần (`--registration-model translation`, `cfa.estimate_translation_hierarchical`) **vẫn có `(0,0)` im lặng** — 53/139 cặp thật trên NGC 7293 LP bị trọng tài star-support bác, 49/53 là `(0,0)` chính xác. Xem mục "Card 48" bên dưới.

## Thang 4 nấc

| Nấc | Thuật toán | File | Khi dùng |
|---|---|---|---|
| 1 | Tam giác sao + RANSAC affine | `star_alignment.py` | mặc định cho ảnh có sao |
| 2 | Star lattice + Huber translation | `lattice.py` | frame bị fixed-pattern noise (D8) |
| 3 | Quad-hash plate solve → WCS | `wcs_bootstrap.py`, `celestial/plate_solving/` | có catalog + seed RA/Dec |
| 4 | Phase correlation phân cấp | `phase.py` | last resort, translation-only |

## Phase correlation — chi tiết đáng nhớ

- `prepare_phase_image`: high-pass, zero-mean, **không clip percentile**. Đây là fix của root cause 2026-11-05: clip 0.5/99.5 làm phase trả `(0,0)` cho drift 60 px → master FWHM 41 px (mọi sao bị smear).
- Hann window khi ảnh đủ lớn (`_apply_hann_window`).
- Peak tinh chỉnh bằng parabolic, rồi DFT-upsample 1-D (`refine_subpixel_guizar_1d`).
- `estimate_pc_translation` có **ratio gate**: peak/secondary thấp → `PCRegistrationError("pc_ratio_below_gate")`.
- 4 lý do reject cố định: `pc_flat_field`, `pc_no_peak`, `pc_ratio_below_gate`, `pc_shift_out_of_bounds`.

## GPU batch

- `phase_translation_batch` (cuFFT) chạy batch **4 frame** (giữ nhiều mảng complex full-size).
- `prepare_registration_luminance` làm cosmetic + superpixel **trên device** — đây là chỗ cắt được 1–2 s/frame.
- Hierarchical đã port sang GPU; parity F50 thật: **worst |Δ| 0.0001 px**.
- Speedup đo được: **2.1×** (CPU 0.353 vs GPU 0.167 s/frame) — chưa đạt gate ≥3× nên **chưa đổi default**.

## Lattice (D8) — đường đang được validate

- Bật bằng biến môi trường `ASTROSTACK_REG=lattice` (chưa phải default), chỉ khi `model=translation` và ≥20 frame.
- Đo trên Eagle 2026-11-10: phase trả `(0,0)` cho **475/475** frame trong khi dither thật p50 **43.7 px**.
- Lattice thay shift, cull frame không match; master 344 frame.
- **Nhưng PSF master vẫn giãn 1.53 px** (ref 0.90) và model flux 0.807 — xem [[Đo flux sao]]. Lattice sửa được dịch chuyển lớn, **chưa sửa được độ sắc**.
- Header từng ghi `REGMETH=PHASE` dù HISTORY từng frame ghi `method=LATTICE` → đã sửa 2026-11-11 để lấy method từ estimates.

## Card 48 (2026-11-16) — star support là trọng tài đã đo, gate chưa implement

Probe: `scripts/probe_registration_zerolag_20261116.py` (chỉ-đọc, dùng đúng chain sản xuất: `_read_image` → `convert_pattern_to_grbg` → `cosmetic_correction(sigma=8, warm_fraction=0)` → `grbg_green_superpixels`). **139 cặp / 10 lần chạy / 3 trường + 3 mức tol.**

| Lớp | n | `support(chosen)` | Chi tiết |
|---|---|---|---|
| consistent | 75 | **0.593–0.98** | residual khớp median 0.29 spx |
| contradicted | 53 | **0.000–0.011** | 49/53 là `(0,0)`; 36/53 qua nhánh `use_origin` (cfa.py:391-405); candidate tốt nhất ≥ 0.30; sai median 52.9 px, max **812.5 px** |
| no_reliable_translation | 11 | 0.000–0.058 | baseline dài: không hypothesis nào dịch chuyển khớp ≥ 0.30 (best 0.14–0.28) ⇒ cần model rotation hoặc **từ chối frame** |

**Margin 54×** (0.011 ↔ 0.593) ⇒ mọi `s_min ∈ 0.10…0.55` cho 53/53 bắt được, 0/75 báo nhầm; `s_min = 0.25` được chọn vì trùng `min_quality`/`registration_min_quality` sẵn có (`fits_stack.py:3238`, `:4621`, `:4840`).

Những gì **không** đủ làm trọng tài (đo trực tiếp, không suy luận):

- Biên độ zero-lag (`origin/global`): median **1.00** trên Helix **và** 1.00 trên các cặp consecutive đăng ký đúng ⇒ không phân biệt được. M45 0.03, NGC 7023 0.01 ⇒ failure thuộc về trường + baseline, không phải phổ quát.
- Nhánh `use_origin`: chỉ giải thích 68% ca hỏng; 17/53 có đỉnh toàn cục thực sự nằm ở zero-lag.
- So peak toàn cục với peak trong window: mù hoàn toàn với lớp surface-dominated.
- Candidate thắng trong 53 ca: `centroid_mode_shift` 31, `window_peak` 12, `star_map` 9, `global_peak` 1 ⇒ **không được** tin `star_map` một mình (đúng như phản đối "37.9 px trên field dày" từng ghi ở `fits_stack.py:3506-3519`); phải **chọn theo support**.
- Nhạy tol: phát hiện lỗi không đổi ở tol 1/2/3, nhưng *nhãn* lớp đổi (5 cặp rơi từ contradicted → no_reliable ở tol 1.0) ⇒ `s_ok = 0.30` chỉ có nghĩa kèm `tol = 2.0 spx`.

Gate đã spec ở card 48 §6 (module mới `registration/support.py`, state `ok|override|unreliable`); **chưa wire** vì `unreliable` đổi hành vi mà người dùng sẽ cảm nhận (frame đang xếp chồng hôm nay sẽ bị **từ chối**) — cần quyết định, xem [[Kế hoạch PCC, WCS và plate solving]] §2.0.1 (N-48) và S21 trong [[Nợ kỹ thuật và rủi ro]].

## Bẫy

> [!warning] `source_map` là output→source
> `RegistrationEstimate.source_map` map toạ độ reference → toạ độ frame nguồn. Nhân ma trận sai chiều sẽ ra ảnh "gần đúng" nhưng lệch 1–2 px, rất khó thấy bằng mắt.

> [!danger] Hai matrix, hai chiều — quy ước dấu (F41, 2026-11-13)
> `register_images(method="star").transform_matrix` là **mov→ref CORRECTION** (t = −d; `_estimate_affine_from_points(mov_sample, ref_sample)`). Còn `source_map` cần **ref→mov** (+d). Chuyển đổi bắt buộc qua `correction_matrix_to_source_map(matrix, scale)` = **inverse** rồi nhân scale vào translation. Guard phase phải so **cùng không gian**: source-map translation (+d) vs `phase.dx` (+d) — so correction với displacement là so −d với +d, luôn lệch 2\|d\| (bug đã reject 45/50 frame NGC7293; synthetic control: `scripts/diag_star_matrix_20261113.py`).

> [!danger] Phase có thể degenerate — guard hai chìa khóa (F42, 2026-11-13)
> Phase hierarchical trên frame AI-denoised (Seestar) thường trả **(0,0)** dù dither thật tới 89 px: static sensor pattern thắng zero-lag correlation (Eagle: 475/475; NGC7293: 681/780). Vì vậy guard star không được so phase một mình: accept khi **agree-phase ≤5 px HOẶC** `affine_star_support` xác nhận (≥6 pairs VÀ ≥25% — real 53% vs wrong 0–4%). Bẫy: support tính ở **toạ độ superpixel** — source_map full-res phải chia scale trước khi đo. Đo được: 825 frame max G 1.469 → **15.703** sau fix.

- `estimate_translation` chặn shift >25% khung — frame drift lớn hơn phải xử lý ở tầng chọn frame, không nới gate.
- `estimate_similarity` là ECC có biên (±5°, scale 0.90–1.10). Đừng dùng cho field rộng méo mạnh.
- Cache registration JSON dùng fingerprint (path/size/mtime) + config hash; đổi `warm_fraction` là cache invalid (đúng).

## Test bảo vệ

`test_registration.py`, `test_registration_phase.py`, `test_registration_lattice.py`, `test_registration_gpu_batch.py`, `test_fused_warp_parity.py`, `test_wcs_bootstrap.py`.

## Liên kết

- [[Plate solve quad-hash]] · [[cfa]] · [[gpu]] · [[Luồng 14 giai đoạn]]
- [[Bài học điều tra]] — câu chuyện clip percentile

> [!question]- Tự kiểm tra
> 1. Vì sao bỏ percentile clip lại sửa được smear 41 px?
> 2. Nấc nào chạy khi không có sao và không có WCS?
> 3. GPU registration đang nhanh hơn CPU bao nhiêu, và vì sao chưa thành default?
