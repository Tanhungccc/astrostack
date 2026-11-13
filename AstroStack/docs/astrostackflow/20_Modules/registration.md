---
tags: [module, thuat-toan]
aliases: [registration, Registration ladder]
cap-nhat: 2026-11-13
nguon: [src/astrostack/registration/pipeline.py, src/astrostack/registration/phase.py, src/astrostack/registration/lattice.py, src/astrostack/gpu/registration_gpu.py]
---

# registration

> [!summary] Ý chính
> Registration là một **thang 4 nấc**: star RANSAC → lattice (chống fixed-pattern) → WCS bootstrap → phase correlation. Nấc thấp chỉ chạy khi nấc cao thất bại, và mọi thất bại đều **typed**, không có `(0,0)` im lặng.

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
