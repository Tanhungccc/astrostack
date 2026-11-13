---
tags: [kien-truc, van-hanh]
aliases: [14 stages, Pipeline stages]
cap-nhat: 2026-11-11
nguon: [docs/11_PIPELINE_STAGES.md, reports/acceptance_825/.astrostack-telemetry.jsonl]
---

# Luồng 14 giai đoạn

> [!summary] Ý chính
> `astrostack stack` = **6 giai đoạn tiền xử lý** chạy một lần + **vòng lặp tile** + **xuất bản**. Biết nhóm nào chiếm bao nhiêu giây là biết tối ưu ở đâu.

## Bảng 14 giai đoạn

| # | Giai đoạn | Hàm chính | Đo được (412 frame) | Đo được (825 frame) |
|---|---|---|---|---|
| 1 | Discover + inspect | `discover_fits_files`, `inspect_inputs` | 0.21 s | 0.42 s |
| 2 | Lọc frame hỏng | `_frame_rejection_reason` | ~0 (tắt filter) | ~0 |
| 3 | Auto-weight | `_compute_auto_weights` | 297.7 s | — |
| 4 | Normalize IKSS | `_estimate_frame_normalization` | 297.7 s (**song song** #3) | 24.2 s |
| 5 | Registration | `_estimate_registrations` | **898.4 s** | 0.0006 s (không register) |
| 6 | Backend + tile sizing | `create_backend`, `adaptive_config` | 3.98 s | 6.07 s |
| 7-8 | Vòng tile + combine | `aligned_frame_tiles`, `_make_tile_combiner` | ~130 s (suy ra) | 395 s / 6 tile (0.48 s/frame-tile) |
| 9 | Rejection map | `_prepare_rejection_map_fits` | trong vòng tile | — |
| 10 | Drizzle | `_drizzle_tile` | chưa đo riêng trong acceptance | — |
| 11 | Checkpoint/resume | `_write_checkpoint` | không đáng kể | — |
| 12 | Ghi FITS + header | `PrimaryHDU.writeto` + `os.replace` | trong `done` | — |
| 13 | Post-process CLI | `recover_suppressed_stars`, palette, star-removal | ngoài telemetry | — |
| 14 | Telemetry | `_telemetry` | best-effort | — |

## Xếp hạng nút cổ chai (run 412 frame, có register)

| Hạng | Giai đoạn | Giây | % wall |
|---|---|---|---|
| 1 | Registration pre-pass | 898.4 | ~87% |
| 2 | Auto-weight | 297.7 | (song song normalize) |
| 3 | Vòng tile | ~130 (phần còn lại) | ~13% |
| 4 | Setup | 4.0 | <1% |

> [!important] Kết luận hành động
> Nếu chỉ tối ưu một chỗ: **registration**. Nhưng đừng tối ưu GPU phase correlation — thủ phạm là `read_green` trên CPU (đọc full mosaic + cosmetic + superpixel ≈ 2.2 s/frame), không phải cuFFT. Xem [[registration]].

## Vì sao normalize và weight cùng 297.7 s

Chúng chạy **đồng thời**: weight submit vào `ThreadPoolExecutor`, normalize chạy nền, timer normalize đo từ submit → thu kết quả. Hai số bằng nhau **không** nghĩa là cộng dồn. Đây là bẫy đọc telemetry kinh điển.

## Bốn đường chuẩn bị tile

| Đường | Điều kiện | Backend |
|---|---|---|
| a. Fused GRBG batch | CUDA + register + translation + ≥2 MP + 1 pattern | GPU (1 upload, 1 download/lô) |
| b. Mono batch | CUDA, không register, không cfa-split | GPU |
| c. Cfa-split batch | CUDA + cfa-split + mọi estimate identity | GPU |
| d. Generic per-frame | còn lại, **luôn dùng khi CPU** | CPU (hoặc GPU cho calibrate/remap) |

Đường (d) là reference; mọi đường khác phải parity với nó.

## Bẫy đọc số

- `done` = toàn bộ wall, không phải riêng vòng tile. Muốn biết tile: `done − (inspect + normalize + setup)`.
- Run 825 frame `done 426.25 s`; run 412 frame có register `1029.59 s`.
- Số này từ **2026-11-04**. Code đã đổi (registration GPU, sentinel, opt_wmean). Đo lại trước khi trích dẫn.

## Liên kết

- [[Mô hình tile out-of-core]] · [[registration]] · [[Telemetry và chẩn đoán]] · [[Dispatcher thiết bị và fallback]]

> [!question]- Tự kiểm tra
> 1. Giai đoạn nào chiếm 87% wall time, và vì sao GPU không cứu được?
> 2. Vì sao `phase_weights_s == phase_normalize_s`?
> 3. Đường chuẩn bị tile nào là reference cho parity?
