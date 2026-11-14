# Research card — S3 P4: fused cosmetic-repair kernel (mosaic batch)

Ngày: 2026-11-11 · Card cha: `02_research_card_s3_fused_gpu.md` (P4 = "giảm chi phí prep")

## 1. Vấn đề

Profile fused 50 frame (batch 4, 4K 3840×2160, RTX 5060) trước P4:

| Bước | Thời gian | Ghi chú |
|---|---|---|
| read (FITS + stack) | 2,1 s | memmap=False, 50 × 26 MB |
| **prep** | **9,9 s** | trong đó **cosmetic 8,8 s** (0,442 s / 4 frame) |
| phase | 6,3 s | |
| warp + accumulate | 0,4 s | |

`gpu/registration_gpu.py::_cosmetic_mosaic_batch_device` là chuỗi ~30 phép elementwise
full-frame của CuPy (8 tap + pad + 2 sorting network + cross median + where), nên
nghẽn băng thông do temporary: ~34 frame-buffer cho một frame đang xử lý.

## 2. Thuật toán (giữ nguyên recipe, đổi cách thi hành)

Recipe cosmetic (theo `cosmetic.cosmetic_correction`, sigma = 8.0) tại mỗi pixel:

1. 8 tap cùng màu ở (±2, ±2) của mosaic GRBG; ngoài biên = NaN.
2. `same_median` = nanmedian 8 giá trị (sentinel +inf, trung bình 2 order statistic
   giữa của dãy hữu hạn).
3. `same_mad` = nanmedian của |tap − same_median|, rồi × 1.4826, sàn bởi
   `class_floor` = MAD của lớp màu (4 lớp theo parity dòng/cột, mỗi frame một bộ).
4. `cross_median` = nanmedian 4 tap trực giao (±1 theo trục).
5. `suspect` = hữu hạn ∧ |c − same_median| > 8·scale ∧ |c − cross_median| > 8·scale
   ∧ c > same_median ∧ c > cross_median ∧ c > max(tap cùng màu).
6. Nhánh warm (khi `warm_fraction > 0`): ngưỡng nới theo `warm_level`, thêm điều kiện
   `c > cross_median + scale`.
7. Sửa: `out = suspect ? same_median : c`.

Công thức và nguồn: `cosmetic.py::cosmetic_correction` (recipe gốc của repo),
sentinel/median: `cosmetic._nanmedian_axis0`; card 42 (reshape class-major);
`_SORT8`/`_SORT4`: mạng sắp xếp 19/5 comparator trong `registration_gpu.py`.

## 3. Thi hành

`src/astrostack/gpu/cosmetic_kernels.py` — một NVRTC `RawModule` (memoize per
process, cache đĩa qua `CUPY_CACHE_DIR`), một launch cho cả batch `(B, H, W)`
(grid `(W/32, H/8, B)`, block `32×8`). Tính trong register, không temporary.
Header-free (NVRTC không có `math.h` trong repo): `isfinite_f` test bit
`0x7f800000`, `nan_f/inf_f/ninf_f` dựng từ `__int_as_float`.

**Sai lầm đã sửa (ghi lại vì dễ tái phạm):** sentinel +inf phải thay **trước**
mạng sắp xếp; thay sau khi sort làm hỏng thứ tự và cho median sai ở pixel có
tap NaN (4 góc ảnh: 8 pixel lệch 9036 ADU ở lần chạy đầu).

## 4. Tham số có nguồn

| Tham số | Giá trị | Nguồn |
|---|---|---|
| sigma | 8.0 | `_cosmetic_mosaic_batch_device`, `cosmetic_cosmetic_correction` |
| 1.4826 | hằng số MAD→σ | chuẩn thống kê (Iglewicz & Hoaglin) |
| tap cùng màu | ±2 | Bayer 2×2: pixel cùng màu gần nhất cách 2 |
| `warm_fraction` | tham số người dùng | CLI/GUI hiện có |
| block 32×8 | đo được | 4K: 0,002 s / 4 frame |

## 5. Interface (pure-ish)

```python
cosmetic_mosaic_batch_device_fast(cp, mosaics: (B,H,W) device f32,
                                  warm_fraction: float,
                                  floors: (B,4) device f32) -> (B,H,W) device f32
get_cosmetic_module(cp) -> RawModule   # raise StackError nếu NVRTC lỗi
_cosmetic_class_mads(cp, mosaics) -> (B,4)   # dùng chung với reference
```

`floors` do caller tính vì phép reduction đó phụ thuộc phân hoạch batch (card 42).

## 6. Bằng chứng

- Parity: `tests/test_cosmetic_kernel_parity.py` (5 test) — bit-exact với
  `_cosmetic_mosaic_batch_device_reference` trên frame tổng hợp có NaN border,
  hot pixel ở 4 góc + giữa, nhánh warm 0.3, batch-repartition 4 = 2+2, và
  dispatcher production.
- Tốc độ (4 frame 4K thật, `bench_siril/in`): **0,442 s → 0,002 s (190×)**,
  0 pixel lệch.
- `_prep_chunk_size` viết lại: workspace 34× → 4× frame buffer, clamp [1, 8]
  (kernel không còn temporary lớn).
- Fused 50 frame: 22,9 s → **16,3–16,8 s**; parity với standard mean
  5,7e-5 ADU, 8,8e-6 pixel > 1.

## 7. Rủi ro / việc còn lại

- `warm_fraction > 0` trên dữ liệu thật chưa đo tốc độ (parity đã pin).
- Kernel chỉ chạy float32 contiguous; input không contiguous sẽ copy (đúng, chậm hơn).
- Bước còn nghẽn: phase ~5,9 s (FFT full-res + prep Gaussian mỗi batch) và
  read+prep ~5 s → cần P5 (double-buffer IO + stream overlap) để tiến gần 9,7 s.
