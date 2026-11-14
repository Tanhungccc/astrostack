# Research card — Homography drizzle (O3)

> Ngày: 2026-11-11 · Trạng thái: **IMPLEMENTED core/Numba/GPU + estimator + v2 + band** (radial distortion OPEN)
> Liên quan: CANON O3, `stacking/drizzle_core.py`, `drizzle_core_numba.py`, `drizzle_core_gpu.py`

## 1. Vấn đề

Drizzle v2 hiện chỉ nhận **affine 2×3** (`x_out = A·x_in + t`). Affine không mô hình hóa được:

- méo quang học (distortion) của lens/telecompressor;
- homography do plate-solve / WCS composition (khi field không phẳng);
- shear/keystone nhẹ từ mount hoặc stack nhiều field.

Siril xử lý các case này bằng plate solve + distortion model. Nếu AstroStack chỉ affine, ảnh mosaic/field rộng sẽ mất nét ở góc — đúng lỗi "silent wrong" mà doctrine cấm.

## 2. Thuật toán

Mỗi frame có **homography 3×3** `H` (input pixel centre → output pixel centre):

```
[x', y', w]ᵀ = H · [x, y, 1]ᵀ
x_out = x' / w ,  y_out = y' / w        (w > 0)
```

Với mỗi input pixel (x, y) và drop `pixfrac`:

1. Lấy 4 góc của drop trong input space.
2. Map qua `H`, chia `w` → quad trong output space (vẫn là quad vì projective giữ đường thẳng).
3. Bbox output = floor(min) … ceil(max), kẹp biên.
4. Với từng output pixel trong bbox: **exact polygon intersection** giữa quad và ô pixel output (Sutherland–Hodgman + shoelace), giống affine.
5. Cộng `value·area·weight` vào `img[c]`, `area·weight` vào `wht`, tăng `ncont`.

Nghịch đảo (gather/Numba): map 4 góc **ô output** qua `H⁻¹` (chia w), clip với ô input pixel — cùng diện tích giao.

Điều kiện hợp lệ: `w > 0` cho mọi đỉnh được dùng; `w` đổi dấu trong vùng phủ → `StackError` (không tự ý bỏ pixel).

Tham chiếu:

- Fruchter & Hook 2002, PASP 114, 144, eq. (2)–(5) — drop/scale/counts.
- Siril `src/drizzle/cdrizzlebox.c` — `boxer`/`sgarea` polygon area (oracle độc lập).
- Hartley & Zisserman 2004, *Multiple View Geometry*, §2.3 (projective mapping, w-divide).

## 3. Interface

```python
DrizzleParams(..., model="affine" | "homography")
```

- `model="affine"`: `affine` là `(2,3)` — hành vi hiện tại, parity tuyệt đối.
- `model="homography"`: `affine` là `(3,3)`; `affine[2]` là hàng phối cảnh.
- Sai shape/model → `StackError` ngay (không silent fallback).
- `forward_affine_from_source_map` giữ nguyên cho affine; homography đi thẳng vào drizzle core (không suy từ source_map 2×3).

## 4. File map

| File | Thay đổi |
|---|---|
| `stacking/drizzle_core.py` | `DrizzleParams.model`; `_map_quad`; nhánh homography trong `drizzle_accumulate`; validate shape |
| `stacking/drizzle_core_numba.py` | kernel nhận `inv` 3×3 + flag `homog`; chia w khi map góc output→input; giữ nhánh affine |
| `stacking/drizzle_core_gpu.py` | kernel nhận `mat` 3×3 + flag; chia w khi map drop corners; nhánh affine giữ nguyên |
| `stacking/drizzle_io.py` | **OPEN** — band driver chưa nhận homography (raise nếu model=homography) |
| `stacking/drizzle_v2_stack.py` | **OPEN** — chưa có estimator homography |
| `tests/test_drizzle_homography.py` | core + parity Numba/GPU + loud guards |

## 5. Test plan

- **H1 core**: shear 10% + translation, một frame hằng số 1000 → counts tổng bảo toàn (sai số ≤1e-9 tương đối), coverage đúng.
- **H2 core**: projective quad vs oracle `clip_area` (gọi trực tiếp) trên 100 quad ngẫu nhiên, sai số ≤1e-12.
- **H3 parity**: 2 frame, H shear+rotate+translate; core vs Numba vs GPU: image/weight `rtol=1e-6`, `ncont` exact.
- **H4 loud**: model=homography + affine 2×3 → `StackError`; model=affine + 3×3 → `StackError`; `w<=0` → `StackError`.
- **H5 flux**: tổng counts output = tổng counts input (sai số ≤1e-6) cho cả 3 backend.

## 6. Perf budget

- Affine path: **không đổi** (cùng code, flag = 0).
- Homography: chi phí thêm 2 phép nhân + 1 chia mỗi đỉnh; mục tiêu ≤1,2× affine trên cùng dữ liệu.
- GPU: một thread/input pixel; chia w trong register; không thêm kernel.

## 7. Fallback

- Backend chưa hỗ trợ homography (band driver, v2 CLI) → `StackError` với thông điệp "homography not wired to this path".
- Không bao giờ hạ homography → affine trong im lặng.
- `w<=0` hoặc `w` non-finite → `StackError` (không bỏ pixel).

## 8. Ngoài phạm vi (OPEN)

- Estimator homography từ star match / WCS (cần card riêng).
- Distortion model theo lens (radial polynomial) — homography chỉ là xấp xỉ projective.
- Band driver nhận homography; v2 CLI wiring.
