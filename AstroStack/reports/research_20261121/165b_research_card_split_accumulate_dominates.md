# Card 165 (tap 2) — split đo xong: TÍCH LUỸ chiếm 64 % — đúng cây quyết định của user

Date: 2026-11-24 · Status: **(a)+(c) landed; (b) uint16 ĐỀ NGHỊ ĐỔI THỨ TỰ — có số**.

## 1. Kiểm tra 1 phút — CASE (1) XÁC NHẬN, mốc 908133363 AN TOÀN

Quanh fits_stack:8517: `processed = cp.asnumpy(warped_dev)` →
`for frame in processed: yield frame` — chính generator mà `frame_source`
bọc bằng `_apply_frame_normalization` (line ~9130).  ⇒ **nhánh streaming
100-frame LUÔN áp addscale trên host sau khi kéo về** — chưa từng thiếu
chuẩn hoá.  (Card 164's fold bảo vệ đường band `add_frame_batch_device` —
nơi tích luỹ thẳng trên device.)  Khóa mốc **908133363** cho các tap sau.

## 2. (a) Split cục ~80 s — TÍCH LUỸ chiếm đa số (cây quyết định user)

| thành phần (wall, 100 frame) | giây | % phase_combine 139,1 |
|---|---|---|
| **read/decode tile** (song song, block wall) | **24,31** | 17 |
| **d2h (cp.asnumpy — kéo frame warped về host)** | **16,85** | 12 |
| prep (cosmetic+debayer) | 6,93 + 2,11 | 6 |
| warp_dev + h2d (enqueue) | 0,08 | ~0 |
| **tích luỹ / mask / sigma-clip trên host (trừ đi)** | **≈ 88,8** | **64** |

Máy tải nặng lượt này (total 327,8 s) nhưng TỶ LỆ ổn định.

## 3. (b) uint16 — ĐỀ NGHỊ ĐỔI THỨ TỰ theo đúng cây của user

Cây quyết định user viết: *"nếu phần lớn nằm ở tích luỹ/sigma-clip trên host
(cộng thêm d2h), đòn bẩy kế tiếp sau Tap 2 sẽ là **giữ luôn tích luỹ/sigma-
clip trên GPU theo từng output tile** (kéo D2H từ hàng chục GB xuống ~100 MB)"*.
Số đo trả lời đúng nhánh đó: tích luỹ 88,8 + d2h 16,9 ≈ **106 s (76 %)**
trong khi trần của uint16 chỉ là phần decode trong 24,3 s đọc (~8–12 s ước
lượng).  Đổi uint16 trước sẽ đụng bit-exactness (equalize/astype) cho một
lợi nhuận nhỏ, trong khi GPU-accumulate ăn 106 s.

**Đề xuất**: tap 3 = GPU accumulate/sigma-clip per output tile (parity với
mốc 908133363, báo max_abs_diff/RMS/FWHM/ΔE nếu đổi thứ tự float), tap 4 =
uint16 đọc/H2D (bit-exact).  Nếu user vẫn muốn uint16 trước, chạy được ngay.

## 4. (c) Đo fresh + đối chứng

- **DATASUM = 908133363** khớp mốc ✓ (bit-exact giữ qua instrumentation).
- peak_ram_mb = 3534 (trong trần streaming ✓).
- A/B Siril xen kẽ: **24,14 s**.
- io_read_s (thread) = 159,1 — nhãn thread-time như hợp đồng.

## 5. Anomaly 2519 ADU (20-frame) — card riêng sau tap này

Theo user: không trộn vào thay đổi bit-exact.  Nghi fallback hỗn hợp
thiếu/áp kép addscale (không phải 5-bit — card 164 đã chứng minh 5-bit chỉ
~3,85 ADU).  Phép đo: map hiệu theo ranh batch.
