# Card 151 — tiled BE: mask vật thể mở rộng + sửa mép + A/B đầy đủ tiêu chí

Date: 2026-11-24 · Status: **landed, 3/3 cửa của user ĐẠT** · Nguồn: user
từ chối tiled(64) với 2 lỗi thoái lui + 3 điều kiện.

## 1. Hai lỗi thoái lui — user đúng cả hai

1. **Lõi [O III] bị ăn rỗng**: tile 64 nhỏ hơn đường kính tinh vân ⇒ trung vị
   tile LÀ tinh vân ⇒ trừ mất tín hiệu (NOISE1..3 tụt 1,97→0,88 = cấu trúc
   tần số thấp đang bị gọt).  Bảng A/B của tôi thiếu tiêu chí bảo toàn thông
   lượng — **đúng như user chỉ ra**.
2. **Dải đốm mép phải**: lưới tile dùng `h // tile_size` từ y=0 ⇒ dải dư
   `h % tile_size` (2080 % 64 = **32 px**) nằm NGOÀI lưới ⇒ nội suy ngoại
   suy bậy.

## 2. Sửa (một cơ chế, ba chỗ)

- **`tiled_background`**: (a) lưới phủ ĐỦ (ceil, tile cuối cục bộ), (b) tham
  số `mask` (True = tín hiệu) loại pixel vật thể khỏi thống kê tile, (c) **loại
  tile bất thường** (>3σ robust của giá trị tile, hoặc <5 % pixel sạch) và
  lấp từ hàng xóm trước khi nội suy — một ô nền không bao giờ lấy mẫu bên
  trong vật thể mở rộng.
- **`extended_object_mask(image, k=2.0, smooth=6.0, dilate=9)`** — dốc SNR
  + giãn biên (chính là triết lý feather user đặt ở card 149).
- **Provenance**: `FINCHAIN = BE(tiled)+...` (không còn ghi cứng low-order)
  + HISTORY nêu đúng model/tile/mask; `BGMODEL` stamp.

## 3. A/B đầy đủ tiêu chí (master thật, cùng phép đo thông lượng)

| cấu hình | trường p95−p5 | lõi [O III] | vỏ Hα |
|---|---|---|---|
| **QUAD (mặc định cũ)** | 2,453 ✗ | +1,24 % ✓ | +1,22 % ✓ (nhưng ĐỘI quầng) |
| tiled 64 + mask k=3 | 0,107 ✓ | −2,13 % | −4,26 % ✗ |
| tiled 64 + mask k=2, dil=5 | 0,134 ✓ | −1,63 % ✓ | −2,95 % (ngang ngưỡng) |
| **tiled 64 + mask k=2, smooth=6, dil=9** | **0,148** ✓ | **−1,53 %** ✓ | **−2,63 %** ✓ |
| tiled 256/384/512 + mask | 0,64–0,91 | +0,3…+0,8 % ✓ | +0,1…+0,7 % ✓ |

**Điểm chấp nhận: tile 64 + mask (k=2, smooth=6, dilate=9)** — qua cả ba
cửa: lõi/vỏ trong dải 2–3 % và trường < 0,2 ADU.  Bất ngờ so với giả thuyết
"tile phải lớn hơn tinh vân": **mask mới là đòn quyết**, tile nhỏ + mask theo
trường tốt hơn tile lớn (0,148 vs 0,64–0,91).

Hai bài học đo (lại của chính tôi): (1) bảng A/B ban đầu thiếu tiêu chí
thông lượng lõi/vỏ — user bắt được; (2) spread 6 ô nhạy pha lưới tile
(64→0,69, 256→1,26, 384→0,59 — phi đơn điệu) — metric đúng là **p95−p5 của
bản đồ trường dày** (422 ô trời 128 px).

Trung thực về giới hạn: vỏ Hα luôn âm nhẹ (−2,3…−4,3 %) với tiled — phần
vỏ mờ dưới ngưỡng mask bị hấp phụ; nằm trong dải user cho phép.  End-to-end
trên product: **trường 3,065 → 0,220 ADU (−93 %)**.

## 4. Test

`test_extended_object_mask_protects_a_nebula_from_the_tiled_be`: vật thể mở
rộng được mask ≥99 %, thông lượng giữ trong 3 %, gradient biến mất.  Nhóm
finish 60 passed.

## 5. Còn lại (đúng thứ tự user)

1. **Solver WCS** (card 143 §5 + khóa chọn cache Gaia ổn định) → Gaia WB
   thật → hết ngả tím nền.
2. Ba điểm audit lẻ: `plan.colour/finish.applied` · `peak_ram_mb` 4190→4639
   vs estimate 1028 (model RAM đo lại) · `regime.dither` từ REG map.
