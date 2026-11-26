# Card 165 (tap 3, nhịp 1) — đo lại trước khi đầu tư GPU accumulate

Date: 2026-11-24 · Status: **nhịp 1: số liệu sạch; cảnh báo placement timer**.

## 1. Số đo 100-frame (máy ổn định hơn lượt trước)

| thành phần | giây | % phase_combine 138,9 |
|---|---|---|
| read/decode (block wall) | 24,06 | 17 |
| d2h (cp.asnumpy) | 16,64 | 12 |
| prep (cosmetic+debayer) | 7,02 + 2,11 | 7 |
| warp_dev + h2d (enqueue) | 0,06 | ~0 |
| **còn lại (accumulate/mask/sigma-clip + yield + bias reads)** | **≈ 88,9** | **64** |

DATASUM 908133363 giữ nguyên ✓.

## 2. Cảnh báo trung thực TRƯỚC khi đầu tư tap 3

Ô 88,9 s chưa phải "sigma-clip thuần": vòng `for frame in processed` còn
chứa **đọc bias/dark tile** (`bias_tile = _read_tile(...)`) và overhead
generator.  Lượt gấp bias/dark vào read timer vừa rồi **sai vị trí đặt**
(close trước khối `if masters["bias"]` chứ không phải sau) ⇒ read 24,06
gần như không đổi — cần 1 lần sửa placement nữa để tách sạch
(a) đọc/giải mã vs (b) bias reads vs (c) sigma-clip thuần trước khi dựng
GPU accumulate (đúng tinh thần "đo sạch trước khi tối ưu" của user).

## 3. Kế hoạch tap 3 giữ nguyên sau khi tách

Ràng buộc user đã nhận: (1) `normalization_affine` chạy ĐÚNG 1 lần trên
device (sau warp, trước sigma-clip) — tránh thiếu/áp kép; (2) VRAM ≤ 2 GB:
sigma-clip tuần tự theo kênh hoặc sub-tile, fallback host tường minh;
(3) parity vs 908133363 (bit-exact hoặc max_abs_diff ≤ 1e-4 ADU,
RMS ≤ 1e-5) + d2h kỳ vọng < 0,5 s + đo fresh + Siril xen kẽ + peak VRAM.

## 4. Anomaly 2519 ADU — giữ card riêng sau tap 3–4 (theo user).
