# Card 163b — Causal test PASS, NHƯNG lộ anomaly lớn: 2 arm CPU/GPU warp lệch 3203 ADU

Date: 2026-11-24 · Status: **rút tuyên bố parity bit-exact của card 163 — anomaly mở**.

## 1. Phép thử nhân quả (user yêu cầu) — PASS

Sửa hằng số trong CUDA kernel (`1.25f → 1.2501f`, khôi phục sau):
**DATASUM 2224255517 → 2230764565** ⇒ **output của rawmodule THẬT SỰ đi vào
master FITS** — không fallback ẩn, không dead launch.  Loại trừ hoàn toàn
giả thuyết "so nhầm hai file cùng nhánh" theo hướng này.

## 2. NHƯNG — A/B có kiểm soát lộ phân kỳ 3203 ADU (rút tuyên bố)

Cùng 20 frame M45, cùng cache đăng ký, khác đúng một biến:
`ASTROSTACK_WARP_DEVICE=0` (CPU) vs mặc định (GPU):

| arm | DATASUM | max_abs_diff | RMS |
|---|---|---|---|
| CPU (`WARP_DEVICE=0`) | 226352554 | — | — |
| GPU (mặc định) | 2224255517 | **3203,7 ADU** | 15,70 |

**3203 ADU = khác biệt ĐỊA LÝ cận pixel (sao lệch sub-pixel), KHÔNG phải làm
tròn float.**  Hợp đồng card 39 cam kết parity ≤1e-6 giữa hai đường — một
trong hai đường đang làm sai quy ước offset/geometry.

## 3. Hai sự thật đang mâu thuẫn — cần ma trận thử sạch

- m160 (kỷ nguyên CPU-warp, blocker `normalize_active` còn) == m163d (GPU-warp)
  **trùng từng bit** (908133363) trên bộ 100 frame;
- nhưng arm CPU vs GPU trên bộ 20 frame **lệch 3203 ADU**.

Không thể cùng đúng.  Giả thuyết cần kiểm (card tới): m160/m163d cùng đi
MỘT đường (ví dụ `_all_source_maps_usable` False ⇒ `warp_eligible=False` ⇒
cùng CPU) trong khi 20-frame đi hai đường khác nhau.  Ma trận thử:
{blocker-lift on/off} × {WARP_DEVICE=0/1} × {20/100 frame}, mỗi ô ghi
DATASUM + `device_warp_active` ĐỌC TỪ ĐÚNG RUN (reader telemetry cũ đọc nhầm
dòng đầu file append — lỗi đo thứ 4 cùng loại!).

## 4. Tốc độ trên đường mục tiêu — TẠM DỪNG có chủ đích

Yêu cầu của user (số wall 100-frame process/star + phase_combine + warp wall
so `_keys_remap_channel` + quét tile) **chưa đo**: đo tốc độ trên một route
có thể đang sai geometry là vô nghĩa — sai số sẽ được "tối ưu" vào chỗ sai.
Ưu tiên khóa parity trước.

## 5. Test + trạng thái

Kernel đã khôi phục nguyên vẹn (`1.25f`), 11 warp tests + 35 trước đó pass.
DATASUM tham chiếu 908133363 vẫn là mốc của bộ 100 frame.
