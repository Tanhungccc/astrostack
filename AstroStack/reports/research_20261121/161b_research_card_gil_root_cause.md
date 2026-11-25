# Card 161b — Mũi 1 CHƯA ĐẠT ≤25 s: root cause = warm_excess_flags GIỮ GIL

Date: 2026-11-24 · Status: **honest partial — user đúng ở cả 2 phản biện**.

## 1. Rút lại "−50 s" — đúng là dời chi phí

Bảng chéo của user chính xác: pre_analysis 18,9/23,8 → **53,9–60,8 s**,
ramp_gate 48,7 → 1,24 s ⇒ **tổng pre+ramp chỉ giảm 67,9–72,5 → 55–62 s
(ăn thật ~13–17 s)**.  ~30 s trong "−50 s" là hot loop tự tụt (dao động máy —
card 159 nó cũng chỉ 72,7 s).  Thiếu cặp A/B Siril — đã bổ sung: **17,42 /
17,70 / 15,55 s** (fresh, xen kẽ).

## 2. Root cause ĐO ĐƯỢC (micro-profile trên frame thật, ms/frame)

| bước | float32 | **uint16** | giống hệt? |
|---|---|---|---|
| read + astype | 30 | — | |
| `_frame_rejection_reason` | 21 | | |
| `frame_stats_from_data` (E25) | 28 | | |
| `_cfa_class_medians` | 19 | **11** | ✓ |
| **`warm_excess_flags`** | **3494** | **513** | ✓ flags array-equal |

`warm_excess_flags` = **96 % chi phí screening**.  Và nó **GIỮ GIL**: đo 2
thread song song = 2 frame tuần tự (1,27 s vs 1,17 s) ⇒ **mọi song song hoá
thread đều vô nghĩa** — đó là lý do +30 s dời vào pre dù đã nâng worker.

## 3. Đã làm (và giới hạn trung thực)

- **uint16 fast path** trong `screening_stats_from_data(raw=...)`: medians
  bằng đúng, flags array-equal, kernel nhanh 6,8× — nhưng GIL chặn lợi nhuận.
- **Process pool** (`screening_stats_for_path`, worker tự đọc bytes): chạy
  OK trong pytest/script, nhưng **CLI chết lặng** (crash cấp interpreter,
  không bắt được — 3 warning cupy = parent + 2 spawn rồi biến mất).  Đưa sau
  cờ `ASTROSTACK_SCREENING_PROCPOOL=1` (mặc định OFF) + fallback thread in
  **loud** đúng doctrine.
- DATASUM **908133363 bit-exact** giữ nguyên qua mọi thay đổi ✓.

## 4. Số đo hiện tại (100 frame, thread path)

pre 60,8 · engine 90,2 (ramp 1,3) · post 33,6 · **total 184,6 s** ·
DATASUM bit-exact ✓ · Siril (xen kẽ) 15,6–17,7 s.

**pre + ramp ≈ 62 s — mục tiêu ≤25 s CHƯA ĐẠT.**

## 5. Ba đường dứt điểm (cho vòng sau, chọn theo đo)

1. **Device path của `cosmetic_correction`** (khối này đã có sẵn
   `class_mads_device_module` + kill switch `ASTROSTACK_COSMETIC_DEVICE`) —
   GPU thì vừa hết GIL vừa nhanh; cần đo vì sao nó không engage trên máy này
   (GPU bận? concurrency gate?).  Đây là đường đúng nhất.
2. **Kernel Numba/CuPy cho 8 phép median** (4 class medians + 4 MAD medians)
   — giải phóng GIL + nhanh; cần parity pin (doctrine #2).
3. **Sửa vụ crash process pool** (nghi pool tạo trong non-main thread của
   CLI trên Windows) — nếu gỡ được thì song song process là đủ.

Lưu ý so sánh fused: gate 1,7 s của nhánh fused KHÔNG phải cùng loại công
việc (đó là registration probe; fused không chạy warm-flag screening) — đích
≤25 s cho pre+ramp vẫn là đích đúng vì nó là tổng chi phí sàng lọc thật.

## 6. Test

48 passed (pilot_run + auto_exclusion).  Hợp đồng giá trị giữ: medians
identical, flags array-equal, DATASUM bit-exact.
