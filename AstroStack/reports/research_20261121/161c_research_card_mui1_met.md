# Card 161c — Mũi 1 ĐẠT: pre+ramp 62 → 22,2 s (≤25 ✓), DATASUM bit-exact

Date: 2026-11-24 · Status: **landed, nghiệm thu ĐẠT — chuyển Mũi 2**.

## 1. Kiểm nhanh user yêu cầu — warm_excess_flags ĐANG TÍNH THỪA khi warm_fraction = 0

Trả lời: **thừa**.  Phân tách bằng đo (ms/frame trên uint16):
`warm_excess_flags` 781 = class_mads **172** + phần mask **665** (đo riêng:
"flags given mads" 665).  Phần mask = mặt nạ sửa lỗi warm — **chỉ có tác
dụng pixel khi warm_fraction > 0**; ở 0.0 (mặc định, card 53) nó không đổi
được pixel nào, và audit vốn ghi `warm_sites: null` (chính user quan sát
thấy ở card 154).  ⇒ Chỉ tính **class_mads** (cổng cosmetic cần) và bỏ mask
khi warm_fraction = 0.  Khi warm_fraction > 0, mask vẫn tính đầy đủ.

## 2. Đường 1 (GPU) — ĐẠT sau warm-up

`_class_mads_from(u, cp=class_mads_device_module())`:
- lần 1: **1171 ms** = JIT compile (không phải lý do ở lại CPU);
- lần 2 trở đi: **22 ms** (host 172 ms — nhanh 7,8×);
- **GIL-free**: 4 frame / 4 thread = 18 ms/frame amortized ✓.

Đường 2 (Numba nogil) KHÔNG cần tới — giữ làm dự phòng CPU (hợp đồng:
device hỏng → host reference vẫn chạy, doctrine #10).  Đường 3 (process
pool) **bỏ hẳn** theo user.

## 3. Nghiệm thu (đúng 3 tiêu chí)

| tiêu chí | yêu cầu | **đo được** |
|---|---|---|
| pre + ramp | ≤ 25 s | **22,2 s** (pre 20,9 + ramp 1,26) ✓ |
| DATASUM | 908133363 bit-exact | **908133363** ✓ |
| warm_sites | không đổi | **None → None** ✓ |
| cặp A/B Siril (xen kẽ) | có | **17,43 s** (fresh) ✓ |

Wall tổng 100 frame: **149,4 s** (từ 236,4 của card 160 — ăn **87 s thật**;
so với 184,6 của đường thread: −35 s).  Phân bổ: pre 20,9 · engine 94,1
(ramp 1,26 + reg ~16,5 + hot loop ~76) · post 34,3.

## 4. Bài học đo (lần 2 cùng loại)

Lần đo device đầu tiên (1171 ms) là **JIT warm-up** — nếu tin con số đó sẽ
quyết định ngược (đường 1 bị loại oan).  Bài học: mọi số kernel GPU phải đo
từ lần gọi thứ 2 trở đi.

## 5. Test

69 passed (pilot/estimate/services + auto_exclusion + cosmetic class-mads).

## 6. Chuyển Mũi 2 (Card 162)

Hot loop **~76 s**: 10 reads/frame (17,2 GB, ~19 MB/call float32 per-tile) ·
star-warp ~64 s · đo lại tile 64/128/1024.  Giữ A/B Siril xen kẽ + DATASUM
bit-exact.
