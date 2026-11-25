# Card 154 — 3 điểm audit lẻ + kết luận SIP bằng bản đồ vector residual

Date: 2026-11-24 · Status: **landed** · Nguồn: user (3 điểm audit + 2 lưu ý).

## 1. RAM model gắn với ngưỡng streaming (lưu ý vận hành của user)

Đo thật: `estimate.need_ram_mb = 1028` vs `actuals.peak_ram_mb = 4767` trên
free RAM 3908 MB ⇒ planner vẫn nói `streamed: false` khi run đã vượt RAM
trống.  Gốc: mô hình đếm **một** full-frame buffer (card 132: 28× float32)
trong khi cả finish chain giữ **nhiều** buffer cùng lúc.

Sửa: `CHAIN_INFLIGHT = 5` (đo: peak 4767,6 MB trên session 8,29 Mpx = 5,1×
footprint một call) — mô hình dự đoán **4744,4 MB (lệch 0,5 %)**, và
`streamed` nay **True** đúng lúc (need 4744 > ¾ × free 3808).  Test ghim
"trong 5 % của số đo" — ước lượng thấp là lỗi vận hành, không phải mỹ thuật.

## 2. `applied` đi theo service thật (S31)

| label | trước | sau |
|---|---|---|
| `colour = star_wb` | applied=**false** (dù Gaia WB đã áp) | **true — "Gaia WB (guided pass, WBSTARS>0)"** |
| `finish = noise2astro` | applied=**false** (dù artifact đã ghi) | **true — "auto_finish service (finish artifact written)"** |

Quy tắc: `colour` = true khi WBSTARS > 0 (đo được từ header finish) hoặc
`color_calibrate` chạy; `finish` = true khi artifact finish tồn tại.  Thêm
trường `applied_by` — audit nói **ai** đã làm, không chỉ đã làm.

## 3. `regime.dither` — đo được thay vì lời khai header

Trước: `"header-claim:no"` (session thực có bước nhảy hàng chục px!).
Sau: **`measured:dx[-78.17, 2.13]dy[-60.33, 55.58]px`** — `registration_
shifts_from_history()` đọc dịch chuyển affine từ `REG nnnn map0/map1` của
engine (19 frame) — cùng nguồn với `coverage_border_from_history` (một parser
cho hai bài toán).  Khớp đúng các con số user trích (dx ≈ −78, dy ≈ −60/+56).

## 4. SIP — bản đồ VECTOR residual trả lời (theo đúng phép user đặt)

Phép đo: residual vector của 60 match sau fit similarity, tách thành thành
phần **radial** và **tiếp tuyến** so với tâm ảnh:

| | mean | sd |
|---|---|---|
| thành phần radial | +0,268″ | **1,320″** |
| thành phần tiếp tuyến | −0,009″ | **0,754″** |
| radial — nửa trong / nửa ngoài | **+0,844″ / −0,308″** | |

**Kết luận trung thực: residual KHÔNG phải nhiễu centroid thuần** — sd radial
1,75× sd tiếp tuyến (0,75″ ≈ đúng sàn nhiễu centroid cho sao 2–4 px ở
3,68″/px) và có xu hướng theo bán kính.  Theo đúng tiêu chí user ("nếu
ngẫu nhiên ở mức nhiễu centroid thì chốt không cần SIP"): **SIP/term radial
tối thiểu CÓ cơ sở**, nhưng mức độ nhỏ (~1″ — WCSRMS 1,41″ sẽ về ~1,0″).
Không khuyến nghị SIP bậc cao (overfit); một term radial (SIP1_0/SIP2_0
hoặc poly đơn giản) là đủ nếu muốn nốt phần này — **quyết định là của
user**, các con số đã sẵn.

## 5. Test

95 passed nhóm pilot (estimate/run/plan/regime) + các nhóm finish/WB trước.
Test mới: RAM model ghim số đo 4767 MB trong 5 %.
