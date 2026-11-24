# Card 145 — Black-clipping B5 + SCNR theo chuẩn: sửa & nghiệm thu

Date: 2026-11-24 · Status: **landed, 3/3 nghiệm thu đạt** · Nguồn: user audit
B5/B6 (chứng minh black-clipping bằng toán + yêu cầu (b)).

## 1. Phát hiện #1 — black-clipping ở B5 (user chứng minh, đúng)

`background_neutralization` mặc định `clip_negative=True` — kẹp âm về 0.
Chứng minh của user không thể chối: NOISE1..3 sau B5 = 1,4826·Δ với
Δ = median − 0-clamp (0,208/0,133/0,421 ⇒ 0,309/0,197/0,618 khớp chính xác
từng con số) — đó là MAD của **phân bố bán chuẩn** (nửa nhiễu dồn vào gai
tại 0), không phải nhiễu.  Hậu quả: σ sụp 15–23 lần, mean nền đẩy dương
~σ/√(2π), nửa phân bố âm (quầng mờ) bị hủy vĩnh viễn — và đó cũng là lý do
các metric nền vỡ ở B5.

**Fix**: chuỗi linear gọi `clip_negative=False` (float32 có dấu quanh 0 —
đúng chuẩn ảnh tuyến tính).  Các đường **display** (export/preview) giữ clip
— đó là lựa chọn render, không phải dữ liệu khoa học.  Tham số đã có sẵn
(tranh luận trong docstring), chỉ đường chuỗi là sai chỗ.

**Nghiệm thu**: NOISE1..3 tại B5 = **5,037 / 4,558 / 5,550** — đúng mức B4
(5,037/4,558/5,550, khớp tuyệt đối 3 chữ số) ✓.  Noise đo trực tiếp trong
box trời: **σ = 11,5–11,9 ADU** (phục hồi hoàn toàn).

## 2. Phát hiện #2 — SCNR min(R,B) kéo trời thành magenta

Công thức cũ kéo G về min(R,B) = B khi B < G < R (trường hợp nhiễu hậu-
neutralize) ⇒ G vượt xuống dưới R = thiên hướng magenta.  Ba chế độ nay là
data trong `scnr_green(mode=…)`: **min** (legacy), **average** (Siril
"Average Neutral"), **max** ("Maximum Neutral").  Chuỗi dùng **max + protect
mask** (mặt nạ guided: Gaia + photon-recurrence).

**Nghiệm thu lõi [O III]** (mặt nạ thu hẹp còn **315 px** đúng lõi — trước
đây 1.046.868 px = 12,6 % khung là mặt nạ lẫn nhiễu như user chỉ ra):
**G +0,26 % ≈ 0** · G/R 1,010→1,007 · G/B 1,002→0,999 — quang phổ giữ.

**Trời (median 6 box)**: B5 R +0,620 / G +0,328 / B +0,867 → B6 G −0,297 ADU
(R, B không đổi).  So với σ thật 11,6 ADU đó là **2,6 % của σ** — gấp ~10 lần
nhỏ hơn kiểu cũ, nhưng vẫn là một chiều (thiên hướng magenta nhẹ).  Các
kênh đồng thuận trong ±5 % σ.  Nếu cần tuyệt đối trung tính, bước tinh chỉnh
kế là **gate theo nhiễu** (chỉ cắt phần G vượt quá max(R,B)+kσ) — cần chọn
hằng số k có nguồn, để user quyết.

## 3. Test (7 pin mới — nhóm physics 42 passed)

- neutralize `clip_negative=False`: σ giữ nguyên (rel 15 %), nửa âm sống sót
  (>35 % pixel âm), mean ≈ 0 trong sai số estimator.
- clip default vẫn hoạt động cho display (chữ ký sụp vẫn đo được).
- SCNR max: lõi [O III] (B > G > R) **không đổi**; trời có green cast bị cắt;
  R/B không bao giờ chạm.
- SCNR min = legacy **bit-identical** (khớp công thức cũ từng bit).
- min đẩy trời xuống dưới R (magenta) — max thì không.
- protect: pixel bảo vệ 100 % không đổi; 50 % = nửa hiệu chỉnh; sai shape /
  sai mode = ValueError.
- chuỗi stamp `SCNRMODE=max` + NOISEAT + NOISE > 0.5 (không có chữ ký sụp).

## 4. Bước walk

B5/B6 đã chạy lại với code sửa; ảnh
`D:/tmp/step_check/step5_master.jpg` (noise phục hồi — ảnh sẽ "grain" hơn
B5 cũ nhưng trung thực) và `step6_master.jpg` (lõi teal giữ nguyên).
B7 = chroma_flatten, B8 = finish.
