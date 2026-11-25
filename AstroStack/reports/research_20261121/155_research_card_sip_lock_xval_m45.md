# Card 155 — Chốt SIP phương án (b) + cross-dataset validation M45 broadband

Date: 2026-11-24 · Status: **landed, quyết định SIP của user đã chốt**.

## 1. Quyết định SIP — phương án (b), khóa RA---TAN (user, có điều kiện)

User chọn **không thêm SIP** ở mốc này, với 3 lý do thực dụng (ghi nhận
nguyên văn vì đây là quyết định có điều kiện):
1. Lợi ích quá nhỏ so với độ phân giải ảnh: WCSRMS 1,41″ = 0,38 px ≈ 1/9
   FWHM (3,48 px) — quá dư cho Gaia snap/WB/annotate/mở liên thông; kéo xuống
   ~0,27 px không đổi chất lượng ảnh hay cân bằng màu.
2. Chi phí chuẩn TAN-SIP: phải xuất đủ đa thức thuận (A_*/B_*) lẫn **nghịch**
   (AP_*/BP_*) để đọc hai chiều không lỗi ở phần mềm ngoài, cộng cổng chống
   bùng nổ ở 4 góc khi ảnh ít sao/lệch tâm.
3. **Điều kiện mở lại (quy tắc):** chỉ mở nhánh "radial SIP 1 tham số
   (k₁·r³)" khi bài toán đòi hỏi chính xác sub-pixel ở mép — **mosaic
   stitching** hoặc **ống kính góc siêu rộng**.  Đo méo radial đã có trong
   card 154 (radial sd 1,32″ vs tiếp tuyến 0,75″; xu hướng trong/ngoài
   +0,84/−0,31″ — dấu hiệu kinh điển k₁·r³ trên ống kính 160 mm).

## 2. Dọn 1 dòng (audit của user)

`regime.sources.dither` hết mâu thuẫn với `dither_source` — nay ghi
"header claim, OR MEASURED from the engine REG maps after the run (card 154)".

## 3. Lỗ hổng provenance tìm thấy: SCNRNPRO chưa từng được ghi trong product

User yêu cầu từ card 145 ("ghi số sao được bảo vệ vào header như bằng chứng")
— nhưng `grep SCNRNPRO src/` trả về **rỗng**: thẻ chỉ có ở tooling step-walk,
không bao giờ trong chuỗi product.  Vá: `scnr_shift["nprotect"]` đếm trực tiếp
từ protect mask và ghi `SCNRNPRO`.  (Bài học lặp: bằng chứng yêu cầu ≠ bằng
chứng có — grep trước khi tin.)

## 4. Cross-dataset validation — M45 IRCUT broadband (20 frame, dữ liệu thật)

Chạy **nguyên chuỗi đã chốt** (B1 → B8 + WCS + Gaia WB + SCNR max + protect):

| đầu mục | NGC 7293 LP (trước) | **M45 IRCUT (mới)** | tổng quát hóa |
|---|---|---|---|
| WCSRMS | 1,41″ | **0,720″** | ✓ (trường sao dày → tốt hơn) |
| CATSNAP | 1739/9817 | **2071/2185 (95 %)** | ✓ |
| PC isotropy | 1,000000 | **1,000000** | ✓ |
| WBSTARS / gains | 200 / 0,783 / 0,861 | **251 / 0,702 / 0,978** | ✓ (broadband khác LP đúng kỳ vọng) |
| SCNR | −0,3 % / Nprot 315 | **−0,38 %, mode=max** | ✓ |
| RAM streaming | streamed=True | **need 4744 > free 4157 → True, peak 4382** | ✓ |
| applied/applied_by | Gaia WB + auto_finish | **đúng như nhau** | ✓ |
| self-check | OK | **OK (20 frame)** | ✓ |

Quan sát trung thực: với **3 frame** M45, self-check **TỪ CHỐI** output
(master 3,56 px > session 2,57 px × 1,3 — stacking làm rộng sao trên mẫu
quá nhỏ); 20 frame thì OK.  Đây là hành vi đúng của gate (từ chối thay vì
xuất ảnh xấu) — nhưng nên ghi nhận như một ngưỡng mẫu tối thiểu cần đo
hệ thống ở card sau.

## 5. Test

45 passed nhóm pilot/finish/SCNR + 95 passed pilot trước.  Thẻ mới:
SCNRNPRO (đếm từ protect mask).
