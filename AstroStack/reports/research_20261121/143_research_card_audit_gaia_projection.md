# Card 143 — Ba lỗ audit do user bắt (B4 review) + chẩn đoán WCS sai

Date: 2026-11-24 · Status: **landed** · Nguồn: user audit B4 của step-walk
(đối chiếu header step3/step4_master.fits).  3/3 điểm đã vào mã nguồn +
test ghim.

## 1. Chẩn đoán (3) — WCS fit sai, đo được

User nghi: "SOLVERMS 5.318″ ≈ 1,42 px — kiểm tra mặt nạ Gaia có lệch tâm
không".  Đo bằng chính dữ liệu walk (master Helix LP 20 frame):

- **CD matrix fit được BẤT THƯỜNG HƯỚNG**: x = 3,942″/px, y = 3,675″/px —
  trong khi quang học (XPIXSZ 2,9 µm / FOCALLEN 160 mm) cho **3,740″/px
  đồng đều hai trục**.  Lệch hướng tới ~5 % ở trục x.
- Hệ quả đo được: offset tăng dần **0,0273 px/px → ±59 px qua khung**
  (slope khớp đúng độ lệch scale), dy chặt (+1,4 px).  rms 5,32″ chỉ là
  rms trên inlier của fit, KHÔNG phải sai số toàn trường.
- **`project_catalog` chiếu thẳng** (`all_world2pix`, không định tâm lại).
  Test snap trên ảnh thật: trong **11.138** sao catalog chiếu vào, chỉ
  **234 (2 %)** có đỉnh ảnh thật trong 12 px; **10.904 bị sai chỗ** (median
  lệch 8,5 px).  ⇒ Toàn bộ stamp mask catalog + mẫu WB trước đây nằm sai.
- Bằng chứng hậu quả: WB cũ tìm được "11 sao trắng" và ra gains
  (0,9901 · 1 · 0,9944).  Sau snap đúng chỉ **1** sao thật đạt chuẩn →
  **WB từ chối** (ngưỡng ≥3 mẫu), trả (1,1,1) — không bịa số.

## 2. Fix đã vào mã nguồn

**(3) `finish_guided.snap_catalog_stars`** — snap mọi phép chiếu blind lên
đỉnh ảnh thật trong bán kính 12 px (kiểm **bán kính**, không theo trục —
test bắt đúng lỗ này), không có đỉnh thật thì **LOẠI và đếm** (không bao
giờ stamp bậy).  Dùng cho cả `build_protect_mask` lẫn
`white_balance_from_catalog` (thay cho argmax ±8 px cũ).  Info trả về
`catalog_projected/snapped/dropped + snap_offset_median_px` — audit thấy
phép chiếu blind đến mức nào.

**(1) Ghi đủ tham số WB + WCS**: `WBGAINR/WBGAING/WBGAINB + WBSTARS`
(gains thật sự áp dụng + số sao đã snap) và **toàn bộ WCS cards**
(`wcs.to_header()` — CTYPE/CRPIX/CRVAL/CD) thay vì chỉ tên field + rms
(`WCSFIELD`/`WCSRMS` cũ giữ nguyên).  Gains ai cũng đọc được mới kiểm
được (S31 cùng họ).

**(2) Metadata hết cũ**: `NOISE1..3` **refresh tại thời điểm ghi** trên dữ
liệu cuối (NLM/guided/SCNR đổi nhiễu — số cũ của BE stage nói dối về pixel
cuối), thẻ `NOISEAT=finish-write` nói rõ nơi đo; `BGPROV` nói rõ BG*/BG**
= **mặt nền đã trừ ở stage 1, KHÔNG chạy lại** (chain tag tích luỹ
"BE(low-order)+GUIDED" gây hiểu nhầm — nay có dòng HISTORY giải thích);
`writeto(..., checksum=True)`.

Lưu ý trung thực: 2 lỗi metadata user bắt **là lỗi của probe walk** (copy
header kèm CHECKSUM cũ), product ghi checksum đúng (verify=1 ở cả
stack_fits/process_background_and_noise/_finish).  Nhưng (1)(2)(3) là thiếu
hụt audit THẬT của product và nay đã có.

## 3. Test (6 pin mới, nhóm finish/services/stage-trace 34 passed)

- snap: trúng đỉnh thật (bit-exact) + báo offset; loại đỉnh trời và đỉnh
  ngoài bán kính (không bao giờ fake); NaN-edge; info rỗng.
- build_protect_mask info mang đủ projected/snapped/dropped.
- finish header: NOISE* finite + NOISEAT=finish-write + không có WBGAIN*
  khi guided không chạy (vắng có tên) + HISTORY giải thích + checksum hợp lệ.
- guided engage: WBGAIN*/WBSTARS/WCSRMS/WCSFIELD/CTYPE1 đúng giá trị.

## 4. B5 (neutralize) của step-walk — chạy với code đã sửa

`background_neutralization` (đúng lời gọi chuỗi): pedestal bỏ
**1199,52 / 1199,51 / 1199,44 ADU** (3 kênh), **lõi sao 1.0002**, flux
1.0019, determinism 0 px.  Bài học metric (cùng họ card 50): sau khi bỏ
pedestal, các metric giả định pedestal (delta_e_sky, n_stars, fwhm) **vỡ**
(21,6 / 0 / NaN) — so sánh phải TRỪ pedestal trước (đo lại: 1.0002).
NaN 6 → 0 theo luật `isfinite→0` của chuỗi, có ghi trong HISTORY.

## 5. Việc tên sẵn (không làm trong card này)

**Solver fit**: CD matrix bất thường hướng là lỗi của
`celestial/plate_solving` fit — cần card riêng: ràng buộc scale đồng đều
(prior XPIXSZ/FOCALLEN) hoặc thêm SIP + ngưỡng inlier theo số trận; cho tới
khi đó `snap_catalog_stars` là hàng rào đúng nghĩa (2 % snap được cũng là
con số để theo dõi khi solver cải thiện).
