# Card 153 — Lỗi cos δ trong WCS + WB bị pha loãng pedestal: sửa, 3 dự đoán của user đúng

Date: 2026-11-24 · Status: **landed, nghiệm thu ĐẠT** · Nguồn: user audit
header wcs152i_finish.fits (1 lỗi chắc chắn 100 % + 1 dấu hiệu mạnh).

## 1. Lỗi cos δ — user chứng minh không thể chối

`PC22/PC11 = 0.934606 = cos(−20.8358°)` khớp 6 chữ số.  Gốc: `_tangent`
dùng xấp xỉ phẳng `(Δα·cos δ0, Δδ)` rồi `_make_wcs` **chia hàng 1 của CD
cho cos δ0** — trong khi chuẩn FITS RA---TAN để CD = phép chiếu pixel →
mặt phẳng tiếp tuyến (ξ, η), và **độc giả chuẩn tự áp gnomonic**.  Phép chia
thừa khiến mọi phần mềm đọc WCS (Astropy/Siril/ASTAP/DS9) chia cos δ lần
thứ hai → sai trục RA **+7 %** (~260″ / ~70 px ở mép).

Sửa ba lớp:
1. `_tangent` → **gnomonic thật** (xi = cos δ sin Δα / D, eta = …), hết
   xấp xỉ phẳng; sai số hình học cầu −ξη·tan δ0 (đúng như user nói: đủ
   5–16″ trên trường 2,1°×3,8°) không còn nằm trong residual.
2. `_make_wcs`: **không chia cos δ**; CD = ma trận fit; CRPIX = điểm
   (ξ,η)=(0,0) + **cộng 1** (quy ước CRPIX 1-based của FITS — lệch 1 px
   này nấp sau lỗi 7 % nên không ai thấy, chỉ lộ khi ma trận đã cân).
3. `_fit_similarity` sửa nhánh **reflection**: công thức det-trick của
   Umeyama cho scale ≈ 0 trên ảnh gương (đo được) — thay bằng orthogonal
   Procrustes không ràng buộc det + scale bình phương tối thiểu.

**Unit test** (ghim yêu cầu user: tỷ số tại DEC ≠ 0): DEC = −20° và −60° —
|PC2_2/PC1_1| = 1,000 (±1e-3), |PC2_1/PC1_2| = 1,000, scale đúng vật lý
(không bị cos δ), và **round-trip qua TAN chuẩn của astropy** về đúng pixel.

## 2. Hệ quả WCSRMS — user nói đúng, chưa cần SIP

| | trước | sau |
|---|---|---|
| \|PC2_2/PC1_1\| | 0,934604 (=cos δ) | **1,000000** |
| scale x / y | 3,933 / 3,676 ″/px | **3,6761 / 3,6761** (= tiêu cự thật ~162,7 mm, đúng dự đoán user) |
| **WCSRMS** | 6,05″ | **1,41″** |

**6″ không phải méo quang học** — nó là hình học cầu + phép chia thừa.  Còn
lại 1,41″ (≈ 0,38 px) là mức centroid/méo thật; **SIP chỉ xét sau** khi số
này hết cải thiện — đúng trình tự user đặt.

## 3. WB pha loãng pedestal — user đúng, gains thật lệch 22 %

Bằng chứng user đưa (NEUTPED1: 1202,04→1199,86 = đúng WBGAINR 0,99819…)
chứng minh WB nhân trên dữ liệu còn pedestal 1200 ADU.  Sửa:
`white_balance_from_catalog` đo **thông lượng trừ nền cục bộ** (aperture
r ≤ 2,5 px trừ trung vị vành khuyên 6–11 px) thay vì trung vị 5×5 thô.

| | trước (pha loãng) | **sau (trừ nền)** |
|---|---|---|
| WBSTARS | 67 | **200** |
| WBGAINR | 0,99819 | **0,78285** |
| WBGAINB | 0,99642 | **0.8605** |
| WBGAINR/G/B trước đây | "gần như không đổi màu" | chỉnh màu thật −22 % / −14 % |

Đúng như user tính: độ lệch màu thật ±3 ADU trên pedestal 1200 bị pha loãng
~50× thành 0,9975.  Sau sửa: trời về trung tính (R/G/B medians
+0,079/−0,056/+0,014 ADU).

## 4. Test

64 passed nhóm solver/finish/WB.  Test mới: `test_wcs_pc_matrix_is_isotropic_
at_nonzero_dec` (DEC −20/−60, ground truth = TAN của astropy) +
`test_gaia_wb_uses_sky_subtracted_flux_not_pedestal_diluted` (sao R thấp
10 % trên pedestal 1200 → gains ≈ 1/0,9, không phải ≈1).

## 5. Trình tự kế tiếp (theo user)

2 điểm trên đã qua kiểm header + số.  Giờ mới: **3 điểm audit lẻ**
(`plan.colour/finish.applied` theo service thật · `peak_ram_mb` 4190→4896 vs
estimate 1028 · `regime.dither` từ REG map) → sau đó **đánh giá lại có cần
SIP không** (với WCSRMS 1,41″, có thể câu trả lời là KHÔNG).
