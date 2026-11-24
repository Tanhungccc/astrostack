# Card 144 — Audit B5/B6: metadata dùng chung + ĐO SCNR ĂN VÀO [O III]

Date: 2026-11-24 · Status: **measured, chờ quyết SCNR** · Nguồn: user audit
B5 (3 sai lệch metadata) + cảnh báo vật lý trước B6.

## 1. Ba sai lệch metadata — nguyên nhân đúng như user đoán

Script step-walk **tự ghi FITS** chứ không đi qua nhánh finish-write của
commit e325980 ⇒ NOISEAT/BGPROV/thẻ NOISE làm mới KHÔNG có trong file walk,
và NOISE1..3 vẫn là số của BE stage (7,754/8,340/8,861).  Báo cáo của tôi
nói "đủ thẻ audit" là **nói quá** — file chỉ có phần tôi stamp tay.

**Fix gốc**: rút phần stamp thành **một hàm dùng chung**
`integration.services.stamp_noise_provenance(header, data, stage=…)` —
product (`run_auto_finish`) và step-walk cùng gọi, không thể trôi nhau nữa
(giống cách `run_auto_finish` là bản duy nhất của finish chain).  Ghi lại
B4/B5:

| thẻ | B4 (guided) | B5 (neutralize) |
|---|---|---|
| NOISE1..3 (refresh) | 5,037 / 4,558 / 5,550 | 0,309 / 0,197 / 0,618 |
| NOISEAT | step4-guided | step5-neutralize |
| BGPROV | BE-stage removed surface | idem |

**NEUTPED vênh 0,25 ADU**: báo cáo của tôi trích **median kênh của ảnh B4**
(1199,52/1199,51/1199,44) trong khi header stamp **pedestal mà
`background_neutralization` thật sự trả về** (1199,312/1199,376/1199,019 —
mean 1199,2357 khớp header).  Hai con số là hai phép đo khác nhau, không
phải file sai — nhưng header nay có **NEUTPED1/2/3** từng kênh để kiểm toán
trực tiếp (NEUTPED = mean, ghi rõ nên đọc per-channel).

**Trôi tên thẻ**: `SOLVERMS` (B4 cũ) / `SOLVRMS` (B5) / `WCSRMS` (product,
card 101) — ba tên một nghĩa.  Walk nay dùng đúng **`WCSRMS` + `WCSFIELD`**
của product; hai tên kia bị xóa khỏi file.

**Parity WCS (ghi vào đầu việc solver)**: PC1_1 = −0,001095 và
PC2_2 = −0,001021 cùng dấu ⇒ det(PC) > 0.  Đúng như user lưu ý, ảnh trời
chuẩn (Bắc lên, Đông trái) có det(PC) < 0; hai phần tử đường chéo cùng dấu
là **trục bị lật** (đối xứng gương so với quy ước) — 180° xoay thì GIỮ
det < 0.  Việc solver phải kiểm cả **dấu trục** (mirror-parity) bên cạnh
ràng buộc scale 3,740″/px.  (Chi tiết này cũng có thể là ảnh Seestar bị lật
trong quang học — WCS mô tả được ảnh gương, nhưng fit phải khớp SAO THẬT;
với dư sai 25–54 px đo ở card 143, chưa thể kết luận.)

## 2. B6 (SCNR) — ĐO KIỂM THEO YÊU CẦU: cảnh báo vật lý ĐÚNG

`scnr_green(work, amount=0.6)` — đúng lời gọi chuỗi.  Công thức
`G_new = 0,4·G + 0,6·min(G, R, B)` — kéo G về min(R,B) ở MỌI pixel.

| | **[O III] core** (1.046.868 px) | **trời** (393.216 px) |
|---|---|---|
| G | 6,814 → 4,995 ADU = **−26,70 %** | 2,650 → 1,957 = **−26,14 %** |
| G/R | 1,713 → **1,256** | 0,882 → 0,651 |
| G/B | 0,818 → **0,600** | — |
| R, B | không chạm | không chạm |

**Lõi [O III] bị cắt gần bằng đúng mức cắt ở trời** — thuật toán không có
mặt nạ bảo vệ, không phân biệt ám màu với phát xạ vật lý.  Tỉ lệ quang phổ
[O III]/Hα (G/R) trong lõi lệch **−27 %** đúng như user dự đoán.  Determinism
B6: 0,000000 ADU / 0 px.  Thẻ `SCNRCORE`/`SCNRSKY` được stamp vào header B6.

Ghi nhận thêm: B4 (guided pass) CÓ mặt nạ bảo vệ (Gaia + recurrence), SCNR
thì không — đây là chỗ hở duy nhất còn lại trong chuỗi chống lại tín hiệu
thật.

## 3. Quyết định cần user (đổi default là việc của bạn)

1. **Giữ amount=0.6 toàn khung** như nay (chấp nhận lệch [O III]/Hα −27 %)
   — với ảnh broadband, đây là hành vi đúng.
2. **Thêm mặt nạ bảo vệ cho SCNR** (như guided pass: chỉ SCNR ngoài vùng phát
   xạ) — đo được, cần code + test.
3. **Hạ amount** cho tới khi lõi mất ≤ 5 % (ước lượng amount ≈ 0,1) — nhưng
   khi đó ám xanh trời cũng chỉ được gỡ ~4 %.

Đề xuất của tôi: **(2)** — vì nó tách được hai mục tiêu (trời sạch, lõi giữ)
và cùng ngôn ngữ với mặt nạ đã có ở B4.  Song song, trục regime (AP-20 M1
đã có) sẽ gắn lựa chọn này cho narrowband/[O III]-rich vs broadband.

## 4. Bước walk

B5 đã đạt (user xác nhận). B6 đã chạy kèm đo kiểm; ảnh
`D:/tmp/step_check/step6_master.jpg` chờ user kiểm.  B7 = chroma_flatten,
B8 = finish.
