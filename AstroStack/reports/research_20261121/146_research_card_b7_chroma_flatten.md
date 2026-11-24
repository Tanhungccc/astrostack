# Card 146 — B7 (chroma_flatten) + trả lời 2 audit của user

Date: 2026-11-24 · Status: **landed** · Quyết định user: **(i)** chạy tiếp B7,
không noise-gate cho SCNR (lý do user đưa ra được ghi nhận: SCNR sinh ra để
cắt gai sắc độ 1–2,5σ, gate k·σ sẽ biến nó thành bộ lọc outlier; lệch
−0,297 ADU còn nhỏ hơn chênh tự nhiên B−G = 0,539 ADU tại B5; và nếu B7 xong
còn lệch thì chỉ cần tịnh tiến median 3 kênh về 0 — phép không tham số).

## 1. Audit 1 — dấu của SCNRCORE: user ĐÚNG

`G_new = (1−a)·G + a·min(G, max(R,B))` ⇒ **G_new ≤ G tại mọi pixel**.  Số
"+0,26%" in trước đó là convention `% loss` (`100·(1−g1/g0)`) bị **nhãn sai**.
Giá trị thật: **−0,822 ADU = −0,256 % (MẤT)**; G/R và G/B cùng hạ −0,256 %
(khớp tuyệt đối — chỉ G đổi).  Thẻ header đã sửa thành
`SCNRCORE = 0.256  "SCNR G LOSS % ..."`.

## 2. Audit 2 — mẫu số: đo TRÊN dữ liệu đã trừ pedestal ✓

Sky medians B5 = +0,208 / +0,133 / +0,417 ADU (≈ 0); lõi G = **321,4 ADU
trên nền ~0** (70,5σ trên nhiễu).  ⇒ hao hụt thật **0,823 ADU**.  Nếu dính
pedestal 1200 ADU con số sẽ là 3,89 ADU — **không phải**.  Số liệu sạch.

**Bệnh lây**: chính thẻ `SCNRSKY = 42,801` cũng là % trên mẫu số gần 0 (mean
trời 0,756 → 0,433) — vô nghĩa.  Đã thay bằng **độ dịch ADU**
`SCNRSKY = −0,2967` (median 6 box), kèm chú thích "use ADU, not % of a ~0
mean".  Đây là họ bài học chung: **tỉ lệ phần trăm trên mẫu số gần 0 là ảo** —
cùng gia đình card 50 (không so plane khác sampling) và card 138/145.

## 3. Nhãn sai thứ ba — thứ tự kênh (ghi nhận trung thực)

Bảng in đầu tiên của B7 gán `g6,r6,b6 = (ch0,ch1,ch2)` — tức R,G,B nhưng
nhãn là G,R,B ⇒ "G 318,408" thực ra là R.  Đo lại với nhãn đúng:

| kênh | B6 → B7 (lõi 315 px) |
|---|---|
| R | 318,408 → 318,587 (+0,056 %) |
| **G** | **320,623 → 320,623 (+0,000 %)** |
| B | 320,867 → 320,840 (−0,008 %) |
| G/R | 1,0070 → 1,0064 · G/B 0,9992 → 0,9993 |

Ba lần nhãn sai (dấu %, mẫu số %, thứ tự kênh) đều do bảng in của probe —
mỗi lần user bắt được.  Bài học: in số kèm **đơn vị + kênh + mẫu số** trong
cùng một dòng, và nghiệm thu bằng **định danh phần tử** (dưới đây), không
bằng nhãn.

## 4. B7 (chroma_flatten) — đúng lời gọi chuỗi

`flatten_background_chroma(work, memo=StatsMemo())` — 264 tile, bề mặt bậc 1
fit robust trên tile nền (loại sao/tinh vân), trừ khỏi R và B.

**Hợp đồng được chứng minh bằng định danh**: `G(B6) == G(B7)` **bit-identical**
— flatten chỉ chạm R, B đúng như docstring.  Lõi [O III] giữ (G +0,000 %,
G/R & G/B đổi < 0,1 %); lõi sao top 86: **1,0001**; noise 3 kênh
**11,469/11,540/11,928 không đổi**; determinism **0,000000 ADU / 0 px**.

**Mottle sắc độ tần số thấp** (mục tiêu của bước, sd qua 6 vùng trời của
trường đã làm mượt 128 px): R−G **0,385 → 0,316 (−18 %)**, ptp 1,086 → 0,981;
B−G 0,551 → 0,577 (+5 %, nằm trong nhiễu của chính phép đo).  Số record của
hàm (264 tile): ch0 rms 0,3411 → 0,3218 · ch2 rms 0,5047 → 0,4262.  Kết luận
trung thực: **R−G cải thiện đo được, B−G thì không phân giải được** với ước
lượng này — cả hai đều ~5 % của σ.

## 5. Header chain B5→B7 (gửi kèm FITS để user đối chiếu)

`step7_master.fits` mang đủ: `NOISEAT=step7-chroma_flatten`, `BGPROV`,
`NEUTPED` + `NEUTPED1..3`, `SCNRMODE=max`, `SCNRAMT=0.6`, `SCNRCORE=0.256
(G LOSS %)`, `SCNRSKY=−0.2967 ADU`, `WBGAINR/G/B`, `WBSTARS=1`, `WCSRMS`,
`WCSFIELD`, toàn bộ WCS cards, HISTORY B4→B7, `CHECKSUM` verify=1.

B8 = finish (bước cuối chuỗi) — việc walk kế.
