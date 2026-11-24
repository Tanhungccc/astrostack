# Card 148 — Auto-crop biên dither + đồng bộ audit + giải mâu thuẫn FWHM

Date: 2026-11-24 · Status: **landed (2/3 quyết định)** · Nguồn: user audit
ảnh fullchain_finish (2 khuyết tật thẩm mỹ + 4 điểm audit) + 3 quyết định
sản phẩm.

## 1. Quyết định #1 — Auto-crop biên dither: ĐÃ LÀM (mặc định ON)

`coverage_border_from_history(header, shape)` — biên **chính xác 100 % độ
phủ** = giao các footprint đã warp, đọc từ **đúng dòng REG map của engine**
trong HISTORY (`REG nnnn map0=a,b,tx` / `map1=c,d,ty`) — không ước lượng, 0
lượt đọc pixel.  Kết quả trên session thật (20 frame Helix LP):

    CROPX0=78  CROPX1=2  CROPY0=61  CROPY1=56   (COVBORDER=100% coverage)

**Khớp chính xác các dải user đo** (mép trái ~78, mép trên ~60, mép dưới
~56).  Artifact finish: (3, 3840, 2160) → **(3, 3723, 2080)**.

Đúng yêu cầu kỹ thuật: crop **TRƯỚC** BE(QUAD) — biên thiếu độ phủ không còn
kéo lệch mặt cong trừ nền.  Cờ tắt: `--no-finish-crop`
(`ServiceOptions.finish_crop`).  Lỗi thì ghi `CROPFAIL` có tên, không im.

**Hai con bọ bị test bắt** (ghi vì đều là bệnh cũ):
1. Lưu key **int** nhưng tra **string** (`"0" in tr`) ⇒ `full` luôn rỗng,
   hàm trả None cho mọi header — test "identity" phát hiện ngay.
2. **Hướng map đảo ngược**: `map` là inverse map (canvas→frame) — tx=−78
   nghĩa là frame KHÔNG phủ mép TRÁI (đúng như user quan sát), không phải
   mép phải.  Code tôi suýt crop nhầm cạnh; test kỳ vọng (20, 5, 10, 8) đúng
   ngay từ đầu.  Bài học: với warp/affine, luôn hỏi "map này ánh xạ ĐI hay
   VỀ" trước khi nhân ma trận.

## 2. Quyết định #3 — Đồng bộ audit: ĐÃ LÀM

Bản full-chain trước đó thiếu bộ thẻ mà bản walk có.  Nay `run_auto_finish`
ghi đủ: **NEUTPED1/2/3 + NEUTPED** (pedestal thật từ neutralize),
**CATSNAP** (58of284), **FINCHAIN có `+CHROMA`** (trước đó chuỗi tag không
ghi nhận giai đoạn này), **CHROMA vô hướng** (CHRTILES=262, CHR0BEF/AFT,
CHR2BEF/AFT — thay cho dict string bị cắt 68 ký tự), và **SCNRGPRO/SCNRGSKY**
— bản tổng quát của SCNRCORE/SCNRSKY, đo ngay trên pixel mà SCNR chạm:
protected **−0,075 ADU** vs unprotected **−0,188 ADU** — mặt nạ bảo vệ giảm
2,5× mức SCNR chạm vào tín hiệu (đo được, không phải tuyên bố).

## 3. Audit #2 — mâu thuẫn FWHM: GIẢI XONG, ba instrument ba mục đích

| Instrument | Giá trị | Đo gì | Đáng tin? |
|---|---|---|---|
| `self_check.measured.fwhm_px` | **3,479** | **anchor của ENGINE** (trước services — card 77, cố ý: services được phép đổi PSF; code comment: local_bayes đọc 4,23 px nơi engine đọc 3,46) | ✅ cho regression check |
| `services.local_bayes.fwhm_ratio` (**BAYESF**) | **0,9559** | **pinned positions** (S35: cùng sao, cùng vị trí) | ✅ **đã xác minh**: gọi `_pinned_fwhm_ratio(B1, lb)` = **0,9559** khớp header |
| bảng auto-selection | 3,479 → 4,261 (+22 %) | bộ SAO KHÁC NHAU (279 → 650 phát hiện) | ❌ **ảo theo S35** |

⇒ local_bayes làm sao **nhỏ đi 4,4 %** (sắc hơn), không phải phình +22 %.
Số "+24 %" trong bảng của tôi là artefact auto-selection — **đính chính**.
Dict `measured` nay có nhãn: `fwhm_px_basis` + `fwhm_px_measured` (giá trị
đo trên ảnh hậu-services) — hết trộn hai thời điểm không nhãn.

## 4. Còn lại (tên sẵn, theo thứ tự user)

1. **Chroma-denoise tần số trung bình** (quyết định #2, ưu tiên thẩm mỹ nền):
   lọc Cb/Cr hoặc a*/b* ở 15–40 px trong không gian YCbCr/Lab + mặt nạ bảo vệ
   sao/lõi — cần card riêng + A/B.  Khuyết tật "da báo" trung bình KHÔNG bị
   crop chữa (crop chỉ hết biên); đo lại sau khi làm.
2. **Solver WCS** (card 143 §5): CD bất thường hướng + parity trục — Gaia WB
   vẫn fallback (WBSTARS=1, WCSRMS 5,41").
3. Ba điểm audit lẻ user nêu: `plan.colour/finish.applied=false` dù service
   đã chạy (S31: applied phải theo service thật); `actuals.peak_ram_mb`
   4190 MB vs estimate 1028 MB (4× — model RAM cần đo lại); `regime.dither`
   vẫn "header-claim:no" dù REG map cho thấy dither ±78 px (dùng chính
   `coverage_border_from_history` để ghi dither ĐO ĐƯỢC).
