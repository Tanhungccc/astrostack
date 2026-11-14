# AUDIT — Stacking: master FITS đang mất sao (2026-11-09 23:0x)

Người thực hiện: thread "hi" (read-only với repo). Đo trực tiếp trên `D:/tapcode/astro_masters/*_v2.fits`,
`bench_siril/in/*.fits` (50 frame NGC7293 cùng đêm) và `bench_siril/work/stacked.fit` (stack Siril tham chiếu).
Script tái lập: `probe_stack_quality.py`, `probe_noise_efficiency.py`, `probe_smear.py`,
`probe_clip_vs_stars.py`, `probe_winsor_stars.py` (scratch thread "hi").

---

## 0. TL;DR

**Master của AstroStack đã xoá sạch sao ở 2/6 field** (NGC7293 825 frame, Eagle 475 frame), dù
frame gốc có sao rất sáng. Không phải do post-step (không có HISTORY star-removal, `--star-removal`
mặc định `off`) — mất trong bước **combine WINSOR**. Đã **tái lập được** hiện tượng trên 16 frame thật:
median/winsorized cho đỉnh sao 1.311–1.334 ADU, gần đúng master (1.369), trong khi mean cho 8.638 và
frame đơn 33.522.

---

## 1. Số đo

### 1.1 Sao bị xoá

| File | N frames | max ADU | p99.9 | số pixel > 2000 |
|---|---|---|---|---|
| frame đơn NGC7293 | 1 | **33.522** | 1.424 | **452** |
| Siril `stacked.fit` (50 frame, cùng field) | 50 | (chuẩn hoá 0…0.43) | — | nhiều điểm sáng thật |
| **NGC7293_master_v2** | 825 | **1.369** | 1.254 | **0** |
| **Eagle_master_v2** | 475 | **1.603** | 1.456 | **0** |
| M45_master_v2 | 160 | 67.190 | 3.024 | 16.727 |
| M87_master_v2 | 427 | 18.409 | 1.779 | 817 |
| M42_master_v2 | 378 | 1.870 | 1.429 | 0 |

- Master NGC7293: nền 1.149, cấu trúc sáng nhất chỉ **18,6 σ_highpass**; frame đơn: σ_hp = 28 ADU,
  sao 33.522 → ~1.100 σ. Tức dải động điểm sáng đã biến mất.
- Siril stack cùng field (50 frame): `hp_max / hp_sigma = 0.4308 / 0.000118 = 3.660σ` → sao còn nguyên.
- M45 sống sót vì sao quá sáng/bão hoà (lõi phẳng rộng vài px) — không phải vì config khác.

### 1.2 Config thực tế trong header master

```
STACKMTH = WINSOR     SIGLOW = 3.0   SIGHIGH = 3.0   WINSK = 1.5
SIGMIN   = 5          SIGTOL = 0.0005  WITMAX = 1000
STACKDEV = CUDA       WARPCON = keys-cubic-a=-0.75   DEBAYER = BILINEAR
REGMODEL = TRANSLATION (NGC7293, MilkyWay) / SIMILARITY+ECC (Eagle, M42, M45, M87)
VDITHER  = True       BIASCOR/DARKCOR/FLATCOR = False
TELESCOP = ZWO Seestar S30 Pro, XPIXSZ 2.9 µm, FOCALLEN 160 mm
```

### 1.3 Dither thật giữa các frame (đo bằng phase correlation, 1/20 px)

20 frame NGC7293 liên tiếp: **dy ∈ [-55, +60] px, dx ∈ [-2, +77] px** (rms dy 45, dx 18).
Không phải dither vài px — đây là nhảy hàng chục px giữa các sub. PSF bị undersample
(3,74"/px, FWHM ~2 px), nên lõi sao chỉ nằm trên 1–2 pixel.

### 1.4 Tái lập: ai xoá sao?

16 frame thật, patch 384², align bằng `skimage.phase_cross_correlation` (upsample 20), warp cubic:

| combiner | đỉnh sao (ADU) | ghi chú |
|---|---|---|
| 1 frame | 33.522 | tham chiếu |
| **mean** | **8.638** | còn sao (mất 4× do sai số align ±0,3 px) |
| **median** | **1.311** | **sao bị xoá** |
| **winsor 1,5σ (giống AstroStack)** | **1.334** | **sao bị xoá — trùng master 1.369** |

→ Cơ chế: tại pixel lõi sao, giá trị mẫu dao động giữa "có sao" (~16.000) và "không sao" (~1.200)
theo pha sub-pixel; `np.nanmedian` làm center → center = mức nền; σ winsorized co lại vòng lặp
(`estimate_sigma`, `fits_stack.py` ~1548–1573); bước reject `center ± 3σ` loại các mẫu "có sao";
`remaining >= 5` vẫn thoả (825 frame) → mean của phần còn lại = nền. Sao biến mất.

### 1.5 Hiệu suất SNR

- σ nhiễu high-pass: frame đơn **28,17 ADU**; master 825 frame **4,85 ADU**; kỳ vọng 28,17/√825 = **0,98 ADU**.
- ⇒ **N_eff ≈ 34/825 = 4%**. (Đây là *upper bound* của vấn đề: estimator high-pass còn bắt cả cấu trúc
  do interpolation/misregistration, nên con số thật có thể nhẹ hơn — nhưng rõ ràng master 825 frame
  chỉ đạt mức mà một stack ~50 frame phải đạt.)
- Siril 50 frame cùng field: σ tương đối 0,64% nền; master 0,70% → master 825 frame **không hơn** stack 50 frame.

### 1.6 Các quan sát phụ

- `BIASCOR/DARKCOR/FLATCOR = False`: master giữ pedestal bias ~1.110 ADU (BIAS keyword), nền 1.149
  ⇒ tín hiệu sky thật chỉ ~40 ADU trên nền 1.149. Mọi thống kê ADU (σ, scale, denoise) bị chi phối bởi pedestal.
- MilkyWay master có nền 4.436 ADU (khác hẳn 5 field còn lại ~1.150) → field này dùng filter khác/quy trình khác,
  cần xác nhận riêng (không kết luận trong audit này).
- Registration: NGC7293/MilkyWay dùng TRANSLATION; 4 field còn lại SIMILARITY+ECC. EQMODE=1 nên translation
  về lý thuyết đủ — nhưng Eagle (SIMILARITY) **vẫn mất sao** ⇒ lỗi không nằm ở model registration.

---

## 2. Kết luận nguyên nhân

1. **Nguyên nhân chính: WINSOR với center = median + WINSK 1,5 + reject 3σ** trên dữ liệu undersampled
   có dither lớn và sai số đăng ký sub-pixel ⇒ loại chính các mẫu "lõi sao" và giữ mẫu nền.
2. **Yếu tố phụ:** warp cubic + registration PHASE/ECC để lại sai số ~0,3–0,5 px; PSF 2 px khiến lõi sao
   nhảy giữa các pixel → đầu vào cho (1) càng tệ.
3. **Hệ quả kép:** mất sao *và* mất SNR (N_eff 4%) — cùng một cơ chế (rejection/clamp ở nhiều pixel).

---

## 3. Đề xuất (theo thứ tự)

**P0 — gate chống tái diễn (rẻ, làm ngay)**
Thêm test "star preservation" cho mọi stack: trên một tập frame có sao đã biết,
assert `max(master) ≥ 0,9 × max(single frame)` và `count(>2000 ADU) ≥ 0,5 × count(single frame)`,
và `SNR efficiency = (σ_single/σ_stack)² / N ≥ 0,6`. Master hiện tại fail cả 3.

**P1 — sửa combiner**
- Center cho winsorization: dùng **mean của phần chưa clip** hoặc median-of-medians, không dùng
  `nanmedian` trực tiếp trên phân bố lưỡng cực (sao + nền).
- Reject **bất đối xứng**: `SIGLOW = 3` (CR/trail/vệ tinh) nhưng `SIGHIGH = 6…10` (sao) — hoặc chỉ reject
  phía thấp cho dữ liệu undersampled.
- Phát hiện lưỡng cực: nếu `p90 - median > 5 × (median - p10)` thì **không reject** pixel đó
  (đó là sao, không phải outlier).
- Thêm preset `--combine star-safe` = sigma-clip bất đối xứng + không winsorize.

**P2 — registration**
- Fit **một translation toàn frame từ nhiều sao** (centroid k-of-n, RANSAC) thay vì phase correlation
  theo tile; mục tiêu sai số ≤0,05 px. Kiểm tra bằng residual FWHM sau align.
- Cân nhắc **drizzle pixfrac 0,8** thay warp cubic cho dữ liệu undersampled: giữ sampling PSF và bảo toàn flux,
  đồng thời làm lõi sao "mềm" hơn cho rejection.

**P3 — provenance**
- Ghi `COMBINE=`/`WINSK=`/`REGMODEL=` vào header (đã có) **và** ghi `N_EFF` (số mẫu trung bình thực tế sau reject)
  để audit SNR về sau.
- Bật `BIASCOR` (hoặc trừ bias 1.110) trước khi xuất master cho AI, để σ/scale phản ánh tín hiệu thật.

---

## 4. Tái lập

```bash
py -3.13 probe_stack_quality.py      # coverage, background tiles, PSF map, RGB reg, noise, outliers
py -3.13 probe_noise_efficiency.py   # N_eff vs sqrt(N)
py -3.13 probe_winsor_stars.py       # <-- phép thử quyết định: mean vs median vs winsor trên 16 frame thật
```
