# R5 — Literature evidence: star colors (Q1), PSF models (Q2), saturation reconstruction (Q3), color spaces (Q4)

- Date: 2026-11-07 · Author: AI2 (web research / read-only) · Scope: card 29 Q1–Q4, bổ sung evidence học thuật cho R1/R2.
- Method: arXiv (search/download/read sections) + WebFetch trang dữ liệu Mamajek (spt) cho bảng màu; tính toán hue HSV bằng script Python thuần (temp, không chạm repo) từ blackbody → CIE 1931 → sRGB → HSV.
- No repo file modified; no GPU/tests run.

---

## 1. Q1 — Màu sao thiên văn theo spectral type (false-positive risk của hue band 0.40–0.99)

### 1.1 Bảng màu chuẩn (Johnson-Cousins B−V, V−Ic, Gaia BP−RP)

Nguồn chính: **Pecaut & Mamajek (2013), arXiv:1307.2657** — Table 4/5 "modern intrinsic color-Teff-spectral type tabulation for dwarfs" (O9V–M9V), xây từ standard stars có pedigree + thu thập rộng rãi; các giá trị adopted mới nhất lấy từ trang dữ liệu chính thức của tác giả (`https://www.pas.rochester.edu/~emamajek/spt/`). Mốc cổ điển: **Johnson & Morgan (1953) / Johnson (1966)** hệ UBV (P&M13 recalibrate Q-method, Mục C.0.3).

| SpT | Teff (K) | B−V | V−Ic | BP−RP (Gaia) |
|---|---|---|---|---|
| O9V | 33300 | −0.312 | −0.369 | −0.512 |
| B0V | 31400 | −0.301 | −0.354 | −0.491 |
| B5V | 15700 | −0.156 | −0.165 | −0.231 |
| A0V | 9700 | 0.000 | 0.004 | −0.037 |
| A5V | 8100 | 0.160 | 0.186 | 0.194 |
| F0V | 7220 | 0.295 | 0.340 | 0.384 |
| F5V | 6550 | 0.440 | 0.508 | 0.590 |
| G0V | 5930 | 0.595 | 0.673 | 0.770 |
| G2V (Mặt Trời) | 5770 | 0.650 | 0.710 | 0.815 |
| G5V | 5660 | 0.680 | 0.738 | 0.870 |
| K0V | 5270 | 0.816 | 0.853 | 0.983 |
| K5V | 4440 | 1.150 | 1.261 | 1.430 |
| M0V | 3850 | 1.420 | 1.692 | 1.840 |
| M2V | 3560 | 1.505 | 2.166 | 2.230 |
| M5V | 3060 | 1.830 | 3.278 | 3.350 |

Ghi chú: P&M13 xác nhận (B−V)_o của O9/B0 dwarf ≈ −0.32…−0.31, và solar B−V ≈ 0.653±0.003. Bảng trên là chuẩn được dùng rộng rãi (câu trả lời trực tiếp cho "B−V theo spectral type").

### 1.2 B−V → RGB → hue HSV (định lượng, tính lại cho AstroStack)

Hue HSV không phải đại lượng trắc quang chuẩn; để định lượng ta tính qua: B−V → T (công thức giải tích **Ballesteros 2012, arXiv:1201.1809**: T = 4600·(1/(0.92·BV+1.7)+1/(0.92·BV+0.62))) → blackbody Planck → CIE 1931 XYZ → linear sRGB → gamma sRGB → HSV. Kịch bản: (a) tuyệt đối (normalize max=1), (b) white-balance về G2V=trắng (cách render thường dùng trong astrophotography).

| SpT | B−V | Hue (a) tuyệt đối | Hue (b) WB G2V | S (b) |
|---|---|---|---|---|
| O9V | −0.312 | 0.622 | 0.612 | 0.37 |
| B0V | −0.301 | 0.622 | 0.612 | 0.37 |
| B5V | −0.156 | 0.622 | 0.611 | 0.32 |
| A0V | 0.000 | 0.625 | 0.609 | 0.27 |
| A5V | 0.160 | 0.633 | 0.607 | 0.21 |
| F0V | 0.295 | 0.653 | 0.606 | 0.16 |
| F5V | 0.440 | 0.764 (S=0.03) | 0.605 (S=0.10) | ~0.1 |
| G0V | 0.595 | 0.034 (S=0.06) | 0.603 (S=0.03) | ~0.03 |
| G2V | 0.650 | 0.054 (S=0.08) | 0.603 (S=0.001) | ~0 |
| G5V | 0.680 | 0.060 | 0.103 | 0.01 |
| K0V | 0.816 | 0.075 | 0.101 | 0.08 |
| K5V | 1.150 | 0.084 | 0.099 | 0.21 |
| M0V | 1.420 | 0.086 | 0.097 | 0.31 |
| M2V | 1.505 | 0.086 | 0.096 | 0.34 |
| M5V | 1.830 | 0.086 | 0.094 | 0.44 |

### 1.3 Kết luận Q1 (bằng chứng hỗ trợ R2 §1.1)

1. **Toàn bộ sao lam thật (O/B/A và lùn trắng) nằm TRONG band hue [0.40, 0.99]** của Siril unpurple: H ≈ 0.60–0.63 (độc lập với white-balance ở mức ~0.05). Band này thực chất phủ cyan→lam→tím→magenta (như R2 đã chỉ ra từ `unpurple.c:71-76`). → Detector không thể phân biệt "tím do quang sai" với "lam do vật lý". **Severity HIGH của R2 được xác nhận bằng số liệu chuẩn.**
2. Sao K/M (cam/đỏ) có H ≈ 0.09–0.10 — ngoài band, an toàn.
3. Sao F/G (trắng/vàng) có **S≈0** → hue không ổn định (chỉ số theo nhiễu) → pixel loại này có thể "rơi" vào band một cách ngẫu nhiên nếu thêm noise. Đây là cơ chế thứ hai tạo false-positive, ngoài sao lam.
4. Hệ quả thiết kế: bất kỳ gate unpurple nào cũng **bắt buộc thêm điều kiện S > ngưỡng** (ví dụ S ≥ 0.15–0.2) và lý tưởng là mask theo candidate list recovery (R2 §6.2) — nếu không, vừa ăn nhầm sao lam vừa ăn nhầm nền nhiễu.
5. Gaia BP−RP có sẵn trong bảng trên và trong catalog Gaia (mà s5_gaia_crosscheck đã dùng) → nếu cần phân biệt "lam thật vs tím giả", **BP−RP (hoặc B−V) từ catalog là phân biệt tốt hơn hue** vì nó đo màu vật lý, không phụ thuộc render/white-balance.

---

## 2. Q2 — Mô hình PSF: Moffat vs Gaussian vs Airy; chọn β thế nào

### 2.1 Các nguồn chính

| Nguồn | Nội dung then chốt |
|---|---|
| Moffat (1969), A&A 3, 455 | Định nghĩa Moffat; động lực: mô hình cánh PSF khí quyển tốt hơn Gaussian. |
| Trujillo et al. (2001), arXiv:astro-ph/0109067 | **β ≈ 4.765 là best fit cho PSF dự đoán từ lý thuyết nhiễu loạn khí quyển** (Moffat). Moffat chứa Gaussian như trường hợp giới hạn β→∞. Moffat ổn định số học khi mô hình PSF hẹp (HST). Cánh PSF làm đổi tham số profile 10–30% so với giả định Gaussian. Công thức: PSF(r)=((β−1)/πα²)·[1+(r/α)²]^(−β), FWHM = 2α√(2^(1/β)−1). |
| Xin et al. (2018), arXiv:1805.02845 (SDSS Stripe 82, ~947k field) | PSF quan sát được mô tả tốt bởi **von Kármán turbulence theory** (2 tham số: FWHM + outer scale L0 ≈ 5–100 m), tốt hơn fit 6-tham-số "double Gaussian + power-law wing" của SDSS pipeline; cánh power-law "reminiscent of the Moffat function". Cánh PSF có thành phần instrumental (tán xạ trong CCD, e.g., i-band) — không thuần khí quyển. |
| Diolaiti et al. (2000), arXiv:astro-ph/0004101 (StarFinder) | Trong phân tích trường sao dày đặc (star recovery), khuyến nghị **trích PSF empirical từ chính frame** (từ các sao sáng cô lập) thay vì ép công thức giải tích; Moffat/Gaussian chỉ dùng khi cần mô hình tham số. |
| Stetson (1987), PASP 99, 191 (DAOPHOT) | Chuẩn ngành cho PSF-fitting photometry; DAOPHOT dùng PSF empirical (lookup) từ sao, không gán cứng Moffat; trong IRAF/DAOPHOT, tham số Moffat mặc định β=2.5 khi dùng mô hình giải tích. |
| Anderson & King (2000), PASP 112, 1360 (HST "effective PSF") | Với không gian (diffraction-limited), dùng PSF empirical "effective" (gồm Airy + quang sai + CCD) — Airy thuần chỉ đúng cho hệ diffraction-limited lý tưởng. |

### 2.2 So sánh và tiêu chuẩn chọn

- **Gaussian**: chỉ đúng ở lõi (S ≈ 0.5·FWHM); underfit cánh → mất flux ngoài ~2·FWHM (10–30% sai số tham số theo Trujillo). Không nên dùng làm mô hình mặc định cho sao ground-based.
- **Airy (Bessel j1)**: đúng cho ảnh diffraction-limited (kính không gian, on-axis, không seeing). Với ground-based seeing-limited (bao gồm toàn bộ case sử dụng của AstroStack), Airy không phù hợp; nó cũng có cánh yếu `r^-3` đặc trưng nhưng nhỏ hơn cánh khí quyển.
- **Moffat**: lựa chọn mặc định hợp lý cho seeing-limited — 2 tham số (α, β) + 2 hình dạng (anisotropy/ratio + angle như Siril). **Cách chọn β đúng: fit β như tham số tự do từng sao/frame (χ²/least-squares), không gán cứng.** Giá trị lý thuyết β=4.765 (Trujillo) là điểm khởi đầu hợp lý; β quan sát thường rơi vào khoảng ~2.5–4.7 (software default 2.5; theory 4.765; SDSS von Kármán tương đương β≈4–5 ở lõi). Cánh xa (r>10″) cần mô hình thêm (instrumental tail — Xin et al.) — với kernel 5×FWHM của Siril không chạm tới.
- **Cảnh báo tương thích công thức**: quan hệ FWHM = 2α√(2^(1/β)−1) (Trujillo Eq. 2) — với β=4.765 thì α ≈ 1.26·FWHM, trong khi Siril `synthstar.c` đặt α = 0.6667·FWHM (≈ tương đương β≈1.55). Nếu port, phải định nghĩa nhất quán (giữ nguyên quan hệ chuẩn hoặc ghi rõ convention), nếu không cánh Moffat tổng hợp sẽ khác hẳn profile fit.
- Siril hiện tại: `makemoffat` (β từ fit hoặc avg, α=0.6667·FWHM, anisotropic) cho sao không bão hòa; ép Gaussian khi `has_saturated` (synthstar.c:532-535) — xem Q3.

### 2.3 Kết luận Q2

Literature ủng hộ: Moffat (β fit tự do, fallback β≈4.765 hoặc β≈2.5–4.7 vùng chấp nhận được) cho star recovery ground-based; Gaussian chỉ cho lõi/sao bão hòa; Airy không dùng cho ground-based. Nếu có thể, dùng PSF empirical (StarFinder/DAOPHOT style) làm chuẩn vàng để kiểm chứng mô hình giải tích.

---

## 3. Q3 — Saturation/highlight reconstruction: có chuẩn nào không?

### 3.1 Bằng chứng: không có "chuẩn" tái tạo lõi clip, nhưng có giao thức và kỹ thuật rõ

| Nguồn | Nội dung |
|---|---|
| Lupton et al. (2004), arXiv:astro-ph/0312483, §III "Detector Saturation" | Pipeline SDSS **không cố phục hồi counts lõi sao bão hòa**; xử lý bằng cách thay vùng bão hòa bằng **màu trung bình của pixel tiếp giáp** (annulus color) để tránh artifact (chỉ áp cho pixel > M, không trung bình qua bleed trail). Phương án Eq. 2 giữ màu đúng ngay cả khi bão hòa (vì R:G:B là tỷ lệ). — Đây chính là khuyến nghị "annulus hue / fallback" của R1 §6–7. |
| Winecki & Kochanek (2024), arXiv:2404.15405 | Photometry sao bão hòa (ASAS-SN, g≈4–14) bằng **MLP neural network** trên vùng ảnh quanh sao — đạt độ chính xác khá (unbiased) so với dispersion 15–85%. Cho thấy hướng "học mô hình từ dữ liệu" thay vì giải tích. |
| Su et al. (2021), arXiv:2111.10054 | Kỹ thuật **PSF-wing**: với PSF ổn định (Spitzer), đo flux sao bão hòa từ cánh PSF chưa clip — nguyên tắc: thông tin flux nằm ở cánh, không phải pixel clip. |
| Marois et al. (2006), arXiv:astro-ph/0604256 | Astrometry/photometry cho **saturated & coronagraphic PSF** (high-contrast imaging) — dùng self-calibration: saturated core được mô hình hóa (giả định đối xứng) trong khi cánh đo được. |
| Innis et al. (2005), arXiv:astro-ph/0502411 | Vùng bão hòa mở rộng (photographic plates); flux profile theo được nhiều độ — cảnh báo đừng coi vùng clip là giới hạn thông tin nếu vẫn còn cánh đo được. |
| Ma et al. (2014), arXiv:1407.8280 | **Nonlinear photon transfer curve**: CCD có vùng phi tuyến TRƯỚC clip cứng (saturation) → photometry bias xuất hiện trước cả 65535; cần đo PTC để biết "soft saturation" bắt đầu ở đâu. |
| Carrasco et al. (2018), arXiv:1805.08985 (GLACiAR) | Chuẩn hóa giao thức **injection-recovery / completeness**: chèn nguồn mô phỏng (flux/PSF đã biết) vào dữ liệu thật, chạy lại pipeline, đo tỷ lệ recovered + độ chính xác flux — đây là metric tiêu chuẩn để định lượng năng lực phục hồi (áp dụng được thẳng cho Q4 unclip: flux ±3%, peak ±5%, ring residual). |

### 3.2 Kết luận Q3

- **Không tồn tại chuẩn quốc tế "tái tạo vùng cháy sáng"** (không có ISO/paper chuẩn); nhưng literature thống nhất 3 nguyên tắc:
  1. **Không bao giờ tin counts pixel đã clip** (Lupton, Marois); thông tin flux nằm ở cánh chưa clip (Su).
  2. **Phục hồi bằng mô hình** (PSF fit: Gaussian/Moffat trên cánh; hoặc ML — Winecki) chứ không phải nội suy pixel.
  3. **Với mục đích hiển thị/màu**: thay vùng clip bằng màu annulus/neighbor (Lupton) — đúng như guard "saturated-star → hue từ annulus" của R1.
- **Injection-recovery là metric chuẩn để gate** (GLACiAR + thực hành survey) — AstroStack đã có hạ tầng này (docs/12_TEST_PLAN.md; R2 §4.3) và cần giữ cho Q4.
- Rủi ro "rescale toàn ảnh" của Siril unclip (R2 §3.3) không được literature biện minh — nên xử lý theo hướng không đổi flux toàn cục (gate parity flux).

---

## 4. Q4 — Color space: HSL/HSV vs LAB vs linear RGB khi tổng hợp sao

### 4.1 Bằng chứng

| Nguồn | Nội dung |
|---|---|
| Lupton et al. (2004), arXiv:astro-ph/0312483 | **RGB đúng trong thiên văn = ánh xạ giữ màu vật thể độc lập với độ sáng**: R = r·f(I)/I, G = g·f(I)/I, B = b·f(I)/I (I=(r+g+b)/3), stretch chung f (asinh/linear) → màu là "tỷ lệ kênh", không phải giá trị tuyệt đối. Per-channel stretch làm màu phụ thuộc độ sáng (burn-out white stars). → **Khuyến nghị này trùng hợp 100% với R1 §4 (giữ linear, gain chung) và kiến trúc AstroStack (shared luminance stretch).** |
| Rector et al. (2007), arXiv:astro-ph/0412138 | Triết lý tạo ảnh trình diễn: LRGB method, luminance gắn với SNR, màu = thông tin; khuyến cáo color management workflow. Ủng hộ việc tách L (SNR cao) khỏi màu — đúng tinh thần HSL-preserve (giữ H/S, tổng hợp L). |
| Fairchild, *Color Appearance Models* (2005/2013) + Wyszecki & Stiles, *Color Science* | CIELAB (L*a*b*) được thiết kế để **perceptually uniform**; HSV/HSL là biến đổi tọa độ thuần (vô hại về round-trip nhưng KHÔNG perceptually uniform), và hue không ổn định khi S→0. → LAB đáng dùng khi cần "cảm nhận" (e.g., preserve-lightness SCNR của Siril, ΔE2000), nhưng không bắt buộc khi chỉ cần *mang theo* tỷ lệ màu. |
| Siril (arXiv:2408.03346) + Siril source (R1/R2) | Thực hành cộng đồng: synthstar giữ H/S gốc + L tổng hợp (chính xác là "chromaticity-preserving luminance boost"); SPCC (spectro-photometric color calibration) dùng Gaia để chuẩn màu; SCNR có nhánh preserve-lightness qua LAB. Siril tự cảnh báo không tin H/S trong vùng bão hòa (synthstar.c:727-728). |

### 4.2 Kết luận Q4

1. **HSL/HSV là cách hợp lệ để "chuyên chở" màu** (round-trip lossless ~1e-7 theo R1; về bản chất tương đương với ánh xạ giữ-màu của Lupton khi chỉ thay L). Không cần chuyển sang LAB cho mục đích *synthesis* vì LAB không cải thiện việc giữ tỷ lệ kênh mà thêm chi phí + out-of-gamut (R2 §2.3).
2. **Nhưng hue chỉ có nghĩa khi S đủ lớn** (Fairchild; đo của R1 §5: nền nhiễu S≈0.08–0.21) → bắt buộc mask H/S theo SNR/annulus (thống nhất R1 §7 và Lupton §III).
3. **Linear RGB trước stretch là bắt buộc** nếu muốn màu vật lý nhất quán (Lupton; R1 §4) — AstroStack đã đúng.
4. Nếu sau này cần metric màu cảm nhận (ΔE2000 — R2 §4.3) thì dùng LAB — đó là mục đích chuẩn của LAB.

---

## 5. Tổng hợp: bảng bằng chứng cho card 29 Q1–Q4

| Q (card 29) | Quyết định dự kiến (R2) | Bằng chứng literature | Kết luận hỗ trợ |
|---|---|---|---|
| Q1: HSL-preserve giảm chroma blobs? | Cần thiết kế lại nguồn H/S (raw frames/catalog) | Lupton Eq.2 (giữ màu, tránh white/burn); Rector LRGB; P&M13 (catalog màu khả dụng); R1 (round-trip lossless + guards) | **Hỗ trợ** — nhưng H/S phải lấy từ nơi có tín hiệu (raw frames hoặc catalog), kèm mask S/annulus; không nuốt nền |
| Q2: unpurple hue band loại nhầm sao xanh/đỏ? | KHÔNG default; opt-in có starmask + threshold | P&M13 B−V + tính toán hue (mục 1.2): toàn bộ O/B/A ∈ band [0.40,0.99]; K/M ngoài band | **Xác nhận severity HIGH** — band ăn nhầm sao lam thật; phải thêm gate S và dùng B−V/BP−RP catalog nếu cần phân biệt |
| Q3: scnr cho green cast Seestar? | REJECT MIN-form full-strength | Siril scnr (mask modes); Fairchild/LAB (preserve-lightness đắt, out-of-gamut); R2 §2 (cắt 1/3 nền nhiễu, ăn vòng OIII) | **Hỗ trợ reject** — MIN-form không phải công cụ chống speckle; chỉ xem lại dạng mask + đo green cast F50 |
| Q4: unclip phục hồi M45 65535? | Tích hợp sớm có điều kiện (sửa copy-back, gate rescale, injection-recovery) | Lupton §III (không phục hồi counts; thay annulus màu); Su 2021 / Winecki 2024 / Marois 2006 (phục hồi từ cánh/mô hình); GLACiAR (injection-recovery là chuẩn gate); Ma 2014 (phi tuyến trước clip) | **Hỗ trợ tích hợp có điều kiện** — mô hình hoá core từ cánh, không nội suy pixel clip; bắt buộc injection-recovery flux/chuẩn; tránh rescale toàn ảnh |

---

## 6. References

1. Pecaut, M. J. & Mamajek, E. E. 2013, ApJS 208, 9 — *Intrinsic Colors, Temperatures, and Bolometric Corrections of Pre-Main Sequence Stars* — arXiv:1307.2657 (bảng màu dwarf O9V–M9V). Data files: https://www.pas.rochester.edu/~emamajek/spt/
2. Johnson, H. L. & Morgan, W. W. 1953, ApJ 117, 313 — hệ UBV (mốc cổ điển, qua P&M13).
3. Ballesteros, F. J. 2012, EPL 97, 34008 — *New insights into black bodies* — arXiv:1201.1809 (công thức T(B−V)).
4. Moffat, A. F. J. 1969, A&A 3, 455 — *A Theoretical Investigation of Focal Plane...* (Moffat profile).
5. Trujillo, I., Aguerri, J. A. L., Cepa, J., Gutiérrez, C. M. 2001, MNRAS 328, 977 — *The effects of seeing on Sérsic profiles. II. The Moffat PSF* — arXiv:astro-ph/0109067 (β=4.765; FWHM=2α√(2^(1/β)−1)).
6. Xin, B. et al. 2018, MNRAS — *A Study of the Point Spread Function in SDSS Images* — arXiv:1805.02845 (von Kármán; cánh Moffat-like; outer scale 5–100 m).
7. Diolaiti, E. et al. 2000, A&A 147, 335 — *StarFinder: an IDL GUI based code to analyze crowded fields...* — arXiv:astro-ph/0004101 (PSF empirical từ frame).
8. Stetson, P. B. 1987, PASP 99, 191 — *DAOPHOT: A computer program for crowded-field stellar photometry* (PSF empirical; IRAF Moffat default β=2.5).
9. Anderson, J. & King, I. R. 2000, PASP 112, 1360 — *Toward High-Precision Astrometry and Photometry with the WFPC2* (effective PSF cho diffraction-limited).
10. Lupton, R. et al. 2004, PASP 116, 133 — *Preparing Red-Green-Blue (RGB) Images from CCD Data* — arXiv:astro-ph/0312483 (giữ màu; asinh; §III saturation → annulus color).
11. Rector, T. A. et al. 2007, PASP 119, 1461 — *Image-Processing Techniques for the Creation of Presentation-Quality Astronomical Images* — arXiv:astro-ph/0412138.
12. Winecki, D. & Kochanek, C. S. 2024 — *Photometry of Saturated Stars with Neural Networks* — arXiv:2404.15405.
13. Su, K. Y. L. et al. 2021 — *Accurate Photometry of Saturated Stars Using the PSF-Wing Technique with Spitzer* — arXiv:2111.10054.
14. Marois, C. et al. 2006 — *Accurate Astrometry and Photometry of Saturated and Coronagraphic PSFs* — arXiv:astro-ph/0604256.
15. Innis, J. L. et al. 2005 — *Aperture Photometry of Saturated Star Images from Digitised Photographic Plates* — arXiv:astro-ph/0502411.
16. Ma, B. et al. 2014 — *The nonlinear photon transfer curve of CCDs and its effects on photometry* — arXiv:1407.8280.
17. Carrasco, D. et al. 2018 — *GLACiAR: source recovery and completeness simulations in galaxy surveys* — arXiv:1805.08985.
18. Richard, C. et al. 2024 — *Siril: An Advanced Tool for Astronomical Image Processing* — arXiv:2408.03346.
19. Fairchild, M. D. 2013, *Color Appearance Models*, 3rd ed., Wiley (perceptual uniformity; HSV/HSL không perceptual).
20. Wyszecki, G. & Stiles, W. S. 2000, *Color Science*, 2nd ed., Wiley.

---

## 7. Caveats

- Bảng màu P&M13 sai số ~0.01–0.03 mag (M dwarf ~0.1); hue tính từ blackbody là xấp xỉ (sao thật có line blanketing, không phải blackbody tuyệt đối; khác biệt ≤ 0.02–0.05 mag tương đương Δhue nhỏ).
- Hue tuyệt đối phụ thuộc white-balance/render; tuy nhiên kết luận "O/B/A ∈ [0.40, 0.99]" bền vững với mọi kịch bản render hợp lý.
- Không có paper nào khuyến nghị cứng "β=2.5–4.7" như một dải chuẩn; dải này là hợp của (a) lý thuyết β≈4.765 (Trujillo), (b) software default β=2.5 (DAOPHOT/IRAF), (c) kết quả fit SDSS/von Kármán. Tiêu chuẩn đúng là fit β tự do; dùng giá trị cố định chỉ khi cần tốc độ/ổn định.
- Kernel 5×FWHM (Siril) không phủ cánh xa (>10″) nơi có instrumental tail (Xin) — không ảnh hưởng quyết định chính.

*End of R5. Read-only web research (AI2). Không sửa code, không chạy GPU/tests.*
