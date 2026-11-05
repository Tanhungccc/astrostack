# Kế hoạch test tuần tự AstroStack (2026-11-05)

> Quy tắc (user directive): kiểm tra TỪNG BƯỚC — bước nào xong, báo số liệu + ảnh,
> chờ duyệt mới qua bước sau. Không gộp chung.
> [MỚI] = tính năng từ nghiên cứu 3-agent (RESEARCH_FAINT_SIGNAL.md) đã tích hợp.

## 0. Đánh giá chọn lọc các phương pháp nghiên cứu

| Phương pháp (nguồn) | Quyết định | Lý do |
|---|---|---|
| GHS SP-anchored + Highlight Protection | ✅ CHỌN → `--stretch sp-hp` (mặc định) | giữ star flux 2.97× vs asinh a=300, ring nguyên vẹn |
| MTF midtone | ✅ CHỌN (tùy chọn) → `--stretch mtf` | chuẩn, đơn giản, so sánh với sp-hp |
| Asinh (Lupton) bảo vệ màu | ✅ CHỌN → `--color-asinh` | giữ tỷ lệ màu khi kéo midtones |
| Background sample-grid polynomial/RBF | ✅ CHỌN (đã có ABE trong auto_optimize) | giữ ring 99.6% (v4/v5/v6 đo được); thay thế median kernel |
| Sliding median kernel (31/512) cho background | ⚠️ CÓ ĐIỀU KIỆN (dùng ĐÚNG bước) | ăn sạch ring nếu dùng làm display/combine background (0.0000 vs 0.0028 đo được); NHƯNG hợp lệ khi (a) kernel << vật thể giữ → background cục bộ cho **star detection** (đang dùng: star_detection window 50, star_removal, star_xcheck median 31 — sao FWHM 2–3px nên an toàn), (b) lọc **mesh MAP** 3×3 (SExtractor-style, faint_detection.py:152), (c) cosmetic hot-pixel, (d) local noise/MAD map, (e) export preview med51 (display-only) |
| Mesh background SExtractor-mode | ✅ CHỌN → `faint_detection.mesh_background` | giữ >95% annulus trên gradient |
| PSF-matched significance z_mf | ✅ CHỌN → `psf_matched_significance` | gain 1.55× ≈ √π so pixel đơn |
| FDR Benjamini–Hochberg + m_eff | ✅ CHỌN → `fdr_threshold` | FPR 0–0.22% (q=0.05); sửa p không null-uniform |
| Gaia forced photometry | ✅ CHỌN → wire `--gaia` (producer `query_gaia_field`) | kênh phục hồi sao bị AI-suppress, không phạt trials |
| Cross-frame consistency ≥2 frames + temporal gates | ✅ GIỮ (đã có) | kẻ giết false-positive mạnh nhất ở 1–3σ |
| Wavelet significance (wavdetect) | ⏳ MỞ RỘNG SAU | trùng vai với PSF-matched; thêm chi phí |
| Weighted mean inverse-variance | ✅ CHỌN → `--combine opt_wmean` | tối ưu với tín hiệu hằng (rìa Helix) |
| Winsorized rejection κ≥4σ (không xóa) | ✅ CHỌN (trong opt_wmean) | không ăn rìa; chặn spike |
| FPN decorrelation qua dithering | ✅ GIỮ (virtual dither) | đã có, đo được |
| Wavelet à trous post-stack | ✅ CHỌN → `--denoise-mode wavelet` (kill_scales=2) | band lớn ≥0.92; fine 3σ |
| Anscombe transform (Poisson) | ⏳ MỞ RỘNG SAU | data Seestar pedestal cao ≈ Gaussian; chưa cần |
| DeepCR (cosmic-ray rejection) | ⚠️ CÓ ĐIỀU KIỆN → mở rộng sau | diệt CR PER-FRAME trước stack (bước 1/6) — khác hẳn mục đích master denoise; chưa tích hợp vì data hiện ít CR (đo lường khi cần); thêm `--cosmic-ray-mode deepcr` opt-in với injection-recovery |
| N2V/DIP (master denoise) | ❌ LOẠI (cho mục đích này) | OOD ăn tín hiệu mờ (research cảnh báo); không có bằng chứng lợi ích trên data này; chỉ cân nhắc lại nếu injection-recovery sau này chứng minh cần |
| Injection–recovery ring + band-wise + SNR per stage | ✅ CHỌN → `scripts/inject_recover_ring.py` | cổng đo khách quan |

## 1. Kế hoạch test chi tiết

| # | Bước | Phương pháp mới được chọn | Test cụ thể & ngưỡng | Trạng thái |
|---|---|---|---|---|
| 0 | Khám phá input | `fits_io` + `detect_cfa_pattern` | shape/dtype đồng nhất; 100% GRBG; NaN/corrupt=0; pedestal ~1197; noise ~62 | ✅ DONE |
| 1 | Validate frame | guards | 30/30 sạch → giữ 30 | ✅ DONE |
| 2 | Normalize addscale | IKSS global 1/4 | per-frame location/scale; không degenerate; median sau normalize ≈ nhau | ⏳ TIẾP THEO |
| 3 | Registration translation | phase correlation — **[MỚI]** no-clip highpass (fix root cause: clip cũ trả (0,0) cho drift 60px → smear 41px) + **[MỚI]** cubic warp (INTER_CUBIC/order=3, thay bilinear) | offset mỗi frame đúng (verify FWHM ≤4px master); GPU parity ≤0.12px | ✅ DONE (fix) — chờ validate |
| 4 | Virtual dither | FPN decorrelation (giữ) | so stack có/không dither: noise giảm ≥1.5× | ⏳ |
| 5 | CFA split/debayer | `cfa` | R/G/B planes; CPU/GPU đối xứng; không seam | ⏳ |
| 6 | Cosmetic | median hot-pixel | số pixel vá; không chạm sao | ⏳ |
| 7 | Combine | **[MỚI]** `--combine opt_wmean` với **[MỚI]** noise model calibrate (gain 19.42 ADU/e-, bias 1018.3 — từ photon transfer 30 frames) vs baseline `mean` | cân bằng kênh; **[MỚI]** `inject_recover_ring.py` 8/16/32 ADU ≥0.90 sau combine; noise-scaling β (cảnh báo nếu β<0.5) | ⏳ |
| 7b | Denoise post-stack | **[MỚI]** `--denoise-mode wavelet` | band-wise recovery ≥0.80; ring SNR tăng; không ăn rìa | ⏳ |
| 8 | Star recovery | **[MỚI]** `detect_mode=psf_fdr` + **[MỚI]** Gail `--gaia` + temporal gates (giữ) | FPR ≤0.22% trên noise; phantom 60k vắng; top-50 ≥ v19; Gaia recovery thêm 1–2σ | ⏳ |
| 9 | Render | **[MỚI]** `--stretch mtf` (mặc định — chuẩn Siril, black=median−2.8σ, sky→0.25) + **[MỚI]** sRGB encoding + `--color-asinh` + `--subtract-bg` | ảnh full+crop: sao rõ + Helix hiện + nền đen; so FINAL_v19/v20 | ⏳ |

## 2. Ghi chú hiển thị (bước 0+1)

- Preview frame thô dùng **v6 SP+HP** (polynomial background, black=median−1·MAD, white=max robust
  p99.99, không clip đỉnh; star flux giữ 2.97× vs asinh a=300).
- CẤM background model dùng sliding median kernel 31 (ăn sạch ring Helix — đã đo).
  Kernel ≥256 chỉ dùng cho "display aid", không dùng làm dữ liệu.
