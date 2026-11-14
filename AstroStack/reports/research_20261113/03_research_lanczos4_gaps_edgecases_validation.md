# 03 — Phân tích thiếu sót, tình huống biên và kế hoạch kiểm chứng cho nền tảng thay thế Lanczos-4

Ngày: 2026-11-13 · Trạng thái: RESEARCH (bổ sung cho `02_...`) · Mục đích: xem lại báo cáo gốc
(`Hệ Thống Lý Thuyết Toán Học ...`) tìm thiếu sót, liệt kê tình huống có thể xảy ra trong quá
trình phát triển, và đề xuất kiểm chứng trước khi code.

## 0. Tóm tắt các thiếu sót chính của báo cáo gốc

Báo cáo gốc (235 dòng) rất đầy đủ về **lý thuyết toán học** và **kết quả định lượng trên bài
toán tổng quát**, nhưng **thiếu các khía cạnh kỹ thuật-vận hành** cần thiết để đưa vào một phần
mềm stacking thực tế như AstroStack:

1. **Không xử lý ràng buộc out-of-core / tiling** — AstroStack xử lý theo tile để tiết kiệm RAM.
   TV/STV cần FFT toàn ảnh; WENO cần halo; SKR cần cửa sổ — tất cả đều có vấn đề biên tile.
2. **Không xử lý CFA/Bayer** — AstroStack xử lý mosaic GRBG. Báo cáo chỉ nhắc "CFA drizzle"
   của Seti Astro mà không chi tiết hóa WENO/SKR/TV trên dữ liệu Bayer.
3. **Không bàn về determinism / checkpoint / resume** — AstroStack yêu cầu bit-deterministic
   resume. FFT (cuFFT), SVD, solver lặp có thể không deterministic trên GPU.
4. **Không có kế hoạch kiểm chứng (validation harness)** — không nói cách đo FWHM, flux, ringing
   trong test tự động.
5. **Không bàn về noise-adaptive parameter selection** — `λ` (TV), `h` (SKR), `ε` (WENO) phụ
   thuộc mức nhiễu cục bộ; AstroStack có per-master sigma map nhưng chưa có plumbing.
6. **Thiếu các kỹ thuật hiện đại khác** — Kaiser-Bessel windowed sinc, NUFFT/gridding, deep SR
   (EDSR/RCAN/SwinIR), implicit neural representations, edge-directed interpolation,
   multi-frame Bayesian SR, anti-aliasing filters cho reduction.
7. **Không bàn về tương tác với đăng ký (registration)** — sai số transform lan truyền vào tái
   cấu trúc; không có feedback quality gate.
8. **Không có đánh giá rủi ro license/dependency** — PSFEx, IPOL code, PyTorch cho WENO-DS.
9. **Các con số định lượng (54.4 dB, 20.12×, 1000×) là trên bài toán tổng quát** — cần tái
   tái hiện trên dữ liệu thiên văn thực trước khi tin.

## 1. Ràng buộc out-of-core / tiling (quan trọng nhất cho AstroStack)

### 1.1 WENO (Giai đoạn 1)

- Stencil tổng thể 5 điểm → cần **halo 2 px** mỗi tile.
- Across tile boundaries: xử lý bằng **overlap tiles** (halo) + chỉ ghi phần trung tâm; hoặc
  compute halo từ tile láng giềng (đọc thêm 2 px).
- Border của ảnh: dùng `BORDER_CONSTANT` per-tap (đã có trong `warp_kernels.py`) → out-of-range
  tap đọc 0, không đóng góp numerator/denominator; centre-oob → NaN qua valid mask.
- **Rủi ro:** nếu tile quá nhỏ (ví dụ 64×64) overhead halo lớn; cần tile size tối thiểu
  `≥ 128` mỗi chiều. AstroStack `--tile-mb` có thể cho tile nhỏ → cần enforce min tile size
  cho WENO path hoặc fallback Keys cubic.

### 1.2 SKR (Giai đoạn 2)

- Cửa sổ phân tích `w_i` (thường `M` mẫu trong bán kính `h`) → cần halo `≈ 2h` px (h có thể
  5–15 px) → halo lớn, tốn bộ nhớ.
- SVD per-pixel → chi phí cao; cần batching theo tile + GPU. Khả thi với CuPy nhưng cần
  profile.
- **Edge case:** tại biên ảnh, cửa sổ bị cắt → SVD trên ma trận gradient nhỏ → có thể suy biến
  hạng. Cần regularization `λ'=1.0, λ''=0.01` (đã có trong báo cáo) và fallback về KR cổ điển
  (`N=2`) khi SVD không hội tụ.

### 1.3 TV / STV (Giai đoạn 3) — vấn đề lớn nhất

- TV rời rạc (`TV_d`) có thể tile với overlap + feathering, nhưng mất tính toàn cục.
- **STV cần FFT toàn ảnh** (lưới phóng đại `n×`) → không thể tile naively. Với ảnh 4K RGB:
  - `n=2`: lưới `8K×8K×3` float32 ≈ 768 MB FFT buffer → vượt `--tile-mb` 2048? Actually
    768 MB < 2048 MB, OK nhưng cần thêm working space.
  - `n=10`: lưới `40K×40K` → không khả thi trên RAM thông thường → **STV chỉ dùng được với
    `n` nhỏ (2–4)** trên ảnh lớn, hoặc phải crop ROI.
- **Giải pháp:** xử lý STV trên ảnh sau stack (không phải từng khung) và chỉ khi người dùng
  chọn; cung cấp `--stv-n` với default `n=2`; cảnh báo nếu ước tính bộ nhớ vượt budget.
- **Alternative:** dùng TV rời rạc với Split Bregman (có thể tile với overlap) thay vì STV
  khi bộ nhớ không đủ; hoặc dùng **local TV** (patch-based).

### 1.4 Drizzle (đã có) — padding

- Drizzle scatter: mỗi giọt có thể rơi sang nhiều pixel đầu ra → cần buffer output tile mở rộng
  (halo) để không mất đóng góp từ giọt ở biên tile đầu vào.
- Đã xử lý trong `drizzle_core*.py`? Cần verify halo handling trong code hiện tại (kiểm tra).

## 2. CFA / Bayer mosaic

### 2.1 Thứ tự xử lý

AstroStack pipeline hiện tại (README): calibration → (debayer mosaic → RGB) → warp → stack. Tức
warp operates on **RGB float32** sau debayer. Điều này có nghĩa:
- WENO/SKR/TV áp dụng trên **RGB channels** → cần xử lý liên kênh (VTV) để giữ cạnh màu đồng
  bộ.
- Nếu warp trước debayer (trên mosaic), interpolation across Bayer pattern phá vỡ màu → không
  nên.

### 2.2 CFA drizzle (đã có `drizzle_rgb.py`)

- Drizzle trên mosaic counts → RGB counts → debayer. Đây là đường đi tốt nhất cho undersampled
  Bayer data (Seti Astro CFA drizzle).
- WENO warp trên RGB (sau debayer) là OK vì RGB đã là ảnh liên tục.

### 2.3 VTV (Vector Total Variation) cho RGB

- TV rời rạc per-channel có thể gây **color bleeding** (ranh giới màu không đồng bộ). VTV:
  ```
  VTV(u) = ∫ (Σ_i ‖∇u_i‖²)^{1/2} dx
  ```
  đồng bộ ranh giới qua các kênh. Cần implement VTV cho Giai đoạn 3 nếu xử lý RGB.

## 3. Determinism, checkpoint, resume

### 3.1 Non-determinism sources

- **cuFFT** (CuPy): có thể non-deterministic across runs trên cùng GPU do floating-point
  reduction order. AstroStack yêu cầu bit-deterministic resume (F34 contract). → Cần dùng CPU
  FFT reference cho golden tests, hoặc force deterministic cuFFT (`CUFFT_FORCE_DETERMINISTIC`?
  không có flag trực tiếp; cần test).
- **SVD** (cuSOLVER): có thể non-deterministic. → SKR golden tests nên chạy trên CPU (numpy/
  scipy.linalg.svd) và so sánh GPU với tolerance.
- **Iterative solvers** (Split Bregman, Chambolle–Pock): hội tụ phụ thuộc thứ tự reduction →
  cần fixed iteration count (không early-stop theo tolerance nếu muốn bit-exact) hoặc tolerance
  với margin.
- **CNN inference** (WENO-DS): CuDNN có thể non-deterministic. → Set `torch.backends.cudnn.
  deterministic = True` (nếu dùng PyTorch) hoặc dùng ONNX Runtime với fixed seed.

### 3.2 Checkpointing iterative methods

- ISKR: cần lưu gradient estimate + `C_i` + iteration count.
- Split Bregman: cần lưu `u, d, b, k`.
- Chambolle–Pock: cần lưu `u, p, ū, k`.
- **Chi phí:** với ảnh 4K RGB, mỗi buffer ~48 MB; 3 buffers ≈ 144 MB — chấp nhận được.
- **Resume:** nếu checkpoint chỉ lưu boundary sau pass 2 (theo research card 01), thì re-run
  pass 2 khi resume — đơn giản hơn, +1 sweep chỉ khi resume. Đề xuất theo card 01.

### 3.3 Fallback khi GPU fail

- Theo card 01 §10: GPU fail giữa pass → `StackError` loud (không silent-CPU), resume từ
  checkpoint. Áp dụng tương tự cho WENO/SKR/TV paths.

## 4. Noise-adaptive parameter selection

### 4.1 Tham số phụ thuộc nhiễu

| Phương pháp | Tham số | Phụ thuộc |
|---|---|---|
| SKR | `h` (bandwidth), `μ_i` (density) | SNR cục bộ; `h` thường chọn qua cross-validation |
| TV/Split Bregman | `λ(x)` | SNR: `λ = λ₀·(1 + I/σ_bg)` (đã có trong báo cáo §7.2) |
| STV/Chambolle–Pock | `λ`, `τ`, `σ` | `τσ‖∇_n‖² ≤ 1` (điều kiện hội tụ); `λ` theo SNR |
| WENO | `ε` (10⁻¹³ JS, 10⁻⁴⁰ KFVM) | Thường cố định; `ε` quá nhỏ → chia cho 0 khi β_m=0 |
| Drizzle | `p`, `s` | Số khung chồng lấn |

### 4.2 Plumbing trong AstroStack

- `quality.py` / `calibration.py` đã ước lượng background/noise. Cần expose `sigma_map`
  (per-pixel hoặc per-tile) cho các module tái cấu trúc.
- `master_norm/master_inv` (theo section13.md) phải nhất quán train/battery/production.
- SKR `h` nên được tune trên dữ liệu thực (Eagle, M33) và lưu vào config/telemetry.

## 5. Các kỹ thuật hiện đại khác chưa có trong báo cáo gốc

### 5.1 Kaiser-Bessel / Lanczos variants với apodization

- **Kaiser-Bessel windowed sinc**: nhân sinc với cửa sổ Kaiser, điều chỉnh `β` để cân bằng
  main-lobe width vs side-lobe level. Dùng rộng rãi trong MRI (gridding) và radio astronomy.
  Có thể là **middle ground** giữa Lanczos (sắc nét nhưng ringing) và B-spline (mịn nhưng mờ).
  Tham khảo: Jackson et al. 1991 (IEEE TMI), Beatty et al. 2005.
- **Hamming-windowed sinc**: đơn giản hơn Kaiser, giảm ringing đáng kể với chi phí thấp.
- **Lanczos với clamping thông minh** (PixInsight): clamping chỉ tại pixel có undershoot vượt
  ngưỡng, giữ partition of unity. Báo cáo gốc chỉ nói "clamping gây gãy đạo hàm" nhưng không
  đề cập các biến thể clamping tinh vi.

### 5.2 NUFFT / gridding

- **Non-Uniform Fast Fourier Transform**: thay vì Drizzle (scatter), có thể gridding dữ liệu
  dither lên lưới Fourier rồi IFFT. Dùng rộng rãi trong radio astronomy (CASA, WSClean).
- Ưu: xử lý arbitrary dither positions, bảo toàn tần số. Nhược: cần density compensation,
  grid correction. Phức tạp hơn Drizzle.
- **Relevance:** AstroStack hiện dùng Drizzle. NUFFT là alternative khi dither positions không
  đều hoặc cần bảo toàn tần số tốt hơn. Có thể xem xét cho v2.

### 5.3 Deep learning super-resolution

- Báo cáo gốc đề cập Wu & Xu 2022 (EDVR + PSF-aware training) nhưng không đề cập:
  - **EDSR/RCAN/SwinIR**: transformer-based SR, state-of-the-art trên ảnh tự nhiên; cần
    adapt cho astronomy (PSF-aware loss).
  - **Diffusion models**: sinh chi tiết từ noise; rủi ro hallucination cao trên dữ liệu khoa
    học → cần constraint mạnh (physics-informed).
  - **Astro-specific:** DeepAstro (super-resolution for galaxy images), AstroSR.
- **Rủi ro:** hallucination chi tiết giả → vi phạm nguyên tắc "AI không tạo pixel" của
  AstroStack (README: "No AI model creates or edits image pixels"). → Deep SR chỉ nên dùng
  làm **post-processing display** hoặc **denoise**, không phải scientific measurement.

### 5.4 Implicit neural representations (INR)

- **SIREN / INR**: biểu diễn ảnh liên tục qua MLP, có thể sample ở arbitrary resolution.
  Ưu: continuous, differentiable. Nhược: chậm, khó scale, rủi ro overfitting.
- **Relevance:** thấp cho AstroStack hiện tại; có thể xem xét cho PSF modeling (PSFEx-style).

### 5.5 Edge-directed interpolation

- **NEDI, DCCI, ICBI**: bảo toàn cạnh bằng cách ước lượng hướng cạnh cục bộ. Tương tự SKR
  nhưng đơn giản hơn (không SVD). Có thể là fallback rẻ cho SKR.

### 5.6 Multi-frame Bayesian SR

- **Farsiu et al. 2004** ("Fast and Robust Multiframe Super Resolution"): tối ưu hóa MAP với
  prior Huber/TV, giải bằng gradient descent. Đây là tiền thân của SKR/TV trong báo cáo.
  Có thể tham khảo cho kiến trúc tối ưu hóa tổng quát.

### 5.7 Anti-aliasing filters cho reduction (downsampling)

- Báo cáo tập trung vào **enlargement** (upsampling/warp). Nhưng stacking cũng cần
  **reduction** (binning, downsampling). PixInsight: fixed-neighborhood (Lanczos) chỉ dùng cho
  enlargement; cho reduction nên dùng cubic filter (Mitchell-Netravali, Catmull-Rom) để tránh
  aliasing. → Cần xử lý riêng path reduction trong AstroStack.

## 6. Validation & testing methodology

### 6.1 Synthetic test images

Tạo bộ test chuẩn (golden) với:
- **Sao đơn (point source):** Gaussian PSF `σ=1.0` trên nền phẳng, các mức SNR (10, 20, 40 dB),
  các mức undersampling (1.5, 2.0, 2.5, 3.0 px/FWHM), các pha sub-pixel (0, 0.25, 0.5).
- **Sao đôi:** hai sao cách nhau 2–4 FWHM, tỷ lệ sáng 1:10.
- **Cạnh sắc (step edge):** để đo ringing (overshoot/undershoot).
- **Tinh vân mỏng (thin filament):** để đo bảo toàn chi tiết yếu.
- **Mất mẫu ngẫu nhiên:** xóa 25%, 50%, 75%, 85% pixel.

### 6.2 Metrics

| Metric | Công thức / cách đo | Ngưỡng (từ báo cáo) |
|---|---|---|
| PSNR | `10 log10(MAX²/MSE)` | SKR ≥ 30.15 dB (mất 75%); ISKR 31.74 dB (sao đôi) |
| Bias | `mean(ŷ − y_true)` | ISKR 0.00065 |
| Variance | `var(ŷ − y_true)` | ISKR 7.43 (vs Drizzle 17.99) |
| Flux conservation | `Σ pixels star / Σ pixels star (input)` | ≥ 0.99 (không clamping) |
| FWHM preservation | Đo FWHM trên PSF đầu ra vs đầu vào | ΔFWHM ≤ 0.05 px |
| Ringing metric | `max overshoot − min undershoot` quanh cạnh sắc | ≤ 0.5% peak |
| SSIM | Structural similarity | ≥ 0.95 |

### 6.3 Property-based tests

- **Partition of unity:** vùng constant → output = input (sai số < 1e-6).
- **Identity cho integer shift:** dịch ảnh nguyên pixel → output = input (bit-exact).
- **Symmetry:** warp theo `(dx,dy)` rồi warp ngược `(-dx,-dy)` → gần identity.
- **Flux conservation:** tổng pixel của ảnh constant không đổi sau warp.
- **Bit-determinism:** chạy 2 lần cùng input → output bit-identical (CPU); GPU trong tolerance.

### 6.4 Cross-backend parity

- CPU (numpy/scipy) reference vs GPU (CuPy) → tolerance 1e-5 (fp32) hoặc 1e-6 (fp64).
- Golden tests từ báo cáo (PSNR values) phải tái hiện được trên CPU reference.

### 6.5 Resume determinism

- Chạy stack, kill giữa chừng, resume → output bit-identical với chạy liên tục.

## 7. Rủi ro & giảm thiểu

| Rủi ro | Mức | Giảm thiểu |
|---|---|---|
| SKR SVD suy biến hạng tại biên/noise cao | Cao | Regularization λ',λ''; fallback KR cổ điển |
| STV FFT memory vượt budget trên ảnh lớn | Cao | Default n=2; cảnh báo; fallback TV rời rạc |
| WENO-DS CNN training không hội tụ / overfit | Trung bình | Bắt đầu với WENO-Z (no training) |
| cuFFT/cuSOLVER non-determinism phá resume | Cao | CPU reference golden; test bit-determinism; tolerance cho GPU |
| VTV color bleeding nếu xử lý per-channel | Trung bình | Implement VTV cho RGB path |
| Halo handling sai → seam artifacts tại tile boundary | Cao | Overlap tiles + golden test identity |
| Registration error lan truyền → FWHM phình | Cao | Quality gate sau warp (PSFEx-style); fallback Keys cubic |
| License (PSFEx) không cho phép port | Trung bình | Shell-out như ASTAP; kiểm tra license trước |
| PyTorch dependency nặng cho WENO-DS | Trung bình | ONNX Runtime hoặc delay WENO-DS |

## 8. Thứ tự ưu tiên đề xuất (cập nhật)

Dựa trên effort/risk và giá trị khoa học:

1. **WENO-Z** cho Giai đoạn 1 (effort: trung bình, risk: thấp, value: cao) — thay Keys cubic,
   giữ contract cũ làm fallback.
2. **Drizzle tuning** (p_opt tự động + export R) — effort: thấp, risk: thấp.
3. **SuShi** cho hậu xử lý (effort: thấp, risk: thấp) — module độc lập, dễ test.
4. **PSFEx-style QA** (effort: trung bình) — nâng quality.py.
5. **SKR/ISKR** (effort: cao, risk: cao) — cần golden tests + GPU kernel.
6. **STV/HSTV** (effort: cao, risk: cao) — cần FFT memory planning.
7. **WENO-DS** (effort: cao, phụ thuộc training data) — sau WENO-Z.
8. **Kaiser-Bessel / edge-directed** (effort: thấp) — fallback cheap.
9. **Deep SR / INR** (effort: rất cao, risk: hallucination) — chỉ display/denoise, không scientific.

## 9. Liên kết

- `02_research_lanczos4_replacement_modern_platforms.md` (báo cáo tổng hợp chính).
- `docs/20_RESEARCH_OPEN_SOURCE_STACKERS.md` (Siril Lanczos4 warp option).
- `src/astrostack/gpu/warp_kernels.py` (WARP_CONTRACT).
- `reports/research_20261109/PLAN_ALCYONE_FIRST.md` (lộ trình training).
- Báo cáo gốc đính kèm (nguồn toán học).

## 10. Kết luận

Báo cáo gốc là **nền tảng lý thuyết xuất sắc** nhưng cần **bổ sung các khía cạnh kỹ thuật-vận
hành** (tiling, CFA, determinism, checkpoint, noise-adaptive, validation) trước khi code. Tài
liệu này liệt kê các thiếu sót, tình huống biên, và kế hoạch kiểm chứng. Đề xuất bắt đầu với
**WENO-Z** (thấp risk, cao value) và **SuShi** (độc lập, dễ test), sau đó mới đến SKR/STV.

Những con số định lượng trong báo cáo gốc (PSNR, speedup) cần được **tái hiện trên dữ liệu
thiên văn thực của AstroStack** (Eagle, M33) trước khi dùng làm gate chất lượng.
