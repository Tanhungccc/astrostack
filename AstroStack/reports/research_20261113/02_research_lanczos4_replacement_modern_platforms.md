# 02 — Nghiên cứu chi tiết: Nền tảng toán học hiện đại thay thế Lanczos-4 trong tái cấu trúc ảnh thiên văn

Ngày: 2026-11-13 · Trạng thái: RESEARCH (chưa code) · Nguồn gốc: báo cáo đính kèm
`Hệ Thống Lý Thuyết Toán Học Hiện Đại Và Kiến Trúc Thuật Toán Tối Ưu Thay Thế Lanczos-4 ...`
· Phối hợp với: `docs/20_RESEARCH_OPEN_SOURCE_STACKERS.md` (Siril Lanczos4 warp option),
`src/astrostack/gpu/warp_kernels.py` (WARP_CONTRACT hiện tại = Keys cubic a=-0.75).

## 0. Mục đích & phạm vi

Tài liệu này tổng hợp, kiểm chứng và chuyển hóa báo cáo nghiên cứu đính kèm thành **hướng dẫn hành động**
cho AstroStack. Mục tiêu: vượt qua cơ chế nội suy Lanczos-4 hiện đang được coi là chuẩn mực trong các
stacker (Siril) nhưng bộc lộ khuyết điểm toán học nội tại trên dữ liệu bầu trời sâu bị lấy mẫu thiếu
(undersampled), nguồn sáng dạng điểm có độ tương phản cực đại.

Phạm vi bao gồm 4 trụ cột toán học + các kỹ thuật bổ trợ:

1. **Drizzle** (Fruchter & Hook) — tái cấu trúc tuyến tính diện tích.
2. **Steering Kernel Regression / ISKR / Super-Drizzle** (Takeda, Farsiu, Milanfar) — hồi quy nhân
   tự điều chỉnh địa phương.
3. **Total Variation / Split Bregman / Shannon-TV** (ROF, Getreuer, Abergel & Moisan) — tối ưu hóa
   biến thiên toàn cục.
4. **WENO / WENO-Z / WENO-DS / KFVM-WENO / WENO-TT** (Jiang & Shu, Borges, Kossaczká, May & Lee,
   Danis) — sơ đồ phi dao động trọng số.
5. Bổ trợ: **SuShi / RPG** (Kellner, Lee), **PSFEx** (Bertin), **mô hình PSF biến thiên** và
   **học sâu đa khung nhận biết PSF** (Wu & Xu).

## 1. Tại sao Lanczos-4 thất bại trên dữ liệu thiên văn (tóm tắt)

Theo mô hình hình thành ảnh (Lauer, Fruchter & Hook 2002):

```
I = O ⊗ (P ⊗ Π) · Ш + N
```

PSF hiệu dụng `P ⊗ Π`; ngưỡng Nyquist yêu cầu `2–2.5` pixel/FWHM. WFPC2/HST thường chỉ `1.5–3.0`
pixel/FWHM → undersampled → aliasing. Nhân Lanczos-4:

```
L_a(x) = sinc(x)·sinc(x/a),  a=4,  cửa sổ 8×8
```

Ba khuyết điểm cốt lõi:

1. **Gibbs ringing** — thùy phụ âm → vành tối nhân tạo quanh sao sáng, phá tinh vân/rãnh bụi.
2. **Mất trắc quang + đứt gãy phi tuyến do clamping** — nhân không xác định dương; kẹp ngưỡng
   ép giá trị âm về 0 phá đạo hàm và integrated flux.
3. **Biến dạng PSF / phình FWHM** khi lệch pha sub-pixel — phân phối năng lượng bất đối xứng.

Bằng chứng thực tiễn: Cloudy Nights — Lanczos-3/4/5 trên Hα undersampled (`1.42''/px`,
`4.44''/px`, `8.88''/px`) đều ringing dữ dội kể cả clamping=0; chuyển Bicubic B-Spline thì mờ
FWHM. Seti Astro Suite Pro v1.24.2 phải tích hợp **Anti-ringing warp** + **CFA drizzle** +
**ImageMM** stacking để né vấn đề.

**Kết luận cho AstroStack:** không nên thêm Lanczos-4 như một "option warp" đơn thuần (đã có
`Siril Lanczos4 warp option` trong danh sách vay). Cần kiến trúc đa tầng thay thế.

## 2. Trụ cột 1 — Drizzle (Variable-Pixel Linear Reconstruction)

**Nguồn:** Fruchter & Hook, SPIE 1997; PASP 2002. Đã có code trong AstroStack:
`src/astrostack/stacking/drizzle*.py`, `drizzle_v2_stack.py`, `drizzle_core*.py`.

Cơ chế: mỗi pixel đầu vào là ô vuông diện tích hữu hạn, thu nhỏ theo `pixfrac p ∈ (0,1]` thành
"giọt" trước khi ánh xạ qua biến đổi hình học lên lưới đầu ra scale `s`.

Cập nhật tích lũy:

```
W' = a·w + W
I' = (d·a·w·s² + I·W) / W'
```

Tổng cuối:

```
W = Σ a·w,   I = Σ d·a·w·s² / W
```

**Tính chất quan trọng (vượt Lanczos-4):**

- `a ≥ 0, w ≥ 0` → **không có trọng số âm** → triệt tiêu 100% ringing, không cần clamping.
- Thu nhỏ `p` (ví dụ `s=0.5, p=0.6` HDF-N; `p=0.75` JWST/PHANGS) bảo toàn FWHM và khôi phục
  tần số cao bị mất do undersampling **không đánh đổi SNR** như Richardson-Lucy/MEM.
- Diện tích giọt biến đổi theo Jacobian của biến dạng → khử sai số trắc quang do méo trường nhìn
  (thí nghiệm WF 19×19 PSF: sau drizzle `scale=0.5, pixfrac=0.6`, độ lệch chuẩn biến thiên độ
  sáng chỉ `0.004 mag`, astrometry RMS `~0.018 px`).

**Tương quan nhiễu R** (Fruchter & Hook 2002), `r = p/s`:

```
R = r/(1 − 1/(3r))   nếu r ≥ 1
R = 1/(1 − r/3)       nếu r ≤ 1
```

Với `p=0.6, s=0.5 (r=1.2)`: `R = 1.662` → SExtractor/DAOPHOT phải hiệu chỉnh phương sai theo
`R²`.

**Chu trình Blot 7 bước** để khử cosmic ray trên khung đơn không trùng tọa độ.

**Giới hạn nội tại:**

- Drizzle là **bộ lọc tuyến tính thích ứng không gian** — trọng số chỉ phụ thuộc hình học, **mù
  cường độ** (Takeda, Farsiu, Milanfar 2006). Không tự khử CR/dead pixel nếu thiếu quy trình Blot.
- Khi mỗi phơi sáng mang PSF khác nhau (focus breathing HST) hoặc đáp ứng phổ thay đổi theo pixel
  (LVF trên SPHEREx), cộng tuyến tính trộn lẫn PSF bất đồng nhất.

**Ánh xạ AstroStack:** đã có `drizzle.py`/`drizzle_v2_stack.py`. Cần bổ sung:
- Tự động điều tiết `p_opt = max(0.35, 1/√N_frames)` theo số khung chồng lấn (đề xuất kiến trúc
  §7.2 báo cáo).
- Xuất bản đồ trọng số + hệ số `R` cho trắc quang.
- Giữ chu trình Blot (hiện chưa có) hoặc chuyển sang `L₁` Kernel Regression khi thiếu mặt nạ.

## 3. Trụ cột 2 — Steering Kernel Regression (SKR / ISKR / Super-Drizzle)

**Nguồn:** Takeda, Farsiu, Milanfar — AMOS 2006, IEEE TIP 2007, US20070047838A1. Đã có trong
AstroStack? **Chưa** (chỉ sigma-clip/winsorized). Đây là candidate lớn nhất.

Mô hình hồi quy nhân: `y_i = z(x_i) + ε_i`, khai triển Taylor bậc `N=2`:

```
z(x_i) ≈ β₀ + β₁ᵀ(x_i−x) + β₂ᵀ vech{(x_i−x)(x_i−x)ᵀ}
```

Nghiệm `β̂₀` có dạng lọc tuyến tính. Trên lưới đều, mô-men bậc lẻ triệt tiêu → `N=2q` và
`N=2q−1` tương đương; trên dữ liệu đa khung bất quy tắc, `N=2` vượt trội rõ rệt. Chuẩn `L₁`
(`m=1`) qua lặp dấu đạo hàm → **Robust Kernel Regression** tự khử CR không cần mặt nạ.

**SKR** thay ma trận làm mịn `H_i = h μ_i I` bằng ma trận định hướng phụ thuộc dữ liệu
`H_i^steer = h μ_i C_i^{-1/2}` với nhân Gaussian dương:

```
K = √det(C_i)/(2π h² μ_i²) · exp(−(x_i−x)ᵀ C_i (x_i−x)/(2 h² μ_i²))
```

Ma trận hướng `C_i = γ_i U_{θ_i} Λ_i U_{θ_i}ᵀ`, với SVD rút gọn trên ma trận gradient cục bộ
`G_i = U_i S_i V_iᵀ` (`s₁, s₂`):

```
θ_i = arctan(v₁/v₂)
σ_i = (s₁ + λ')/(s₂ + λ')     (λ'=1.0)
γ_i = ((s₁ s₂ + λ'')/M)^{1/2} (λ''=0.01)
Λ_i = diag(σ_i, σ_i^{-1})
```

Ý nghĩa vật lý:

- Nền trời phẳng (`s₁≈s₂≈0`): `γ_i` nhỏ → nhân tròn mở rộng → triệt nhiễu.
- Dải sáng tinh vân/rãnh bụi (`s₁≫s₂`): nhân kéo dài thành elip bám dọc biên → không cắt ngang.
- Lõi sao (`gradient cao`): `γ_i` lớn → nhân co nhỏ → khớp PSF cục bộ, **không ringing** vì
  `K ≥ 0`.

**ISKR:** ước lượng gradient ban đầu bằng KR cổ điển `N=2`; tính `C_i` qua SVD; áp SKR lên dữ
liệu gốc; lặp (tối đa ~10 vòng) cho tới khi bias bắt đầu gây mờ.

**Kết quả định lượng (báo cáo §3.3):**

- Sao đôi mô phỏng (PSF Gaussian `σ=1.0`, SNR 20 dB, mất 80% mẫu): Drizzle `pixfrac=0.3` →
  PSNR 28.91 dB, Bias 0.298, Var 17.99; **ISKR** → **PSNR 31.74 dB, Bias 0.00065, Var 7.43**.
- Mất 75% pixel: Drizzle 21.46 dB, NW 24.83, Classic KR 28.48, **SKR 30.15 dB**.
- Lena mất 85% pixel: SKR RMSE 8.21 vs Delaunay-spline 9.15, Classic KR 9.69, Bilateral KR 9.72.
- Ảnh dư tuyệt đối của ISKR (`N=2, h=15.0`, 1 vòng) chỉ chứa nhiễu ngẫu nhiên, còn Drizzle
  (`pixfrac=0.99`) vẫn lộ cấu trúc sao → Drizzle đã gọt mất tín hiệu thật.
- `L₁` Classic KR (`N=2, m=1, h=0.8–1.0`) trên 2 khung HST NGC5195 và 5 khung Cotton Candy
  Nebula (2× super-res) **triệt tiêu CR ngay trong gộp ảnh, không cần mặt nạ đa bước**.

**Nhận xét toán học quan trọng:** các bộ lọc Spline truyền thống tương ứng với điều hòa Tikhonov
(`L₂`); bộ lọc thích ứng dữ liệu đơn giản nhất (`N=0` với nhân tách rời không gian–cường độ)
tương ứng với điều hòa TV qua PDE. → SKR là cầu nối giữa Drizzle (tuyến tính) và TV (biến thiên).

**Ánh xạ AstroStack:**
- Thay thế Keys cubic warp (`warp_kernels.py`, WARP_CONTRACT) bằng **Adaptive SKR** trong
  Giai đoạn 1 (warp khung đơn) — tương đồng với cơ chế Anti-ringing warp của Seti Astro.
- Thêm chế độ `L₁` Kernel Regression vào fused stacker (thay winsorized/kappa) cho trường hợp
  khuyết mẫu nặng / CR cao, không cần mặt nạ.
- Chi phí: SVD tại mỗi pixel, tối đa 10 vòng → cần GPU kernel + batching theo tile. Khả thi
  với CuPy/NVRTC hiện có.

**Rủi ro:** chưa có implementation tham chiếu Python/CUDA công khai đáng tin cậy → phải tự
implement. Milanfar/Super-Drizzle code (UCSC) không còn maintained. Cần viết golden tests
so sánh với kết quả trong báo cáo (PSNR 31.74 dB trên sao đôi).

## 4. Trụ cột 3 — Total Variation / Split Bregman / Shannon-TV

**Nguồn:** ROF (Rudin, Osher, Fatemi 1992); Guichard & Malgouyres 1998; Caselles, Chambolle,
Novaga; Goldstein & Osher 2009; Getreuer 2012 (IPOL); Abergel & Moisan 2017 (STV).

### 4.1 Tại sao `L₁` trên `BV(Ω)` triệt tiêu Gibbs mà giữ FWHM

Điều hòa cổ điển Tikhonov/`H¹` dùng `∫‖∇u‖²` (`L₂` của gradient) → trong Fourier triệt tiêu
mạnh tần số cao → tù đỉnh PSF, phình FWHM. TV chuyển không gian nghiệm sang **hàm có biến thiên
bị chặn `BV(Ω)`**, cho phép gián đoạn sắc nét. Bán chuẩn:

```
‖u‖_{TV} := ‖Du‖ := sup { ∫_Ω u div g : g ∈ C_c¹, ‖g‖_∞ ≤ 1 }
```

ROF:

```
min_{u∈BV} { ∫‖∇u‖ + λ/2 ∫_{Ω\D} ‖Au − f‖² }
```

Tính chất nền tảng (Caselles et al.): **tập điểm nhảy của nghiệm u_λ nằm trọn trong tập điểm
nhảy của dữ liệu f** → TV không tự sinh dao động sóng giả mới. Trong mô hình nội suy khả nghịch
miền tần số (Guichard & Malgouyres 1998), zero-padding (= nghiệm `H¹`, `α=2`) tất yếu tạo Gibbs;
cực tiểu hóa TV (`α=1`) bằng hạ gradient chiếu ngăn chặn hoàn toàn Gibbs ngay cả khi phóng đại
`8×`.

### 4.2 Split Bregman (Goldstein & Osher 2009; Getreuer 2012)

Tách bài toán có ràng buộc bằng biến phụ `d = ∇u` và nhân tử Bregman `b`, cho phép `λ(x)` biến
thiên theo vị trí (`λ=0` trên vùng khuyết `D`, `λ>0` trên vùng hợp lệ):

```
argmin_{d,u} Σ‖d_{i,j}‖ + 1/2 Σ λ_{i,j}(f_{i,j}−u_{i,j})²   s.t. d=∇u
```

Ba bước mỗi vòng lặp:

1. **d-subproblem** — vector shrinkage giải tích đóng:
   ```
   d^{k+1} = shrink(∇u^k + b^k, 1/γ)
   ```
2. **u-subproblem** — hệ Poisson sàng lọc với Laplacian 5 điểm:
   ```
   (λ_{i,j}/γ − Δ) u_{i,j} = λ_{i,j}/γ f_{i,j} − div(d^{k+1}−b^k)_{i,j}
   ```
   xấp xỉ bằng một lượt quét Gauss–Seidel mỗi vòng.
3. **b-update:** `b^{k+1} = b^k + ∇u^{k+1} − d^{k+1}`.

Tham số tham chiếu (IPOL): `γ=5`, `Tol = ‖f‖₂/10⁵`, tối đa 250 vòng. Mở rộng sang ảnh đa kênh
qua **VTV** (Vector TV) để đồng bộ ranh giới qua các kênh màu.

### 4.3 Đột phá Shannon Total Variation (STV_n) & Huber-STV

**Nguồn:** Abergel & Moisan 2017. Khuyết điểm của `TV_d` rời rạc (sai phân hữu hạn): mất tính
đẳng hướng, hiệu ứng bậc thang (staircasing), và **rất khó nội suy lại** — khi phóng đại ảnh
`TV_d` bằng Shannon/B-spline, blockiness + Gibbs bùng phát trở lại.

**STV** = tổng biến thiên liên tục của chính đa thức nội suy Shannon `U(x,y)` của ảnh rời rạc,
xấp xỉ bằng tổng Riemann trên lưới chia nhỏ hệ số `n ≥ 2`:

```
STV_∞(u) = ∫ ‖∇U‖ dx dy ≈ STV_n(u) = 1/n² Σ_{(k,l)∈Ω_n} ‖∇_n u(k,l)‖
```

`∇_n u(k,l) = ∇U(k/n, l/n)`; `div_n = −∇_n*` tính chính xác và nhanh bằng DFT với xử lý riêng
tần số Nyquist khi `M,N` chẵn qua trọng số `ε_M(α) ε_N(β)`.

**Sai số tương đối (Lena):** `STV_n` hội tụ nhanh hơn `TV_d`: `n=2` → `1.3×10⁻³` vs `4.2×10⁻²`;
`n=10` → `3.4×10⁻⁶` vs `2.8×10⁻³`.

Để triệt tiêu staircasing, thay `ℓ₂` của `‖∇_n u‖` bằng **hàm Huber `H_α`** → **HSTV_{α,n}**.

**Giải bằng Chambolle–Pock** (primal-dual), với Legendre–Fenchel dual:

```
STV_n(u) = max_{‖p‖_{∞,2}≤1} ⟨ 1/n² ∇_n u, p ⟩
```

Mỗi vòng lặp (thuật toán 2, `ν=1` cho STV_n, `ν=1+σ α λ/n²` cho HSTV):

```
p^{k+1} = π_{∞,2}( (p^k + σλ/n² ∇_n ū^k) / ν )
u^{k+1} = (u^k + τλ/n² div_n p^{k+1} + 2τ u₀) / (1 + 2τ)
ū^{k+1} = u^{k+1} + θ(u^{k+1} − u^k)
```

`π_{∞,2}(p)(x,y) = p(x,y)/max(1, ‖p(x,y)‖)`.

**Kết quả:** compressed sensing trên ảnh tham chiếu trơn hạn băng mô phỏng hệ quang học chịu nhiễu
xạ: **STV đạt PSNR 54.4 dB** vs **37.5 dB của TV_d**, giữ sắc nét không ringing khi phóng đại
`4×` (kể cả khử mờ chuyển động). **Image Shannonizer**: thay khoảng cách `L₂` không gian bằng
khoảng cách có trọng số miền tần số với bản đồ Gaussian giảm dần theo tần số:

```
γ(α,β) = exp( −2π² σ² ( α²/M² + β²/N² ) )
```

giữ tần số thấp đáng tin cậy, giao tần số cao dễ aliasing cho STV điều phối → biến ảnh undersampled
thành ảnh tương thích hoàn toàn với nội suy Shannon.

**Ánh xạ AstroStack:**
- Post-stack module (Giai đoạn 3) kết hợp **SuShi** + **STV/HSTV** giải bằng Split Bregman /
  Chambolle–Pock, với `λ(x,y) = λ₀·(1 + I(x,y)/σ_background)` để bảo toàn lõi sao sáng (λ lớn)
  trong khi quét ringing ở nền tối (λ nhỏ).
- Cần FFT/IFFT trên lưới phóng đại `n×` mỗi vòng → chi phí cao; chỉ chạy trên ảnh sau stack
  (không phải từng khung).
- **Chưa có code** trong AstroStack. Cần implement FFT-based divergence/gradient với xử lý Nyquist.

## 5. Trụ cột 4 — WENO và các kiến trúc nâng cao

**Nguồn:** Jiang & Shu 1996; Henrick, Aslam, Powers 2005; Borges et al. 2008; Fu, Hu, Adams 2016;
Kossaczká, Ehrhardt, Günther 2021; May & Lee 2024 (ApJ); Danis et al. 2024 (LANL).

WENO giải bài toán biên ngôi sao (biến thiên nhảy vọt gần gián đoạn) bằng chọn lọc stencil phi
tuyến. WENO5-JS dùng stencil tổng thể 5 điểm chia thành 3 substencil 3 điểm, đa thức bậc 3:

```
f̂⁰ = (2 f_{i-2} − 7 f_{i-1} + 11 f_i)/6
f̂¹ = (−f_{i-1} + 5 f_i + 2 f_{i+1})/6
f̂² = (2 f_i + 5 f_{i+1} − f_{i+2})/6
```

Trọng số lý tưởng: `d₀=1/10, d₁=6/10, d₂=3/10`. Chỉ số độ mịn:

```
β₀ = 13/12 (f_{i-2}−2f_{i-1}+f_i)² + 1/4 (f_{i-2}−4f_{i-1}+3f_i)²
β₁ = 13/12 (f_{i-1}−2f_i+f_{i+1})² + 1/4 (−f_{i-1}+f_{i+1})²
β₂ = 13/12 (f_i−2f_{i+1}+f_{i+2})² + 1/4 (3f_i−4f_{i+1}+f_{i+2})²
```

```
ω_m^{JS} = α_m^{JS} / Σ α_s^{JS},   α_m^{JS} = d_m / (ε + β_m)²
```

Khi substencil vắt qua cạnh sao, `β_m = O(1)` → `ω_m → 0` → triệt tiêu tuyệt đối overshoot/ringing.

**Vấn đề:** WENO-JS tụt xuống bậc 3 (thậm chí bậc 2 nếu `f''=0`) tại điểm cực trị `f'=0` —
chính là **đỉnh tâm PSF ngôi sao**. 

- **WENO-Z** (Borges 2008): thêm `τ₅ = |β₀ − β₂| = O(Δx⁵)`:
  ```
  α_m^Z = d_m [ 1 + (τ₅/(β_m+ε))² ]
  ```
  bảo toàn bậc 5 tại `f'=0`, giảm tiêu tán số.
- **TENO** (Fu 2016): cắt chọn stencil dứt khoát hơn, tối thiểu làm mờ cấu trúc tinh vi.
- **WENO-DS** (Kossaczká 2021): CNN 3 lớp ẩn (ELU + sigmoid) xuất nhân tử hiệu chỉnh
  `δ_{m,i} ∈ (0,1)` tác động theo phép nhân lên `β_m`:
  ```
  β_{m,i±1/2}^{DS} = β_{m,i±1/2} (δ_{m,i} + C),  C=0.1
  ```
  với quy tắc dịch chỉ số `δ_{0,i+1}=δ_{1,i}=δ_{2,i-1}`. Chứng minh giải tích:
  `ω_m^{DS} = d_m + O(Δx⁶)` → **bảo toàn nghiêm ngặt bậc 5 kể cả tại `f_x=0`**. Giảm sai số
  `L_∞` và `L₂` tới `2.34×` trên Buckley–Leverett, tới `20.12× (L_∞)` và `26.35× (L₂)` trên
  Burgers với tham số ngoài tập huấn luyện. Chạy CNN một lần ở bước RK đầu rồi tái sử dụng
  `δ` cho hai bước còn lại → giảm `2/3` chi phí suy luận.

- **KFVM-WENO** (May & Lee, ApJ 2024): tái cấu trúc **đa chiều thực thụ** trong RKHS (không
  tách chiều) với nhân Gaussian `K(x,y)=exp(−‖x−y‖²/(2ℓ²))`, `ℓ=5Δ`, đuôi đa thức bậc `p=3`
  hoặc `p=5`, stencil cầu `R=2` (13 ô, 5 substencil, bậc ≥4) hoặc `R=3` (bậc ≥6). Giải trước hệ
  khối `(N+D)×(N+D)` độc lập dữ liệu → mỗi tái cấu trúc rút gọn thành tích vô hướng `r·g`.
  **WENO-AO** với `γ_hi=γ_lo=0.8`. **KXRCF** chỉ kích hoạt WENO phi tuyến tại ô thực sự có
  gián đoạn — chiếm `5.56%` (<10%) tổng số ô ngay cả trong astrophysical jets Mach 800 → giảm
  thời gian GPU từ `690s` xuống `173s`. Bộ giới hạn bảo toàn tính dương co giãn tuyến tính quanh
  giá trị trung bình ô với `θ_ρ` (tránh mật độ/áp suất âm gần sốc cực mạnh mà không cắt cứng).
  → Rất phù hợp cho **mô phỏng/warping đa chiều lớn** trên GPU.

- **WENO-TT** (Danis et al., LANL 2024): phân tách Tensor-Train + nội suy chéo (LF-cross,
  WENO-cross qua AMEn) vì cấu trúc TT không có phép chia phần tử trực tiếp cho
  `1/(β_{r,TT}+ε)²`. Ước lượng động sai số cắt ngưỡng `ε_TT` tránh bùng nổ hạng. Trên bài toán
  có cấu trúc hạng thấp (low-rank): giữ nguyên bậc 5 WENO5-JS, nhanh hơn **`>1000×`** và tỷ lệ
  nén bộ nhớ **`<10⁻⁵`**.

**Ánh xạ AstroStack:**
- **Giai đoạn 1 (warp khung đơn):** thay Keys cubic bằng **WENO-5 (WENO-Z hoặc WENO-DS)** thích
  ứng không gian, kết hợp bộ chỉ báo nhảy kiểu KXRCF để chỉ kích hoạt tính toán phi tuyến quanh
  sao/biên tương phản mạnh → tối ưu GPU.
- Tại vùng nền mượt/tinh vân rộng, WENO duy trì trọng số lý tưởng `d_m` đạt bậc ~5; khi cửa sổ
  cắt ngang biên sao, `β_m` tăng vọt đẩy trọng số về substencil nằm ngoài bước nhảy → triệt tiêu
  ringing ngay trên từng khung đơn mà giữ đỉnh PSF (`f'=0`) nhờ `τ₅` (WENO-Z) hoặc `δ_m` (WENO-DS).
- WENO-DS cần huấn luyện CNN trên dữ liệu tổng hợp (có thể dùng pipeline PSF hiện có) — phù hợp
  với lộ trình AI của AstroStack (Alcyone). Nhưng cần dataset tổng hợp với PSF Gaussian + dịch
  chuyển sub-pixel (xem §6).
- KFVM-WENO/WENO-TT: chưa cần ngay; chỉ xem xét khi mở rộng sang warp đa chiều lớn hoặc dữ
  liệu low-rank (ví dụ mosaics lớn).

## 6. Bổ trợ — SuShi/RPG, PSFEx, mô hình PSF & học sâu đa khung

### 6.1 SuShi & RPG

**Nguồn:** Kellner, Dhital, Reisert 2015/2016 (Magn Reson Med 76:1574–1581); Lee, Novikov,
Fieremans 2021 (RPG). Implementation công khai: `dipy_gibbs_ringing`, `mrdegibbs` (MRtrix3),
`NYU-DiffusionMRI/rpg-degibbs`.

Ý tưởng toán học sắc bén: cắt ngắn phổ k-space tạo tích chập với sinc trong miền không gian; biên
độ ringing trên lưới rời rạc phụ thuộc **vị trí của lưới lấy mẫu so với hàm sinc**. Nếu mẫu rơi
đúng vào **zero-crossings** của sinc → ringing biến mất trên giá trị pixel rời rạc.

SuShi (5 bước, không lặp):

1. Tạo `2M` ảnh dịch chuyển sub-pixel trong miền Fourier:
   ```
   I_s(x) = 1/N Σ_{k=0}^{N-1} c₀(k) exp(−i 2π k (x + s/(2M))/N)
   ```
2. Đo biến thiên dao động một phía loại trừ điểm tâm, cửa sổ `K=k₁,k₂`:
   ```
   TV⁺(x) = Σ_{n=k₁}^{k₂} |I_s(x+n)−I_s(x+n−1)|
   TV⁻(x) = Σ_{n=k₁}^{k₂} |I_s(x−n)−I_s(x−n+1)|
   ```
3. Chọn độ dịch tối ưu: `r⁺ = argmin_s TV⁺`, `r⁻ = argmin_s TV⁻`, rồi chọn giá trị nhỏ hơn.
4. **Nội suy tuyến tính ngược** về lưới gốc: `I_unring(x) := I_{r(x)}(x − r(x)/(2M))` — **tuyệt
   đối tránh nội suy bậc cao/sinc** để không tái sinh ringing.
5. Hợp nhất đa chiều trong miền Fourier qua bộ lọc yên ngựa chuẩn hóa `G_x + G_y = 1`:
   ```
   J = F⁻¹{ F{J_x}·G_x + F{J_y}·G_y }
   G_x = (1+cos k_y)/((1+cos k_y)+(1+cos k_x))
   G_y = (1+cos k_x)/((1+cos k_y)+(1+cos k_x))
   ```
   `G_x+G_y=1` bảo đảm vùng sạch (không ringing) giữ nguyên hoàn toàn.

Phiên bản 3D (2021): `G_x = C_y C_z/(C_x C_y + C_x C_z + C_y C_z)` với `C_i=1+cos(k_i/k_max,i)`,
tốc độ `4.5s` cho toàn khối trên CPU 16 nhân, SNR=5.

**RPG** (Lee 2021): khi dữ liệu bị cắt phổ bất đối xứng (Partial Fourier `pf=7/8` hoặc `6/8`),
PSF xuất hiện nhiều chu kỳ dao động rộng hơn → tách ảnh thành các ảnh con theo cột chẵn/lẻ (hoặc
chu kỳ 4) và áp SuShi hai lần, khử hiệu quả cả hai tần số ringing ở `pf=7/8` và `6/8` (mức
`5/8` gây tương tác pha → mờ ảnh).

**So sánh với σ-Lanczos:** cùng mức tương quan nhiễu `r=0.17–0.25`, Lanczos vẫn để lại ringing
rất rõ trên biên sắc; đặt `p=1` để triệt ringing thì gây mờ nặng (`r=0.56`); SuShi loại bỏ gần
như tuyệt đối ringing mà bảo toàn trọn vẹn chi tiết.

**Ánh xạ AstroStack:** SuShi là bộ lọc hậu xử lý nhanh (Giai đoạn 3) cho ảnh còn dư sai lệch pha
sub-pixel hoặc cắt phổ. Chi phí thấp (`2M` FFT 1D + nội suy tuyến tính). Có thể tích hợp như
module `postprocess` hiện có (`src/astrostack/postprocess.py`).

### 6.2 PSFEx & mô hình PSF biến thiên

**Nguồn:** Bertin et al. 2010 (A&A). PSFEx khôi phục PSF siêu phân giải trên miền không gian
trực tiếp (mặc định `4` pixel mô hình trên mỗi PSF FWHM) bằng vector pixel hoặc **polar shapelets**
(Laguerre–Gaussian), điều hòa Tikhonov hai bước: tính trước ảnh trung vị `φ⁽⁰⁾` rồi tối ưu sai
lệch `Δφ`:

```
E(φ) = Σ_s Σ_{i∈D_s} (p_i − f_s(φ'⁽⁰⁾(x_i−η(x_i−x_s)) + Δφ'(x_i−η(x_i−x_s))))² / σ_i²
       + Σ_j Δφ_j² / σ_φ²
```

`σ_φ ≈ 10⁻²` kiểm soát SNR thấp/ngoại lai mà không làm mờ đo được trên PSF SNR cao. Chi phí:
`~5s` trên CPU 2 GHz cho PSF 1000 px từ 100 sao. Biến thiên không gian trên toàn mặt phẳng tiêu
được mở rộng bằng đa thức bậc 3 (20 vector thành phần PSF), lọc nguồn điểm trên mặt phẳng
`r_h` vs độ lớn, loại ngoại lai bằng cắt `κ-σ` (`κ=4`) trên bản đồ `χ²`, kiểm định chất lượng
bằng khớp hàm Moffat elip có tích chập pixel hộp ("pixel-free"):

```
ρ(x') = I₀ (1 + ‖A(x'−x_c)‖²)^{−β}
A = √(4(2^{1/β}−1))/η · [[cosθ/W_max, sinθ/W_max],
                           [−sinθ/W_min, cosθ/W_min]]
```

Đo chính xác FWHM trung bình `(W_max+W_min)/2` và độ elip tới ngưỡng sai lệch lực cắt thấu kính
hấp dẫn yếu < `0.1%`.

**Ánh xạ AstroStack:** quality module hiện tại (`src/astrostack/quality.py`) báo cáo FWHM/ellipticity
ước lượng. Cần nâng lên **PSFEx-style QA** (khớp Moffat pixel-free, bản đồ χ², cắt ngoại lai)
để kiểm định độ bất biến FWHM trên toàn trường nhìn sau stack (Giai đoạn 3).

### 6.3 Học sâu đa khung nhận biết PSF

**Nguồn:** Wu & Xu, ICVIP 2022. Nguyên nhân các mạng CNN hiện đại (EDVR) sinh chi tiết giả khi
xử lý ảnh thực: tập huấn luyện tạo ảnh LR bằng nội suy bicubic đơn giản. Khi thay bằng mô hình
sinh thuận có tính đến PSF Gaussian và dịch chuyển ngẫu nhiên sub-pixel:

```
I_LR^k = (I_HR * D^k) ↓_s + n
```

mạng học được khả năng khai thác thông tin lệch pha sub-pixel thực sự → nâng PSNR/SSIM trung bình
trên Vid4 (×4) của EDVR từ `25.20/0.68` lên `26.64/0.80`.

**Ánh xạ AstroStack:** phù hợp với lộ trình Alcyone (denoise đa khung). Khi huấn luyện model
denoise/stacking, **phải sinh dữ liệu LR bằng mô hình PSF + dịch chuyển sub-pixel thực** thay vì
bicubic, để tránh chi tiết giả. Liên kết với `reports/research_20261109/RESEARCH_ALCYONE_AUDIT_...`.

## 7. Ma trận so sánh (tóm tắt)

| Phương pháp | Cơ sở | Triệt tiêu ringing | Bảo toàn FWHM/PSF | Trắc quang | Chi phí | Điều kiện tối ưu |
|---|---|---|---|---|---|---|
| Lanczos-4 | sinc·sinc/4, cửa sổ 8×8 | Không (cần clamping) | Kém (biến dạng elip, phình FWHM) | Suy giảm (thùy âm) | Thấp O(N·K²) | Ảnh well-sampled, tương phản thấp |
| Drizzle | Tích lũy diện tích giọt pixfrac | 100% (a≥0) | Tối ưu đa khung dither | 0.004 mag RMS | Trung bình | Cần dither đa khung; không tự khử CR |
| SKR/ISKR | Hồi quy nhân N=2 + SVD steer | 100% (K≥0) | Rất cao (co tròn khớp PSF) | Bias 0.00065 | Cao (SVD/pixel, ≤10 vòng) | Đơn/đa khung, đều/bất quy tắc; L₁ tự khử CR |
| TV/Split Bregman | Cực tiểu L₁ gradient trên BV | 100% (không sinh nhảy mới) | Cao (giữ cạnh sắc) | Trung bình–Cao | Cao (~250 vòng) | TV_d dễ staircasing, khó nội suy lại |
| Shannon-TV (STV_n) | Riemann ∇U Shannon + Chambolle–Pock | 100% trước & sau nội suy | Rất cao (54.4 vs 37.5 dB) | Cao (kiểm soát aliasing) | Rất cao (FFT n×/vòng) | Hậu xử lý/giải mờ/ngoại suy phổ sub-pixel |
| WENO-5/Z/DS | Tổ hợp lồi 3 substencil + β_m (τ₅, δ_m) | 100% (ω→0 tại cạnh) | Tối ưu; giữ bậc 5 tại f'=0 | Cao (bảo toàn thông lượng) | Trung bình–Cao | Warp/nắn ảnh khung đơn sắc nét không overshoot |
| KFVM-WENO/TT | RKHS Gaussian đa chiều / Tensor-Train | 100% + giới hạn dương | Cao (bậc 4–6) | Cao | Giảm mạnh (KXRCF 5.56% ô) | Mô phỏng đa chiều lớn, GPU, low-rank |
| SuShi/RPG | Dịch chuyển pha Fourier tại zero-crossings sinc | Rất cao (G_x+G_y=1) | Tuyệt đối vùng sạch | Bảo toàn tốt | Thấp–Trung bình | Hậu xử lý nhanh, sai lệch pha sub-pixel/cắt phổ |
| PSFEx | Vector pixel / polar shapelets + Tikhonov | — (đo lường) | Đo FWHM/ellip <0.1% | — | ~5s/PSF | QA độ bất biến PSF trên toàn trường |

## 8. Kiến trúc Lõi Lai Đa Tầng đề xuất (ánh xạ vào AstroStack)

### Giai đoạn 1 — Động cơ warp khung đơn (Single-Frame Registration & Warping)

- **File mục tiêu:** `src/astrostack/gpu/warp_kernels.py` (WARP_CONTRACT), `src/astrostack/registration/pipeline.py`.
- Thay Keys cubic bằng **WENO-5 (WENO-Z hoặc WENO-DS)** thích ứng không gian, kết hợp bộ chỉ
  báo nhảy kiểu KXRCF (chỉ kích hoạt phi tuyến quanh sao/biên tương phản mạnh).
- Tại nền mượt: trọng số lý tưởng `d_m` → bậc ~5, bảo toàn tần số mịn.
- Tại biên sao: `β_m` tăng vọt → đẩy trọng số về substencil ngoài bước nhảy → triệt ringing,
  giữ đỉnh PSF (`f'=0`) nhờ `τ₅` (WENO-Z) hoặc `δ_m` (WENO-DS).
- **Fallback:** giữ Keys cubic làm contract cũ (WARP_CONTRACT = "keys-cubic-a=-0.75") để A/B
  và golden parity tests. Thêm contract mới "weno5-z" / "weno5-ds" có thể chọn qua CLI.

### Giai đoạn 2 — Động cơ tích lũy đa khung (Dithered Co-addition)

- **File mục tiêu:** `src/astrostack/stacking/drizzle*.py`, `fused_gpu.py`.
- Giữ Drizzle làm lõi (đã có). Tự động điều tiết:
  ```
  p_opt = max(0.35, 1/√N_frames)
  ```
- Xuất bản đồ trọng số + hệ số `R` (hiệu chỉnh phương sai trắc quang).
- Khi thiếu mặt nạ CR hoặc khuyết mẫu nặng → chuyển sang **L₁ Kernel Regression** (`m=1`,
  `N=2`, `h=0.8–1.0`) tự khử CR không cần mặt nạ (đã chứng minh trên NGC5195/Cotton Candy).
- Cần implement SKR/ISKR kernel GPU. **Rủi ro:** chưa có tham chiếu công khai → tự viết +
  golden tests theo PSNR 31.74 dB.

### Giai đoạn 3 — Hậu xử lý tần số & QA PSF

- **File mục tiêu:** `src/astrostack/postprocess.py`, `src/astrostack/quality.py`.
- Kết hợp **SuShi** (triệt ringing dư tại zero-crossings sinc, `G_x+G_y=1`) + **STV/HSTV**
  giải bằng Split Bregman / Chambolle–Pock, với:
  ```
  λ(x,y) = λ₀ · (1 + I(x,y)/σ_background)
  ```
  lõi sao sáng (λ lớn) bảo toàn FWHM/thông lượng đỉnh; nền tối (λ nhỏ) quét ringing/nhiễu dư.
- **PSFEx-style QA:** khớp Moffat pixel-free, bản đồ χ², cắt ngoại lai `κ=4`, đo FWHM/ellip
  <0.1% trên toàn trường nhìn trước khi đưa vào xử lý tuyến tính tiếp theo.

### Lộ trình huấn luyện (Alcyone)

- Sinh dữ liệu LR bằng mô hình PSF Gaussian + dịch chuyển sub-pixel thực (không bicubic) để
  tránh chi tiết giả (Wu & Xu 2022).
- WENO-DS: huấn luyện CNN trên dữ liệu tổng hợp với PSF hiện có; chạy CNN một lần ở bước RK
  đầu → giảm 2/3 chi phí.

## 9. Việc chưa giải quyết / câu hỏi mở

1. **WENO-DS vs WENO-Z:** WENO-DS cần huấn luyện CNN; WENO-Z không cần training và đã chứng
   minh bảo toàn bậc 5 tại `f'=0`. Đề xuất bắt đầu với **WENO-Z** (không phụ thuộc ML) cho
   Giai đoạn 1, sau đó thử WENO-DS khi có dataset tổng hợp.
2. **SKR GPU kernel:** chưa có tham chiếu. Cần viết golden tests so sánh với kết quả báo cáo
   (PSNR 31.74 dB sao đôi, 30.15 dB mất 75% pixel). Ước lượng effort: lớn (SVD per-pixel).
3. **STV FFT Nyquist handling:** cần xử lý riêng tần số Nyquist khi `M,N` chẵn qua trọng số
   `ε_M(α) ε_N(β)`. Cần test trên kích thước ảnh chẵn/lẻ.
4. **Drizzle `p_opt` tự động:** cần validate trên dữ liệu thực (Eagle 475 frame, M33 987 frame)
   để không làm sụt SNR.
5. **PSFEx-style QA:** có nên port PSFEx (C) hay reimplement Python? PSFEx là GPL-ish? Kiểm
   tra license (PSFEx là phần mềm miễn phí, mã nguồn mở). Có thể shell-out như ASTAP.
6. **License:** WENO/PDE algorithms là toán học (không bị bản quyền). Code tham chiếu (IPOL
   Getreuer) thường BSD/MIT. PSFEx cần kiểm tra.

## 10. Tham chiếu (web-verified)

- Fruchter & Hook, PASP 2002 — Drizzle / Variable-Pixel Linear Reconstruction.
- Takeda, Farsiu, Milanfar — AMOS 2006, IEEE TIP 2007 (Super-Drizzle / SKR / ISKR), US20070047838A1.
- Rudin, Osher, Fatemi 1992 (ROF); Guichard & Malgouyres 1998; Caselles, Chambolle, Novaga.
- Goldstein & Osher 2009; Getreuer 2012 (IPOL) — Split Bregman TV inpainting.
- Abergel & Moisan 2017 — Shannon Total Variation (STV_n, HSTV, Image Shannonizer).
- Jiang & Shu 1996 (WENO5-JS); Henrick, Aslam, Powers 2005; Borges et al. 2008 (WENO-Z);
  Fu, Hu, Adams 2016 (TENO); Kossaczká, Ehrhardt, Günther 2021 (WENO-DS, Results in Applied
  Mathematics); May & Lee 2024 (KFVM-WENO, ApJ); Danis et al. 2024 (WENO-TT, LANL).
- Kellner, Dhital, Reisert 2015/2016 (SuShi, Magn Reson Med 76:1574–1581); Lee, Novikov,
  Fieremans 2021 (RPG).
- Bertin et al. 2010 (PSFEx, A&A); Wu & Xu 2022 (ICVIP, EDVR + PSF-aware training).

## 11. Liên kết

- `docs/20_RESEARCH_OPEN_SOURCE_STACKERS.md` §5 (Siril Lanczos4 warp option — không nên làm
  đơn thuần).
- `src/astrostack/gpu/warp_kernels.py` (WARP_CONTRACT hiện tại).
- `src/astrostack/stacking/drizzle*.py`, `fused_gpu.py`, `postprocess.py`, `quality.py`.
- `reports/research_20261109/RESEARCH_ALCYONE_AUDIT_20261109.md` (lộ trình AI).
- Báo cáo gốc đính kèm (nguồn toàn bộ nội dung toán học).
