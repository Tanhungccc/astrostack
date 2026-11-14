# Research Card — Baseline Denoise/Deconvolution (v5 §2.10)

- Date: 2026-11-07 · Status: draft (cho team review)
- Target phase: P4 (post-processing) · Plan ref: `BUILD_PLAN_FROM_SCRATCH.md:54` (§2.10 — "giữ v4" + ghi chú Siril deconv family)
- Primary sources: Siril source clone `D:\tapcode\AstroStack\siril-master\` (deconvolution/, da3d/, nlbayes/, algos/anscombe.c, core/command_def.h); papers [verified] dưới đây; AstroStack code hiện tại (`wavelets.py`, `postprocess.py`, `integration/pipeline.py`, `deconvolution/rl_deconv.py`, `quality/psf.py`, `docs/18_DRIZZLE_DENOISE_GATES.md`).
- Team rule: *research kĩ lưỡng rồi mới code* — card này là điều kiện trước khi chạm code.

## 0. Tóm tắt quyết định (executive summary)

1. **Giữ nguyên baseline denoise**: wavelet à trous (starlet B3-spline, soft-threshold MAD κ·σ per-scale) — đã PASS W1/W2/W3 (`docs/18`), rẻ, không ringing, an toàn cho sao. Không đổi default.
2. **Thêm RL deconvolution là bước đầu tiên** (cho trường sao/point-source): nâng RL hiện có lên **FFT path + edge-taper + TV-regularization + early-stop + PSF đo được (Moffat)** — mirror Siril `fft_richardson_lucy` (regtype=TV, stopcriterion=0.002, alpha=1/3000). Lý do: RL là workhorse đã được chứng minh cho deep-sky (Starck & Pantin 2002); AstroStack đã có 2 bản RL nhưng đều spatial naive (O(pixels)·k²), chưa có taper → Gibbs, chưa có early-stop theo chuẩn, chưa có PSF FFT.
3. **Wiener** = bổ sung thứ 2: 1-pass, rẻ, hợp extended-object nhưng khuếch đại noise & âm ringing; dùng khi người dùng chỉ muốn sharpen nhẹ.
4. **Split-Bregman (TV-L1)** = bổ sung thứ 3 (sau khi RL+Wiener có gate): cho vùng extended smooth + edge, ít ringing nhất, nhưng nặng + phức tạp (Fourier solve + β-ladder) — không làm trong slice đầu.
5. **NL-Bayes / DA3D**: tùy chọn denoise nâng cao (mặc định OFF — Siril cũng default OFF vì tăng thời gian, lợi ích nhỏ). Khi cần "sạch nền" cho faint extended ở SNR thấp mới bật.
6. **Anscombe VST**: **KHÔNG cần cho stacked master** (noise sau wmean ≈ Gaussian; Siril doc: "for denoising stacked images it is usually not beneficial"). Chỉ thêm cho đường **per-frame / single-sub photon-starved** (gain 19.42 ADU/e− đã biết → generalized Anscombe + exact unbiased inverse Mäkitalo-Foi). Push ra sau.
7. **Gate đo được**: G-D1 (FWHM restore trên synthetic), G-D2 (ring suppression), G-D3 (noise growth ≤1.05×), giữ W1/W2/W3 + D2 (xem §8).

---

## 1. Goal

Module deconvolution của AstroStack phải: (a) chạy trên **dữ liệu linear, trước stretch**; (b) nhận PSF từ `quality/psf.py` (Moffat/Gaussian fit, FWHM px) hoặc kernel do user cấp; (c) khôi phục FWHM đáng kể trên sao không đổi flux (gate G-D1), không sinh ring > ngưỡng (G-D2), không tăng noise nền quá 5% (G-D3); (d) CPU-first, GPU sau (parity ≤1e-6, gate ≥2×); (e) không silent fallback — mọi lỗi `StackError` có reason.

## 2. Algorithms

### 2.1 Hiện trạng AstroStack (đã verify trong code)

| Thành phần | File:line | Điểm mạnh | Hạn chế |
|---|---|---|---|
| Starlet à trous B3 (5 scales, stride 2^s) | `src/astrostack/wavelets.py:20-79` | exact reconstruction; separable, không roll full-array | — |
| `wavelet_denoise` (MAD per-scale, κ=3.0 default, kill_scales=2) | `wavelets.py:82-132` | giữ mid/large structure; NaN-safe qua `_wavelet_denoise_plane` (`postprocess.py:751-761`) | κ cố định; chưa có biến thể κ=4 CLI (winsorized κ=4 là của stacking `opt_wmean`, `fits_stack.py:1169-1290` — không phải denoise) |
| RL naive (spatial, float64, ndimage.convolve) | `deconvolution/rl_deconv.py:16-37` | đơn giản | O(pixels)·k²; không FFT; không taper; không early-stop; Gaussian PSF synth mặc định |
| RL cải tiến (TV-damped, chunk early-stop, residual tol=0.005) | `integration/pipeline.py:452-537` | đã có TV damping exp(−tv_damping·div(grad/|grad|)) | vẫn spatial (convolve2d symm); symm boundary = Gibbs/ring tại biên; float64; PSF vẫn `_gaussian_psf` synth |
| PSF fit Moffat/Gaussian | `quality/psf.py:30-128` | đã có `fit_moffat_psf` + `compute_fwhm_moffat` (FWHM=2α√(2^(1/β)−1), β=4.765 convention R5) | chưa xuất kernel dạng 2D sum=1 cho deconv |

### 2.2 Wiener deconvolution (1-pass) — [verified: Siril `deconvolve.hpp:36-74`; Starck & Pantin 2002]

```
H(u,v) = OTF(K), K chuẩn hóa sum=1; G(u,v) = FFT(f); f chuẩn hóa max→1
ŝ = IFFT( conj(H)·G / (|H|² + σ) )     # σ = tham số noise (Gaussian white, PSD hằng số)
```

- Chi phí: 2 FFT + 1 phép chia phức → O(N log N), không lặp.
- Artifact: âm giá trị (cần clip), khuếch đại noise ở vùng |H|→0, ringing ít hơn RL thuần khi |H| lớn.
- Use-case: extended object, SNR trung bình, muốn sharpen nhanh; KHÔNG cho sao rất sáng (halo).

### 2.3 Richardson–Lucy FFT ([verified: Richardson 1972; Lucy 1974; Siril `deconvolve.hpp:77-177`])

Multiplicative update (cốt lõi):

```
e_{k+1} = e_k · [ (f / (e_k ⊛ K)) ⊛ K^R ]        # K^R = mirror 180° của K (cross-correlation)
stop sớm: mean(|e_{k+1}−e_k| / |e_k|) < stopcriterion    # Siril default 0.002 (deconvolution.c:175)
```

Regularization (Siril `regtype`): TV hoặc Frobenius-Hessian, 2 dạng:

```
w_k = ∇·(∇e_k / |∇e_k|)                         # TV weighting (negative curvature)
MULT:  e_{k+1} = e_k · r_k · 1/(1 − λ_reg·w_k)  # λ_reg = 1/λ, λ = 2/alpha (alpha=1/3000 default)
GRAD:  e_{k+1} = e_k + dt·(λ_reg·w_k − 1 + r_k) # dt = stepsize = 3e-4 (Siril default)
```

- FFT update: 2 FFT (conv + correlate) mỗi iteration (`deconvolve.hpp:127-135`).
- Chi phí: O(iter·N log N); iter 10-30; memory ~10-12 bản copy (sliced, `num_copies_required=12` khi có TV).
- Artifact: **ringing quanh sao sáng**, noise amplification ở iteration cao → bắt buộc regularization + early-stop. TV damping giết ringing (Dey et al. 2006 đã chứng minh TV-RL cho điểm sáng).
- Use-case: **sao / point-source** là chính; cũng dùng được cho toàn khung nếu TV + ít iteration.

### 2.4 Split-Bregman TV-L1 deconvolution — [verified: Goldstein & Osher 2009; Getreuer 2012 IPOL; Siril `deconvolve.hpp:263-346`, `deconvBregman.cpp`]

Objective: min_x ½‖Kx−f‖² + (λ/β)·TV(x) dạng Bregman:

```
while β < max_beta (256):          # β0=1, β *= 2√2 (~6 vòng ngoài)
    γ = β/λ
    inner (iters lần):
      w = ∇x·(1 − 1/max(1, β·|∇x|))
      x = IFFT[ (conj(K)·F + γ·adjoint(w)) / (|K|² + γ(|∇x_OTF|²+|∇y_OTF|²)) ]
    β *= b_factor
```

- Tất cả solve tuyến tính ở Fourier (closed-form, không conjugate-gradient lặp bên trong); padding + edgetaper trước (`utils::add_padding`, `edgetaper.hpp`); màu → **YCbCr  chỉ deconv luminance** (`deconvBregman.cpp:110-127`) — ghi chú cho color handling.
- Chi phí: ~6 vòng ngoài × inner 1-30; mỗi vòng ~4-6 FFT → đắt hơn RL cùng số iteration.
- Artifact: TV-L1 giữ edge, **giảm ringing và staircase** (so RL); nhưng có thể làm phẳng chi tiết nhỏ (point sources bị TV "lọc" — cần σ/λ cân bằng).
- Use-case: extended nebula với edge/silk, khi RL gây ring không chấp nhận được.

### 2.5 Blind deconvolution (phase retrieval + L0) — [verified: Siril `phaseRetrieval.cpp:42-119`, `estimate_kernel.hpp:58-80`; Fienup 1982]

- `singlePhaseRetrieval`: khôi phục phase từ magnitude (autocorrelation của ảnh), hybrid input-output; α=0.95, β0=0.75, support = kernel size, threshold 1/255, random phase init.
- L0 kernel descent: lambda=1/3000 → 1e-3, gamma=20, iterations=3, multiscale (scalefactor 0.5), gaussian_downsample σ=1.6.
- **Kết luận: OUT of scope cho baseline** — cần sao sáng + nhiều iteration + không ổn định với undersampling (Seestar FWHM 2-2.5px). AstroStack đã có QA-FWHM và detection tốt → dùng **PSF đo được (Moffat)** thay vì blind.

### 2.6 NL-Bayes — [verified: Lebrun, Buades & Morel 2013 IPOL (code Siril dùng đúng bản này); `NlBayes.cpp:55-130`]

- Hai bước (bước 1 trên noisy, bước 2 dùng kết quả bước 1 làm oracle); mỗi group patch được model Gaussian, ước lượng MMSE (Wiener) trong basis PCA.
- Tham số **tự động theo σ đo được** (`sos_update_noise_float` — `call_nlbayes.cpp:76`): sizePatch 3/5/7 theo σ; nSimilarPatches 15-100; searchWindow = nSimilar/2 (odd); gamma=1.05; beta=0.9-1.1.
- SOS (Strengthen-Operate-Subtract): v = ρ·vout + (1−ρ)·orig; ρ default 0.2; nếu không hội tụ (fSigma > 1.01×) → error + fallback. Default OFF (Siril `command_def.h` STR_DENOISE).
- Chi phí: rất đắt (patch grouping + search window), but có homogeneous-area trick.
- Artifact: blocky màu hiếm gặp (có `-indep`), mất chi tiết điểm.
- Use-case: faint extended ở SNR thấp; **single sub / ít frame**.

### 2.7 DA3D — [verified: Pierazzo & Facciolo 2017 IPOL 7:93-114; Siril `DA3D.hpp:15-17`, `DA3D.cpp`]

- "Last-step denoising": dùng **guide = output NL-Bayes/BM3D** (`call_nlbayes.cpp:162-177`), chọn patch shape/data-adaptive (đến 64×64) chỉ ở vùng detail; bilateral weights (γ_r·σ², σ_s²); local plane regression; frequency-domain attenuation `exp(−0.8/SNR_f)` (line 252); weight-map accumulation threshold 2.
- Defaults Siril: r=31, σ_s=14, γ_r=0.7, threshold=2.
- Use-case: final stage sau NL-Bayes để giảm staircase + giữ detail; **không hợp với Anscombe** (Siril disable).

### 2.8 Anscombe VST — [verified: Anscombe 1948; Mäkitalo & Foi 2013; Siril `anscombe.c:27-86`]

Generalized (Poisson-Gaussian, x tính bằng ADU, gain g, read noise σ, bias μ):

```
f(x) = (2/g)·√( g·x + (3/8)g² + σ² − g·μ )     # clamp ≤0 → 0
f⁻¹(x) = g·[ 0.25z² + 0.25√1.5·z⁻¹ − 1.375z⁻² + 0.625√1.5·z⁻³ − 0.125 − σ² ] + μ   # closed-form approx
```

- Bias đáng kể khi count < ~20 (code comment). Siril: áp dụng khi `-vst` cho **single subs**, ép sos=1, da3d=false (`call_nlbayes.cpp:88-91`).
- Với AstroStack: gain=19.42 ADU/e− (đã biết); nhưng stacked master sau wmean nhiều frame → noise ≈ Gaussian (CLT) → **không cần VST trên master**.

## 3. Data flow

| Stage | Tensor | Shape | dtype | Ghi chú |
|---|---|---|---|---|
| input master | linear, trước stretch | `(3,H,W)` channels-first (CLI/`fits_stack`) hoặc `(H,W,3)` (GUI) | float32/uint16 | median-subtract nền trước RL (Siril làm qua normalize max→1; AstroStack giữ offset và trừ floor trong `wavelets.richardson_lucy:240-251`) |
| PSF | kernel 2D, sum=1, odd | `(k,k)`, k∈[3,61] | float32 | từ `quality/psf.py` Moffat `(FWHM, β=4.765)`, hoặc user; `psf_size` default 15 |
| prep | pad replicate + edgetaper | `(H+2p, W+2p)` | float32 | p = k//2 (Siril `utils::add_padding` + `edgetaper.hpp`) |
| FFT | OTF kernel & ảnh | `(M, N//2+1)` complex64 | complex64 | rfft2 cặp |
| out | deconvolved | `(3,H,W)` / `(H,W,3)` | float32 | clip ≥0; NHẤT THIẾT linear (trước stretch) |

Invariant: NaN/Inf không bao giờ nuốt — mask + reason; deconv chạy sau normalize/background, trước stretch/export.

## 4. File map

| File | Việc |
|---|---|
| `src/astrostack/deconvolution/rl_deconv.py` | **THAY**: giữ API `apply_rl_deconvolution`/`richardson_lucy` (backward compat với `auto_optimize.py:609`, `integration/pipeline.py`), nhưng chuyển core sang FFT (numpy/scipy.fft hoặc pyFFTW backend, pattern `cfa.py`). Thêm `edgetaper`, `stop_criterion`, `reg="tv"` default. |
| `src/astrostack/deconvolution/__init__.py` | Export thêm `deconvolve_wiener`, `deconvolve_rl_fft` (pure). |
| `src/astrostack/deconvolution/wiener.py` (NEW) | `deconvolve_wiener(img, psf, sigma)` — 1-pass, xp-compatible. |
| `src/astrostack/deconvolution/split_bregman.py` (NEW, phase 3) | `deconvolve_sb(img, psf, *, lambda_, beta0, b_factor, max_beta, iters)` — Fourier closed-form. |
| `src/astrostack/deconvolution/vst.py` (NEW, phase 4) | `generalized_anscombe` / `inverse_generalized_anscombe` (copy công thức Siril, ghi nguồn). |
| `src/astrostack/wavelets.py` | GIỮ NGUYÊN (baseline đã PASS gate). |
| `src/astrostack/integration/pipeline.py:460-537` | Chuyển `improved_rl_deconvolution` sang gọi core FFT mới (bỏ duplicate spatial); giữ metadata `rl_deconv`. |
| `src/astrostack/postprocess.py` | Thêm `--deconv-mode {none,rl,wiener,sb}` + `--deconv-iters`, `--deconv-psf-fwhm` (mặc định lấy từ `quality/psf.py` nếu có, ngược lại raise nếu không có flag tường minh). |
| `src/astrostack/cli_advanced.py` | Wire flag + in summary (đã có print `rl_deconv` tại `:280-283`). |
| `tests/test_deconvolution_golden.py` (NEW) | Golden vectors §8. |
| `tests/test_firststep_drizzle_denoise.py` | Mở rộng: W-gates chạy song song với deconv off/on. |

Out of scope (card riêng nếu cần): blind kernel estimation, DA3D standalone, NlBayes standalone, GPU kernels (sau CPU gate).

## 5. Interfaces (pure, xp-compatible)

```python
# deconvolution/core.py — numpy/cupy agnostic via `xp` + `fft_backend`
@dataclass(frozen=True)
class DeconvParams:
    method: str = "rl"            # "rl" | "wiener" | "sb"
    iterations: int = 12          # RL/SB; Wiener bỏ qua
    stop_criterion: float = 0.002 # Siril default (deconvolution.c:175)
    stop_criterion_active: bool = True
    regtype: str = "tv"           # "none" | "tv" | "fh"
    reg_lambda: float = 1/3000.0  # Siril alpha default (deconvolution.c:174)
    stepsize: float = 3e-4        # Siril RL_GD default (deconvolution.c:177)
    mode: str = "mult"            # "mult" | "grad" (RL update form)
    psf_size: int = 15            # Siril ks default (deconvolution.c:128)
    psf_fwhm: float | None = None # nếu None → bắt buộc truyền psf kernel
    psf_beta: float = 4.765       # Moffat β (Trujillo 2001 best-fit; convention R5)
    sigma_wiener: float = 1/3000.0
    sb_beta0: float = 1.0; sb_b_factor: float = 2.828; sb_max_beta: float = 256.0; sb_iters: int = 1
    clip_negative: bool = True

def deconvolve_rl_fft(img, psf, *, params=DeconvParams(), fft_backend=None) -> tuple[ndarray, int]: ...
def deconvolve_wiener(img, psf, *, sigma, fft_backend=None) -> ndarray: ...
def deconvolve_sb(img, psf, *, params=DeconvParams(), fft_backend=None) -> ndarray: ...
def edgetaper_psf(img, psf, *, taper_passes=3) -> ndarray: ...   # replicate pad + taper (Siril edgetaper.hpp:3-4)
```

Raises `StackError` typed: `deconv_flat_field`, `deconv_psf_sums_zero`, `deconv_nan_field`, `deconv_psf_too_large`, `deconv_not_converged` — không bao giờ trả ảnh chưa xử lý im lặng.

## 6. Params & defaults

| Param | Default | Source |
|---|---|---|
| `psf_size` | 15 | Siril `deconvolution.c:128` (ks=15) |
| `psf_fwhm` | bắt buộc từ `quality/psf.py` hoặc flag | đo được; Moffat β=4.765 convention R5 (`reports/research_20261107/R5_papers_color_psf.md`) |
| `iterations` | 12 (RL) | Siril `finaliters=10` (`deconvolution.c:173`) + AstroStack improved default 15; chọn 12 vì có early-stop |
| `stop_criterion` | 0.002 | Siril `deconvolution.c:175` |
| `regtype` | "tv" | Siril default `REG_TV_GRAD` (`deconvolution.c:178`); AstroStack đã có TV-damping |
| `reg_lambda` | 1/3000 | Siril `alpha=1/3000` (`deconvolution.c:174`) |
| `stepsize` (grad mode) | 3e-4 | Siril `deconvolution.c:177` |
| `mode` | "mult" | RL multiplicative bảo toàn positivity; Siril default GD — ta đề xuất mult (ít tham số, ổn định hơn) |
| `sigma_wiener` | 1/3000 | Siril `wienerdec` được gọi với `args->alpha` (`deconvolution.c:822`) |
| `sb_*` | β0=1, factor=2√2, max=256, iters=1 | Siril `deconvolve.cpp:133` (split_bregman exports) |
| `threshold_kappa` (wavelet) | 3.0 | AstroStack `wavelets.py:89` (giữ nguyên) |

## 7. Edge cases

1. **Saturation (65535, M45)**: RL trên core bão hòa → ring + noise blowup. Phải mask sat (SNR mask `wavelets.snr_mask`) hoặc clip + không deconv vùng sat (giống `saturation_mask` trong card 28 §2.5; cách tương tự cho deconv).
2. **NaN/0 pixels**: NaN → mask + không update (`wavelets.py` đã làm); PSF sum=0 → `psf_sums_zero`; toàn NaN → `flat_field`.
3. **Biên**: bắt buộc edge-taper (replicate pad + taper) — nếu không, ring tại biên (symm conv hiện tại che giấu Gibbs).
4. **Undersampling (Seestar FWHM 2-2.5px)**: kernel Moffat 2-3px; RL trong vùng này dễ "sao giả" — gate G-D1 phải chạy ở chính sampling này; không deconv khi FWHM < 1.8px (báo reason).
5. **Pixel âm sau Wiener/SB**: clip ≥0 (param `clip_negative`); linear data sau background-subtract có thể âm quanh sao → floor-shift trước deconv (mô hình đã có trong `wavelets.py:240-251`).
6. **PSF to hơn ảnh / không lẻ**: `psf_size` lẻ 3..61 (giới hạn `pipeline.py:448-449`); k > min(H,W)/2 → raise.
7. **Không hội tụ**: early-stop không đạt sau max iterations → vẫn trả kết quả + telemetry `iterations_used`, KHÔNG raise (trừ NaN).
8. **Màu**: channels-first/last map rõ ràng; RL per-channel (Siril làm per-channel cho RL/Wiener; SB của Siril chạy luminance YCbCr — ghi nhận lệch, ta giữ per-channel cho nhất quán với các kernel khác, thêm open question Q5).

## 8. Test plan

Golden vectors (CPU pytest, không cần GPU):

1. Synthetic: Moffat PSF (β=4.765, FWHM 3px) blur field 2 sao + bg 100 ADU + Gaussian noise → RL 15 iter: FWHM restore ≥ 25% (đo bằng `quality/psf.py`), flux ±5% (aperture+annulus).
2. Ring suppression: đo radial profile overshoot quanh sao đơn so với truth Moffat — overshoot ≤ 2% peak với TV+early-stop; so sánh no-reg (kỳ vọng >5%).
3. Noise growth: bg MAD after RL ≤ 1.05× before (G-D3); với sigma sweep 5/10/20 ADU, lưu noise vs iterations (tài liệu hóa optimal stop).
4. Wiener golden: 1-pass, sigma đúng → PSNR cải thiện trên extended mô phỏng (Gaussian blob); sigma quá nhỏ → noise amplification — assert metric giảm.
5. SB golden: 3 vòng ngoài × 1 inner trên 128×128, so với nghiệm reference (scipy/known) tolerance 1e-4.
6. Determinism: sha256 hai lần chạy giống hệt.
7. NaN/độc lạ: PSF sum 0 → raise; NaN field → raise; psf_size chẵn → tự sửa lẻ? (quyết định: raise hoặc sửa — chọn sửa + telemetry); khung 1px → raise.
8. Parity CPU/GPU (nếu có CuPy): |Δ| RMS ≤ 1e-5 (float32), bias ≤ 1e-6.

Gates kế thừa / mới:

| Gate | Tiêu chí | Nguồn |
|---|---|---|
| W1/W2/W3 | wavelet denoise: ring recovery ≥0.80/0.90/0.90; MAD giảm ≥20%; module <90s | `docs/18` — phải giữ nguyên đèn xanh |
| D2 (PSF sau drizzle) | FWHM ≤1.05× direct | `docs/18` |
| **G-D1** | FWHM restore ≥25% (RL, TV, 15 iter) trên synthetic, flux ±5% | card này |
| **G-D2** | ring overshoot ≤2% peak (radial profile) | card này |
| **G-D3** | bg MAD ratio ≤1.05 | card này |
| E13-style parity | CPU/GPU ≤1e-5 | matrix v4 |

## 9. Perf budget

Máy: RTX 5060 Laptop 8GB + Ryzen 9 8940HX (digest 05 §0).

| Item | Budget |
|---|---|
| RL 1 iteration (4K mono, FFT + correlate + TV weight) | ≤ 0.20 s (CPU, pyFFTW); 15 iter ≤ 3.0 s |
| Wiener 4K | ≤ 0.35 s (CPU, 2×rfft2 + ops) |
| SB 4K (6 outer × 1 inner) | ≤ 6 s CPU (ước lượng, cần đo) — gate ≥2× trước khi GPU hóa |
| Thêm vào pipeline P4 | default deconv OFF → 0 chi phí khi không bật |
| GPU (CuPy, sau) | RL 15 iter 4K ≤ 0.5 s (ước lượng 3-6× CPU) |

## 10. Fallback policy (no-silent-fallback)

1. PSF không đo được (`quality/psf.py` không có đủ sao) và user không truyền `--deconv-psf-fwhm` → **raise** `deconv_no_psf` (không tự bịa Gaussian).
2. FFT backend không có (pyFFTW thiếu) → scipy.fft; cả hai thiếu → raise.
3. GPU path lỗi → CPU path với reason log (không nuốt exception).
4. Deconv không hội tụ / NaN → trả kết quả clip + telemetry, không im lặng trả bản gốc.
5. Mọi lỗi deconv ghi vào metadata `reason` để GUI hiển thị (pattern `pipeline.py:1345` `rl_deconv`).

## 11. Open questions

| # | Câu hỏi | Bằng chứng cần | Chặn |
|---|---|---|---|
| Q1 | Kernel Moffat vs Gaussian cho Seestar undersampling (FWHM 2-2.5px): có cần kernel oversampled rồi downsample? | synthetic tại đúng sampling; đo FWHM restore | G-D1 freeze |
| Q2 | Noise tương quan (CMOS) có phá vỡ giả định σ hằng số của Wiener không? | đo PS của nền thật M45/NGC7293 | default `sigma_wiener` |
| Q3 | Optimal iterations tự động (residual-flatness) trên frame thật — có khớp stop_criterion=0.002? | F50 subset, đo curves | freeze `iterations` |
| Q4 | Deconv trước/sau drizzle: thứ tự nào bảo toàn flux? | synthetic drizzle 2× + deconv cả 2 thứ tự | order trong pipeline |
| Q5 | Per-channel vs YCbCr-luminance cho màu (Siril SB dùng YCbCr) — màu đúng nhất? | ảnh màu synthetic + star color bảo toàn | color path |
| Q6 | GPU CuPy determinism bitwise với FFT (cuFFT vs FFTW rounding) | parity test | E13 cho deconv |

## References (verified)

- Richardson W.H. 1972, JOSA 62:55 — doi:10.1364/josa.62.000055 [verified]
- Lucy L.B. 1974, AJ 79:745 — doi:10.1086/111605 [verified]
- Starck J.-L., Pantin E., Murtagh F. 2002, PASP 114:1051-1069 — doi:10.1086/342606 [verified]
- Goldstein T., Osher S. 2009, SIAM J Imaging Sci 2(2):323-343 — doi:10.1137/080725891 [verified]
- Getreuer P. 2012, IPOL "Total Variation Deconvolution using Split Bregman" — doi:10.5201/ipol.2012.g-tvdc [verified]
- Dey N. et al. 2006, Microsc Res Tech 69(4):260-266 — doi:10.1002/jemt.20294 [verified]
- Fienup J.R. 1982, Appl Opt 21(15):2758 — doi:10.1364/ao.21.002758 [verified]
- Lebrun M., Buades A., Morel J.-M. 2013, IPOL 3:1-42 — doi:10.5201/ipol.2013.16 [verified]
- Pierazzo N., Facciolo G. 2017, IPOL 7:93-114 — doi:10.5201/ipol.2017.203 [verified]
- Mäkitalo M., Foi A. 2013, IEEE TIP 22(1):91-103 — doi:10.1109/TIP.2012.2202675 [verified, trích trong `anscombe.c:64-66,118-120`]
- Anscombe F.J. 1948, Biometrika 35(3-4):246-254 [verified, trích trong `anscombe.c:139-142`]
- Siril source: `siril-master/src/filters/deconvolution.c:114-179,804-822`; `deconvolve.cpp:29-144`; `deconvolve.hpp:36-346`; `phaseRetrieval.cpp:42-119`; `estimate_kernel.hpp:58-80`; `da3d/DA3D.hpp:15-17`; `nlbayes/call_nlbayes.cpp:54-207`; `nlbayes/NlBayes.cpp:55-130`; `algos/anscombe.c:27-161`; `core/command_def.h` STR_DENOISE.
- AstroStack: `src/astrostack/wavelets.py`; `postprocess.py:751-761,800-825,1100-1158`; `integration/pipeline.py:452-537,1345`; `deconvolution/rl_deconv.py`; `auto_optimize.py:609`; `quality/psf.py:30-128`; `docs/18_DRIZZLE_DENOISE_GATES.md`; `BUILD_PLAN_FROM_SCRATCH.md:54`.

*End of card 36. Chưa sửa file source nào.*
