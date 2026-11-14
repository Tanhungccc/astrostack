# RESEARCH — Alcyone robustness: anti-silent-bug harness + deep-understanding verification (2026-11-08)

- Purpose: research wave 2 theo lo ngại user (silent bug + "chưa hiểu sâu").
  2 subagent song song (A: ML-engineering silent bugs · B: deep-understanding verification).
  Mọi ref verified (arXiv API / OpenAlex / official docs); unverifiable được đánh dấu.
- Predecessor: `RESEARCH_ALCYONE_TRAINING.md`, card 55/56.

---

## 0. Executive summary

1. **Nỗi sợ của user là CÓ CĂN CỨ, không phải tưởng tượng**: PAU (arXiv:2611.05447)
   đo N2V chuẩn — ảnh trông sạch hơn NHƯNG flux-ratio sao mờ `Rf = f_denoised/f_original`
   tụt về **≈0.36** (hệ thống xóa tín hiệu mờ); BM3D có SSIM tốt nhất + background σ
   thấp nhất nhưng vẫn artifact cấu trúc. Kết luận PAU: "global image-quality metrics
   favor overly smooth reconstructions — not optimal for photometry".
2. **Chiến lược = 2 lớp**: (A) harness chống silent bug (bắt lỗi trước khi nó ra số
   đẹp mà sai) + (B) verification battery chứng minh "hiểu" (bắt smoother đội lốt
   denoiser). Cả hai đều thành **gates bắt buộc trước khi Alcyone đụng vào pipeline**.
3. **Top-10 silent bug có xác suất cao nhất cho pipeline ta**: normalization mismatch
   train/infer, silent GPU→CPU fallback (tái phát từ N2V), teacher/student preprocessing
   mismatch, residual miswiring, loss-mask sau reduction, ONNX divergence, tiling seam,
   bf16 NaN, identity/degenerate denoiser, batch>1 GPU bit-diff (đã từng dính).
4. **Bổ sung gates "hiểu sâu" quan trọng nhất**: residual-whiteness + PSF-preservation
   (structure removed vs flattening), null/constant-field controls (giết hallucination
   + bias cộng), OOD shift suite (bắt failure cross-instrument kiểu AstroSURE),
   linearity/scaling probe, flux-ratio distribution (median Rf∈[0.95,1.05] thay vì
   band 0.8–1.2 lỏng), σ₆₈ có mục tiêu tuyệt đối, detection completeness/purity curve.

---

## 1. (A) Silent-bug — taxonomy + harness

### 1.1 Checklist (symptom nếu không check → cơ chế bắt)

| # | Silent bug | Bắt bằng |
|---|---|---|
| 1 | Normalization mismatch train/infer (axis/stats khác; sidecar không load) | contract: sidecar roundtrip identity; shared normalize() 1 nguồn |
| 2 | Silent GPU→CPU fallback (n2v.py:90 `cpu if not cuda`; ORT CPU EP trong list) | raise loud khi thiếu EP; sau create session assert `sess.get_providers()` |
| 3 | Teacher/student preprocessing mismatch (SwinIR cần RGB [0,1] vs ADU crops) | preprocess CHUNG 1 hàm; assert teacher output finite + nonzero |
| 4 | Residual miswiring (cộng residual 2 lần hoặc 0 lần) | golden forward: net zero-init → output≈0 residual; L1(res_out, x_in−x_clean) |
| 5 | Loss-mask sau reduction / sai tensor (weight map anomaly=0) | unit: mask all-zero → loss = 0; mask=1 + residual biết trước → closed-form |
| 6 | ONNX divergence (opset/Resize/NCHW-vs-HWC/eval-mode) | verify=True + torch-vs-ONNX max\|diff\| <1e-5 fp32 (1e-2 bf16); export sau net.eval() |
| 7 | Tiling seam/feather (overlap đủ? weight dương?) | metamorphic: whole-image vs tiled trên uniform-gradient + star-field |
| 8 | bf16 overflow → NaN im lặng | loss/grad-norm finite mỗi step; abort NaN kèm dump; detect_anomaly(check_nan=True) debug |
| 9 | Seed/leakage (aug dính vào val/teacher; crop cache dùng chung split) | golden cùng seed → crop stream identical; disjoint train/val; log seed+version |
| 10 | Checkpoint resume drift (LR schedule/optimizer state không restore) | resume test 100 iters vs single-run so sánh trajectory |
| 11 | Constants flipped (gain/bias/percentile swap) | generator golden: σ/mean/variance đo vs yêu cầu; hash constants vào fingerprint |
| 12 | Target = input (identity denoiser; blind-spot bug) | canary: inject noise biết trước → SNR phải cải thiện; output ≠ input |
| 13 | Dtype/range (uint16 vs float32; nan_to_num im lặng) | assert boundary; đếm NaN trước khi thay, không nuốt |
| 14 | Gradient check | torch.autograd.gradcheck(fast_mode=True) trên 4×4 |
| 15 | Determinism (cuDNN benchmark; seed thiếu trên CUDA) | deterministic_algorithms(True); 2 lần cùng seed → checkpoint hash bằng |
| 16 | SIGFPU / np.errstate | np.errstate(all='raise') trong numpy path + post-hoc finite checks |
| 17 | No-op pipeline path (denoise không được gọi) | canary regression cuối mỗi job: output delta vs input |
| 18 | Batch>1 GPU kernel bit-diff (đã từng dính B>1) | CPU/GPU parity ở batch=8, KHÔNG batch=1 |

### 1.2 References verified
- Sculley et al. 2015 "Hidden Technical Debt in ML Systems" — NeurIPS 2015 (không
  arXiv; **arXiv:1503.04021 là SAI** — đó là paper toán; đúng: papers.nips.cc/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf)
- Breck et al. 2017 "ML Test Score" — IEEE Big Data, DOI 10.1109/BigData.2017.8258038
- Zhang et al. 2020 "Machine Learning Testing: Survey" — IEEE TSE, arXiv:1906.10742
- Pei et al. 2017 DeepXplore — SOSP, arXiv:1705.06640
- Tian et al. 2018 DeepTest — ICSE, arXiv:1708.08559
- PyTorch docs: Reproducibility / ONNX Export (eval-mode, opset, verify) / autograd (gradcheck, detect_anomaly)
- ONNX Runtime docs: Execution Providers (priority-ordered, per-node fallback)
- TinyOOD: [UNVERIFIED] — loại.

### 1.3 Must-have harness (thứ tự ưu tiên)
1. ONNX equivalence gate · 2. telemetry + early-NaN abort · 3. pretrain contract + gradcheck ·
4. inference guards (finite/range/sidecar checksum) · 5. silent-fallback audit + EP assert ·
6. canary-in-loop (1k iters/lần: injection-recovery ≥0.90 @8ADU + 0-phantom).
Should-have: synth golden stats, CPU/GPU parity, determinism hash, normalize contract, tile-seam,
teacher-shared-preprocess. Nice-to-have: DeepXplore/DeepTest-style differential testing.

---

## 2. (B) Deep-understanding — verification

### 2.1 Các paper astro đã validate gì (đều verified)
- **PAU** (2611.05447): Rf ≈0.36 khi chưa fix (faint galaxies 21.5–23); bounded-output
  ELU(α=0.1) → Rf ≈0.98; flux-aware LoRA (paired-difference + photometric-bias loss) →
  σ₆₈ = 0.529, median Rf = 1.031. **Dạy bài: SSIM/background σ không phản ánh photometry**.
- **Astro U-net** (2011.07002): TPR 95.94%, mean flux error 2.26%, SNR gain 1.63×;
  **hallucination thật: hồi phục CR thành sao** cho tới khi Astro-SCRAPPY upstream;
  misalignment 0–4px → flux error ~15% (blurring).
- **Noise2Astro** (2209.07071): flux recovery 98.13% (Poisson)/96.45%; **photometry có
  thể đúng mà morphology hỏng** (R_e underestimate 0.84 — profile radial bias).
- **AstroSURE** (2604.16793): detection-oriented (CDR/FAR) + KL pixel-distribution;
  HST→CFHT transfer giới hạn — "initialization domain phải chia sẻ characteristics".
- **ASTERIS** (2602.17205, abstract-level): +1.0 mag @90% completeness AND purity, giữ
  PSF + photometry — chuẩn detection curves.

### 2.2 Shortcut/artifact evidence
- Perceptual-vs-distortion incompatible: Blau & Michaeli (arXiv:1711.06077); SRGAN
  (arXiv:1609.04802) — MSE → PSNR cao nhưng mất high-frequency. Denoiser train dưới
  pixel loss ĐƯỢC THƯỞNG cho smoothing.
- Hallucination: Index (arXiv:2407.12780, medical); Real-ESRGAN ringing/overshoot
  (2107.10833); Astro U-net CR-as-star = hallucination astro cụ thể.
- Shortcut/texture bias: Geirhos (arXiv:1811.12231 / 2004.07780).
- Instability/OOD: Antun et al. (arXiv:1902.05300) — learned reconstruction unstable,
  perturbation nhỏ → artifact nặng, small structures bị bỏ.
- Small U-Net (1.1M, RF 64–96px) = local statistical operator, KHÔNG tự nhiên physics
  → **physics preservation phải được chứng minh bằng probing, không được giả định**.

### 2.3 Probing feasible (budget nhỏ)
- Black-box occlusion/RISE (Zeiler & Fergus 1311.2901; RISE 1806.07421) trên scalar
  probes (aperture flux, ring SNR, background σ) — rẻ, N forward passes.
- Gradient saliency: chỉ secondary (Adebayo 1810.03292: saliency có thể độc lập model).
- Statistical probes: error-vs-SNR curve, PSF FWHM pre/post, residual whiteness
  (autocorrelation), power-spectrum, background σ, KL pixel-distribution.

### 2.4 OOD / shift strategy
Synthesize từ forward model: (a) background gradient 0.5–5 ADU/px, (b) FWHM 2.4→4.5
+ β change, (c) gain ×0.8–1.5, (d) hot-pixel density ×2–5, (e) vignetting rim,
(f) sub-pixel misalignment 0–3px (precedent Astro U-net), (g) bias floor shift.
Acceptance: mọi recovery gate giữ nguyên (không chỉ "degrade gracefully").
Không bao giờ denoise sau background extraction; validate trên master đã stack (noise
tương quan = đúng vùng PAU cảnh báo). Cross-field M45 = bắt buộc trước ship.

### 2.5 Verification battery (bảng)
| # | Test | Method | Pass |
|---|---|---|---|
| i | Null-input hallucination | zero/constant-offset input | output mean ≈ input; không structure ≥3σ |
| ii | Constant-field preservation | flat field μ | output mean trong 1σ_noise; residual gradient ≤1σ |
| iii | Faint recovery monotonic | inject 8/16/32/64 ADU | recovery tăng đơn điệu; ≥0.90 @8ADU |
| iv | PSF preservation | FWHM fit pre/post (>5σ stars) | \|ΔFWHM\| ≤2% |
| v | Residual whiteness | autocorrelation (input−output) sky patch | trong 2σ white-noise null, lags 1–8px |
| vi | Background σ | sky σ pre/post | ≤+10% |
| vii | Linearity/scaling | 20× brighter synthetic | relative recovery lệch ≤5% |
| viii | Cross-frame consistency | F50 split A/B → flux-difference | σ₆₈ ≤ baseline N2V (absolute target) |
| ix | Hard-negative 0-FP | inject CR/trail/hot pixel (GT masks) | 0 phantom trong masked regions |
| x | No haze | empty-sky mean pre/post | Δmean ≤1σ; median Rf ∈[0.95,1.05] |
| xi | Detection curve | SExtractor CDR @ FAR≤1% | báo cáo (chuẩn ASTERIS/AstroSURE) |

### 2.6 Các gate hiện tại CÒN THIẾU (xếp theo quan trọng)
1. v + iv (whiteness + PSF) — trả lời trực tiếp "structure removed vs flattening".
2. i + ii (null/constant) — rẻ nhất, giết hallucination + additive-bias.
3. OOD shift suite — gate duy nhất bắt được failure kiểu AstroSURE.
4. vii linearity — bắt model scale photometry theo input.
5. Flux-ratio distribution (median Rf∈[0.95,1.05] + faint-tail) thay vì band lỏng.
6. σ₆₈ absolute target (không chỉ "report").
7. Detection completeness/purity curve.

---

## 3. Nguồn verified (bổ sung vào digest trước)
PAU 2611.05447 · ASTERIS 2602.17205 · AstroSURE 2604.16793 · Astro U-net 2011.07002 ·
Noise2Astro 2209.07071 · Blau&Michaeli 1711.06077 · SRGAN 1609.04802 ·
Real-ESRGAN 2107.10833 · Hallucination Index 2407.12780 · Geirhos 1811.12231/2004.07780 ·
Antun 1902.05300 · Zeiler&Fergus 1311.2901 · RISE 1806.07421 · Adebayo 1810.03292 ·
Sculley (NeurIPS 2015, nips.cc) · Breck (IEEE BigData 2017, DOI) · ML Testing survey 1906.10742 ·
DeepXplore 1705.06640 · DeepTest 1708.08559 · PyTorch/ONNX docs.

---

## 4. Hệ quả lên kế hoạch Alcyone
1. **Thứ tự build thay đổi**: harness gates (phần must-have) build SONG SONG với
   `synth_noise.py`, không phải sau; không train trước khi contract tests xanh.
2. **Card 56 rev 2**: bổ sung §2.6 verification design, §8 expanded gates (i–xi),
   Q9–Q11.
3. **Cấm xem PSNR/SSIM như bằng chứng** — photometric diagnostics là duy nhất.
4. Determinism + seed logging + checkpoint hash thành hợp đồng train (như determinism
   stack vốn đã là hợp đồng).
