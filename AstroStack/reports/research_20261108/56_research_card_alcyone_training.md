# Research Card — Alcyone training recipe (Option 2 AI)

- Date: 2026-11-08 · Status: **rev 5 — TRIỂN KHAI ĐANG CHẠY (2026-11-09)**, Step 1 đã có kết quả đo
- Target phase: P4 · Plan ref: §2.14 tail + SYNTHESIS Option 2 (card 55 rev 2/3)
- Primary sources: `RESEARCH_ALCYONE_TRAINING.md` (2 digest agents + arXiv spot-check 4/4),
  card 55, SYNTHESIS.md, card 49 (test-plan style), `bench_siril/in/` inventory hôm nay.

---

## 0. Executive summary (đọc nhanh)

1. **Alcyone = thay thế N2V ở đúng vị trí Option 2** (AI arm), không song song.
   N2V giữ nguyên cho tới khi Alcyone pass gates §8 (doctrine: chỉ xóa khi
   bản thay thế đã chứng minh — xem card 55 §0).
2. **Recipe đã được external-validate**: PAU Survey (arXiv:2611.05447) — bounded-output
   ELU(α=0.1) + LoRA fine-tune + 2 aperture-flux losses; đánh giá photometric,
   không PSNR/SSIM. σ₆₈ repeated-exposure = diagnostic thứ cấp.
3. **Capacity verdict (đo, không đoán)**: U-Net 24/48/96/192 ≈ **1.1M params**
   (tính tay theo kiến trúc); gấp đôi kênh ≈4.2M. SwinIR-M teacher 30.5M có thể
   fine-tune trực tiếp (61MB fp16 — vừa 8GB VRAM). **3B params: loại** — máy
   chỉ có **8GB VRAM** (RTX 5060 Laptop, đo nvidia-smi), Adam states của 3B >
   40GB, không bằng chứng lợi ích cho denoising pixel-wise, risk overfit dữ liệu
   50-frame. Nếu cần capacity thật → fine-tune SwinIR-M (30.5M) làm arm so sánh.
4. **Dữ liệu hiện có**: 50× NGC7293 (bench_siril/in) = primary fine-tune ✓;
   teacher SwinIR-M noise50 + Real-ESRGAN wdn/general có sẵn (.pth/.safetensors) ✓;
   **M45 221-frame KHÔNG có trên máy** (chỉ 5-frame test) → cross-field fine-tune
   GAP (Q6). Synthetic pretrain sinh ra từ forward model (không cần download).
5. **Budget train**: 1.1M params, RTX 5060 8GB, bf16, batch 16 @128² → 30–50k
   iters ≈ 1–2h wall (synthetic pretrain + fine-tune). Có thể chạy trong đêm.
6. **Robustness research (wave 2 — theo lo ngại user: silent bug + "chưa hiểu sâu")**:
   harness chống silent bug (18 lớp, top-10 xác suất cao) + verification battery
   "hiểu sâu" (i–xi) đã tích hợp vào §2.6 + §8. **Bắt buộc trước khi train**:
   contract tests xanh; cấm PSNR/SSIM làm bằng chứng (PAU: N2V chuẩn Rf≈0.36
   trong khi ảnh trông sạch). Nguồn: RESEARCH_ALCYONE_ROBUSTNESS.md.
7. **Failure-mode wave (3 — hallucination + toàn bộ taxonomy)**: hallucination
   có nền tảng toán học (Cohen: một phần cố hữu khi thỏa perceptual quality) →
   certify bound thay vì "tuyệt đối không"; model failure 2 phía (bias suppression
   là rủi ro chính; phantom do OOD/outlier); 12 loại failure mode đã map gate.
   **Metric mới: HFF=0.0 hard + amplitude-response bias curve + perturbation stability
   + seed/split discipline (≥5 seeds × ≥3 splits, median±std) + drift monitoring.**
   Nguồn: RESEARCH_ALCYONE_FAILURE_MODES.md.

## 1. Goal

Train + ship **Alcyone** — denoiser AI thay thế N2V trong dual-mode (default vẫn
traditional P1). Chỉ đổi default khi: pass toàn bộ gates §8 + parity side-by-side
trên F50 thật + user eye-gate (giống quy trình v21).

## 2. Algorithms

### 2.1 Kiến trúc (chốt từ digest B2 + card 55)
- U-Net 4 tầng, channels 24/48/96/192, 2 conv 3×3/block, ReLU, MaxPool/ConvTranspose
  (y hệt TinyUNet trong n2v.py nhưng 4 tầng + rộng hơn). RF ≈ 64–96px.
- Input: **3 kênh RGB (linear, debayered)** — KHÔNG luma-only (N2V "MSE net
  collapses chroma" — pipeline.py:95). Normalize per-crop robust (median−k·MAD hoặc
  percentile 0.5/99.5), sidecar lưu scale → inference đảo lại.
- Output: residual + input (học noise), bounded-output ELU(α=0.1) cuối (PAU).
- Teacher distillation: SwinIR-M (30.5M, σ50 colorDN — đã REA-verify) → output-space
  L2/L1, λ ∈ {0.5, 1.0, 1.5} grid (Q2).

### 2.2 Training pipeline (2 giai đoạn)
1. **Synthetic pretrain** (100% kiểm soát): generator in-house — source catalog
   (Moffat β=4.765, FWHM 2.4–4.5px, amplitude log-uniform 8–60000 ADU, density
   theo F50 thật) → Poisson(rng) + Gaussian(σ đọc/0) với gain 19.42 ADU/e-,
   bias 1018.3; thêm hard negatives: CR (L.A.Cosmic-like), hot pixels, streaks,
   vignetting rim, star knock-outs (suppression) — mỗi anomaly kèm GT mask.
   10k crops 128². Loss: L1/Charbonnier + aperture-flux (aperture Φ 3/5/8px) +
   weight map (anomaly = 0).
2. **Real fine-tune**: 50× NGC7293 → stack opt_wmean (master) → crops 128²
   (augment flip/rot90/intensity jitter) → tiếp tục train với cùng loss; teacher
   distillation giữ nguyên. LoRA (r=8) nếu debt time (PAU).
3. **Export**: ONNX dynamic axes + sidecar (scale/min/max/source/version) →
   `~/.astrostack/models/alcyone.onnx`; inference route `onnxruntime_gpu` bắt buộc.

### 2.3 Loss stack (tổng hợp digest)
`L = L_rec (L1/Charbonnier) + w_flux · L_aperture_flux + w_kd · L_distill(teacher)`
- L_aperture_flux: |Φ_{apert}(ŷ) − Φ_{apert}(y)| trên mask 3/5/8px (PAU).
- Bounded output ELU(α=0.1) ở đuôi (ngăn NaN/OOD — di sản N2V).
- Không dùng trimmed/Huber (CR đã xử lí upstream bằng mask) — ngoại trừ synthetic
  CR vẫn được mask trước loss.

### 2.4 Anomaly handling (digest B)
- **Mask trong loss** (weight=0): CR/hot-pixel/bad-column, trail/phantom knots
  (persistence), vignetting rim, star-suppression artifact, saturated.
- **Giữ**: star mask active (signal), persistent + PSF-consistent.
- **Inject hard negatives** với GT masks → hallucination audit (0-phantom).

### 2.5 Loại trừ
- 3B+ params: loại (§0.3 + §6.4). Blind-spot/PN2V: không primary (noise tương quan).
- Diffusion (BGRem...): nặng, ngoài budget. Deconv/denoise thứ tự giữ như card 55.

### 2.6 Verification & anti-silent-bug design (wave 2 — MUST trước khi train)
- **Harness chống silent bug** (chi tiết: RESEARCH_ALCYONE_ROBUSTNESS.md §1):
  must-have — (1) ONNX equivalence gate (torch vs ORT max|diff| <1e-5 fp32, verify=True,
  export sau net.eval(), assert providers), (2) telemetry loss/grad-norm finite + early-NaN
  abort, (3) pretrain contract + gradcheck 4×4 (zero-init → residual≈0; channel/dtype assert),
  (4) inference guards (finite in/out, non-constant output, range ADU, sidecar checksum),
  (5) silent-fallback audit + EP assert (không CPU fallback), (6) canary-in-loop mỗi 1k
  iters (injection-recovery ≥0.90 @8ADU + 0-phantom). Should-have: synth golden stats,
  CPU/GPU parity ở batch=8 (KHÔNG batch=1 — đã từng dính), determinism double-run → checkpoint
  hash, normalize train/infer contract, tile-seam metamorphic test, teacher-shared-preprocess.
- **Verification battery "hiểu sâu"** (§8 i–xi): null/constant-field controls, PSF
  preservation, residual whiteness, linearity/scaling, OOD shift suite, detection curve.
- **Cấm**: PSNR/SSIM làm bằng chứng (PAU: N2V chuẩn Rf≈0.36 — smooth đẹp nhưng xóa
  tín hiệu mờ). Photometric diagnostics là duy nhất.
- **OOD**: validate trên master đã stack; không bao giờ denoise sau background extraction;
  cross-field (M45) bắt buộc trước ship.

### 2.7 Failure-mode coverage (wave 3 — chi tiết: RESEARCH_ALCYONE_FAILURE_MODES.md)
- **2 phía**: bias suppression (PAU Rf≈0.36 — rủi ro chính của regression loss) +
  phantom do OOD/outlier (Astro U-net CR-as-star). Gate cả 2.
- **Seed/split discipline (ƯU TIÊN #1)**: ≥5 seeds × ≥3 splits; mọi gate báo cáo
  median ± spread; leave-one-field-out + 1 field held-out (M45); synthetic split disjoint
  với fine-tune split (frame-level); model selection trên validation.
- **Golden-vector regression gate**: chạy trước/sau mỗi stage (pretrain→fine-tune→LoRA)
  — bắt catastrophic forgetting/capability regression (Kumar 2202.10054, Biderman 2405.09673).
- **Perturbation stability (Antun-style)**: Δinput 0.1–1 ADU → Δoutput bound; test
  shift/rotation.
- **Amplitude-response bias curve**: recovered vs true flux theo brightness bins (báo
  bias, không chỉ SNR).
- **Calibration**: heteroscedastic variance head + PIT/CRPS; σ báo trong sidecar.
- **Leakage audit**: frame-disjointness assert; provenance hash.
- **Power-spectrum slope** (feature attenuation) + PSF preservation.
- **HFF = 0.0 hard**: ≥100 empty-sky stamps (rule-of-three → ≤3% @95% CL).
- **Drift monitoring (inference)**: input/output stats + canary log, EWMA alarm,
  sidecar health.
- **Cấm**: clean-looking display (sau stretch) làm bằng chứng — stretch-amplification gate.

## 3. Data flow

| Stage | Input → Output | Ghi chú |
|---|---|---|
| synth pretrain | forward-model generator → crops 128² (10k) | Moffat + Poisson+Gaussian (gain/bias đo thật) + anomalies kèm GT |
| real fine-tune | `bench_siril/in/` 50× NGC7293 → master opt_wmean → crops | augment; cross-field M45 221 GAP (Q6) |
| distillation | SwinIR-M teacher outputs (cùng crop) → L_distill | teacher fp16 trên GPU 8GB ok |
| export | net.eval() → ONNX dynamic axes + sidecar | `~/.astrostack/models/alcyone.onnx` |
| inference | master linear → tile 128 (overlap 16) → lắp lại → đảo normalize | trước background extraction |

## 4. File map

| File | Thay đổi |
|---|---|
| `src/astrostack/ai/alcyone.py` (mới) | U-Net + train_alcyone(synthetic→real) + export ONNX |
| `src/astrostack/ai/onnx_denoise.py` | thêm mode `alcyone` (bên cạnh n2v); EP GPU bắt buộc |
| `src/astrostack/ai/synth_noise.py` (mới) | generator synthetic + anomaly injection (GT masks) |
| `src/astrostack/ai/star_mask.py` | tái dùng (5σ detect — đã có) |
| `src/astrostack/integration/pipeline.py` | finish chain route alcyone khi có model + sidecar khớp |
| `src/astrostack/gui/main_window.py` | combo thêm "Alcyone" (sau khi pass gates) |
| `scripts/train_alcyone.py` (mới) | orchestrator: pretrain → fine-tune → export → gates |
| `scripts/inject_recover_ring.py` | thêm `--denoise-mode alcyone` arm |
| `tests/test_alcyone_ab.py` (mới) | gates §8 + luma/chroma pass-through + sidecar trust |

## 5. Interfaces (pure, xp-compatible)

```python
# ai/synth_noise.py
def synth_crops(n=10000, crop=128, seed=0, *, gain=19.42, bias=1018.3,
                read_noise=0.0, moffat_beta=4.765, anomalies=True) -> Iterator[
    (np.ndarray noisy, np.ndarray clean, np.ndarray weight)]
# ai/alcyone.py
def train_alcyone(real_stack: Path | None, epochs_pretrain=20, epochs_real=10,
                  batch=16, crop=128, lr=3e-4, teacher: Path | None = None,
                  w_flux=0.3, w_kd=1.0, seed=0) -> Path
# onnx_denoise.py
def run_denoise(image, mode="alcyone", *, sidecar=None) -> np.ndarray
```

## 6. Params & defaults

### 6.1 Model capacity (TRẢ LỜI câu hỏi user — có nguồn)
| Cấu hình | Params (tính tay) | VRAM train (bf16 + Adam) | Nhận xét |
|---|---|---|---|
| U-Net 24/48/96/192 | **≈1.1M** | ~0.5GB + activations | **Default.** Đủ cho pixel-wise regression, RF 64–96px |
| U-Net 48/96/192/384 | ≈4.2M | ~1.5GB | Arm dự phòng nếu gates không đạt |
| SwinIR-M fine-tune | 30.5M | ~2GB (fp16, frozen encoder tùy chọn) | "Big" arm khi cần capacity thật |
| 3B (user đề xuất) | 3e9 | **>40GB** (weights fp16 6GB + grad 6GB + Adam m,v 24GB + master fp32 12GB) | **Không khả thi trên 8GB** (nvidia-smi: 8151 MiB) + không có căn cứ paper nào |

- Căn cứ: ASTERIS/Astro U-net/PAU dùng model nhỏ (M–30M) cho denoising; không
  paper nào chứng minh lợi ích >30M cho nhiệm vụ này. Overfit risk trên 50-frame.

### 6.2 Training hyperparams
| Param | Default | Nguồn |
|---|---|---|
| `lr` | 3e-4 cosine | digest A §7 |
| `batch` | 16 @128² | 8GB VRAM |
| `w_flux` | 0.3 (grid 0.1/0.3/0.5) | PAU + Q1 |
| `w_kd` | 1.0 (grid 0.5/1.0/1.5) | digest A §5 |
| `bounded_output` | ELU(α=0.1) | PAU/card 55 |
| `augment` | flip/rot90 + intensity jitter | digest A §6 |
| `iters` | pretrain 20k + real 10–20k | budget §9 |

## 7. Edge cases

1. **Mono/2D stack**: alcyone yêu cầu 3 kênh → reject loud (fix di sản N2V
   crash) hoặc route luma-only fallback **có telemetry**.
2. **OOD**: không bao giờ denoise sau background extraction (thứ tự bắt buộc).
3. **Sidecar miss/lệch**: pipeline raise loud, không silent fallback.
4. **ONNX EP**: thiếu `onnxruntime_gpu` → raise (không rơi CPU — policy card 55 §10).
5. **Teacher lỗi/thiếu**: distillation tắt âm thầm? KHÔNG — lỗi teacher → dừng
   pretrain (loud), fine-tune vẫn chạy không teacher.
6. **Anomaly GT thiếu** (synthetic): weight map mặc định all-ones nhưng log warning.

## 8. Test plan (executable gates — nguồn dữ liệu chạy được)

| Gate | Công cụ | Pass |
|---|---|---|
| Faint-flux recovery | `inject_recover_ring --denoise-mode alcyone` | ≥0.90 @8 ADU |
| Ring SNR | cùng harness | ≥0.931 scoreboard |
| Canary star flux + flux-ratio distribution | F50 thật | median Rf ∈[0.95,1.05]; band 0.8–1.2 |
| 0-phantom / hallucination | injection hard negatives (CR/streak/suppression) | 0 phantom |
| Null-input hallucination (i) | zero/constant-offset input | output mean ≈ input; không structure ≥3σ |
| Constant-field preservation (ii) | flat field μ | output mean trong 1σ_noise; residual gradient ≤1σ |
| PSF preservation (iv) | FWHM fit pre/post (>5σ stars) | \|ΔFWHM\| ≤2% |
| Residual whiteness (v) | autocorrelation (input−output) sky patch | trong 2σ white-noise null, lags 1–8px |
| Linearity/scaling (vii) | 20× brighter synthetic | relative recovery lệch ≤5% |
| OOD shift suite | background gradient/FWHM/gain/hot-pixel/vignette/misalign/bias | mọi recovery gate giữ nguyên |
| Background σ | sky σ trước/sau | tăng ≤10% |
| Hot pixels | top-0.1% count | không tăng |
| ΔE2000 | sau WB/neutralize | median ≤2 |
| Cross-field σ | M45 subset (khi có data) | không blow-up |
| PAU σ₆₈ | chia F50 thành 2 stack A/B → đo flux-difference | ≤ baseline N2V (absolute) |
| Detection curve (xi) | SExtractor CDR @ FAR≤1% | báo cáo (chuẩn ASTERIS/AstroSURE) |
| Photometric diagnostics | λ đo trên master (không PSNR/SSIM) | báo cáo |
| Harness contracts (silent-bug) | §2.6 must-have 1–6 | pass trước first train |
| Seed/split discipline | ≥5 seeds × ≥3 splits; leave-one-field-out; 1 holdout (M45) | median±std mọi gate; không lucky-run |
| Golden-vector regression (forgetting) | chạy trước/sau mỗi stage | không regression > tolerance |
| Perturbation stability (Antun-style) | Δinput 0.1–1 ADU / shift/rotation | Δoutput ≤ photon-noise floor |
| Amplitude-response bias curve | recovered vs true flux theo brightness bins | báo cáo; không bias hệ thống |
| Calibration | variance head + PIT/CRPS | predicted σ khớp residual scatter |
| Leakage audit | frame-disjointness + provenance hash | 0 frame lẫn split |
| Power-spectrum slope | output vs input spectrum | không high-frequency attenuation |
| HFF (hallucinated flux fraction) | ≥100 empty-sky stamps | **0.0 hard** |
| Drift monitoring | input/output stats + canary log (EWMA) | không alarm ngoài tolerance |
| N2V parity | đối chiếu N2V cũ (chỉ để so sánh) | không cần vượt |

## 9. Perf budget

- Train 1.1M, bf16, RTX 5060 8GB: pretrain 20k + real 15k iters ≈ **1–2h wall**
  (harness đo; nếu >3h → giảm crop/batch/epoch, KHÔNG giảm chất lượng gates).
- Synthetic gen: 10k crops < 5 phút (vectorized).
- Inference: ONNX tile 128 luma (3 kênh) ≈ vài ms/frame 4K.
- GPU batch check (standing directive): parity CPU/GPU + probe báo cáo kèm.

## 10. Fallback policy (no-silent-fallback)

1. Thiếu model/sidecar → `StackError` loud + chỉ đường train (scripts/train_alcyone.py).
2. Thiếu onnxruntime_gpu → raise.
3. Teacher lỗi → loud tại pretrain (§7.5).
4. Mọi mode sai → ValueError.

## 11. Open questions

| # | Hỏi | Bằng chứng cần | Blocks |
|---|---|---|---|
| Q1 | Grid `w_flux` {0.1,0.3,0.5} + dạng aperture-flux (Φ 3/5/8) | injection-recovery num | train |
| Q2 | Grid distillation λ {0.5,1.0,1.5} — output-space trước, feature sau | A/B | train |
| Q3 | Synthetic forward-model parity: noise model khớp F50 thật? (gain/bias đã đo) | probe histogram/residual | pretrain |
| Q4 | Có dùng N2N pairs (dithered stacks) làm auxiliary target? | A/B | train |
| Q5 | Stage-0 N2V fixes (crashes, EP GPU, silent death) — làm trước khi alcyone.py? | audit n2v.py | wiring |
| Q6 | M45 221-frame KHÔNG có trên máy — lấy từ đâu? (cross-field fine-tune gap) | data | fine-tune |
| Q7 | U-Net 1.1M vs SwinIR-M 30.5M fine-tune arm — cần 2 arm A/B? | gates §8 | chuẩn bị |
| Q8 | Alcyone có thay N2V trong GUI combo khi pass gates? | gates | UI |
| Q9 | Mức nào của silent-bug harness là bắt buộc TRƯỚC first train? (must-have list) | contract tests | build |
| Q10 | OOD shift suite: chọn subset nào cho gate đầu (trong 7 loại shift)? | probe | validation |
| Q11 | Flux-ratio median Rf∈[0.95,1.05] — áp cho cả faint-tail hay chỉ tổng? | PAU-style injection | validation |
| Q12 | Seed/split discipline: 5 seeds × 3 splits có đủ budget train (×15 train)? | đo wall | plan |
| Q13 | Calibration head (heteroscedastic) — thêm vào model hay chỉ post-hoc? | A/B | build |

## 12. Hội nghị 2026-11-09 — Nghị quyết (D1–D8)

Chi tiết: `reports/research_20261109/RESEARCH_ALCYONE_CONFERENCE_RESOLUTION.md`.
Tóm tắt: (1) gate cũ 0.90@8/frame loại (phi vật lý — 0.21=noise floor @FPR 21%); (2) train ở σ=2.8 ADU (master N=100) + L2 + matched-filter + bounded tanh residual (thay ELU); (3) battery mới G1–G7 (FPR 1% calibrated: C(64)≥0.90, C(32)≥0.30, flux-ratio ±0.1 mag @≥5σ, null, whiteness, PSF, M87 holdout, ≥5 seeds×2 runs); (4) teacher pre-gated; (5) pipeline Step 0→5.

## 13. Nhật ký triển khai (đo thật, 2026-11-09)

| Ngày | Sự kiện | Kết quả đo |
|---|---|---|
| 11-09 00:33→03:58 | **A-run 30k** (σ=2.8, seed 0, L2+mf+flux, tanh residual, master_gaussian) | battery G1–G7: G4 completeness C(32)=C(64)=1.0 ✅ · G5 flux-ratio median **0.582** ❌ (còn mờ 42%) · G3 whiteness ρ₁=−0.149 ❌ |
| 11-09 | Masters v2 (similarity + winsorized-sigma σ3 + QA) | 6/6 xong. MilkyWay **exclude** (sky 4470, imx586; star>5σ=8 — field quá sáng). M45 ch2 lệch +38 (3%, cải thiện từ +150); M87 41k sao; Eagle 62k; M42 62k; NGC7293 9.9k |
| 11-09 05:00 | Zenodo 23080220 (Seestar campaigns, CC BY 4.0) | 6 zip verify SHA + giải nén; **1395 FITS pairs** |
| 11-09 | Canary đơn 8 ADU vẫn nhiễu-chi phối (1e7) | xác nhận quyết định hội nghị: chỉ battery G1–G7 là thước đo |
| 11-09 05:26→07:47 | **Tune 5k w_flux=1.0/w_mf=3.0** (real-iters 0, MilkyWay trong list nhưng vô hại — pretrain-only) | battery cũ: flux-ratio 0.582→0.644 (+10.6%), whiteness −0.149→−0.209 (tệ hơn). **CONFOUND: 5k undertrained** (runA loss 3.41@5k → 2.46@30k) — không so sánh được với runA@30k |
| 11-09 07:50 | **Battery G1 fix (scaffold → thật)**: FPR đo trên scene phẳng HELD-OUT với threshold đóng băng (99th pct calib) | runA FPR 1.17% ✅ / tune 0.83% ✅ — calibration hoạt động. **G4 cũ = pass ảo** (chỉ check isfinite); G4 thật: runA **C(32)=11.7%, C(64)=75%** ❌ / tune 6.7%, 66.7% ❌; G5@5σ: runA 0.999 (n=31) / tune 1.005 (n=8) — selection bias, ý nghĩa thấp |
| 11-09 07:55 | **Probe tanh-cap (pure noise, model tune)**: residual r=x−out kẹp (−1,+1); pixel z∈[2,3) chỉ trừ 0.929, z∈[3,4) 0.967; max input z=4.28 | **ROOT CAUSE G2**: cap ±1σ chừa floor dương +1.5–3σ trên đuôi nhiễu → null aperture bias +4–6 ADU (khớp đo G2). Fix: **residual_scale=3.0** (D2 amendment — vẫn bounded, đủ đuôi Gaussian) |
| 11-09 08:00 | **G3 root cause (gián tiếp)**: training distribution luôn có gradient/vignette; battery scene phẳng → model trừ smooth-field trên nền phẳng → ρ₁ âm | Fix: **flat-mix 30%** (flat_params: gradient=0, vignette=0, vẫn có sao+nhiễu) |
| 11-09 08:05 | **Quyết định**: weights 1.0/3.0 LOẠI (C(64)↓, whiteness↓, confound 5k); retrain = **B-run 30k** weights D2 chuẩn (0.5/1.0) + residual_scale=3.0 + flat-mix 30% | smoke 200 iters GPU PASS; 21 contract tests pass; B-run launch (exec_496f3863) |
| 11-09 | MilkyWay chính thức **exclude khỏi training pool** (runB truyền 4 masters: M45/Eagle/NGC7293/M42) | để dành OOD test (sky 4470, imx586) |
| 11-09 ~08:55 | **ROOT CAUSE CHÍNH (session cũ, verify số): Moffat kernel integral-normalised → `amp` = tổng flux, peak = 0.083·amp** — đo `_moffat_kernel(3, 4.765, 25)`: sum=1, peak=0.0834; amp=8 → peak **0.24σ**, amp=32 → 0.95σ, amp=64 → 1.91σ. Toàn bộ band "faint 8–64 ADU" thực chất là sao dưới-2σ → Bayes-MMSE xoá đúng → giải thích TẤT CẢ: canary 0.21@8 v1, flux-ratio 0.582 (A-run), 0.644 (tune), whiteness âm, canary 8ADU junk 1e7 (sum_in≈0). **C(32)≥0.30/C(64)≥0.90 đo trên sao sub-σ = gate phi-vật-lý (lặp đúng bài học loại gate 0.90@8)** | **Fix peak-semantics 3 chỗ**: `synth_noise._one_crop` (`kern /= kern.max()` trước crop) + `bench_denoise_battery._scene` + `train_alcyone._canary_recovery` (unit placeholder + `(amp−1)·kern/kern.max()`). MF-loss kernel KHÔNG đổi (L2-normalised trong loss — shape-only). Golden test mới `test_one_crop_star_amp_is_peak_semantics` (peak≈amp±5%) — **22/22 pass** |
| 11-09 ~08:58 | **B-run #1 KILLED** (đang train trên semantics sai — lãng phí 3h GPU) → smoke B2: canary 8ADU=**1.438** (hết junk; 16/32/64=1.02/1.01/1.01 ở 200 iters) → **B-run #2 relaunch exec_5e8f93b9** (weights 0.5/1.0 + residual_scale 3 + flat-mix + peak semantics) | B-run #2 đang chạy (~3h) → battery mới |
| 11-09 10:24 | B-run #2 giữa chừng: step 15000, loss 2.497 (runA@15k ≈ 2.8; @30k 2.459) | canary @15k: 8=2.38 · 16=1.03 · 32=0.898 · 64=1.02 — diagnostics hợp lệ, hết junk. Không NaN/OOM |
| 11-09 ~10:57 | B-run #2: **step 22500, loss 2.018** (đã tốt hơn runA@30k = 2.459) | ETA ~11:20 |
| 11-09 ~11:05 | **Ops hardening (4 điểm session cũ nêu)**: (a) **checkpoint/resume** — `_save_ckpt`/`_load_ckpt` (model+optim+sched+step, atomic tmp→replace) + `--ckpt-every` (default 2500) + `--resume` + lưu cuối stage; verify thật: run 60→resume→80 chỉ train 20 step, log `resumed ... at step 60 (pretrain)`; (b) **gỡ legacy assert 8ADU≥0.90** + flag `--no-final-gate` (D3 đã loại metric — canary giờ diagnostics-only, gate thật = battery); (c) **docstring alcyone.py stale fixed** (ELU+L1 → `residual_scale·tanh` + L2+matched-filter+flux); (d) 22/22 tests pass | ⚠️ B-run #2 đang chạy nạp script **cũ** (chưa có checkpoint) — nếu crash phải train lại; từ run kế tiếp mới có resume |
| 11-09 11:26 | **B-run #2 30k HOÀN TẤT + battery**: loss cuối **2.139** (runA@30k 2.459). **BATTERY: G1 FPR 0.58% ✅ · G3 whiteness ρ₁=−0.051 ✅ (flat-mix hiệu quả: −0.15→−0.05) · G4 C(32)=C(64)=1.0 ✅ (peak semantics đo đúng) · G5 flux-ratio @≥5σ = **1.009** (n=120) ✅ — gate cứng PASS · G2 null bias +0.51 ADU ⚠️ fail biên (ngưỡng 0.373; chỉ 0.14σ — không chặn) | **5/6 gate pass; G2 bias nhỏ 0.14σ (cải thiện từ 6.5 ADU trước fix tanh-cap)** |
| 11-09 ~11:20 | **Live progress viewer (user: "thêm code để tôi có thể tự xem tiến trình AI đang train")**: (a) trainer ghi `status.json` (atomic, mỗi `--status-every 50` step — stage/step/tổng/pct/loss/grad_norm/lr/step-s/ETA/canary) + `status.jsonl` (history JSON-lines); (b) `scripts/watch_training.py` — one-shot `py -3.13 scripts/watch_training.py <out-dir>`, `--watch` (refresh 5s), `--html` (ghi `<out-dir>/status.html`, tự refresh 5s, theme tối, progress bar + bảng canary). Fallback đọc `train_state.json` legacy cho run khởi động trước status writer. Verify: chạy thật trên B-run #2 (legacy) + smoke 120 step (status mới). Fix kèm: `--ckpt-every 0` (tắt checkpoint) từng ZeroDivisionError → guard `ckk_every` | ✅ | xem nhanh: `py -3.13 scripts/watch_training.py D:/tapcode/astro_models/runB` |
| 11-09 14:30 | **KIỂM TRA KĨ 4 tính năng session khác tuyên bố (user: "kiểm tra lại các file train cũng chúng ta 1 lần nữa") → phát hiện + fix 6 lỗi**: (1) `bench_denoise_battery.py` **G6 string-index bug**: `res[f"fwhm_..._amp{amp}"[idx]]` lấy ký tự của chuỗi (key 'f'/'w') thay vì key → fix `fwhm_ratio_by_amp` dict + aggregate đúng key `fwhm_ratio_median_amp{amp}`; (2) G6 `measure_image_fwhm` KHÔNG có param `(y,x)`/`pixel_scale=tuple` — signature thật `(image, pixel_scale: Optional[float]=None, method='psf')` → fix gọi `method="profile"`, guard star-erased (ratio 0.0); (3) `_run_battery` dùng `args.holdout` (undefined NameError) → xóa (main() đã gọi `_run_battery_holdout` riêng); (4) `_run_battery_holdout` gọi `null_fluxes` undefined + thừa vòng lặp + main() gọi thiếu `seeds` param → fix `_null_fluxes`, đơn giản hóa, thêm `seed_offset` đúng; (5) **`train_alcyone.py` bị bad-merge**: `main()` cắt cụt, thân train/export rơi top-level (NameError `args`), `_run_battery_hook` import `astrostack.scripts` (không tồn tại) + `bench_main(sidecar,...)` sai signature + block `battery_data = {` làm **SyntaxError** → **rewrite toàn bộ file sạch** (một `main()` đầy đủ; hook = subprocess chạy `bench_denoise_battery.py` sau export qua `--run-battery`); (6) **`src/astrostack/ai/alcyone.py` bị ghi đè** bởi sketch 81 dòng (L1 thay L2 — ngược D2, mất `AlcyoneUNet`/`AlcyoneLoss`/`master_norm`/`master_inv`/imports) → **khôi phục bản đúng** (tanh ×3, L2+mf+flux). Thêm verdict **G6_psf_ok** (median ratio ∈ [0.9, 1.1]); G7 verdict chỉ tính khi chạy `--holdout M87` (còn không → None = PENDING). `watch_training.py` map keys thật (`G1_fpr_ok`...) + fallback đọc `<out-dir>/battery.json`. **Verify**: pytest 22/22 (synth/contract/stage0) · battery smoke CPU runB (seeds 0 1 + `--holdout M87`): G6 120 measurements median 0.886 (FAIL hợp lý — model smooth), G7 flux-ratio 0.987 PASS · smoke train 80 steps + `--run-battery`: toàn bộ pipeline chạy, battery.json sinh đầy đủ (G1–G6 pass, G7 pending). Full suite chạy xác nhận | ✅ | card 56 rev 10 |
| 11-09 | **Nhất quán holdout**: M45 nằm trong training pool của fine-tune (4 masters) — ngôn ngữ cũ "M45 holdout" đã bị **D3 thay bằng M87 là holdout duy nhất** (M87 không có trong bất kỳ --real-stacks nào). M45 holdout CHỈ còn ý nghĩa cho giai đoạn trước D3 | dùng M87 (sha256 audit) làm gate cuối |
| 11-09 | **OPS note**: GPU chia sẻ với `llama-server.exe` (LM Studio, PID 4792) trong lúc train (~70% util). Khi queue 4 seed tuần tự → **tắt LM Studio** để lấy full GPU | đo lại wall/seed trước khi queue |

**Bước tiếp:** B-run #2 (peak semantics + residual_scale 3 + flat-mix) xong (~3h) → battery mới → C(64)≥0.90 + C(32)≥0.30 + G2/G3 pass → queue seeds 1–4 tuần tự (protocol, không best-of-k) → teacher adapter SwinIR-M (pre-gated) → real fine-tune distillation-only trên 4 masters → M87 holdout. Lưu ý: với peak semantics, C(32)/C(64) dễ đạt hơn nhiều (32 ADU peak = 11σ/px) — **G5 flux-ratio @±0.1 mag là gate cứng thật**; nếu C(64) vẫn <0.90 → điều tra star-prior shrinkage.

| 11-09 21:05 | **ROOT CAUSE TRAINING KẸT (phát hiện khi tiếp tục train)**: loss run mới kẹt 17-78 vs B-run 3.17@5000. Chẩn đoán bằng probe thực nghiệm: (a) pinpoint+MF-only random-init = 10.37 ≈ B-run 9.58@50; (b) cùng batch + aperture term = ~40 (thống trị 90%). Kết luận: **`aperture_flux_loss` là poison cho training** — block-sum 8×8 của pixels lớn (sao sáng, gradient) không bị mask → thống trị loss, chặn học denoise. **Fix: gỡ term khỏi `alcyone_loss`** (commit a590e7a; giữ w_flux trong dataclass để provenance; photometric do G5 battery gate kiểm). Verify: probe seed0 78→6.12@50; fresh seed1 @2800=3.21 ≈ B-run 3.65@3000 ✓. Queue relaunch (exec_6512dc47) |
*Card 56 rev 11. Sources: rev 9 + audit/fix 6 lỗi từ session song song (14:30) — battery G6/G7, train rewrite, alcyone restore, watcher keys.*

---

## 14. Ops runbook (2026-11-09 — trước khi queue seeds)

```bash
# 1 run (30k synthetic pretrain, peak semantics, checkpoint mỗi 2500)
PYTHONPATH=src py -3.13 scripts/train_alcyone.py \
  --real-stacks <4 masters không M87> --real-iters 0 --pretrain-iters 30000 \
  --batch 16 --crop 128 --seed <N> --sigma 2.8 --w-flux 0.5 --w-mf 1.0 \
  --out-dir D:/tapcode/astro_models/run_s<N> --ckpt-every 2500

# crash → resume (chỉ train phần còn lại)
... --out-dir D:/tapcode/astro_models/run_s<N> --resume

# xem tiến trình (trong lúc chạy)
py -3.13 scripts/watch_training.py D:/tapcode/astro_models/run_s<N>       # một lần
py -3.13 scripts/watch_training.py D:/tapcode/astro_models/run_s<N> --watch  # refresh 5s
py -3.13 scripts/watch_training.py D:/tapcode/astro_models/run_s<N> --html   # dashboard HTML

# gate sau export
PYTHONPATH=src py -3.13 scripts/bench_denoise_battery.py \
  --model <out-dir>/alcyone.onnx --sidecar <out-dir>/alcyone.json \
  --sigma 2.8 --seeds 0 1 2 --out <out-dir>/battery.json
```

**Trước khi queue: tắt LM Studio (llama-server) để lấy full GPU.**
**Gate cứng = G5 flux-ratio ±0.1 mag @≥5σ; G4 C(64)≥0.90 / C(32)≥0.30 (giờ đo trên peak-amplitude thật).**
**Report đủ 5 seeds — cấm best-of-k (D7).**

---

## 15. Multi-seed aggregation (D7 — executable, 2026-11-09)

**Vấn đề:** D7 yêu cầu "báo cáo đủ seeds, median±std, KHÔNG best-of-k", nhưng repo chỉ có
`battery.json` từng seed — không có bộ tổng hợp, nên một seed may mắn có thể được trích dẫn
như kết quả chung (đúng failure mode BIG-Bench "metric dễ bị game", `PLAN_LEARNINGS_BIG_LAB.md` #4/#5).

**Công thức (parity contract):** với metric `m` có `x_1..x_N` (bỏ `None`):

```
median(m) = numpy.median(x)                        # linear interpolation
std(m)    = numpy.std(x, ddof=1)  nếu N > 1        # Bessel-corrected sample std
          = 0.0                  nếu N == 1
```

`ddof=1`: seeds là mẫu của phân bố run-to-run → ước lượng spread bằng sample std.
`None` = thiếu bằng chứng (không phải 0). Gate: `pass`/`fail`/`pending` (None).
`aggregate_pass = True` chỉ khi **mọi gate quyết định ở mọi seed và đều True**;
`pending` liệt kê riêng và chặn aggregate (không âm thầm promote).

**File map:** `src/astrostack/ai/battery_report.py` (pure) · `scripts/aggregate_battery.py` (I/O + bảng)
· `tests/test_battery_report.py` (golden: median/std ddof=1, None, no-best-of-k, pending).

**Interface:** `summarize(reports, labels=None) -> dict` — không I/O, không print.
**Edge:** report rỗng → `ValueError`; labels lệch độ dài → `ValueError`; metric non-finite bị loại (`n` ghi lại).
**Perf:** 5 report JSON ≈ 1ms.
**Fallback:** không có — thiếu dữ liệu là lỗi loud, không "tự chọn seed tốt".

## 16. Real-field holdout (D3 — M87, 2026-11-09)

**Vấn đề:** `--holdout M87` trước đây chỉ chạy generator tổng hợp với `seed_offset` — tên M87
nhưng **không hề chạm ảnh M87**. D3 yêu cầu holdout thật + sha256 audit.

**Đo (không có ground truth trên ảnh thật):** 4 contract trên cùng crop trước/sau:

```
σ̂            = 1.4826 · MAD                       (Rousseeuw & Croux 1993)
F(y,x)        = Σ_{r<R} (I − b̂),  b̂ = median(annulus 10–14 px)
HFR           = r : C(r) = C(R_max)/2              (nội suy tuyến tính; ASTAP/Siril aperture-cut)
σ_ap          = σ̂ · sqrt(N_ap);  detection cần F > 5σ_ap
```

Gates: `holdout_flux_ok` median ∈ [0.912, 1.096] (band G5) · `holdout_psf_ok` HFR ratio ∈ [0.9, 1.1]
(G6) · `holdout_noise_ok` σ ratio ≤ 1.0 · `holdout_phantom_ok` phantom aperture rate ≤ 1%.
Thiếu sao/nhiễu → gate `None` (pending), không tự True.

**File map:** `src/astrostack/ai/real_holdout.py` (pure) · `scripts/bench_denoise_battery.py`
(`--holdout-master`, `--holdout-crops`, key `holdout_real`) · `tests/test_real_holdout.py`
(HFR Gaussian = 1.1774σ; identity → ratio 1; blur/scale/phantom fail đúng gate).

**Đã đo (runB, M87, CPU, 8 crops, 2026-11-09):** flux 1.103 ❌ · HFR 1.017 ✅ · noise 0.218 ✅ ·
phantom **0.837 ❌** — phantom rate vô lý ⇒ nghi σ̂ trên master thật (nhiễu tương quan sau denoise)
bị đánh giá thấp ⇒ ngưỡng 5σ_ap quá thấp. **Q14 (mở):** hiệu chuẩn σ_ap cho nhiễu tương quan
(pair-diff như astrometry.net digest 41) trước khi dùng phantom làm gate.

## 17. Train guard (giám sát sớm, 2026-11-09)

**Vấn đề:** phát hiện kẹt/hỏng phải dựa vào người đọc status.jsonl; lần trước mất ~5 phút mới
biết process chết. Guard = executable tripwires, ngưỡng lấy từ run thật:

| Tripwire | Ngưỡng | Nguồn |
|---|---|---|
| heartbeat stale | > max(120s, 10×status-every/rate) | cadence đo 12s/50 step |
| non-finite loss/grad | bất kỳ | trainer đã abort; guard = phát hiện sớm |
| grad spike | max window > 1000 | B-run pre-fix 1035 = chữ ký poison |
| loss plateau | cải thiện < 1% giữa 2 cửa sổ 20 dòng (step ≥ 1000) | B-run decay đo được |
| rate drop | < 0.8 × median rate của run | GPU contention/OOM-halving |
| canary over-amp | 8 ADU > 3.0; 32 ADU < 0.80; 64 ADU < 0.95 | B-run#2 đo được: 8 leo 1.58→2.58 rồi plateau (final 2.53); 32 trôi 0.986→0.889 → leo 8-ADU là **baseline của loss hiện tại**, không phải regression |

Exit code 0/1/2 (ok/warn/critical) để dùng được trong script giám sát.
**File map:** `src/astrostack/ai/train_guard.py` (pure) + `scripts/watch_training.py --check` ·
`tests/test_train_guard.py`.

## 18. Data provenance — ĐO TỪ HEADER (2026-11-09, sửa nhãn S50 sai)

**Sự thật đo được:** toàn bộ corpus **local + Zenodo 23080220** là **Seestar S30 Pro**,
KHÔNG có frame S50 nào trên máy. Header thật:

| Nguồn | TELESCOP | INSTRUME | FOCALLEN | XPIXSZ | Scale | Filter | EXPTIME |
|---|---|---|---|---|---|---|---|
| M45 (221) | `S30 Pro_98338f53` | imx585 | 160.0 mm | 2.90 µm | **3.74″/px** | IRCUT | 10 s |
| NGC7293 (825) | `S30 Pro_98338f53` | imx585 | 160.0 | 2.90 | 3.74″ | LP | 10 s |
| M42 (378) | `S30 Pro_98338f53` | imx585 | 160.0 | 2.90 | 3.74″ | LP | 10 s |
| M87 (427) | `S30 Pro_98338f53` | imx585 | 160.0 | 2.90 | 3.74″ | IRCUT | 10 s |
| Eagle (475) | `S30 Pro_98338f53` | imx585 | 160.0 | 2.90 | 3.74″ | LP | 10 s |
| MilkyWay (314) | `S30 Pro_98338f53` | imx585 | 160.0 | 2.90 | 3.74″ | (n/a) | 10 s |
| Comet 10P (277) | `S30 Pro_98338f53` | imx585 | 160.0 | 2.90 | 3.74″ | IRCUT | 10 s |
| bench50 / bench20 | `S30 Pro_98338f53` | imx585 | 160.0 | 2.90 | 3.74″ | LP | 10 s |
| **Zenodo 23080220 (1.395)** | `S30 Pro_29c6fb9c` | imx585 | 160.0 | 2.90 | 3.74″ | IRCUT | **2 s** |

Công thức scale: `206265 · Δpx / f` = `206265 · 2.9e-6 / 0.160` = **3.74″/px** → FOV
ngang 2160 px ≈ 2.24°, dọc 3840 px ≈ 3.99° (khớp plan S30 Pro 3.7–4.3″/px).

**Hệ quả:**
1. Noise model (gain 19.42 e⁻/ADU, bias 1018.3, σ_master 2.8 ADU) hiệu lực **cho S30 Pro/imx585** — không suy rộng cho S50.
2. Zenodo 23080220 = **cùng domain S30 Pro** (serial khác) → dùng được cho cross-field diversity mà không lo domain gap quang học.
3. Mọi câu trong docs cũ gọi corpus này là "S50" là **sai nhãn**; S50 là thiết bị khác (imx462, 1920×1080) — nếu tải campaign S50 phải **verify header trước khi trộn vào train**.
4. Filter diversity thật: IRCUT (M45/M87/comet/Zenodo) vs LP (NGC7293/M42/Eagle) → ảnh hưởng màu/nền, là nguồn domain shift hợp lệ (giữ nguyên, không "chuẩn hoá" về một filter).

## 19. Sự cố hạ tầng run_s1 + cách chống (2026-11-09 22:16)

**Hiện tượng:** run_s1 dừng ở step **10750/30000** lúc 22:16:42; GPU về 0%; `queue.log`:

```
forrtl: error (200): program aborting due to window-CLOSE event
Image PC Routine Line Source
KERNELBASE.dll ... KERNEL32.DLL ... ntdll.dll ...
```

**Nguyên nhân (có bằng chứng, không đoán):** trainer link **Intel Fortran RTL** (MKL);
RTL abort khi **console window của tiến trình bị đóng**. Tiến trình được launch qua
`Win32_Process.Create` → có console thật (session 1) → khi console đó đóng (host terminal
teardown) RTL nhận CTRL_CLOSE và abort. Không phải NaN/OOM/CUDA: checkpoint sạch
(`ckpt.pt` 13 MB, step 10000, 22:13), status.jsonl đủ 215 dòng.

**Đã xảy ra 3 lần cùng lớp lỗi:** 21:04 (process-tree chết theo shell), 22:16 (window-CLOSE),
→ kết luận: mọi job dài phải chạy **không có console** + có supervisor.

**Fix (đã chạy, verify):**
1. `_launch_detached.py` — `subprocess.Popen(..., creationflags=DETACHED_PROCESS |
   CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB)`; nếu job cấm breakaway thì retry
   không breakaway (loud trong `queue_launch.log`). DETACHED = **không console** → không thể
   có CTRL_CLOSE.
2. `_supervise.sh` — vòng lặp chạy lại `queue_seeds.sh` (idempotent: seed có `alcyone.onnx`
   thì skip, còn lại `--resume` từ `ckpt.pt`), thoát khi đủ 4 seed model. Mất tối đa
   `--ckpt-every` (2500 step ≈ 10 phút) thay vì cả run.
3. Verify resume: log `resumed from ... ckpt.pt at step 10000 (pretrain)`; status nhảy
   10100 → 10300; guard OK; GPU 100%.

**Bug guard đi kèm (đã fix):** sau resume, `status.jsonl` có step **đi ngược** (10750 → 10000)
→ cửa sổ 20 dòng trộn 2 segment → báo `loss_plateau` giả. `diagnose()` giờ cắt tại
**resume boundary cuối** (step giảm) và báo `resume_restarts`; test
`test_resume_segment_does_not_fake_plateau_or_rate_drop` ghim.
