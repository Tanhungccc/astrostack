> ⚠️ **Ưu tiên đã đổi (2026-11-10):** chủ dự án chốt **Alcyone-first**.
> Thứ tự thực thi + Definition of Done (D1–D6) + việc gì hoãn: xem
> `PLAN_ALCYONE_FIRST.md`. Nội dung kỹ thuật dưới đây giữ nguyên giá trị tham chiếu.

# AUDIT — Alcyone training plan vs. literature + đo thực nghiệm (2026-11-09 22:2x)

Người thực hiện: thread "hi" (giám sát độc lập, **read-only** với repo AstroStack).
Đầu vào: `scripts/train_alcyone.py`, `src/astrostack/ai/{alcyone,synth_noise,onnx_denoise}.py`,
`src/astrostack/integration/pipeline.py`, `scripts/bench_denoise_battery.py`,
`reports/research_20261108/RESEARCH_ALCYONE_TRAINING.md`, model `astro_models/runB/alcyone.onnx`
(+ sidecar), master `astro_masters/NGC7293_master_v2.fits`.
Mọi số trong §2 là **đo được trên máy này**, script: `probe_norm_contract.py`,
`probe_weight_flip.py`, `probe_canary_stats.py` (scratch thread "hi").

---

## 0. TL;DR

Pipeline hiện tại có **2 lỗi mức P0 làm sai lệch toàn bộ kết quả**, 2 lỗi P1 làm
"model không có tác dụng" trên dữ liệu thật, và 1 metric nội bộ (canary) không
đo được cái nó tuyên bố đo.

| # | Sev | Vấn đề | Bằng chứng đo |
|---|---|---|---|
| B1 | **P0** | Contract normalize **train ≠ inference**: train `(x−sky)/σ(2.8)`, production `x/scale(2769.5)` | `median(out−in) = −154.4 ADU`; high-freq 8.06 → **40.16 ADU**; `|Δ| tb = 182.5 ADU` |
| B2 | **P0** | Weight-mask **lệch** khi augment flip (mask không flip cùng ảnh) → CR/hot-pixel/streak/knockout lọt vào loss ở ~50% crop | 4/4 pixel CR "leak" với mọi `rot90 k` |
| B3 | **P1** | `σ` là hằng số CLI 2.8, không đo theo master; thực tế master NGC7293 σ≈8.3 → model chạy ngoài phân bố | hiFreq chỉ giảm **1.6%** (8.061→7.930) với normalize đúng |
| B4 | **P1** | Canary dùng **1 realization**; ratio aperture @8 ADU bất khả định (SNR 2.79) | ratio vọt tới 3.5e6; std/realization 0.49 @16 ADU; bias thật +13%±6% @16 ADU |
| B5 | P2 | Teacher phải cùng kiến trúc `AlcyoneUNet` (SwinIR không load được); KD bị tính 2 lần khi `teacher_targets` | `_load_teacher` `load_state_dict` strict + `alcyone_loss(teacher=...)` |
| B6 | P2 | Stage real fine-tune không có mask (`weight=ones`) và bắt buộc teacher; run hiện tại `--real-iters 0` → model chưa từng thấy dữ liệu thật | code + sidecar `real_iters: 0` |
| B7 | P3 | `status.json.canary` giữ giá trị cũ tới 1000 step → watcher dễ đọc sai | `stats` chỉ update mỗi `canary_every` |

---

## 1. Cách kiểm

1. Đọc code 4 file chính + sidecar của runB (`scale=2769.47`, `sigma_ref=2.8`, `residual_scale=3.0`).
2. Dựng 3 probe độc lập, chạy trên ONNX thật của runB (CPU EP): đo lệch normalize,
   đo alignment của mask sau augment, đo thống kê canary qua 60 realization/amp.
3. Tra arXiv (API, sort theo ngày) để so với literature 2026 và xác định khoảng trống.

---

## 2. Ba phép đo quyết định

### 2.1 Normalize: production phá ảnh (B1)

| Biến thể | \|z\| tb | median(out−in) | high-freq in→out | Δ tb |
|---|---|---|---|---|
| **PRODUCTION `x/scale`** | 0.419 | **−154.4 ADU** | 8.061 → **40.159** | **182.5 ADU** |
| TRAIN `(x−sky)/2.8` | 5.129 | −0.036 ADU | 8.061 → 7.930 | 0.01 |
| TRAIN-ADAPT `(x−sky)/8.315` | 1.727 | +0.086 ADU | 8.061 → 7.894 | 0.01 |
| TRAIN-Z `x/2.8` (bỏ offset) | 414.2 | +0.536 ADU | 8.061 → 7.681 | 0.01 |

- `OnnxDenoiser.denoise_tiled(scale=sidecar)` → `arr = arr/scale` → ONNX → `×scale`.
  Sky 1152 ADU ⇒ input ≈ 0.42 (lệch offset), noise 2.8/2769 ≈ 0.001 (bị "tắt").
  Net có bias conv ⇒ đầu ra gần hằng ⇒ trừ một hằng số ≈ **154 ADU** và **khuếch đại
  high-frequency 5×**. Ảnh ra không dùng được.
- Battery (`bench_denoise_battery.py::_denoise_master`) lại normalize **đúng như train**
  ⇒ **mọi gate G1–G7 pass trong khi đường chạy thật hỏng**. Đây là lỗi "gate không test
  đường production" — đúng loại silent bug nguy hiểm nhất.
- Nguồn gốc: `alcyone.py` docstring tuyên bố "divide by the sidecar `scale`" và
  "same function used at training and inference (§2.6)" — nhưng trainer dùng `master_norm`
  theo `sigma`, và tham số `scale` truyền vào `_batch_from_crops` **không được dùng**.
  Sidecar `scale` là di sản của N2V (n2v.py), bị pipeline dùng lại cho Alcyone.

### 2.2 Weight-mask lệch sau flip (B2)

`_batch_from_crops`: `xi/yi` được `rot90` + flip `[:, ::-1]`, nhưng `w` **chỉ** `rot90`.
Khi flip (xác suất 50%), mask nằm ở vị trí gương so với ảnh:

```
rot90 k=0 flip=yes  CR at [[0,14],[0,15],[1,14],[1,15]]  masked [[0,0],[0,1],[1,0],[1,1]]  leaked=4/4
rot90 k=1 flip=yes  CR at [[14,14],[14,15],...]          masked [[14,0],...]               leaked=4/4
rot90 k=2 flip=yes  ...                                                                    leaked=4/4
rot90 k=3 flip=yes  ...                                                                    leaked=4/4
```

Hệ quả: ~50% crop huấn luyện net **tái tạo** CR 300–3000 ADU, hot pixel, streak, và
**vùng star-knockout bị bôi đen** (đúng cái Seestar-suppression mà card 56 cấm học!),
đồng thời zero-hoá gradient ở vùng sạch. Đây là ứng viên số 1 cho `phantom_rate 0.84`
và cho canary 8 ADU > 1 (model *cộng* flux).

### 2.3 Canary không đo được bias (B4)

60 realization/amp, cùng scene sạch, model runB, normalize đúng:

| amp (ADU peak) | tín hiệu aperture | SNR_in | mean ratio | std/realization | bias out−in |
|---|---|---|---|---|---|
| 8 | 95.5 | **2.79** | không xác định (tới 3.5e6) | — | −6.2 ± 6.7 ADU |
| 16 | 191.1 | 5.59 | **1.13 ± 0.06** | 0.49 | +4.7 ± 5.8 ADU |
| 32 | 382.1 | 11.18 | 1.02 ± 0.02 | 0.13 | +1.2 ± 5.8 ADU |
| 64 | 764.2 | 22.36 | 1.00 ± 0.01 | 0.06 | −0.1 ± 5.7 ADU |

⇒ @8 ADU mẫu số `sum_in` có thể ≈0/âm → ratio phân kỳ: **canary hiện tại là máy tạo
nhiễu, không phải diagnostic**. Con số "1.55 → 2.39 → 2.77" trong log không kết luận
được gì (mỗi điểm chỉ 1 realization). Bias thật chỉ lộ ra khi lấy trung bình N lớn:
**+13% flux ở amp 16 ADU** (≈ +4.7 ADU/aperture) — dấu hiệu over-correction nhẹ ở
ngưỡng faint, đúng vùng khoa học quan trọng nhất.

---

## 3. Thiếu sót so với literature (arXiv, kiểm ngày 2026-11-09)

Card 56 đã rất tốt (PAU/AstroSURE/ASTERIS đúng). Các mục **card chưa có**:

| arXiv | Ngày | Vì sao liên quan trực tiếp |
|---|---|---|
| **2611.01657** FiDeR — *Denoising astronomical images at the observational resolution* | 2026-11-01 | Deconvolution–reconvolution giữ độ phân giải quan sát → trị đúng bệnh "canary 8 px xấu đi" và thiên lệch làm mượt. Đăng **2 ngày trước** card 56. |
| **2601.23276** *Denoising the Deep Sky: physics-based CCD noise formation* | 2026-01-30 (v4) | Forward model noise theo vật lý (Poisson + gain + stack) thay vì Gaussian σ cố định → trị B3. |
| **2610.20218** *Mixed Poisson diffusion models and application to posterior sampling* | 2026-10-14 | Nhiễu photon là Poisson; diffusion/flow cho Poisson có mẫu số đúng. |
| **2611.05945** FLINT · **2610.02377** · **2610.03503** · **2609.39660** BAM! | 09–11/2026 | Cả "làng" (NVIDIA/Google/math-imaging) đã chuyển sang **flow-matching posterior sampling** cho bài toán inverse; BAM! là foundation model cho generative computational imaging. |
| **2610.02613** *Do Astronomical Foundation Models Know When They Will Fail?* | 2026-10-02 | Trend calibration/UQ: model phải biết mình sai ở đâu — chính là thứ một denoiser thiếu (hiện không có σ_map đầu ra). |
| **2510.17959** AION-1 · **2608.02573** *Foundation Models for Astrophysics* | 2025-10 / 2026-08 | Hướng "một backbone, nhiều instrument" thay vì 1 model/stack. |
| **2610.33136** *Matching Particle-Arrival Rates for Low-Count Image Denoising* | 2026-10-23 | Low-count regime: loss theo thống kê arrival thay vì L2. |
| **2610.18379** Noise2Match · **2610.18556** Denoise X | 2026-10-13 | Self-supervised hiện đại (inter-slice/inter-frame matching) — áp được cho cặp frame dither. |

**Đối chiếu với thiết kế Alcyone**

| Thành phần Alcyone | Trạng thái vs literature |
|---|---|
| N2N/N2V/PN2V: blind-spot không dùng làm primary | ✅ đúng (noise tương quan sau stack) |
| Bounded residual `3·tanh` | ⚠️ đúng ý PAU nhưng **bound tuyệt đối theo σ_ref** ⇒ vừa không xoá nổi noise thật (σ_real ≈ 3σ_ref), vừa đủ lớn để xoá sao ≤ 8.4 ADU peak. Bound nên phụ thuộc *SNR cục bộ*, không phải hằng số. |
| Loss L2 + MF | ✅ hợp lý; nhưng **thiếu** term photometric ở đơn vị ADU (aperture bias) và **thiếu** term detection (FDR) |
| Synthetic forward model | ⚠️ 2 mode lệch nhau 10× (master_gaussian 2.8 vs frame_poisson ⇒ σ=√(19.42·40)=27.9); chưa mô phỏng **noise tương quan do stack/registration** |
| Fine-tune trên real | ⚠️ distillation-only, không mask, cần teacher không tồn tại |
| Validation | ⚠️ battery đúng nhưng **không chạy qua đường production**; canary ill-conditioned |

---

## 4. Các "ông lớn" đang đi hướng nào (và bài học dùng được ngay)

1. **NVIDIA — denoiser thời gian thực (DLSS/NRD/OptiX) là *temporal*, không phải single-image.**
   Bài học: với 20–50 frame dither đã align, thông tin giữa các frame là *độc lập thống kê*
   → nguồn "clean target" và nguồn noise-reduction mạnh nhất mà không cần sim2real.
   Alcyone hiện chỉ nhìn 1 ảnh master ⇒ bỏ phí tài sản lớn nhất của pipeline.
2. **Xu hướng chung của NVIDIA/Google/OpenAI trong inverse problem: sinh mẫu từ prior
   (diffusion/flow) + forward model vật lý, thay vì regression 1-1.** Regression L2 cho
   *posterior mean* nhưng mù uncertainty; flow-matching cho cả mean + độ bất định + khả
   năng sample để kiểm chứng (2611.05945, 2610.02377, 2609.39660). Với 8 GB VRAM vẫn làm
   được ở mức 1–3M tham số, 4–8 bước sampling trên crop 128.
3. **Google/Astro foundation-model:** backbone chung + head theo instrument (AION-1),
   kèm **calibration/failure-awareness** (2610.02613). Bài học nhỏ hơn: **condition theo
   σ_map của stack** thay vì train 1 model/1 stack (hiện pipeline "auto" chỉ tin model
   train đúng stack đó — dấu hiệu thiết kế chưa generalize).
4. **Astro 2026 (PAU/FiDeR/AstroSURE/Deep Sky):** chuẩn đánh giá là **photometric +
   resolution**, không phải PSNR/SSIM; và forward model phải khớp sensor/stack.

---

## 5. Đột phá đề xuất cho Alcyone (xếp theo tỉ lệ giá trị/chi phí)

**M0 — Sửa 2 lỗi P0 trước mọi thứ khác (nửa ngày).**
- Thống nhất một hàm normalize duy nhất `normalize(z, sky, sigma)` dùng ở *cả* train,
  battery *và* `onnx_denoise`; sidecar lưu `{sky, sigma, convention:"sigma"}`; fallback
  legacy `scale` phải khai báo tường minh.
- Flip mask cùng ảnh; thêm test bất biến: `weight` sau augment phải trùng vị trí anomaly.
- Thêm **contract test end-to-end** chạy đúng đường production (`pipeline.finish` →
  `denoise_tiled`) và assert: `|median(out−in)| < 0.5 ADU`, `noise_out ≤ 0.95·noise_in`.

**M1 — "Noise-adaptive + uncertainty" (1–2 ngày): bước nhảy thực dụng nhất.**
- Đo `σ_map` theo master (robust MAD theo vùng sky; + Poisson term theo signal) và
  **condition** mạng bằng `σ_map` (thêm 1 channel) + residual bound theo *SNR cục bộ*
  (`bound = c·σ_local·tanh(·)` với `c` học được) thay vì hằng số 3·σ_ref.
- Thêm head xuất `log σ̂` (heteroscedastic) → có σ_map đầu ra: dùng cho FDR detection,
  cho "pixel nào đáng tin", và cho cảnh báo out-of-distribution (đúng trend 2610.02613).
- Kỳ vọng: sửa B3 (model hoạt động trên master thật), bỏ ràng buộc "1 model/1 stack".

**M2 — Temporal denoiser kiểu NVIDIA trên stack dither (2–3 ngày, đòn bẩy lớn nhất).**
- Input `k=3..7` frame đã align (+1 master), kiến trúc 3D/recurrent nhỏ; target N2N từ
  chính các frame (frame i dự đoán từ các frame ≠ i) ⇒ **self-supervised trên dữ liệu thật**,
  hết sim2real. Đây là điều ASTERIS (2602.17205) đã chứng minh +1.0 mag.
- Vẫn giữ Alcyone single-image làm "fallback" cho người dùng chỉ có 1 master.

**M3 — Resolution-preserving head (FiDeR-style, 1 ngày, rẻ).**
- Sau khi denoise, thêm bước reconvolution khớp PSF để trả lại độ phân giải quan sát;
  đo bằng canary đa-scale (8/16/32/64) *với N realization* — mục tiêu: đường canary
  phẳng theo step thay vì tăng đơn điệu.

**M4 — Đổi metric sang thứ khoa học cần (nửa ngày, làm cùng M0).**
- Canary mới: `bias_ADU(amp) ± SE` với `N ≥ 64` realization + **null control** (amp=0) để
  đo phantom; báo cáo thêm `σ68` flux-difference kiểu PAU.
- Gate bổ sung: `|bias| < 1 ADU @16 ADU`, `phantom_rate < 0.05` ở vùng trống, và
  `canary(64) ∈ [0.95,1.05]`.

**M5 — (dài hạn) Flow-matching posterior sampler** thay regression, dùng M2 làm
clean-target; xuất posterior mean + credible interval cho detection. Chỉ nên làm sau
khi M0–M4 xong, vì sampler sẽ khuếch đại mọi lỗi contract hiện tại.

---

## 6. Việc nên làm ngay trong run hiện tại

1. **Đừng ship** `runB`/`run_s1` qua đường production cho tới khi M0 xong (ảnh sẽ bị trừ
   ~154 ADU + tăng noise 5×).
2. Chạy lại battery **qua `denoise_tiled`** (không chỉ qua `_denoise_master`) để gate thấy
   lỗi B1.
3. Trong khi train tiếp: bật `--noise-mode frame_poisson` hoặc ít nhất đặt
   `--sigma` = σ đo được của master đích (8.3 ADU cho NGC7293) để model học đúng biên độ.
4. Giữ canary nhưng **đọc nó như số ngẫu nhiên**: chỉ tin khi N≥64; nếu cần trend theo
   step, log `bias_ADU` thay vì `ratio`.

---

## 7. Nguồn

- Nội bộ: `RESEARCH_ALCYONE_TRAINING.md` (card 56 wave), `PLAN_LEARNINGS_BIG_LAB.md`,
  `PLAN_AI_FEATURE_EXPANSION.md`, `bench_denoise_battery.py`, code 4 file ở đầu.
- arXiv (kiểm trực tiếp qua API, `sortBy=submittedDate`): 2611.01657, 2601.23276,
  2610.20218, 2611.05945, 2610.02377, 2610.03503, 2609.39660, 2610.02613, 2510.17959,
  2608.02573, 2610.33136, 2610.18379, 2610.18556, 2611.05447 (PAU), 2604.16793 (AstroSURE),
  2602.17205 (ASTERIS), 2209.07071 (Noise2Astro), 1907.09500 (deepCR).
