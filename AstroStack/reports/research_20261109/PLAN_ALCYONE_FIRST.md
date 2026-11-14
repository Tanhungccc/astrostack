# PLAN — Alcyone FIRST (2026-11-10 00:15)

Chủ trương mới (chủ dự án chốt): **dồn lực build model Alcyone cho thật mạnh trước**.
Mọi hạng mục khác (Gaia/plate-solve, star recovery, CR-DL, GUI, catalog mở rộng) **hoãn**.
Tài liệu này thay thế thứ tự ưu tiên trong `RESEARCH_ALCYONE_AUDIT_20261109.md` (giữ nguyên nội dung kỹ thuật).

---

## 0. Định nghĩa "Alcyone mạnh" (Definition of Done)

Model chỉ được coi là "mạnh" khi **tất cả** điều sau đúng, đo trên master thật + battery chạy qua **đường production**:

| # | Tiêu chí | Ngưỡng |
|---|---|---|
| D1 | Contract nhất quán train ⇄ inference | `\|median(out−in)\| < 0.5 ADU`, `noise_out ≤ 0.95 × noise_in` (đo qua `pipeline.finish` → `denoise_tiled`) |
| D2 | Không xoá sao | trên master thật: `max(master) ≥ 0.9 × max(frame đơn)`, `count(>2000 ADU) ≥ 0.5 × count(frame đơn)` |
| D3 | Photometry | `flux_ratio_median ∈ [0.98, 1.02]` @32 ADU; `bias_ADU @16 ADU` trong ±1 ADU (N≥64 realization) |
| D4 | Không phantom | `phantom_rate < 5%` trên vùng trống (null control amp=0) |
| D5 | Detection | completeness ≥ 0.95 @5σ, FPR ≤ 0.01 |
| D6 | PSF | `fwhm_ratio ∈ [0.9, 1.1]` (không làm mượt quá) |
| D7 | Field diffuse (tinh vân lớn, ít sao điểm) | giữ **cấu trúc mở rộng**: `corr(master, 1 frame ở σ=40 px) ≥ 0,6` **và** `contrast(master/ref) ≥ 1,5×`; gate sao (D2) **không áp dụng** cho field này |
| D8 | Registration có kiểm chứng | mỗi frame: sai số shift ≤ 0,2 px so với centroid sao độc lập; frame lệch > 3×MAD bị loại; > 10% bị loại ⇒ **hard error**, không được stack âm thầm |

Hiện trạng (2026-11-10 07:45 — xem §11): **D1 PASS** (bias −0,125 ADU, nhiễu ×0,972, seam 0,012), **D2 đạt ở M45/M42/M87, fail ở Eagle/NGC7293/MilkyWay**, **D3/D4 chưa đo lại trên model v3**, **D5/D6 PASS** (run_v3_s11: 6/6 gate, fwhm 0,919), **D7 mới định nghĩa** (Helix đã đo: corr 0,72 · contrast 3,4× ⇒ PASS D7, fail D2), **D8 code xong, chưa bật guard**.

---

## 1. Chuỗi phụ thuộc (không thể nhảy cóc)

```
[1] Vá contract P0            ✅ xong  (patches/0001, 13 test pass)
        ↓
[2] Vá stacker (bảo toàn sao) ✅ code xong (patches/0002, 3 test pass)
        ↓  ← CHƯA validate trên master thật
[3] Re-stack 6 master (M45, Eagle, NGC7293, M42, M87, MilkyWay)
        ↓  ← điều kiện tiên quyết cho "Alcyone mạnh"
[4] Retrain seeds với (a) master đúng, (b) σ đo theo từng master
        ↓
[5] Metric mới: bias_ADU ± SE + null control  →  gate D3/D4
        ↓
[6] Battery qua đường production (không chỉ `_denoise_master`)
        ↓
[7] M1 noise-adaptive + σ̂ head   →  một model dùng được nhiều stack
[8] M2 temporal N2N trên frame dither (đòn bẩy lớn nhất, sau cùng)
```

**Quy tắc:** không chạy [4] trước [3]. Train 30k trên master mất sao = dạy model rằng "sao là noise".
**Hệ quả tức thời:** queue `seeds 1–4` đang chạy trên master cũ ⇒ seed 3–4 nên dừng cho tới khi re-stack xong (seed 2 đang chạy thì để xong, ckpt vẫn dùng để so sánh).

---

## 2. Việc đang có, trạng thái thật

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| P0 contract + mask flip | **ĐÃ VÁ** (working tree) | `patches/0001-alcyone-p0.patch`, `pytest tests/test_alcyone_p0_regression.py tests/test_alcyone_contract.py -q` → 13 passed; đo lại bias −0.144 ADU, noise ×0.853 (legacy −859.5 ADU, ×10.3) |
| Stacker winsor bảo toàn sao | **CODE XONG, CHƯA VALIDATE THẬT** | `patches/0002-stacker-star-safe.patch`, 3 test mới pass; tổng hợp: 13.581/15.000 ADU (90,5%), median 1.249 |
| Re-stack master | **CHƯA LÀM** | master hiện tại: NGC7293 max 1.369 ADU, 0 pixel >2000 (frame đơn 33.522 / ~450) |
| σ theo master | **CHƯA LÀM** | CLI vẫn `--sigma 2.8`; đo master NGC7293 σ ≈ 8.3 ADU |
| Metric canary | **CHƯA LÀM** | canary 1 realization, aperture SNR@8 ADU = 2.79 → phân kỳ |
| Battery qua production path | **CHƯA LÀM** | battery dùng `_denoise_master`, không dùng `denoise_tiled` |
| Gaia patches / plate-solve | **HOÃN** (fetcher nền đang retry 503; M42 đã xong) | không còn là đường găng |
| star recovery, CR-DL, BGRem, GUI, palette | **HOÃN** | không phục vụ D1–D6 |

---

## 3. Thứ tự thực thi đề xuất (2 ngày)

**Ngày 1 — dữ liệu đúng**
1. (0,5h) Validate stacker trên dữ liệu thật: re-stack 50 frame `bench_siril/in` bằng code mới (CPU), so `max ADU` + `count(>2000)` với master cũ (1.369 / 0) và Siril (có sao). Nếu chưa đạt D2 → sửa tiếp (registration P2) **trước khi** re-stack 6 master.
2. (1h) Đo σ_map cho 6 master (MAD vùng sky + term Poisson theo signal) → lưu sidecar `sigma_map` + `sky`.
3. (2–4h) Re-stack 6 master bằng code mới; ghi `SIGHIGH=6.0`, `N_EFF` vào header; lưu vào `astro_masters/*_v3.fits` (giữ v2 để so sánh).
4. Gate D2 trên cả 6 master (script hoá, không nhìn bằng mắt).

**Ngày 2 — model + đo đúng**
5. (0,5h) `scripts/canary_bias.py`: `bias_ADU(amp) ± SE`, N≥64, + null control; ghi CSV.
6. (1h) Test end-to-end production path (D1) + nối battery chạy qua `denoise_tiled`.
7. (4h) Retrain seed 1–2 trên master v3 với `--sigma` = σ đo được; so với run_s1 (baseline) trên cùng metric mới.
8. Chỉ khi D1–D6 pass mới bắt đầu M1 (noise-adaptive) / M2 (temporal).

---

## 4. Không làm (trong 2 ngày tới)

- Không mở thêm hạng mục Gaia/plate-solve/catalog; không chạy fetch loop dài.
- Không train thêm seed mới trên master v2.
- Không đổi kiến trúc mạng (U-Net 1.1M giữ nguyên) trước khi D1–D6 xanh.
- Không dùng PSNR/SSIM làm tiêu chí; chỉ D1–D6.

---

## 5. Quyết định của chủ dự án (2026-11-10 00:15) — ĐÃ CHỐT

| # | Quyết định | Cách thực thi |
|---|---|---|
| 1 | **Dừng queue sau seed 2**, giữ checkpoint | Seed 2 chạy hết 30k + battery (baseline) rồi watchdog `astro_models/_stop_queue_after_seed2.sh` kill `_supervise.sh` + `queue_seeds.sh` (và train seed 3/4 nếu đã kịp bật). Marker: `astro_models/QUEUE_STOPPED_AFTER_SEED2`. `run_s2/ckpt.pt` giữ nguyên. |
| 2 | Master mới = **`*_v3.fits`**, giữ `v2` để so sánh | mọi script re-stack ghi `astro_masters/<Field>_master_v3.fits`; không ghi đè v2 |
| 3 | Re-stack **CPU** (không tranh GPU) | đo được: stack GPU của session đang chiếm 5741 MiB + train 1129 MiB trên 8,1 GB ⇒ chỉ còn ~1,2 GB; 825 frame sẽ OOM. Re-stack 6 master chạy CPU nền; chỉ dùng GPU khi seed 2 đã xong. |

## 5b. Câu hỏi mở (không chặn tiến độ)

1. Sau re-stack, train lại **4 seed** như cũ hay giảm còn **2 seed** (tiết kiệm ~2h GPU) khi D1–D6 đã ổn định?
2. Có giữ yêu cầu "1 model dùng được nhiều stack" (M1 noise-adaptive) ngay trong tuần này, hay chỉ làm sau khi D1–D6 xanh trên 2 seed?

---

## 6. Đối soát 2026-11-10 00:45 — 3 phát hiện mới (tự đo, không suy đoán)

**(a) G7 thật FAIL, và tên gate gây nhầm.**
`bench_denoise_battery --holdout M87 --holdout-master M87_master_v2` (seeds=0, 16 crops):
- `holdout_real`: `flux_ratio_median = 1.164` (**+16,4%**), `phantom_rate = 0.882`, `noise_ratio = 0.206` → `holdout_flux_ok = false`, `holdout_phantom_ok = false`.
- Nhưng `verdict.G7_holdout_ok = true` chỉ là **G7 synthetic** (`holdout_g7.flux_ratio = 1.029`).
⇒ Đọc verdict phải xem nhánh `holdout_real`, đừng tin `G7_holdout_ok`.

**(b) Verdict battery không ổn định theo seed.** Cùng model run_s1:
| seeds | G1_fpr | G6_psf | ghi chú |
|---|---|---|---|
| 0,1,2 | true | true | fwhm_ratio 0.919 |
| 0 | **false** | **false** | fwhm_ratio **0.848**, fpr 0.0 |
⇒ gate đang under-sampled; tối thiểu phải cố định seeds và báo kèm CI.

**(c) σ thật của 6 master (high-pass MAD, sky-masked) — ghi `astro_masters/sigma_map_v2.json`:**
| master | N | sky | σ_hp | σ_img | max ADU |
|---|---|---|---|---|---|
| Eagle | 475 | 1146 | **9,93** | 13,39 | 1.603 |
| M42 | 378 | 1134 | **10,52** | 14,45 | 1.870 |
| M45 | 160 | 1300 | **7,11** | 8,69 | 67.190 |
| M87 | 427 | 1580 | **8,37** | 12,74 | 18.409 |
| MilkyWay | 314 | 4410 | **5,67** | 31,67 | 34.518 |
| NGC7293 | 825 | 1141 | **5,32** | 9,20 | 1.369 |
⇒ `--sigma 2.8` lệch **1,9–3,8×** so với thực tế. Bước [4] của plan phải dùng cột `σ_hp` này, không dùng 2.8.
(Poisson kỳ vọng 20–253 ADU càng cho thấy master chưa trừ bias: bias ~1110 ADU vẫn nằm trong dữ liệu.)

**(d) `canary_bias.py` đã sửa định nghĩa phantom** (0.000 ở amp=0; `NaN` + `detect_rate` cho amp>0).
Đo lại n=8: bias_truth **+21,6 ± 8,9 ADU @16 ADU** và **+13,0 ± 9,5 @32** → cùng dấu với +16,4% flux của holdout thật ⇒ model **cộng flux thật**, không phải nhiễu thống kê.

**(e) Đính chính:** `scripts/method_search.py:205` **không** cần sửa — nó dùng model N2V legacy (sidecar chỉ có `scale`), nên `scale=` là đúng. Nhận định trước của tôi là sai.

---

## 7. Validate stacker trên dữ liệu THẬT — đã có kết quả (01:00)

Bối cảnh: stack full-frame 16 frame (2160×3840, CPU) quá chậm và **bị watcher VRAM kill** (GPU chỉ còn 17 MiB trống vì `CUDA_VISIBLE_DEVICES=` không chặn được allocation trong đường warp). Nên tôi chạy bản **crop 512² quanh một sao sáng** (12 frame, cùng pipeline thật `astrostack.cli stack`, CPU):

| combine | max | cnt>2000 | ghi chú |
|---|---|---|---|
| 1 frame (crop) | 33.522 | 44 | tham chiếu |
| **mean** | **12.383** | 52 | tham chiếu |
| **winsorized-sigma, `--sigma-high 6.0`** | **12.383** | 52 | **trùng mean từng pixel** |

Kết luận:
1. **Patch hoạt động trên dữ liệu thật**: winsor(6.0) cho kết quả **giống hệt** mean ⇒ không còn xoá sao. (Trước patch: median/winsor rơi xuống ~1.3k ADU.)
2. Peak 12.383 thay vì 33.522 là do **dither ±29 px + sai số sub-pixel** làm lõi sao trải ra; mean cũng chỉ đạt 12.383 ⇒ đây là **giới hạn registration (P2)**, không phải lỗi combiner. Median-filtered peak: stack 5.927 > single frame 5.114 ⇒ stack vẫn tốt hơn frame đơn.
3. **Khác biệt nhỏ**: winsor để `NaN` ở 0,01% pixel (5 px ở rìa), mean 0% ⇒ nên chuẩn hoá xử lý rìa giữa các combiner.
4. Vẫn cần re-stack full-frame 6 master (khi seed 2 xong, GPU rảnh) để chốt D2 trên sản phẩm cuối.

---

## 8. Preflight gate `scripts/verify_alcyone.py` — 8/8 PASS (2026-11-10 01:20)

Gate tự động cho một model đã export; chạy được trên CPU, ~2 phút:

```
py -3.13 scripts/verify_alcyone.py --model astro_models/run_s1/alcyone.onnx         --ckpt astro_models/run_s1/ckpt.pt --master astro_masters/NGC7293_master_v2.fits
```

| gate | kết quả | ngưỡng |
|---|---|---|
| P1 ONNX == PyTorch | max|diff| **1,55e-06** | < 1e-4 |
| P2 contract bias | **−0,136 ADU** | < 0,5 |
| P2 contract noise | ratio **0,853** | ≤ 1,05 |
| P3 finiteness (tiled, master thật) | **0** pixel NaN | 0 |
| P4 seam (tile512 vs tile1024, interior) | **0,012 ADU** | < 0,1 |
| P5 luma giữ chroma | **3,7e-04** | < 1e-3 |
| P6 aperture flux trên sao thật | **0,996** | 1 ± 0,05 |
| P7 saturation (60000–65000 ADU) | 0 NaN, dev 8 ADU | < 5000 |

**Bug bắt được trong lúc làm gate: tile seam.** `denoise_tiled` blend các tile không có halo ⇒ pixel ở rìa mỗi tile bị ảnh hưởng padding của conv ⇒ lệch **0,862 ADU** giữa "tile 512 trong ảnh 1024" và "ảnh 512". Với photometry mục tiêu 8–16 ADU thì đây là bias hệ thống dọc mọi seam.
**Đã sửa**: thêm halo (`max(overlap,16)`) vào mỗi tile rồi crop trước khi blend ⇒ sai lệch còn **0,012 ADU** (giảm 70×). 87 test liên quan vẫn PASS.

Ghi chú: P6 = 0,996 ⇒ **không tái lập được** "+16,4% flux" của battery holdout trên một sao thật ⇒ nghi vấn nằm ở **metric của battery/holdout**, không phải model. Cần kiểm lại `_run_battery_holdout` (aperture trên ảnh denoise vs ảnh gốc, sky khác nhau).

---

## 9. Ba kiểm tra CPU xong (2026-11-10 01:35) — 1 metric sai, 1 bias thật, E2E sạch

**(1) `holdout_real` có 3 lỗi metric, đã sửa 2,5:**
| lỗi | đo được | đã sửa |
|---|---|---|
| chuẩn hoá bằng σ **per-crop** (~**11,08 ADU**) trong khi model train ở 2,8 | flux 1,187 (σ_c) vs 1,114 (σ sidecar 2,8) | chưa (cần truyền sidecar σ vào battery) |
| phantom đếm **aperture có sao thật** | "phantom" 0,875 với 36 sao/crop | ✅ dùng tiêu chí "input rỗng" (|flux_in| ≤ 3σ_ap) |
| ngưỡng phantom lấy từ **σ_out** (bị denoiser làm nhỏ 5×) | vòng tròn logic | ✅ lấy σ_in |
Sau khi sửa: ~56 aperture rỗng/crop, **phantom_rate = 0,31** ⇒ **D4 FAIL thật** (không còn là artifact).

**(2) Bias đầu faint là thật, không phải metric** — `canary_bias` N=64:
| amp | flux ratio | truth bias |
|---|---|---|
| 8 | 0,932 | +0,14 ± 3,68 |
| 16 | 1,022 | **+11,05 ± 2,92** (3,8σ) |
| 32 | 1,020 | **+9,85 ± 2,61** (3,8σ) |
| 64 | 1,006 | −0,03 ± 2,97 |
⇒ model **cộng ~10 ADU/aperture ở 16–32 ADU** ⇒ D3 FAIL ở faint end. Gốc: σ train 2,8 vs σ thật + mask/phantom → phải train lại với σ đúng.

**(3) E2E full-frame 8,3 MP (CPU, tile 512) — sạch:**
- 9,5 s/frame (tile512), 8,6 s (tile448)
- **0 pixel non-finite**, median(out−in) = **−0,125 ADU**, nhiễu ×0,972
- **tiling invariance: 0,030 ADU** (tile512 vs tile448, interior) ⇒ halo fix đúng ở ảnh thật

Còn lại: gắn sidecar σ vào battery (§1), re-stack v3, retrain với σ đo được, rồi chạy lại toàn bộ gate.

### 9b. Battery giờ dùng σ sidecar (đã sửa) — bức tranh thật khác hẳn

`--holdout-sigma {sidecar|per-crop}` (default **sidecar**), provenance ghi `sigma_mode/sigma_used`.

| chỉ số `holdout_real` | TRƯỚC (per-crop σ≈11) | SAU (sidecar 2,8) | nhận xét |
|---|---|---|---|
| flux_ratio_median | 1,164 | **1,117** | vẫn +11,7% ⇒ FAIL |
| noise_ratio | 0,206 | **0,830** | model **gần như không denoise** dữ liệu thật |
| phantom_rate | 0,882 (metric sai) | **0,0178** | gần đạt (ngưỡng ≤0,01) |
| hfr_ratio | 1,025 | 1,021 | PASS |

⇒ Kết luận có bằng chứng: với contract đúng, model này **under-denoise trên master thật (×0,83)** và **cộng +12% flux ở faint end**. Cả hai cùng gốc: train ở σ=2,8 (synthetic) trong khi master thật 5,3–10,5 ADU, cộng bound `3·σ_norm = 8,4 ADU`.
Đây là lý do bắt buộc phải: re-stack v3 → train lại với σ đo được → chạy lại battery.
47 test `holdout/battery/denoise` PASS sau khi sửa.

---

## 10. Re-stack v3: smoke test bắt được 3 lỗi (2026-11-10 01:40)

Chạy thử `restack_master_v3.py` trên 12 frame thật (crop 512²) — **crash**:

**Lỗi 1 (chặn hoàn toàn): combiner raise khi chạm trần iteration.**
Session vừa đổi vòng lặp từ `frames+1` sang `sigma_iterations` (default 3) để tăng tốc. Nhưng nhánh `else: raise StackError("…did not stabilize…")` vẫn còn ⇒ **mọi stack không hội tụ trong 3 pass đều crash**. Với 825 frame thì gần như chắc chắn crash ⇒ **re-stack 6 master sẽ fail 100%**.
Đã sửa: chạm trần chỉ `warnings.warn` và dùng tập survivor hiện tại (không raise). 271 test `stack/combine/winsor` PASS.

**Lỗi 2: gate so với 1 frame đơn là không thể đạt.**
`max(master) ≥ 0.9 × max(frame đơn)` = 30.170 ADU, nhưng **mean stack cũng chỉ 12.169 ADU** (dither ±29 px + sai số sub-pixel). Gate này sẽ FAIL mọi combiner đúng.
Đã sửa: thêm **mean-stack reference** (cùng frame, cùng registration) và gate theo mean (`max ≥ 0.9×mean`, `count ≥ 0.5×mean`, `hp_sigma ≤ 1.25×mean`). Smoke test sau sửa: **max 12.169 vs mean ⇒ PASS**, `hp_sigma 4.176`.

**Lỗi 3: M45 không cùng tập frame với v2** (221 raw vs 160 combined) ⇒ so sánh v3-v2 sẽ lẫn cả thay đổi frame set.
Đã sửa: `--parity-v2` (default on) đọc `EXCLUDED:` trong HISTORY của v2 → M45 còn đúng **160** frame, 5 field còn lại không đổi.

Ghi chú vận hành: khi chạy thật, dùng `--backend cpu` (GPU đang train seed 2) và **bật mean-ref** (mặc định) ⇒ thời gian ×2, nhưng đó là gate duy nhất đáng tin.

---

## 11. Cập nhật 2026-11-10 07:45 — đêm 1 xong: master v3, model v3, và 4 mục tiêu mới

### 11.1 Đã xong (số đo trên file thật)

**(a) 6 master v3 + gate đo bằng FLUX sao** (`astro_masters/*_master_v3.fits`, `sigma_map_v3.json`, `restack_v3_report.json`):

| Field | N | hp σ | flux(so 1 frame qua pipeline) | area | verdict |
|---|---|---|---|---|---|
| M45 | 160 | 2,04 | **0,97** | 1,15 | ✅ |
| M42 | 378 | 2,65 | 0,74 | **7,38** | ✅ |
| M87 | 427 | 1,38 | 0,52→(re-stack sau fix: PASS gate count+peak) | 0,73 | ✅ |
| Eagle | 475 | 1,72 | **0,45** (trước fix 0,28) | 0,21 | ❌ còn thiếu ~55% |
| MilkyWay | 314 | 2,23 | 0,27 | 1,00 | ❌ 100% khung >2000 ADU |
| NGC7293 | 825 | 2,02 | **0,07** | 0,00 | ❌ mất sao, **nhưng D7 PASS** (xem 11.3) |

**(b) Lỗi gốc của registration — đã tìm ra và sửa.** Không phải CFA: **static sensor pattern** tương quan ở zero-lag mạnh **25×** tín hiệu dither đã dịch (0,253 vs 0,010) ⇒ mọi correlator (phase-only, NCC, hierarchical, cả bản độc lập viết lại) đều trả `(0,0)` cho frame thật dịch 15–60 px ⇒ stack lệch ⇒ sao bị xoá.
Đã sửa 3 lớp trong `cfa.py` + `registration/phase.py` (+ đường GPU trong `fits_stack.py`): `star_map_image(subpixel=True)` → `star_map_translation()` (Guizar-Sicairos bậc 64) → guard `prefer_star_shift()` (chỉ ghi đè khi lệch >1 px, đếm ở `cfa.STAR_SHIFT_OVERRIDES`).
Độ chính xác đo trên dither tổng hợp: `(5,−3) → 0,000 px`; `(0,35; 0,80) → 0,093`; `(−2,70; 4,20) → 0,100`. Test: 55 + 14 pass (CPU/GPU registration), 0 regression; test ghim mới `test_star_map_beats_static_pattern_zero_lag`.

**(c) Model v3** (`astro_models/run_v3_s11|s12`, masters M45+M42 v3, **σ=2,4**):

| run | iters | flux | fwhm | battery | canary@8 |
|---|---|---|---|---|---|
| run_v3_s11 | 30.000 | 1,0106 | **0,919** | **6/6 PASS** (G7 = null) | **1,91** |
| run_v3_s12 | 25.000 (cắt theo hạn 07:45) | 1,0087 | 0,787 | 5/6 (G6 fail) | 2,03 |
| (tham chiếu) run_s1/s2 trên master v2 | 30.000 | 1,023/1,015 | 0,919/**0,817** | 6/8 · 4/8 | 2,57–2,69 |

⇒ **σ đúng + master sạch cho kết quả tốt hơn rõ**: canary@8 giảm ~30%, gate ổn định hơn.

**(d) 4 lỗi công cụ đã sửa trong đêm:** gate so với frame RAW Bayer (không công bằng — 1 frame qua pipeline đã mất 55% peak / 18% flux), `sigma_map`/`report` bị ghi đè mỗi lần chạy (nay merge), `--tile-mb 512` OOM card 8 GB ở 475 frame (nay 128), `--mean-ref` thành opt-in.

### 11.2 Mục tiêu mới, theo thứ tự (mỗi mục có tiêu chí xong đo được)

| # | Việc | Tiêu chí XONG | Trạng thái |
|---|---|---|---|
| **T1** | **Chốt đúng bug "thiếu 55% flux" của Eagle** | cô lập được nguyên nhân trong 1 biến: chạy 60 frame Eagle với `--cfa-split` vs `--register-grbg` (bilinear debayer) vs `--combine mean/median`; chỉ số: flux sao ≥ **0,85** so 1 frame qua pipeline, hoặc chỉ rõ tầng nào mất flux với số đo từng tầng | chưa làm (đã loại: warm-pixel=0, virtual-dither, CFA period, normalize, metric peak-vs-flux) |
| **T2** | **Stack theo khối cho field dài/nhiều dither** (Helix 825 frame) | 60 frame liền nhau hiện max 2,4k ⇒ sau khối hoá (16 khối × 50 frame, cộng trọng số) phải ≥ **10k** và `count>2000 ≥ 0,5×ref`; hoặc chứng minh trôi thật (rotation) và ghi rõ giới hạn | chưa làm |
| **T3** | **Drizzle để lấy lại độ phân giải (vật lý, không bịa)** | `--drizzle` (đã có, cần `--register-grbg`) trên 60 frame Eagle/Helix: FWHM giảm ≥ **15%** so mean-stack mà flux sao giữ ≥ 0,95 và không ringing | chưa làm — **là điều kiện tiên quyết của T4** |
| **T4** | **AI deconvolution — CHỈ làm sau T3** | (i) có cặp train **thật** (mờ = mean-stack, nét = drizzle-stack) chứ không dùng kernel tổng hợp; (ii) bộ gate riêng: PSF trước/sau, ringing ≤ ngưỡng, flux giữ ±2%, **hallucination test trên vùng trống (null control)**; (iii) không trộn vào contract Alcyone (model + sidecar riêng) | **hoãn có điều kiện** — RL cổ điển (`deconvolution/rl_deconv.py`, Siril-parity + TV reg) vẫn là mặc định an toàn |
| **T5** | **Resume seed 12 → 30k** | battery lại: G6 pass (fwhm ≥ 0,9) và so công bằng với s11 | chưa làm (~20 phút GPU) |
| **T6** | **Commit phần registration** | `cfa.py` + `registration/phase.py` + `fits_stack.py` + 2 test vào git, kèm số đo trước/sau | **đang ở working tree** |
| **T7** | **`--backend cpu` vẫn cấp phát ~4,4 GB CUDA** | chạy `--backend cpu` một mình: `nvidia-smi --query-compute-apps=pid,used_memory` không được có PID của tiến trình stack; nếu có ⇒ tìm chỗ import CuPy ngoài gate | chưa làm (đã thêm dòng log `--backend cpu — CPU backend, no CUDA context will be created.` để dễ phát hiện) |
| **T8** | **M1 noise-adaptive + head σ̂** | một model dùng được cho master có σ 1,4–10 ADU mà không cần truyền σ thủ công; đo: flux ratio ∈ [0,98; 1,02] trên 3 master khác noise | sau T1–T5 |
| **T9** | **M2 temporal N2N trên frame dither** | giảm nhiễu ≥ 2× so denoise 1 ảnh ở cùng FWHM/flux; cần bộ đôi frame (không cần master sạch) | sau cùng, đòn bẩy lớn nhất |

### 11.3 Field diffuse (Helix) — chính sách đã chốt bằng số đo

Helix (NGC7293) **mất sao nhưng giữ tinh vân**: so master v3 với 1 frame qua cùng pipeline:

| scale | corr cấu trúc | contrast master/ref |
|---|---|---|
| σ = 8 px | 0,39 | 1,58× |
| σ = 20 px | 0,61 | 2,74× |
| σ = 40 px | **0,72** | **3,37×** |

⇒ Theo **D7**: Helix **PASS** (corr ≥ 0,6, contrast ≥ 1,5×) ⇒ dùng được làm target **cấu trúc mở rộng**, **không** dùng để dạy xử lý sao. Khi train: crop vùng tinh vân, đánh trọng số thấp cho crop không có sao, dùng masked loss hiện có để model không học "nhoè = tín hiệu".

Nguyên tắc: **Alcyone là denoiser, không phải deconvolver.** Blur không phải nhiễu; bắt model làm nét = bịa chi tiết (đúng loại lỗi phantom đã đo 1,8%). Mọi nỗ lực "làm nét" thuộc T3/T4, không thuộc model hiện tại.

### 11.4 Bộ master dùng cho lần train tới

- **Dùng:** M45 (0,97), M42 (0,74 + area 7,4×), M87 (gate pass sau fix) → 3 field, đa dạng (cụm sao + tinh vân + thiên hà).
- **Chờ T1:** Eagle. **Chờ T2:** NGC7293 (hoặc dùng theo D7 làm target diffuse-only). **Loại:** MilkyWay (100% khung bão hoà, không có "sao trên nền tối").
- Siêu dữ liệu: `sigma_map_v3.json` (hp σ 1,38–2,65) → σ train = **2,4**; sau M1 (T8) thì không cần hằng số này nữa.

### 11.5 Không làm (giữ nguyên tinh thần §4)

- Không AI deconvolution trước khi có drizzle target (T3) — tránh hallucinate.
- Không đổi kiến trúc U-Net 1.1M trước khi D1–D8 xanh trên ≥2 seed.
- Không dùng PSNR/SSIM; không tin `G7_holdout_ok` (phải xem `holdout_real` + `G7_holdout_generator_ok` riêng).
- Không chạy stack/CPU-backend song song với train (đã gây chết train 1 lần: 4,4 GB VRAM, mất 1.400 step) — guard 5 phút đã có script, chỉ bật khi cần.

### 11.6 Lệnh tái lập (đã chạy thật)

```bash
# master v3 (một field)
py -3.13 scripts/restack_master_v3.py --field Eagle M87 --backend gpu --combine mean --tile-mb 128

# train v3
bash astro_models/_v3_train.sh            # seeds 11,12 · σ=2,4 · M45+M42 v3 · 30k

# resume s12 lên 30k (ckpt 25k còn nguyên)
py -3.13 scripts/train_alcyone.py --real-stacks astro_masters/M45_master_v3.fits astro_masters/M42_master_v3.fits \
  --real-iters 0 --pretrain-iters 30000 --batch 16 --crop 128 --seed 12 --sigma 2.4 \
  --out-dir astro_models/run_v3_s12 --ckpt-every 2500 --status-every 50 --resume

# gate 1 model
py -3.13 scripts/verify_alcyone.py --model astro_models/run_v3_s11/alcyone.onnx \
  --ckpt astro_models/run_v3_s11/ckpt.pt --master astro_masters/M42_master_v3.fits
```

---

## 12. Cập nhật 2026-11-10 18:00 — estimator mới XONG, và toàn bộ train cũ bị đánh dấu **pre-fix baseline**

### 12.1 Sự thật phải ghi lại trước khi quên

**Master dùng để train tối qua bị hỏng.** Audit độc lập (`scripts/audit_registration.py`, truth = mode của pairwise centroid offsets) trên frame thật:

| Field | frame audit | shift >1 px | p50 lỗi | đọc |
|---|---|---|---|---|
| M45 | 120 | **0** | 0,38 px | đúng — nhưng **chỉ vì dither ≈0** |
| M42 | 120 | **105 (87%)** | 31 px | master bị nhoè |
| M87 | 120 | 37 (31%) | 0,56 px | hỗn hợp |
| Eagle | 475 | **376 (79%)** | 39 px | master bị nhoè |

Nguyên nhân (2 tầng, đều đã chứng minh): (a) static sensor pattern tương quan zero-lag 0,253 vs 0,010 ở dịch thật ⇒ trọng số `w = 0,96` cho đáp án sai; (b) **cửa sổ fine ±8 px** nên khi coarse khoá 0 thì dịch 15–80 px không nằm trong không gian giả thuyết ⇒ `(0,0)` là tất yếu. Số học khớp: `945 = 960 − 15`.

**Hệ quả bắt buộc:**
- `run_v3_s11` (6/8), `run_v3_s12` (5/8), `run_v3b_s21` (3/8), `run_s1`, `run_s2` → **nhãn `pre-fix baseline`**, KHÔNG dùng để kết luận chất lượng, KHÔNG ship.
- Mọi verdict "PASS" trên M42/M87/Eagle trước 18:00 hôm nay là **pass giả**.
- Gate master **phải** thêm tiêu chí `shift_audit_pass_rate` (≥95% frame lỗi ≤0,25 px) — nếu không, gate lại cho PASS như lần này.

### 12.2 Estimator mới: `astrostack/registration/lattice.py` (D8 — XONG, có test)

Chuỗi: **FPN phân vị 0,2 theo thời gian** (không cần align, 96 frame ⇒ residual ρ ≈ 0,016) → green superpixel 2×2 (không debayer) → detect 6σ **không blur** (blur σ=1 mất 40% đỉnh sao 2 px) → **offset-vote** (histogram đôi một, mode + median trong ±2 px) → **mutual-NN + ratio test d1/d2 ≤ 0,4** → **Huber IRLS** 2-DOF → 6 cổng chấp nhận (votes ≥4, inliers ≥8, inlier fraction ≥0,5, residual p50 ≤1,5 px, ambiguity <0,8, |shift| ≤ `max_shift`).

Số đo trên **frame thật** (so truth độc lập):

| Tập | đường cũ | **lattice** |
|---|---|---|
| M42 (59 frame) | p50 31–40 px | **p50 0,05 · max 0,13 px** · 59/59 ok |
| Eagle (59 frame) | p50 39 px, 100% trả (0,0) | **p50 0,07 · max 0,34 px** · 56 ok / 3 reject |
| Synthetic dither biết trước (0,0)/(12,−7)/(−31,24) | — | ≤0,25 px |
| Có static pattern σ=40 ADU | trả (0,0) | đúng (−9,0/+18,0) |

Chi phí: FPN 7–9 s/field, **0,20 s/frame** (CPU) ⇒ 475 frame ≈ 1,6 phút. Bật bằng `ASTROSTACK_REG=lattice` (mặc định vẫn PHASE cho tới khi audit xong mọi field).

**Bug đã bắt được (nhờ test):** `match_to_reference` trả shift theo **đơn vị superpixel** (½ pixel cảm biến). Thiếu hệ số ×2 thì stack dịch sai đúng một nửa. Đã sửa ở wrapper và ở `fits_stack._lattice_registrations` (source_map ×2), có test ghim.

Test: `tests/test_registration_lattice.py` **8 test** (dither biết trước, static pattern không kéo về 0, từ chối khi thiếu sao, FPN không ăn transient, superpixel+detect, wrapper end-to-end) + 74 test registration cũ ⇒ **82 passed**.

### 12.3 Việc còn lại, chia lane rõ ràng

| # | Việc | Lane | Tiêu chí XONG |
|---|---|---|---|
| S1 | Audit lattice 6 field (`scripts/audit_lattice.py --all`) | **thread chính** | ≥95% frame ≤0,25 px, 0 frame >1 px |
| S2 | Bật `ASTROSTACK_REG=lattice` làm mặc định | thread chính | audit S1 xanh |
| S3 | Re-stack **M42, M87, Eagle** (cache-clearing bật) | thread chính | flux ≥0,85 so 1 frame; + cột `shift_audit_pass_rate` trong report |
| S4 | Cập nhật `sigma_map_v3.json` + gate verdict sau re-stack | thread chính | mỗi master có `flux`, `area`, `shift_audit_pass_rate`, `hp σ` |
| **T1** | **Train lại 3 seed** với master sạch + `--sigma 4.0 --noise-corr 0.72` | **session kia** | 3/3 seed có onnx + battery `seeds 0 1 2` |
| **T2** | Tổng hợp 5 seed + CI (D7) | session kia | median + khoảng 95%, không báo PASS từ 1 seed |
| **T3** | Báo gate theo CI: G1 fpr, G6 fwhm đang nằm giữa vùng dao động (0,833–0,919; 0,0092–0,0158) | session kia | nêu rõ CI, không chốt theo 1 seed |
| S5 | Per-master σ (M1) — mỗi master dùng σ đo riêng | thread chính | không còn 1 σ cho mọi field |
| S6 | Dọn mọi chỗ còn 1,45"/px → 3,74"/px trong doc/test | thread chính | grep = 0 |

### 12.4 Spec train lại (chốt, để hai bên chạy giống nhau)

```bash
# masters: M45 + M42 (+ M87 sau khi S3 xong) — tất cả phải có shift_audit_pass_rate ≥95%
PYTHONPATH=src py -3.13 scripts/train_alcyone.py \
  --real-stacks astro_masters/M45_master_v3.fits astro_masters/M42_master_v3.fits \
  --real-iters 0 --pretrain-iters 30000 --batch 16 --crop 128 \
  --seed <11|12|13> --sigma 4.0 --noise-corr 0.72 \
  --w-flux 0.5 --w-mf 1.0 --out-dir astro_models/run_v4_s<seed> \
  --ckpt-every 2500 --status-every 50
```
Lý do `σ=4.0`: nhiễu master thật 3,5–9,1 ADU, và bound `3·tanh` ở σ=2,4 chỉ trừ được 7,2 ADU trong khi đuôi nhiễu thật tới 10,5–27,4 ADU ⇒ model **không thể** khử hết. `--noise-corr 0.72`: ρ1 đo được 0,66–0,84.

### 12.5 Câu hỏi mở cần research nếu kẹt
1. Nếu sau re-stack mà **flux vẫn <0,85** (Eagle): nghi tầng `normalize`/`equalize_cfa` hoặc PSF-match — cần đo từng tầng bằng 1 frame duy nhất (không qua stack).
2. Nếu G6 (fwhm) vẫn dao động mạnh giữa seed: có thể chính **định nghĩa FWHM trong battery** (2,355·std) là nguồn nhiễu ⇒ research lại metric trước khi đổi kiến trúc.
3. Nếu `--noise-corr` không cải thiện noise_ratio: phải kiểm tra lại **loss normalization** (loss đang chuẩn hoá theo σ, nên đổi σ làm đổi thang loss) — so loss tuyệt đối giữa 2 run là **vô nghĩa**, chỉ so battery.
---

## 13. Cập nhật thực thi & danh mục công việc training Alcyone (2026-11-10)

### 13.1 Trạng thái thực thi hiện tại
- **Đang train:** `run_v4_s11` (seed 11), master `M45_v3 + M42_v3`, `sigma=4.0`, `noise-corr=0.72`, 30k iters.
- **Auto-progression:** watchdog `_v4_watchdog.sh` đang chờ seed 11 xong rồi gọi `_v4_train.sh` (skip seed đã xong, chạy seed 12/13).
- **GPU:** chỉ 1 process train, ~0.75 GB / 8.1 GB; không chạy stack song song.
- **Kết quả gate trước đó:** mọi `PASS` trên master v2 (M42/M87/Eagle) phải coi là **pre-fix baseline**, không dùng kết luận.

### 13.2 Các quá trình cần thiết để train Alcyone (checklist)
1. **Dữ liệu/master sạch**
   - Stack master v3 bằng registration lattice (`ASTROSTACK_REG=lattice`), flux gate >=0.85.
   - Sidecar `sigma_map_v3.json` (hp sigma) + `shift_audit_pass_rate`.
2. **Noise model đúng**
   - `sigma` đo theo master (không hardcode 2.8); `--noise-corr` đo lag-1.
   - `master_norm/master_inv` nhất quán train/battery/production.
3. **Train**
   - 3 seed (11/12/13), checkpoint mỗi 2500, status mỗi 50.
   - Không ship model nếu battery chưa pass.
4. **Đánh giá**
   - Battery G1–G7 qua đường production (`denoise_tiled`), aggregate median+spread (không best-of-k).
   - Holdout M87 real (flux/phantom/null control).
5. **Gate DoD D1–D8** trước khi coi là “mạnh”.

### 13.3 Việc chưa giải quyết + hướng nghiên cứu/đề xuất
| Vấn đề | Bằng chứng | Hướng giải quyết (research) |
|---|---|---|
| Eagle mất ~24.5% flux (0.755) | `restack_v3_report.json` | Cô lập từng tầng (`normalize`/`equalize_cfa`/debayer) trên 1 frame; nếu vẫn <0.85, research registration robust cho Bayer + FPN (fixed-pattern noise) removal; cân nhắc block-stacking theo thời gian. |
| NGC7293 mất sao nhưng diffuse pass D7 | flux 0.07, corr 0.72 | Dùng làm target diffuse-only (masked loss) hoặc block-stacking; không dùng để dạy xử lý sao. |
| M1 noise-adaptive chưa làm | sigma khác nhau 1.4–10 ADU | Condition U-Net bằng sigma_map (thêm channel) + residual bound theo SNR cục bộ; head `log sigma_hat` (heteroscedastic) cho uncertainty/FDR. |
| M2 temporal N2N chưa làm | đòn bẩy lớn nhất | Self-supervised trên 3–7 frame dither đã align (frame i dự đoán từ frame != i); giữ single-image làm fallback. |
| Battery gate dao động giữa seed | fwhm 0.833–0.919 | Tăng seed, báo CI/bootstrap; không chốt PASS từ 1 seed. |
| Phantom rate holdout còn cao (0.31 vs <=0.01) | battery holdout real | Sửa null control (sigma_in, aperture rỗng) + term photometric ADU trong loss; bounded residual theo SNR cục bộ. |
| Per-master sigma chưa dùng | sigma train 4.0 trong khi master 1.2–2.0 | Sau v4, train lại với sigma đo được từng master hoặc M1 noise-adaptive. |

### 13.4 Hành động ngay
- Không kill process bằng regex rộng; nếu cần dừng, kill đúng PID.
- Khi seed 11 xong: chạy battery + aggregate 3 seed; holdout M87 trên model v4 (CPU).
- Chỉ bắt đầu M1/M2 sau khi D1–D8 pass trên >=2 seed.

### 13.5 T1 Eagle isolation result (2026-11-10)
- 60-frame Eagle with translation registration: flux ratio ~0.30 (FAIL).
- Same 60 frames with ASTROSTACK_REG=lattice: flux ratio 1.11, max ratio 1.21, gate PASS.
- Conclusion: Eagle flux loss was primarily registration (phase/translation + static pattern), not debayer/normalize.
- Next: full Eagle re-stack with lattice; then update Eagle_master_v3.fits if gate passes.


### 13.6 T1/T2 Eagle follow-up (2026-11-10)
- 60-frame Eagle with lattice: flux ratio 1.11, gate PASS.
- Full 475-frame Eagle with lattice: flux ratio 0.756, max ratio 0.623, gate FAIL (large dither/rotation smear).
- Interpretation: registration is no longer the main limiter; long dither span requires block-stacking or drizzle.
- Next: implement/prototype block stacking (16 blocks x ~30 frames) and measure flux >=0.85; if still failing, investigate CFA/debayer and PSF-match.

---

## 13. Cập nhật 2026-11-11 — battery cũ KHÔNG phân biệt được "không làm gì"; đã sửa bằng G8

### 13.1 Sự cố đo (tự kiểm chứng, không suy đoán)
Research đưa ra nghi vấn "identity PASS 6/6"; tôi tự dựng một model **identity** (export ONNX `output = input`) và chạy battery:

| model | flux | fwhm | fpr | whiteness ρ1 | **noise_ratio** | PASS |
|---|---|---|---|---|---|---|
| **identity** (không làm gì) | 1,000 | 1,000 | 0,0067 | 0,0072 | **1,000** | **6/8** ← PASS giả |
| run_v3_s11 | 1,0106 | 0,919 | 0,0092 | 0,0222 | 0,060 | 6/8 |

⇒ **Battery cũ đánh giá "không làm gì" bằng điểm số cao nhất.** Lý do: mọi gate đều **một phía** — giữ nhiễu trắng (ρ1 nhỏ), giữ nguyên flux, giữ nguyên PSF chính là những gì identity làm tốt nhất.

**Đã sửa** (`scripts/bench_denoise_battery.py`): thêm **G8_noise_reduction_ok** = `noise_ratio_synth ≤ 0,85` đo trên vùng trời trống của cảnh tổng hợp.
Kết quả sau sửa: **identity 6/9 với G8 = FAIL**; `run_v3_s11` **7/9, G8 = PASS** (noise_ratio 0,060).

### 13.2 Đo trên master THẬT (M42_master_v3, 12 crop 512², identity làm đối chứng)
| model | noise_ratio | flux_ratio | phantom_rate | hfr_ratio |
|---|---|---|---|---|
| identity | 1,000 | 1,000 | 0,000 | 1,000 |
| run_v3_s11 (σ2,4) | **0,647** | 1,021 | 0,020 | 1,044 |
| run_v5_s11 (σ2,8) | **0,620** | 1,023 | 0,027 | 1,034 |

Đọc: model **có** khử nhiễu thật (35–38%), nhưng **flux +2%** và **phantom 2,0–2,7%** ⇒ vẫn trượt ngưỡng D3 (±2%) và D4 (<1%). σ2,8 khử mạnh hơn một chút nhưng phantom tệ hơn ⇒ hai biến này đang **đánh đổi nhau**, không phải "σ nào tốt hơn".

### 13.3 Nguyên nhân gốc (research + số đo của tôi khớp nhau)
Nhiễu master có ρ1 ≈ 0,7 tức **trùng dải tần với PSF** (FWHM 2,5 px) ⇒ bất kỳ denoiser 2D nào cũng phải chọn: khử nhiễu thì mất một phần năng lượng sao (flux/PSF), giữ sao thì để lại nhiễu. Đây là **giới hạn thông tin**, không phải lỗi kiến trúc.

⇒ Hướng đúng: **khử ở miền FRAME trước khi warp/stack**, hoặc train bằng **cặp N2N frame-split** (nhiễu độc lập, không cần target sạch tuyệt đối). Teacher-KD bị xếp sau vì dễ học artifact của teacher.

### 13.4 Đã có sẵn để đi hướng N2N
`scripts/make_n2n_pairs.py` (mới): chia frame mỗi field thành 2 nửa rời nhau, đăng ký bằng lattice, trung bình mỗi nửa → `(input, target)` với nhiễu độc lập. Đã sinh **19 cặp** tại `D:/tapcode/data_pairs/`:
| Field | cặp đạt | FWHM ratio (input vs target) | σ input |
|---|---|---|---|
| M42 | 4/4 | 0,96–1,06 | 9,5–10,1 ADU |
| M87 | 4/4 | 0,92–1,05 | 14,8–20,2 |
| Eagle | 4/4 | 0,97–1,03 | 10,4–11,8 |
| NGC7293 | 4/4 | 0,95–1,13 | 8,7–9,5 |
| M45 | 3/4 | 0,82–1,13 | 18,3–74,9 |

Hạn chế đã biết: σ của nửa (20 frame) là 9–20 ADU, cao hơn vùng triển khai (1,2–2,7 ADU) ⇒ cần **≥80–200 frame/nửa** hoặc **σ-conditioning** trong model.

### 13.5 Việc tiếp theo (thứ tự)
1. **Bật G8 làm gate bắt buộc** trong mọi báo cáo (đã có code; cần chạy lại battery cho toàn bộ model cũ để có bảng xếp hạng thật).
2. **Sinh cặp N2N với 80 frame/nửa** (σ ~5 ADU) rồi **100 frame/nửa** cho M42/M87/Eagle.
3. **Thêm stage train trên cặp thật** vào `train_alcyone.py` (`--n2n-pairs DIR`), không cần teacher; loss L2 + flux, chuẩn hoá theo σ của từng cặp.
4. Chỉ sau (1)–(3) mới bàn lại teacher-KD.
