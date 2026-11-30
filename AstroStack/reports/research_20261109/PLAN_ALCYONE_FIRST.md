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
| **D9** | **Giữ tín hiệu yếu nhất của tinh vân** (user 2026-11-17; phản ví dụ: Seestar S30 Pro xử lý kèm stack ăn mất bụi/cấu trúc diffuse) | trên master thật giàu nebula (M42/M45 v3), `alcyone_lab/bench_faint_diffuse.py`: **corr40 ≥ 0,90** · **faint_ratio ∈ [0,95; 1,05]** (band 1,5–5σ trên σ=40 px, mask sao >8σ dilate 6 px) · **sky_noise ≤ 0,85** · 0 NaN. Control identity phải = 1,0000 cả 4 (tự kiểm chứng thước đo, không phải ứng viên) |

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

---

## 14. Kiểm kê 2026-11-16 + plan train ĐỘC LẬP (AP-25)

> Bối cảnh (chủ dự án, 2026-11-16): AstroStack đang xây dở (AP-4 M3b, working tree 82 file dirty), **chưa gắn model mới được**. Alcyone train **riêng, độc lập**, không đụng `src/astrostack`. Roadmap: việc nằm ở **AP-25**; AP-22 (nối Chronos) vẫn 🔒.

### 14.1 Trạng thái đo được (mọi số lấy trực tiếp từ file `battery.json`/`status.json`/log, không suy đoán)

| run | seed | σ / corr | iters | onnx | battery (verdict) | ghi chú |
|---|---|---|---|---|---|---|
| `run_v5_s11` | 11 | 2,8 / 0,0 | 30k | ✅ | **FAIL G1 (fpr 0,0158) / G2 (null) / G6 (fwhm 0,846)**; G3/G4/G5 pass (flux 1,012, ρ1 0,052); **thiếu G8** — battery chạy trước bản thêm G8 | **tốt nhất hiện có** |
| `run_v5_s12` | 12 | 2,8 / 0,0 | 8,5 % (2550/30k) | ❌ | — | chết 17:50 11-11, rc=0 nhưng không onnx ⇒ script tự dừng; **chưa root-cause** |
| `run_v4_s11` | 11 | 4,0 / 0,72 | 30k | ✅ | FAIL G1/G2/G3/G6 (flux 1,045, fwhm 1,334, ρ1 0,597) | đúng spec §12.4, nhưng fwhm tệ hơn v5 |
| `run_v4_s12` | 12 | 4,0 / 0,72 | 30k | ✅ | FAIL G3/G6 (fpr 0,0133 pass, ρ1 0,512) | ρ1 cao bất thường cho corr 0,72 |
| `run_v3b_s21` | 21 | 2,4 / ? | 30k | ✅ | FAIL G1/G2/G6 (fwhm 0,833) | |
| **kho** `astro_models/alcyone.onnx` | — | — | 20k pretrain, real 0, KD w_kd 1,0 teacher=null | ✅ | canary@16 = **−2,81** (âm) | bản v1 cũ — **không đại diện** cho run nào sau 11-11; AP-22 khi mở **không được gắn file này** |

Trên master thật (M42 v3, 12 crop — §13.2): `run_v5_s11` noise ×**0,620** / flux **1,023** / phantom **0,027** / hfr 1,034; `run_v3_s11` noise 0,647 / flux 1,021 / phantom 0,020. ⇒ Model **có khử nhiễu thật −35…38 %**, nhưng flux +2,3 % và phantom 2,0–2,7 % ⇒ **D3 (±2 %) và D4 (<1 %) vẫn trượt** — trùng kết luận §13.3: ρ1≈0,7 trùng dải PSF, giới hạn thông tin của denoiser 2D.

### 14.2 Ba phát hiện của lần kiểm kê này
1. **Plan–execution drift**: spec §12.4 chốt σ4,0/corr0,72 (v4 chạy đúng), rồi `_v5_train.sh` đổi sang σ2,8/corr**0,0** mà không có card lý do — header script còn tự ghi "measured lag-1 correlation 0.72" ngay trên dòng `CORR=0.0`. Hai cấu hình **chưa từng A/B trên cùng metric thật**.
2. **Battery v5 thiếu G8** ⇒ verdict G1–G7 của mọi run trước 2026-11-11 vẫn còn lỗ hổng "identity PASS 6/6" (§13.1). Xếp hạng model phải chạy lại battery **G1–G8**.
3. **File kho `alcyone.onnx` là bản v1 (20k, KD)** — canary@16 âm ⇒ khi AP-22 mở phải chọn model **từ run đạt D1–D8**, không gắn file kho.

### 14.3 Plan train độc lập (AP-25)

**Nguyên tắc cô lập** (không ảnh hưởng AstroStack):
- Lab tại `D:/tapcode/alcyone_lab/`:
  - `snapshot/` = **worktree ghim commit `88d6337`** của AstroStack (chỉ-đọc; working tree 82 file dirty KHÔNG được dùng). Trainer import `astrostack.ai.alcyone` / `synth_noise` / `train_guard` qua `PYTHONPATH=snapshot/src` — chỉ đọc, không ghi vào `src/`.
  - `train_alcyone_lab.py` = bản sao `scripts/train_alcyone.py` **sửa trong lab** (thêm `--n2n-pairs` ở A6). Mỗi đổi là 1 patch trong `alcyone_lab/patches/`; upstream về AstroStack là bước riêng, làm khi AstroStack hết đóng băng.
  - Output: `astro_models/run_v6_s*/` (không ghi đè run cũ) + `lab_state.json` ghi commit snapshot / σ / corr / seeds.
- GPU: 1 process train, **không chạy stack song song** (bài học §11.5 + T7: stack CPU-backend vẫn cấp ~4,4 GB VRAM).

**Chuỗi việc (không nhảy cóc):**

| # | Việc | XONG khi |
|---|---|---|
| A1 | Dựng lab + snapshot ghim `88d6337`; chạy `scripts/verify_alcyone.py` P1–P7 trên `run_v5_s11` **từ snapshot** | 8/8 pass với đúng số cũ (P1 1,55e-6, P6 0,996) ⇒ snapshot bảo toàn hành vi |
| A2 | Battery lại **G1–G8** cho v5_s11, v4_s11, v4_s12, v3b_s21 (seeds 0 1 2, `--holdout-sigma sidecar`) | bảng xếp hạng có G8; hết nguy cơ identity-pass |
| A3 | A/B σ/corr trên **metric thật** (M42 v3, 12 crop: noise_ratio/flux/phantom): v5 (2,8/0,0) vs v4 (4,0/0,72) | 1 cấu hình thắng bằng số → cập nhật spec §12.4, hết drift |
| A4 | Root-cause `run_v5_s12` chết rc=0 ở 8,5 % (status.jsonl + `_supervise.sh`/watchdog log) | có nguyên nhân + guard, hoặc tái lập được điều kiện chết |
| A5 | Sinh cặp N2N **≥80 frame/nửa** cho M42/M87/Eagle (σ mục tiêu ~5 ADU, gần vùng triển khai 1,2–2,7) | ≥12 cặp/field, FWHM ratio input↔target 0,9–1,1 |
| A6 | Stage `--n2n-pairs` trong lab trainer; train ≥2 seed trên cặp thật | battery G1–G8 + holdout M87 nhánh `holdout_real` (đừng tin `G7_holdout_ok` — §6a) |
| A7 | Chốt: ≥2 seed có CI (median + spread), bảng D1–D8 | ≥2 seed đạt D1–D8 ⇒ mới được gọi là "Alcyone mạnh" theo §0 |

Không ship model nào chưa qua A2/A7. Nếu A3 cho σ2,8 thắng rõ thì M1 noise-adaptive (T8) vẫn là đích dài hạn nhưng không chặn A5–A7.

### 14.4 Lệnh tái lập

```bash
# A1 — dựng lab (chỉ đọc AstroStack)
git -C D:/tapcode/AstroStack worktree add D:/tapcode/alcyone_lab/snapshot 88d6337
PYTHONPATH=D:/tapcode/alcyone_lab/snapshot/src py -3.13 scripts/verify_alcyone.py \
  --model D:/tapcode/astro_models/run_v5_s11/alcyone.onnx \
  --ckpt   D:/tapcode/astro_models/run_v5_s11/ckpt.pt \
  --master D:/tapcode/astro_masters/M42_master_v3.fits

# A2 — battery G1–G8 cho model hiện tại
PYTHONPATH=D:/tapcode/alcyone_lab/snapshot/src py -3.13 scripts/bench_denoise_battery.py \
  --model D:/tapcode/astro_models/run_v5_s11/alcyone.onnx \
  --sidecar D:/tapcode/astro_models/run_v5_s11/alcyone.json \
  --sigma 2.8 --noise-corr 0.0 --seeds 0 1 2 \
  --out D:/tapcode/astro_models/run_v5_s11/battery_g8.json

# A6 — train N2N trong lab (detached, xem bẫy MKL ở [[ai]])
PYTHONUTF8=1 PYTHONPATH=D:/tapcode/alcyone_lab/snapshot/src py -3.13 alcyone_lab/train_alcyone_lab.py \
  --n2n-pairs D:/tapcode/data_pairs --real-iters 0 --pretrain-iters 30000 \
  --batch 16 --crop 128 --seed <S> --out-dir D:/tapcode/astro_models/run_v6_s<S> \
  --ckpt-every 2500 --status-every 50
```

> [!note] Trạng thái AP-25
> A1–A4 **đã thực thi 2026-11-17** (kết quả ở §14.5); A5 đang chạy; A6–A7 mở. Trạng thái công việc ghi ở [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] AP-25; trang này là plan kỹ thuật, không giữ backlog.

### 14.5 Thực thi A1–A4 (2026-11-17, phiên 16) — số đo từ lab, snapshot ghim `88d6337`

**Vận hành lab:** mọi job đặt `TMPDIR/TEMP/TMP` về `D:/tapcode/alcyone_lab/tmp` — ổ C chỉ còn ~21 GB (94 %), không cho job dài ghi cache lên C. Log: `alcyone_lab/a{2,2b,3,5}_*.log`.

**A1 — verify từ snapshot: PASS mục đích cô lập, +1 phát hiện model.**
`verify_alcyone.py` trên `run_v5_s11` × M42 v3 chạy hai lần (PYTHONPATH snapshot vs working tree): **giống hệt từng chữ số** ⇒ snapshot bảo toàn hành vi. Kết quả: **9/10 PASS** (P1 2,15e-6 · P2 bias +0,032 · noise ×0,794 · P3 0 NaN · P4 0,033 · P6 1,000 · P7 dev 5 ADU · P8 @16 = 1,042, @32 = 1,011) — **P5 chroma FAIL: max|chroma diff| = 7,81e-3 (tol 1e-3, 7,8×)**. Số cũ §8 (3,7e-4) là của run_s1 × NGC7293 v2; v5_s11 lệch chroma là **tính chất model mới phát hiện** — nhất quán với cảnh báo ΔE ở AP-22; phải vào gate khi A6/A7.

**A2 — battery G1–G8 (seeds 0 1 2, `--holdout-sigma sidecar`), protocol uniform corr=0,0:**

| run | điểm | gate FAIL | flux | fwhm | fpr | ρ1 | G8 (noise synth) |
|---|---|---|---|---|---|---|---|
| `run_v5_s11` | 4/9 | G1, G2, G6 | 1,012 | 0,846 | 0,0158 | +0,052 | **0,061** |
| `run_v4_s11` | 4/9 | G2, G3, G6 | 1,004 | 0,765 | 0,0150 | −0,571 | 0,452 |
| **`run_v4_s12`** | **5/9 (best)** | G2, G3 | 1,034 | 0,919 | 0,0092 | −0,601 | 0,448 |
| `run_v3b_s21` | 4/9 | G1, G2, G6 | 1,010 | 0,833 | 0,0158 | +0,077 | 0,059 |

A2b — chạy lại v4 theo protocol riêng (corr=0,72 như khi train): `run_v4_s12` **5/9 giữ nguyên** (fails G3, G6; fwhm 0,887); `run_v4_s11` tụt 3/9 (fwhm 1,334). Verdict v4_s12 ổn định theo protocol; G2/G3 fail là của chung (null + whiteness trên synth). Không model nào pass; identity-control của §13.1 đã chứng minh G8 là gate phân biệt — **tất cả 4 model đều PASS G8** ⇒ không còn model "không làm gì" trong bảng.

**A3 — A/B σ/corr trên holdout thật M87 v3 (cả hai model cùng train M45+M42 v3, M87 unseen; 24 crop, sidecar σ):**

| cấu hình | flux_ratio | noise_ratio | phantom |
|---|---|---|---|
| v5: σ2,8 / corr 0,0 | 1,077 (**+7,7 %**) | ×0,434 | 4,25 % |
| **v4: σ4,0 / corr 0,72** | **1,027 / 1,029 (s11/s12, +2,7…2,9 %)** | **×0,175** | **0,00 %** |

⇒ **Verdict bằng số: cấu hình v4 (σ4,0, corr 0,72) thắng rõ trên field thật** — flux gần contract hơn (2,7–2,9 % vs 7,7 %), khử nhiễu mạnh hơn 2,5×, phantom = 0. **Drift của `_v5_train.sh` (σ2,8/corr0,0) bị bác; spec §12.4 được phục hồi.** Ghi chú: `G7_holdout_ok` = null vì M87 crops chỉ có median 2 sao (< min 10 sao của gate sao) — số flux/noise/phantom vẫn hợp lệ như phép đo; `G7_holdout_ok` không được tin (§6a).

**A4 — root-cause `run_v5_s12` chết rc=0: GPU driver, không phải bug code.** Windows System log có **`nvlddmkm` Event 153 lúc 17:50:46** — đúng cửa sổ chết (status cuối 17:50:41, log "onnx=no" 17:50:47). Vòng lặp train không có try/except nuốt exception ⇒ crash thuần phải ra rc≠0; chết không có traceback + rc=0 = tiến trình bị giết ngoài (driver event). **Patch lab L1** (`alcyone_lab/patches/L1_death_reason.md`, áp vào `train_alcyone_lab.py`): bọc stage pretrain, ghi `death_reason.json` (exc_type/message/cuda_related), `SystemExit(1)`; call-side hợp đồng `(rc==0 AND không onnx) = DEAD(no-reason)`. Kill cứng (TerminateProcess) vẫn vượt handler — nên guard thật sự là queue script phải dán nhãn đúng.

**A5 — đang chạy** (`a5_pairs.log`, bắt đầu 02:43:56): `make_n2n_pairs --field M42 M87 Eagle --pairs 6 --frames-per-half 80 --out D:/tapcode/data_pairs_80` (frame đủ: 378/427/475; pair được phép tái dùng frame across pairs — chỉ rời nhau trong pair). Dự kiến σ_pair ~4,7–10 ADU (mục tiêu ~5). A6 (stage `--n2n-pairs` trong lab trainer = patch L2) chỉ bắt đầu sau khi A5 có ≥12 cặp ok/field.

### 14.6 D9 — gate "giữ tín hiệu tinh vân yếu nhất" (user 2026-11-17) + baseline đầu tiên

A5 **xong hoàn hảo 18/18 cặp ok** (02:59:14): M42 σ 5,1 · Eagle σ 5,5–5,9 (đúng mục tiêu ~5 ADU), M87 σ 8,5–9,5. Patch **L2** smoke pass (19 cặp legacy, pretrain 2 + n2n 5 steps, export ONNX GPU).

**Gate D9** thêm vào DoD (§0): `alcyone_lab/bench_faint_diffuse.py` — identity control trả **đúng 1,0000 cả 4 chỉ số** trên M42 v3 (thước đo tự kiểm chứng sạch, band 920 027 px). Baseline:

| run | corr40 | faint_ratio | core_ratio | sky_noise | D9 |
|---|---|---|---|---|---|
| identity (control) | 1,0000 | 1,0000 | 1,0000 | 1,0000 | (không denoise — chỉ kiểm thước) |
| `run_v4_s12` | 0,9992 | **1,0330** | 1,0150 | 0,8271 | **PASS** (faint +3,3 % — sát trần +5 %, đúng hành vi "cộng flux faint" đã biết của D3) |
| `run_v5_s11` | 1,0000 | 1,0189 | 1,0038 | 0,7981 | PASS |

⇒ Chưa model nào **ăn** bụi trên M42 (Seestar-style thất bại chưa tái hiện); rủi ro thật là **cộng** flux faint. v6 sẽ đo lại khi xong; D9 vào **A7** làm gate bắt buộc cạnh battery G1–G8.

---

## 14.7 A6 = ĐỎ — stage N2N ăn tín hiệu yếu; gate bắt được (2026-11-17, phiên 17)

**Việc đã làm**: patch L2 (`--n2n-pairs/--n2n-iters/--n2n-exclude-fields`) smoke pass ⇒ queue v6 chạy
`run_v6_s11` **xong trọn vẹn** (pretrain 30k σ4,0/corr0,72 + N2N 15k trên M42+Eagle, M87 giữ holdout) rồi
dừng theo yêu cầu user khi `run_v6_s12` đang pretrain step 11500/30000 (ckpt 12500, `--resume` tiếp được;
kill chủ động nên không có `death_reason.json` — đúng hợp đồng L1).

**Số đo (đo lại được; file: `run_v6_s11/battery_g8_v6.json`, `alcyone_lab/d9_run_v6_s11_M42.json`,
`alcyone_lab/tmp/diag_v6s11_s*.json`)**:

| phép đo | v4_s12 (không N2N) | **v6_s11 (có N2N)** |
|---|---|---|
| battery flux_ratio | **1,034** | **0,281** (σ4,0 sidecar/corr0,72) · 0,431/0,514/0,540 @ σ4/7/9,5 |
| battery fwhm | 0,919 | 0,894 |
| verify P6 **sao thật** | — | **0,999 PASS** |
| verify **P8 faint @16/@32 ADU** | — | **0,602 / 0,542 FAIL** |
| verify P4 seam | 0,033 | **1,065 ADU FAIL** |
| verify P5 chroma | — | 7,81e-3 FAIL (từ pretrain, như v5) |
| **D9 faint band (M42)** | **1,033** | **0,724 FAIL** (corr40 0,949) |

**Đọc trung thực**: sao sáng **không** bị ăn (P6 0,999); **tín hiệu yếu bị ăn nặng** — nguồn faint tổng hợp
mất 40–46 %, bụi tinh vân mất **28 %**. Đây **chính xác** là kiểu thất bại Seestar mà user cấm ở D9. Điều
đáng mừng duy nhất: **G5 + P8 + D9 chặn nó trước khi kịp nối vào AstroStack** — đúng lý do gate tồn tại.

**Nguyên nhân cô lập được bằng đo (không suy đoán)** — cặp N2N sai domain triển khai:

| đại lượng | cặp `data_pairs_80` | master triển khai |
|---|---|---|
| độ phân giải | **1920×1080** (superpixel green) | **3840×2160** (full-res RGB) |
| FWHM sao (moment, cùng estimator) | 4,07 spx ⇒ **≈8,1 px sensor** | **5,04 px** |
| σ | 5,1 | 8,1 |
| kênh | luma đơn lặp 3× (chroma ≡ 0) | RGB thật |

⇒ N2N dạy net "sao rộng ~1,6× và chroma bằng 0" rồi triển khai lên ảnh nét hơn ⇒ residual quá tay ở
vùng faint. σ-pin (4,0 vs 5,1–9,5) **không phải** nguyên nhân chính: tăng σ của battery chỉ đưa flux từ
0,43 lên 0,54.

**Sửa theo thứ tự ưu tiên (mỗi bước có gate riêng, chưa chạy)**
- **F1** `--n2n-scale2`: upscale cặp ×2 để khớp thang triển khai (A/B rẻ, kiểm tra thẳng giả thuyết scale).
- **F2** `--n2n-ratio` + early-stop theo **P8/D9 trong vòng train** (chặn từ trong, không chỉ hậu kiểm).
- **F3** builder cặp **full-res** (debayer per-frame → mean từng nửa) nếu F1 chưa đủ.
- **F4** chroma: hoặc sinh cặp RGB thật, hoặc siết contract `mode="luma"` (dừng hứa giữ màu bằng luma-only).
- A7 (CI ≥2 seed) **hoãn** cho tới khi F1–F2 xanh — chạy 2 seed trên pipeline sai domain chỉ tốn GPU.

---

## 14.8 A/B domain (armA vs armB) — giả thuyết ĐÚNG nhưng CHƯA ĐỦ (2026-11-17, phiên 17)

Thiết kế (một biến duy nhất): **cùng init** `run_v4_s12/ckpt.pt`, **cùng ngân sách**
5000 step N2N, **cùng lr 1e-4 cosine dựng lại**, batch 16 crop 128 σ4,0 — chỉ đổi **domain của cặp**.
`armA = data_pairs_80` (half-res superpixel luma, σ 5,1, PSF tương đương 19,9 px),
`armB = data_pairs_full` (full-res RGB, σ 8,6–9,7, PSF 8,3–10,0 px ≈ master 7,7 px).
Script: `alcyone_lab/_ab_n2n.sh`, log `ab_n2n.log`, bảng tổng hợp tự in cuối log.

| arm | gates | battery flux | battery fwhm | D9 faint | D9 noise | master star | master faint |
|---|---|---|---|---|---|---|---|
| `v4_s12` INIT (không N2N) | 5/9 | **1,034** | 0,919 | **1,033** | 0,827 | **1,009** | **1,038** |
| `v6_s11` old pairs 15k | 4/13 | **0,281** | 0,894 | 0,724 | 0,796 | 0,742 | 0,735 |
| **armA** old pairs 5k | 4/9 | **0,280** | 0,750 | 1,134 | 0,774 | 0,825 | 0,833 |
| **armB** full-res pairs 5k | 4/9 | **0,820** | 0,987 | 0,936 | **0,659** | 0,804 | **0,678** |

Đọc trung thực, hai kết luận trái nhau một phần:
1. **Giả thuyết domain ĐƯỢC xác nhận trên battery**: 5000 step trên cặp half-res tái hiện gần đúng
   thảm hoạ 15k step của v6 (`0,280` ↔ `0,281`) ⇒ đủ 5k step để repro, và cặp full-res nâng battery
   flux từ **0,280 → 0,820** (2,9×), fwhm 0,750 → 0,987, D9 faint 1,134 → 0,936.
2. **NHƯNG sửa domain là CHƯA ĐỦ**: trên master (đúng nơi cần đạt), armB vẫn **mfaint 0,678 / mstar 0,804**,
   trong khi INIT (chưa hề fine-tune) là **1,038 / 1.009**. Tức stage N2N — dù đúng domain — vẫn ăn tín hiệu
   yếu ở deployment. Phải nói thẳng: **armB không phải model để ship**; nó chứng minh hướng đi, không chứng minh đích đến.

Cơ chế thứ hai còn nghi (chưa cô lập, sẽ đo bằng sweep cường độ):
- **target N2N chính là ảnh nhiễu** (σ 8,6 ≈ đúng mức triển khai): N2N chỉ hội tụ về conditional mean cho
  **thuần L2**; loss của ta còn `w_mf 1.0` (matched-filter) + `w_flux 0.5` tính trên **target nhiễu** ⇒ có thể
  đang dạy net "dọn cả cấu trúc" khi cấu trúc trong target cũng bị nhiễu làm hỏng.
- **quên miền (catastrophic forgetting)**: lr 1e-4 × 5000 step trên net 1,08 M tham số là mức fine-tune mạnh;
  D9 noise của armB rơi 0,827 → 0,659 (dọn mạnh hẳn) đi kèm mfaint giảm — dấu điển hình của over-training.
- σ contract (pin 4,0 vs cặp 8,6–9,7) còn là biến chưa siết (đã thấy flux đổi theo σ ở §14.7).

**Sweep đang chạy** (`_ab_n2n_strength.sh`, domain cố định = full-res, chỉ đổi cường độ):
armC lr 2e-5 / 2000 step, armD lr 5e-6 / 1500 step. Tiêu chí DỪNG sweep: tìm cấu hình
`mfaint ≥ 0,98` **và** `mstar ≥ 0,98` **và** `D9 noise ≤ 0,85`; nếu không tồn tại ở bất kỳ cường độ nào ⇒
kết luận N2N-on-master-target là cụt và quay lại hướng "denoise ở miền frame, trước stack" (§13.3).

---

## 14.9 Sweep cường độ = ÂM — hướng "N2N trên cặp half-stack" bị bác bằng đo (2026-11-17, phiên 18)

Thiết kế (§14.8 đã ghi trước stop rule): domain **cố định** = cặp full-res, chỉ đổi cường độ fine-tune.
Script `alcyone_lab/_ab_n2n_strength.sh`, log `ab_strength.log`.
**ACCEPT = mstar ≥ 0,98 ∧ mfaint ≥ 0,98 ∧ D9 noise ≤ 0,85.**

| arm (lr/step) | battery flux | battery fwhm | D9 faint | D9 noise | master star | master faint | ACCEPT |
|---|---|---|---|---|---|---|---|
| **INIT v4_s12 (không N2N)** | 1,034 (§14.5) | 0,919 | **1,033** | 0,827 | **1,009** | **1,038** | tham chiếu |
| armB 1e-4 / 5000 | 0,820 | 0,987 | 0,936 | **0,659** | 0,804 | 0,678 | no |
| armC 2e-5 / 2000 | 0,467 | 1,471 | 0,717 | 0,768 | 0,875 | 0,875 | no |
| armD 5e-6 / 1500 | 0,790 | **1,447** | 0,950 | 0,776 | **0,970** | **0,986** | no (trượt mstar 0,010) |

**Đọc được gì (đây là kết luận, không phải mô-men thất vọng):**
1. Xu hướng **đơn điệu theo cường độ**: master faint 0,678 → 0,875 → 0,986 và master star 0,804 → 0,875 → 0,970 khi lr/step giảm. Nghĩa là **arm nhẹ nhất chỉ đang tiến về INIT** — lợi ích N2N biến mất nhanh hơn cả phần hại. Lợi còn lại duy nhất ở armD là D9 noise 0,827 → 0,776 (dọn thêm ~6 %), đổi lấy **battery fwhm 1,447** (PSF *rộng hơn* 45 %, G6 fail nặng) và mstar −3 %. **Không arm nào đạt gate ⇒ stop rule kích hoạt.**
2. **Cơ chế đã cô lập được** (số đo §14.5/§14.7 + sweep): cặp N2N có **PSF bản thân nó rộng hơn** deployed scene — fwhm cặp full-res 8,3–10,0 px (80 frame/nửa, residual đăng ký + dither) vs master 7,7 px vs battery synth (Moffat ~2,5 px ở thang triển khai). Net học "cấu trúc rộng hơn cỡ PSF-cặp mới là tín hiệu" ⇒ trên synth nó **làm mượt** (fwhm ratio 1,45), trên master nó **ăn faint**. Đúng cảnh báo ghi ngay trong docstring của `make_n2n_pairs.py`: *"a target with a different PSF than the input teaches blur"* — lần này chính target/input cùng PSF-cặp nhưng khác PSF-triển-khai.
3. Vì cơ chế nằm ở **thống kê của target**, không phải lr/step hay độ phân giải, nên F1→F2→F3 đã đi hết và **hướng "N2N trên cặp half-stack" bị bác có bằng chứng**. Không đổ thêm GPU vào nó.

**Model tốt nhất hiện tại vẫn là `run_v4_s12`** (battery 5/9, D9 faint 1,033, master star 1,009 / faint 1,038) — không có model N2N nào vượt được nó.

**Hai đường kế tiếp (cần chủ dự án chọn — hai phương án bên dưới):**
- **(a) Denoise ở miền FRAME trước stack** — cặp = hai frame đơn độc lập đã đăng ký (σ target ≈ σ frame ~70 ADU, PSF = PSF frame, khớp bản chất), chính là chỗ Seestar làm (`raw_denoise`/`wide_denoise` trong `zwoair_imager`, card 54). Giá thật: đổi vị trí denoise trong pipeline ⇒ gate phải là **end-to-end trên stack của frame đã denoise** (D9 + fwhm + photometry), không còn là denoise master. Rủi ro đã biết từ §13.3: ρ1 của nhiễu frame ≈ 0,7 trùng dải PSF.
- **(b) Bỏ nhánh N2N, sửa 3 defect còn lại của mô hình synthetic** — G2 null, G3 whiteness (ρ1 −0,60 ở protocol corr 0,72) và **P5 chroma 7,8e-3 (tol 1e-3)** — bằng cách đổi loss/data synthetic, không đụng pipeline, giữ nguyên D9 1,03. Rẻ và đi thẳng vào "không phá màu" mà user lo.

---

## 14.10 Hướng (b) — ba defect còn lại, hai cái là THƯỚC SAI, một cái là KIẾN TRÚC (2026-11-17, phiên 19)

User chốt: làm theo khuyến nghị (b). Chi tiết công cụ + số đo đầy đủ: `alcyone_lab/patches/L4_arch_v2_upsample.md`.

**1. G3 whiteness (ρ1 −0,601) KHÔNG phải tính chất nhiễu — là lattice chu kỳ 2 của `ConvTranspose2d`.**
Đo trên đúng scene của battery (`_scene`, crop 128, σ4,0, sky patch 48×48, model `run_v4_s12`):

| protocol | input lag-1 (dọc) | output lag-1 | output lag-2 | output lag-1 (ngang) |
|---|---|---|---|---|
| corr **0,0** (trắng) | **+0,003** | **−0,599** | **+0,196** | −0,582 |
| corr 0,72 | +0,738 | +0,541 | +0,281 | +0,578 |

Nhiễu trắng vào, đầu ra có lag-1 âm + lag-2 dương = chữ ký kinh điển của transposed-conv stride 2
(`AlcyoneUNet.u1/u2/u3`). Ở protocol corr 0,72 nhiễu thật che đi ⇒ **G3 chỉ có nghĩa trên scene trắng**
(ghi vào doc của gate khi upstream). fixing: **arch v2** — `_Up2 = interpolate(bilinear ×2) + Conv3×3`,
mọi thứ khác giữ nguyên (kể cả **seed 12** ⇒ cùng thứ tự dữ liệu), tham số 1,08 M → 1,20 M.

**2. P5 chroma "FAIL 7,8e-3" là lỗi thước.** `verify_alcyone.py` đòi `max|Δchroma| < 1e-3` **ADU** trên
master **chưa trừ bệ 1155 ADU**. Cùng nội dung, chỉ đổi bệ: cd 1,953e-3 (bệ đủ) → 9,766e-4 (trừ sky) →
**1,431e-6** (×1e-3), với **sai số tương đối không đổi ≈ 3e-7** = float32 cancellation trong
`out − luma(out)`. Đường cộng `d = dl + chroma` rồi feather-mean là đúng (chroma giống nhau mọi tile).
⇒ Tol phải là **tương đối** (đề xuất 1e-5) và ghi kèm pedestal. Chưa sửa file production (đang đóng băng);
lab dùng `verify_alcyone_lab.py`.

**3. G2 null bias +4,59 ADU** (trần 0,1·σ_null = 1,79) — defect thật còn lại, **chưa cô lập**. Ghi chú
từ chính docstring `AlcyoneUNet`: residual_scale 1,0 để sàn +4–6 ADU, 3,0 đã chọn mà vẫn còn ⇒ khả nghi
kế tiếp là số hạng flux trong loss (w_flux 0,5) hoặc sky per-crop. Để riêng một thì nghiệm sau khi v2 có số.

**Bug công cụ bắt được nhờ v2** (sẽ xảy ra với mọi arch dùng interpolate): torch 2.11 +
`use_deterministic_algorithms(True)` + export ONNX từ model trên CUDA chết ở
`_decompositions.py:4067 (x+1).clamp(max=inp_size-1)` — "max is on cpu". Sửa: trace export từ CPU.
Bằng chứng export trung thực: **P1 trên model v2 = 4,77e-07** (tol 1e-4).

**Run đang chạy**: `run_v7_s12_v2up` (`_v7_upinterp.sh`, detached, ETA ~3h, 2,84 step/s vs 4,0 của v1
⇒ interpolate+3×3 đắt hơn ~1,4×). Loss đi đúng đường cong reference (22,6→19,4→16,9 ↔ v4: 22,5→16,8).
Tự đánh giá: battery **cả hai protocol** + verify_lab P1–P8 + D9 M42 + flux_probe master.
**Tiên đoán có thể sai được** (ghi trước để sau khỏi biện hộ): v2 ⇒ `|ρ1| → ≤0,10` (G3 xanh),
fwhm/flux không lùi; nếu G2 vẫn +4,5 ADU thì chứng tỏ G2 không phải hệ quả của checkerboard.

---

## 14.11 Tốc độ train: lever thật là kernel, không phải Python (2026-11-17, phiên 20)

Bằng chứng đầy đủ + parity test 3 tầng: `alcyone_lab/patches/L5_gradnorm_and_speed_levers.md`,
`alcyone_lab/bench_step.py`, `alcyone_lab/tmp/bench_lever2.py`.

**Giả thuyết sai, đo ra sai**: 36 lần `.item()`/step (grad-norm loop, 36 = số tensor tham số) chỉ chiếm
**1,01×** khi bỏ. L5 vẫn giữ làm mặc định vì parity chứng minh **weights bitwise equal** (và rel_diff
gn 4,48e-08 trên cùng grads) — miễn phí, không đổi trajectory.

Phân rã step (arch v2, batch 16, crop 128, **đang tranh GPU với run_v7** ⇒ tin tỷ lệ, không tin tuyệt đối):

| phần | ms/step | tỷ lệ so với hiện tại |
|---|---|---|
| data prep numpy→GPU | 55,1 | — |
| forward fp32 | 38,0 | — |
| alcyone_loss (mf+flux) | 45,6 | — |
| **full step fp32 + deterministic ON (hiện trạng)** | **556,6** | 1,00× |
| full step fp32 + deterministic OFF | 388,3 | **1,43×** |
| full step **bf16 autocast** + deterministic ON | 272,9 | **2,04×** |
| full step **bf16 autocast** + deterministic OFF | **97,6** | **5,71×** |
| batch 32 (fp32 det ON) | 1224,6 | 1,19× throughput |
| channels_last / cudnn.benchmark | ~711 | 1,02× = trong nhiễu |

Kết luận: chi phí nằm ở **conv backward fp32 trong chế độ deterministic**. Kèm hai sự thật phụ:
arch v2 chậm hơn v1 **1,47×** (352 vs 240 ms/step) — trả giá cho việc sửa checkerboard; và bài học
phương pháp: lần chạy parity đầu báo lệch 1,7 % chỉ vì **test quên bật deterministic** như trainer —
test phải cùng chế độ determinism với đối tượng.

**Ba lựa chọn tăng tốc (theo mức rủi ro hợp đồng)**
1. **bf16 autocast, vẫn deterministic** — 2,04×, ONNX xuất vẫn fp32 (autocast chỉ đổi compute khi train),
   hợp đồng tái lập giữ nguyên. Điều kiện: chạy lại battery G1–G8 + verify P1–P8 + D9 (chất lượng quyết
   định, không phải tốc độ).
2. **tắt deterministic** — thêm 1,43× (tổng ~2,9×) nhưng **đổi hợp đồng tái lập** (plan §13.5 ghi
   determinism là hợp đồng) ⇒ nếu bật thì ghi cờ vào `lab_state.json` + sidecar và bỏ mọi so bit-for-bit.
3. **arch v3 = PixelShuffle** (1×1 conv + depth-to-space thay interpolate+3×3): mục tiêu sửa lattice
   mà lấy lại tốc độ v1 — chưa đo, là ứng viên rẻ nhất về lâu dài.
Không làm: batch 32 (1,19×), channels_last/benchmark (nhiễu), tối ưu data prep (55 ms chỉ đáng khi
step xuống ~100 ms).

---

## 14.12 Quyết định: **chưa dùng model AI bên ngoài để train Alcyone** — và bằng chứng (2026-11-17, phiên 21)

Câu hỏi của chủ dự án: "có dùng mấy model AI kia (Seestar đã giải mã, SwinIR, ZWO onnx) để huấn luyện model mình chưa, hay chưa tới lượt?"

### Trạng thái thật: CHƯA dùng, và đường vào KD hiện rất hẹp
- **16/16 run** trong `astro_models/run*/alcyone.json`: `teacher = None` (dù `w_kd = 1,0` ghi trong sidecar — số này
  vô hiệu khi teacher rỗng). Alcyone tới nay chỉ học từ **synthetic + master M45/M42 v3**.
- `_load_teacher` (`train_alcyone_lab.py:125`) chỉ nhận **safetensors** có shape khớp `AlcyoneUNet` — nên ZWO ncnn
  (`SSM1`/ncnn binary), ZWO RKNN, SwinIR `.pth` **không thể** nạp vào làm teacher nếu không viết adapter. Tức "bật cờ"
  là không có; phải làm đường dẫn teacher riêng.

### Bốn model ngoài, đo/đọc từng cái (không suy đoán)
| model | là gì (bằng chứng) | dùng được để train? |
|---|---|---|
| ZWO app-side `ai_denoise` (ncnn, U-Net 4 tầng, ~3,9 M tham số, contract u8 0–255) | đã giải mã + **chạy được** bằng pyncnn (card 54 §1–§2) | ❌ chính là dòng model mà user mô tả "ăn mất bụi"; và contract đầu vào của app (**pre-stretch, R1**) chưa tái lập ⇒ chưa đo công bằng được |
| ZWO on-device `dnoise_1*.rknn` (INT16 DFP, mạng gốc **Caffe**, `target_platform RV1126`) | card 54 §3 | ❌ không chạy trên PC (cần NPU + rknn-toolkit Linux); đây là engine **trên scope**, tức nguồn của hành vi cần tránh |
| `best_unet256_fp16.onnx` (scope, 8,3 MB fp16, Tanh-bounded) | **vừa đo tại phiên này** | ❌ **không phải denoiser ảnh→ảnh**: với 5 contract khác nhau (z-score, linear 0–1, u8-scale, asinh, ADU thô) output **không tương quan** với input (corr −0,062 … +0,256) và nằm trong (−1, 1). Nhiều khả năng là **segmentation/mask** (khớp `skyseg_int8_rknn2.rknn` trong cùng thư mục) |
| SwinIR `005_colorDN…noise50` (`Downloads/model/`) | model khôi phục ảnh **thường**, noise level 50/255 | ❌ domain sai (không astro, không tuyến tính ADU, không PSF undersampled 2 px) |

⇒ **Không có model ngoài nào hiện tốt hơn `run_v4_s12` của ta trên thước của ta.** Dùng chúng làm teacher lúc này =
distill đúng cái **phản ví dụ** mà D9 được dựng ra để chặn. Đây là lý do kỹ thuật để trả lời "chưa tới lượt", không phải
do thiếu thời gian.

### Cái ĐÁNG dùng ngay (rẻ, không tốn GPU)
1. **Đối chứng/baseline kém**: chạy ZWO `ai_denoise` qua đúng bench D9/G của ta (sau khi xong R1 pre-stretch) để có câu
   "model thương mại của ZWO trên chính master của ta cho faint_ratio = X" — tư liệu cho AP-22 và cho D9.
2. **Tài liệu thiết kế pipeline** (đã dùng): dual-stack comet+star rồi blend, `remove_stars` per-frame, `raw_dnoise`
   trước debayer, `wide_denoise`, `drizzle2x` (card 54 §3) — đây là thứ đáng bắt chước về **vị trí**, không phải trọng số.
3. **Teacher hợp lệ duy nhất hiện có** = **chính model đạt gate của ta** (self-distillation cho seed khác), vì cùng
   kiến trúc nên `--teacher` dùng được ngay. Chỉ làm **sau** khi có ≥1 model đạt D1–D9 — nếu không sẽ distill cả lỗi.

### Thứ tự ưu tiên giảm rủi ro (thay cho việc mượn model)
| # | Rủi ro | Mức | Việc |
|---|---|---|---|
| R1 | **G2 null bias +4,59 ADU** chưa rõ nguyên nhân | **cao** — cộng sáng nền ở ảnh yếu, hỏng photometry/ΔE | tắt từng số hạng loss (w_flux, w_mf), sky per-crop vs toàn ảnh: 2–3 thí nghiệm × ~15 phút |
| R2 | σ contract cố định 4,0 vs master thật 1,4–10 ADU (tiền lệ drift v5) | **cao** — chặn mục tiêu "một lệnh, không núm" | **M1 noise-adaptive** (kênh σ̂ conditioning) |
| R3 | trần thông tin của denoiser 2D (nhiễu ρ1≈0,7 trùng dải PSF) | **cao, bản chất** — train thêm không phá được | đổi **vị trí** denoise (miền frame trước stack) = việc của AP-4/AP-21, không phải của lab |
| R4 | capacity 1,08 M | trung bình | ZWO dùng 3,9 M mà vẫn ăn bụi ⇒ capacity **không** phải nút thắt; đừng phình mạng trước khi G2 xong |
| R5 | determinism vs tốc độ | thấp | lever bf16 đã đo (2,04×, §14.11) |
| R6 | "decided ≠ done" (S31) | thấp nhưng tuyệt đối | model chưa đạt gate thì **không** vào sản phẩm; gate đã chặn đúng 2 lần (v6 ăn 28 % bụi) |

---

## 14.13 Research: baseline ZWO đo xong — verdict "không dùng làm teacher" (card 57, 2026-11-17)

Câu hỏi: có nên dùng model AI của ZWO/SwinIR để train Alcyone? Trả lời bằng đo (`research_20261117/57_...md`).

**Contract của ZWO `ai_denoise` tìm được** (scan 17 tổ hợp): **float32 / CHW / z-score theo σ ảnh** — không phải u8
(u8 ⇒ corr −0,080 = rác). Affine fit: a ≈ 6,2 (≈σ), b ≈ 1160 (≈sky) ⇒ phải hiệu chỉnh affine trước mọi metric.

**Head-to-head, cùng crop 1024² M42 v3, cùng mask (band 116 385 px, σ ảnh 5,46):**

| model | corr40 | faint_raw | noise | flux sao r5 | flux sao r10 |
|---|---|---|---|---|---|
| **Alcyone v4_s12 (σ 5,46)** | **0,9981** | **1,0597** | 0,752 | **1,001** | **1,001** |
| **ZWO ai_denoise** | 0,9579 | **0,7768** | **0,156** | **0,270** | **0,305** |

⇒ ZWO **ăn 22,3 % tín hiệu mờ** và **xoá 70 % photon sao** (r=10 vẫn 0,305 ⇒ không phải hiệu ứng khẩu độ), bù lại dọn
nhiễu mạnh hơn 4,8×. Cơ chế: nó là denoiser cho **lớp starless** (`remove_stars` per-frame rồi blend trong
`finish_dual_stack`) ⇒ "coi sao là nhiễu" là **đúng thiết kế**, không phải lỗi. Distill nó = dạy Alcyone đúng hai thứ
D9 + P6 chặn. **Verdict: không dùng.** `best_unet256_fp16.onnx` loại (không tương quan input ở 5 contract ⇒ segmentation);
SwinIR sai domain.

**Tự sửa một kết luận sai của chính mình**: bước đo trước tôi báo "Alcyone star_flux 0,410" và suýt kết luận mất flux sao.
Đo lại với mẫu sạch (82 sao > sky+20σ) và hai khẩu độ: **1,001 ở cả r=5 và r=10**, FWHM 4,45→4,49 ⇒ giữ photon tuyệt đối.
Số 0,410 là **artifact của aperture r=5 trên mẫu 377 điểm lẫn nebula** — trùng bài học "Đo flux sao" trong vault.

**σ contract (R2) giờ có số**: σ 4,0 / **5,46** / 7,0 / 9,5 ⇒ flux sao 0,410 / **0,642** / 0,333 / 0,183 (không đơn điệu),
faint 1,037–1,060 (ổn định). Nghĩa là σ sai làm hỏng hành vi trên sao mà **không thể bù bằng cách chọn σ lớn** ⇒
**M1 noise-adaptive là bắt buộc**, và "chuẩn hoá z-score theo σ ảnh" của ZWO xác nhận đây là hướng đúng của ngành.

---

## 14.14 Frontier đo được + đường "đột phá" (card 58–59, 2026-11-17)

Research trả lời "Alcyone phải giữ tín hiệu yếu, không nhầm với noise" **và** "làm sao thành đột phá". Hai card:
`research_20261117/58_research_card_signal_preserving_evolution.md`, `.../59_research_card_breakthrough_path.md`.
Công cụ: `alcyone_lab/tmp/{shrink_probe,generalize_probe,starlet_probe,starlet_verify,e6_guard_probe,e1_sigma_probe,frontier_probe,whiten_probe,adrc_probe}.py`.

**Bảng frontier (crop 1024² × 3 field, gate = noise ≤0,35 · faint ∈[0,98;1,05] · star ∈[0,98;1,02]):**

| phương pháp | M42 | M45 | Eagle | gate |
|---|---|---|---|---|
| Alcyone `run_v4_s12` | 1,043 / **0,753** / 1,000 | 1,009 / **1,001** / 1,000 | 1,063 / **1,036** / 0,994 | ❌ noise |
| starlet k=1 + bảo vệ sao | 1,064 / **0,109** / 0,977 ✅ | **1,654** / 0,188 / 1,069 ❌ | 1,038 / **0,142** / **0,411** ❌ | 1/3 |
| ZWO `ai_denoise` | **0,777** / 0,156 / **0,305** | — | — | ❌ |
| whiten→starlet→unwhiten | **−95,96** / 0,847 / 3,296 | −143,4 / 1,150 / 3,308 | 1,049 / 0,484 / 0,650 | ❌ sụp |
| ADRC heuristic k=1 | 1,058 / 0,124 / 0,966 | 1,151 / 0,530 / 1,011 | 1,040 / 0,146 / 0,460 | ❌ chưa đủ |

**Chẩn đoán (đo, không suy đoán):**
1. **Alcyone không ăn tín hiệu — nó dọn quá yếu và không ổn định.** `removed/signal` theo band = +0,064 / −0,067 / −0,079 / −0,030 /
   −0,035 (âm = cộng thêm). Đổi σ 4,0→5,46→10,9 **không** sửa noise (0,74–1,00); guard residual theo σ̂ cục bộ k=1…6 **không cắt gì**
   (residual net đã nằm trong ±1σ) ⇒ hành vi bảo thủ nằm **trong training**, không phải ở contract σ.
   Cơ chế: L2 shrink + **hai số hạng loss (matched-filter, flux) phạt việc trừ flux** + chỉ 2 field × 1 mức σ.
2. **Starlet dọn mạnh 7× nhưng hỏng theo field**: M45 faint **+65 %** (threshold bias ở field sao dày),
   Eagle star **−59 %** (PSF 3,8 px ⇒ sao yếu không được star-mask che). "Dọn mạnh" và "bảo toàn" **không** cùng tối ưu
   bằng một ngưỡng toàn cục.
3. **Giả thuyết "nhiễu màu, cần whitening" bị BÁC**: ρ1 master thật = **0,80–0,94** (không phải 0,7 của frame) ⇒ `1/(1−ρL)`
   mất ổn định, faint −96 / star 3,30. Ghi để không ai thử lại.

**⇒ Khoảng trống thật: chưa phương pháp nào (kể cả cổ điển mạnh nhất, kể cả AI thương mại) đạt 3 trục trên 3 field.**
Định nghĩa "đột phá" bằng số (card 59 §2): **P1** = noise ≤0,20 + faint/star trong ±2–5 % trên ≥3 field ·
**P2** = P1 + noise ≤0,12 hoặc 5 field × 3 regime σ · **P3** = P2 + tương đương thời gian tích phân (denoise 20 frame ≈ stack 35–40 frame)
hoặc thắng head-to-head Siril/starlet/ZWO trên ≥3 field kèm ảnh.

**Đường đi (xếp theo kỳ vọng/công sức):**
- **A. AQC — context-selective shrinkage học được** (khuyến nghị #1): `out = x − Σ_s c_s(p)·r_s(p)`, `c_s` là confidence
  học từ (local SNR, PSF width, khoảng cách star-mask, scale); + guard `|out−x| ≤ 3σ̂_local`. PoC heuristic (ADRC) đã đưa M45
  từ 1,654/0,188/1,069 về 1,151/0,530/1,011 ⇒ cùng hướng, thiếu đúng phần "học khi nào tin nhánh nào".
- **B. N2N miền frame** (chưa thử — khác bản chất với cặp half-stack đã bị bác): target chứa tín hiệu ⇒ L2 không shrink;
  con số ấn tượng = "20 frame ≈ 35–40 frame". Thuộc AP-4/AP-21 vì đổi vị trí denoise.
- **C. σ̂ uncertainty map** — "chỗ nào model không dám sửa"; gần miễn phí nếu làm A.
- **D. Benchmark đối ngoại** (4 field × 3 regime × 5 phương pháp, công bố cả ô thua) — điều kiện để "thành tích" tin được.

Lộ trình B1–B5 ở card 59 §5 (B1 baseline 0,5 ngày → B3 3/3 field ≈ 1 tuần → B5 N2N 1–2 tuần).

---

## 14.15 v7 BÁC giả thuyết checkerboard; nguyên nhân under-denoise là LOSS (2026-11-17, phiên 23)

**v7 (`run_v7_s12_v2up`, arch v2 = interpolate+3×3 thay ConvTranspose2d) — train xong 30k, kết quả BÁC giả thuyết:**

| | v4_s12 (deconv) | v7_s12 (interp) |
|---|---|---|
| ρ1 trên noise trắng (G3) | −0,601 | **−0,576** (gần như không đổi) |
| null bias (G2) | +4,59 | **−13,88** (tệ hơn 3×) |
| fwhm (white) | 0,919 | **1,250** (G6 fail) |
| D9 faint / noise | 1,033 / 0,827 | 1,008 / 0,621 |
| master star / faint | 1,009 / 1,038 | 1,024 / **0,985** |
| gates (white) | 5/9 | 4/9 |

⇒ **Lattice chu kỳ 2 KHÔNG đến từ `ConvTranspose2d`** (ρ1 đổi 0,025 khi thay hoàn toàn decoder upsample). Vậy nó hoặc
đến từ bộ sinh scene của battery, hoặc từ bản chất "model trừ nhiễu theo kiểu phản tương quan ở Nyquist". Dù nguyên nhân nào,
**arch v2 bị loại** vì nó làm mọi thứ khác tệ hơn (fwhm +25 %, null bias −13,9 ADU, mfaint < 1) — không được đổi kiến trúc
để đổi lấy một gate vẫn đỏ. Chi tiết/parity: `alcyone_lab/patches/L4_arch_v2_upsample.md`.

**Nguyên nhân under-denoise tìm được bằng đo (1 batch, σ4,0, corr 0,72, batch 16):**

| thành phần loss | giá trị | % tổng |
|---|---|---|
| L2 | 4,41 | 12,6 % |
| `w_mf · matched_filter` | **30,66** | **87,4 %** |
| tổng | 35,07 | 100 % |

Matched-filter đo "lỗi có hình dạng PSF"; **mọi cấu trúc** (sao, knot, filament) đều chiếu lên cơ sở PSF ⇒ cách rẻ nhất để
giảm MF là **ngừng trừ ở mọi nơi có cấu trúc** ⇒ net bảo thủ toàn cục, khớp chính xác số đo noise 0,75–1,04 và
`removed/signal ≈ 0,06` (plan §14.14). Đây là **nguyên nhân gốc cơ học**, không phải L2 shrink, không phải σ, không phải mask
(mask chỉ tắt 1,3 % pixel).

**v8 = sửa loss (đang chạy):** `--loss v2` = L2 + **multi-scale structure term** (avgpool 2/4/8 px) + `w_mf 0,1`, `--bf16`
(tăng tốc; ONNX vẫn fp32), arch **v1**, mọi thứ khác y hệt `run_v4_s12` (seed 12, σ4,0, corr 0,72, batch 16, crop 128).
Evaluator mới `alcyone_lab/eval_frontier.py` chấm **thẳng gate card 58** (noise ≤0,35 · faint ∈[0,98;1,05] · star ∈[0,98;1,02])
trên 3 field — đây là bảng quyết định, không phải battery.

---

## 14.16 v8 (loss fix) KHÔNG sửa được; NGUYÊN NHÂN GỐC = sai **MÔ HÌNH NHIỄU**. Dừng train theo yêu cầu (2026-11-17, phiên 24)

### (a) v8 = `run_v8_s12_lossss` (loss v2: L2 + structure 2/4/8 px + w_mf 0,1, bf16, arch v1, seed 12, 30k)

| metric | v4_s12 (ref) | v8_s12 |
|---|---|---|
| battery white | 5/9 (fails G2,G3) | 4/9 (fails **G1,G2,G3**) |
| flux / fwhm (white) | 1,034 / 0,919 | **0,994 / 1,008** |
| noise_synth (white) | 0,448 | **0,336** |
| battery corr072 | 5/9 (G2,G3) | 4/9 (G2,G3,**G6**) |
| D9 (M42) faint / noise | 1,033 / 0,827 | 1,021 / 0,838 (PASS) |
| master-domain star / faint | 1,009 / 1,038 | 1,023 / 1,039 |
| **frontier 3 field (faint/noise/star)** | M42 1,043/**0,753**/1,000 · M45 1,009/**1,001**/1,000 · Eagle 1,063/**1,036**/0,994 | M42 1,047/**0,802**/1,002 · M45 1,007/**1,000**/1,000 · Eagle 1,039/**0,949**/1,015 |
| verify P1–P8 | 6/10 | 6/10 (P2 bias −0,617 · P4 seam 0,114 · P5 chroma · **P8@16 = 0,316**) |

⇒ Loss không phải nút thắt: dọn **synthetic** tốt lên (0,448 → **0,336**), fwhm đẹp hơn (0,919 → **1,008**), nhưng
**noise trên master gần như không đổi** (0,80 / 1,00 / 0,95). Kết luận: **không thể sửa một mô hình nhiễu sai bằng loss.**

### (b) Nguyên nhân gốc — đo thống kê nhiễu (nhiễu train vs nhiễu master)

| | ρ1 (lag-1) | σ_hp | kurtosis |
|---|---|---|---|
| nhiễu **train** (`SynthParams(master_gaussian, corr 0,72)`) | **0,718** | 3,98 | **3,05** (Gaussian) |
| master M42 v3 | **0,943** | 3,12 | **34 625** |
| master M45 v3 | **0,919** | 5,43 | 9 197 |
| master Eagle v3 | **0,868** | 3,35 | 9 258 |

Model học loại nhiễu **Gaussian, tương quan yếu**; nhiễu master **rất mượt (ρ1 0,86–0,94) và đuôi cực nặng** ⇒ net
coi nhiễu thật là **cấu trúc** nên không dọn. Số này khớp 100 % mọi quan sát trước đó (dọn giỏi trên synthetic, không dọn
trên master; đổi σ vô ích; guard không cắt gì; MF không phải nguyên nhân chính).

### (c) Fix đã dựng sẵn (chưa train xong — DỪNG theo yêu cầu user)
- `alcyone_lab/lab_noise.py` — **real-noise bank**: cắt 180 patch sky 128² từ 3 master (lọc phẳng + không sao, trừ median
  từng patch, clip 6σ), mỗi patch mang **đúng ρ1/kurtosis/phổ của master**; sampler rescale về σ đích.
  Bank v1: `alcyone_lab/tmp/noise_bank_v1.npz` (ρ1 0,86–0,94, σ 5,04).
- Trainer patch **L6**: `--noise-bank PATH --bank-sigma S` (thay noise model, giữ nguyên stars/nebula/anomaly/mask/order).
  Smoke pass: log `noise bank … 180 patches, bank sigma 7.31 -> target 4.00`.
- `run_v9_s12_noisebank` = **một biến so với v8** (chỉ đổi noise model); `_v9_bank.sh` tự chờ v8 xong rồi chạy, tự chấm
  frontier/battery/D9/probe. **Dừng ở step 350/30000 (1,2 %), không có checkpoint** ⇒ resume = chạy lại từ đầu (rẻ).

### (d) Trạng thái dừng (yêu cầu user "tạm dừng ko train nữa")
- GPU **0 % / 90 MiB**, không còn tiến trình train. Kill chủ động ⇒ không `death_reason.json` (đúng hợp đồng L1).
- Lệnh resume: `cd D:/tapcode/alcyone_lab && py -3.13 _launch.py _v9_bank.sh v9_run` (~2h10).
- Ưu tiên kế tiếp không đổi: (1) v9 noise bank → chấm frontier 3 field; (2) nếu noise vẫn >0,35, làm **AQC**
  (confidence học được, card 59 §4A) + **σ̂ head**; (3) P8@16 = 0,316 của v8 cần một thí nghiệm riêng (nghi σ sai như §14.13).

---

## 14.17 HAI "núm vặn" KHÔNG tồn tại — chứng minh bằng sweep (2026-11-17, phiên 24)

Câu hỏi: under-denoise (noise master 0,80/1,00/0,95 ở v8) có phải chỉ do **thiếu strength** hoặc **σ truyền vào sai** không?
Chạy trực tiếp trên `run_v8_s12_lossss/alcyone.onnx`, crop 1024² tại (H/3,W/3), 3 field, không train.

### (a) Sweep output strength: `out = x − α·(x − y)`, α ∈ [1 … 4]

| field | α=1 | 1,5 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| M42 noise | 0,802 | **1,187** | 1,673 | 2,724 | 3,808 |
| M45 noise | 1,000 | 1,001 | 1,002 | 1,004 | 1,006 |
| Eagle noise | 0,949 | **1,336** | 1,807 | 2,831 | 3,896 |

**Noise TĂNG khi tăng strength** ⇒ không tồn tại "núm dọn mạnh hơn". Residual `x − y` của net **cùng dấu với nhiễu**
(khuếch đại nó lên), nghĩa là net **không hề mã hoá hướng dọn nhiễu** trên phân bố nhiễu thật. (α cũng làm `faint`
trôi lên 1,05→1,19 và `star` nổ 1,59–5,78 — mất ổn định, không phải cách dùng.)

### (b) Sweep σ truyền vào (z-score), σ_in ∈ {2 … 9}

| field | σ=2 | 3 | 4 | 5,5 | 7 | 9 |
|---|---|---|---|---|---|---|
| M42 noise | 0,736 | 0,771 | 0,802 | 0,830 | 0,851 | 0,873 |
| M45 noise | 1,000 | 1,000 | 1,000 | 1,016 | 1,021 | 1,028 |
| Eagle noise | 0,845 | 0,902 | 0,949 | 0,996 | 1,045 | 1,111 |

σ_in chỉ đổi noise **≤0,14** trên toàn dải 2→9 ⇒ **σ sai KHÔNG phải thủ phạm** (giả thuyết §14.13 loại bỏ).
Đáng chú ý: M45 noise = **1,000 chính xác** ở mọi σ ≤ 4 ⇒ trên nền M45 net **trả lại input nguyên vẹn**: nó đọc tinh vân
phản xạ mờ phủ kín field là "cấu trúc cần giữ", không phải nhiễu.

### (c) Kết luận đo được
1. Net hành xử như **bộ lọc bảo toàn cấu trúc**: chỉ bỏ ~20 % năng lượng high-pass ở field nhiều trời (M42 0,80 / Eagle 0,95),
   **0 %** ở field đầy tín hiệu mờ (M45 1,00). Không núm nào biến nó thành denoiser.
2. Vì vậy under-denoise **không phải vấn đề strength, không phải vấn đề σ, không phải vấn đề loss** — nó là **mô hình nhiễu**
   (§14.16) + **khả năng phân biệt nhiễu/tín hiệu mờ** (§14.18 dưới).
3. Gate `noise ≤ 0,35` **không thể đạt bằng bất kỳ tham số suy luận nào** trên model hiện có: phải đổi dữ liệu train (v9)
   hoặc đổi cách quyết định (AQC / mặt nạ ngữ cảnh).

### (d) Nghịch lý cần nhớ: power đã tồn tại, selectivity thì chưa
Starlet đạt **noise 0,109** trên M42 (card 58/59) ⇒ **dọn 89 % nhiễu là khả thi**; nhưng nó hỏng per-field
(M45 faint **+65 %**, Eagle star **−59 %**). Vậy bài toán không phải "dọn mạnh hơn" mà là **"quyết định dọn ở đâu"**.
Nhiễu master (ρ1 0,86–0,94) và tinh vân mờ **chia sẻ cùng phổ không gian** ⇒ từ **một** ảnh, ở biên độ 1,5–5 σ, không có
đủ thông tin để phân biệt. Cần thêm nguồn tin: (i) mô hình nhiễu đo tại chỗ (noise bank), (ii) mặt nạ ngữ cảnh (AQC/sky-seg),
(iii) **nhiều frame** (real pairs — ngoài lab).


---

## 14.18 ĐỘT PHÁ: denoise là quyết định KHÔNG GIAN, không phải phổ (card 61, 2026-11-17/18)

### (a) Đo trần lý thuyết bằng cặp stack song sinh
Chia 120 frame M45 thành 2 stack 60 frame xen kẽ (A,B) bằng engine snapshot ⇒ `(A−B)/√2` là một hiện thực nhiễu
**chính xác**. Kết quả: σ(nhiễu thuần) = **5,75 ADU**; ρ1 = **0,687 ngang / 0,882 dọc** (dị hướng);
S/N(PSD) của tín hiệu/nhiễu = **6494 ở 2–3 px … 5,3 ở 160–400 px** ⇒ **hệ số Wiener tối ưu 0,842–1,000**.
**Định lý**: bộ ước lượng tuyến tính tối ưu cho ảnh thiên văn gần như là **identity** ⇒ (i) không tồn tại "núm dọn
mạnh hơn" (khớp α-sweep: noise 0,802→3,808), (ii) mọi shrink **toàn cục** (net, starlet ngưỡng chung) buộc hy sinh
một phía, (iii) **không sửa được bằng hyperparameter**. Denoise phải là quyết định **cục bộ theo không gian**.

### (b) Estimator suy ra: `alcyone_lab/lab_local_bayes.py`
starlet a-trous (B3) + **BayesShrink cục bộ** `T_j(p)=gain·σ_j²/σ_x,j(p)` (Chang 2000) + **bảo toàn trung bình**
(ngưỡng thích nghi biên độ không không-lệch trên vùng lệch: đo được faint M45 +10 % nếu bỏ) +
**mặt nạ footprint nguồn** (matched-filter 5σ, r=8 px — không có mặt nạ thì mất 31–46 % flux aperture vì **cánh sao**)
+ guard |Δ|≤3σ̂. Không train, không dataset, deterministic.

### (c) Kết quả — lần đầu qua CẢ 3 trục (gate giữ nguyên)
| field | faint | noise | star | n_star | FWHM |
|---|---|---|---|---|---|
| M42 | 1,0026 | **0,099** | 0,9991 | 80→160 | 7,22→7,22 |
| M45 | 1,0048 | **0,146** | 1,0001 | 246→341 | 5,14→5,14 |
| Eagle | 1,0046 | **0,123** | 1,0007 | 82→185 | 6,47→6,41 |
| M87 (holdout) | 1,0010 | **0,127** | 1,0020 | 110→135 | 5,28→5,28 |
ΔE_sky 0,30–0,36, R/G và B/G đổi ≤1e-4; 3,9–4,5 s/1024² RGB (~35 s/4K).
So: v4 1,043/0,753/1,000 · starlet 1,064/0,109/0,977 · ZWO 0,777/0,156/0,305.

### (d) Kiểm chứng độc lập + lỗi dụng cụ
Dự đoán stack **B độc lập**: identity 1,000× → card 61 **0,824×** (trần 0,707×; phần dư là sai khác A↔B).
**Phát hiện lỗi đo**: `phot` ghép sao **theo index**; khi denoise làm lộ thêm peak (Eagle 85→168) thì star = 0,552
(ghép index) vs **0,9989** (ghép theo vị trí). Đã sửa `eval_frontier.py` (`phot_at`, +`n_star_out`).
⇒ Mọi số `star` của phương pháp **làm đổi tập phát hiện** trước đây không hợp lệ; card 57 (ZWO ăn sao) vẫn đúng.

### (e) Điều CHƯA làm (không tô hồng)
Chưa vào pipeline sản phẩm; chưa so Siril head-to-head; `gain=1.5` chọn trên chính 3 field (M87 là holdout thật);
vùng ổn định hyperparameter chưa quét; field không sao (NGC7293 card 47) chưa kết luận; artefact starlet chưa audit;
tốc độ 4K ~35 s CPU. Net v9 **không còn là critical path** — vai trò mới: hybrid/residual hoặc nhánh so sánh.


---

## 14.19 Vùng ổn định, field mù, audit artefact (2026-11-18)

- **Plateau thật**: 45 cấu hình (gain 1,0–2,5 × win 9/15/31 × radius 0/8/12) × 5 field ⇒ **41/45 qua cả 5**;
  4 ca trượt = `win=31`+gain thấp. Cấu hình chuẩn = giữa plateau `gain=2,0 win=15 radius=8`:
  M42 1,0031/**0,067**/0,9986 · M45 1,0056/**0,099**/1,0001 · Eagle 1,0056/**0,079**/1,0008 · M87 1,0011/**0,080**/1,0020 ·
  MilkyWay 1,0015/0,130/1,0000. (`sweep_local_bayes.py`, `astro_models/sweep_local_bayes.json`.)
- **Field MÙ** (NGC 7023 dựng mới 20 frame, σ 28,8 — Siril từ chối): identity 1,000/1,000 · **v8 net ONNX 1,0032/1,000
  (=không dọn gì)** · starlet toàn cục 1,0248/0,219 · **card 61 0,9930/0,055** (n 36→118). ⇒ net phụ thuộc phân bố nhiễu
  đã học; estimator giải tích chuyển được sang field lạ mà không cần làm gì.
- **Audit artefact** (twin M45 vs nghiệm đúng (A+B)/2): bias phần bỏ **+0,16 ADU**; sd(removed) dải mờ/trời **1,00**;
  halo sao r≥10 px out/in **0,939**; FWHM 1,000; **đồng thuận cấu trúc bằng hệt input** (corr 0,9963–1,0000 ở 2–64 px);
  RMSE thô 32/64 px ours 0,88/0,41 vs input 0,86/0,38 vs starlet toàn cục 1,35/1,03 (méo). Blockiness tăng 15 % nhưng
  **làm mượt T không đổi gì** ⇒ texture là tinh vân thật, không phải bone/ringing.
- **Chưa**: head-to-head Siril (`siril-cli` không có trên máy), tích hợp `pilot/services` (ngoài lab), vector hoá/GPU.


---

## 14.20 Head-to-head Siril 1.2.6 + gate thiếu trục FWHM (2026-11-18)

- `siril-cli` **có** trên máy (`C:/Program Files/Siril/bin/siril-cli.exe`, 1.2.6) — mục "chưa so được Siril" ở §14.19 nay đã chạy.
- Cùng 20 frame M45, cùng vùng trời sau khi canh phase-correlation (shift −32,−60 px, corr 0,91), debayer bằng cùng thuật toán,
  đo bằng cùng `beauty_metrics` (cửa sổ tâm 1024²): **fwhm 3,22 vs 3,25 · n* 121 vs 109 · grad% 0,18 vs 0,42 ·**
  **ΔE 1,923 vs 0,204 · SNR/√s 14,28 vs 17,68**. Sau khi dọn (card 61): noise 0,081 vs 0,120, star 1,0002 vs 1,0000,
  SNR 8,58 vs 8,16 ⇒ **denoise ngang nhau, không phá sao trên cả hai nguồn master**.
- **ΔE 1,92 vs 0,20 là lỗi MASTER, không phải denoiser**: master dựng bằng snapshot pinned `88d6337` **không có equalize_cfa**
  (header chỉ `REGGATE=PROBE`) ⇒ đúng cơ chế card 54. Kiểm ở góc canvas cho kết quả y hệt (1,812 vs 0,146) ⇒ không phải AP-18b.
  ⇒ **điều kiện tích hợp**: bật `equalize_cfa` trước khi so màu với Siril.
- **ĐÍNH CHÍNH (cùng ngày): "+11 % PSF" là LỖI DỤNG CỤ ĐO, không phải chi phí phương pháp.** Đo bằng chính
  `beauty_metrics` nhưng **ghim 129 vị trí sao của ảnh vào**: 3,228 → **3,147** (ratio **0,975**, paired 0,995), trong khi
  `measure_master` (tự chọn lại tập sao 129→76) cho 1,106. Moment 17×17 ghim vị trí trên 597 sao: 1,000/1,001/0,992.
  ⇒ PSF **không** bị mềm. Đây là lỗi họ "mẫu tự chọn" — instance thứ ba sau ghép-index và A/B-khác-canvas; lesson **S35**.
- **Trục 4 `fwhm_ratio` đã nằm trong `eval_frontier.metrics`** (hàm `fwhm_pinned`), đo ghim vị trí:
  M42 4,380→4,429 (**1,006**) · M45 3,237→3,169 (**0,995**) · Eagle 4,016→3,937 (**0,992**) · M87 3,351→3,224 (**0,985**) ·
  stack 20-frame nhiễu 3,228→3,147 (**0,975**) ⇒ giữ PSF ở mọi field, kể cả field nhiễu. Không có thuế PSF.


---

## 14.21 "Không có flat thì sao?" — Siril không dùng flat, nó cân bằng CFA class (18-11)

User challenge: các source trên máy **không có flat**, Siril vẫn đạt ΔE 0,20 ⇒ phải tìm cái Siril làm, đừng đổ cho thiếu flat.

**Đo trực tiếp (20 frame M45, cùng debayer, cùng `beauty_metrics`, cùng vùng trời):**

| nguồn | R/G | B/G | ΔE_sky |
|---|---|---|---|
| frame gốc, 4 lớp Bayer | 0,9890 | 0,9890 | — |
| master ta `default` | 1,0080 | 1,0147 | **1,859** |
| master ta **`--equalize-cfa`** | **1,0000** | **1,0017** | **0,204** |
| master Siril 1.2.6 | 0,9986 | 0,9993 | **0,196** |

Tái lập field 2 (M42, 12 frame): raw 1,0039 → default 0,9941 (ΔE 0,691) → `--equalize-cfa` 1,0006 (ΔE 0,207).

⇒ **Không cần flat.** Siril neutral hoá vì nó cân bằng 4 lớp CFA; engine ta có đúng cơ chế đó (`_equalize_cfa_gains`, R50,
parity Siril) và **bật lên là hoà Siril**. AP-18b (vignetting màu vùng rìa) ở mức 0,2 ΔE — **không phải** nguồn của ΔE 1,9.

**Bug lead (cho owner của `fits_stack`, KHÔNG sửa từ lab):** đường **default** áp một cơ chế gain lớp CFA *always-on* và
**sửa quá tay ~1 pp theo cả hai chiều**: M45 0,9890→1,0086 (đúng ra 1,0000), M42 1,0039→0,9941. Không phải `--normalize`
(`--normalize none` = 1,0086 ≈ `addscale` 1,0083). Nghi `_estimate_frame_cfa_gains` (1/4-downsampled whole-frame medians)
vs `_equalize_cfa_gains` (full-res medians). Tác động người dùng: mọi `astrostack stack` mặc định ra màu lệch ~1 %
⇒ ΔE 0,69–1,86 so với 0,20. Reproduce: stack 20 frame M45 `--register-grbg` (không cờ) vs `--equalize-cfa`, đo R/G trên sky mask.


---

## 14.22 P8-injection: mặt nạ 3σ, và P8@16 là giới hạn identifiability (18-11)

- Injection đúng quy ước P8 (Moffat **đỉnh**=amp, ap r=7), paired A/B, 30 nguồn: `k_sigma` 5→3 giữ flux nguồn mờ
  **gần gấp đôi** với chi phí gần 0: Eagle@16 ADU 0,364→**0,865**, M42@32 0,583→**0,866**, M45@32 0,463→0,777;
  noise 0,067→0,067 / 0,079→0,088. **Chuẩn đổi: `k_sigma=3,0`** (xác nhận 5 field PASS: noise 0,067–0,130, faint 1,003–1,008).
- **P8@16 vẫn 0,335 (M42) / 0,520 (M45)**: đỉnh 16 ADU = **2,9σ** trên field σ 5,5, sau matched-filter còn ~1,5σ ⇒ không phân biệt
  được với nhiễu. **v8 cũng đúng 0,316** ⇒ hai phương pháp độc lập dừng ở cùng bức tường. Cần quyết định: định nghĩa lại P8 ở ≥4σ
  (Eagle 4,2σ = 0,865, khả thi) hoặc chấp nhận như giới hạn vật lý.
- Danh sách việc còn lại đầy đủ: card 61 §12(b) — P0 (CFA gain, metric harness), P1 (P8 định nghĩa, tốc độ, tích hợp),
  P2 (độ phủ: Siril 1 field, dữ liệu 1 pipeline, field ít sao, faint proxy, chroma), P3 (AP-19/AP-18b/Chronos Đ4).


---

## 14.23 Theo đề xuất: đường bao P8, Siril 2 field, tốc độ 2,35× (18-11)

- **Đường bao P8** (`p8_envelope.py`): phục hồi ±15 % chỉ đạt từ **M42 ≥32 ADU (5,9σ)**, **M45 ≥64 ADU (9,1σ)**,
  **Eagle ≥48 ADU (12,7σ)**; dưới đó là giới hạn identifiability (v8 net 0,316 ở 2,9σ). P8@16 không phải bug.
- **Siril H2H 2 field** (`h2h_siril.py`, `astro_models/h2h_{m45,helix}.json`): M45 — ta hơn noise (0,088 vs 0,130),
  hơn n* (+14 %), hoà ΔE (0,211 vs 0,195 sau `--equalize-cfa`); Helix — ta thắng ΔE 3,7× (0,093 vs 0,340), hơn gradient,
  thua n* (33 vs 40). **Siril không đăng ký được M42** (40/41 fail) ⇒ field đó bất khả so.
- **Tốc độ**: `denoise_rgb_fast` = thread/kênh + Gauss truncate 2,5 ⇒ **2048² 17,4→7,8 s; 4K 32,5→13,8 s (2,35×)**,
  parity noise ≤1,6 %, faint/star ≤1e-3; `tests_local_bayes.py` 9 test pass. Bản reference giữ nguyên (doctrine #10).
  Bị loại: box filter (support lệch ⇒ noise 68–101 %), truncate 2,0 (+8 %).
- **Lỗi quy trình**: `h2h_siril` dùng mặc định `mean_preserve=False` ⇒ faint 1,107 (giả). Đã chốt `lb.CANONICAL` + test ghim default.


---

## 14.24 Độ bền vs Siril + GPU twin (18-11)

- **Siril 1.2.6 xử lý được 2/5 field**: M45 ✅, Helix ✅, **Eagle ❌** (3 sao; hạ ngưỡng → 8 sao nhưng transform identity),
  **M42 ❌** (`iter_trans` fail 40/41), NGC 7023 ❌ (<6 sao). Engine ta **5/5**; Eagle 20 frame: ΔE 0,186 · fwhm 3,75 ·
  n★ 156 · grad 0,31; +card 61 noise 0,102 · star 0,995 · fwhm_r 0,983.
- Kỹ thuật bắt buộc khi chạy Siril (đã đóng gói trong `h2h_siril.py`): prefix input khác + 4 chữ số; **strip `BAYERPAT`
  trên bản copy** (không thì abort CFA hoặc demosaic sai pattern ⇒ ΔE 2,24); `-out=` không nháy; stack trên `r_` sequence.
- **GPU twin** `lab_local_bayes_gpu.py`: parity noise +0,0/+2,3/+3,2 %, faint/star ≤1,3e-3; tốc độ **2048² 8,5→0,37 s (23×)**,
  **4K 15,7→0,63 s (25×)** ⇒ thoả doctrine #10 (gate ≥2×, CPU reference vẫn là định nghĩa, không fallback im lặng).
  `tests_local_bayes.py` **10 pass** (thêm test GPU, tự skip khi không có CUDA).


---

## 14.25 QUYẾT ĐỊNH: P8 theo σ (≥4σ), xoá 16 ADU — và lỗi mask mà nó phát hiện (18-11)

- **Quyết định của user (dứt khoát):** cổng P8 đo theo **σ của ảnh**, `≥4σ`; **loại bỏ hoàn toàn 16 ADU**. Lý do:
  (i) 16 ADU là magic number, nền trời đổi theo nhiệt độ cảm biến/phơi sáng/thiên thể ⇒ đo thời tiết chứ không đo tín hiệu;
  (ii) ≥4σ là ngưỡng thích ứng SNR, tự hạ khi trời trong ⇒ giữ chi tiết mờ mà 16 ADU chém mất (đo được: ở 2,9σ ba phương
  pháp độc lập cùng nghẽn ~0,32 ⇒ cổng cũ bất khả); (iii) đúng "measure before modify" — đo σ rồi nhân 4, 5/5 field.
  Biên bản đầy đủ: **card 61 §15**.
- **Đã thực thi**: `scripts/verify_alcyone.py` P8 = 4σ (tol ±15 %) và 8σ (±10 %), `amp = k·σ + 1`, ADU constants xoá;
  `p8_envelope.py --sigma-gates`. Net v8 trên harness mới: **0,403 @4σ FAIL**, 1,008 @8σ PASS.
- **Cổng mới lộ 2 lỗi mask của estimator, đã sửa**: (1) σ của mặt phẳng matched bị tinh vân thổi phồng ⇒ mask không phát
  hiện gì trên field nhiều tinh vân (M42 0,477 bất kể radius) ⇒ nay đo σ nhiễu trên **high-pass** (`matched_noise_sigma`,
  hiệu chuẩn probe 512²); (2) feather = radius/2 bảo vệ cánh sao chỉ ~50 % ⇒ nay **radius 10, feather 2,5**.
  Kết quả 4σ: **M42 0,930 · M45 0,968 · Eagle 0,948 · M87 0,926** (trước 0,48–0,83); noise 0,080–0,219; gate 4 trục 5/5 PASS.
- `tests_local_bayes.py` **11 pass** (thêm `test_faint_source_gate_at_4sigma`). GPU parity giữ, 4K 14,2 s → 1,16 s (**12,2×**).


---

## 14.26 Gia cố sau 4σ: cửa sổ, plateau thật, audit, chroma (18-11)

- **Worst case 3×3 cửa sổ/field** (`run_local_bayes.py --windows 3`): PASS 5/5 nhưng **MilkyWay noise 0,307** sát ngưỡng
  0,35 ⇒ điểm yếu là field **ít sao** (mask phủ ít). Các field còn lại: noise 0,109–0,154, faint 1,002–1,016, star ≥0,9945.
- **Plateau đo lại trên chính estimator** (công cụ cũ tự cài công thức khác — drift): **18/18 cấu hình qua 5 field**
  (gain 1,5–2,5 × radius 8–12 × feather 2,0–2,5); chuẩn (2,0/10/2,5) nằm trong plateau.
- **Audit sau đổi mask** (twin M45): bias dải mờ **+0,16 → −0,10 ADU**; sd(removed) band/sky **1,00 → 0,86** (chọn lọc hơn);
  halo **0,939 → 1,001**; cấu trúc khớp nghiệm đúng không đổi; giá phải trả noise 0,081→0,111.
- **Chroma**: ΔE_sky 0,067–0,353; R/G, B/G đổi ≤4e-4 trên 5 field ⇒ **không cần tách luma/chroma** — đóng mục này.
- Việc tiếp: luật thích ứng field ít sao · đa dạng dữ liệu (khác pipeline Seestar 10 s LP) · spec tích hợp · đưa gate vào repo.


---

## 14.27 Thi hành chỉ đạo 18-11: v9 một lần, A.1/A.2/A.4, archive net

- **A.1 (field ít sao)** — chẩn đoán ban đầu SAI: MilkyWay có mask coverage **47,7 %** (bảo vệ quá nhiều), không phải
  quá ít. Với σ nhiễu đo đúng, **radius 6 px là đủ**: worst-case noise **0,332 → 0,240**, P8@4σ không đổi (0,925–0,931).
  Chuẩn: `radius=6, feather=1.5, k_sigma=4.0`. ⇒ **không cần luật riêng cho field ít sao**; cần mask đúng kích thước.
- **A.2 (đa dạng dữ liệu)**: master M33 mới (20 frame **30 s**, thiên hà) chấm **mù**: noise 0,082 · faint 1,0061 ·
  star 1,0033 · fwhm 0,998 · **P8@4σ 0,954** ⇒ 6/6 field, **2 pipeline khác nhau**.
- **A.4 (port gate)**: `scripts/verify_local_bayes.py` — 4 trục + P8@4σ, self-contained, exit≠0 khi trượt, `--report` JSON;
  `star`/`fwhm` ghim vị trí (S35), NaN không fail. Chạy thử PASS 4 field + M33.
- **v9**: chạy đúng một lần (detached), tự chấm vào `run_v9_s12_noisebank/`; nhánh net **đóng băng** bất kể kết quả
  (`alcyone_lab/ARCHIVE_neural_branch.md`), giữ ONNX làm baseline.
- **3 lỗi drift đã sửa** (GPU defaults, footprint thoi-vs-đĩa, float64-vs-float32 starlet) ⇒ 11 test pass.


---

## 14.28 Bảo vệ tuyên bố sau khi đổi chuẩn + spec tích hợp (18-11)

- **Worst case 3×3 cửa sổ, 6 field** với chuẩn mới (rad 6/fw 1,5/k 4): PASS 6/6; noise 0,088–0,277
  (**MilkyWay 0,277** vẫn là điểm yếu nhất, đã giảm từ 0,332), faint ≤1,0139, star ≥0,9941, M33 0,138.
- **Plateau quét lại bao gồm radius 6**: **24/24 cấu hình qua cả 6 field** (gain 1,5–2,5 × radius 4–10 × feather 1,0–1,5)
  ⇒ chuẩn nằm giữa vùng ổn định, không phải điểm nhọn.
- **Audit artefact lại** (twin M45): cấu trúc khớp nghiệm đúng y hệt input (corr 0,9944–1,0000); bias dải mờ **−0,11 ADU**;
  sd(removed) band/sky **0,91**; halo **1,001**; gate trên twin noise 0,097 / faint 1,0104 / star 1,0016.
- **Spec tích hợp** `pilot/services` đã viết (card 61 §18): interface + audit dict + stamps `BAYESY/BAYESN/BAYESD`,
  điều kiện tiên quyết (bắt buộc equalize_cfa, từ chối master không có sao/đã stretch), chi phí, tiêu chí nghiệm thu,
  rollback. **Chưa ráp** — chờ user duyệt.


---

## 14.29 σ cục bộ cho mask: KẾT QUẢ ÂM (18-11)

Nối `matched_noise_sigma_map` (RMS high-pass chuẩn hoá MAD) vào `source_mask` ⇒ mask phình và denoise sụp:
M42 coverage 18,8→**64,2 %** / noise 0,072→**0,529**; M45 12,6→45,6 % / 0,106→0,562; M87 15,9→59,0 %; M33 10,8→58,0 %;
MilkyWay 36,8→40,5 % / 0,192→0,221. Cơ chế: ngưỡng cục bộ trên nhiễu cục bộ luôn "tìm thấy nguồn" ⇒ mask phình.
⇒ mask cần σ **bảo thủ toàn ảnh**; chỉ ngưỡng shrink mới có thể dùng σ cục bộ (thí nghiệm khác, chưa chạy).
Đã gỡ khỏi đường chạy, giữ hàm + bảng số làm bằng chứng; 11 test pass; M42 0,085 · MilkyWay 0,223 · M33 0,138.
Điểm yếu MilkyWay (worst 3×3 = 0,277 so ngưỡng 0,35) **không còn cách cải thiện trong một ảnh** đã tìm ra.


---

## 14.30 v9 (real-noise bank) — KẾT QUẢ DỨT ĐIỂM (2026-11-18 19:48)

- Chạy đủ 30 000 step (resume 2 lần: **mất điện 14:37** từ ckpt 17 500; **CUDA OOM 19:06** từ ckpt 27 500 — OOM do GPU
  dùng chung với test cupy, `death_reason.json` ghi đúng cả hai).
- **Frontier**: M42 **faint 0,930 · noise 0,200 · star 0,995** (v8: 1,047 / 0,802 / 1,002) · M45 1,077 / 1,020 / 0,990 ·
  Eagle **0,670** / 0,317 / 0,946. **D9 pass = False** (faint_ratio 0,820). Master-domain: noise 0,156 / faint 0,984.
- **Kết luận**: noise bank **đã cứu khả năng dọn** (M42 0,802→**0,200**, Eagle 0,949→0,317) ⇒ chẩn đoán §14.16 đúng.
  Nhưng net **không chọn lọc được**: trả giá bằng faint (0,670–1,077; D9 0,820). Đúng định lý §3 (mô hình toàn cục buộc
  đánh đổi tuyến tính).
- **Estimator**: noise 0,067–0,146 · faint 1,000–1,014 · P8@4σ 0,930–0,968 · **6/6 field**. Nhánh net đóng với dữ liệu
  đầy đủ; mở lại cần **cặp dữ liệu thật** (học selectivity), không phải thêm step.


---

## 14.31 Tích hợp production + ĐÍNH CHÍNH bug CFA (18-11)

- **ĐÍNH CHÍNH**: không có over-correction CFA. Repro cũ đọc sai `BAYERPAT` — FITS 'GRBG' là **(0,0)=G, (0,1)=R,
  (1,0)=B, (1,1)=G** (kiểm bằng mosaic tổng hợp). Default stack **trung thực với cảm biến** (R/G 1,0079 vs raw 1,0080).
  Lỗ hổng thật là **policy**: equalise chưa bật mặc định.
- **Sửa**: `--equalize-cfa` **tri-state (None=auto)** + `--no-equalize-cfa`; guard auto OFF khi có flat, `--cfa-split`,
  hoặc `--normalize *-rgb`; yêu cầu tường minh vẫn được tôn trọng. Kết quả: default **R/G 0,9997 · ΔE 0,220** (=Siril 0,196).
- **Local Bayes vào production**: `astrostack/ai/local_bayes{,_gpu}.py`; `ServiceOptions.local_bayes(+device)`;
  `denoise_local_bayes()` chạy đầu chain, stamp `BAYESY/BAYESN/BAYESD`, audit trong `ServiceResult`; refuse (raise) khi
  master không RGB / thiếu `EQCFA` / không có tín hiệu sao. Gate trên module cài: **PASS 5/5** (P8@4σ 0,870–0,954).
- **qc ghim mẫu (S35)**: `star_positions_of()` + `measure_master(star_positions=)`; notes `stars=auto|pinned(n)`.
- **Test**: +9/+7/+3 test mới. Suite: **1929 passed, 5 failed** — 3 lỗi normalize_rgb đã chữa bằng guard `*-rgb`;
  2 lỗi còn lại **có sẵn** (triangle-matcher perf 3,9–4,3 s vs budget 2 s; wall-clock dưới tải), không chạm code liên quan.

- **Autopilot door**: `ai/agent.py` bật `local_bayes=True` với `strict=False` (advisory): thiếu điều kiện ⇒ `BAYESK=skipped`
  + warning + audit, master không ghi lại; yêu cầu tường minh thì raise. Stamp `BAYESN` NaN-safe (FITS cấm NaN).
- **Suite cuối**: **1942 passed · 24 skipped · 1 failed** — lỗi duy nhất `test_perf_60x60_under_budget` (3,9–4,3 s vs
  budget 2 s) **có sẵn**, trong `registration/` không được chạm.


---

## 14.32 E2E field 2 (M33) + full suite sau tích hợp (18-11)

- **E2E M33** (16 frame 30 s, thiên hà — pipeline khác M45): `astrostack process` **3m44s**, Self-check OK,
  `EQCFA=True` · `BAYESY` (rad6/fw1.5/k4/gain2) · **`BAYESN` 0,185** (giảm 81,5 % nhiễu) · **`BAYESF` 0,9968** ·
  `BAYESD=gpu` · ΔE 0,188 · fwhm 4,29 · n★ 91 · grad 0,21. Support-gate làm đúng việc: báo "phase translation looks
  degenerate" cho 3 frame rồi xác nhận bằng star affine (77–78 sao).
- **Full suite sau 4 bản vá cuối**: **1950 passed · 24 skipped · 1 failed** (13,5 phút). Lỗi duy nhất vẫn là
  `test_perf_60x60_under_budget` ⇒ **S36** (có sẵn, WATCH, owner registration).
- ⇒ Điều kiện tiên quyết trước khi mở GUI (AP-14) coi như **đạt**: 2 field E2E thật + suite xanh (trừ S36).
