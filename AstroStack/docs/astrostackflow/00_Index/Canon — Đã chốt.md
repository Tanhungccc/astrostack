---
tags: [canon, hub]
aliases: [CANON, Đã chốt, Chuẩn]
cap-nhat: 2026-11-12
nguon: [reports/beauty_20261111/08_CANON.md]
---

# Canon — Đã chốt

> [!important] Nguồn duy nhất cho "chuẩn"
> Mọi note khác **link tới đây**, không copy. Khi một mục đổi trạng thái, sửa file này + ghi changelog.
> Bản đầy đủ: `AstroStack/reports/beauty_20261111/08_CANON.md`.
>
> **Quy trình bắt buộc sau mỗi fix:** code → test → cập nhật CANON changelog → cập nhật note vault liên quan → kiểm tra wikilink + canvas.

## 1. Hợp đồng (LOCKED)

> **Không AI nào sinh nội dung. AI được phép biến đổi pixel khi có mô hình vật lý, provenance, opt-in và gate chứng minh flux/PSF/phantom.**

- AI chỉ chạm **3 bước**: denoise master, deconvolution, CR/star mask.
- **6 bước deterministic**: calibration, debayer, registration, stacking/drizzle, color, stretch.
- Cấm diffusion/inpaint/GAN super-res/"AI fill".

## 2. Sự thật đã đo (LOCKED)

| # | Sự thật | Số |
|---|---|---|
| F1 | Pipeline **không mất photon** | injection 20 frame, dither 78 px: recovery **0,9962/kênh**, peak offset (0,0) |
| F2 | "Flux 0,68–0,81" là **PSF giãn + aperture/background** | 5 frame = 1,000; 20 frame = 0,9962 |
| F3 | **Siril thắng 3/5 gate** A/B 50 frame | FWHM 2,83 vs 3,03; flux 1,155 vs 0,681; ΔE 9,08 |
| F4 | **Siril phình theo N, AstroStack theo output** | 12 GB → Siril 24–200 GB; AstroStack 116 MB in-place |
| F5 | **GPU chỉ ~7% run** | S2 2,5–3,0×; S3 3,4–9,4×; trần 29–47× |
| F6 | **3 engine khác estimator** | sigma-clip lệch 9,33% pixel ở n=8 |
| F7 | **Battery Alcyone không hợp lệ** | σ 1,31 vs 4,0; G6 no-star 1,343 |
| F8 | **Alcyone chưa phá sao trên M45** | flux 1,029; HFR 1,051; phantom 0,9% |
| F9 | **Drizzle v2 không sửa PSF** | raw 4,304 vs warp 4,372 input px (E2); PSF 1,53× còn do registration/seeing |
| F10 | **Registration không phải nút thắt** | residual sau lattice 0,043–0,078 px; FWHM chỉ lệch 5,6% |
| F11 | **Normalization không sửa màu/flux** | A/B addscale: ΔE 9,15, flux 1,86, retention A 0,624 |
| F12 | **M45 không LP: Siril vẫn 4/5** | ΔE 5,75; retention A 0,886 vs 1,308; v2 raw nét hơn RGB ~10% |
| F13 | **v2 same-grid: TIE** | flux 1,032 (hoà), peak 1,025, FWHM 3,193 vs 3,010, ΔE 4,09 |
| F14 | **v2 RGB16: file 1,50×, TIE** | 49,77 MB; FWHM 0,955; flux 1,032; ΔE 4,11 |
| F15 | **Peak disk v2 = 49,77 MB** | 1 file, 0 temp; Siril 12 GB → 24–200 GB |
| F16 | **Band out-of-core**: 475 frame dự kiến peak ~448 MB | CFA 398 + RGB 50; chưa đo runtime |
| F17 | **RGB phải drizzle scale 1** | S=2 rồi box-sum mất 3% FWHM (3,193→3,115); default đổi, S>1 raise |
| F18 | **Bilinear giữ flux; RCD/VNG bơm 11–13%** | loại RCD/VNG khỏi render default |
| F19 | **CFA S=1 = 99,5 MB** | thay 398 MB |
| F20 | **GPU drizzle chưa từng chạy**: thiếu `extern "C"` | 10 fail → 15 pass sau 1 dòng; S6 lôi ra |
| F21 | **Fused P5 steady 4,05 s**, Siril 9,7 s → 2,4× | parity bit-identical; batch=4 > batch=8 |
| F22 | **Cold run 14 s là JIT một lần/process**, không phải IO | prep 4,4 + phase-ref 2,6 + phase 1,8 + launch 2,2; IO warm 1,7–2,0 s |
| F23 | **P6 radix select**: steady 2,44–2,55 s (3,8–4,0× Siril); cold 8,4–8,9 s | `ndarray.sort` tốn 3,4 s/process; cold ≈ hoà Siril 9,7 s, **chưa A/B cùng protocol** |
| F24 | **P7: cold 6,41–6,65 s** | mọi reduce CuPy tốn 2,2–2,6 s/process; steady không đổi |
| F25 | **P7 không bit-identical (0,0029 ADU) nhưng hoà 5/5 gate** | thay đổi dưới độ phân giải của chính bộ đo |
| F26 | **P8: steady 1,80–1,90 s = 5,1–5,4× Siril; cold 5,2–6,0 s; parity 0 diff** | bỏ `.copy()` thừa + transfer uint16 rồi cast trên device |
| F27 | **Fused có masters + kappa-sigma + bỏ trần 120 frame** | sigma 50f: 8,07 s cold / 4,15 s warm; mean 1,80–1,90 s |
| F28 | **Clip là dao mổ, không phải bộ lọc** | sigma vs mean trên 50f sạch: median **0,000 ADU**, p99 5,20, ~1% pixel |
| F29 | **Fused normalize IKSS đã có** — cùng `_estimate_frame_normalization` + cùng hợp đồng áp-sau-warp như tiled | ref degenerate → raise (không stack thiếu normalize) |
| F30 | **`--fused-engine` wired vào CLI** — khuôn drizzle v2: loud-refuse mọi flag chưa hỗ trợ | mean/sigma-clip, bias/dark/flat, normalize, warm-fraction; registration translation only |
| F31 | **Gap normalize ĐÃ ĐÓNG**: fused-mean(+norm) ≡ tiled-mean(+norm) trên 50 frame | median **0,000**, p99 **0,000**, max 21,3 ADU (trước: median 2,882) |
| F32 | **fused-sigma vs tiled sigma-clip 3/3**: median 0,000, p99 2,95 | residual = khác biệt estimator (kappa 2-pass ≠ sclip 3 vòng), không phải lỗi cài đặt |
| F33 | **Winsorized-sigma tiled trên 50×4K: root cause = nanpercentile/nanmedian đi `apply_along_axis` (Python-call/pixel) + vòng sigma full-tile ~100 vòng** | sửa bằng sort-select bit-exact + active-set `carry` + scratch pixel-major; mask bit-equal, master ≤4 ULP float32; **7m26s xong** (trước: không bao giờ xong, chiếu ≥19 phút) |
| F34 | **Fused resume/checkpoint**: sidecar đơn-file (meta ghi cuối, 1 fsync), accumulators + affine + cursor khôi phục **bit-exact** | output resume ≡ uninterrupted (test bit-equal mean+sigma); mismatch → StackError loud; crash mất tối đa ~5 s tiến độ |
| F35 | **N2: fused-sigma KHÔNG đổi verdict M45** — tiled-anchor / fused-mean / fused-sigma đều B_WINS 3/5, gates lệch ≤0,04 % | fwhm 0,961–0,967 · mflux 0,998–1,000 · peak 1,109–1,131 · ring 1,070–1,074; điểm khóa estimator được gỡ trên dataset này |
| F36 | **Verdict M45 fair A/B phụ thuộc normalize**: chưa-norm = B_WINS 4/5 (flux 1,472); với addscale = B_WINS 3/5 (flux 0,998 tie) | số normalized là số hợp lệ cho protocol hiện tại; verdict cũ đo trên master NORM=None |
| F37 | **Fused E25 ramp gate**: cùng core tiled (rule v1 không copy), splice trước hash+normalize | NEXCL/EXCLPOL/RAMPKEPT + telemetry mirror tiled; resume sau splice bit-equal (test ghim) |
| F38 | **Fused WCS output (N5)**: CLI giải seed frame đầu (cùng `_wcs_bootstrap_seed` + hợp đồng tiled), `stack_fused_gpu(wcs_header=...)` stamp verbatim | None → KHÔNG có WCS keys — solve fail không bao giờ để lại WCS cũ/một phần; 5 test ghim (stamp verbatim, None, no-seed, solve, no-catalog) |
| F39 | **Engine default routing (ADR 33, N6)**: `--engine auto` route fused khi flag-eligible + Bayer CFA + CUDA; else tiled | gate ADR-32: speed 11× (1,8–1,9 vs 21,0 s), parity 0,000 ADU, verdict F35; refusal contract chỉ cho `--engine fused`; golden default winsorized-sigma vẫn tiled; suite 1432/0 |
| F40 | **N7: fused filters + quality weights** — `--filter-*` cùng core `analyze_fits_quality` (read-fail → KEEP; culling-all → loud), `--weight auto` (tiled `_compute_auto_weights` pre-gate) + `--quality-from` (discovery-order JSON → `outlier_safe_weights`); weighted accumulators Σw·x/Σw + weighted kappa-sigma; weights splice qua mọi kept-index list + trong checkpoint hash (resume bit-exact) | STACKMTH=WEIGHTED-MEAN/WEIGHTED-SIGMA + WHTSRC/WHTFILE/WHCLIP như tiled; 6 test ghim; suite 1438/0 |
| F41 | **ADR 33 amendment ACCEPTED (2026-11-13)** — `--combine sigma-clip` auto-eligible (route fused): cross-field NGC7293 + NGC7023 (median 0,673/1,353 ADU, peak ratio 0,9686/0,9910, verdict-neutral); golden default winsorized-sigma vẫn tiled; 2 test ghim; đóng item winsorized-in-fused (không làm band/segmented trừ khi gate DoD fail) | Nợ mới: mixed-exposure refuse gap (R4) |
| F42 | **R5+R4: per-channel normalize + fused mixed-exposure guard** — `--normalize addscale-rgb`/`mulscale-rgb`: stats per-channel từ Bayer sites (read budget 1/16 như mono, x_step=1 row-only), G pool 2 site, anchor population-median (frame-0 AWB outlier không được phép nhuộm master); fused refuse mixed exposure cùng core tiled; thực địa M33 279×30s: band +266 → −5.8 ADU; suite 1486/0 | Nợ R4/R5 đóng |
| F43 | **R6 giải quyết: FWHM 1.51× là đo lệch, không phải defect** — cùng scorer: master-star 4.64 px SẮC hơn raw 5.43; không radial growth (rotation loại); REGMODEL stamp trung thực (similarity/star không masquerade TRANSLATION) + analyzer uint16-BZERO fallback (filter không còn âm thầm vô hiệu); suite 1489/0 | R6 đóng |
| F41 | **P0.2c star-model sign contract (2026-11-13)**: `register_images` matrix = **mov→ref correction** (t = −d với displacement d — synthetic control `scripts/diag_star_matrix_20261113.py`: phase=+d, star=−d khớp 0,09 px); source_map mà warp tiêu thụ = **INVERSE** của matrix đó; guard phải so cùng không gian | trước fix: guard so −d vs +d → luôn lệch 2\|d\| → reject 45/50 (số 5,6 px là 2\|d\|); sau fix: `correction_matrix_to_source_map` + guard cùng không gian → **39/50 STAR** + 10/50 phase-fallback loud; **F50 A/B** (50 frame NGC7293, fused mean, same flags): FWHM 3,175→**2,978 px** (−6,2%), star peak G 12.628→13.313 (+5,4%), median nền 0 đổi; suite **1476/0**; 4 test ghim `test_star_registration_model.py` |
| F42 | **Guard hai chìa khóa (2026-11-13)**: phase hierarchical **degenerate trên frame AI-denoised** — static sensor pattern thắng zero-lag → trả ~(0,0) dù dither thật tới (−77, −89) px (Eagle 475/475 trước đó; NGC7293: **681/780 frame phase=(0,0)** với support 0–4%, matrix thật 53–54% — `scripts/diag_guard_reject_20261113.py`). Guard accept khi (agree phase ≤5 px) **HOẶC** (`affine_star_support` ≥6 pairs VÀ ≥25%; real 53% vs wrong 0–4% — giữa hai mức có margin) | **825 frame NGC7293**: trước = 44/824 STAR, master max G 1.469 (sao smear vì 95% frame không align); sau = notice "phase degenerate, confirmed by N stars", master max G **15.703 (~10,7×)**, FWHM **3,334→2,955 px (−11,4%)**, median nền giữ nguyên → root cause "mất sao 825 translation" chốt đủ vòng; support tính ở **toạ độ superpixel** (source_map full-res phải chia scale trước) — bẫy đã trả giá trong test |
| F44 | **S4 hybrid moments-winsorized combine (fused, 2026-11-13)** — `--combine hybrid` (fused-only, 3-pass: stats → kappa gate on µ₀/σ₀ + accumulate accepted moments → clamp ALL finite samples to [µ₁±κσ₁] and mean) + CPU ref `moments_winsorized_ref`; `STACKMTH=HYBRID`, `NREJPIX` = clamped samples. Keeps star/aperture flux kappa discards (aperture flux ≥ tiled-winsorized −1%%, > kappa on contaminated star) while repurposing the checkpoint `sq` buffer (no extra buffer) and staying bit-exact on winsor-stage resume. Loud refusal: hybrid + quality weights. Tests: `test_fused_hybrid.py` (5). Critical fused regressions 56/0; full suite run hung in env (unrelated) — rerun recommended | card S4 impl |
| F45 | **P0 (2026-11-13): tilt FWHM + kiểm chứng sentinel/GUI** — `quality/tilt._estimate_fwhm` chuyển sang FWHM moment bậc hai trên residual trừ nền (thay `2.355·std` cả patch, đo nền/sai Moffat); sentinel repair test `test_repair_with_registered_frames_removes_shifted_trail` xác nhận pass; `QThread.terminate()` không có trong `src/` | vault Nợ P0 cập nhật |
| F46 | **P1 (2026-11-13): S14 + S18** — `stretch.stretch_to_8bit` mặc định SP=None tự ước lượng sky (khớp export, S14 chốt); cosmetic nanmedian-axis0 gate K≤16 đo+ghim parity bit-identical (K thực tế 4/8, wrapper từ chối K>16, S18) | vault Nợ S14/S18 đóng |
| F47 | **P2 (2026-11-13): R2/R3 lifecycle + S10 parity** — memmap lifecycle: postprocess + calibration dùng `AtomicMemmap` (flush-fail loud, ctx close), `fits_stack` harden `repair_map`/outer finally (close luôn, flush-loud chỉ khi thành công); R3: pool I/O FITS bị chặn bởi `min(..., OPEN_FITS_LIMIT.capacity)` + re-assert ownership ngay trước ghi result/mask/sentinel; S10: `postprocess._telemetry` đếm + warn-lần-đầu như `fits_stack`; **full suite tái xác nhận 1507 passed / 0 failed / 23 skipped** sau F47; R2 tail `fits_stack` (`ca6194a`): `result_map` w+/r+ resume + sentinel z/n offset-views qua `AtomicMemmap` (`offset=` param cho 2 view/file, `cleanup_on_error=False` giữ work file cho --resume) + mask-manager lifecycle fix (`02d3392`: đăng-ký manager trước `__enter__`, clear sau early-exit shape-mismatch), suite **1507/0** tái xác nhận | vault Nợ R2/R3/S10 cập nhật |
| F46 | **P1 (2026-11-13): S14 + S18** — `stretch.stretch_to_8bit` mặc định SP=None tự ước lượng sky (khớp export, S14 chốt); cosmetic nanmedian-axis0 gate K≤16 đo+ghim parity bit-identical (K thực tế 4/8, wrapper từ chối K>16, S18) | vault Nợ S14/S18 đóng |
## 3. Phương pháp chuẩn

| Bước | Chuẩn | Trạng thái |
|---|---|---|
| Calibration | dark+flat, không trừ bias lần hai; dark-optim | LOCKED |
| Cosmetic | median cùng màu; `warm_fraction=0` | LOCKED |
| Debayer | **CFA drizzle** (không debayer), OSC scale=pixfrac=1 | LOCKED (method) / OPEN (code) |
| Registration | phase + gate; star-match fallback | PROVISIONAL |
| Normalize | `addscale`, median/MAD global 1/4 | LOCKED |
| Rejection | winsorized **3/6** cho OSC/LP | LOCKED cho Seestar |
| Combine | weighted mean sau rejection | LOCKED |
| Drizzle | counts, square, raw pixel, exact polygon, band | CORE+IO+calib LOCKED; CLI v2: CFA/RGB16 + similarity rotation wired; OPEN GPU scatter/out-of-core |
| Background | RBF thin-plate + star mask | PROVISIONAL |
| Deconv | RL+TV, PSF đo, FWHM≥1,8, MTF pre-check | PROVISIONAL |
| Denoise | wavelet starlet+Anscombe trên L; Alcyone opt-in | PROVISIONAL |
| Stretch | GHS Payne HP=0,7, shared luminance | LOCKED |

## 4. Ngưỡng công bố

FWHM ≤0,95 · flux ±0,05 cả 3 tercile · peak ≥1,05 · ring SNR & detail ≥1,10 · ΔE2000 ≤2,3.
**≥3/5 mới được viết "vượt Siril".**

## 5. Chưa chốt

Hợp nhất engine · output 16/32-bit · distortion/homography · proper coadd · AI deconv · M1/M2 · Alcyone L3.

## 6. Đã fix (2026-11-11)

- **S1** drizzle weight dùng chung 3 kênh → chia lại; test `test_drizzle_level.py`.
- **S2** export NaN→0: all-NaN raise, partial NaN đếm + warn; test `test_export_silent_failures.py`.
- **S3** PNG `cv2.imwrite` fail → raise, không trả file cũ.
- **S4** `AtomicMemmap` flush fail → `StackError`, không `os.replace`.
- **S5** tile cache key + mtime/size; clear đầu run.
- **S6** GPU drizzle fail → `StackError`, không re-scatter CPU.
- **S7** WCS structural fail → `WcsMappingError`, không im lặng 0 sao.
- **S8** sidecar denoise missing/hỏng → `StackError`, không đoán `scale=1.0`; `Path` import fixed.
- **S9–S12** fallback/recovery: opt_wmean GPU→CPU loud; telemetry lần lỗi đầu in stderr; mosaic cache atomic; degenerate affine raise + resampling log once.
- **S13/S19/S20** lỗi hệ thống: sidecar `close`/`unlink` fail báo; CUDA pool `free_all_blocks` fail loud; `OSError` không còn là "backend failure".
- **S15–S17** layout/hằng số: tile bound có tên + nguồn; sentinel từ chối channels-last; normalize nhận cả hai layout RGB.
- **REGMETH** lấy method thật từ estimates (LATTICE vs PHASE).
- **P0 flux**: injection 20 frame → 0,9962/kênh; không mất photon.

## Liên kết

- [[Chương trình ảnh đẹp 2026-11]] · [[Chương trình 2026-11]] · [[Đo flux sao]]
- [[Coding doctrine]] · [[Nợ kỹ thuật và rủi ro]] · [[AstroStack Brain]]