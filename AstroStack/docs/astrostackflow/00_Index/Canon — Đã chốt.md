---
tags: [canon, hub]
aliases: [CANON, Đã chốt, Chuẩn]
cap-nhat: 2026-11-13
nguon: [reports/beauty_20261111/08_CANON.md, docs/08_PROGRESS.md, docs/astrostackflow/2026-11-13.md]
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

- **F52 (2026-11-23)** — Audit `local_bayes` **giữ nguyên vẹn**: `measure_noise_ratio` + `_pinned_fwhm_ratio` là bằng chứng audit cho stamp BAYESK. **Từ chối sigma-40 decimation** — không đánh 3–4 s wall lấy việc đổi định nghĩa metric đo lường (hợp đồng card 97/S31).
- **F53 (2026-11-23)** — **Hợp đồng preview LUT**: đường xuất JPEG/PNG (`stretch_to_8bit`, `curve_lut=True`) được phép lệch **≤ 1/255** sau quantization (ghim test); **mọi file FITS** (`out.fits`, `<master>_finish.fits`) viết từ array đã xử lý, KHÔNG đi qua stretch — **0,000000 ADU bit-exact** (ghim acceptance). Tách rạch ròi: master khoa học vs preview hiển thị.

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
| F38 | **Fused WCS output (N5)**: CLI giải seed frame đầu, propagate trên master → `ASTAP_S`/`WCS_SRC` ghi header khi solved | propagate/reproject tắt (invariant=ref) |
| F39 | **P0 registration vector hoá** (2026-11-12): Phase NCC `float32` + FFT thực (lưới con vẫn kép), ECC gradient theo-lô (mask phạt +1) — số học thay đổi, gate `≤0.05 px` so với main, `.npy` cũ không tương thích | `test_registration_p0_vectorized.py` + bench |
| F40 | **N7 fused filters + quality weights** — `--filter-*` cùng core `analyze_fits_quality`, `--weight auto`/`--quality-from` (discovery-order JSON, `outlier_samples=N-1` floor, bit-parity); `deeperstack` compat pending | 1377/0 |
| F41-adr33 | **ADR 33 amendment ACCEPTED** (2026-11-13): `--combine sigma` auto-route fused (capability-lag đã gỡ) | `docs/21_ADR_ENGINE_DEFAULT.md` |
| F41 | **P0.2c star-triangle affine out-of-core** (2026-11-13): `registration_model='star'` + `stack_from_files` (GUI/CLI/fused), parity translation | 1474/0 |
| F42 | **Out-of-core star-sign contract + two-key registration guard** (2026-11-13): `_warp_motion_image` áp transform-inverse (forward frame→ref), `_compute_warp_inverse` similarity/affine/homography, guard theo `(model, method)`, `star` identity fail fast | 1478/0 |
| F43 | **R6 FWHM master 1.51× raw — RESOLVED** (2026-11-13): measurement artifact (mid-exposure epoch PW×1.88, FWHM×1.75), không phải registration/downsample; drizzle 2× không cải thiện FWHM | 80★ cross-match |
| F44 | **Exposure strategy — design + probe-only** (2026-11-13): `_derive_frame_exposure_s` đọc EXPTIME/EXPOSURE/LIVETIME (ASIFitsView-first), probe 60+30; **CLI/production chưa đổi** (gated post F46/consensus) | probe 3/3 |
| F45 | **P1.11 per-channel normalize RGB** (2026-11-13): addscale/mulscale mean+scale theo từng channel R/G/B (RGB→luma, CFA→unchanged), preserve tint; opt_wmean SAOIMAGE path + explicit acceptance | 17 tests |
| F46-p2 | **P2 R1/R2/R3/S10** (2026-11-13): fused provenance `engine=fused` + `stacking_passes` + `outlier_model`; `_ManagedMask`/GPU `_ManagedCudaMask` RAII + leak regression; `_CappedThreadPoolExecutor` 2×workers cap + write assert; S10 telemetry loud + fail-count | 1507/0/23 (commit state) |
| F46 | **P1 S14 + S18** (2026-11-13): `stretch.stretch_to_8bit` SP=None auto sky (khớp export, S14); cosmetic nanmedian-axis0 gate K≤16 parity bit-identical (S18) | vault Nợ S14/S18 đóng |
| F47 | **R2 tail GPUStacker mask manager** (2026-11-13): `_ManagedCudaMask`/`_mask_from_bool` RAII cho `stack_with_rejection`; regression test restore PoolUsedBytes | regression test |
| **F48** | **Autopilot được phép đổi default chạm điểm ảnh** (2026-11-16, user đồng ý): `combine`, `normalize=addscale` (IKSS), `registration_model`, `drizzle-engine v2`, `colour=PCC v2` do `pilot/plan.py` quyết, **với hai điều kiện**: (a) mỗi quyết định mang `reason + evidence` in trong báo cáo; (b) không được lùi bất kỳ số nào trong matrix card 50 quá gate (`fwhm_px` không tăng, `delta_e_sky` AP-18, `n_stars` AP-19) và master phải parity với `astrostack stack` (median \|Δ\| = 0) | card 51 §4 M2 gate; user 2026-11-16 |
| **F49** | **Không có điểm tổng hợp "đẹp" cho tới khi user chốt trọng số** (2026-11-16): harness chỉ xuất matrix 8 số; verdict = `null` + lý do trong JSON. Lý do: trộn nét/màu/nền thành 1 số sẽ cho phép thứ này mua bằng thứ khác — đúng chỗ self-deception dễ nhất | card 50 §7 |
| **F50** | **Chính sách loại frame của autopilot** (2026-11-16): warn khi loại >10% phiên; **từ chối chạy** (typed error, kèm hướng dẫn) khi >25% trừ `--force`; mỗi frame loại phải có `reason` trong telemetry (`ramp-v1`, `registration_support`) | user đồng ý; `quality/auto_exclusion.py`, card 48b |
| **F51** | **Tên chính thức của tầng quản lý dòng chảy dữ liệu = CHRONOS** (2026-11-16, user đặt): đường ống có điều tiết theo 4 luật Đ1–Đ4 — hàng đội có trần theo RAM · dồn ngược (backpressure) · chồng lấp I/O↔tính toán · **một khung hình chỉ đọc một lần** (luật Đ4 đang bị vi phạm, đo = 42 % thời gian run fused 12 frame). Tên của cả phương pháp: **Tuyển chọn theo đo lường**. Quy tắc đi kèm: chỉ đặt tên khi module ra đời (Ananke=gate, Mnemosyne=ngân sách RAM, Metis=chính sách — tất cả *chờ*), và **không** đổi tên code cũ chỉ cho đẹp | [[Phương pháp của dự án]] §1b–§1c |
| **F52** | **Denoise giải tích (card 61) chỉ mở ở cửa Autopilot** (2026-11-18, user): `ai/agent.py` bật `local_bayes=True` mặc định (0 knob, tự động); **`cli_advanced` và GUI giữ `False`** cho tới khi xong tối ưu tốc độ (Chronos / Numba-fuse, AP-14) — lý do: hai cửa đó dành cho người dùng kiểm soát thủ công từng bước, mở khoá đồng bộ ở giai đoạn hoàn thiện giao diện. Điều kiện tiên quyết đã cưỡng chế trong service: master phải RGB + có `EQCFA` + có tín hiệu sao >20σ; cửa tự động skip **có tên** (`BAYESK=skipped` + warning), yêu cầu tường minh thì raise | card 61 §21, plan §14.31 |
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

## 5. Chưa chốt (tóm tắt, 2026-11-13)

- **Default engine**: auto-route fused cho `mean` + `sigma` (ADR 33 accepted 2026-11-13); chưa unify engine path/config hoàn toàn.
- **Distortion/homography end-to-end**: core/Numba/GPU warp+solver đã có; WCS→pixel path/field validation/acceptance trên data thật còn WIP.
- **Proper coadd / local-FWHM weighting**: chưa có.
- **Output 16/32-bit, AI deconv productization (M1/M2), Alcyone L3**: mở.
- **Exposure strategy production path** (F44): probe-only, CLI chưa đổi.
- **Corpus P0.5**: tiêu chí định tính đo được + 3 master so sánh sẵn (`ngc7023_821_*`, `m33_987_fused_kappa_star.fits`); consensus/chốt theo ADR 32 chờ review.

Xem `docs/08_PROGRESS.md`, `docs/21_ADR_ENGINE_DEFAULT.md`, [[Kiểm kê thuật toán và kế hoạch vượt Siril]], [[2026-11-13]].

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