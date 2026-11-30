---
tags: [bai-hoc, rui-ro]
aliases: [Tech debt, Rủi ro, Open items]
cap-nhat: 2026-11-16
nguon: [docs/00_OVERVIEW/REPO_MAP.md, docs/08_PROGRESS.md, AGENTS.md, reports/research_20261106/47_research_card_psf_chromatism_verdict.md]
---

# Nợ kỹ thuật và rủi ro

> [!summary] Đọc note này trước khi hứa "xong"
> Danh sách dưới đây là những chỗ **đã biết là chưa xong**. Không cái nào chặn build, nhưng tất cả đều có thể làm sai kết quả hoặc mất thời gian.

## Rủi ro cao (R1–R3)

| # | Vấn đề | Bằng chứng | Hệ quả |
|---|---|---|---|
| R1 | `cp.asarray` mỗi frame/tile, chưa reuse buffer — **giảm 2026-11-13 (P2):** `gpu/staging.py` thêm staged-upload pool (pinned host buffer, byte-identical, f64 narrowing giữ parity); wire vào `add_frame_batch`/`add_moment_batch`/`calibrate_batch[_device]`/`fused_grbg_prep_batch` (copy=True ở các site mutate in-place). Bench: pinned 5.8× trên bench thuần H2D nhưng end-to-end ~1× (H2D không phải nắm đuông của wall time tại call site này) — không flip khác; parity ghim `test_gpu_staging.py` (6). Còn: các site reshape/khác trong `backends.py`, `fits_stack` (3), `drizzle_core_gpu`, `fused_gpu` norm coeffs |
| R2 | Vòng đời output memmap còn `flush()` + `os.replace` thủ công — **giảm 2026-11-13 (P2):** `postprocess.py` + `calibration.py` dùng `AtomicMemmap` (flush-fail-loud/ctx close; calibration: result w+ + scratch w+ hai pha, reopen `r` cho FITS). `fits_stack.py`: `result_map` w+/r+ resume và sentinel z/n offset-views chuyển sang `AtomicMemmap` (mới: `offset=` param cho hai view trên một file; `cleanup_on_error=False` giữ work file cho --resume) + harden repair/finally. Còn: một vài site flush giữa chừng (mask manager luồng lẫn đã fix: đăng-ký manager trước `__enter__` + clear sau early-exit shape mismatch — hết leak handle) |
| R3 | Nhiều `ThreadPoolExecutor` chia sẻ budget FD + ghi memmap theo index — **giảm 2026-11-13 (P2):** mọi pool đọc FITS trong `fits_stack` bị chặn bởi `min(..., _OPEN_FITS_LIMIT.capacity)` cùng semaphore chung; write region re-assert ownership ngay trước ghi result/mask/sentinel (_assert_tile_ownership lần 2). Còn: assert/ownership cho các site ghi khác (drizzle band, repair) khi refactor sâu |
| R4 | ~~Mixed-exposure refuse gap~~ **ĐÃ SỬA 2026-11-13** — fused giờ loud-refuse cùng core `_calibration_metadata`; test ghim `test_fused_loud_refuses_mixed_exposure`. Tình cờ bắt sống trên thật: dir M33 trộn 30s (11-08) + 10s (07-25) | parity-contract | (đóng) |
| R5 | ~~Band cam mép trái master M33~~ **ĐÃ SỬA 2026-11-13** — root cause giữ nguyên (đo ở dưới); fix = per-channel normalize `--normalize addscale-rgb`/`mulscale-rgb` (estimator Bayer-site 1/16 sample budget, G pool 2 site, ANCHOR = population median per-channel vì frame 0 có thể là outlier R−B+329 vs median +36) | thực địa 279×30s: edge↔interior R−B +266 → **−5.8 ADU**; suite 1486/0 | residual: cast toàn cục còn lại là việc color-calibration, không phải stacking |
| R6 | ~~FWHM master 1,51× raw~~ **ĐÃ GIẢI QUYẾT 2026-11-13: đo lệch phương pháp, không phải defect** — cùng scorer `analyze_fits_quality` (512/128 patch): raw 20s ≈ 5.21–5.69 px; fused-trans 5.42; **fused-star 4.64 (SẮC hơn raw 15%)**; tiled-winsor 5.43. Không radial growth ở mọi master → rotation residual KHÔNG phải nhân tố. Provenance `_star` đã xác nhận: fused hỗ trợ similarity/star qua external affine — REGMODEL stamp vô điều kiện TRANSLATION → **đã sửa** (REGMODEL = model thật + test ghim). Fix phụ: `analyze_fits_quality` crash trên raw uint16 BZERO (memmap) → làm `--filter-*` âm thầm vô hiệu trên Seestar thật → đã sửa (probe section + memmap=False fallback) | experiment A/B rotation-model **không cần nữa** — không có evidence radial blur; nếu muốn sắc hơn nữa: Lanczos-4 warp (nhỏ) hoặc star/homography model cho fused (lớn) |


## Chức năng "đỏ" (tồn tại nhưng chưa nối)

- `chroma_clean.py` — không còn trong `src/` (chỉ sót nhắc metadata/egg-info); coi như đã loại khỏi đường mã chính.
- `annotation.py` — ~~chỉ GUI~~ **đã có đường CLI/report 2026-11-13 (P1):** `astrostack annotate <fits> [-o report.json]` (cần celestial WCS, không đoán; 0 entries loud nếu thiếu). Fix kèm: projection dùng đúng cột RA/Dec (trước đó dùng nhầm mảng góc footprint → luôn rỗng).
- Native C/C++ — **đã gỡ** 2026-11-05 (commit `3795e7c`), không còn là "nợ".

## WIP / chưa đạt gate

| Hạng mục | Trạng thái |
|---|---|
| Sentinel repair | ~~test fail ổn định~~ **đã kiểm chứng pass 2026-11-13 (P0):** `test_repair_with_registered_frames_removes_shifted_trail` xanh trong trạng thái hiện tại; không còn blocker WIP này |
| GPU registration default | mới 2.1×, gate là ≥3× → chưa flip |
| `psf_fdr` | chậm ~40 phút/150 frame; không cải thiện đo được |
| Star recovery flux | ~0.909, 8/16 sao mờ không blend |
| **PSF giãn, không mất photon** | 50 frame A/B giữ 0,681 flux aperture/model; injection 5 frame recovery **0,9992/kênh**, peak offset 0 → chỉ giãn PSF. Xem [[Chương trình ảnh đẹp 2026-11]] |
| `quality/tilt.py` FWHM | ~~`2.355·std` trên cả patch (đo nền, sai Moffat)~~ **đã sửa 2026-11-13 (P0):** `_estimate_fwhm` dùng FWHM moment bậc hai trên residual trừ nền (Gaussian-equivalent, profile-agnostic cho tilt-gradient); test NaN-guard + Gaussian pin `test_tilt.py` xanh, `test_optics_qa.py` không hồi quy |
| GUI `QThread.terminate()` | ~~có thể hỏng CUDA context~~ **đã kiểm chứng 2026-11-13 (P0):** không có `QThread.terminate()` trong `src/` (GUI dùng QThread workers không terminate cưỡng bức); rủi ro nêu không hiện hữu ở mã hiện tại |
| Stack CPU registration | chậm ~30× so gọi trực tiếp (GIL/thread/BLAS) |
| Alcyone | ~~battery FAIL G1/G2/G3/G6 (flux 1.045, FPR 0.0042, null σ 14.1, ρ1 0.597, FWHM 1.33) — đó là số **run_v4_s11**~~ **cập nhật kiểm kê 2026-11-16 (AP-25, plan §14)**: ~~model tốt nhất `run_v5_s11` (σ2,8) vẫn FAIL G1/G2/G6~~ **cập nhật 11-17 (AP-25 §14.5–14.9)**: model tốt nhất là **`run_v4_s12`** (5/9 · D9 faint 1,033 · master star/faint 1,009/1,038); `run_v5_s11` FAIL G1/G2/G6 và **P5 chroma 7,8× tol**. **Nhánh N2N bị bác bằng đo**: `v6_s11` ăn **28 % bụi tinh vân** (D9 faint 0,724, P8 0,54–0,60) nhưng **sao thật vẫn nguyên** (P6 0,999) — gate G5+P8+D9 đã chặn; sweep lr 1e-4→5e-6 cho thấy arm nhẹ chỉ tiến về INIT, đổi lấy fwhm 1,447 (PSF nở 45 %), **0/4 arm đạt gate**. Cơ chế: PSF cặp half-stack (8,3–10,0 px) ≠ PSF triển khai (7,7 px). File kho `alcyone.onnx` = bản v1 canary@16 âm, **không dùng**. Gate còn mở của `run_v4_s12`: **G2 null · G3 whiteness · P5 chroma**. Kế tiếp: chủ dự án chọn **(a)** denoise miền frame trước stack (như `raw_denoise` Seestar, card 54) hay **(b)** sửa 3 defect bằng synthetic-only → AP-22 |
| ~~Fused thiếu normalize frame~~ | **ĐÃ ĐÓNG (F31, 2026-11-12):** fused có IKSS normalize cùng hệ số tiled; đo 50 frame — fused-mean ≡ tiled-mean median/p99 **0,000** (trước: 2,882); sigma p99 2,95 = khác biệt estimator (F32) |
| Gate flux Eagle | aperture r=7 báo 0.756 nhưng model flux 0.807 và PSF giãn 1.7×; sharp25 không cải thiện → xem [[Đo flux sao]] |
| **PCC estimator chưa A/B trong production** (N-47a, 2026-11-16) | Card 47 đo: trên M45 (60 sao sáng) đổi từ PSF-σ-chung → per-channel σ hoặc aperture r=6 giảm scatter B/G ~2.9× và đổi K 10–25%, nhưng **engine nào được mặc định vẫn là quyết định cũ**. Path v2 (`calib/psf_photometry.py`) chỉ flag `near_edge` — **chưa loại sao bão hoà/crowding** dù `photometry.py` đã có `saturation_adu`/`crowd_sep_px`. Gate mở: scatter giảm ≥1.5× và \|ΔK\| ≤5%; chưa parity thì không merge (doctrine #7) |
| **White reference là hệ số ẩn** (N-47b, 2026-11-16) | `teff:6500` ↔ `sed:wb_avg_spiral` làm K_R của Helix chạy ~18% (0.920 → 0.776) trong khi K_B ổn định ~0.93. Chưa đưa spread vào `sigma_gains`/provenance/UI ⇒ người dùng không biết độ bất định hệ thống này |
| **Master stale trên đĩa** (thủ tục, 2026-11-16) | `NGC7293_master{,_v2,_v3}.fits` (kể cả bản ở `D:/astro_masters`, `%TEMP%/siril_h2h`) **không còn sao** (peak/sky 1.14–1.75, retention 0.046, PCC `n_good=14/2335`). Engine giờ từ chối (`star_integrity`, commit `937b7ce`) nhưng file vẫn nằm trong inventory/bench script cũ ⇒ dễ bị lấy lại làm benchmark. Benchmark đúng: `ngc7293_825_star_2key.fits` (peak/sky 13.55, `n_good=763`) |
| **~~Profile/whiteref short-name chưa có chỗ cài~~ (N-47e / AP-11, đã đóng)** | Đã tạo `data/calib/sensor_profiles/` (kèm `README.md`), neo `synphot.PROFILES_DIR` theo repo root, thêm `resolve_profiles_dir()` tôn trọng `ASTROSTACK_SENSOR_PROFILES` (`""` tắt user dir), và khóa docstring `load_sensor_profile()` trả `(sensor, filt)` với key chuẩn `"RED"/"GREEN"/"BLUE"` + unit test `test_ap11_profiles_dir_and_env_short_name_contract`. |
| Speed S2 | **Chốt 2026-11-11: KHÔNG ĐẠT.** CPU 50 frame **344 s** (baseline 346 → gate 173 fail); GPU auto **52 s** nhưng **parity fail** (lệch 0,13 px, 11% pixel >1%, mean 5,9 ADU) → không tính; Siril cùng script **9,7 s** ⇒ còn **5,4×**. A8 GPU WSC chậm hơn host 2,17×; A4 cosmetic còn mở. Đã sửa virtual dither: CPU áp offset vào map toàn cục + mở bbox; 1 frame mean 0,009 ADU, 50 frame dither ON mean 0,107 ADU; CPU reg + GPU stack **40,8 s**; còn GPU registration sai peak (đã sửa: guard override; GPU shift khớp CPU max 0,0, GPU auto **28,8 s** (tiled, sau S3 P4 cosmetic kernel; trước 37,8 s) — S3 fused frame-major **16,3–16,8 s**, parity 5,7e-5 ADU, batch>4 OOM — Siril 9,7 s → **1,7×**; cần P5 stream overlap trước khi wire CLI. **Bước 2+3 (2026-11-12):** P5–P8 xong (steady 1,80–1,90 s); fused có masters + kappa-sigma + normalize IKSS + `--fused-engine` wired CLI (loud-flag). Đo lại 50 frame: gap 2,882 → **0,000 ADU** (fused-mean ≡ tiled-mean, p99 0,000); fused-sigma vs tiled-sclip p99 2,95 (estimator, F32); wall 8,5/10,2 s vs tiled 21,0/42,3 s. |
| ~~Speed W1~~ | **ĐÃ SỬA (F33, 2026-11-12):** root cause = nanpercentile/nanmedian Python-call/pixel (357 s/call ở 4K) + vòng sigma full-tile ~100 vòng; sort-select bit-exact + active-set carry + scratch pixel-major; 50×4K **7m26s xong** (trước: không bao giờ xong); mask bit-equal, master ≤4 ULP float32; test ghim `test_winsorized_guard_parity.py`; còn mở: share sort, partition fast-path |

## Nợ kiến trúc

- **Nợ thuật toán:** 6 nhóm SOTA (P0.0/0.0b double-warp `--drizzle + similarity` đã sửa 2026-11-12) — xem [[Kiểm kê thuật toán và kế hoạch vượt Siril]].
- **3 engine stacking** không parity ([[Ba engine xếp chồng]]).
- `fits_stack.py` 7.766 dòng — CAP-EXCEED có lý do, nhưng là điểm nghẽn hiểu biết.
- 3 đường stacking + 2 PCC + 4 quality path trùng chức năng (audit) — chi tiết rủi ro/khoảng trống PCC, catalog offline, detector/photometry, WCS propagation và lộ trình ưu tiên: [[Kế hoạch PCC, WCS và plate solving]] (reconcile trạng thái 2026-11-16, §2.0). **Cập nhật 2026-11-16:** catalog đã về một cổng (`GaiaCatalogProvider`), photometry aperture đã về một contract (`photometry.py`), PCC v2 (card 44) là engine thứ hai **song song**, chưa merge — và **chỉ CLI mới chọn được v2** (`--pcc-engine v2`); GUI (`color_calib.apply_post_colour`) và `cli_advanced.cmd_spcc` vẫn v1. P2 (detector chung `DetectedSource`) vẫn chưa làm.
- **4 đường registration, gate star-support mới bọc 3** (card 48): tiled-CPU, tiled-GPU-batch và drizzle v2 gọi chung `registration/support.py`; **fused device tự correlate trên device nên chưa trọng tài** (notice + `REGGATE=NOT_APPLIED`). Port fused là việc kế tiếp; thêm `--engine auto` route mặc định sang fused ⇒ thực tế lỗ hổng vẫn còn đường vào.
- `integration/pipeline.py` và `fits_stack.py` chia sẻ khái niệm nhưng không code.

## Silent bug backlog (2026-11-11)

> [!note] Quy ước ID: trang này giữ **nợ/bug** (`S##`). **Thứ tự làm + trạng thái** nằm ở [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] (`AP##`). Một bug có việc tương ứng thì trỏ sang `AP##`, không copy mô tả dài hai nơi.

S1–S13, S15–S17, S19/S20 đã fix + test (13 test mới, full suite 1344 pass). Chi tiết + luật fallback: [[Silent bugs và fallback]].

| # | Còn mở | Vì sao chưa sửa |
|---|---|---|
| S14 | ~~`stretch.stretch_to_8bit` default SP `0.05` vs `export` `None`~~ **đã chốt+sửa 2026-11-13 (P1):** `stretch.stretch_to_8bit` mặc định `symmetry_point=None` và tự ước lượng từ sky (GHS) như `export.stretch_to_8bit`; truyền float để giữ điểm cố định legacy. API phụ, in-tree không hồi quy (`test_export_*` xanh) | — |
| S18 | ~~`cosmetic.py` chọn kernel theo `shape[0] <= 16`~~ **đã đo+ghim 2026-11-13 (P1):** cosmetic chỉ dựng K=4 (cross) và K=8 (same-colour) float32 — trong buffer/verified của kernel; wrapper từ chối K>16 (nới gate phải đổi buffer); parity bit-identical ghim `test_fast_kernels.TestFastNanmedianAxis0` (K=1..16 + fallback K=17) | — |
| **S21** (2026-11-16, **ĐÃ SỬA cho tiled + drizzle v2 + fused device (card 49)**) | `estimate_translation_hierarchical` — **định vị bất thường: nằm trong `src/astrostack/cfa.py:325`** (module debayer), không phải `registration/` — đường CPU production từng trả ~(0,0) cho frame dịch thật 60–80 px; nhánh lỗi `use_origin` (`cfa.py:391-405`) **và** trường hợp surface có đỉnh thực sự ở zero-lag | Đo bằng production input chain, **139 cặp / 10 run / 3 trường / tol 1–3**: 53 cặp contradicted (support ≤ **0.011** ↔ correct ≥ **0.593**, margin 54×; 49/53 là `(0,0)`; 36/53 qua `use_origin`; sai median 52.9 px, max **812.5 px** ở NGC 7023 — ca này không liên quan zero-lag). **Fix đã wire**: `registration/support.py` (arbitrate theo star-pair support) + `fits_stack._estimate_registrations` (CPU & GPU batch, policy **cull frame**) + `stacking/drizzle_v2_stack` (policy **raise**); provenance `REGMETH=PHASE+SUPPORT`, HISTORY `state=override`, cache v2, telemetry `registration_support`, 21 test `test_registration_support.py`; e2e: gate bật → 49 đỉnh sao / peak-sky 4.32, gate tắt → 0 đỉnh. Escape `ASTROSTACK_REG_GATE=off\|warn`. **Còn mở**: (1) ~~**fused device route chưa có gate**~~ — **đã bịt bằng card 49** (probe s=2 quyết định, escalate về đúng gate tiled; nghiệm thu: fused-on vs tiled median \|Δ\| 0.000 ADU, corr 0.99999; peak/sky 9.02 ↔ 5.56 khi tắt gate); (2) `no_reliable_translation` (11/139) mới khuyên `--registration-model star`, chưa tự chuyển; (3) false-alarm rate trên field dày mới có 25 cặp (M45+NGC 7023); (4) **N-49a** — nghiệm thu gate fused mới chạy 6 frame, budget card 49 §9 đòi ≥16 frame để đóng cửa perf **Đã kiểm chứng dữ liệu thật 11-16 (phiên 4)**: 4 frame Helix stride 25, gate bật peak/sky 8.97 & NaN 124 ↔ gate tắt 7.82 & NaN 4320; hai ca `(0,0)` được sửa bằng star_map 79% / mode 77% support |

| **S22** (2026-11-16, **đã sửa trong phiên**) | `star_integrity.measure_star_integrity` **từ chối oan master tốt** khi ảnh có NaN border | Tiled stack của frame dither lớn để lại NaN ở vùng không phủ (đo: 124 px G = 1.5e-5 trên master có 126 đỉnh sao). Reduce thô ⇒ `median/max` = NaN ⇒ `peak/sky = 0.00` ⇒ `NO STELLAR SIGNAL`. Phát hiện **nhờ** chạy A/B dữ liệu thật của S21, không phải nhờ test (test cũ chỉ dùng ảnh không NaN). Sửa: mọi thống kê trên finite samples, `maximum_filter` trên `-inf`, thêm `nan_fraction` + trần `DEFAULT_MAX_NAN_FRACTION=0.5`, 2 test ghim (`test_star_integrity.py` 10 test). **Bài học:** mọi gate đọc ảnh thật phải coi NaN là trạng thái, không phải giá trị |
| **S23** (2026-11-16, **đã sửa**) | mọi stack **tiled GPU device-warp** chết: `TypeError: Implicit conversion to a NumPy array is not allowed` | R1 (`4a275d6`, pinned-staging pool) thay `cp.asarray` bằng `staged_upload`, mà hàm này mở đầu bằng `np.ascontiguousarray(host)` — ba device twin card 39 (`add_frame_batch_device` / `add_moment_batch_device` / `calibrate_batch_device`) delegate vào đó nên nhận mảng CuPy. Lọt qua vì **test duy nhất coverage chúng (`test_fused_warp_parity.py`) tự skip khi tiến trình khác giữ GPU** — máy này là `steam.exe`, tức route production chạy với 0% coverage mà suite vẫn xanh 1600+ test. Sửa: `staged_upload` short-circuit device array (cùng dtype cast, tôn trọng `copy`), zero NumPy contact; pin bằng `tests/test_staged_upload_device_passthrough.py` (stub `cp`, chạy **không cần GPU**, và tự kiểm stub reproduces đúng `TypeError` gốc). **Bài học:** coverage điều-kiện-theo-môi-trường = không có coverage; hợp đồng của device twin phải có pin chạy được trên CPU. Phát hiện **nhờ** chạy A/B dữ liệu thật của card 49, không phải nhờ test |
| **S24** (2026-11-16, **ĐÃ SỬA `c08164f`**) | Đường autopilot **không có star-support veto**; cộng một helper **chết** có hành vi nuốt lỗi đăng ký | Hai sự thật, ghi đúng để không phóng đại: (1) `integration/pipeline.py:410-438` `register_image_list` bắt `except Exception → "using unaligned frame"` — nhưng **không có ai gọi** (0 call site trong `src/` và `tests/`), nên hôm nay nó **không** phá ảnh nào cả; nó là bẫy cho caller tương lai ⇒ xoá. (2) Đường *sống* (`_estimate_shift:791` → `register_images`) dùng **thang star-first + ratio gate** (card 41) chứ không phải phase-first của card 48, nên chưa đo thấy collapse — nhưng **không có** lưới `registration/support.py` và không để lại provenance (`REGMETH/REGGATE/HISTORY`). Bài học vẫn đúng: **đừng tin một con đường là an toàn chỉ vì estimator của nó khác** — đo mới biết. → **AP-1**. **ĐÓNG 2026-11-16 (`c08164f`)**: `measure_translation_support` (cùng công thức + cùng `SupportGateParams` với arbitrate, chỉ veto không repair) gắn vào `_estimate_shift` cho **rung phase-correlation**; frame star-poor → `unmeasured` + ghi "UNVERIFIED" vào `fallback_reasons`; `reg_support`/`reg_state` vào report per-frame. A/B thật (Helix LP, 4 frame, `--reg-method dft`): gate off 4 frame peak/sky **1.18**, 0 đỉnh (NO STELLAR SIGNAL) ↔ gate on 1 frame peak/sky **13.76**, 64 đỉnh; star rung không đổi. Bẫy kỹ thuật đáng nhớ: điều kiện đầu `transform_matrix is None` là **sai** (rung PC vẫn trả ma trận thuần tịnh tiến `registration/pipeline.py:760`) ⇒ veto thành dead code mà unit test vẫn xanh vì fake trả `None`; key lại theo *rung* + fake mang shape thật |
| **S25** (2026-11-16, **ĐÃ SỬA 2026-11-17 — card 57**: fallback có tên N2V-GPU→N2V-CPU→NL-means, reason in `FINCHAIN` + guard chuỗi như RAM door; `finish_denoiser="onnx"` vẫn fail lớn khi bị ép) | `auto_finish` làm **cả chuỗi one-command chết** khi ONNX thiếu CUDA ExecutionProvider | `StackError: onnxruntime session fell back to CPU (CUDAExecutionProvider unavailable — reinstall onnxruntime-gpu matching CUDA 12.x)` bật ở bước cuối, *sau khi* đã xếp chồng xong ⇒ trên máy thiếu onnxruntime-gpu/CUDA_PATH, lệnh tự động mặc định không bao giờ ra file. Loud là đúng (doctrine #5) nhưng **sai chỗ**: denoise là bước thẩm mỹ, không phải tiền đề khoa học ⇒ cần fallback **có nhãn** (N2V trên CPU, hoặc NL-means) + `denoise: <method> (reason=…)` vào report. → **AP-17** |
| **S26** (2026-11-16, **MỞ → AP-7b**) | **Vay ngưỡng của một gate khác để quyết định việc của mình.** Card 52 định chọn `translation` khi corner smear ≤ `r_max_px=1.5` của *support gate* — nhưng 1,5 px đó là ngưỡng *chấp nhận một shift*, không phải ngưỡng *mất độ phân giải*. A/B thật: `translation` thua `star` 9,3 % FWHM và 19 % số sao **ở 0,80 px**, nên toàn bộ tiêu chí sai về mặt khái niệm, không sai về số học. Hệ quả: `SAFE_CORNER_PX=None` (từ chối chọn `translation`), và AP-4 phải chờ đường cong FWHM-vs-smear | `reports/research_20261106/52_research_card_rotation_and_model_choice.md` §3.5–3.6 |
| **S30** (2026-11-16, **ĐÃ SỬA**) | **Guard đặt *dưới* phép chia thì không phải guard.** `registration/phase.py::_coarse_peak` kiểm `spread <= 0` ngay **sau** dòng `response = (peak − mean) / spread`, nên cặp frame suy biến (hai frame **giống hệt**, frame **phẳng** — nắp kính, hay đưa nhầm dark vào lights) bắn `ZeroDivisionError: float division by zero` — crash **không kiểu, không lý do**, mọi cửa đều chỉ in được stack trace. Tình cờ thấy khi probe cửa agent bằng session tổng hợp *không nhiễu* (nhiễu là thứ che bug này: frame thật hiếm khi phẳng tuyệt đối). Sửa: kiểm `mean/spread` hữu hạn và `spread > 0` **trước** khi chia, raise `StackError` nói rõ "correlation surface degenerate". Đã rà hai chỗ cùng pattern `(value − mean) / spread` (dòng 993, 1120) — cả hai đều đã guard trước ⇒ chỉ `_coarse_peak` bị. Test: 3 case degenerate + 1 tripwire đối xứng chứng minh cặp thật vẫn phải chạy được | `tests/test_registration_phase.py::test_coarse_peak_rejects_degenerate_pairs_with_a_typed_error` |
| **S34** (2026-11-17) | **Một monkeypatch của tên trong MỘT module không phải là phép đo của chương trình — và một bản đồ đo được từ instrument hở binding là bản đồ sai.** Probe đo read-map (card 55) bọc mỗi `fits_stack._read_tile`; `quality/auto_exclusion` import `read_tile` **trực tiếp** từ `fits_io` — cùng một function object nhưng là **binding khác** ⇒ gate E25 đọc cả frame (1,00 frame-equivalent) mà bản đồ không thấy: công bố "3,01 eq/frame", sự thật **4,01**. Hệ quả thật: C1b suýt fold sai chỗ (định fold guard vào `read_green` theo bản đồ thiếu — mà `read_green` chạy SAU gate/normalize, fold vào đó thì frame rác lọt `M*` và thành reference normalize). Fix: probe bọc **mọi binding** theo identity (mỗi wrapper gọi thẳng object gốc ⇒ không double-count) — `wrap_all_bindings`; và quy tắc chung: instrument dựa trên monkeypatch phải bao phủ **tất cả** binding của đối tượng đo (module-level `from x import y` là một binding riêng); kiểm chứng coverage trước khi tin con số. Cùng họ với S29 (artefact phải chứng minh input) và §7.5 card 55 (đơn vị sai). | `reports/research_20261117/56_research_card_c1b_guard_rides_gate_pass.md` §1 · `scripts/probe_frame_read_multiplicity_20261117.py` (`wrap_all_bindings`) |
| **S33** (2026-11-17) | **Đọc ÍT pixel hơn không có nghĩa là đọc RẺ hơn — và một tối ưu I/O phải được đo bằng wall *xen kẽ*, không bằng byte.** C1 (card 55 §7) giảm pixel I/O của guard khung đen từ **1,00 → 0,25 frame-equivalent** (bỏ lượt đếm finite vì BITPIX>0 **chứng minh được** là không chứa NaN; thay duyệt toàn frame bằng `read_tile_strided`), parity ảnh cực mạnh (**max \|Δ\| = 0,0 trên 24.883.200 sample**), guard vẫn bắt frame đen end-to-end — **vậy mà chậm hơn**: 4 cặp xen kẽ ⇒ **+2,5 % (106 ms/frame)**, nằm trong dải chạy 31,8–37,2 s. Vi mô trên cùng file giải thích: sequential 8,29 Mpx = **24,5 ms**; strided ¼ pixel = **33,7 ms = 1,38× chậm hơn**; chỉ ở 1/9 mới hoà (18,9 ms). strided đổi *một lượt duyệt tuần tự* lấy *nhiều seek*, và page cache đã biến "đọc ít" thành "chẳng tiết kiệm gì". Ba bài học lồng nhau: (1) **chỉ tiêu I/O phải qui về frame-equivalents + wall đo xen kẽ**, số "6,0× bytes" của tôi trước đó là đơn vị *lần gọi/byte-đĩa* (uint16) chứ không phải lượt duyệt, và tự nó đã là một over-claim; (2) muốn tiết kiệm thật thì **gộp statistic vào lượt đọc tuần tự vốn phải chạy** (C1b: `read_green` của registration), không re-sampling; (3) **revert là kết quả tốt** — giữ lại thay đổi trung-tới-tồi hơn vì nó "giảm bytes" là tự lừa dối kiểu doctrine #8 cấm. Kèm đó tôi phát hiện **phạm chính luật #2 mình vừa viết trong card 55** (lặp theo blok → lần đầu báo "+8,5 % chậm" là artifact cache lạnh): luật sinh ra để áp cho chính người viết. | `reports/research_20261117/55_research_card_read_map_chronos_ap21.md` §7 · `tests/test_frame_rejection_parity.py` |
| **S32** (2026-11-17) | **Mở file để ghi là cắt ngắn nó ngay lúc mở — nếu lần ghi sau đó nổ, file mất trắng.** Khi nạp câu mới vào AP-21 của Roadmap, tôi dùng `io.open(path,'w')` rồi `.write(text)`: text chứa escape sai `\ud83d\udcc8` (surrogate pair lẻ, **không encode được**) ⇒ `UnicodeEncodeError` nổ **sau khi file đã bị truncate** ⇒ **Roadmap — trang kế hoạch duy nhất — còn 0 byte**. Hồi được từ commit `47d5862` (`git checkout --`) vì tôi vừa commit trước đó; nếu chậm một commit là mất cả một ngày quy trình. Ba quy tắc rút ra, áp dụng luôn từ lần sửa vault sau: (1) **sửa file đã tracked bằng công cụ edit có kiểm tra khớp văn bản, không bằng script mở `'w'`**; (2) nếu buộc phải ghi bằng script thì **ghi file tạm rồi `os.replace`** (atomic — cùng chữ mà `AtomicMemmap`/`os.replace` trong S R2 đã dùng cho engine); (3) **encode thử trước khi ghi**: `text.encode('utf-8')` rồi mới mở file. Kèm hai lỗi cùng họ trong cùng lượt: **ký tự pipe chưa escape** trong cụm `max ‖Δ‖ = 0` làm dòng 6 cột thành 8, và một script trước đó replace **prefix** của dòng kế cận làm **nối đứt nội dung AP-24** vào dòng của tôi. | bản mục này · `reports/research_20261117/55_…` §1 (bảng discipline đo đạc) |
| **S31** (2026-11-16, **ĐÃ SỬA**) | **Audit phải phân biệt "đã quyết" với "đã áp dụng" — nếu không, chính nhật ký quyết định là nơi nói dối.** Khi nối cửa agent vào `pilot.run`, sidecar in ra `finish = noise2astro` cạnh một master **chưa từng qua bước denoise nào** (`stack_fits` không có tham số denoise), và `engine = auto` trong khi route fused được dispatch ở `cli.py:1563-1664` chứ **không** phải trong `stack_fits` ⇒ `pilot.run` hiện chỉ chạy tiled. Cùng họ với việc `summary()` in `gate=tiled` trong khi đo thật thì `REG_GATE=on\|off\|warn` cho master **giống hệt từng bit** (gate star-support chỉ trọng tài estimate *translation*). Hệ quả thật, không phải chuyện hình thức: người đọc audit sẽ tin rằng ảnh đã được denoise/tô màu/fused. Fix: `plan.EXECUTED_LABELS` (danh sách nhãn mà giá trị thực sự đi vào kwargs của engine) + `applied` trong sidecar + `[NOT APPLIED ...]` trong `format_audit` + `RunResult.not_applied` + `gate=NOT_APPLIED(PHASE)`. Test **suy ra** danh sách đó bằng cách nhiễu từng trường một và xem kwargs nào nhúc nhích, nên mở rộng executor mà quên cập nhật tuyên bố là suite đỏ | card 51 §M3a · `tests/test_pilot_plan.py::test_executed_labels_are_derived_from_the_executor_not_from_prose` |
| **S29** (2026-11-16) | **Chính harness benchmark mang bệnh “master cũ” mà card 47 đã cảnh báo.** `bench_vs_siril_20261116.py --reuse-siril` trả `work/seq/stacked.fit` **nếu nó tồn tại**, mà `work` mặc định là một thư mục temp **cố định** (`%TEMP%/bench50`) dùng chung cho mọi field ⇒ chạy 4 field liên tiếp thì 3 field sau **so với master Siril của Helix LP**. May mà phía ta vô sự (`run_astrostack` gọi `rmtree(in_dir)` trước khi copy), nên chỉ cột Siril sai — nhưng sai theo kiểu *trông rất hợp lý* (số Siril lặp y hệt giữa các field, chính là dấu hiệu tôi gặp khi đọc bảng: `snr 1.3957` và `delta_e 0.3350` đứng nguyên qua 3 field). Đã sửa tận gốc: (1) manifest danh tính `seq/frames.identity.json` = sha256(name\|size\|mtime) và reuse **từ chối** nếu lệch hoặc thiếu manifest (không âm thầm bỏ qua); (2) thư mục mặc định theo từng field `bench50/<name>`; (3) `--reuse-siril` mà chưa có master thì báo rõ cách tạo. Bài học chung: **mọi cache artifact phải tự chứng minh nó thuộc về input hiện tại** — cùng họ với lỗi `support:null` trong cache registration (card 48b) và `status.jsonl` sau `--resume` (S25) | `scripts/bench_vs_siril_20261116.py` (hàm `run_siril`, `_frame_identity`) + card 53 §11 |
| **S28** (2026-11-16, **ĐÃ CHỮA — AP-23**, xem card 53 §7–§9) | **Bước sửa cosmetic ăn mất sao, và kế hoạch tự TĂNG nó khi SNR giảm — ngược chiều.** Kết luận AP-19 ("ta ít sao hơn Siril 19–25 %") đích là hậu quả của `warm_fraction=0.3` mà `recommend_config` tự chọn: đo trên 4 frame Helix, cùng mọi thứ khác, `warm 0.0 → 0.3` làm **fwhm 3,436→3,939 (+14,6 %), n_stars 163→81 (−50 %), peak/sky 10,33→6,35 (−39 %)**; CLI default là **0.0** nên warm=0 tái hiện đúng số card 52 (3,436/163 vs 3,427/162). Mechanism (`cosmetic.py:520-556`): gate **hot** đòi `centre > same_max` — nhân sao CHÍNH LÀ pixel vượt hàng xóm cùng màu sáng nhất ⇒ 74/75 pixel bị sửa nằm trong footprint sao; gate **warm** dùng `same_median + f·σ·scale = median + 2,4·scale` ⇒ đó là **ngưỡng đuôi nhiễu** chứ không phải ngưỡng nhiệt: **1,78 %** khung hình bị thay về median (f=0,3), **9,85 %** (f=0,15), và vì thiếu guard "cả lũ hàng xóm phải ở mức nền" nên cánh PSF bị cạo ~8,6–15 % diện tích footprint. Docstring hứa "stars fail the isolation test" — đúng cho hot, **sai cho warm**. Sửa theo card 53 §4 (guard hàng xóm + sàn ý nghĩa tuyệt đối + **mặc định 0 khi có dark**, vì dark mới là thứ phải làm việc đó) | `reports/research_20261106/53_research_card_cosmetic_warm_overreach.md` |
| **S27** (2026-11-16, **ĐÃ SỬA 2026-11-18 — card 61 §6**: root cause = cosmetic chạy trên cửa sổ nguồn biên bị cắt hàng xóm; fix = `_COSMETIC_HALO=2`; tripwire đảo thành `max \|Δ\| = 0`, 0 px ở cả 4 config; golden C1b giữ nguyên; A/B 8 frame thật chỉ đổi 2/24,9tr px, max 1,8 ADU) | **Engine tiled KHÔNG bất biến theo cách chia tile.** Cùng plan, cùng frame, chỉ đổi `tile_rows` 96→16 (1 tile → 6 tile): **1503 pixel khác nhau, median \|Δ\| = 0,000 ADU nhưng max \|\Δ\| = 547,9 ADU**; tắt `virtual_dither` bớt 43 % (1503→855), tắt `auto_exclude` không bớt gì (1503), `combine=mean` **tệ hơn** (2386 pixel, max 817,6) ⇒ median chỉ che bớt hiệu chứ không gây ra hiệu. **Gate "median \|\Δ\| = 0" một mình là gate yếu**: AP-21 biến tile size thành núm RAM theo thiết kế, nên nếu chỉ nhìn median thì Chronos sẽ "không hồi quy" trong khi nhân sao dịch hàng trăm ADU. Đã ghim bằng test ngược chiều `test_tile_geometry_changes_pixels_tripwire_for_S27` (nó sẽ FAIL khi ai đó làm engine tile-invariant — lúc đó đảo thành max \|\Δ\| = 0 và đóng S27) | `tests/test_pilot_run.py` · card 51 §5.3 |

## Nợ tài liệu

- Số đo hiệu năng trong docs/11 từ 2026-11-04; code đã đổi.
- `docs/08_PROGRESS.md` có dòng bị trộn format (bảng vỡ) — đừng tin tuyệt đối.
- Nhiều report một-lần trong `reports/` chưa được archive.

## Liên kết

- [[Kiến trúc tổng thể]] · [[gpu]] · [[sentinel]] · [[Bài học điều tra]] · [[Silent bugs và fallback]]
- Handoff phương pháp sửa: `reports/HANDOFF_FIX_METHOD_20261111.md`
- Playbook theo vùng: `reports/HANDOFF_PER_AREA_PLAYBOOK_20261111.md`
- S3 fused pass (design): `reports/research_20261111/02_research_card_s3_fused_gpu.md`

> [!question]- Tự kiểm tra
> 1. R1 là gì và vì sao nó quan trọng với VRAM?
> 2. Hạng mục nào đang WIP và không được coi là xong?
> 3. Vì sao 3 engine là nợ kiến trúc chứ không phải "linh hoạt"?


### S35 — Metric đo trên **mẫu tự chọn** không dùng để so hai ảnh (18-11, card 61 §11)

`beauty_metrics.measure_master` tự chọn lại tập sao cho từng ảnh rồi lấy **median** FWHM. Vì vậy một phép denoise
*chỉ cần làm đổi tập sao được chọn* là đổi luôn con số FWHM. Đo được: cùng một master, cùng một hàm, cùng một crop —
`measure_master` báo **3,228 → 3,571 (+11 %, kết luận "phá PSF")** trong khi **ghim 129 vị trí sao của ảnh vào** thì
báo **3,228 → 3,147 (0,975)**. Moment 17×17 ghim vị trí trên 597 sao: 1,000/1,001/0,992 ⇒ PSF **không** bị chạm.

Đây là instance thứ ba của cùng một họ trong chiến dịch AP-25, sau (1) `phot` ghép hai danh sách sao **theo index**
(star 0,552 giả vs 0,999 thật) và (2) A/B hai master **khác canvas** (card 52: "gradient +315 %" là hiệu ứng vùng).
Quy tắc: **mọi metric phụ thuộc mẫu (sao, pixel, tile) phải được ghim bằng catalog/vị trí/mask của ảnh VÀO trước khi so.**
Nếu không ghim được thì metric đó không phải metric so sánh, chỉ là mô tả.
Hệ quả code: `eval_frontier.metrics` nay trả `star` (ghép vị trí), `fwhm_in/out/ratio` (ghim vị trí), `n_star_out`;
các số cũ của bất kỳ phương pháp nào *làm đổi tập phát hiện* phải coi là chưa hiệu lực.

### S36 — `test_perf_60x60_under_budget` vượt budget 2 s (3,9–4,3 s) — ĐÃ ĐÓNG (nhiễu môi trường)

Đã xác nhận lại trên máy rảnh: `py -3.13 -m pytest tests/test_triangle_matcher.py -k test_perf_60x60_under_budget` đạt **1,26 s** (< 2,0 s budget), không phải hồi quy code.

**AP-19 (`n_stars` vs Siril — đã chốt quy ước):** Giữ bộ đếm local-maxima hiện tại của AstroStack (`beauty_metrics.n_stars`) làm số đo chuẩn khi báo cáo, kèm chú thích định nghĩa / mốc đối chiếu khi so sánh chéo với detector của Siril.

Đo 18-11 trên máy này: 4,27 s và 3,88 s cho cùng một test (budget 2 s, card 43 §4.6). **Không do thay đổi của card 61**:
`git diff --name-only HEAD -- src/astrostack/registration/` rỗng trong toàn bộ phiên tích hợp (chỉ `cli.py`,
`integration/services.py`, `qc/beauty_metrics.py`, `ai/agent.py`, `ai/local_bayes*.py`, tests).

Hai khả năng cần owner quyết: (a) budget đã lỗi thời so với số tam giác hiện tại / cấu hình máy; (b) có regression thật
trong hypothesis scan. Cách phân biệt rẻ: chạy test trên máy rảnh + so `len(sol.matches)` và số hypothesis với giá trị
lịch sử; nếu matches không đổi thì gần như chắc chắn là (a).

Trạng thái: **WATCH — không chặn**. Suite hiện **1942 passed / 1 failed** đúng bằng test này.

### S37 — Self-check trên artifact SAU denoise dùng mẫu sao AUTO ⇒ FWHM/n_stars báo sai (18-11, WATCH)

Khi card 61 denoise chạy trong chuỗi (stamp `BAYESY`), self-check cuối đo artifact bằng `measure_master` **auto**
(`stars=auto`). Đo thật trên master M45 16 frame: **auto** cho fwhm 3,178 → 3,942 (1,24×, trông như "phá PSF"), trong khi
**ghim 215 vị trí** cho 3,178 → **3,117** (0,98×) và `n_stars` 123 → 123. Đây đúng bẫy **S35** nhưng ở tầng *báo cáo sản phẩm*.

Đã giảm nhẹ: service stamp thêm **`BAYESF`** = tỉ lệ FWHM **ghim vị trí** trên cửa sổ tâm ≤1024² (0,979 trên master thật),
`BAYESN` = noise ratio, để audit tự đủ và không phụ thuộc mẫu tự chọn.

Việc còn lại (owner `qc/self_check.py`, peer đang giữ file): khi `BAYESY` có mặt, self-check nên (a) đo **ghim vị trí của
master trước denoise**, hoặc (b) chỉ báo các trục không phụ thuộc mẫu (noise, dE, gradient) và in `BAYESF` cho PSF.
Trạng thái: **WATCH — không chặn** (người dùng nhận số PSF đúng từ `BAYESF`).


### S38 — Đo một đường thiết bị trên harness chọn sai backend là đo noise (19-11, card 83)

Card 76 công bố "device cosmetic **−20%** engine wall" — nhưng harness gọi `stack_fits` **không truyền `device=`**, mà API default là **`device="cpu"`** ⇒ cả hai nhánh A/B đều chạy host recipe, route thiết bị không hề bật, con số là **noise tải máy** (±10 %: cùng code path đo 152→174 s). Tái hiện ngay tại card 83: A/B `ASTROSTACK_COSMETIC_DEVICE` trên backend CPU cũng cho "delta −9,9 s" — vô nghĩa. Đo lại đúng đường (`device="cuda"`, 2×2 xen kẽ, 50 frame Helix LP): hiệu ứng THẬT là **−38 %** (144,5→89,4 s, **0 px**) — to hơn cả claim cũ và cover cả route registration mới. Ba quy tắc: **(1)** claim về route thiết bị phải kèm bằng chứng route **đã chạy** — banner `no CUDA context will be created` đã xuất hiện trong log và bị bỏ qua; **(2)** wall delta giữa hai nhánh cùng code path là calibration noise — luôn xen kẽ và đòi hiệu ứng lớn hơn spread; **(3)** `stack_fits` default `device="cpu"` trong khi product = `--device auto` (ADR 32) — **mọi con số wall trong ledger phải ghi rõ device**. Cùng họ S29 (artefact tự chứng minh input) và S34 (instrument phải trúng binding thật).


### S39 — py-spy raw = thread-time theo mẫu/giây — phải hiệu chuẩn TRƯỚC khi quy ra giây (20-11, card 85/86)

Card 85 công bố "fused CLI 5,58 → 3,16 s" từ mẫu py-spy × 20 ms — **sai hệ số 2**: py-spy mặc định 100 mẫu/giây (hiệu chuẩn: vòng lặp bận 5,0 s đơn luồng cho đúng 500 mẫu), tức 1 mẫu = 10 ms, và profile đa luồng quy ra **thread-seconds** chứ không phải wall (23.772 mẫu / 89,7 s wall = 2,65 luồng trung bình). Hệ số đúng: profile khởi động 2,79 → 1,58 thread-s (**tỷ lệ −43 % giữ nguyên**), wall thật của cùng lệnh sau fix = 3,44 s kể cả spawn. Quy tắc: (1) **hiệu chuẩn tỷ lệ mẫu/giây bằng một run đã biết thời lượng** trước khi đổi mẫu ra giây; (2) phân biệt thread-seconds vs wall khi phase có nhiều luồng; (3) con số tuyệt đối trong card phải kèm cách quy đổi. Cùng họ với S38 (đo đúng đường) — đây là "đúng đường nhưng sai thước".


## S40 — "GPU drift" chỉ là hai implementation không đồng thuận (2026-11-23)

Module `test_sigma_clip_global_parity.py` đeo một waiver `xfail` dài hạn:
"non-deterministic GPU floating-point accumulation drift … re-enable when
stable". Một test trong đó vẫn fail-đúng-kỳ-vọng cho tới card 128. Nguyên
nhân KHÔNG phải phần cứng: buffered combiner có **mirror host tự viết**
(accumulator tuần tự per-frame) trong khi đường streaming/device dùng
`add_moment_batch` (cộng theo nhóm batch) — cùng một thuật toán, hai cách
cộng f64, lệch tận bit cuối và **đổi theo cách chia batch** ⇒ trông như
"drift không xác định". Card 128 gộp về MỘT implementation (buffered uỷ
quyền `add_moment_frame`/`finish_moments` của backend) → 13/13 pass 3 lần
liên tiếp, gỡ waiver. Quy tắc: (1) khi một parity test đổ lỗi cho
"hardware/numerical drift", kiểm tra **hai implementation** trước (dấu
hỏi doctrine #7) — đặc biệt khi mỗi route có bản copy của cùng reduction;
(2) waiver "re-enable when stable" phải được test lại sau **mọi** thay đổi
cấu trúc của các route nó cover — nó có thể đã được fix từ lâu mà không ai
để ý; (3) một phép cộng bị đổi cách nhóm (per-frame tuần tự vs sum theo
batch) là một hợp đồng cần ghi rõ, không phải chi tiết ẩn.
## S41 — Anchor parity phải ghim cả CỬA + service flags (2026-11-23)

A/B card 139 báo **24,9 M px sai / max 36 ADU** giữa master mới và anchor
`card135.fits` — cùng code (bisect về `c059bbb` vẫn ra giá trị "mới"), cùng
frames (md5 20/20), cùng routes (telemetry warp=rawmodule/buffered/cuda
giống nhau qua 30 run).  Noise sd 19,5 vs 23,1; FWHM 4,26 vs 3,48; n_stars
650 vs 279 — trông như hai bộ dữ liệu khác nhau, và tôi đã nghi engine hỏng.
Sai: header anchor có **`SERVICES: local_bayes`** (BAYESD/BAYESF) — master cũ
đã bị **denoise**.  Hai run đến từ **hai cửa**: `astrostack process` (F52:
cửa 0-knob luôn truyền `--local-bayes`) vs `astrostack-adv stack` không flag
(mặc định TẮT, `cli_advanced.py:494`).  Chạy đúng cửa anchor: **0,000000 ADU /
0 px**, sd 19,511 cả hai.

Bài học: anchor parity phải ghim **cửa + service flags** như ghim code và
input — "cùng code, cùng frames, cùng routes" vẫn có thể không so được vì bộ
service mặc định của cửa là một phần của input.  Chẩn đoán nhanh cho lần sau:
đọc `SERVICES`/BAYES cards trong header **TRƯỚC**, rồi đo noise/FWHM (master
đã denoise có noise trời thấp ~3× và PSF rộng hơn ~22 %), rồi mới nghi engine.
Cùng họ với card 50 (không so hai plane khác sampling) và S29 (không chấm
điểm trên con số đối thủ đã cache).

