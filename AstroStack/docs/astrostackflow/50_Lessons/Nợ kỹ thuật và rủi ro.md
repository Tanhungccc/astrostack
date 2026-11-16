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
| Alcyone seed 11 | battery **FAIL G1/G2/G3/G6** (flux 1.045, completeness 1.0; FPR 0.0042, null σ 14.1, whiteness ρ1 0.597, FWHM 1.33) → chưa đạt gate |
| ~~Fused thiếu normalize frame~~ | **ĐÃ ĐÓNG (F31, 2026-11-12):** fused có IKSS normalize cùng hệ số tiled; đo 50 frame — fused-mean ≡ tiled-mean median/p99 **0,000** (trước: 2,882); sigma p99 2,95 = khác biệt estimator (F32) |
| Gate flux Eagle | aperture r=7 báo 0.756 nhưng model flux 0.807 và PSF giãn 1.7×; sharp25 không cải thiện → xem [[Đo flux sao]] |
| **PCC estimator chưa A/B trong production** (N-47a, 2026-11-16) | Card 47 đo: trên M45 (60 sao sáng) đổi từ PSF-σ-chung → per-channel σ hoặc aperture r=6 giảm scatter B/G ~2.9× và đổi K 10–25%, nhưng **engine nào được mặc định vẫn là quyết định cũ**. Path v2 (`calib/psf_photometry.py`) chỉ flag `near_edge` — **chưa loại sao bão hoà/crowding** dù `photometry.py` đã có `saturation_adu`/`crowd_sep_px`. Gate mở: scatter giảm ≥1.5× và \|ΔK\| ≤5%; chưa parity thì không merge (doctrine #7) |
| **White reference là hệ số ẩn** (N-47b, 2026-11-16) | `teff:6500` ↔ `sed:wb_avg_spiral` làm K_R của Helix chạy ~18% (0.920 → 0.776) trong khi K_B ổn định ~0.93. Chưa đưa spread vào `sigma_gains`/provenance/UI ⇒ người dùng không biết độ bất định hệ thống này |
| **Master stale trên đĩa** (thủ tục, 2026-11-16) | `NGC7293_master{,_v2,_v3}.fits` (kể cả bản ở `D:/astro_masters`, `%TEMP%/siril_h2h`) **không còn sao** (peak/sky 1.14–1.75, retention 0.046, PCC `n_good=14/2335`). Engine giờ từ chối (`star_integrity`, commit `937b7ce`) nhưng file vẫn nằm trong inventory/bench script cũ ⇒ dễ bị lấy lại làm benchmark. Benchmark đúng: `ngc7293_825_star_2key.fits` (peak/sky 13.55, `n_good=763`) |
| **Profile/whiteref short-name chưa có chỗ cài** (N-47e, 2026-11-16) | `synphot.PROFILES_DIR` mặc định `data/calib/sensor_profiles` **không tồn tại trong repo** ⇒ `sed:<short-name>` và sensor profile người dùng cài fail loud (bench phải dẫn đường dẫn đầy đủ). Bundled `calib/profiles/generic_osc_uvir.json` thì chạy được. Thêm: `load_sensor_profile()` trả key `RED/GREEN/BLUE` (không phải `R/G/B` — đã gây `KeyError: 'R'`) và docstring nói "sensor × filter" |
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
| **S25** (2026-11-16, **MỞ**) | `auto_finish` làm **cả chuỗi one-command chết** khi ONNX thiếu CUDA ExecutionProvider | `StackError: onnxruntime session fell back to CPU (CUDAExecutionProvider unavailable — reinstall onnxruntime-gpu matching CUDA 12.x)` bật ở bước cuối, *sau khi* đã xếp chồng xong ⇒ trên máy thiếu onnxruntime-gpu/CUDA_PATH, lệnh tự động mặc định không bao giờ ra file. Loud là đúng (doctrine #5) nhưng **sai chỗ**: denoise là bước thẩm mỹ, không phải tiền đề khoa học ⇒ cần fallback **có nhãn** (N2V trên CPU, hoặc NL-means) + `denoise: <method> (reason=…)` vào report. → **AP-17** |
| **S26** (2026-11-16, **MỞ → AP-7b**) | **Vay ngưỡng của một gate khác để quyết định việc của mình.** Card 52 định chọn `translation` khi corner smear ≤ `r_max_px=1.5` của *support gate* — nhưng 1,5 px đó là ngưỡng *chấp nhận một shift*, không phải ngưỡng *mất độ phân giải*. A/B thật: `translation` thua `star` 9,3 % FWHM và 19 % số sao **ở 0,80 px**, nên toàn bộ tiêu chí sai về mặt khái niệm, không sai về số học. Hệ quả: `SAFE_CORNER_PX=None` (từ chối chọn `translation`), và AP-4 phải chờ đường cong FWHM-vs-smear | `reports/research_20261106/52_research_card_rotation_and_model_choice.md` §3.5–3.6 |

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
