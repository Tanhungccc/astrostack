# BÁO CÁO ĐIỀU TRA BUG QUY MÔ LỚN — AstroStack

**Ngày:** 2026-11-02 · **Phạm vi:** toàn bộ `src/astrostack` — 86 file, 25.5k dòng
**Phương pháp:** 8 agent audit song song (mỗi phân hệ đọc line-by-line, finding phải có bằng chứng trích code + trigger; các claim số học được verify bằng `python -I` probe) + full test suite + kiểm chứng tay các finding P0/P1.
**Test suite:** 333 passed, 1 skipped — **mọi bug dưới đây đều lọt lưới CI** (test pin nhầm hành vi sai, hoặc tránh đúng cấu hình gây lỗi).

**Mức độ:** P0 = crash/hư dữ liệu · P1 = kết quả sai im lặng · P2 = sai ở edge case/leak/race · P3 = robustness có thể cắn.

**Tổng cộng: ~104 finding (4 P0, 18 P1, 30 P2, 52 P3)** — sau khi gộp 2 cặp trùng (scipy-affine fallback, postprocess enum).

---

## 1. TÓM TẮT ĐIỀU HÀNHH — 10 finding nguy hiểm nhất

| # | Mức | Vị trí | Vấn đề |
|---|-----|--------|--------|
| 1 | P1 | `registration/star_alignment.py:382-387` | **RANSAC group_slices lệch nhịp với mảng điểm** — mỗi match chiếm 18 điểm (6 permutation × 3 pair) nhưng slice chỉ tiến 3 → RANSAC chỉ sample được permutation của match 0 (+đầu match 1). Hypothesis đúng **không thể đạt được**. Đây là gốc rễ "registration confidently wrong 59px" của dataset Seestar. |
| 2 | P1 | `registration/star_alignment.py:448` | **confidence đếm điểm nhân-dội, không phải match** — solution sai (field random) vẫn có conf 0.069 > gate 0.05; solution đúng cần ≥30% top-20 match đúng mới qua. Giải thích trọn vẹn "bogus 59px drift, tự tin báo". |
| 3 | P1 | `cfa.py:243-244` + `fits_stack.py:398-409` | **Translation registration under-correct đúng 2×** — đo trên green superpixel (H/2) nhưng áp vào tọa độ full-res mà không ×2. Đây là path mặc định `--registration-model translation`. Mỗi frame bị resample với NỬA lượng shift cần → sao kéo chữ nh doble, stack mềm. |
| 4 | P0 | `postprocess.py:343` | **`layout.name != "channels-last"` luôn True** (str-Enum: `.name` = "CHANNELS_LAST") → preview Background/CLAHE chết 100%. GUI còn khuếch đại: `_post_cfg` set trước khi render, không bao giờ clear → **1 click Preview Post-process làm đóng băng preview vĩnh viễn** đến khi restart. |
| 5 | P0 | `finish_guided.py:182-185` | **À-trous kernel subsample chính nó → tổng 0.25 thay vì 1** — "residual" d1 = 75% cường độ ảnh + noise. Auto-finish Gaia-solved path (pipeline.py:1672) viết kết quả vào `<stem>_finish.fits`: sky 100 ADU → 89.3 (tối đi giả −2.5σ), KHÔNG denoise; sky 10 ADU → 3.06 (mất 70%). |
| 6 | P0 | `stacking/pipeline.py:412-432` | **stack_arrays crash với RGB 4D ở SIGMA_CLIP (default) / WEIGHTED** — GUI in-memory color stack với cấu hình mặc định crash (`ValueError: Expected 3D array, got 4D`). MEDIAN thì có nhánh 4D, hai nhánh kia không. |
| 7 | P1 | `stacking/drizzle.py:551-554` | **Drizzle bỏ pixel chứa cạnh trái/trên của drop** — `ceil(left−1e-9)` loại pixel có overlap dương → mất 22–44% footprint mỗi drop; dither cụm gần nguyên pixel → **75% output NaN (streaming) / 0.0 đen (in-memory)**. Test flux dùng dx=0 nên không bắt được. |
| 8 | P1 | `cli_advanced.py:480` | **`astrostack-adv spcc` ghi file output GIỐNG HỆT input, stamp "SPCC: APPLIED"** — `hasattr(res, "calibrated_rgb")` luôn False (field thật là `rgb`) → dùng ảnh gốc. Kèm `_save_fits` xây header mới, mất WCS/provenance. |
| 9 | P1 | `photometric_calib.py:269-295` | **Hex 7-cell chunk KHÔNG phủ kín đĩa bán kính R** — 6 lens gap r≈0.879R–1R giữa các cell (~3.7% diện tích) thiếu sao; và kết quả thiếu này được **cache dưới tên full-radius** → lookup offline mãi mãi tin là đủ. (AGENTS.md fix cho Gaia-500 thực ra chỉ phủ ~96%.) |
| 10 | P1 | `stacking/pipeline.py:253-261` | **WEIGHTED_SIGMA_CLIP bỏ qua sigma rejection hoàn toàn** — mask `accepted` là finiteness của ảnh ĐÃ STACK broadcast qua mọi frame (giống nhau cho từng frame) → pixel bị reject vẫn được cộng đủ trọng lượng. Verified: cosmic ray 100000 ADU — SIGMA_CLIP cho 102.4, WEIGHTED_SIGMA_CLIP cho **20081.7**. |

**Chủ đề xuyên suốt:** (a) registration hỏng 3 lớp độc lập (nhóm C) — khớp hoàn toàn hiện tượng thực địa round 31; (b) tính năng chết được ship như đang chạy (SPCC CLI, preview background, WINSORIZED/LINEAR_FIT, kernels point/turbo, RBF model, auto-finish mono, 5 nút GUI); (c) drizzle sai hình học nền; (d) rejection/accumulation sai ở nhánh không được test.

---

## 2. CHI TIẾT THEO PHÂN HỆ

### A. Stacking core — `fits_stack.py`, `stacking/*`, `algorithms/statistics.py`

- **[P0] `stacking/pipeline.py:412-432` — stack_arrays crash RGB 4D với SIGMA_CLIP/WEIGHTED/WEIGHTED_SIGMA_CLIP.** `sigma_reject`/`WeightedStacker.stack` raise `Expected 3D array, got 4D`; MEDIAN là nhánh duy nhất xử lý 4D. Trigger: `integration/pipeline.py:429 stack_image_arrays` (default SIGMA_CLIP) với frame 3 kênh. Fix: split per-channel như nhánh MEDIAN.
- **[P0] `stacking/pipeline.py:271-272` — WINSORIZED và LINEAR_FIT là ngõ cụt.** `stack_files` → `StackError: Unknown stacking method`; `stack_arrays` → trả `stacked_image=None` im lặng. Nhánh elif ở 290-310 là dead code CHỨ thêm 3 bug nữa: `winsorized_sigma_stack`/`linear_fit_rejection_stack` không được import (NameError), `n_frames` không tồn tại trong `stack_files` (NameError), và stack `frames` thay vì `filtered_frames` + slice `frames[:, c]` sai axis.
- **[P1] `stacking/pipeline.py:253-261` — WEIGHTED_SIGMA_CLIP bỏ qua rejection** (xem #10 trên). Fix: `sigma_reject` phải trả per-frame mask (N,H,W), hoặc tự tính `|centred − stacked| ≤ k·spread`.
- **[P1] `stacking/sigma_rejection.py:103,112` — MAD double-convert, threshold phình 1.4826×.** `compute_mad` đã trả MAD×1.4826 (docstring `statistics.py:43`), lại `sigma = mad/0.6745` → ×2.198 so với raw MAD; `--sigma 3` thực chất 4.45σ → under-rejection. Vectorized path (default) tự tính MAD đúng → hai path cùng class cho kết quả khác nhau. Verified: `[0,1,2,3,10]`, threshold 4 — loop path không reject gì, vectorized reject.
- **[P2] `stacking/pipeline.py:393-394` — stack_arrays MEAN dùng `np.mean` thay `nanmean`** → 1 NaN sample (mask transient) biến cả pixel thành NaN, mâu thuẫn với contract mask-trước-kết-hợp của `stack_files`.
- **[P2] `backends.py:164-166, :93` — pixel có 2/5 sample valid (sao bão hòa 3 frame, `--reject-saturated`) ra NaN** dù combine="mean" cùng input cho mean của 2 survivor.
- **[P2] `stacking/sigma_rejection.py:185-198` — vectorized path: 1 frame có khối NaN tắt hoàn toàn rejection tại pixel đó** (median NaN → mask all-False), trong khi loop path xử lý NaN đúng.
- **[P3] `backends.py:159-163` — sigma-clip ddof=0 + mean-centering: 3σ clip MATH không thể reject khi n≤10** (deviation max = √(n−1)·σ). Người dùng 5-8 frame nhận plain mean với header SIGLOW/SIGHIGH gạt. *Liên hệ conflict-list #2 của user.* Fix: median-centered first pass như CUDA path.
- **[P3] `stacking/pipeline.py:255-290` + `fits_stack.py:1194-1197` — CUDA sigma-clip chạy thuật toán khác (single-pass per-batch), bỏ qua `sigma_iterations`, header vẫn ghi SIGITER.**
- **[P3] `fits_stack.py:944-945` — `--dark-bias-subtracted` không có bias master → pedestal (~hàng trăm ADU) ở nguyên trong stack, không warning.**
- **[P3] `stacking/pipeline.py:131-165` — frame fail-load + caller truyền `quality_scores`/`shifts` → boolean mask lệch độ dài → IndexError.**
- **[P3] `fits_stack.py:1183-1193` — stack 1 frame không có EXPTIME giữ `TOTALEXP` cũ (stale).**

### B. CFA / IO / GPU

- **[P1] `cfa.py:243-244` + consumers `fits_stack.py:247-257, :398-409, :626-636, :1501-1514, :199` — translation 2×-under-correct** (xem #3 trên). Similarity path chứng minh convention đúng: nó ×2 ở `cfa.py:371-372`. Fix ở consumer: `dx_sensor = 2*dx` trong `_estimate_registrations` (kể cả GPU batch branch), giữ contract array-units của `estimate_translation` (test pin nó).
- **[P2] `cfa.py:307-314` — ECC seed = `translation.dx / 2.0` nhưng dx đã là superpixel units** → seed nửa quãng đường; offset 12 sensor px → ECC "Iterations do not converge" → StackError dù phase đã giải xong.
- **[P2] `backends.py:457, :649-650` — CUDA remap thay NaN bằng 0 trước `map_coordinates`** → pixel cạnh invalid-source thành blend 0 được average vào stack như data thật (CPU cho NaN → excluded). Smudge tối chỉ có trên CUDA. Fix: remap validity-weight như nhánh reject_saturated CPU (`fits_stack.py:412-437`).
- **[P2] `gpu/stacking_gpu.py:110-115, :145-151` — StreamingStack trả 0.0 thay NaN cho pixel không có sample** (GUI engine) — 0 lẫn với trời đen thật, phá percentile stretch. Fix: `xp.where(count_mask, out, xp.nan)`.
- **[P3] `cli.py:359` — `stack` không loại output file khỏi `discover_fits_files`** (nhánh `master` có) → re-run chết "must contain a 2D image".
- **[P3] `fits_io.py:116-117` — `XBAYROFF='abc'` leak ValueError thô** (contract là StackError).
- **[P3] `cfa.py:373-380` — limit check so sensor-translation với superpixel width, message ghi "25%".**
- **[P3] `cfa.py:178-183` — `_ref_peak` unpack ValueError khi fine peak ở mép cửa sổ.**
- **[P3] `fits_io.py:39-44` — `read_tile` clip im lặng request out-of-bounds (latent).**
- **[P3] `gpu/registration_gpu.py:136-150` — batch path thiếu gate response/finite của CPU → NaN dx/dy chảy vào source_map.**

### C. Registration & star detection — *giải thích hiện tượng thực địa Seestar*

Chuỗi thất bại trên frame bị star-suppression: **C6 (decimate aliasing) → C1 (RANSAC không chạm được hypothesis đúng) → C2 (confidence sai cho solution sai qua gate)**. Proposal "phase-consensus guard" (backlog round 31) vẫn cần, nhưng phải sửa 3 chỗ này thì guard mới có gì để consensus.

- **[P1] `star_alignment.py:356-387` — group_slices lệch nhịp** (xem #1 trên). Verified numeric: 7 match đúng ở index 3-6, transform đúng không thể đạt được trong 2000 draws; affine rác (scale 1.26, translate −2879px) thắng từ 3 match sai. Fix:
  ```python
  group_slices = []; start = 0
  for match in matches[:20]:
      for _ in permutations(match.mov_triangle.star_indices):
          group_slices.append((start, start + 3)); start += 3
  ```
- **[P1] `star_alignment.py:448` — confidence = inlier points / tổng points (đã ×6 permutation)** (xem #2 trên). Docstring 344-345 nói "fraction of inlier matches". Kèm: `min_inliers=4` đếm điểm-dội (1-2 unique pair đủ 4 điểm); lstsq refine dồn trọng lượng pair phổ biến. Fix: dedupe `(ref_idx, mov_idx)` trước khi đếm; `confidence = unique_inlier_pairs / unique_total_pairs`.
- **[P2] `registration/pipeline.py:486-494` — scipy fallback áp matrix chưa invert** (`affine_transform` coi matrix+offset là output→INPUT map) → nội dung dịch −t, xoay −θ (đúng signature lỗi "2×theta" từng sửa ở cv2 path). cv2 path đúng vì `warpAffine` tự invert. Latent (cv2 là dependency), fix 2 dòng: `inv = np.linalg.inv(linear); offset = -inv @ translation`.
- **[P2] `registration/pipeline.py:248-362` — hai-stage refinement chấm coarse matrix (đã ×ds translation) trên sao tọa độ decimated** → residual (ds−1)·|t| luôn >> tol → support coarse luôn ~0; consensus gate `n_inliers < 10` (integration/pipeline.py:725-729) giết frame có rotation thật; metadata cuối cũng sai không gian.
- **[P2] `registration/pipeline.py:216-218` — decimate `[::ds]` không anti-alias, detection params không scale** → sao ~3px FWHM biến mất ở ds=4 (default `downscale_for_estimation=4`); đầu vào của triangle matching trên frame suppressed là noise.
- **[P2] `registration/pipeline.py:290-299` — `_affine_inlier_stats` zip identity-only** → pair đúng nhưng rank-order đảo (photometry flip) không được đếm; consensus metadata undercount chính xác ở nơi sao bất ổn nhất.
- **[P2] `registration/distortion.py:89-103` — p1/p2 swapped** trong Brown-Conrady assembly (params_x = [k1,k2,p2,p1]).
- **[P2] `registration/pipeline.py:163-188` — `register_image_list` misalign khi `ref_index != 0`** (append tuần tự, skip ref) — public API.
- **[P3] `registration/pipeline.py:127-129` dead `result.method`; `:43,:374` `correlation_peak=1.0` hardcode (đúng pattern "confident score without validation"); `:474,:482,:420` float32→uint16 wraparound 66000→464.**
- **[P3] `detection/source_extraction.py:16-17` — noise = std cả ảnh (bị sao+LP phình); `:28-29` quantile 0.3 mark 70% pixel là nguồn. Không caller chính.**
- **[P3] `deblending/pais.py:15-17` — default `threshold=0.0` mask cả frame.**
- **[P3] `star_alignment.py:75-77` — detect_stars trên (3,H,W) tạo "ảnh" (3,H) vô nghĩa (latent, thêm shape assert).**
- **[P3] `scripts/proto_recurrence_v4.py:32-40` — prototype roll NGƯỢC dấu → mọi frame misaligned 2s trong composite** (cần sửa trước khi wire v4 vào pipeline!). Kèm hardcode path cá nhân.

### D. GUI

- **[P1] `main_window.py:139 + 187-196` — knob "GHS D" bị rơi trên đường render mặc định** (`render_display_uint8(...)` không nhận `ghs_d=`) — stretch mặc định là "ghs" → kéo spinbox không đổi ảnh gì. Post-process branch forward đúng (post_worker.py:80) → chứng tỏ omission.
- **[P1] `postprocess.py:343` + `main_window.py:2220-2227, :1440-1441, :1485-1488` — hậu quả GUI của enum bug (xem #4 trên): 1 click Preview → `_post_cfg` sticky → mọi render sau đó fail im lặng (chỉ log), ảnh cũ treo mãi, histogram vẫn cập nhật (che dấu hỏng).**
- **[P2] `main_window.py:1811-1816` — `_download_gaia_field` NameError SAU MỖI lần chạy** (tail code thừa từ `_on_annotation_click` — `best`/`best_d` không tồn tại trong hàm này; chạy cả sau success lẫn except).
- **[P2] `main_window.py:2121-2124` — annotation click connect vào method không tồn tại** (`_on_annotation_click` không có trên main window) → AttributeError swallow → click-to-identify chết hoàn toàn.
- **[P2] `main_window.py:2628-2631` — online plate solve block UI thread tới ~10 phút** (2 vòng sleep(5), timeout 300s mỗi vòng).
- **[P2] `main_window.py:2496-2501, :2660-2665` — `QThread.terminate()` cho Stop và closeEvent** → nguy cơ corrupt CUDA context/temp memmap; **closeEvent thiếu `_autocfg_worker` và `OpticsQAPanel._worker`** → "destroyed while running" crash khi thoát giữa chừng.
- **[P2] `main_window.py:794, :809/:815` — OpticsQAWorker unparented, `_worker = None` xả reference cuối trước khi thread teardown xong** → GC race Qt thread.
- **[P2] `main_window.py:639-661` — load thư mục mới khi quality worker cũ đang chạy → row `i` của bảng mới nhận score file cũ, dán "✓" xanh.**
- **[P2] `main_window.py:1405-1444 + 2382-2395` — mỗi click file = 2 full FITS open + 2 debayer trên UI thread** (`_render` + `get_linear_array()`); `_run_optics_map` và `_show_ai_workflow` chạy sync dù worker tồn tại.
- **[P3] `_wcs_for_current` cache không bao giờ được ghi** (mọi path return trước khi store) → mỗi lần re-open FITS.
- **[P3] `preview.py:278-285` — mono preview mất `_astrostack_channel_status`** (view numpy không mang attr) → full read+debayer thêm 1 lần mỗi render.
- **[P3] `preview.py:307-335` — 1 channel all-NaN + stretch asinh/mtf/linear → IndexError** (`finite` là leftover loop-var; branch `finite_lum.size==0` để var cũ sống sót).
- **[P3] `main_window.py:61-71` — `logger.warning` trước khi `logger` được define** → thiếu matplotlib = chết import thay vì degrade.
- **[P3] `main_window.py:1440-1441` — `_post_cfg`/`_clahe` áp cho MỌI file mở sau, kể cả raw light (label panel nói "stacked result only").**
- **[P3] `main_window.py:2243` — Run collapse BG-model combo: mọi choice → "low-order"** (rbf unreachable) → Preview quadratic nhưng Run ghi auto-fit.
- **[P3] `workflow_panel.py:21-34` — 5 nút (Debayer/Align/Color Calibrate/AI Denoise/MFBD) không wire, click im lặng.**
- **[P3] `main_window.py:2158-2177` — auto-config double-run race; `settings_dialog.py:59-66` save-fail trap không message.**

### E. Integration pipeline & drizzle

- **[P1] `stacking/drizzle.py:551-554` — mất pixel cạnh trái/trên** (xem #7 trên). Fix: `first_x = xp.floor(left_x + 1e-9)` — phải pair với fix phase bên dưới.
- **[P1] `stacking/drizzle.py:545-548, :592-597` — phase canvas lệch 0.5 output-px so với warp/registration convention** (drop centre tại integer, pixel span `[o, o+1]`). Scale 1: shift 0.5px → displacement 0; 0.75px → overshoot +1px. Fix: dùng extent `[o−0.5, o+0.5]`, `first = floor(left+0.5)`, `last = ceil(right+0.5)−1`.
- **[P1] `integration/pipeline.py:1481-1486` — drizzle_cfa trả per-pixel single-colour (2/3 NaN), không có bước rebuild CFA mosaic → debayer**; FITS ⅔ NaN. Trigger: AI auto-config bật `drizzle_cfa=True` cho OSC (scale 1). Siril CFA-drizzle output là mosaic rồi debayer — bước đó thiếu.
- **[P2] `integration/pipeline.py:465-466` — `_make_masters` load mọi calibration frame vào RAM cùng lúc** (~3× N×H×W×4 bytes peak) — trái chính contract streaming của module.
- **[P2] `integration/pipeline.py:1551,1559` — `_stack_median_large` dùng `np.median` trên cache đã chứa NaN của transient mask** → 1 masked pixel = lỗ NaN vĩnh viễn dù 99 frame khác sạch. Fix: `np.nanmedian`.
- **[P2] `drizzle.py:76-77` vs `integration/pipeline.py:65-67` — kernels `point`/`turbo` được config quảng cáo nhưng crash lúc construct** (implementations tồn tại, unreachable).
- **[P3] `drizzle.py:165-173, :291-297` — `half_extent` dùng pixfrac thay `pixfrac·scale/2`** → thừa 1 row/col NaN ở scale≠2; `drizzle_cfa` ngược lại thiếu +1 → row cuối NaN ở scale 2.
- **[P3] `integration/pipeline.py:1000-1004` — `_ref_frame_shape` không được set bởi streaming/median-large → instance reuse dùng canvas size session cũ.**

### F. Postprocess / stretch / export

- **[P0] `finish_guided.py:182-185` — kernel sum 0.25** (xem #5 trên). Fix: `kk = np.zeros((4*step+1, 4*step+1)); kk[::step, ::step] = kern`. Nhánh chroma (gaussian_filter) đúng.
- **[P1] `postprocess.py:701-704` — `background_model="rbf"` luôn crash** — scipy `Rbf((1,L),(L,1))` shape mismatch; docstring quảng cáo "rbf". Fix: `np.meshgrid` + ravel.
- **[P1] `postprocess.py:555` — mọi FITS uint16/BZERO/BSCALE/BLANK crash `process_background_and_noise`** (memmap=True + scaled integer). Unsigned 16-bit = flavor phổ biến nhất → GUI post-process và CLI postprocess chết với cả class input. Fix: `memmap=False`.
- **[P2] `postprocess.py:578-583` — "tiled" hỏng 3 kiểu: `hdu[channel]` (PrimaryHDU không subscript, phải `hdu.data[channel]`), write vào readonly memmap, `coefficients.append([])` crash header writer sau đó; TypeError không nằm trong except tuple.**
- **[P2] `pipeline.py:240-255 + postprocess.py:557-561` — auto-finish không bao giờ chạy cho mono stack** (requires RGB, fail-soft thành warning); kể cả qua được thì `pipeline.py:1697 background_neutralization` raise cho 2D. Fix: gate RGB sớm.
- **[P2] `export.py:283` — `photo_export`: 1 NaN pixel → percentile NaN → toàn output NaN.**
- **[P3] `export.py:122` vs `:69-70` — docstring nhận 'arcsinh', code chỉ nhận 'asinh'** (crash với giá trị được document).
- **[P3] `wavelets.py:208-213` — RL ratio có thể âm → diverge (thiếu `est = np.maximum(est, 0)`).**
- **[P3] `postprocess.py:125-158, :96-122` — dead code (`_rbf_surface` không caller, autocorrelation không được áp dù docstring nói có).**
- **[P3] `stretch.py:237-256` — `stretch_to_8bit` thiếu all-NaN guard (twin ở export.py có).**

### G. CLI / celestial / calibration

- **[P1] `photometric_calib.py:269-295` — hex chunk gap + cache-poisoning** (xem #9 trên). Verified hình học: điểm xấu nhất ở rim cách 30° từ trục cell = 0.619R từ 2 cell gần nhất > 0.5R. Fix đúng: ring ở `(√3/2)·R ≈ 0.866R` (giữ cell radius R/2) — lúc đó điểm xấu nhất đúng 0.5R. Kèm: `cosd = max(cos(dec), 0.2)` under-offset ở |dec|>78°.
- **[P2] `celestial/pcc.py:79-83, :114-120` — photometric PCC không bao giờ engage:** `for ci, j in sol.matches` unpack `PlateMatch` (frozen dataclass, không iterable) → TypeError swallow → luôn fallback star-wb; sửa được thì `GaiaStar(ra_deg=...)` dùng kwarg không tồn tại (field thật: `ra/dec/phot_g_mean_mag/...`); và field order ngược `(image, catalog)`.
- **[P2] `cli.py:495` + `photometric_calib.py:639-667` — `--no-fallback` ignored: `"none"` rơi vào nhánh else gray-world** → ảnh vẫn bị sửa gains dù user tắt fallback.
- **[P2] `cli.py:503-508` — `--method gray-world` thực chất chạy star WB** (nhánh gray-world unreachable); khi star-WB skip, CLI vẫn báo `method_used="gray_world"` + ghi WBGAIN=1.0.
- **[P2] `celestial/plate_solving.py:40-41` — tangent plane dùng mean RA thô** → chết ở field straddling RA 0/360 (ra0 ≈ 180°). Fix: `atan2(mean sin, mean cos)`.
- **[P3] `plate_solving.py:93-98` — CRPIX off-by-one → 1px astrometric shift hệ thống** (affine fit trên 0-based, CRPIX hiểu 1-based).
- **[P3] `plate_solving.py:138-144` — triangles capped 40 hàng catalog đầu** dù comment nói "no 40-star cap".
- **[P3] `cli_advanced.py:534, :532` — `--batch-size` accepted-ignored; `--gpu` store_true default=True là no-op.**
- **[P3] `cli.py:311-313` — `--n-stars` ignored trên Gaia path (hardcode 200 ở photometric_calib.py:560).**
- **[P3] `photometric_calib.py:388-394` — star→Gaia matching many-to-one** (mỗi detection argmin độc lập; 2 detection cùng 1 Gaia source).
- **[P3] `cli.py:386-392` — `--palette` sai được validate SAU khi stack xong (hết giờ stack mới raise).**
- **[P3] `celestial/astrometry_net.py:123` — `install_opener` mutate global urllib opener.**
- **[P3] `query.py:290-300` — count_in_region bỏ RA wrap + cos(dec); `:217-239` nearest_neighbor k>len → IndexError.**
- **[P3] `cli_advanced.py:337-339` — master từ `astrostack-adv calibrate` thiếu CALTYPE/DBIASINC** → bypass validation lúc stack; `cli.py:76-79 --workers -3` không validate.**

### H. Science / AI / quality

- **[P1] `quality/psf.py:62,:80` — Gaussian FWHM phình √2 (41%)**: profile fit là `exp(−(r/σ)²)` (FWHM = 2σ√ln2 ≈ 1.665σ) nhưng `compute_fwhm_gaussian` trả 2.355σ. Verified: sao σ=2.0 (FWHM thật 4.71) → báo 6.661.
- **[P1] `quality/psf.py:96-101, :170` — Moffat tính r với trục x cho CẢ HAI axes** (`(y - cx)²` thay `(y - cy)²`) + unpack `cy, cx = center` ngược convention caller `(center_x, center_y)` → sao mép (stamp clamp) fit cách sao ~11px, `success=True`, FWHM 0.27px rác.
- **[P1] `background.py:20-42` — `tiled_background`: (a) crash mọi ảnh cạnh <256px** (cubic cần ≥4 điểm/chiều); (b) **median tile đặt tại mép trên tile thay vì tâm** → remove gradient để lại sawtooth ±6.3 ADU trên gradient 0.2 ADU/px thuần — chính gradient feature cần xóa lại sống sót dạng lỗi dệt.
- **[P2] `ai/onnx_denoise.py:90-98` — `Path` dùng mà không import** → block setup torch-DLL cho CUDA EP chết im lặng MỖI lần → GPU denoise không bao giờ nhận DLL path (Windows).
- **[P2] `integration/pipeline.py:296-313` — `assess_image_quality` trên stack (3,H,W)** (CLI layout!): edge ≤1200px → LoG 3D → score 0/star 0; edge >1200px → cv2 assert `m->dims <= 2` crash. `astrostack quality <rgb_stack.fits>` chết.
- **[P2] `backends.py:457/:649-650` CUDA NaN→0 (đã liệt kê ở B).**
- **[P3] `ai/agent.py:206-209` — `analysis["shape"]` last-file-wins** (định hình is_bayer/cfa_split/debayer) — mixed-shape dataset misclassify.
- **[P3] `ai/n2v.py:101` — stack < crop 128 → crash; `deconvolution/rl_deconv.py:20` — 1 NaN input → output all-NaN; `color_calib.py:53` docstring sai thứ tự pedestal.**

---

## 3. BẤT BIẾN ĐÃ KIỂM CERT OK (audit sau khỏi làm lại)

- **`detect_cfa_pattern` invariant giữ vững**: mono→None, case-insensitive, `'RGGB  '` padding OK, BAYERPAT lạ→None, offset aliases + ROWORDER flip + negative offsets đúng semantics Siril.
- **`convert_pattern_to_grbg` mappings đúng như AGENTS.md**: RGGB=[2,0,3,1], BGGR=[1,3,0,2], GBRG=[0,2,1,3] — derived & verified là permutation color-correct; bản GPU copy giống hệt.
- Debayer odd-dims → StackError sạch (không crop im lặng); `read_tile` BZERO/BSCALE/big-endian round-trip chính xác; FITS discovery `sorted()` deterministic, dedup temp/dotfile.
- Tile loop out-of-core phủ kín không gap/overlap; checkpoint crash-consistent (memmap flush TRƯỚC khi checkpoint ghi tile); winsorized (ddof=1+1.134, SIGMIN floor, monotone termination) đúng; mean accumulation float64 NaN-safe CPU=CUDA.
- Calibration: dark-inclusive/subtracted semantics đúng cả 2 path; flat chia-zero guard (`valid_flat > 0`) → NaN excluded; master creation memmap + nanmedian + atomic replace + provenance header đủ.
- CLI: exit codes đúng (StackError→2); paths có dấu cách an toàn (pathlib end-to-end, không shell=True); callee signatures khớp call sites.
- Gaia cache selection (densest-covering, SkyCoord separation, RA-wrap filter, tie-break) đúng — chỉ phần CHUNKING là có gap (G-1). Dedup giữa cells theo source_id đúng.
- GUI: mọi control preview đều debounce 180ms qua `_render_timer` (yêu cầu user); shared luminance stretch giữ màu ở mọi path; normalize_image_layout chuyển layout đúng trước khi GUI dùng; uint8 conversion luôn clip+rint; 3 worker chính có reference + parent (không GC race).
- Drizzle: CFA layout tables khớp `split_cfa_planes`; scatter accumulate vào (C,H,W) contiguous đúng (pitfall reshape-copy đã sửa); matrix contract mov→ref nhất quán end-to-end (warp, drizzle, translate, frame-valid-rect); NaN-in-drop không loãng giá trị.
- Postprocess: saturation boost chạy trên uint8 (JPG+PNG); RGB→BGR trước imwrite đúng cả 2 đường; MTF midtone clamp + degenerate guards; wavelets round-trip exact; BSCALE/BZERO/BLANK strip + atomic write + mmap close-once; channels-first guard ở mọi entry (bug duy nhất là enum `.name`).
- cosmetic.py: same-colour Bayer-phase neighbours + brighter-gate + per-colour MAD, GPU mirror gate-by-gate; rcd.py site classification + gradient selection đúng; narrowband SHO/HOO/FORAXX mapping đúng convention; quality_score saturation trên native scale; transient/deepghost gates conservative (không mask cấu trúc hợp lệ); optics_qa eigh + off-centre rejection đúng.

---

## 4. LỘ TRÌNH SỬA ĐỀ XUẤT

**Batch 1 — Registration (gỡ khóa field-issue Seestar, muốn vượt Siril phải sửa trước):**
1. `star_alignment.py` group_slices + dedupe-pair confidence (C1+C2 — một PR, kèm regression test: N match đúng xen kẽ match sai, transform đúng phải đạt được + conf>0.9).
2. `cfa.py`/`fits_stack.py` superpixel→sensor ×2 ở consumer (B-P1) — test: shift 6 sensor px → residual <0.05px.
3. `registration/pipeline.py` coarse/refined cùng không gian tọa độ + anti-alias decimate (C4+C6) — test: 5° rotation, ds=4, n_inliers ≥10.
4. Sửa `proto_recurrence_v4.py` roll-sign trước khi wire v4 (C-P3).

**Batch 2 — Đang phá user trực tiếp:**
5. `postprocess.py:343` enum fix + GUI `_post_cfg` clear-on-failure + status bar message (D).
6. `finish_guided.py` kernel sum=1 (F) + re-validate noise card sau fix (card cũ đo trên output corrupt).
7. `stacking/pipeline.py` 4D RGB nhánh sigma/weighted + WEIGHTED_SIGMA_CLIP per-frame mask + WINSORIZED/LINEAR_FIT wiring hoặc disable (A).
8. `main_window.py` ghs_d passthrough + xóa tail NameError + wire annotation delegate (D).

**Batch 3 — Drizzle & dữ liệu:**
9. `drizzle.py` first=floor(left+1e-9) + extent [o−0.5,o+0.5] (E, pair-fix) + re-run flux conservation test với dx=0.25.
10. `drizzle_cfa` rebuild mosaic→debayer (E) — hiện đang xuất FITS ⅔ NaN.
11. `photometric_calib.py` hex ring 0.866R + cache versioning (G) — invalidating cache cũ (tên file giữ nguyên nhưng nội dung thiếu).

**Batch 4 — Dọn dẹp:**
12. Các mục P2 còn lại theo phân hệ (memmap=False, rbf meshgrid, CUDA NaN-weight, StreamingStack NaN, n2v Path import, psf FWHM, background tile-center, mono auto-finish gate, exit-block UI...).
13. P3: gộp một PR "dead code & unreachable branches" (workflow buttons, tiled path, point/turbo, arcsinh alias, dead assignments).

**Bài học quy trình:** 333 test đều xanh trong khi 18 bug P1 tồn tại — vì test pin hành vi sai (cfa translation dx==1.0 cho shift 2px), tránh đúng cấu hình lỗi (drizzle dx=0, pixfrac=1.0), hoặc không test feature nào cả (drizzle_cfa, WINSORIZED, SPCC CLI). Batch 1-3 phải đi kèm test discriminating A/B (đúng convention testing của user).

---

## 5. Hậu kiểm 2026-11-04 — việc dở dang còn sót sau các fix wave

**Phương pháp:** đọc trạng thái git (163 đường dẫn thay đổi chưa commit, commit cuối
`2a3884a` ngày 2026-10-28), chạy full suite trên `py -3.13`, đọc từng failure, probe số
liệu bằng script độc lập, rồi sửa đúng nguyên nhân (không nới lỏng assertion).

### 5.1 Phát hiện

1. **4 test CLI của `--weight auto` chết vì `NameError`** — `fits_stack.py:2132` gọi
   `_telemetry({...}, output)` trong khi biến thật là `output_path`. Feature chạy hết
   pre-pass (đốt CPU) rồi mới nổ, nên mọi stack `--combine weighted --weight auto` đều fail.
2. **2 test ordering đỏ vì fixture đo sai vùng** — `_compute_auto_weights` cố ý chấm trên
   crop giữa 50% (tiết kiệm 4× I/O); `_write_star_frame` lại rải sao ngẫu nhiên toàn 64×64,
   nên "frame 10 sao" có 0 sao trong crop và `raw = 0.0`.
3. **`--weight auto` không override `--quality-from`** — có file scores thì
   `weight_source="file"` và nhánh auto bị bỏ qua; header ghi `WHTSRC=FILE`, trái mô tả `--help`.
4. **FWHM phồng trên field đông sao** — `_median_fwhm_from_stars` dùng stamp cố định 32×32,
   stamp chứa cả sao hàng xóm: frame 10 sao (64×64) đo 11.64 px cho sao thật ~2.9 px →
   `fwhm_score = 1.6e-6` làm đảo hoàn toàn thứ hạng trọng số.
5. **Tham chiếu chết sau khi bỏ DFT** — `quality.py` và `registration/dft_correlation.py` đã
   xoá, nhưng `registration/README.md` vẫn dạy `compute_dft_shift` và `tmp_check/smoke3.py`
   vẫn import module đã xoá.
6. **File rỗng 0 byte** — `src/astrostack/calibration_matcher.py` +
   `tests/test_calibration_matcher.py`, tracked từ `3365c1e`, chưa từng có nội dung.
7. **`chroma_clean.py` không được nối** — 0 tham chiếu trong `src/`, `tests/`, `scripts/`;
   bước `clean_outside` của công thức thắng NGC 7293 đang nằm ở bản copy trong
   `scripts/method_search.py`.

### 5.2 Đã sửa

| # | Sửa | File |
|---|---|---|
| 1 | `output` → `output_path` trong lời gọi telemetry | `src/astrostack/fits_stack.py` |
| 2 | `WHTFILE` chỉ ghi khi `weight_source == "file"` (auto thắng thì không ghi) | `src/astrostack/fits_stack.py` |
| 3 | `auto_weight` set `weight_source="uniform"` trước khi load scores → auto override thật, scores file hỏng cũng không chặn | `src/astrostack/fits_stack.py` |
| 4 | Stamp FWHM co theo khoảng cách sao gần nhất (`clamp(2·⌊d/2⌋+1, 9, 32)`) thay vì cố định 32 | `src/astrostack/quality/quality_score.py` |
| 5 | Fixture đặt sao trên lưới 12 px trong crop giữa (kèm comment nêu contract center-crop) | `tests/test_combine_methods.py` |
| 6 | Xoá hai file rỗng 0 byte | `calibration_matcher.py`, `test_calibration_matcher.py` |
| 7 | Viết lại README theo API hiện tại: DFT đã bỏ (`ValueError`), translation/similarity ở `astrostack.cfa` | `src/astrostack/registration/README.md` |
| 8 | Bỏ import/assert DFT đã xoá, chạy lại OK | `tmp_check/smoke3.py` |
| 9 | Tài liệu hoá `--weight uniform\|auto` + `--weight-auto-clip`, sửa row `--combine`/`--quality-from` | `docs/02_OPERATIONS/OPERATIONS.md` |
| 10 | Row 29 🟡 → ✅, P1.2 → **DONE 2026-11-04** | `docs/03_PARITY/SIRIL_PARITY.md` |
| 11 | Docstring ghi rõ chưa wire vào pipeline (tránh sửa nhầm bản copy) | `src/astrostack/chroma_clean.py` |

### 5.3 Trạng thái sau sửa

- `py -3.13 -m pytest -q`: **467 passed, 1 skipped, 0 failed** (trước hậu kiểm: 461 passed,
  6 failed, 1 skipped).
- `tmp_check/smoke3.py`: `SMOKE OK`.
- Bằng chứng cho #4 (cùng frame, cùng seed): FWHM trung vị **11.64 px → 2.90 px**, khớp
  FWHM hình học của sao 3×3.

### 5.4 Còn mở (chưa làm, cố ý)

- **Working tree chưa commit**: 163 đường dẫn (48 file tracked sửa, 2 xoá, 33 module mới,
  ~80 test/doc mới, `reports/NGC7293_validation/`) vẫn chỉ nằm trên đĩa; một
  `git checkout .`/`git clean -fd` là mất toàn bộ fix wave + bằng chứng validation.
- `AGENTS.md` ở root repo (`D:/tapcode/AGENTS.md`, ngoài thư mục `AstroStack/`) vẫn ghi
  "448 passed / 0 failed" — số thật hiện là 467 passed.
- Worktree `D:/copilot-worktrees/tapcode/tanhungccc-expert-sniffle` còn 7 file sửa dở của
  một agent khác (registration + stacking + bindings + test) — chưa merge, chưa bỏ.
- Artefact root repo chưa dọn: `astrostack-fixes.patch`, `pipeline.diff` (UTF-16, không apply
  được theo cả hai chiều), `scratch_agentI/`, `tmp_check/`.
- `chroma_clean.py` vẫn chưa nối vào `integration/pipeline.py`; cần validate trên NGC 7293
  trước khi đổi hành vi mặc định.

### 5.5 Wave P1–P3 (2026-11-04) — đóng 3 rủi ro R1b/R2/P3

| Ưu tiên | Vấn đề gốc | Cách sửa | Bằng chứng |
|---|---|---|---|
| P1 | Chỉ `fits_stack` có limiter 96 handle; 12 call site khác gọi `fits.open` trực tiếp ⇒ vượt budget, Windows trả "Too many open files" trên stack 800+ frame | `fits_io.OpenFitsLimiter` + `fits_io.open_fits(path, memmap=…)` là cửa duy nhất; `fits_stack._OPEN_FITS_LIMIT` re-export đúng object đó (không nhân đôi budget) | `fits_io.py:21,48,52`; call site: `fits_io` (3), `fits_stack` (2), `calibration.py`, `calibration_library.py`, `quality/analyzer.py`, `stacking/pipeline.py`, `integration/pipeline.py` (4), `postprocess.py` (2) |
| P1b | `postprocess` đọc `memmap=True` ⇒ crash/`ValueError` với FITS uint16 + BZERO (audit F-P1) | đổi sang `open_fits(source, memmap=False)` ở cả 2 chỗ | `postprocess.py:337,581` |
| P2 | Pool CuPy phình im lặng giữa các tile: chỉ nổ OOM ở cuối run, không có số đo | `gpu.pool_used_mb()` + `gpu.pool_guard(label)`: đo `used_bytes` trước/sau tile, vượt 90% cap mà vẫn tăng thì `free_all_blocks()`; `fits_stack` bọc `tile_stacker.run` và phát telemetry `{"event": "gpu_pool", …}` | `gpu/__init__.py` (`pool_used_mb`, `pool_guard`); `fits_stack.py` vòng tile |
| P3 | `--reg-method dft` dẫn thẳng vào `ValueError("DFT/phase registration removed")`; `--batch-size` nhận mà không ai đọc; `--gpu` là no-op (`store_true, default=True`) | CLI chỉ nhận `auto|star`, xoá `--batch-size`, bỏ `--gpu` (giữ `--no-gpu`) | `cli_advanced.py` (`reg_map`, `choices`); test `test_advanced_cli_rejects_removed_dft_method` |

**Test mới:** `tests/test_fits_open_guard.py` — 5 test: HDUList đọc được và **handle OS
thật sự đóng** sau `with` (kiểm `hdus._file.closed` + `hdus._file._file.closed`, không
kiểm `is None` vì astropy 8 giữ wrapper), limiter chặn thread thứ hai khi capacity=1,
env sai (`ASTROSTACK_MAX_OPEN=not-a-number`) fallback 96, limiter dùng chung giữa
`fits_stack` và `fits_io`, CLI từ chối `dft` với exit code 2.

**Kết quả:** `py -3.13 -m pytest -q` → **472 passed, 1 skipped, 0 failed** (trước wave:
467 passed).

**Còn mở sau wave:** (a) output memmap vẫn `flush()` + `os.replace` thủ công, chưa có
context manager `AtomicMemmap` bọc `close()` trong `finally` (P5); (b) `chroma_clean`
chưa wire; (c) tile ownership chưa assert; (d) `QThread.terminate()` trong GUI chưa thay.
