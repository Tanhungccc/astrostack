# 11 — Báo cáo từng quá trình tính toán (`astrostack stack`)

> Báo cáo stage-by-stage cho toàn bộ các bước tính toán của lệnh
> `astrostack stack`, soạn bằng cách **đọc trực tiếp mã nguồn**
> `src/astrostack/fits_stack.py` (hàm `stack_fits`), `backends.py`,
> `device.py`, `cli.py` (kèm `cosmetic.py`, `cfa.py`, `pipeline.py`,
> `fits_io.py`) và đối chiếu số đo thật từ flight recorder
> `reports/acceptance_825/.astrostack-telemetry.jsonl`.
>
> Số dòng trong mã nguồn được ghi theo trạng thái repo tại thời điểm viết
> (2026-11-04); nếu file đang được chỉnh bởi lane khác, hãy tra theo **tên hàm**.

## Mục lục

1. [Tóm tắt](#tóm-tắt)
2. [Luồng tổng quan](#luồng-tổng-quan)
3. [Bảng tổng hợp 14 giai đoạn](#bảng-tổng-hợp-14-giai-đoạn)
4. [Chi tiết từng giai đoạn](#chi-tiết-từng-giai-đoạn)
5. [Hiện trạng hiệu năng](#hiện-trạng-hiệu-năng)
6. [Kế hoạch tối ưu](#kế-hoạch-tối-ưu)
7. [Phụ lục A — Danh sách sự kiện telemetry](#phụ-lục-a--danh-sách-sự-kiện-telemetry)
8. [Phụ lục B — Nguồn số liệu](#phụ-lục-b--nguồn-số-liệu)

---

## Tóm tắt

- `stack` là pipeline **out-of-core**: không bao giờ nạp toàn bộ dataset vào
  RAM; mọi thứ chạy theo **tile** (dải hàng) với budget `--tile-mb`.
- Pipeline gồm **14 giai đoạn**: 6 giai đoạn "pre-dispatch" (chạy 1 lần trước
  vòng lặp tile) + vòng lặp tile (read → calibrate → cosmetic → debayer/split
  → remap → combine) + các giai đoạn xuất bản (sidecar, FITS, header, post-process).
- Số đo thật (412 frame NGC7293, `weighted_sigma_clip`, CUDA):
  **inspect 0.21 s · filter 0 s · auto-weight 297.7 s · normalize 297.7 s
  (chạy đồng thời với weight) · registration 898.4 s · setup 4.0 s**.
  Run 825 frame (`sigma-clip`, không register): **normalize 24.2 s · setup
  6.1 s · toàn bộ vòng tile + xuất file = 426 s** (6 tile).
- **Nút cổ chai số 1 là registration pre-pass (898 s ≈ 87 % wall time của run
  412 frame)** — không phải GPU phase correlation mà là phần CPU `read_green`
  (đọc full mosaic + cosmetic correction + superpixel) chạy trước mỗi lần
  ước lượng dịch chuyển.
- Flow **no-calibration** (không `--dark/--flat/--bias`) là flow được hỗ trợ
  đầy đủ: `BIASCOR=F / DARKCOR=F / FLATCOR=F` trong header, calibration trở
  thành no-op, còn **cosmetic correction vẫn chạy** (hot/warm pixel, đường
  `warm_fraction`) — được khoá bằng test `tests/test_no_calibration_flow.py`.

## Luồng tổng quan

```
astrostack stack <dir> <out.fits> [options]
│
├─ (1)  discover_fits_files  (cli.py → fits_io.py)         list[Path]
├─ (2)  inspect_inputs + frame filters + frame rejection    (H,W), Header
├─ (3)  auto-weight pre-pass        (CPU, song song với 4)  weights (N,)
├─ (4)  IKSS normalize pre-pass     (CPU, 1/4 downsample)   loc/scl (N,)
├─ (5)  registration estimation     (GPU batch / CPU)       source_map (N,2,3)
├─ (6)  create_backend + adaptive_config + tile sizing      backend, tile grid
│
├─ (7-8) VÒNG LẶP TILE  (mỗi tile: với MỌI frame)
│        read tile → calibrate → cosmetic → debayer/split → remap → combine
│        → ghi vào work.dat (memmap) → checkpoint sau mỗi tile
│        (9)  rejection-map sidecar + <stem>_rej.fits   [nếu --rejection-map]
│        (10) drizzle supersampled output               [nếu --drizzle]
│
├─ (11) checkpoint/resume (.astrostack-<hash>.work.dat / .checkpoint.json)
├─ (12) final write: staged FITS → os.replace → header cards
└─ (13) post-process chain: star-recovery / palette / star-removal  (CLI)
         (14) telemetry JSONL ghi sự kiện suốt pipeline
```

## Bảng tổng hợp 14 giai đoạn

Backend: **CPU** / **GPU** (CUDA/CuPy) — cột "chi phí" lấy từ telemetry thật
(`reports/acceptance_825/.astrostack-telemetry.jsonl`).

| # | Giai đoạn | Hàm / file:dòng | Input → Output | Backend | Chi phí đo được | Lỗi & fallback |
|---|-----------|-----------------|----------------|---------|-----------------|----------------|
| 1 | Khám phá & kiểm tra input | `discover_fits_files` fits_io.py:66; `inspect_inputs` fits_io.py:208 (gọi tại fits_stack.py:3252) | thư mục → `list[Path]` (.fits/.fit/.fts, đã sort); mỗi file mở memmap → `((H,W), Header)` | CPU (I/O) | `phase_inspect_s` = **0.206 s** (412 frame), **0.424 s** (825 frame) | file không phải ảnh 2D / kích thước lệch nhau → `StackError`, **dừng** (không fallback) |
| 2 | Lọc frame (đen/hỏng + `--filter-*`) | `_frame_rejection_reason` fits_stack.py:1887 (gọi tại :3258); khối filter :3324–3377 | `list[Path]` → danh sách frame giữ lại (+ `frames_rejected` telemetry) | CPU | `phase_filter_s` = **0.0 s** (cả 2 run đều tắt filter); phần quét rejection **chưa được bấm giờ** (nằm ngoài các phase timer) | tất cả frame bị loại → `StackError`; sigma-family còn < 3 frame → hạ xuống `median` (CLI bật `allow_method_fallback`) + telemetry `method_fallback` |
| 3 | Auto-weight pre-pass (`--weight auto`) | `_compute_auto_weights` fits_stack.py:1725 (gọi tại :3399); `outlier_safe_weights` guards.py | center crop 50 % mỗi frame (float32) → weights `(N,)` float64 + raw scores; telemetry `weights_auto` | CPU (ThreadPool ≤ 24 worker) | `phase_weights_s` = **297.7 s** (412 frame ≈ 0.72 s/frame); telemetry: **21/412 frame bị zero-weight** ở clip 5 % | exception khi chấm điểm 1 frame → điểm 0 (không abort); mọi score ≤ 0 → về uniform |
| 4 | IKSS normalize pre-pass (`--normalize`) | `_estimate_frame_normalization` fits_stack.py:119 (submit tại :3385, thu kết quả :3441; áp tại tile bằng `_apply_frame_normalization` :182) | đọc **toàn khung** mỗi frame, lấy mẫu `::4` (giảm 16×) → `locations, scales` `(N,)` hoặc `(N,C)`; telemetry `normalize_stats` | CPU | **297.7 s** (412, chạy **đồng thời** với giai đoạn 3 — cùng cửa sổ wall time) / **24.2 s** (825 ≈ 0.03 s/frame) | tham chiếu suy biến / exception → `norm_coeffs=None` → fallback per-tile `_normalize_aligned_tiles` :86 kèm notice |
| 5 | Ước lượng registration | `_estimate_registrations` fits_stack.py:2006 (gọi tại :3596); GPU batch `phase_translation_batch` gpu/registration_gpu.py:95; CPU `estimate_translation` cfa.py:199 | full mosaic → `read_green`: convert GRBG + `cosmetic_correction(σ=8)` + green superpixel `(H/2,W/2)`; phase correlation → `source_map` 2×3 / frame | **GPU batch** (translation, ≥ 2 MP, CUDA) với batch=4; **CPU** ThreadPool ≤ 8 fallback | `phase_registration_s` = **898.4 s** (412 frame ≈ 2.2 s/frame) / **0.0006 s** (825 run không `--register`) | exception GPU → in notice + fallback CPU per-frame; dịch chuyển > 25 % khung / không tìm được peak → `StackError` (dừng) |
| 6 | Tạo backend + adaptive sizing + tile-mb auto | `create_backend` backends.py:1287; `CudaBackend.__init__` backends.py:499; `detect_device`/`adaptive_config` device.py:29/:164; `_tile_height` :2641 / `_stack_tile_shape` :2665 | tên device → backend object; probe VRAM → `tile_mb`, `workers`; budget tile → grid (rows×cols tile) | CPU + CUDA probe | `phase_setup_s` = **3.98 s** (412) / **6.07 s** (825); telemetry `dispatch`: tile_mb 64, workers 31, vram_free 7041 MB | `BackendError` khi `--device auto` → chạy tiếp CPU (notice); `cuda` tường minh lỗi → raise; robust method không đủ budget cho 1 pixel → `StackError` |
| 7 | Per-tile: read → calibrate → cosmetic → split/remap | generator `aligned_frame_tiles` fits_stack.py:4244; 4 đường: **fused GRBG batch** `fused_grbg_batch` backends.py:842; **mono batch** `calibrate_batch` :709; **cfa-split batch** `_cosmetic_gpu_batch` cosmetic.py:129; **generic** `_prepare_aligned_tile` :2137 / `_prepare_aligned_planes` :2409 qua `TilePipeline` pipeline.py:91 | tile raw mosaic `(rows, cols)` float32 (+ tile master) → tile aligned `(rows, cols, 3)` RGB hoặc `(rows, cols)` mono, NaN = ngoài biên | **GPU** khi CUDA + đủ điều kiện batch (1 upload / 1 download mỗi batch); **CPU** `cv2.remap` + numpy cho path generic | **chưa được bấm giờ riêng**; trừ các phase trước dispatch, vòng tile chiếm ≈ **395 s / 426 s** của run 825 (≈ 0.48 s/frame-tile, 6 tile ≈ 66 s/tile) | OOM → giảm đôi số hàng tối đa 4 lần (`oom_fallback`, tile_mb 64→32→16 thấy trong telemetry) → hết lượt thì **fallback CPU backend** cho phần còn lại; lỗi logic/programming → raise |
| 8 | Combine (WSC/median/sigma/…) | `_make_tile_combiner` fits_stack.py:1404; `TileStacker` pipeline.py:161 (mean/sigma-clip/winsorized); các combiner buffer: median :354, weighted :402, linear-fit :517, Siril :920, sigma-clip+mask :1141, winsorized+mask :1240, min/max/sum :1356; WSC GPU `_weighted_sigma_clip_gpu` backends.py:230 | luồng tile aligned (N frame × tile) → tile đã combine `(rows, cols, 3)` float32 (channels-last trong tile, chuyển channels-first khi ghi) | CPU + GPU (median/WSC/winsorized có đường CUDA) | gộp chung vòng tile (mục 7); run 412 dùng `weighted_sigma_clip` — telemetry `wsc` ghi rejected_fraction; run 825 dùng `sigma-clip` streaming | shape/dtype lệch → `StackError`; NaN được loại bởi mặt nạ `isfinite` ở mọi combiner; pixel không còn mẫu → NaN |
| 9 | Rejection-map sidecar + FITS | cấp phát `AtomicMemmap` fits_stack.py:4127–4158; ghi từng band :4674–4677; `_prepare_rejection_map_fits` :1659; `_write_rejection_map_fits` :1703 | mask per-sample uint8 `(N, H, W)` bên cạnh output; FITS `(3,H,W)`/`(H,W)` float32 (1=rejected, 0=ok, NaN=never-sampled) + card `REJMAP/REJN/REJPCT/MODE` | CPU | chưa bấm giờ riêng (ghi mask theo band, nằm trong vòng tile) | đường path trùng input/output → `StackError`; `AtomicMemmap` tự dọn khi lỗi; lỗi ghi FITS → `StackError` **sau khi** output chính đã an toàn |
| 10 | Drizzle (`--drizzle`) | `_drizzle_tile` fits_stack.py:1478 (gọi tại :4679); `DrizzleResampler` stacking/drizzle.py; budget riêng :3656 | mỗi frame: tile aligned tại offset dither (margin `pixfrac/2+1`) → scatter kernel square lên lưới ×`drizzle_scale` → block `(3, ky1-ky0, kx1-kx0)` float64 | CPU (+ GPU remap bên trong đường aligned) | chưa đo riêng trong acceptance (run drizzle 412 frame trước đây ≈ 1029 s tổng) | không `--register-grbg` / trùng `--cfa-split` → chặn ở validate; pixel không được phủ → NaN |
| 11 | Checkpoint / resume | `_checkpoint_paths` :2717; `_checkpoint_config` :2737 (SHA-256 config); `_write_checkpoint` :2795 (atomic tmp+fsync+replace, **sau mỗi tile**); `_load_checkpoint` :2824 | work memmap `.astrostack-<hash>.work.dat` + json trạng thái; resume → bỏ qua tile đã xong | CPU (I/O) | overhead nhỏ (json ~200 B; work.dat 398 MB run 412 / 99.5 MB run khác thấy trong thư mục acceptance) | confighash lệch / thiếu file → `StackError` hướng dẫn `--overwrite`; precheck dung lượng đĩa :4042–4059 |
| 12 | Ghi FITS cuối + header cards | flush memmap → `fits.PrimaryHDU.writeto(staged, checksum=True)` :4867–4879 → `os.replace`/`os.link` publish :4881–4892; header :3712–4002 | work.dat `(3,H,W)`/`(H,W)` float32 → `<out>.fits`; card `NSTACK/NFRAMES/NCOMBINE, STACKMTH, STACKDEV, BIASCOR/DARKCOR/FLATCOR, TOTALEXP`, card theo method (`SIGLOW…`, `WHTSRC/WHCLIP`, `fromSCLIP`), `SATREJ/SATPIX`, `COSMWARM`, `CFASPLIT/COLORORD/DEBAYER`, `REGMETH/REGMODEL` + HISTORY `REGFILE/REG` mỗi frame, `DRIZZLE/DRIZSC/DRZPFR` | CPU (I/O) | nằm trong phần còn lại của `done` (825 run: 426 s tổng − ~31 s phase trước dispatch) | ghi staged lỗi → `StackError`; output xuất hiện đột ngột → từ chối thay |
| 13 | Chuỗi post-process (CLI, sau stack) | cli.py:673–702: `recover_suppressed_stars` star_recovery.py (cần `--cfa-split`), `map_planes` narrowband.py (`--palette`), `remove_stars` star_removal.py (`--star-removal`); riêng lệnh `postprocess`: `process_background_and_noise` postprocess.py | `<out>.fits` → tự ghi đè / file mới (+ `_stars.fits` map) | CPU (ONNX/torch tuỳ chọn) | ngoài telemetry stack (chưa bấm giờ trong acceptance) | sai layout plane (cần `(3,H,W)`) → `StackError` kèm gợi ý `--cfa-split` |
| 14 | Telemetry (suốt pipeline) | `_telemetry` fits_stack.py:1829 (best-effort, không bao giờ làm fail run) | mỗi quyết định → 1 dòng JSON vào `<output_dir>/.astrostack-telemetry.jsonl` | CPU | — | mọi lỗi mở/ghi log bị nuốt (try/except toàn phần) |

## Chi tiết từng giai đoạn

### (1) Khám phá & kiểm tra input

- `cli.py:631` gọi `discover_fits_files(args.input_dir)` (fits_io.py:66): liệt kê
  `*.fits/*.fit/*.fts`, sort theo tên, bắt buộc thư mục tồn tại.
- `stack_fits` (fits_stack.py:2868) validate: không trùng lặp, file tồn tại,
  master bias/dark/flat phải là file khác nhau, `--dark-bias-subtracted` cần dark,
  các ràng buộc combine (`weighted_sigma_clip` ≥ 3 frame, percentile trong [0,1]…).
- `inspect_inputs` (fits_io.py:208, gọi tại fits_stack.py:3252): mở memmap từng
  file, bắt buộc primary HDU 2D và cùng `(H,W)`; trả về shape + header của
  frame đầu (làm khung header output).
- Sau đó: chẵn `H`/`W` bắt buộc khi register/cfa-split (fits_stack.py:3254).
- **Failure mode**: mọi vi phạm → `StackError`, CLI thoát mã 2. Không có
  fallback — đây là hợp đồng đầu vào.

### (2) Frame filters (đen/hỏng + `--filter-*`)

- `_frame_rejection_reason` (fits_stack.py:1887): đọc từng frame theo dải hàng,
  đếm finite (ngưỡng 95 %) và lấy mẫu stride để phát hiện frame hằng số toàn
  đen (truncated/dead input). Frame < 32×32 được miễn (frame test nhỏ).
  ⚠️ Phần này nằm **ngoài** các phase timer → chưa có số đo riêng.
- `--filter-fwhm/round/bkg-*` (fits_stack.py:3324–3377): gọi
  `analyze_fits_quality` mỗi frame, giữ frame trong ngưỡng; lỗi phân tích 1
  frame → giữ frame đó; lỗi toàn khối → bỏ qua filter kèm notice.
- **Failure mode & fallback**: tất cả frame bị loại → `StackError`; sigma-family
  rơi dưới 3 frame khả dụng → CLI hạ về `median` + telemetry `method_fallback`.

### (3) Auto-weight pre-pass (`--weight auto`, Siril parity P1.2)

- `_compute_auto_weights` (fits_stack.py:1725): mỗi **frame được giữ** đọc
  **center crop 50 %** mỗi chiều (giảm 4× I/O), chuẩn hoá min-max rồi
  `detect_and_refine_stars` (σ=2, threshold=3, ≤ 50 sao) → score =
  `n_stars × fwhm_score × snr_score`. Chạy ThreadPool `_cpu_worker_count()`
  (≈ 80 % số core, ≤ 24).
- Hậu xử lý robust: MAD clamp ±5, chuẩn hoá median (tổng weight ≈ N), percentile
  clip (`--weight-auto-clip`, mặc định 5 %) zero các frame yếu nhất.
- Telemetry `weights_auto` (run 412 frame): **zeroed = 21/412, clip 5 %**.
- **Failure mode**: frame chấm điểm lỗi → điểm 0 (không bao giờ abort);
  mọi score ≤ 0 → `outlier_safe_weights` trả uniform; `--quality-from` hỏng →
  chỉ fail khi KHÔNG dùng `--weight auto` (auto ghi đè file — fix P1).

### (4) IKSS normalize pre-pass (1/4 downsample, toàn khung)

- `_estimate_frame_normalization` (fits_stack.py:119): đọc **toàn khung** mỗi
  frame, sample `::4` theo cả 2 chiều (giảm 16× compute) — global, **không**
  per-tile để tránh seam nền trời; location = median, scale = 1.4826·MAD.
- Chạy **đồng thời** với giai đoạn 3 (P1.4): submit vào `ThreadPoolExecutor(1)`
  tại fits_stack.py:3385, thu kết quả ở :3441; `phase_normalize_s` đo từ lúc
  submit → lúc thu, nên khi chạy chung với weight thì hai con số bằng nhau
  (297.7 s) — **không cộng dồn** vào wall time.
- Áp dụng tại tile bằng `_apply_frame_normalization` (:182, in-place, mode
  `add/mul/addscale/mulscale` — `addscale`: `(x − loc_i)·(scl0/scl_i) + loc0`).
- Telemetry `normalize_stats` (mode addscale): run 825 frame **24.2 s**;
  run 412 frame **297.7 s** (cửa sổ trùng weight).
- **Failure mode**: frame tham chiếu suy biến (NaN loc/scl) hoặc exception →
  `norm_coeffs=None` → fallback per-tile `_normalize_aligned_tiles` (:86) kèm
  notice trên stderr.

### (5) Ước lượng registration (+ GPU batch, + CPU fallback)

- Với `--register-grbg`, `_estimate_registrations` (fits_stack.py:2006) build
  `read_green(path)`: đọc **full mosaic** → `convert_pattern_to_grbg` →
  `cosmetic_correction(σ=8, warm_fraction)` (chặn hot pixel phá phase
  correlation) → `grbg_green_superpixels` (cặp G (0,0)/(1,1) trung bình) →
  ảnh `(H/2, W/2)`.
- Frame đầu là reference (`source_map` = identity, method IDENTITY). Mỗi frame
  sau: `estimate_translation` (cfa.py:199 — high-pass + `_phase_shift` parabolic
  refine, chặn shift > 25 % khung) hoặc `estimate_similarity` (ECC, model
  `similarity`). Kết quả `RegistrationEstimate.source_map` (output→source, 2×3);
  phần tịnh tiến được **nhân 2** khi ghi vào source_map (siêu pixel → sensor).
- **Đường GPU batch** (fits_stack.py:2073–2116): bật khi model=translation +
  CUDA backend + diện tích ≥ 2 MP; batch **4 frame** (cuFFT giữ nhiều mảng
  complex cỡ full), `read_green` song song trong thread pool; phase correlation
  batch chạy `phase_translation_batch` (gpu/registration_gpu.py:95).
- **CPU fallback**: bất kỳ exception nào ở đường GPU → in
  "GPU phase registration failed …; falling back to CPU registration." rồi chạy
  per-frame trong `ThreadPoolExecutor` (≤ 8 worker — fits_stack.py:3607).
- **Số đo**: run 412 frame `phase_registration_s` = **898.4 s ≈ 2.2 s/frame**;
  run 825 (không register) = **0.0006 s** (bỏ qua hoàn toàn).
- **Failure mode**: ước lượng thất bại (không có peak tin cậy, shift > 25 %) →
  `StackError` — dừng run (không fallback frame-yếu như weight).

### (6) Backend create + adaptive sizing + tile-mb auto

- `--device auto` (mặc định CLI) → `detect_device` (device.py:29: psutil RAM +
  CuPy probe VRAM) → `create_backend` (backends.py:1287). `CudaBackend.__init__`
  (backends.py:499): probe NVRTC (C++17 patch), set pool cap =
  `min(free VRAM, 90 % total)`.
- `adaptive_config` (device.py:164): `tile_mb` = ~¼ free VRAM clamp [32, 1024]
  (CUDA) hoặc RAM/16 clamp [64, 512] (CPU); `workers` = cores − 1. Giá trị
  tường minh `--tile-mb/--workers` được tôn trọng nguyên vẹn.
- `_tile_height` (:2641) cho method streaming; `_stack_tile_shape` (:2665) cho
  method **robust/buffer** (median, WSC, linear-fit, Siril…) — dành
  `frame_count × 8 B` (CUDA) / `6 B` (CPU) cho mỗi sample buffer, chống situation
  "11 520 tile 1 hàng" từng đo ở run drizzle 412 frame.
- Cảnh báo `--tile-mb > ½ free VRAM` (fits_stack.py:3573).
- **Số đo**: `phase_setup_s` = **3.98 s** (412) / **6.07 s** (825); `dispatch`:
  device cuda, tile_mb 64, workers 31, vram_free 7041 MB.
- **Failure mode**: CUDA unavailable + `--device auto` → tiếp tục CPU (notice);
  `--device cuda` tường minh → raise. Robust method không đủ budget cho 1 pixel
  → `StackError` hướng dẫn tăng `--tile-mb`.

### (7) Per-tile: read → calibrate → cosmetic → split/remap

Vòng lặp tile (fits_stack.py:4222) duyệt grid; mỗi tile gọi generator
`aligned_frame_tiles` (:4244) — chọn 1 trong 4 đường:

| Đường | Điều kiện | Chuỗi phép tính | Backend |
|-------|-----------|-----------------|---------|
| a. **Fused GRBG batch** (:4249–4370) | CUDA + register + translation + không `--reject-saturated` + ≥ 2 MP + 1 pattern duy nhất | đọc batch (threads) → upload 1 lần → `fused_grbg_batch` (backends.py:842): calibrate → cosmetic 8-láng giềng cùng màu (median + MAD class floor, warm repair) → debayer bilinear → `map_coordinates` remap → download 1 lần | **GPU** |
| b. **Mono batch** (:4372–4429) | CUDA, không register, không cfa-split | đọc batch → `calibrate_batch` (backends.py:709) → mask saturation | **GPU** |
| c. **Cfa-split batch identity** (:4431–4554) | CUDA + cfa-split + mọi estimate là identity | đọc batch → `calibrate_batch` → `_cosmetic_gpu_batch` (cosmetic.py:129) → `split_cfa_planes` (cặp G trung bình) | **GPU** |
| d. **Generic per-frame** (`prepare`, :4556–4608) | mọi trường hợp còn lại (luôn dùng khi CPU) | `_prepare_aligned_tile` (:2137) hoặc `_prepare_aligned_planes` (:2409): đọc tile nguồn (căn chẵn theo corner map, ±2…3 px) → `calibrate_frame` (backends.py:376/:1145) → mask saturation → `_cosmetic_tile` (:1979, σ=8) → `debayer_grbg_bilinear` (cfa.py:587) hoặc `split_cfa_planes` → remap `cv2.remap` / `remap_rgb` (backends.py:790) | CPU (hoặc GPU cho calibrate/remap) |

- **No-calibration**: không có master → các tile bias/dark/flat là `None` →
  `calibrate_frame` chỉ là copy float32; **cosmetic vẫn chạy** (mục 13 hardening).
- **Số đo**: phần tile của run 825 = `done 426.25 s` − ~31 s (inspect + normalize
  + setup) ≈ **395 s cho 6 tile** ≈ 66 s/tile ≈ 0.48 s/frame-tile. Telemetry
  `gpu_pool`: ~118.9 MB pool dùng mỗi tile.
- **Failure mode**: OOM (CUDA hoặc host) → giảm đôi `chunk_rows` tối đa 4 lần
  (`oom_fallback`; telemetry ghi lại tile_mb 64→32→16 khi VRAM chỉ còn 512 MB)
  → hết lượt → **fallback CPU backend** cho toàn bộ phần còn lại (`gpu_fallback`
  / `oom_fallback`, `STACKDEV` hạ thành CPU, tile combiner được dựng lại);
  lỗi programming (StackError/ValueError/…) → raise, không retry mù quáng.

### (8) Combine (WSC / median / sigma / …)

- `_make_tile_combiner` (fits_stack.py:1404) chọn combiner theo `--combine`:

| Method | Combiner | Bộ nhớ | Ghi chú |
|--------|----------|--------|---------|
| mean / sigma-clip / winsorized-sigma (không mask) | `TileStacker` pipeline.py:161 | streaming (sum+count, `add_frame_batch` GPU; sigma-clip dùng `add_moment_batch` trên mọi device — cùng vòng moment global với CPU) | sigma-clip tinh chỉnh mean/std qua các iteration |
| median | `_MedianTileCombiner` :354 | buffer N frame/tile | `backend.median` (nanmedian) |
| weighted | `_WeightedTileCombiner` :402 | streaming | weight từ (3) |
| weighted_sigma_clip | `_WeightedSigmaClipTileCombiner` :1041 | buffer | median+MAD per-pixel → mask; survivor mean theo weight; GPU `_weighted_sigma_clip_gpu` (backends.py:230) |
| linear-fit | `_LinearFitTileCombiner` :517 | buffer | fit theo chỉ số frame |
| mad / median-sigma / percentile / gesd | `_SirilRejectionTileCombiner` :920 | buffer | Siril-exact rejection_float.c |
| sigma-clip / winsorized **+ rejection map** | `_SigmaClipRejectionTileCombiner` :1141 / `_WinsorizedRejectionTileCombiner` :1240 | buffer | host-side, ghi per-sample mask |
| min / max / sum | `_MinMaxSumTileCombiner` :1356 | streaming | fmin/fmax bỏ NaN |

- Output tile channels-last `(rows, cols, 3)`; khi ghi vào `result_map` được
  chuyển channels-first `np.moveaxis(stacked_tile, -1, 0)` (:4706).
- **Số đo**: gộp chung vòng tile (mục 7). Run 412 dùng `weighted_sigma_clip`
  (method ghi trong telemetry `phases`).
- **Failure mode**: shape/dtype lệch → `StackError` (`_validate_combiner_frame`
  :306); NaN loại bởi `isfinite`; pixel không còn mẫu sống sót → NaN hợp lệ
  (được đánh dấu never-sampled ở mục 9).

### (9) Rejection-map sidecar + FITS

- `--rejection-map <stem>`: `AtomicMemmap` uint8 `(N, H, W)` bên cạnh output
  (fits_stack.py:4127–4158, dọn sạch khi lỗi). Mỗi band tile ghi
  `mask_map[:, y0:y1, x0:x1]` (:4674) rồi `flush()`.
- Khi `--drizzle` mà sidecar đã tồn tại → **đọc-only** (không ghi đè) để loại
  mẫu bị reject khỏi kernel drizzle (:4469 trong `_drizzle_tile`).
- Sau khi stack xong: `_prepare_rejection_map_fits` (:1659) gộp per-frame mask
  thành plane `(3,H,W)`/`(H,W)` float32 (1 = có sample bị reject, 0 = sampled
  sạch, NaN = never-sampled — suy từ chính stack output); `_write_rejection_map_fits`
  (:1703) ghi `<stem>_rej.fits` kèm card `REJMAP/REJN/REJPCT/MODE`.
- **Failure mode**: path trùng input/output → `StackError`; ghi FITS lỗi →
  `StackError` nhưng **sau khi** output chính đã publish (an toàn).

### (10) Drizzle

- `_drizzle_tile` (fits_stack.py:1478): cho mỗi frame, tính vùng nguồn tại
  offset dither tự nhiên từ `source_map` (margin `⌈pixfrac/2⌉+1`), đi qua
  `_prepare_aligned_tile` (register_grbg=True), zero các sample bị reject (từ
  sidecar/FITS mask) thành NaN, rồi `DrizzleResampler._drizzle_frame` (kernel
  square) scatter lên block output float64. Block khớp keo theo công thức
  toàn cục `floor(u·scale + 0.5)`.
- Budget tile riêng: `drizzle_budget = tile_mb·2//5` (:3656) vì block output
  scale² tốn thêm.
- Header: `DRIZZLE/DRIZSC/DRZPFR` + HISTORY.
- **Failure mode**: không `--register-grbg` hoặc trùng `--cfa-split` → chặn ở
  validate (:3027); pixel không có drop nào chạm → NaN (đúng semantics).

### (11) Checkpoint / resume

- `_checkpoint_paths` (:2717): 3 file bên cạnh output, hash SHA-256(path)
  20 ký tự: `.work.dat` (accumulator memmap), `.checkpoint.json` (trạng thái),
  `.staged.fits` (bản staged).
- `_checkpoint_config` (:2737): fingerprint (path + size + mtime_ns) của toàn bộ
  input + master + mọi tham số → `config_hash`; đổi 1 input/tham số là resume bị
  chặn (an toàn).
- `_write_checkpoint` (:2795) **sau mỗi tile**: ghi tmp + `fsync` + `os.replace`
  (atomic). `_load_checkpoint` (:2824) xác thực version/hash/size → resume bỏ
  qua tile đã xong ("Resuming from tile k/N").
- Precheck dung lượng đĩa (:4042–4059): work + staged (+ mask nếu có).
- **Số đo**: thư mục acceptance còn `work.dat` 398 MB (run 412) và 99.5 MB —
  đúng cỡ `prod(output_shape) × 4 B`.
- **Failure mode**: thiếu checkpoint khi `--resume` → `StackError`; hash lệch →
  `StackError` hướng dẫn `--overwrite`; khi chạy mới mà còn sidecar cũ → yêu
  cầu `--overwrite`.

### (12) Final write + header cards

- `result_map` (memmap float32, chính là `work.dat`) flush; đọc lại để ghi
  `fits.PrimaryHDU(data, header).writeto(staged, overwrite=True, checksum=True)`
  (:4867); publish bằng `os.replace` (khi `--overwrite`) hoặc `os.link` +
  `unlink` (hard-link atomically, :4881–4892).
- Header cards chính (fits_stack.py:3712–4002): `NSTACK/NFRAMES/NCOMBINE`,
  `STACKMTH` (hoặc `DRIZZLE`), `STACKDEV` (CUDA→CPU khi fallback),
  **`BIASCOR/DARKCOR/FLATCOR` = presence của master** (:3754–3756 — flow
  no-calibration giữ cả 3 = False), `TOTALEXP` (tổng EXPTIME, kiểm tra khớp
  exposure giữa các frame), card method (`SIGLOW/SIGHIGH/SIGITER`, `WINSOR…`,
  `WHTSRC/WHCLIP/WHTFILE`, `fromSCLIP`, `LINSIG`, `PCTLOW/HIGH`), `SATREJ/SATPIX`,
  `COSMWARM`, `CFASPLIT/COLORORD/DEBAYER`, `REGMETH/REGMODEL/REGMAP` +
  HISTORY `REGFILE nnnn` và `REG nnnn method/dx/dy/response/map` cho từng frame,
  `DRIZZLE/DRIZSC/DRZPFR`.
- **Failure mode**: lỗi ghi staged → `StackError`; output xuất hiện trong lúc
  chạy → từ chối thay ("Output appeared during processing").

### (13) Chuỗi post-process (CLI, sau stack)

Trong `cli.py:672–702`, ngay sau `stack_fits`, theo thứ tự:

1. `--star-recovery` (cần `--cfa-split`): `recover_suppressed_stars` — blend
   excess frame thứ hai vào master nơi vượt robust noise (chống AI star
   suppression ăn mất sao Seestar LP).
2. `--palette SHO/HOO/FORAXX` (cần `--cfa-split`): `_apply_palette_to_fits_file`
   → `narrowband.map_planes`, giữ nguyên provenance header, stamp `PALETTE`.
3. `--star-removal stars|stars-map`: `_apply_star_removal_to_fits_file` →
   `star_removal.remove_stars` (detect + subtract PSF), ghi đè output
   (+ `<out>_stars.fits`).

Riêng lệnh `postprocess` chạy `process_background_and_noise` (ABE background +
denoise) trước khi star-removal.

- **Failure mode**: layout plane sai (không phải `(3,H,W)`) → `StackError` kèm
  gợi ý "did you stack with --cfa-split?".

### (14) Telemetry events list

`_telemetry` (fits_stack.py:1829) append 1 dòng JSON vào
`<output_dir>/.astrostack-telemetry.jsonl`, kèm `ts` UTC; **best-effort** (mọi
exception bị nuốt — telemetry không bao giờ làm hỏng run). Các sự kiện:

| Event | Khi nào | Trường chính |
|-------|---------|--------------|
| `frames_rejected` | mục (2) loại frame đen/hỏng | count, reasons (≤ 20) |
| `weights_auto` | xong mục (3) | n_frames, zeroed, clip_percentile, scores[] |
| `normalize_stats` | xong mục (4) | mode, n_frames, locations[≤32], scales[≤32] |
| `method_fallback` | combine bị hạ (mục 2) | requested, used, frames |
| `phases` | trước dispatch (sau mục 5) | n_frames, method, device, phase_inspect/filter/weights/normalize/registration/setup_s |
| `dispatch` | bắt đầu vòng tile | device, tile_mb, workers, vram_free_mb |
| `gpu_pool` | mỗi tile qua `pool_guard` (gpu/__init__.py:414) | tile, label, used_mb, freed |
| `oom_fallback` | OOM giảm chunk hoặc fallback CPU | attempt, tile_mb, device |
| `gpu_fallback` | lỗi CUDA không phải OOM → CPU | attempt, tile_mb, device |
| `wsc` | xong stack `weighted_sigma_clip` | rejected_fraction, n_frames |
| `done` | publish output xong | elapsed_s |

## Hiện trạng hiệu năng

Xếp hạng nút cổ chai theo số đo thật (run 412 frame NGC7293,
`--register-grbg --combine weighted_sigma_clip --weight auto`, CUDA; và run 825
frame `sigma-clip` không register):

| Hạng | Giai đoạn | Số đo | Chiếm | Ghi chú |
|------|-----------|-------|-------|---------|
| 1 | **Registration pre-pass** | **898.4 s** (412 frame ≈ 2.2 s/frame) | ≈ 87 % wall của run có register | GPU batch (4 frame/batch) đã bật, nhưng bị **đói**: mỗi frame vẫn phải `read_green` trên CPU — đọc full mosaic + `cosmetic_correction` (nanmedian 8 láng giềng) + superpixel. Phase correlation thực sự chỉ chiếm phần nhỏ; 2.2 s/frame là giá của cosmetic + I/O CPU |
| 2 | **Auto-weight pre-pass** | **297.7 s** (≈ 0.72 s/frame) | lớn thứ hai | star detection trên CPU trên center crop; đã chạy **đồng thời** với normalize (P1.4) nên không cộng dồn |
| 3 | **Normalize pre-pass** | 297.7 s (412, đồng thời) / **24.2 s** (825 ≈ 0.03 s/frame) | ẩn dưới weight | standalone chỉ ~12 s nếu 412 frame — chạy riêng thì rẻ; số 297.7 s là cửa sổ wall trùng weight, **không** phải chi phí cộng thêm |
| 4 | **Vòng tile (7+8+9)** | ≈ **395 s** của `done` 426.25 s (825 frame, 6 tile ≈ 66 s/tile ≈ 0.48 s/frame-tile) | ≈ 93 % wall run không register | read NVMe + calibrate (no-op khi không master) + cosmetic + debayer/split + sigma-clip accumulate; `gpu_pool` ~119 MB/tile |
| 5 | Setup (backend probe + sizing) | **3.98 s** (412) / **6.07 s** (825) | nhỏ | một lần duy nhất |
| 6 | Inspect + filters | **0.21–0.42 s** / **0.0 s** | không đáng kể | — |

Bằng chứng fallback trong telemetry: 2 dispatch đầu (VRAM free chỉ 512 MB) gây
`oom_fallback` liên tiếp **tile_mb 64 → 32 → 16**; sau khi VRAM rảnh (7041 MB)
không còn OOM nào. Tổng `done` ghi nhận: 1029.6 s (412 frame, có register) và
**426.25 s** (825 frame, không register).

Nhận xét quan trọng: nếu loại registration (898 s), run 412 frame còn
~130 s ≈ chi phí tile + weight — tức **tối ưu registration là thắng lớn nhất**,
đúng như ghi trong kế hoạch dưới đây.

## Kế hoạch tối ưu

1. **Registration GPU batch = thắng lớn nhất** (mục 5):
   - Bỏ/kéo `cosmetic_correction` ra khỏi `read_green` trên CPU: chạy cosmetic
     trong đường GPU (đã có `_cosmetic_gpu_batch` / kernel fused) hoặc chỉ
     cosmetic trên ảnh superpixel G sau khi xuống GPU — tiết kiệm ~1–2 s/frame
     → 898 s có thể xuống dải 100–200 s (chỉ còn I/O đọc full mosaic).
   - Prefetch: đọc batch k+1 (threads) trong khi GPU chạy batch k (hiện chạy
     tuần tự đọc → GPU).
   - Batch size 4 cố định → lấy từ `recommended_batch_size` theo VRAM thật.
   - Cache `_READ_TILE_CACHE` (đã có, fits_stack.py:70) cho các vùng đè nhau.
2. **WSC streaming** (mục 8): `weighted_sigma_clip` hiện buffer cả cube
   `N × tile` (+mask) → `_stack_tile_shape` phải co tile theo `frame_count` →
   nhiều tile nhỏ, nhiều lần mở file. Chuyển sang 2 lượt streaming per tile
   (lượt 1: median/MAD moments; lượt 2: accumulate survivor theo weight) hoặc
   dùng thống kê Welford để bỏ buffer → tile to hơn, ít re-read, ít pressure
   RAM/VRAM (đặc biệt với 825–1500 frame).
3. **Recovery in-tile** (mục 13): `--star-recovery` hiện **đọc lại toàn bộ
   dataset** sau khi stack xong. Trong vòng tile đã có mọi frame tile đi qua —
   bắt `second-max` per pixel trong lúc stream (một mảng phụ kênh-last) và
   blend ngay khi ghi tile → tiết kiệm một lượt đọc full dataset (~400 s cỡ run
   825).
4. Phụ: auto-weight sang GPU (star detect batch); bấm giờ cho pass
   frame-rejection (hiện ngoài phase timer); đo riêng giai đoạn tile bằng 1 sự
   kiện `phase_tiles_s` để bảng trên không phải suy từ `done`.

## Phụ lục A — Danh sách sự kiện telemetry

Xem bảng ở mục (14). File log: `.astrostack-telemetry.jsonl` nằm **cạnh file
output** (không phải cwd), mỗi run append thêm.

## Phụ lục B — Nguồn số liệu

- `reports/acceptance_825/.astrostack-telemetry.jsonl` — 90+ sự kiện;
  các con số trích: `phases` (412 frame: inspect 0.2058 s, weights 297.725 s,
  normalize 297.729 s, registration 898.364 s, setup 3.981 s; 825 frame:
  inspect 0.4244 s, normalize 24.2327 s, registration 0.0006 s, setup 6.0718 s),
  `weights_auto` (412 frame, zeroed 21, clip 5 %), `normalize_stats`
  (addscale, 825 frame), `dispatch` (cuda, tile_mb 64, workers 31,
  vram 7041/512 MB), `oom_fallback` (tile_mb 32 rồi 16), `gpu_pool`
  (~118.9 MB/tile), `done` (1029.592 s; 395.159 s; 396.45 s; 426.251 s).
- `reports/acceptance_825/run_v10_stdout.log` — 411 dòng "Registration …
  (PHASE)" cho 412 frame (reference + 411 moving).
- Mã nguồn: `src/astrostack/fits_stack.py`, `backends.py`, `device.py`,
  `cli.py`, `fits_io.py`, `cosmetic.py`, `cfa.py`, `pipeline.py`,
  `gpu/registration_gpu.py`, `gpu/__init__.py` (pool_guard).
