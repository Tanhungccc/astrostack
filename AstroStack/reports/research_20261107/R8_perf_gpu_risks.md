# R8 — Risk audit: hiệu năng / GPU / out-of-core / resume (AI3 red-team)

READ-ONLY. Không chạy GPU/tests. Nguồn: code hiện tại + `reports/perf_cpu_gpu/*`,
`reports/reg_bottleneck/`, `reports/acceptance_825/`, `reports/research_20261106/`
(các 05, 18, 35, 37, 39), `BUILD_PLAN_FROM_SCRATCH.md` (plan v5 §3).

---

## 1. Silent fallback / pool OOM / memory leak (`src/astrostack/gpu/`, `fits_stack.py`, `perf/`)

### 1.1 Trạng thái hiện tại (chấm)

| Cơ chế | Vị trí | Kết luận |
|---|---|---|
| Import-time pool cap | `gpu/__init__.py:296-304` | `estimate_memory_cap_bytes` (L109-120) = min(90% total, tile_estimate+256MB headroom) → cap ~512 MiB lúc import. `CudaBackend.__init__` re-tune về min(free, 90% total) (`backends.py:582-591`). |
| Nâng cap khi registration cần | `registration_gpu.py:307-320` `_raise_pool_cap_if_small` | nâng lên floor 3 GiB (L316); `except Exception: pass` (L319) — chỉ nuốt khi không query được, không gây hại nhưng không notice. |
| Drain sau prepass | `fits_stack.py:4845-4854` | `free_all_blocks()` sau registration pre-pass (comment ghi rõ đã quan sát `available_memory()=91MB` sau 150-frame prepass). |
| Drain theo tile | `fits_stack.py:6539-6541` `pool_guard` | drain nếu >90% cap và có tăng trưởng (`gpu/__init__.py:545-571`). |
| OOM halving | `fits_stack.py:6721-6756` | `_OOM_MAX_HALVINGS=4` (L2183); in stderr + telemetry `oom_fallback` per attempt (L6748-6755). |
| GPU→CPU fallback loud | `fits_stack.py:6757-6808` | in stderr "CUDA out of memory; falling back to CPU..." (L6759-6765) + telemetry `gpu_fallback`/`oom_fallback`; rebuild combiner CPU + `STACKDEV=CPU`. |
| GPU registration fail → CPU | `fits_stack.py:2528-2534` | print loud "GPU phase registration failed ... falling back to CPU registration". |
| Phone kernel fail → host cv2 | `warp_kernels.py:206-237` + `fits_stack.py:5935-5974` | memoize fail; telemetry `cpu_cv2_fallback` reason `nvrtc_compile_failed`; host Keys chain. Loud. |
| GUI pipeline GPU→CPU | `integration/pipeline.py:296-302, 350-361` | `logger.warning` rồi fallback CPU — **không phải stderr-loud** nhưng có log (chấp nhận được trên GUI). |
| `ASTROSTACK_GPU=0` | `fits_stack.py:4698-4708` | print loud "running the CPU backend". |
| `--device auto` + `BackendError` | `fits_stack.py:4710-4721` | print loud "CUDA backend unavailable; continuing on CPU". |

**Không tìm thấy silent fallback nào ở đường chính CLI stack**; doctrine 5 được giữ
(ngoại lệ: GUI pipeline dùng `logger.warning`, và `_raise_pool_cap_if_small` nuốt
exception khi query pool).

### 1.2 Rủi ro thực

1. **R1.2-1 (medium) — Pool starvation giữa các tile làm suy thoái batch sizing trong
   cùng một run.** CuPy giữ block trong pool đến cap; `memGetInfo` thấy free giảm dần
   → `recommended_batch_size` (`backends.py:643-672`, budget = min(free, cap)/6 ≤192MB),
   `_prep_chunk_size` (`registration_gpu.py:323-337`, 40% free), `registration_batch_size`
   (L236-259) đều co lại khi pool đầy → số H2D/D2H chuyến tăng, vòng tile chậm dần.
   Docstring `backends.py:644-651` tự thừa nhận "batch partitions can vary run-to-run".
   Với 825-frame (nhiều tile, nhiều batch) đây là nguồn trôi hiệu năng khó bắt.
2. **R1.2-2 (medium) — `available_memory() // 2` clamp trong tile sizing** (`fits_stack.py:3274, 3312`): tile geometry tính một lần trước vòng lặp (L5692), nên không đổi giữa run; nhưng giá trị phụ thuộc free VRAM *tại thời điểm đó* → cùng input, hai lần chạy ra `rows_per_tile` khác nhau → checkpoint hash khác (xem §3.2).
3. **R1.2-3 (low) — không có leak rõ rệt trong vòng lặp chính.** `rgb_dev`/`warped_dev`
   được `del` (L5933, 5982-5993); `processed` là numpy host; `ThreadPoolExecutor` được tạo
   lại mỗi batch mỗi tile (L5851-5862, 6038-6048) — không phải leak nhưng có chi phí tạo
   pool (10-50ms × số tile × số batch) + mở/đóng FITS mỗi tile mỗi frame
   (`fits_io.py:79-98` `read_tile` mở file mới mỗi lần).
4. **R1.2-4 (low) — `_probe_cupy_kernel` chạy lại mỗi process** (`gpu/__init__.py:167-238`): compile kernel + FP-header probe; có cache disk (CUPY_CACHE_DIR) nên chỉ lần đầu; nếu fail → toàn bộ GPU tắt với lý do rõ.

---

## 2. Fused warp+combine (NVRTC) — ổn định với tile / 825-frame

Kernel: `warp_kernels.py:76-181` (`fused_warp_rgb`). Block (32,8)=256 thread; loop frame
trong kernel; không smem; Keys cubic a=-0.75; per-tap `BORDER_CONSTANT`; finite-mask
numerator/denominator; `den > 0`; NaN khi ngoài [0,Ws-1].

- Occupancy (tài liệu): `research_20261106/35_block3_integration.md:201-206` — 32-40 regs
  → 6 blocks/SM = 1536 threads ≈ 75%; `39_pr1_implementation_card.md:225-226` — PR1 nhẹ
  hơn (28-36 regs) → 8 blocks = 2048 threads ≈ full occupancy trên sm_120 (RTX 5060).
  Không smem tile; L2 reuse cho 16-tap gather.

### Rủi ro

1. **R2-1 (medium) — D2H copy toàn batch mỗi tile là chi phí ẩn.** `processed = cp.asnumpy(warped_dev)` (L5932) copy `(B,Ho,Wo,3)` fp32 về host, rồi `tile_stacker.run` (CPU hoặc GPU) nhận frame host. Với B=8, tile đầy đủ 3840×2160 → 795MB/tile H2D+D2H; ở 825-frame, tổng throughput băng thông PCIe này có thể lấn "combine ≥2× gate".
2. **R2-2 (medium) — Giới hạn model:** `warp_eligible` yêu cầu `registration_model=="translation"`, không `reject_saturated`, không `cfa_split`, không `drizzle`, không `normalize`, không sentinel, không mask_generating, ≥2MP, 1 pattern (L5621-5630). Similarity/rotation → rơi về host cv2 hoặc semi-fused; không crash nhưng mất lợi ích.
3. **R2-3 (low) — NaN/Inf đầu vào:** calibration (flat division L942-947) có thể sinh NaN; kernel bỏ qua tap không finite (L169-171); nếu mọi tap không finite → NaN đúng như CPU (`weights > 0` rule). Đã có parity test (`tests/test_fused_warp_parity.py`).
4. **R2-4 (low-medium) — Bit-exactness phụ thuộc phần cứng.** Map math dùng `__fadd_rn`/`__fmul_rn` (không FMA) để khớp host; weights dùng `__fmaf_rn`. Parity chính xác từng bit đã pin trên sm_120; trên arch khác (PC desktop, trước/sau Blackwell) kết quả có thể lệch 1 ulp — parity gate "≤1e-5 rel" vẫn đạt, nhưng đừng hứa bit-identical cross-arch.
5. **R2-5 (low) — Pre-gate VRAM opt_wmean:** `_warp_buffer_projected_bytes` (=6×4×3×N×rows×cols, L2143-2150) so với 0.8×free (L5732-5763): nếu vượt → halve chunk_rows một lần, vượt nữa → tắt warp cho cả run (latch). Với 825-frame tile lớn, nguy cơ bị latch-off giữa chừng là thật → telemetry `warp_device_buffer_overflow`.
6. **R2-6 (low) — Register spill:** `keys_w` inline + `#pragma unroll` 16 tap; nếu trình biên dịch spill (>40 regs) → occupancy tụt, chỉ mất perf không mất đúng.

---

## 3. Out-of-core: tile auto vs RAM 15.3GB/VRAM 8GB; checkpoint/resume

### 3.1 Tile sizing

- CLI default (`--tile-mb` None) → `adaptive_config().recommended_tile_mb` = `optimal_tile_mb`
  = free VRAM//4, clamp [32,1024] (`device.py:97-125`). Máy này free ~7GB → **1024 MiB**.
- `--tile-mb auto` → `calculate_optimal_tile_size` (`device.py:217-265`): 90% free / Σ
  stage weights (wsc/sigma/median 2×, cfa 2×, register 1×, drizzle 16×), clamp [64,2048].
- Robust combiner: `pixels = budget/(N×8×ch)` (`fits_stack.py:3319-3332`). Với 64 MiB &
  825-frame & 3ch → ~3390 px → tile ~1-14 hàng → **hàng nghìn tile**, mỗi tile đọc lại
  toàn bộ frame (open/seek FITS) — đúng vấn đề lịch sử "11,520 one-row tiles" (comment
  L3314-3318). Với 1024 MiB auto: ~54.2k px → 14×3840 → ~154 tile: chấp nhận được.
- **Kết luận:** auto trên GPU ổn; nguy cơ nằm ở (a) người dùng giữ `--tile-mb 64` cũ
  với robust combiner; (b) `--tile-mb auto` chạy trước khi backend biết free (dùng
  `free_memory_mb` fresh — ổn).
- **RAM 15.3GB:** với `--dynamicile-mb` 2048 MiB, host-side frame cube = N×tile_area×8B;
  412f → ~1.0GB; CPU fallback giữ geometry đó cũng vừa RAM. Không có rủi ro RAM lớn.

### 3.2 Checkpoint / resume — **có thật sự resume từ giữa không?**

Có, ở mức **tile hoàn chỉnh**:
- `_write_checkpoint` sau mỗi tile (L6816-6821) ghi `completed_tiles` + `saturation_pixels`;
  `_load_checkpoint` (L3626-3667) kiểm tra `config_hash`, `work_size` (byte exact), range
  tile. `--resume` skip tile ≤ completed (L5703-5704), `_assert_tile_ownership` (L5705).
- Bị kill **giữa tile** → tile đó chạy lại toàn bộ (không resume nội-tile). Đây là thiết
  kế hợp lý, nhưng cần biết: với tile lớn (1024 MiB) và 825-frame, thời gian một tile có
  thể tính bằng phút → mất nhiều hơn mức "resume nhanh" kỳ vọng.
- Registration được cache riêng (`_load_registration_cache` L3418-3470) → resume không cần
  chạy lại registration nếu fingerprint khớp.

**Rủi ro:**
1. **R3-1 (medium) — Resume nhạy với free VRAM:** hash gồm `rows_per_tile`/`columns_per_tile`/`backend.name` (L3558-3560). Vì geometry được suy từ free VRAM lúc chạy, nếu lần 2 free khác (ứng dụng khác đang chiếm, hay auto đổi cuda→cpu vì probe fail) → `Checkpoint inputs or processing settings differ` → từ chối resume (L3646-3650). Đúng về an toàn, nhưng UX trên máy đa nhiệm là "không resume được".
2. **R3-2 (low) — Sentinel cần `.sentinel.dat` còn nguyên** (L5552-5576): nếu file thiếu
   / sai size → StackError yêu cầu `--overwrite`. Nếu sentinel bật ở run cũ nhưng tắt ở
   run mới → hash khác (sentinel trong hash, L3588-3592) → không resume. Đúng, nhưng cần
   biết để không hứa "resume chung" khi đổi cờ.
3. **R3-3 (low) — `work.dat` dùng `np.memmap` mode "r+"**; không có fsync/atomic cho
   data (chỉ JSON state là atomic temp+replace, L3610-3617). Mất điện giữa chừng có thể
   để vài tile cuối dirty — nhưng vì resume skip theo `completed_tiles` (ghi sau khi tile
   hoàn tất và `result_map.flush()` L6718), vùng dirty không được đọc lại → an toàn.

---

## 4. Open issue: stack CPU registration ~30× (16.4s vs 0.53s/frame)

Bằng chứng đo được (PROFILE_REGISTRATION.md, cùng 50 frame thật 3840×2160 GRBG):

| path | s/frame |
|---|---|
| Direct `_estimate_registrations` w1 | 1.662 (cold) / 1.617 (warm) |
| Pipeline (probe, w8) | 1.734 (+7%) |
| Pipeline CLI `--device cpu` | 1.947 (+20%) |
| GPU (batched) | 0.151 (13×) |
| Lịch sử 11-05 CPU (opt_wmean) | 9.98 – 18.26 |

Decompose (cùng 50 frame): read 0.022 | convert ~0 | **cosmetic 1.589 (96.4%)** |
superpixel 0.004 | prepare_phase 0.0002 | hierarchical FFT 0.034 (2.0%).

**Kết luận đọc-code + telemetry:**
- **FFT phase correlation KHÔNG phải nguyên nhân** (0.034s/frame; theory 0.03-0.1s).
- **Không phải GIL hay threads oversubscription:** 4 worker (`_REGISTRATION_CPU_MAX_WORKERS=4` L248) × BLAS=1 (cli.py L12-17; OMP=1 L1013; NUMBA cap L1016). Probe w8 đã test env=31 vs 1 vs unset → khác biệt không đáng kể.
- **Chi phí vượt trội là hot/warm-pixel cosmetic repair** (median 8-neighbour + class MAD floors trên 8.29MP/frame, `cosmetic_correction` sigma=8) — chạy 1 lần trong registration + lặp lại mỗi tile trong combine (safety net, L2405-2409).
- **Các run 10-18s/frame hôm 11-05 không tái hiện:** ứng viên (theo PROFILE §3): tải hệ thống đồng thời (chạy ngay sau CUDA+fallback), cold page-cache, hoặc code state cũ đã được sửa. Không thấy instrumentation bug (`done.elapsed_s` loại trừ registration).
- **"0.53s" so với "16.4s"** là so GPU vs CPU cũ — sai số hiện tại là 0.151 vs 1.95 (13×), không phải 30×.

Hướng đề xuất (không chạy): GPU đã giải quyết (0.151s/frame). Cho CPU-only: vector hóa
cosmetic bằng sorting-network (giống `_SORT8`/`_SORT4` device) hoặc giảm resolution
prepass; không nên tối ưu FFT.

---

## 5. psf_fdr GPU hóa — chi phí port

Vị trí: `faint_detection.py` (262 dòng, thuần numpy/scipy) gọi từ
`star_recovery.py:1126-1137` (`_zmf_planes` → `mesh_background` + `_local_noise_map` +
`psf_matched_significance`), chạy 1 lần/master (3 plane + shared).

Cấu trúc chi phí:
- `mesh_background` (L110-162): vòng Python qua cell (60×34 ≈ 2040 cell cho 3840×2160),
  mỗi cell median/MAD kappa-sigma clip (≤10 vòng lặp), `_nan_median_filter` double-loop
  (L79-94), `_fill_nan_nearest` (EDT), `map_coordinates` bicubic toàn ảnh.
- `psf_matched_significance` (L165-194): 2× `signal.convolve2d` float64 full-res (8.3MP)
  với kernel 9×9 → phần tốn nhất (≈ 2×8.3M×81 flops ×4 lần gọi).
- `_local_noise_map` (star_recovery L286-298): 2× `median_filter` size 15 full-res.
- `fdr_threshold`/`_decimate_candidates`: vòng nhỏ trên số candidate — giữ host.

**Ước tính port — KHÔNG phải full rewrite:**
- Map trực tiếp: `convolve2d` → `cupyx.scipy.signal.convolve2d` (hoặc FFT conv qua
  `cp.fft.rfft2`); `median_filter` → `cupyx.scipy.ndimage.median_filter`;
  `map_coordinates(order=3, prefilter=True)` → `cupyx.scipy.ndimage.map_coordinates`.
  Đây là 3 kernel nóng, ~90% thời gian.
- Cell loops: giữ host (chỉ 2040 cell, rẻ) hoặc vector hóa cố định số vòng lặp (mất
  early-exit) — không bắt buộc.
- Phần còn lại (FDR, decimation, compactness, elongation) giữ numpy.
- Chi phí: ~1 module mới `gpu/faint_detection_gpu.py` (port 3 hàm + parity test so scipy,
  tolerance ~1e-4) + hook `detect_mode=="psf_fdr"` ở `_zmf_planes`. Ước 0.5-1.5 ngày
  dev, không phải "chiến dịch".
- Lưu ý: **đã đo "no gain" về chất lượng** (37_build_order_core_map.md:29 — wall +26min/150f, ring 0.936≈0.934) và claim "40 min/150f" là UNVERIFIED (05_perf_rtx5060.md:60). Port chỉ có giá trị nếu mục tiêu là giảm wall-time, không phải SNR.

---

## 6. Rủi ro timing tổng thể (412f 1029s→250-350s; 825f 426s→~150s)

Tham chiếu: `BASELINE_2026-11-06.md` + `FLIGHT_RECORDER.md` (7 runs).

| Mảnh | Số liệu | Ghi chú |
|---|---|---|
| 825f sigma-clip combine+write | 426.3s | reg cache hit (~0.001s) — combine là mục tiêu chính |
| 412f w_sigma_clip | reg 898-998s + normalize 297-318s + combine 1305s | chạy trong thời kỳ GPU-fallback; reg/normalize đều CPU |
| 150f w_sigma_clip | 73-340s reg | biến động lớn |
| 50f GPU clean | reg 7.6-7.8s (0.151/frame) + combine ~36s = 44s | tái hiện 2 lần |

**Những chỗ dễ vỡ nhất:**
1. **R6-1 (high) — OOM halving burst rồi fallback CPU giữa chừng** (đã xảy ra ở Run 2
   flight recorder: halve 64→32→16 nhiều lần rồi abort). Khi đó toàn bộ phần còn lại
   chạy CPU với tile geometry tính cho GPU → ước lượng 150-350s vỡ. Giảm thiểu: check
   free VRAM trước `--tile-mb` (đã có warning L4744-4751); dùng batch nhỏ hơn, không để
   pool cạn; cân nhắc telemetry threshold để cảnh báo sớm.
2. **R6-2 (high) — Tile count bùng nổ với robust combiner** nếu tile nhỏ (64 MiB cổ):
   combine 1305s (412f) có thể bị chi phối bởi per-tile-per-frame remap + open FITS chứ
   không phải phép tính. Auto 1024 MiB hiện tại đã giảm, nhưng `--tile-mb auto` (2048)
   tốt hơn nữa cho robust.
3. **R6-3 (medium) — Registration chưa cache ở lần chạy đầu:** 412f reg 898-998s nếu rơi
   CPU (fallback hoặc `--device cpu`). GPU fast path hiện 0.151s/frame → 412f ≈ 62s; sau
   đó cache JSON cho các lần sau. Nếu lần benchmark "1029s" là cuda + reg cache hit, phần
   reg đã tối ưu.
4. **R6-4 (medium) — Normalize 297s (412f) chưa GPU hóa:** `quality_gpu.py` đã có
   (assess_images_gpu), nhưng normalize phase hiện ở CPU → chiếm ~20-30% mục tiêu.
5. **R6-5 (medium) — Warp eligible bị chặn do `normalize != none`** (L5633-5634): nếu
   run mặc định bật normalize (E25), fused warp tắt → remap host cv2 → mất 2-4× combine.
6. **R6-6 (low) — WDDM + iGPU/driver jitter:** đã có semi-fused band + 1 launch/(tile,batch) để giảm jitter (warp_kernels.py:30-32); trên laptop 5060 (115W) thermal throttle có thể làm trôi số đo reproducible.

**Khuyến nghị thứ tự (read-only, không thực thi):** (1) pin `--tile-mb auto` (2048)
cho robust; (2) đo lại 412f với GPU reg + cache; (3) GPU hóa normalize trước psf_fdr;
(4) mở rộng warp_eligible cho normalize (hoặc chấp nhận host remap); (5) psf_fdr port chỉ
khi cần wall-time (no quality gain); (6) xem xét resume mức nội-tile nếu tile 2048 MiB
làm thời gian một tile quá dài.

---

## 7. File map

- `src/astrostack/gpu/__init__.py` — adaptive_backend, pool cap, pool_guard, probe.
- `src/astrostack/gpu/registration_gpu.py` — `_raise_pool_cap_if_small` (307), batch prep, cosmetic sorting-network.
- `src/astrostack/gpu/warp_kernels.py` — `_FUSED_WARP_CUDA` (76), memoize compile.
- `src/astrostack/backends.py` — `CudaBackend` memory limit (560-613), `recommended_batch_size` (643), `fused_grbg_prep_batch` (902), `warp_device_batch` (1025).
- `src/astrostack/fits_stack.py` — warp_eligible (5621), warp pre-gate (5732), OOM halving (6721), fallback (6757), checkpoint (3340-3667, 5307-5576), tile sizing (3259-3332), registration (2385-2581), `_warp_buffer_projected_bytes` (2143).
- `src/astrostack/fits_io.py` — `read_tile` (79).
- `src/astrostack/faint_detection.py` — mesh_background (110), psf_matched_significance (165), fdr_threshold (197).
- `src/astrostack/star_recovery.py` — `_zmf_planes` (431), `_detect_star_candidates_psf_fdr` (490), `_local_noise_map` (286).
- `reports/perf_cpu_gpu/PROFILE_REGISTRATION.md`, `BASELINE_2026-11-06.md`, `reports/acceptance_825/FLIGHT_RECORDER.md`.
