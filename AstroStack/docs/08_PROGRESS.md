# PROGRESS — Nhật ký tiến trình AstroStack

> **Quy ước (user directive 2026-11-04):** mọi phiên làm việc PHẢI cập nhật file này —
> thêm dòng vào bảng dưới khi bắt đầu việc mới và đánh dấu xong khi hoàn tất.
> Định dạng: `YYYY-MM-DD | mô tả | trạng thái | commit/ghi chú`.

## Lịch sử phiên

| Ngày | Công việc | Trạng thái | Ghi chú |
|---|---|---|---|
| 2026-11-04 | P1.2 `--weight auto` (star-count×FWHM×SNR, robust normalize + MAD clamp + percentile clip; WHTSRC=AUTO; telemetry) | ✅ DONE | tests/test_combine_methods.py +8 |
| 2026-11-04 | GPU hardening: probe FP-header + NVRTC patch (--std=c++17 + CUB-FP-disable) + BackendError guard + test skip helper | ✅ DONE | commit `1dcf3f0` |
| 2026-11-04 | Tile-ownership assertion `_assert_tile_ownership` + AtomicMemmap close-fix/cleanup_on_error + tests | ✅ DONE | commit `77833bb` |
| 2026-11-04 | **GPU UNLOCKED** — nvidia pip CUDA 12.9 + cupy-cuda12x; cuda_runtime/include preferred | ✅ DONE | commit `12162bd`; suite 482 pass |
| 2026-11-04 | **GESD Siril-exact** (`--combine gesd`, Student-t critical values, delete old simplified combiner) | ✅ DONE | commit `c2dd7a5`; suite 490 pass |
| 2026-11-04 | Reorganize docs/ into tree (00-07 + archive) + PROGRESS.md | ✅ DONE | trong commit docs |
| 2026-11-04 | **Wave 3 DONE**: wire orphan modules (ghost/transient/wavelet/patch-mae/deblend-PAIS/lucky/RL-TV) + weighted_sigma_clip CLI + rejection maps + drizzle CLI | ✅ DONE | commit `dc2f953`; suite **526 pass/0 fail** |
| 2026-11-04 | **P1.1 IKSS full-image normalize DONE** (`--normalize` dùng per-frame global location/scale 1/4-downsample; fallback per-tile; telemetry normalize_stats; WSC/sigma-clip phối hợp an toàn) | ✅ DONE | 532 pass/0 fail |
| 2026-11-04 | Tạo ZCode plugin astrostack-dev (scripts ast/verify/progress + skill dev workflow) | ✅ DONE | plugin @ ~/plugins/astrostack-dev; validate pass; 532 pass |
| 2026-11-04 | min/max/sum combines (streaming, NaN-excluded; SIRIL_PARITY row 28 ✅) | ✅ DONE | 535 pass |
| 2026-11-04 | Matrix-interaction tests (normalize+WSC+rejection-map / normalize+sigma-clip) | ✅ DONE | 2 tests, không triệt tiêu |
| 2026-11-04 | **Fix pool cap 512 MiB** — `CudaBackend` re-tune cap theo free VRAM đo được (constructor từng giới hạn 512 → CuPy pool ném OutOfMemoryError dù VRAM còn 7GB → OOM fallback → chạy kiểu CPU; `set_memory_limit` không có call-site). Test A/B `test_cuda_backend_pool_cap_tracks_free_vram` | ✅ DONE | backends.py; full suite 538 pass |
| 2026-11-04 | **Kill-resume drill 825-frame (P5 acceptance) PASSED** — v5 fresh (--cfa-split, tile 64, workers 31) dispatch vram_free=7041, GPU active, 0 oom_fallback; kill -9 sau tile 1 → checkpoint/work.dat giữ nguyên; resume từ tile 2/6 → 6/6, NSTACK=825, STACKDEV=CUDA | ✅ DONE | ngc7293_stack.fits; telemetry 7041 |
| 2026-11-04 | **Tối ưu luồng dữ liệu cfa-split (CUDA batched)**: đo → prepare CPU chiếm 93% (cosmetic 11 medians/frame + 6 remap); `_cosmetic_gpu_batch` (1 upload/lô, median trên device), shortcut remap khi identity (2× source → plane phủ đủ), nhánh batched trong aligned_frame_tiles (batch 24: read 31-thread → calibrate_batch → cosmetic batch → split). Verify: 200-frame 95.3s vs ~300s; full 825 v6 = 395s vs ~1230s (20.5→6.6 min), median khớp CPU, corr 0.99995, 0 OOM | ✅ DONE | cosmetic.py + fits_stack.py; tests +2; suite 540 pass |
| 2026-11-04 | Wave 2 thử nghiệm (pinned memory, prefetch double-buffer, device-chain calibrate+cosmetic, batch động theo VRAM) — **đo và rollback**: không thắng trên workload này (101–119s vs 95s; device-chain tăng H2D nhưng vẫn ~100s; prefetch cạnh tranh GIL/split). **Giữ lại**: LRU `_cached_read_tile` (1GB cap, cho registered-run sau), batch cap 24 theo VRAM. Final v7 = 396.5s, output bit-identical v6, NSTACK=825 | ✅ DONE | fits_stack.py |
| 2026-11-04 | **3 subagent song song** (phân vùng file): (A) verify normalize+batched CUDA cfa-split (hoạt động đúng, +2 test: đối xứng CPU, memory pre-flight <1GB/1000 frames); (B) **`auto_optimize.py` + CLI `astrostack optimize`** (Auto-Crop + ABE polynomial + photometric calib + smart stretch star-mask + RL deconv fallback NaN, output `_AI_optimized.fits`, non-destructive, header AIOPE1-5, +3 test); (C) **GPU drizzle raw kernel** (7.3× trên synthetic, max|diff|=0.0) + **WSC GPU** (2×, tạiol 1e-4), +15 test | ✅ DONE | suite 560 pass/0 fail |
| 2026-11-04 | Hoàn tất phase: **GUI "13. AI Auto-Enhance"** (workflow panel + AIEnhanceWorker QThread + handler preview/log/status, non-destructive, +1 GUI test); **parity corner-cell cosmetic GPU vs CPU** (NaN pad OOB thay vì 0, +1 test); **auto-weight + IKSS parallel pre-pass** (ThreadPoolExecutor 1 worker, barrier test chứng minh overlap, +1 test) | ✅ DONE | suite 563 pass/0 fail |
| 2026-11-04 | **3 subagent wave 2** (phân vùng file): (A) **rejection-map xuất FITS ảnh** — `<stem>_rej.fits` (float32 channels-first, 1/0/NaN, header REJMAP/REJN/REJPCT/MODE), drizzle đọc được FITS lẫn sidecar (sniff magic; sửa bug mask bị bỏ qua khi không dùng AtomicMemmap), +5 test; (B) **GUI Manual Tweaks** — `AiTweaksDialog` (6 knobs đồng bộ default auto_optimize qua inspect, worker mang params đã dùng, reset, guard no-result), +5 test; (C) **star-removal (StarNet-parity)** — `star_removal.py` (detect local-max + Moffat fit, subtract, star-map; no-op an toàn; RGB/mono; NaN-safe) + CLI `--star-removal {off,stars,stars-map}` trên stack lẫn postprocess, +8 test | ✅ DONE | suite 582 pass/0 fail |
| — | AtomicMemmap wiring 3 call-sites (np.memmap trong fits_stack) | ⏳ OPEN | class đã sẵn + tests |
| — | Kill-middle-run + resume drill trên 825 frames (P5 acceptance) | ⏳ OPEN | artifacts cũ bị xóa |
| — | Commit theo cụm docs reorganization | ⏳ في | bước kế tiếp |

## Baseline suite
- py -3.13: **532 passed / 0 failed / 1 skipped** (GPU enabled)
