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
| — | AtomicMemmap wiring 3 call-sites (np.memmap trong fits_stack) | ⏳ OPEN | class đã sẵn + tests |
| — | Kill-middle-run + resume drill trên 825 frames (P5 acceptance) | ⏳ OPEN | artifacts cũ bị xóa |
| — | Commit theo cụm docs reorganization | ⏳ في | bước kế tiếp |

## Baseline suite
- py -3.13: **532 passed / 0 failed / 1 skipped** (GPU enabled)
