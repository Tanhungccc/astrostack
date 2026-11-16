---
tags: [hub, module]
aliases: [Module map, Bản đồ module]
cap-nhat: 2026-11-13
nguon: [src/astrostack/, docs/astrostackflow/20_Modules/, docs/astrostackflow/10_Architecture/, docs/astrostackflow/30_Algorithms/]
---

# Bản đồ module

> [!summary] Đọc theo thứ tự này
> Đi từ "cái gì chạy" → "cái gì tính" → "cái gì phụ trợ". Mỗi dòng một câu, đủ để biết có cần mở file không.

## Lõi chạy

| Module | Một câu | Note |
|---|---|---|
| `fits_stack.py` | orchestrator out-of-core, 7.766 dòng | [[fits_stack]] |
| `backends.py` | CPU/CUDA cùng một giao thức accumulator | [[backends]] |
| `pilot/` (plan.py + run.py) | não → `Plan` (value/reason/evidence) → **engine duy nhất** `stack_fits` + audit `<master>.plan.json` (card 51 M1/M2, AP-4) | [[pilot]] |
| `pipeline.py` | `TileRegion`/`TilePipeline`/`TileStacker` | [[TileStacker]] |
| `device.py` | probe → budget → chọn backend | [[Dispatcher thiết bị và fallback]] |

## Dữ liệu & hình học

| Module | Một câu | Note |
|---|---|---|
| `fits_io.py` | cửa duy nhất mở FITS, FD budget | [[fits_io]] |
| `cfa.py` | Bayer → GRBG, debayer, split, shift | [[cfa]] |
| `representation.py` | `(3,H,W)` ↔ `(H,W,3)` | [[Hai layout ảnh]] |
| `atomic_memmap.py` | memmap flush/close/publish an toàn | [[Mô hình tile out-of-core]] |

## Toán & thuật toán

| Module | Một câu | Note |
|---|---|---|
| `stacking/` | combine/reject/drizzle/fused/outlier helpers (sigma/median/weighted/linear-fit/drizzle, fused GPU) | [[Sigma clipping và rejection]], [[Drizzle]], [[Fused engine (frame-major)]] |
| `registration/` | thang 4 nấc star → lattice → WCS → phase | [[registration]] |
| `quality/` | PSF/FWHM/score/tilt | [[quality]] |
| `sentinel.py` | split-half phát hiện trail | [[sentinel]] |
| `star_recovery.py` | phục hồi sao bị AI ăn | [[star_recovery]] |
| `celestial/` | catalog, plate solve, PCC | [[celestial]] |

## Hiển thị & hậu kỳ

| Module | Một câu | Note |
|---|---|---|
| `preview.py` | render ASIF, không sửa pixel | [[preview]] |
| `stretch.py` | MTF/asinh/GHS giữ màu | [[stretch và export]] |
| `export.py` | JPG/PNG + saturation | [[stretch và export]] |
| `postprocess.py` | nền, denoise, deconv | [[postprocess và background]] |

## Giao diện & AI

| Module | Một câu | Note |
|---|---|---|
| `cli.py` | entry point, flags, exit code | [[Lệnh chạy thường dùng]] |
| `gui/` | PySide6 + worker | [[gui]] |
| `ai/` | agent + Alcyone + ONNX | [[ai]] |
| `gpu/` | CuPy kernels, pool guard | [[gpu]] |

## Phụ trợ & mở rộng (chưa có note riêng)

> [!note] Đủ để biết file nào tồn tại và nó làm gì; mở code khi cần cơ chế.

| Module | Một câu |
|---|---|
| `calibration.py` + `calibration_library.py` | tạo master bias/dark/flat (`--make-master`) |
| `cosmetic.py` + `gpu/cosmetic_kernels.py` | sửa pixel nóng/cột trước khi thống kê |
| `rcd.py` | demosaic RCD — A/B cho thấy bơm flux 11–13 %, đã loại khỏi render default |
| `color_calib.py` + `photometric_calib.py` | color calibration + PCC (`--color-calibrate`) |
| `narrowband.py` | palette narrowband false-color, stamp `PALETTE` header |
| `star_removal.py` | xóa sao thuật toán, không tải model ngoài |
| `wavelets.py` + `deconvolution/` | à-trous multiscale + RL/Wiener deconvolution |
| `denoise/` | BM3D (tuỳ chọn), lucky imaging, star mask |
| `auto_optimize.py` | 1-click macro hậu kỳ phi hủy hoại cho linear master |
| `finish_guided.py` | finishing theo catalog + photon-recurrence |
| `deblending/pais.py` | tách sao chồng (PAIS) |
| `artifacts/` | deepghost, transient mask (`--transient-mask`) |
| `detection/source_extraction.py` | trích nguồn, dùng bởi `ai/agent` |
| `faint_detection.py` | phát hiện nguồn mờ, dùng bởi sentinel/star_recovery |
| `quality_eval/patch_mae.py` | đánh giá denoise theo patch MAE |
| `algorithms/` | fast kernels + statistics vectorized dùng chung |
| `perf/` | cost model + planner chọn cấu hình chạy |
| `repair.py` · `guards.py` · `errors.py` | plumbing: sửa FITS, chốt chặn, taxonomy lỗi |

## Liên kết

- [[AstroStack Brain]] · [[Bản đồ thuật toán]] · [[Bản đồ vận hành]] · [[Nợ kỹ thuật và rủi ro]]
