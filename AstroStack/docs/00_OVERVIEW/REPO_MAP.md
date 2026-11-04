# AstroStack — Repo Map, Integration Status & Risk Register

> Trạng thái tại **2026-11-04** (sau hậu kiểm §5 của `BUG_INVESTIGATION_2026-11-02.md`).
> Đây là bản đồ tra cứu nhanh: cây thư mục, luồng dữ liệu, module nào đã nối (Green) /
> đứt gãy (Red), 3 rủi ro lớn nhất, kế hoạch định tuyến và đối chiếu Siril.
> Kiến trúc chi tiết: `docs/01_ARCHITECTURE/ARCHITECTURE_MATSIX.md`. Vận hành/CLI: `docs/02_OPERATIONS/OPERATIONS.md`.
> Lịch sử & bài học: `docs/04_HISTORY/PROJECT_HISTORY.md`. Parity: `docs/03_PARITY/SIRIL_PARITY.md`.

## 1. Cây thư mục (chỉ phần còn dùng)

```
AstroStack/
├── pyproject.toml             # setuptools; entry points: astrostack, astrostack-adv, astrostack-gui
├── src/astrostack/
│   ├── cli.py                 # out-of-core stack/master/postprocess/preview/quality
│   ├── cli_advanced.py        # in-memory AI pipeline (astrostack-adv)
│   ├── fits_stack.py          # tile engine, combiners, auto-weight, checkpoint, telemetry
│   ├── backends.py            # CpuBackend / CudaBackend (accumulator protocol)
│   ├── device.py              # probe → budget → fallback (dispatcher)
│   ├── guards.py              # NaN gates, clamp, precheck, outlier_safe_weights
│   ├── representation.py      # layout adapters (3,H,W) ↔ (H,W,3)
│   ├── cfa.py / rcd.py        # debayer, CFA translation/similarity
│   ├── stacking/              # sigma, winsorized, median, weighted, linear-fit, drizzle
│   ├── registration/          # star triangle + RANSAC affine, distortion
│   ├── quality/               # PSF, FWHM, star detection, score, tilt, aberration, optics_qa
│   ├── integration/pipeline.py# in-memory orchestrator (channels-last)
│   ├── postprocess.py / background.py / stretch.py / export.py / preview.py
│   ├── celestial/             # catalogs, plate solving, PCC, astrometry.net
│   ├── gpu/                   # CuPy kernels (quality, registration, stacking, debayer)
│   ├── gui/                   # PySide6 app + workers
│   ├── ai/                    # agent, N2V, ONNX denoise
│   ├── artifacts/ denoise/ deblending/ deconvolution/ detection/
│   ├── chroma_clean.py        # ⚠ chưa nối (xem §4)
│   └── annotation.py          # chỉ GUI dùng (main_window.py:1475)
├── src/native/                # C/C++/CUDA + pybind11 (chưa build — xem §4)
├── tests/                     # 48 file, 467 passed / 1 skipped
├── docs/                      # tài liệu theo chủ đề (xem docs/README.md)
├── reports/                   # bằng chứng validation (NGC7293, artifacts/)
├── scripts/                   # harness thí nghiệm (method_search, proto_*)
├── examples/  benchmarks/
└── siril-master/              # tham chiếu toán học, read-only (GPLv3)
```

## 2. Ba ma trận và luồng chạy

```mermaid
flowchart TD
    F["FITS frames<br/>(lights + bias/dark/flat)"] --> D["discover + CFA sniff<br/>fits_io.discover_fits_files"]
    D --> R{"corrupt / black?<br/>_frame_rejection_reason"}
    R -- reject --> T1["telemetry: frames_rejected"]
    R -- keep --> C["calibration + cosmetic<br/>(tile, memmap)"]
    C --> K{"Bayer?"}
    K -- yes --> DB["debayer (bilinear / RCD)<br/>hoặc --cfa-split planes"]
    K -- mono --> REG
    DB --> REG["registration<br/>translation | similarity | star RANSAC"]
    REG --> BR{"backend?<br/>CpuBackend / CudaBackend"}
    BR -- "CUDA OOM" --> FB["halve tile rows x4<br/>→ CPU fallback"]
    BR --> ST["TileStacker / tile combiners<br/>mean·sigma·winsorized·median·weighted·mad·percentile"]
    FB --> ST
    ST --> CK["checkpoint per tile<br/>os.replace (atomic)"]
    CK --> PP["postprocess (BE + denoise)"]
    PP --> CO["color: star WB / Gaia PCC"]
    CO --> EX["preview / export (MTF, GHS, asinh)"]
    CO --> CAT["plate solve / annotation"]
    BR -. dispatch + oom events .-> TL[(".astrostack-telemetry.jsonl")]
    ST -. done event .-> TL
```

Dispatcher (probe → budget → fallback):

```mermaid
sequenceDiagram
    participant CLI
    participant D as device.py
    participant G as gpu/__init__.py (CuPy)
    participant B as create_backend
    CLI->>D: detect_device() (VRAM, RAM, cores, iGPU)
    D->>G: free_memory_mb() / get_device_info()
    D-->>CLI: adaptive_config() → tile_mb, threads
    CLI->>B: --device auto|cpu|cuda
    alt auto + CUDA init fail
        B-->>CLI: BackendError → notice + CPU
    else explicit cuda fail
        B-->>CLI: re-raise (không fallback âm thầm)
    end
    CLI->>B: stack tile
    B-->>CLI: CudaOutOfMemoryError
    CLI->>CLI: halve rows (max 4) → drain pool → retry → CPU
```

## 3. Trạng thái tích hợp

### ✅ Green — có test end-to-end và CLI/GUI gọi thật

| Năng lực | Bằng chứng |
|---|---|
| Stack out-of-core: `mean`, `sigma-clip`, `winsorized-sigma`, `median`, `weighted`, `linear-fit`, `mad`, `median-sigma`, `percentile` | `fits_stack.py` (`_STACK_COMBINE_METHODS`, `_SirilRejectionTileCombiner`), `tests/test_combine_methods.py` 38 passed |
| `--weight auto` + `--weight-auto-clip` + header `WHTSRC/WHCLIP` + telemetry `weights_auto` | `fits_stack.py:691` (`_compute_auto_weights`), hậu kiểm 2026-11-04 |
| Calibration + master bias/dark/flat, `--reject-saturated`, `--warm-fraction`, `--cfa-split` | `calibration.py`, `cli.py`, `tests/test_cfa_split_stack.py` |
| Registration: CFA translation/similarity, star triangle + RANSAC affine | `cfa.py`, `registration/star_alignment.py`, `tests/test_registration_geometry.py` |
| Checkpoint/resume, FD limiter, guards, telemetry, frame rejection | `fits_io.py:21,48,52` (`OpenFitsLimiter`, `OPEN_FITS_LIMIT`, `open_fits`, re-export ở `fits_stack.py:65`), `guards.py`, `tests/test_guards.py`, `tests/test_fits_open_guard.py` |
| Render: postprocess, stretch (linear/asinh/GHS), export JPG/PNG, preview PNG | `postprocess.py`, `stretch.py`, `export.py`, `tests/test_export_stretch.py` |
| Celestial: catalog query + bounded local TAN-WCS solver | `celestial/plate_solving.py`, `tests/` |

### 🔴 Red — tồn tại file nhưng chưa nối vào mạch chính

| Hạng mục | Bằng chứng | Ảnh hưởng |
|---|---|---|
| `chroma_clean.py` (`clean_outside`) | 0 tham chiếu trong `src/`, `tests/`, `scripts/` | Bước quan trọng của công thức NGC 7293 chỉ tồn tại trong bản copy `scripts/method_search.py:445` |
| Native `astrostack_native` (C/C++/CUDA, pybind11) | mọi lần chạy in "Native astrostack_native module not available, using pure Python fallback"; `src/native/CMakeLists.txt` chưa từng build trong repo | Đường GPU "native" không được test; CuPy là đường GPU thật |
| `annotation.py` | chỉ `gui/main_window.py:1475` | Không có đường CLI/report |

### 🟡 Partial

| Năng lực | Thiếu gì |
|---|---|
| Contrast/detect/denoise AI (`ai/agent.py`, `n2v.py`, `onnx_denoise.py`) | Cần ONNX model + key; N2V chỉ an toàn khi train trên chính stack |
| PCC (`celestial/pcc.py`, `photometric_calib.py`) | Phụ thuộc cache Gaia offline; field nghèo sao phải fallback star-WB |
| Drizzle (`stacking/drizzle.py`) | Đã sửa hình học; chưa có test flux conservation với `dx≠0` trong suite hiện tại |
| GUI | Nhiều nút workflow chưa wire (audit D, P3) |

## 4. Ba vùng rủi ro cao nhất (cần refactor theo ma trận)

### R1 — Bộ nhớ GPU: cấp phát trong vòng lặp, pool không được trả

- `backends.py:449,466,494,531` gọi `cp.asarray(...)` cho **mỗi frame/tile**; pool chỉ được
  xả trong nhánh OOM (`backends.py:91-93`).
- `gpu/stacking_gpu.py:152-161` chỉ `free_all_blocks()` ở một nhánh.
- Tile budget đã có halving (`fits_stack.py:823` `_OOM_MAX_HALVINGS = 4`, dùng ở `:2961`),
  nhưng không có đo `used_bytes()` sau mỗi tile ⇒ rò rỉ/fragment chỉ lộ ra khi OOM.

**Đã làm 2026-11-04 (P2)**: `gpu.pool_used_mb()` + `gpu.pool_guard(label)` (context manager)
quanh mỗi tile CUDA trong `fits_stack`: đo `used_bytes` trước/sau, `free_all_blocks()` khi
vượt 90% cap mà vẫn tăng, phát telemetry `{"event": "gpu_pool", …}`. Không có GPU ⇒ no-op.
**Còn mở**: `backends.py:449,466,494,531` vẫn `cp.asarray` mỗi frame — chưa reuse buffer.

### R2 — I/O & file descriptor: ✅ đã gom về một cửa (2026-11-04)

- `fits_io.OpenFitsLimiter` + `fits_io.open_fits(path, memmap=...)` là **cửa duy nhất**
  (budget `ASTROSTACK_MAX_OPEN`, mặc định 96); `fits_stack._OPEN_FITS_LIMIT` re-export
  chính object đó nên không nhân đôi budget.
- Đã chuyển: `fits_io.read_tile`, `fits_io.integer_saturation_limit`, `fits_io` helper còn lại,
  `fits_stack._bayer_pattern`, `fits_stack._calibration_metadata`,
  `calibration.py`, `calibration_library.py`, `quality/analyzer.py`, `stacking/pipeline.py`,
  `integration/pipeline.py` (4 chỗ), `postprocess.py` (2 chỗ).
- `postprocess` đọc `memmap=False` (audit F-P1: `memmap=True` crash với FITS uint16/BZERO).
- **Còn lại**: vòng đời output memmap vẫn dùng `flush()` rồi `os.replace` thủ công ở
  `fits_stack.py:3027,3048,3098`, `postprocess.py:809`, `calibration.py:340,402,457`;
  chưa có context manager `AtomicMemmap` bọc `close()` trong `finally` (P5).

### R3 — Đồng thời & quyền sở hữu dữ liệu

- 7 chỗ `ThreadPoolExecutor`: `fits_stack.py:767,1023,1047,2797,2841,2934`,
  `integration/pipeline.py:1310`, `gpu/quality_gpu.py:294`.
- Chúng chia sẻ `_OPEN_FITS_LIMIT` toàn cục và cùng ghi vào một memmap theo index; đúng chỉ
  vì mỗi worker sở hữu một dải tile riêng — chưa có assert nào giữ bất biến đó.
- `integration/pipeline.py:1260` dùng `threading.local()` cho buffer; state GUI dùng
  `QThread.terminate()` (audit D-P2) → nguy cơ hỏng CUDA context khi thoát giữa chừng.

**Refactor**: khai báo rõ "mỗi worker sở hữu `[row_start,row_end)`" trong docstring + assert
`tile_region` không chồng lấn; thay `terminate()` bằng cờ huỷ hợp tác.

## 5. Routing plan (thứ tự thực thi đề xuất)

| Ưu tiên | Việc | Lý do |
|---|---|---|
| P1 ✅ | Gom mọi `fits.open` vào `fits_io.open_fits` (xong 2026-11-04); `AtomicMemmap` cho output còn mở | Chặn "Too many open files"/handle leak — lỗi chỉ xuất hiện trên dataset 800+ frame |
| P2 ✅ | `gpu.pool_guard` + `pool_used_mb` quanh mỗi tile, telemetry `gpu_pool` | Biến rò rỉ VRAM từ im lặng thành số đo |
| P3 ✅ | Bỏ `--reg-method dft`, xoá `--batch-size`, bỏ `--gpu` no-op | Xoá endpoint chết, tránh người dùng rơi vào `ValueError` |
| P4 | Quyết định `chroma_clean.py`: nối vào `integration/pipeline.py` (sau khi validate NGC 7293) hoặc xoá | Tránh 2 bản logic lệch nhau |
| P5 | Assert ownership cho tile + thay `QThread.terminate()` | Race/GPU context |

## 6. Đối chiếu Siril (kiểm lại 2026-11-04)

| Hạng mục | Siril | AstroStack | Kết luận |
|---|---|---|---|
| Percentile clipping | `stacking/rejection_float.c:32-44`: `median - pixel > median*plow`, `pixel - median > median*phigh` | `fits_stack.py:466-482`: cùng công thức, kèm short-circuit median==0 (`:170-171`) và fallback kept==0 | ✅ parity |
| MAD / median-sigma | `rejection_float.c` (nhánh `MAD`, `MEDIAN_SIGMA`) | `fits_stack.py:336`, `:419` (docstring trích dòng Siril) | ✅ parity (đã test `mad`, `median-sigma`) |
| Weighted stacking | `stacking/sum.c` chỉ dùng `fweight` cho **drizzle**; `-weight=wfwhm` do chuỗi tính score | `--weight auto` (`_compute_auto_weights`) + `--quality-from` | ✅ tương đương chức năng, **không** claim trùng số liệu |
| DFT registration | Siril không có "DFT" như một model; dùng star-based global | `registration/` chỉ star-based; `RegistrationMethod.DFT` raise; translation/similarity ở `cfa.py` | 🟡 khác đường, cùng mục đích |
| Normalization `-norm=addscale` | Có (`sum.c` + `norm.c`) | Chưa có trong CLI out-of-core (P1.1 của `SIRIL_PARITY.md`) | ❌ còn thiếu |

## 7. Dọn dẹp đã thực hiện (2026-11-04)

| Việc | Chi tiết |
|---|---|
| Archive báo cáo một-lần | 11 file root (`FINAL_REPORT.md`, `PHASE*.md`, `PROJECT_DASHBOARD.md`, `STATUS.md`, `integration_summary.md`, `ARCHITECTURE.md`) → `docs/archive/`; nội dung đã được tổng hợp trong `docs/04_HISTORY/PROJECT_HISTORY.md` |
| Ảnh artifact | 6 PNG root (~44 MB) → `reports/artifacts/` |
| Scratch | xoá `tmp_check/` (script smoke đã được thay bằng test thật) |
| Giữ nguyên (có lý do) | `dist/` (3.7 GB build output, gitignored), `ab_milkyway/` (dữ liệu thí nghiệm), `reports/` (bằng chứng), `siril-master/` (tham chiếu), `scripts/proto_*` (prototype có ghi chú) |

## 8. Cách chạy & kiểm chứng

```powershell
$env:PYTHONUTF8 = "1"
py -3.13 -m pytest -q                                  # 467 passed, 1 skipped
PYTHONPATH=src py -3.13 -m astrostack.cli stack <dir> <out.fits> --register-grbg --registration-model translation --overwrite --tile-mb 64
PYTHONPATH=src py -3.13 -m astrostack.cli stack <dir> <out.fits> --combine weighted --weight auto --device cuda
```

## 9. Đã đóng P1–P3 — chi tiết để người sau đọc

**P1 — FITS I/O một cửa.** `fits_io.open_fits(path, memmap=...)` bọc
`OpenFitsLimiter` (budget `ASTROSTACK_MAX_OPEN`, mặc định 96 handle) và luôn mở
`mode="readonly"`. `fits_stack` không còn class limiter riêng — nó re-export
`OPEN_FITS_LIMIT` từ `fits_io` nên toàn process dùng chung một semaphore.
Test: `tests/test_fits_open_guard.py` (đọc + đóng HDUList, chặn khi vượt capacity,
fallback env sai, xác nhận limiter dùng chung).

**P2 — GPU pool guard.** `gpu.pool_used_mb()` và `gpu.pool_guard(label)` đo
`used_bytes` trước/sau một tile; nếu vượt 90% cap của pool và có tăng trưởng thì gọi
`free_all_blocks()`. `fits_stack` bọc `tile_stacker.run(...)` trong guard và ghi
telemetry `{"event": "gpu_pool", "tile": n, "used_mb": ..., "freed": ...}`, nên một
lần rò rỉ VRAM để lại dấu vết thay vì chỉ nổ OOM cuối run. Không có GPU ⇒ guard là
no-op (yield stats rỗng), test CPU vẫn chạy.

**P3 — endpoint chết.** `astrostack-adv` bỏ `--reg-method dft` và `-m dft` (choices `auto|star`), xoá `--batch-size` (không consumer), bỏ `--gpu` (là no-op vì
`store_true, default=True`) — chỉ còn `--no-gpu`. `RegistrationMethod.DFT` vẫn tồn tại
ở tầng API và vẫn raise, nhưng CLI không còn đường nào chạm tới nó.

Kiểm chứng: `py -3.13 -m pytest -q` → 472 passed, 1 skipped (5 test mới).

## 10. Khó khăn đã gặp (tóm tắt — chi tiết ở `PROJECT_HISTORY.md` §3)

1. **Registration "59 px mystery"**: 3 lỗi độc lập (RANSAC group_slices lệch nhịp,
   confidence đếm điểm nhân đôi, superpixel ×2) — chỉ sửa đủ cả 3 mới hết.
2. **Star suppression trên frame Seestar LP**: decimate không anti-alias + tham số detection
   không scale theo downscale.
3. **N2V sau BE sinh NaN**: BE phá giả định pixel-independence ⇒ đổi thứ tự pipeline.
4. **Chroma pipeline ăn màu tinh vân**: `denoise_tiled` chroma mặc định + white point dùng
   nhầm mask ⇒ khoá bằng `METHOD_SEARCH_REPORT.md`.
5. **Buffer 3.7 GB / 8 GB VRAM**: buộc thiết kế out-of-core + checkpoint + OOM halving.
6. **Python 3.15 thiếu wheel** (PySide6, CuPy, onnxruntime) ⇒ runtime chính `py -3.13`.
7. **333 test xanh vẫn có 18 bug P1** vì test pin hành vi sai ⇒ từ đó bắt buộc test
   discriminating A/B có ground truth.
