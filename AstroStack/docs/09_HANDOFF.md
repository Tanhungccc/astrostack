# HANDOFF — cho phiên làm việc tiếp theo (DeepSeek)

> Ngày: 2026-11-04 · Mục đích: chuyển giao toàn bộ trạng thái để phiên sau tiếp tục
> không cần đoán. Đọc trước: `README.md` (tree index) — `08_PROGRESS.md` (nhật ký).

## 1. Trạng thái repo (chốt cuối phiên)

| Hạng mục | Giá trị |
|---|---|
| Git | working tree **SẠCH**; HEAD = `6eadb67` |
| Full suite | `py -3.13 -m pytest -q` → **526 passed / 0 failed / 1 skipped** |
| Runtime chính | **py -3.13** (cupy-cuda12x 14.2.0 + nvidia pip CUDA 12.9.86: nvrtc/nvcc/runtime) |
| GPU | RTX 5060 Laptop, hoạt động đầy đủ (probe + kernel compile OK) |
| Lệnh cấm | `python` (3.13 không deps). Dùng `py -3.13 -m pytest -q` |

## 2. Đã xong session 2026-11-04 (my commits)
1. `1dcf3f0` — GPU hardening: NVRTC patch (`--std=c++17` + `-DCUB_DISABLE_FP8/6/4_SUPPORT`), FP-header probe, BackendError guard, test skip helper.
2. `77833bb` — `_assert_tile_ownership` + AtomicMemmap close-fix + `cleanup_on_error` + tests.
3. `12162bd` — **GPU unlock**: nvidia pip CUDA 12.9 + cupy-cuda12x; probe ưu tiên `cuda_runtime/include`.
4. `c2dd7a5` — **GESD Siril-exact** (`--combine gesd`, Student-t critical values, old simplified combiner deleted).
5. `9077082` — docs tree (00-08 + archive) + PROGRESS.md + xóa docs obsolete.
6. `dc2f953` — **Wave 3**: wire orphan modules (ghost/transient/wavelet/patch-MAE/deblend-PAIS/lucky/RL-TV) + `weighted_sigma_clip` CLI + `--rejection-map` + `--drizzle` out-of-core.
7. `6eadb67` — docs update (PROGRESS/SIRIL_PARITY).

Ngoài ra 8 commit từ các AI khác cùng session (M2/M3 acceptance, per-frame normalize, frame filters, torch DLL register, remove chroma_clean...).

## 3. Kiến trúc hiện tại (tóm tắt)
- **Stack CLI (`astrostack stack`)**: 12 combine (mean/median/sigma-clip/winsorized-sigma/weighted/linear-fit/mad/median-sigma/percentile/gesd/weighted_sigma_clip) + `--weight auto` + `--normalize` + `--rejection-map` + `--drizzle` + `--tile-mb` + `--workers` + OOM halve-retry/CPU fallback + telemetry `.astrostack-telemetry.jsonl`.
- **GUI (`astrostack-adv`)**: in-memory pipeline + new hooks deblend/lucky/RL (default off) + auto-config AI.
- **Postprocess**: `--ghost-mask`, `--transient-mask`, `--denoise-mode {nlm,epf,wavelet}`.
- **Guard layer** (`guards.py`): assert_no_nans, clamp_float32, reject_corrupt_frames, precheck_stack_method, outlier_safe_weights.
- **Docs tree**: `docs/README.md` → 00_OVERVIEW … 08_PROGRESS.md + archive/.

## 4. VIỆC TIẾP THEO (ưu tiên, theo user)
### P1.1 — IKSS per-frame normalization full-image ✅ DONE (commit 9a35daf)
- `--normalize` giờ dùng per-frame global location/scale (median + 1.4826·MAD) trên 1/4-downsample toàn bộ frame; fallback per-tile khi reference degenerate.
- Telemetry `normalize_stats`; verified với sigma-clip + weighted_sigma_clip (không triệt tiêu).

### P1.2 — Kill-resume drill 825-frame (acceptance P5) ✅ DONE (2026-11-04)
- v5 fresh (`--cfa-split --tile-mb 64 --workers 31 --overwrite`) trên code có fix pool cap: dispatch telemetry `vram_free_mb=7041` (trước: 512 do cap 512 MiB), GPU active, **0 oom_fallback**. Kill -9 sau tile 1 → checkpoint giữ `completed_tiles=1`; `--resume` → "Resuming from tile 2/6" → 6/6 tile; `NSTACK=825`, `STACKDEV=CUDA`; output `reports/acceptance_825/ngc7293_stack.fits`.

### P1.3 — Stacking parity ✅ hầu hết
- `min/max/sum` combines DONE (commit d5c5a29); rejection maps sidecar DONE; GESD DONE. Còn: rejection maps persist dưới dạng FITS ảnh (không chỉ sidecar); benchmark vs Siril trên dữ liệu thật.

### P1.4 — Hiệu năng (user: "GPU/CPU full")
- Drizzle hiện tại host-side; đưa hot loop lên CuPy.
- Weighted_sigma_clip WSC: vectorize thêm / tùy chọn GPU raw kernel.
- Pre-pass auto-weight + IKSS chạy song song (CPU pool) trong lúc GPU stack tile trước.

### P1.5 — Khác
- AtomicMemmap wiring 3 call-site np.memmap trong fits_stack (đã đánh giá pattern hiện tại atomic; chỉ khi cần).
- Ma trận tương tác: thêm test kết hợp `--normalize addscale` + `weighted_sigma_clip` + `--drizzle` cùng lúc (không triệt tiêu).

## 5. Lưu ý quy ước (bắt buộc)
- Cập nhật `docs/08_PROGRESS.md` mỗi phiên (bảng: ngày | việc | trạng thái | commit).
- Không `git add` file FITS/output (thêm object rác vào .git).
- Chạy full suite `py -3.13 -m pytest -q` trước khi báo xong.
- Attach `[Chaos Check]` (2 worst-cases + guard) cho mỗi thay đổi.
- GPU: nếu cài thêm gói NVIDIA dùng pip, ưu tiên `nvidia-cuda-*-cu12` (12.9); NVRTC patch trong `src/astrostack/gpu/__init__.py` tự xử lý toolchain.
- Thuật toán: có thể giống lý thuyết nhưng **không copy y chang Siril** — luôn nâng cấp (VD: TV-damping RL, streaming lucky, rejection-map→drizzle).
