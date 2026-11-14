# HANDOFF — Phương pháp sửa AstroStack (2026-11-11)

> Đọc file này trước khi sửa. Mục tiêu: một AI khác tiếp nhận được **đúng thứ tự**, **đúng gate**, không lặp lại các kết luận sai đã bị số đo lật.

## 0. Nguyên tắc bất di bất dịch

1. **Đo trước, sửa sau.** Mọi thay đổi phải có baseline bằng lệnh thật + file log. Không suy đoán từ tên hàm.
2. **Một thay đổi mỗi lần.** Chỉ giữ khi regression ≤5% và có test/gate. Nếu không, revert (đã làm với A8).
3. **Parity là bằng chứng sạch chính**, không phải LOC. CPU reference là chuẩn; GPU phải chứng minh hoặc bị coi là “chưa dùng được”.
4. **Không silent fallback.** GPU lỗi → stderr + telemetry, không nuốt `except Exception`. Không hạ cấp thuật toán trong im lặng (affine/homography/dither/registration).
5. **Không tuyên bố “nhanh hơn Siril” khi pixel khác.** Thời gian chỉ được tính khi output parity (hoặc có gate chất lượng được chấp thuận).
6. **Research card trước module mới** (template `reports/research_20261106/28_research_card_p2_pc_path.md`).
7. **Caps advisory** file/function; vượt phải `# CAP-EXCEED(why)` một dòng.

## 1. Trạng thái hiện tại (đừng làm lại)

### Đã xong / giữ

| Việc | Bằng chứng |
|---|---|
| A1 cache star-map + centroids reference (`registration/phase.py`) | guard thật 0,383→0,271 s/frame = 1,41× |
| A9 `read_tile_strided` hàng-thứ-4 + normalize stats | 0,190→0,121 s/5 frame warm = 1,57×; bit-identical |
| A2 batch centroid + hybrid threshold 512 | 4000 peak 32,5×; 140 peak giữ per-star (batch chậm 10×) |
| Virtual dither CPU path: `frame_dither` vào map **toàn cục** + mở source bbox | 1 frame mean 0,009 ADU; 50 frame dither ON mean 0,107 ADU |
| Homography core/Numba/GPU + estimator + band | full suite xanh; `REGMODEL=homography` chạy thật 5 frame |

### Đã thử và **loại** (không được làm lại mà không có số mới)

| Việc | Lý do |
|---|---|
| A8 combiner WSC sang CUDA | tile 50×512²: host 1,479 s vs GPU 3,205 s = **2,17× chậm hơn** |
| Lattice registration cho 50 frame | 86,4 s, vẫn lệch 0,42 px so CPU |
| Tin `--device auto` là đúng | GPU registration batch chọn sai peak tới **37,9 px** trên 50 frame NGC7293 |

### Blocker hiện tại (P0)

- **ĐÃ SỬA 2026-11-11 (38): GPU registration guard.** `prefer_star_shift` trên GPU override phase bằng star-map candidate sai trên field dày NGC7293 (lệch tới 37,9 px); CPU path không dùng guard. Nay guard **tắt mặc định** trên GPU (opt-in `ASTROSTACK_STAR_GUARD=1`), shift GPU khớp CPU **max 0,0** trên 49 frame.
- **Tốc độ**: `--device auto` sigma-clip 50 frame = **37,8 s**; parity mean 0,108 ADU so CPU.
- **Siril cùng script** = **9,7 s** → còn **3,9×**. Chưa đạt mục tiêu “nhanh hơn Siril”; bước tiếp là S3 fuse pass.

## 2. Thứ tự sửa đúng (đang ở bước 3)

### Bước 0 — Dựng baseline, không sửa gì

```powershell
cd D:\tapcode\AstroStack
$env:PYTHONPATH='src'

# CPU baseline 50 frame (sigma-clip, đúng cấu hình scoreboard)
py -3.13 -m astrostack.cli stack bench_siril\in reports\beauty_20261111\_base.fits `
  --register-grbg --registration-model translation --combine sigma-clip `
  --sigma-low 3.0 --sigma-high 3.0 --device cpu --tile-rows 384 --tile-mb 96 --overwrite
```

- Ghi wall + đọc telemetry `.astrostack-telemetry.jsonl`: `phases` (registration/normalize/setup) và `done`.
- Full suite baseline: `py -3.13 -m pytest -q`.

### Bước 1 — Kiểm tra kernel trước khi nghi pipeline

Case 1 frame, **không registration**, tắt dither:

```powershell
py -3.13 -m astrostack.cli stack reports\beauty_20261111\_one reports\beauty_20261111\_one_cpu_novd.fits `
  --register-grbg --registration-model translation --combine mean --device cpu --no-virtual-dither --overwrite
py -3.13 -m astrostack.cli stack reports\beauty_20261111\_one reports\beauty_20261111\_one_gpu_novd.fits `
  --register-grbg --registration-model translation --combine mean --device auto --no-virtual-dither --overwrite
```

Đã chứng minh:
- `fused_grbg_prep_batch` vs `debayer_grbg_bilinear`: **bit-identical**.
- `warp_rgb_batch_device` vs `_keys_remap_channel` identity: **max diff 0.0**.
- 1 frame no-dither CPU vs GPU: **max diff 0.0, shift 0**.

⇒ Nếu lệch ở case này, lỗi nằm ở kernel/map, không phải registration.

### Bước 2 — Dither (đã xong, giữ)

- CPU `_prepare_aligned_tile` nhận `frame_dither`, cộng vào map **global** trước khi trừ `source_x_start`.
- Bbox nguồn phải cộng dither trước `min/max`, nếu không seam tile boundary.
- Test: `tests/test_fits_stack.py::test_grbg_registration_is_consistent_across_tile_boundaries`.
- Các test pin đúng site (saturation/hot pixel/sentinel trail) phải truyền `virtual_dither=False` — chỉ test dither mới bật.

### Bước 3 — GPU registration parity (ĐANG MỞ)

Repro:

```powershell
py -3.13 -m astrostack.cli stack bench_siril\in reports\beauty_20261111\_reg50_cpu.fits `
  --register-grbg --registration-model translation --combine mean --device cpu --tile-rows 384 --tile-mb 96 --overwrite `
  2>&1 | Select-String "Registration .*dx=" | Set-Content reports\beauty_20261111\_reg50_cpu.txt

py -3.13 -m astrostack.cli stack bench_siril\in reports\beauty_20261111\_reg50_gpu.fits `
  --register-grbg --registration-model translation --combine mean --device auto --tile-rows 384 --tile-mb 96 --overwrite `
  2>&1 | Select-String "Registration .*dx=" | Set-Content reports\beauty_20261111\_reg50_gpu.txt
```

So sánh: CPU `PHASE_HIER` vs GPU `PHASE`; lệch tối đa **37,9 px** ở một số frame (quality tương đương). Nghi vấn cần kiểm tra theo thứ tự:

1. `prepare_registration_luminance` (GPU) vs `read_green` (CPU): cosmetic float32 vs float64, saturation mask, pattern convert.
2. `phase_translation_batch` / `_correlate_translations_hierarchical` vs CPU `estimate_translation_hierarchical`: coarse stage, Hann, wrap, peak selection.
3. `prefer_star_shift(reference_prepared, prepared, dx, dy)` sau phase: guard CPU vs GPU có thể chọn star-map candidate khác vì input prep khác.
4. Chỉ sau khi shift khớp ≤1e-3 px mới được dùng GPU registration; nếu không, giữ `ASTROSTACK_REG_DEVICE=cpu` (kill-switch đã có).

**Không** sửa bằng cách nới guard/±1 px; phải tìm đúng tầng.

### Bước 4 — Tốc độ (chỉ sau bước 3)

- Hiện đúng: 40,8 s (CPU reg + GPU stack), 4,2× chậm hơn Siril.
- Muốn <9,7 s: cần S3/S4 — một pass đọc frame-major, fuse prep+warp+combine, registration hierarchical trên GPU, bỏ guard trùng lặp. Đây là thiết kế mới, không phải patch.
- Mỗi tối ưu phải có benchmark trước/sau, cùng input/cùng đơn vị; **reject nếu >5% regression** hoặc output khác.

### Bước 5 — Việc nhỏ còn mở

- `cfa_split` path vẫn không áp virtual dither (feature inconsistency; GPU fused không đi path này).
- Homography band + radial distortion (O3) đã xong phần lớn; radial còn OPEN.

## 3. Bản đồ file

| File | Vai trò |
|---|---|
| `src/astrostack/fits_stack.py` | tile stack, `_prepare_aligned_tile` (`frame_dither`), `_estimate_registrations` (GPU branch), `_virtual_dither_offset`, `_warp_tile_rgb_keys`, `_is_programming_error` |
| `src/astrostack/gpu/registration_gpu.py` | `prepare_registration_luminance`, `phase_translation_batch`, `_correlate_translations_hierarchical` |
| `src/astrostack/gpu/warp_kernels.py` | Keys cubic a=-0.75; contract `keys-cubic-a=-0.75` |
| `src/astrostack/backends.py` | `fused_grbg_prep_batch`, `warp_device_batch`, WSC (A8 rejected) |
| `src/astrostack/registration/phase.py` | star map/centroids, cache tham chiếu, `centroid_mode_shift` |
| `src/astrostack/stacking/drizzle_*` | v2 core/Numba/GPU, homography |
| `tests/test_fits_stack.py` | tile boundary, saturation, registration provenance |
| `tests/test_firststep_registration.py` | ladder, wall-clock budget |
| `tests/test_drizzle_*.py` | parity core/Numba/GPU, homography, band |

## 4. Gate trước khi nói “xong”

- [ ] Baseline và sau-fix cùng lệnh, cùng dữ liệu, có log.
- [ ] Output CPU vs GPU: nêu rõ **max/mean/% pixel**, không chỉ “nhìn giống”.
- [ ] Full suite `1377+ passed / 0 failed` (hoặc ghi rõ skip).
- [ ] Không silent fallback mới; nếu có fallback → stderr + telemetry + test.
- [ ] Nếu nói nhanh hơn Siril: wall **<9,7 s** trên cùng 50 frame, cùng script, output đã parity.
- [ ] Cập nhật `docs/08_PROGRESS.md`, `reports/beauty_20261111/08_CANON.md`, và brain Obsidian (`Nợ kỹ thuật` + `Lịch sử`).

## 5. Bẫy đã trả giá

- **Đừng tin `--device auto`**: GPU registration có thể sai peak; dùng `ASTROSTACK_REG_DEVICE=cpu` để có output đúng.
- **Virtual dither**: CPU trước đây bỏ qua có chủ đích; nay đã áp global map. Đừng áp offset vào map tile-local — sẽ phụ thuộc tile geometry.
- **CFA crop band phải chẵn**: gốc lẻ làm parity đổi → R/G/B flip (13 ADU).
- **Full-suite wall-clock test** (`test_module_wall_clock_under_30s`) fail khi chạy chung nhiều module; chạy riêng 1,9 s — flake tải, không phải regression.
- **A8**: GPU sort WSC chậm hơn host ở tile 50×512²; đừng nối lại nếu chưa có histogram/partial-select kernel.
- **`--no-virtual-dither`** là công cụ chẩn đoán, không phải fix mặc định.

## 6. Prompt giao việc cho AI khác

> Đọc `AGENTS.md`, `reports/beauty_20261111/08_CANON.md` và file này. Không sửa code trước khi chạy baseline và đọc `reports/beauty_20261111/08_PROGRESS.md` §32–37. Việc ưu tiên: **GPU registration parity** (CPU `PHASE_HIER` vs GPU `PHASE`, lệch 37,9 px). Giữ `ASTROSTACK_REG_DEVICE=cpu` làm reference. Mọi claim tốc độ phải kèm parity; mục tiêu Siril 9,7 s chỉ được công bố khi <9,7 s và output khớp.
