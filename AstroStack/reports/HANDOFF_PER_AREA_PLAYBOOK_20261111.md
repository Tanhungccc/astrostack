# HANDOFF — Playbook sửa theo từng vùng (AstroStack)

> Bản tổng quát: `reports/HANDOFF_FIX_METHOD_20261111.md`.
> File này trả lời: **sửa ở đâu thì dùng oracle nào, gate nào, lệnh nào, bẫy nào** — không áp một thang đo cho mọi chỗ.

## 0. Bảng chọn nhanh theo loại thay đổi

| Loại thay đổi | Bằng chứng bắt buộc | Không được dùng |
|---|---|---|
| Refactor “bit-identical” | Equality tuyệt đối + golden cũ | “gần đúng”, ảnh nhìn giống |
| Đổi thứ tự cộng / float32 | `rtol ≤ 1e-6`, báo max/mean/% pixel | equality tuyệt đối |
| Thuật toán mới | Research card + oracle độc lập + parity + perf gate | so cảm tính |
| Tối ưu hiệu năng | Benchmark trước/sau cùng input, reject >5% | “cảm thấy nhanh hơn” |
| Sửa bug silent | Regression test tái hiện + full suite | chỉ sửa code |
| AI/battery | G1–G7, ≥2 seed, holdout | 1 seed, canary đơn |
| GUI/CLI | Contract test + exit code | pixel parity của core |

## 1. Registration (phase / star / lattice / WCS)

**Oracle:** CPU `PHASE_HIER` (`estimate_translation_hierarchical`) và star path `register_images` là chuẩn.

**Gate:**
- Cùng frame: `|Δdx|, |Δdy| ≤ 1e-3 px`; quality không giảm >10%.
- Star path: inlier support + median residual ≤0.5 px.
- 50 frame: **max per-frame shift diff** phải được in ra, không chỉ trung bình.

**Lệnh repro:**
```powershell
py -3.13 -m astrostack.cli stack bench_siril\in out_cpu.fits --register-grbg `
  --registration-model translation --combine mean --device cpu --overwrite `
  2>&1 | Select-String "Registration .*dx=" | Set-Content _reg_cpu.txt
py -3.13 -m astrostack.cli stack bench_siril\in out_gpu.fits --register-grbg `
  --registration-model translation --combine mean --device auto --overwrite `
  2>&1 | Select-String "Registration .*dx=" | Set-Content _reg_gpu.txt
```
Parse `Registration <name> (PHASE_HIER|PHASE): dx=..., dy=...`.

**Bẫy:**
- 5 frame M45 khớp nhưng 50 frame NGC7293 lệch 37,9 px → **luôn test 50 frame**.
- **Đã sửa 2026-11-11**: `prefer_star_shift` trên GPU override phase bằng candidate sai trên field dày; guard **tắt mặc định** (opt-in `ASTROSTACK_STAR_GUARD=1`), GPU shift khớp CPU max 0,0. Nếu bật lại, phải thêm cùng guard vào CPU và test parity cả hai.
- `prefer_star_shift` guard nhận input prep khác nhau (cosmetic float32 vs float64) có thể chọn candidate khác.
- GPU batch dùng `prepare_registration_luminance`; CPU dùng `read_green` — so từng bước.
- Hann mặc định OFF; đừng bật để “thử”.
- `ASTROSTACK_REG_DEVICE=cpu` là reference/khẩn cấp, không phải fix.

**Test:** `tests/test_registration_phase.py`, `test_registration_geometry.py`, `test_firststep_registration.py`; tự viết script so 50 frame.

## 2. Warp / debayer / resample

**Oracle:** `debayer_grbg_bilinear` (CPU) + `_keys_remap_channel` (CPU Keys a=-0.75).

**Gate:**
- Identity map, no dither, 1 frame: **max diff 0.0**.
- Affine subpixel: `≤1e-6` tương đối; border/oob NaN giống nhau.
- Không chấp nhận “cubic khác cubic” nếu chưa chứng minh cùng kernel.

**Lệnh repro:**
- 1 frame `_one/one.fit`, `--no-virtual-dither`, CPU vs GPU.
- Probe trực tiếp: `fused_grbg_prep_batch` vs `debayer_grbg_bilinear`; `warp_rgb_batch_device` vs `_keys_remap_channel`.

**Bẫy:**
- Nửa pixel origin: `x_start/y_start`, `off_x/off_y`, `+0.5` mosaic.
- CFA parity crop band: gốc lẻ → R/G/B flip (13 ADU).
- Tile origin: dither/bbox phải dùng map global.
- Đừng sửa kernel khi case identity đã lệch — kiểm tra route map trước.

## 3. Dither (virtual / real / repair)

**Oracle:** cùng frame, CPU vs GPU **bật dither**.

**Gate:**
- 1 frame: mean ≤0.01 ADU, max ≤0.1 ADU.
- 50 frame: mean ≤0.2 ADU; % pixel >1 ADU phải báo (hiện 1,34%).
- Full-vs-tiled: exact (tile boundary test).

**Quy tắc:**
- Offset là **hàm của frame index**, cộng vào map **global** trước khi trừ tile origin.
- Bbox nguồn phải mở theo `±max|dither|` (1,125 px) trước min/max.
- `cfa_split` path hiện không dither — nếu sửa phải làm cùng nguyên tắc, không tile-local.

**Bẫy:**
- Áp sau khi trừ `source_x_start` → phụ thuộc tile geometry (đã từng fail).
- Test pin đúng site (saturation/hot pixel/sentinel trail) phải `virtual_dither=False`; chỉ test dither mới bật.
- `repair_dither` dùng cùng `_virtual_dither_offset`; đừng tạo công thức thứ hai.

## 4. Combine / stacking (mean, sigma-clip, WSC, opt_wmean)

**Oracle:** host combiner/pure core.

**Gate:**
- Image/weight: `rtol 1e-6`; rejection mask/count **exact**.
- Counter semantics: `total_samples` = mọi sample (kể cả NaN) như host; `rejected` = finite & ~accepted.
- Perf: cùng tile 50×512², reject nếu chậm hơn >5%.

**Bẫy:**
- GPU sort-based median chậm hơn host ở tile nhỏ (A8: 3,205 vs 1,479 s) — đừng nối lại khi chưa có histogram/partial-select.
- Streaming vs buffered: mean/sigma-clip streaming khác median/WSC buffered; đừng so chéo.
- Weight map chia 3 kênh (S1), NaN, mask sidecar.

**Test:** `test_optwmean_gpu_parity.py`, `test_gpu_drizzle_wsc.py`, `test_stack_star_preservation.py`.

## 5. Drizzle (affine / homography, core/Numba/GPU/band)

**Oracle:** `stacking/drizzle_core.py` (T1–T7).

**Gate:**
- `rtol 1e-6`, `ncont` exact; T4 rotation giữ flux; homography w>0.
- Band crop: so full core, không chỉ band-vs-band; CFA crop origin chẵn.
- GPU: parity 1e-6 + fallback loud.

**Bẫy:**
- `source_map` là output→source; `forward_affine_from_source_map` mới là input→output.
- Counts vs cps: counts chia `S²`; RGB S>1 raise.
- Band local H = `H @ shift(crop)`, global output coordinates; `y0` do core xử lý.
- Homography estimator: DLT cần ≥4 điểm; RANSAC 2 nhóm tam giác; confidence là unique-pair scale, không phải xác suất.

**Test:** `test_drizzle_core_v2.py`, `test_drizzle_numba_parity.py`, `test_drizzle_gpu_parity.py`, `test_drizzle_homography.py`, `test_drizzle_io.py`.

## 6. Normalize (global stats)

**Oracle:** full-frame sample `[::4, ::4]` (2-D) / `[:, ::4, ::4]` (3-D).

**Gate:** median/MAD **bit-identical**; cold-IO benchmark.

**Quy tắc:** đọc **từng hàng thứ 4 full width** rồi cắt cột. Không đọc strided từng pixel (đo 3,35 s/frame).

**Bẫy:** `BSCALE/BZERO` + memmap; shape orientation (H,W); 3-D channels-first; `np.array_equal` với list lồng nhau dễ báo sai.

**Test:** `tests/test_strided_read.py`, `test_p111_normalize.py`.

## 7. Calibration / cosmetic

**Oracle:** `CpuBackend.calibrate_frame` + `cosmetic_correction` (sigma 8, warm_fraction).

**Gate:** mosaic sau calibrate/cosmetic bit-identical; GPU fused prep vs CPU debayer exact; stage ≥20× mới đáng đổi.

**Bẫy:** trừ bias hai lần khi có dark; CFA pattern convert; saturation mask; float32 vs float64 cosmetic.

## 8. Export / stretch / display

**Oracle:** golden uint8 + NaN policy.

**Gate:** all-NaN raise; partial NaN đếm + warn; `cv2.imwrite` return; saturation boost trên uint8.

**Bẫy:** hai `stretch_to_8bit` lệch default (S14 open); per-channel stretch gây cast; MTF pre-check trước deconv.

## 9. GUI / in-memory pipeline

**Oracle:** contract tests + layout `(H,W,3)`; sidecar normalization.

**Gate:** không silent fallback; S8 sidecar missing → `StackError`; preview không sửa pixel gốc.

**Bẫy:** channels-last vs first; cache `.npy` atomic; `QThread.terminate()` hỏng CUDA context.

## 10. AI / ONNX / battery

**Oracle:** battery G1–G7 + holdout M87; canary chỉ diagnostics.

**Gate:** ≥2 seed, ≥5 seed tổng; flux/PSF/phantom; không kết luận từ 1 seed.

**Bẫy:** Moffat peak semantics (integral vs peak); aperture correlation; noise model; ONNX sidecar scale.

## 11. Build / CLI

**Gate:** exe smoke CPU+GPU; CLI exit code; `PYTHONUTF8=1`; không bare `python`.

**Bẫy:** `dist/AstroStack` phải rỗng; PyInstaller hidden imports; CUDA DLLs.

## 12. Câu hỏi tự kiểm tra trước khi commit

1. Tôi đang sửa **tầng nào** (kernel / route map / registration / combine / UI)?
2. Oracle của tầng đó là gì, và tôi đã chạy nó **trước** khi sửa chưa?
3. Gate tôi dùng có đúng loại thay đổi không (bit-identical vs float-order vs algorithm)?
4. Nếu là perf: cùng input/đơn vị chưa, có reject >5% chưa?
5. Nếu nói “nhanh hơn Siril”: đã <9,7 s **và** parity chưa?
6. Đã cập nhật progress + CANON + brain chưa?
