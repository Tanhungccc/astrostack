# Siril — bóc tách toàn diện thuật toán, cơ chế, cấu trúc (source + REA)

> Nguồn: `siril-master/` (vendored, open-source) + binary `C:\Program Files\Siril\bin\siril.exe` phân tích bằng REA (Ghidra 12.1.4, PE64, debug symbols).  
> Mục đích: cung cấp bản đồ đầy đủ cho AstroStack build từ số 0.

---

## 0. REA evidence (binary)

- **File**: `siril.exe` (PE32+, x86_64), SHA256 `440016ab…`, size 5.4 MB.
- **Segments**: 23 (`.text` 2.8 MB, `.rdata` 0.97 MB, `.data`, `.bss`, debug sections).
- **Procedures**: 6050; **Strings**: 17527.
- **Debug symbols**: có (`.debug_info`, `.debug_line`, `.debug_str`) → tên hàm/file recoverable.
- **Imports chính**: msvcrt, KERNEL32, ADVAPI32, dbghelp, libfftw3f_omp, libgcc, libgomp (OpenMP), libwinpthread, libstdc++, PSAPI.
- **Thư viện ngoài**: FFTW3f (OMP), OpenMP, OpenCV (bundled), cfitsio (FITS), wcslib, glib/gtk4 (GUI).
- **Kết luận REA**: Siril là ứng dụng C/C++ native, đa luồng (OpenMP/GOMP), dùng FFTW cho FFT, debug symbols cho phép mapping chính xác sang source.

---

## 1. Cấu trúc mã nguồn Siril

```
siril-master/src/
├── algos/          # 알고리즘: background, PSF, WCS, demosaicing, photometric CC, SPCC, star finder, wavelet, quality, statistics, fitting, geometry, astrometry solver
├── compositing/    # HDR/compositing
├── core/           # command dispatcher, processing, proto, siril, log, masks, icc_profile, gui_iface, command_def
├── drizzle/        # drizzle integration
├── filters/        # filters (mtf, ghs, asinh, histogram, curves, wavelet, denoise, deconvolution)
├── gui-gtk4/      # GTK4 UI: callbacks, histogram, image_display, viewer modes
├── io/             # FITS, SER, sequence, image_format
├── livestacking/   # live stacking
├── opencv/         # OpenCV wrappers (registration, homography)
├── pixelMath/      # pixel math expressions
├── registration/   # registration: phase correlation, star matching, ECC, triangle
├── rt/             # real-time
├── stacking/       # sum, median_and_mean, rejection_float, normalization, blending, upscaling
└── tests/          # unit tests
```

---

## 2. Luồng dữ liệu tổng thể (data flow)

```
Input frames (FITS/SER/RAW)
  ↓
[io] Load & decode → fits struct (pdata/fpdata channels, keywords)
  ↓
[core] Sequence abstraction (seq) + metadata (exposure, date, WCS)
  ↓
Calibration (bias/dark/flat) — sensor coords, tiled
  ↓
Registration (translation/ECC/star) → regparam per frame
  ↓
Normalization (IKSS/fastnorm) → coefficients in .seq
  ↓
Stacking (sum/mean/median + rejection) → result fits
  ↓
Output FITS (metadata from ref, WCS update, checksum)
  ↓
Post-processing (background, color cal, stretch) — separate commands
  ↓
Display (viewer modes: Linear/AutoStretch/Histogram)
```

---

## 3. Calibration (hiệu chỉnh)

- **Bias master**: mean/median của bias frames.
- **Dark master**: median; giả định bias-inclusive trừ khi `--dark-bias-subtracted`.
- **Flat master**: bias-corrected, normalized by global mean of finite positive pixels.
- **Công thức**:
  - Bias-inclusive dark: `C = L − D`
  - Bias-subtracted: `C = L − B − D`
  - Flat: `F_n = (F − B)/mean(F − B)`; `C ← C/F_n` (invalid flat → NaN).
- **Out-of-core**: đọc theo tile; master generation mean streams tiles, median dùng disk-backed scratch cube.
- **Metadata validation**: dimensions, CFA pattern, units, instrument, gain, exposure; flats thêm filter.

---

## 4. Registration (đăng ký)

### 4.1. Translation (phase correlation)
- DFT-based phase correlation; subpixel refinement.
- Siril docs: "Two similar images shifted will have same frequencies/amplitudes but different phases."

### 4.2. Similarity (ECC)
- Phase-initialized ECC; rotation ≤5°, scale 0.90–1.10.
- Fail explicit nếu confidence thấp, transform vượt giới hạn, shear.

### 4.3. Star-based (triangle matching)
- Star detection → triangle descriptors → RANSAC → homography.
- Files: `registration/matching/match.c`, `registration/3stars.c` (referenced by AstroStack).
- Emit WCS TAN chỉ khi đủ match và residual pass.
- Có upscale x2, maximize framing, drizzle.

### 4.4. Registration quality metrics
- FWHM, roundness, number of stars, wFWHM, quality score.
- Dùng cho filtering/weighting frames.

---

## 5. Normalization (chuẩn hóa input)

- **Estimators**: IKSS (location & scale) default; fastnorm (median + MAD) cho chuỗi dài.
- **Methods**: None/Additive/Multiplicative/Additive+Scale/Multiplicative+Scale.
- **Lưu trong `.seq`** để tái sử dụng; Recompute để tính lại.
- **Overlap norm**: cho mosaic, tính trên overlap thay vì toàn ảnh (Brown 2007).

---

## 6. Stacking (xếp chồng)

### 6.1. Sum stacking (`stacking/sum.c`)
- Tổng pixel (64-bit integer cho 8/16-bit input), normalize to max.
- SNR ∝√N; dùng cho planetary/8-bit.
- Có drizzle weights, maximize framing, upscale.

### 6.2. Mean with rejection (`stacking/median_and_mean.c`, `rejection_float.c`)
- Rejection methods: Percentile, Sigma, MAD, Median Sigma, Winsorized, GESD, Linear Fit.
- Normalization trước stack; weighting (noise, nbstack, stars, wFWHM).
- Filtering images (FWHM, roundness, background, nb stars, quality, selected, all).

### 6.3. Median stacking
- Trung vị per pixel; SNR ∝0.8√N; dùng cho masters.

### 6.4. Min/Max
- Star trails (max), crop borders (min).

### 6.5. Drizzle (`drizzle/`)
- Linear reconstruction undersampled; 2× output.
- CFA drizzle tránh artifact debayer.

---

## 7. Post-processing

### 7.1. Background extraction (`algos/background_extraction.c`)
- Polynomial/quadratic surface, RBF; star masking.
- Retain center level; fallback linear.

### 7.2. Color calibration
- **PCC**: plate solve → catalog star colors → transform matrix.
- **SPCC**: spectrophotometric, dùng spectra.

### 7.3. Stretch (`filters/`)
- **MTF**: midtone transfer function; auto-stretch params (shadows −2.8σ, targetbg 0.25).
- **Asinh**: inverse hyperbolic sine.
- **GHS**: generalized hyperbolic stretch (SP, b, D, LP, HP).
- **Curves**: linear/cubic spline interpolation.

### 7.4. Denoise / deconvolution
- Wavelet denoise, Richardson-Lucy deconvolution, PSF.
- Anscombe transform for Poisson noise.

### 7.5. Photometry / astrometry
- Star finder, PSF, photometry, WCS, plate solving (local).

---

## 8. Display (viewer) mechanisms

### 8.1. Viewer modes (gui-gtk4)
- **Linear**: pixel gốc.
- **AutoStretch**: screen transfer function (MTF auto) per channel; linked/unlinked; HD AutoStretch (LUT bit-depth cao); static autostretch.
- **Histogram**: histogram equalization.

### 8.2. AutoStretch algorithm (command)
- `find_linked_midtones_balance` / `find_unlinked_midtones_balance`.
- Shadows clipping −2.8σ, targetbg 0.25.
- Áp MTF; không sửa pixel file.

### 8.3. Zoom/fit
- Fit to window, 100%, pan.
- Multi-image window (Siril 1.4).

### 8.4. ICC profile
- `icc_profile.c`: xử lý profile khác nhau giữa image và display; autostretch compensation.

---

## 9. I/O & formats

- **FITS**: cfitsio; 32-bit float internal; 64-bit convert to 32-bit; unsigned 16-bit via BZERO/BSCALE.
- **SER**: planetary sequences.
- **Sequence (.seq)**: lưu normalization, registration, selection.
- **Metadata**: exposure, date, WCS, stackcnt, livetime, TOTALEXP.

---

## 10. Threading & memory

- **OpenMP/GOMP**: parallel loops in stacking, statistics.
- **Memory budget**: tiled processing; checkpoint per tile; resume.
- **FFTW**: OMP threads for FFT (registration).

---

## 11. Cơ chế lệnh (command system)

- `core/command.c`: parser + dispatch; `command_list.h` định nghĩa lệnh.
- `generic_image_worker`, `generic_seq_args`, hooks (prepare/image/finalize).
- `command_def.h`: help strings.
- GUI iface: `gui_iface.h` callbacks.

---

## 12. Ánh xạ Siril ↔ AstroStack

| Siril | AstroStack hiện tại / kế hoạch |
|---|---|
| Calibration bias/dark/flat | ✅ implemented |
| Mean stack | ✅ |
| Sigma/Winsorized rejection | ✅ winsorized-sigma |
| Translation registration | ✅ |
| Star matching RANSAC | ✅ (integrated pipeline) |
| ECC similarity | ✅ |
| Drizzle | ✅ (optional) |
| Background extraction | ✅ postprocess |
| Color calibration | ❌ planned |
| Stretch MTF/GHS/asinh | ❌ planned (preview linear/asinh) |
| Viewer modes | ❌ planned |
| Out-of-core tiling | ✅ |
| Checkpoint/resume | ✅ |
| GPU (CUDA) | ✅ |

---

## 13. Kết luận cho AstroStack

Siril cung cấp **blueprint hoàn chỉnh**: calibration → registration → normalization → rejection stacking → post-process → display. AstroStack đã cover phần lõi stacking/out-of-core/GPU; cần bổ sung **color calibration, stretch tools, viewer modes, optics QA**. REA cho thấy Siril binary có debug symbols và dependency rõ ràng (FFTW, OpenMP, OpenCV), xác nhận kiến trúc native C/C++ đa luồng.

---

## 14. Tài liệu tham khảo

- Siril source: `siril-master/src/*`
- Siril docs: https://siril.readthedocs.io
- REA binary: `C:\Program Files\Siril\bin\siril.exe` (opened, overview, imports)
- AstroStack reports: `reports/research_20261106/`, `BUILD_PLAN_FROM_SCRATCH.md`