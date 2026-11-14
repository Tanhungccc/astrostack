# Research Card — Background extraction (B6): polynomial vs RBF vs gradient-descent vs AI

- Date: 2026-11-07 · Status: draft (for team review)
- Target phase: B6 (Background) · Plan ref: `BUILD_PLAN_FROM_SCRATCH.md` §2.7 ("Background — giữ v4")
- Primary sources: Siril `src/algos/background_extraction.c` + `.h` (read in full, 2276 lines) — file:line cites below; GraXpert repo `Steffenhir/GraXpert` (main branch, v3.1.0rc2) `graxpert/background_extraction.py`, `ai_model_handling.py`, `licenses/BGE-Model-LICENSE.html`, `Dark-Matters-Astro/graxpert-ai-models` README; PixInsight DBE/ABE documented behavior (starfieldview.com tutorial; jonrista.com guide; astroimages.weebly.com "Gradient Reduction Part 2").
- AstroStack current state read: `src/astrostack/auto_optimize.py` (ABE), `src/astrostack/background.py` (tiled), `src/astrostack/postprocess.py:879,1058` (tiled call sites), `src/astrostack/cli.py:654` (`--subtract-bg`).

Team rule: *research kĩ lưỡng rồi mới code* — no implementation before its card.

---

## 1. Goal

Giữ polynomial ABE làm default (v4, plan §2.7), và chốt: **có thêm RBF thin-plate spline (Siril-ported) + gradient-descent sampling như là mode tùy chọn**; **KHÔNG tích hợp GraXpert AI** (license + runtime) và **KHÔNG cần DBE-style spline riêng** (hàm tương đương đã được RBF-TPS bao phủ). Chất lượng bar: flat background (bg σ ≤ noise floor), không biên artifact (overshoot góc tối), CPU-first + golden/parity tests (doctrine 2/10).

## 2. Algorithms

### 2.1 Hiện trạng AstroStack (v4)

- **ABE** `auto_optimize.py:177-349`: grid cell (default 8×8) → per-cell robust bg = median của lowest-quartile + iterative MAD sigma-clip (`_cell_background`, sigma default 2.5) → weighted least-squares 2D polynomial trên normalized coords (mean-center + max-abs scale; cond guard ±1e12; `_fit_surface`, order default 2, tối đa 3; `np.linalg.lstsq` W-weighted) → per-channel independent fit → degeneracy guards (finite, ≤50× 0.1–99.9 percentile range) → subtract + **clip-scale bisection** nếu <98% dương (324–340) → fallback global per-channel median (`_subtract_global_median`, 352+).
- **Tiled** `background.py`: tile 64 × sigma-clip 3.0 → median grid → `RegularGridInterpolator` cubic (downgrade linear khi <4×4) — dùng trong `postprocess.py:879,1058` (local bg).

### 2.2 Siril — sample-based (primary source)

**Sample stats** (`background_extraction.c`):
- `SAMPLE_SIZE = 25` (radius 12) — `background_extraction.h:68`.
- Patch value = **median** of the 25×25 patch (`get_sample` 417–459, `get_sample_median` 461–485; `quickmedian_double`); min/mean also stored; sample valid if patch fully in-bounds (border-handling: reject).
- `update_median_samples` (988–1011): per-channel medians re-sampled at same positions (RGB).

**Polynomial** (`computeBackground_Polynom`, 288–415):
- Degrees 1–4 → params {3,6,10,15} (`NPARAM_POLY*`, 59–62); basis = monomials x^i·y^j, i+j ≤ order (67–96).
- Weighted linear LS via GSL `gsl_multifit_wlinear` (373–374), weights = 1.0; **n < nbParam → error "not enough samples"** (313–317); background evaluated at full res (386–404).
- GUI: degree 1–4 (default từng context), tolerance 0.01–6 default 2, nb samples 5–100 default 20 (`background_extraction_dialog.ui`).

**RBF thin-plate spline** (`computeBackground_RBF`, 119–286):
- Kernel **k(r) = r²·log(r)·0.5**, direct r² (185–186); k(0)=0 (r²≤1e-5).
- System (n+1)×(n+1): K augmented với 1-row/col (affine tail) (178–179, 203–204); solve LU (`gsl_linalg_LU_decomp/_solve`, 210–233) — O(n³), memory O(n²).
- **Smoothing mapping** (197–201): `s = 1e-4 · 10^((smoothing − 0.5)·3)` → diag(K_ii) += s·mean_kernel. UI smoothing 0–1 default 0.5 → s = 1e-4·mean.
- **Downscale evaluation**: solve ở full res nhưng eval trên lưới 1/4 (`scaling_factor=4`, 151–159, 235–273), sau đó bilinear upscale `cvResizeArray` (276) — chi phí eval/16, nhưng nội suy mịn.
- Refs (docstring 120–136): Wright 2003 PhD (TPS numerics); SciPy `interpolate/rbf.py` v1.1.0; Rippa 1999 (c selection); Martin & Simpson 2005.

**Gradient descent** (`gradient_descent_to_dim_spot`, 633–687):
- Move point 1px/step to darkest 8-connected neighbor theo **patch median**, max 100 iterations, clamp interior; inspired by SetiAstro AutoDBE (Franklin Marek, GPLv3+ — attribution 653–655).

**Sample placement**:
- Grid `generate_samples` (894–986): even nb_per_line grid; **tolerance threshold = median + MAD0·tolerance** (961–966); reject samples median ≤ 0 or ≥ threshold (974); dedupe trong SAMPLE_SIZE (612–631).
- Random dusk `generate_samples_random` (697–892): autostretch MTF prep (711–719); 4 corners + 5/edge fixed points; interior rejection sampling theo per-quadrant 50th-percentile threshold (839–882); accept only min>0 (746–752); optional gradient descent.
- Border exclusion bbox (`compute_border_bbox`, 1917–1930) — avoid edge samples.

**Correction** (`remove_gradient`, 1013–1039):
- SUBTRACT: `img −= bg; img += background_mean` (mean of sample medians).
- DIVIDE: `img /= bg; img *= mean(img)`.

**CFA**: split 4 subchannels, fit per-subchannel, merge; RBF và degree>1 bị **cảnh báo không khuyến nghị** (2026–2030).

### 2.3 Siril — Automatic Gradient Removal (sample-free iterative residual-masking, 1239–1575)

- Iterative robust rejection trên **mọi pixel**: fit model → residual = img − model → keep = median ± [AG_LOW_K=4.0σ, AG_HIGH_K=2.0σ] (1249–1252, MADσ=1.4826·MAD 1325) → re-fit; `AG_N_ITER=20`, early-stop khi |Δkeep|/n < 1e-4 (1556); min_keep 2% (1507–1547).
- Model: (a) **simplified**: stiff polynomial (degree UI 1–6, default 1) fit/remove trước, rồi (b) multiscale surface = iterative harmonic-style inpainting low-pass (separable box blurs, `AG_PASSES=3`, 10 fill iterations, 1332–1359) + structure-protection mask (protect_threshold 0.05, protect_amount 0.5 → mask growth, 1364–1383); downsample factor 1/2/4/8 (1627–1637); optional final Gaussian smoothness (σ = radius·smoothness, 1563–1568); correction subtract/divide với median-level normalization (1683–1695).

### 2.4 GraXpert (v3.1.0rc2)

- **App**: GPL-3.0 (`License.md`); standalone Windows/Linux/macOS (AMD64+ARM64), CLI đầy đủ (`-cli -cmd -output -gpu -ai_version -correction -smoothing -bg -strength -batch_size`).
- **Traditional modes** (`background_extraction.py:interpol`): RBF (`RadialBasisInterpolation`, smooth = smoothing·‖subsample‖/√n), Splines (scipy `bisplrep`, `s=smoothing·n`, kx/ky order), Kriging (pykrige OrdinaryKriging, spherical variogram); per-channel multiprocessing; downsample + bilinear upscale.
- **AI mode** (single forward pass, not iterative): image shrunk to **256×256** + 8px edge pad → normalize `(x − median)/MAD·0.04`, clip [−1,1] → ONNX `InferenceSession` (input `gen_input_image`, output background) → unnormalize → optional Gaussian blur (σ=smoothing·20) → bilinear resize back → subtract/divide correction → clip [0,1]. Model = image-to-image generator (U-Net-style), trained on community-submitted real astro images (license `BGE-Model-LICENSE.html`).
- **Model distribution**: downloaded từ private S3 (MinIO), cached `user_data_dir/GraXpert/{bge,denoise,deconvolution-*}-ai-models/<semver>/model.onnx` (`ai_model_handling.py`); **offline sau khi đã tải**; remote list cần mạng. AI chạy onnxruntime, GPU optional (`-gpu`).

### 2.5 PixInsight DBE / ABE (web-documented)

- **DBE**: manual/grid **sample boxes** trên "true sky" (tránh sao/nebula); per-box robust value; model = **spline fit** (không phải polynomial!): `Continuity order` (default 2, min) điều khiển độ bám local, `Smoothing factor` (0 = interpolate chính xác qua samples → lumpy; default ~0.25), `Tolerance` (sigma factor, default ~0.5) + `Shadows relaxation` (default 3) quyết định pixel nào được accept trong box, `Minimum sample fraction` (default 0.05), `Minimum sample weight` (default 0.75); corrections: subtract hoặc divide (+ "gradient only" mode). Nguồn: astroimages.weebly.com/gradient-reduction-part-2.html; jonrista.com/the-astrophotographers-guide/pixinsights/dynamicbackgroundextraction/; starfieldview.com DBE tutorial.
- **ABE**: automatic, **polynomial fit** với adjustable "Function degree" (cùng nguồn).
- Lưu ý: premise của task ("DBE polynomial") chỉ đúng cho **ABE**; DBE thực chất là spline — phát hiện này không đổi kết luận vì RBF-TPS (2.2) cùng họ spline mịn.

## 3. Data flow

- Input: `(3,H,W)` float32 (channels-first CLI) hoặc `(H,W,3)` (GUI pipeline).
- Sample pipeline: luminance prep (RGB → 0.333·Σ, Siril 532–579) → grid/random sample positions (optionally gradient-descent) → per-channel patch medians `(n, 3)` + positions `(n, 2)`.
- Model fit (per channel): poly → coefficients `(T,)`, evaluate `(H,W)`; RBF → `(n+1,)` coef, evaluate at `(H/4,W/4)` → bilinear upscale `(H,W)`.
- Correction: `out = img − bg + bg_mean` (subtract) hoặc `out = img / bg · mean(img)` (divide); clamp ≥ 0.
- Output: `(3,H,W)` / `(H,W,3)` float32 — same layout as input.

## 4. File map

- `src/astrostack/background.py` — **thêm**: `poly_fit_surface` (move/tidy từ `auto_optimize._fit_surface`), `rbf_thin_plate_surface` (pure), `sample_grid`, `sample_random_quadrants` (+ `gradient_descent`), `generate_background_samples` (dispatcher), keep `tiled_background`.
- `src/astrostack/auto_optimize.py` — giữ ABE; nếu tidy thì import từ `background.py` (parity test giữ).
- `src/astrostack/cli_advanced.py` / `cli.py` — flags: `--bg-model {poly,rbf}`, `--bg-order`, `--bg-samples`, `--bg-random`, `--bg-grad-descent`, `--bg-smoothing`, `--bg-border`; `--subtract-bg` giữ.
- `src/astrostack/gui/` — options nếu GUI cần (không bắt buộc cho card này).
- Dead code: không có (không xóa gì).

## 5. Interfaces (pure, xp-compatible)

```python
# all float64/float32, no I/O, deterministic given seed
def poly_2d_surface(xs, ys, values, weights, order=2) -> Callable[[np.ndarray, np.ndarray], np.ndarray] | None
def rbf_tps_surface(xs, ys, values, smoothing=0.5, scale_eval=4) -> Callable[[np.ndarray, np.ndarray], np.ndarray]
def sample_grid(h, w, n_per_line=5, size=25, tolerance=2.0, mad=None, seed=None) -> np.ndarray  # (n,2)
def sample_random_quadrants(img_lum, n=20, size=25, grad_descent=False, seed=None) -> np.ndarray
def gradient_descent_to_dim_spot(img_lum, x, y, size=25, max_iter=100) -> tuple[int,int]
def subtract_background(img, bg, bg_mean) -> np.ndarray   # + bg_mean, clip>=0
def divide_background(img, bg) -> np.ndarray              # * mean(img), guard bg>1e-6
```

## 6. Params & defaults

| Param | Default | Source |
|---|---|---|
| grid shape | (8,8) | v4 ABE (`auto_optimize.py:256`) |
| poly order | 2 (1–3) | v4; Siril poly 1–4 |
| sigma clip (cell) | 2.5 | v4 (`auto_optimize.py:258`) |
| RBF kernel | r²·log(r)·0.5 | Siril `background_extraction.c:186` |
| RBF smoothing | 0.5 → s=1e-4·10^((s−0.5)·3)·meanK | Siril `:197-201`; UI 0–1 |
| RBF eval scale | 4 (then bilinear) | Siril `:151-159,276` |
| SAMPLE_SIZE | 25 | Siril `background_extraction.h:68` |
| tolerance (=mad·k) | 2.0 | Siril UI (`background_extraction_dialog.ui`) |
| nb samples | 20 (5–100) | Siril UI |
| gradient descent iter | 100 | Siril `:661` |
| correction | subtract (+bg_mean) | Siril `remove_gradient` |
| border exclude | 0 (off) | Siril `compute_border_bbox` |

## 7. Edge cases

- **n < nbParam** (poly): return None → fallback global median (v4 đã có).
- **Dedup samples**: gần hơn SAMPLE_SIZE → giữ first (Siril 612–631), tránh K singular.
- **RBF overshoot biên/góc**: known failure mode (kinh nghiệm góc tối); mitigation = bỏ border strip khỏi sample placement (`--bg-border`), downscale eval + chấp nhận smoothing; test angle corner residual.
- **Sample lọt sao/nebula**: robust cell stats (low-quartile median + MAD clip) đã xử lý phần lớn; grid + tolerance rejection (Siril 961–976) khử phần còn lại.
- **Negative/zero pixels**: clip ≥0 sau correction; divide guard bg > 1e-6 (Siril 1687–1688).
- **All-NaN/degenerate frame**: ABE đã return None (271–273) → global median.
- **CFA (Bayer)**: cảnh báo Siril: RBF/order>1 không khuyến nghị trên CFA (2026–2030); AstroStack debayer trước khi BG nên không cần split-path.
- **Determinism**: random sampling cần `seed` (rejection sampling dùng `siril_random_double` — Siril 844–845; chúng ta inject seed).

## 8. Test plan

1. **Golden poly**: synthetic gradient (a+bx+cy+dx²) noise-free → fit reconstruct ±1e-6 (v4-compatible).
2. **Golden RBF-TPS**: n=5..9 points ngẫu nhiên, evaluate tại sample = exact (smoothing=0.5 mapping đúng); so sánh với scipy `RBFInterpolator(kernel='thin_plate_spline')` khi cùng scaling (parity anchor, doctrine 2).
3. **Golden gradient descent**: 1D gradient image → trả về local min đúng.
4. **Parity CPU/GPU**: nếu sau này có cupy path, gate ≥2× (T2).
5. **Boundary metric**: synthetic vignette+gradient scene → residual σ toàn frame AND corner-5% max |bg−true|; regression gate cho RBF (overshoot < threshold) và poly.
6. **Real data**: M45 5-frame set (`D:\Users\LENOVO\Downloads\M 45_sub-...`) → channel means balanced, preview không color cast, bg σ report.
7. **E2E**: `astrostack stack test5 test5_out.fits --register-grbg --registration-model translation --subtract-bg --bg-model rbf` chạy được, output hội tụ.

## 9. Perf budget (CPU, 4096×2730 as float32)

| Path | Cost model | Budget |
|---|---|---|
| poly fit | n·T² + T³, T≤10 | <20 ms |
| poly eval | H·W·T | <50 ms |
| RBF solve | (n+1)³, n≈64–100 | <20 ms |
| RBF eval (¼ res) + bilinear | H·W/16·n + H·W | ~100–200 ms |
| sample grid + medians | n·25² | <30 ms |
| gradient descent | n·100·25² | <100 ms |
Anchor: v4 ABE measured ~O(100 ms) trên grid 8×8; RBF không được vượt 2× khi cùng input (gate, doctrine 8).

## 10. Fallback policy

- `--bg-model rbf` + RBF fail (singular K / alloc) → **loud** `StackError` với reason, KHÔNG silent fallback (doctrine 5); CLI suggest dùng `--bg-model poly`.
- Poly/ABE fail (degenerate) → explicit fallback global median (v4 đã có, `auto_optimize.py:352`, báo trong info dict).
- GPU path (nếu có) không bao giờ xóa CPU path.

## 11. Open questions

1. **RBF eval scale 4 có đủ** cho gradient tần số cao (moisture band)? — cần đo trên dữ liệu thật (M45 + 1 bộ có banding) trước khi chốt default. Gate: boundary metric §8.5.
2. **Smoothing mapping** Siril (1e-4·10^((s−0.5)·3)) hơi nhạy: kiểm chứng range [0,1] → s ∈ [~3e-5, ~3e-3]·meanK; có cần rescale cho float32 (0–1) không (Siril chuẩn hóa USHORT/65536)? — đo golden.
3. **N tích hợp GraXpert AI** do license CC BY-NC-SA 4.0 (không thương mại) + phụ thuộc S3/onnxruntime + context 256px; nhưng nếu sau này muốn "AI option" cho GUI thì cần: (a) hỏi user license policy, (b) model host riêng, (c) gate quality vs RBF trên 20 ảnh thật. Không block card này.
4. **DBE spline continuity** (order 2 default) có điểm gì vượt TPS không? — TPS = natural spline, đã bao phủ; đóng nếu benchmark cho thấy khác biệt (dự kiến không).

## 12. Kết luận

| Engine | Chất lượng nền phẳng | Biên artifact | Tốc độ | GPU | License/deps | Verdict |
|---|---|---|---|---|---|---|
| Poly order ≤3 (v4) | tốt cho gradient trơn; kém gradient cong/local | thấp | ~50 ms | không cần | numpy | **KEEP default** |
| RBF-TPS (Siril) | tốt nhất cho gradient cong (vignette+LP phức tạp) | trung bình (overshoot góc nếu thiếu sample) | ~100–200 ms | không cần | numpy/scipy | **ADD optional** (`--bg-model rbf`) |
| Gradient-descent sampling | cải thiện sample chất lượng (tránh sao) | không đổi | +100 ms | không | thuần | **ADD as option** |
| GraXpert AI | mạnh trên ảnh nhiều gradient phức tạp | phụ thuộc model; 1 pass 256px | rất nhanh (GPU) | có | **CC BY-NC-SA 4.0** + onnxruntime + S3 | **REJECT in-app** (license/runtime); docs external path |
| PI DBE (spline) | tốt, cần manual samples | tùy smoothing/continuity | n/a (closed) | n/a | proprietary | **NO** (chức năng đã có trong RBF-TPS) |
| Siril AutoGR (residual-masking) | rất tốt, sample-free | thấp (inpaint) | 20-pass nặng hơn | không | GPL (giữ C code) | Defer — card riêng nếu cần |

**Decision**: thêm RBF-TPS + gradient-descent như optional mode (điều chỉnh plan §2.7 thành "giữ v4 + thêm RBF optional"); không làm AI/DBE. Ưu tiên v4 giữ nguyên hành vi mặc định — zero regression risk.
