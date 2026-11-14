# Research Card — Star-size HFR core + frame-quality weight model

- Date: 2026-11-07 · Status: draft (chờ user duyệt)
- Target phase: P-analysis · Plan ref: BUILD_PLAN_FROM_SCRATCH.md §2.11 + §11 item 17
- Primary digest(s): reports/research_20261107/42_star_size_psf.md §1,2,4,6 · dual-purpose theo INDEX.md

## 1. Goal
Một core đo **HFR gravity-center vectorized** (~O(600 px)/sao) dùng chung cho: (a) frame-quality
weight khi stack `w = n_usable·snr/HFR²`, (b) per-star HFD đầu vào cho tilt/aberration (card 45).
Thay weight hiện tại `exp(−((FWHM−2.5)/2.5)²)`.

## 2. Algorithms
1. **HFR gravity-center + aperture cut** [verified — digest 42 §1, ASTAP/nightlight]:
   - Aperture vuông cạnh `2·r_ap` quanh centroid, `r_ap ≈ 2·HFD_est` (1 vòng lặp ước lượng).
   - `HFR_gc = Σ(I·r) / ΣI` với r = khoảng cách tới centroid, chỉ pixel trong aperture
     (aperture cut BẮT BUỘC — không cut thì Moffat β≤2.5 lệch tới −35%).
   - Đơn vị: px; mỗi sao 1 số.
2. **Seed centroid**: tái dùng detection hiện có (`detection/` + `faint_detection` legacy).
   KHÔNG PSF-fit trong path này (astrometry.net cũng model-light — digest 41 negative finding).
3. **Saturation exclusion** (Siril plateau-walk style) [verified — digest 42 §2]: sao có plateau
   ≥ k pixel ở mức saturate → loại khỏi HFR stats, đếm riêng `n_saturated`.
4. **Weight model** [verified — ASTAP quality `n/HFD²`, Siril `1/wFWHM²`]:
   `w = n_usable · snr_score / median(HFR)²` — thay `exp(−((FWHM−2.5)/2.5)²)` trong
   fits_stack weight path.
5. Lý thuyết tham chiếu: FWHM_Gauss = 2.3548σ; FWHM_Moffat = 2α√(2^(1/β)−1);
   HFR-flux_Gauss = FWHM (trùng); Moffat β≈2.5 (Trujillo 2001).

## 3. Data flow
In: master/frame `(H,W)` float32 (mono hoặc luminance từ `(H,W,3)`), centroids `(N,2)` float32.
Out: `hfr (N,)` float32, `n_usable`, `n_saturated`, `median_hfr` scalar.
Không I/O trong core; numpy thuần (cupy không cần — rẻ).

## 4. File map
- TẠO `src/astrostack/analysis/__init__.py`, `src/astrostack/analysis/hfr.py` (core pure).
- SỬA `src/astrostack/fits_stack.py` weight path (thay exp ideal-FWHM) + **xóa silent except
  fits_stack.py:1990-1993** (doctrine §5).
- SỬA/XÓA `src/astrostack/quality/tilt.py:_estimate_fwhm` (2.355·std — SAI, digest 42).
- GUI: exposes qua quality report (card 45 tiêu thụ).

## 5. Interfaces
```python
def hfr_of_stars(image: xp.ndarray, centroids: xp.ndarray, *,
                 aperture_factor: float = 2.0) -> HFRResult
# HFRResult: dataclass(hfr: xp.ndarray, usable: xp.ndarray(bool),
#                       saturated: xp.ndarray(bool))  — pure, no I/O
def frame_weight(n_usable: int, snr_score: float, median_hfr: float) -> float
```

## 6. Params & defaults
| Param | Default | Nguồn |
|---|---|---|
| aperture_factor | 2.0 | ASTAP boxed-shrink start (digest 42 §2) |
| sat_threshold | 65535·0.997 (16b) / theo dtype | đo — frame M45: 237 px sat |
| plateau_k | 3 px | Siril plateau-walk (digest 42 §2) |
| weight | n_usable·snr/HFR² | ASTAP n/HFD² + Siril 1/wFWHM² |
| min_star_sep | 2·HFR_est | crowded-field guard (đo) |

## 7. Edge cases
- Sao sát biên: aperture clip — nếu >40% aperture outside → mark unusable.
- Saturated: plateau-walk loại (không crash, đếm `n_saturated`).
- NaN pixel trong aperture: mask khỏi Σ.
- Crowd (2 sao 1 aperture): centroid lệch → HFR phồng; guard min-separation, mark unusable.
- Frame 0 sao: `n_usable=0`, weight = 0 + telemetry warn (không chia 0).
- 12-bit domain: HFR scale-invariant theo px — không phụ thuộc full-scale (khác LUT display).

## 8. Test plan
- Golden synthetic: Gaussian σ=2 → HFR_gc (kèm aperture) khớp analytic ±0.5%;
  Moffat β=2.5 → HFR ổn định với aperture_factor 2..4 (chứng minh aperture cut hoạt động).
- Scale-invariance: image×100 → HFR giữ nguyên.
- Saturation: frame + plateau core → `n_saturated` đúng, HFR median không méo.
- Weight: golden vector `frame_weight(...)`; regression test exp-weight cũ bị thay.
- Gates: `tests/test_analysis_hfr.py::test_*`; chạy trong suite chuẩn (CPU — không GPU gate).

## 9. Perf budget
~600 px/sao × 300 sao = 180k px ops → **≤20 ms/frame** CPU (Ryzen 9 8940HX, numpy).
Vectorize bằng flatten-aperture + cumsum; cấm loop Python per-star ngoài gather.

## 10. Fallback policy
Aperture không tìm thấy drop-off/half-flux → star `usable=False` + lý do trong telemetry;
không bao giờ silent. Frame 0 usable → weight 0 + `StackQualityWarning` loud.

## 11. Open questions
1. `n_usable` có nên đếm sao detected-hay-usable riêng cho weight? — closable bằng A/B F50
   (gate: so weigh selection với ASTAP-style trên frames50).
2. HFR_gc vs HFD-flux (ASTAP) chênh nhau bao nhiêu trên Seestar thật (Moffat β thực)?
   — đo trên frames50, gate: chọn 1 cho weight + card 45 tiêu thụ cùng số.
