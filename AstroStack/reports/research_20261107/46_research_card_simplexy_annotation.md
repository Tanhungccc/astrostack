# Research Card — astrometry.net simplexy borrow + log-odds plate-solve verify + annotation

- Date: 2026-11-07 · Status: draft (chờ user duyệt)
- Target phase: P-detection/plate-solve · Plan ref: BUILD_PLAN_FROM_SCRATCH.md §11 item 19
- Primary digest(s): reports/research_20261107/41_astrometry_net_detection.md (C source thật,
  branch main, local copy `reports/research_20261107/_src/astrometry_net/`)
- Dual-purpose: detection tốt hơn → seeding registration + frame-quality (stack) VÀ annotation
  GUI.

## 1. Goal
Borrow 4 thuật toán đã-proven của astrometry.net vào AstroStack: (1) noise estimator dsigma,
(2) threshold plim-in-smoothed-σ + saddle deblend, (3) log-odds Bayes verify cho plate-solve,
(4) annotation filters — với golden tests trên frame M45 thật.

## 2. Algorithms
1. **dsigma noise estimator** [verified — `util/dsigma.inc:85-103`]: σ̂ từ quantile ~52% của
   |pairwise diffs| 5px-adjacent chia 0.7√2 — robust khỏi stars/background gradient, KHÔNG
   phải `np.std`. Thay tại `detection/source_extraction.py:16`.
2. **Threshold** [verified — `util/simplexy.c:316-323`]: smooth Gaussian σ=dpsf=1.0 rồi
   `thr = plim·σ̂_smoothed/(2√π·dpsf)`, plim=8 (16-bit domain; 8-bit variant plim=4 —
   digest 41). Peak find trên smoothed; flux = bg-subtracted peak.
3. **Saddle deblend** [verified — `util/dpeaks.c:152-172`]: 2 peaks trong 1 blob chỉ tách khi
   saddle ≥ saddle=5σ thấp hơn đỉnh thấp hơn (floor 1σ). maxsize=2000 px/blob.
4. **Log-odds Bayes verify** [verified — `solver/verify.c:104-160,517-563`]:
   per-star `log L = log((1−d)/(2πσ²NR)) − d²/(2σ²)` với `σ² = σ²(1+R²/Rquad²)`
   (d = distance field↔index, N = n_index_stars, R = quad radius); distractor mixture
   ratio 0.25; accept tại log-odds cao (anet 1e9, tune 1e6 — AstroStack sẽ calibrate lại
   trên frames50, open Q2). Thay median-NN score tại `plate_solve.py:72-85`.
5. **Refine weights** [verified — `verify.c:1535-1543` + `tweak2.c`]: logistic(per-star
   log-odds) làm weight cho LSQ SIP; annealed σ² γ=0.9^step.
6. **Background dmedsmooth** [verified — `util/dmedsmooth.c:192-231`]: grid median mỗi
   halfbox=100 px + parabola-splice — ADAPT làm fast background path (~10× rẻ hơn
   `faint_detection.mesh_background`), optional flag.
7. **Annotation filters** [verified — `plot/plotannotations.c:424-429,478`, `plotgrid.c:91-150`]:
   skip object < 2% min-dimension; named stars trim 1.2×field radius; grid labels đặt tại
   điểm line exit frame (bisection). → `annotation.py`.

## 3. Data flow
In: frame `(H,W)` float32 raw-domain. Out detection: centroids `(N,2)` + flux `(N,)` + σ̂
scalar. Plate-solve verify in: matched pairs + σ → out: log-odds scalar + per-star weights.
Không đổi layout; pure numpy.

## 4. File map
- SỬA `src/astrostack/detection/source_extraction.py` (dsigma + threshold + saddle).
- SỬA `src/astrostack/plate_solve.py:72-85` (log-odds verify + logistic refine).
- TẠO `src/astrostack/analysis/background_fast.py` (dmedsmooth port — optional).
- SỬA `src/astrostack/annotation.py` (2% filter + grid exit labels).
- Detection mode flag: `--detect-mode legacy|simplexy` (default legacy tới khi golden pass).

## 5. Interfaces
```python
def estimate_noise_dsigma(image: xp.ndarray, pair_gap: int = 5) -> float  # pure
def detect_simplexy(image: xp.ndarray, *, plim: float = 8.0, dpsf: float = 1.0,
                    saddle: float = 5.0, halfbox: int = 100) -> DetectionResult
def logodds_verify(matches: xp.ndarray, n_index: int, sigma: float,
                   quad_radius: float, *, distractor_ratio: float = 0.25) -> float
```

## 6. Params & defaults
| Param | Default | Nguồn |
|---|---|---|
| dpsf | 1.0 | simplexy.h:10-17 |
| plim | 8.0 (16b) / 4.0 (8b) | simplexy.h |
| saddle | 5.0 | dpeaks.c |
| maxsize | 2000 px | simplexy.h |
| halfbox | 100 px | dmedsmooth |
| distractor_ratio | 0.25 | engine.c:669-673 |
| codetol | 0.01 | solver.h:30-36 |
| accept/tune log-odds | calibrate frames50 | open Q2 |

## 7. Edge cases
- Undersampled stars (FWHM ~1-2 px): saddle/centroid dưới sampling — giữ legacy path cho
  case này (mode flag).
- 12-bit ×16 domain: dsigma/phải chạy đúng domain của data (bài học hard-topic-lessons #1 —
  test cả 2 domain).
- Background gradient mạnh: dmedsmooth halfbox quá nhỏ → über-fit; quá lớn → residue.
- NaN rows/hot pixels: pair-diff estimator phải mask non-finite.
- Blob > maxsize: bỏ (anet semantics).

## 8. Test plan
- Golden noise: synthetic Gaussian noise → σ̂ sai lệch ±5%; với stars + gradient → σ̂ vẫn
  ổn (so np.std bị phình).
- Detection A/B trên frame M45 thật (50-frame set): completeness/false-alarms legacy vs
  simplexy, đếm trên injection-recovery (chuẩn `inject_recover_ring.py` style).
- Plate-solve discrimination: đúng WCS vs lệch 1 sao → log-odds cách ≥ 3 orders.
- Annotation: golden overlay filter 2% + grid exit points trên synthetic WCS.
- Gates: `tests/test_detection_simplexy.py`, `tests/test_plate_solve_verify.py`.

## 9. Perf budget
dsigma + threshold: O(N) 1 pass — ≤30 ms/frame 8.3MP CPU; saddle deblend chỉ trên blobs;
dmedsmooth ~10× rẻ hơn mesh_background (đo hiện trạng trước/sau). Không GPU cần thiết.

## 10. Fallback policy
Mode flag loud (`--detect-mode`), default legacy tới khi golden + A/B pass; failure của
simplexy path → raise `DetectionError` (không silent revert). Plate-solve: log-odds chỉ là
SCORING — solver fallback ladder (PC path) không đổi.

## 11. Open questions
1. plim=8 cho 16-bit Seestar raw có tối ưu? — sweep plim 4-16 trên frames50 đo
   completeness/FP (gate: chọn default có data).
2. Accept/tune log-odds thresholds cho star density Seestar (≠ anet survey density) —
   calibrate trên F50 (gate: plate-solve accuracy E2E).
3. dmedsmooth có thay mesh_background ở faint_detection pipeline không hay chỉ dùng cho
   detection path — quyết sau khi đo quality cả 2 (gate: BE quality metric không hồi quy).
