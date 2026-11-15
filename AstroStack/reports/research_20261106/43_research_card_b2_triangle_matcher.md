# Research Card 43 — B2 bounded similar-triangle matcher (tolerant plate solve)

- Date: 2026-11-15 · Status: IMPLEMENTED + VERIFIED (synthetic golden 7/7; real M45/M33 SOLVED offline; full suite 1562/0)
- Parent: card 41 §3B/§4 (REA Siril), plan "Kế hoạch PCC, WCS và plate solving" P2
- Target blocker: NGC 7023 solve fail (quad-hash `wcs_no_match` mọi scale; triangle
  legacy trả nghiệm giả 24"/px chỉ 3/3176 cross-check) — **B1 retest 2026-11-15 xác
  nhận blocker là matcher, không phải catalog** (solve vẫn fail với pack 1892 sao).

## 1. Thuật toán

Similar-triangle pattern matching, reimplement sạch (không copy GPL; tham khảo
đọc: Richmond `siril-master/registration/matching/match.c` — Siril vendored;
Groth 1986 PASP 98 "pattern matching the triangle method"; Valdes et al. 1995).
Siril dùng đúng package này (`new_star_match`, `AT_MATCH_CATALOG_NBRIGHT=60`,
`AT_MATCH_STARTN_LINEAR=6`, `astrometry_solver.c:1421`).

Pipeline (một chiều ảnh→catalog, tangent plane quanh seed):

1. **Top-N mỗi bên**: ảnh = N detection sáng nhất (N=60, `AT_MATCH_CATALOG_NBRIGHT`),
   catalog = N sao sáng nhất cone. Khác quad-hash: KHÔNG density-match anchor box
   ⇒ chịu seed/framing lệch (translation-invariant từ đầu).
2. **Signature**: tam giác 3 đỉnh, cạnh sort a≤b≤c, sig = (b/a, c/a) ∈ [0,1]².
   Ratio-only ⇒ **mirror-invariant** (flip do affine/procrustes quyết, không cần
   nhánh riêng — khác quad-hash phải quét mirror variants).
3. **Candidate match**: grid-hash 2D tại bin = tolerance, probe 3×3 láng giềng
   (kỹ thuật đã chứng minh ở `triangle.py::_triangles`, ~60 ms / 34k sigs).
   C(60,3)=34.220 mỗi bên.
4. **Hypothesis**: mỗi cặp tam giác trong tolerance × 6 hoán vị đỉnh ⇒ 3 cặp
   điểm ⇒ **similarity transform** (translation + rotation + uniform scale +
   reflection cho phép) bằng Procrustes đã-trừ-tâm (SVD 2×2, exact). Similarity
   (4 DOF) chặt hơn affine (6 DOF) ⇒ ít nghiệm giả; shear của CCD quay-proof
   nằm trong ngưỡng residual.
5. **Verify**: áp transform lên CẢ N detection, nearest-catalog trong bán kính
   match ⇒ inlier count. Chọn best theo (count, −rms). Ngưỡng chấp nhận
   hypothesis: ≥ `min_hypothesis_matches` = 6 (`AT_MATCH_STARTN_LINEAR=6`).
6. **Refine**: LSQ similarity trên inliers → re-match → lặp ≤3 (clip-and-refit).
7. **Cross-check gate (BẮT BUỘC, anti-nghiệm-giả)**: áp WCS cuối lên TOÀBỘ
   detection (không chỉ top-60) xmatch TOÀN BỘ catalog cone; PASS cần cả ba:
   `n_cross ≥ min_cross_matches` (8), `median residual ≤ median_residual_max`
   (2×scale), `inlier_ratio ≥ 0.10`. Nghiệm-giả NGC 7023 cũ (3/3176, 24"/px)
   rớt cả count lẫn scale gate.
8. **Scale gate**: scale giải được trong seed ± `scale_tolerance` (±20%, card 34)
   khi có seed scale; không có seed ⇒ bounds tuyệt đối (0.2–20"/px).
9. **Iterative recentering** (Siril `:1478-1497`, ≤ `max_trials=5`): tái-anchor
   tangent tại CRVAL vừa giải → re-match → re-fit đến khi tâm dịch <
   `conv_tolerance_arcsec` (2"). Cone ban đầu chỉ cần "chạm" nghiệm.

## 2. Params có nguồn

| Param | Default | Nguồn |
|---|---|---|
| n_bright | 60 | `AT_MATCH_CATALOG_NBRIGHT`, astrometry_solver.h:10 |
| tri_tolerance | 0.03 | tam giác ratio tolerance (sweep trong test plan; Richmond default percent scale range cho phép) |
| min_hypothesis_matches | 6 | `AT_MATCH_STARTN_LINEAR=6`, atpmatch.h:97 |
| match_radius_arcsec | 12.0 | legacy triangle solver tolerance (triangle.py) |
| min_cross_matches | 8 | bài học nghiệm-giả NGC 7023 (3 matches phải bị chặn; nghiệm thật ≥20 sao trong frame 3.7"/px) |
| median_residual_max | 2×scale | centroid/FWHM budget; measured |
| cross_min_ratio | 0.10 | nghiệm-giả 3/3176 = 0.001 ⇒ 100× margin |
| scale_tolerance | 0.20 | card 34 task item 2 (Seestar ±20%) |
| recenter_max | 5 | Siril max_trials, astrometry_solver.c:1478 |
| conv_tolerance_arcsec | 2.0 | Siril CONV_TOLERANCE (pixel-fraction quy đổi) |
| scale_abs_bounds | (0.2, 20)"/px | khi không có seed scale (optics hồ sơ AstroStack) |

## 3. File map + interface

- **MỚI** `src/astrostack/celestial/plate_solving/triangle_match.py`:
  `TriangleMatchParams` (frozen dataclass), `fit_similarity` (pure),
  `solve_from_pixels_triangle(pixels, catalog, seed, image_shape, params)`,
  `solve_plate_triangle(image, catalog, seed, params)` — trả
  `PlateSolution(method="triangle-bounded")` dùng lại dataclass của
  `triangle.py` (không fork type).
- Typed errors: `WCSBootstrapError` — `wcs_few_stars`, `wcs_no_match`,
  `wcs_cross_check_failed`, `wcs_scale_out_of_range`, `wcs_sanity_failed`.
  No-silent-fallback: không nhánh nuốt exception; hypothesis fail → thử cặp kế.
- Không GPU (card 41 §4: CPU-only tầng này).

## 4. Test plan

1. **Golden synthetic**: 300 sao random, rotation 37°, scale 1.15, flip,
   jitter 0.5 px, seed lệch (2°,1°) → solve đúng, rms < 2", cross-check pass.
2. **Flip-only** (x → W−1−x) → solve đúng (mirror-invariant signature).
3. **Scale gate**: synthetic hợp lệ nhưng seed scale sai 2× → `wcs_scale_out_of_range`.
4. **Cross-check gate**: giả lập nghiêm-giả (catalog chỉ 2 sao chồng hình học)
   → `wcs_cross_check_failed` (không trả 3-match nghiệm như legacy).
5. **Typed fail**: 3 detection → `wcs_few_stars`; pattern random không khớp →
   `wcs_no_match`.
6. **Perf**: 60×60 hypothesis space < 2 s (gate benchmark; quad-hash vẫn nhanh
   hơn cho case dễ — dispatch chọn matcher là việc sau, có số bench).

## 5. Verification trên data thật

- NGC 7023 master `ngc7023_821_fused_kappa_star.fits` + pack cone r=1.3°
  (1892 sao mag≤14) → expect SOLVED hoặc typed fail có lý (không nghiệm giả).
- 3 field canon (M45, NGC 7293, M33 khi có catalog) không regress.

## 6. Fallback / rủi ro

- Hypothesis space bùng nổ khi tolerance lớn → cap candidates duyệt + join
  bounded-memory (chunked searchsorted + running top-K).
- Cone chứa nghiệm lệch xa (tangent phi tuyến) → recentering sửa; nếu vẫn
  fail → `wcs_no_match` typed (không grid-scan ở v1).

## 7. Kết quả triển khai (2026-11-15)

- Module `celestial/plate_solving/triangle_match.py` (~630 LOC, typed errors, CPU-only).
- Synthetic golden 7/7: rotation 37°+flip+jitter+seed lệch 1.7° → rms 1.8", 60/60
  matches sau recentering; flip-only ✓; scale gate chặn seed sai 2×; typed fails.
- **Real data (Siril pack L1, offline)**: M45 master → **SOLVED 273 matches,
  rms 5.67", tâm lệch (−4.1", 2.6") so WCS header, 1 s**; M33 master (no-WCS)
  → **SOLVED 211 matches, rms 6.74", crval đúng vùng M33, 1 s**.
- **NGC 7023 verdict (B1 open question trả lời một nửa)**: matcher
  translation-invariant + cone dày 1892 sao vẫn `wcs_no_match` ở mọi cấu hình
  (radius 12–40", n_bright 60–120, threshold 3–5σ) — mọi hypothesis tìm được là
  chance cluster với scale vô lý (0.23–1.2"/px) mà scale gate chặn đúng. M45/M33
  cùng pipeline giải được ⇒ **detections của master `ngc7023_821_fused_kappa_star`
  không tương ứng sao Gaia trong cone** (nghi nebula knots/artifacts, cần xem
  overlay). Không phải lỗi matcher, không phải thiếu catalog.
- Sửa trong lúc triển khai (card §6 đúng dự báo): (1) candidate join dict Python
  22 s @ 9M pairs → searchsorted chunked + running top-K (OOM-safe ở dense bins);
  (2) recenter KHÔNG phải translation thuần — frame khác dec anchor chênh
  cos(dec) stretch 4.8% + tilt, corner re-expression bị nhiễm sai số (48–87") →
  re-express qua inlier pairs exact; (3) `_best_hypothesis` slice n_bright
  phòng vệ (C(1892,3)=1.1e9 OOM); (4) residual đơn vị arcsec (bug ×3600).
- Perf: default config (60×60) 1 s ✓ gate 2 s; n_bright=120 exploratory ~30 s
  (không dùng production).

## 8. Next

- Dispatcher method auto (quadhash nhanh cho case dễ → triangle-bounded fallback
  tolerant) — sau khi có bench so sánh 3 field canon.
- Overlay detections↔catalog cho master NGC 7023 để tìm nguyên nhân gốc
  (nebula? artifacts? framing khác expectation?).
