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

## 8. Kết quả bổ sung (cùng phiên, sau §7)

- **Dispatcher `solve_plate_auto`** (package `__init__.py`): quadhash trước
  (nhanh), fallback triangle-bounded CHỈ trên fail matcher-capability
  (`wcs_no_match/clip/sanity/scale/cross_check` + `wcs_no_catalog` vì seed lệch
  làm cone rỗng); fail đầu-vào (`wcs_few_stars`, `wcs_seed_missing`) propagate
  nguyên reason — không launder. Combined typed `wcs_no_match` khi cả hai fail.
  `wcs_bootstrap` đã wire auto (bootstrap_reference + register_pair).
  Real: M45/M33 giải bằng quadhash fast-path (0–1 s); NGC 7023 combined typed.
- **NGC 7023 ĐÃ GIẢI ĐƯỢC — verdict §7 sửa lại**: root cause KHÔNG phải
  detections (crops cho thấy PSF sao sạch) mà là (a) **seed sai ~1.4°**:
  (314.0258, 68.1617) ≠ published NGC 7023 (315.496, 68.162) và ≠ frame centre
  (solved CRVAL = **315.3783, 68.2002** — cách published 0.12°, hợp lệ framing
  Seestar); (b) **scale thật 2.370"/px** ≠ seed 3.74 giả định (mọi solve trước
  bị scale gate chặn đúng); (c) frame nhỏ (1.1°×2.0°) ⊂ cone r=1.3° ⇒ pool
  brightest-N đa số ngoài frame → hypothesis starve. Fix: `pool_order="raw"`
  (pack rows là spatial level-8 tiles — pool thập phân không gian trong frame)
  + bỏ seed scale (absolute bounds). Kết quả: **SOLVED 36 matches, rms 5.24",
  scale 2.370"/px, 19 s**, cross-check 34/60; overlay WCS-solved xác nhận sao
  Gaia rơi đúng nguồn khắp frame (render `ngc7023_solved_overlay.png`).
- Số liệu kiểm chứng: `_best_hypothesis` với n_bright=200 mag-sorted = 657 s
  (quá chậm, không dùng); raw pool 19 s ✓.
- Sản phẩm phụ (L1x, card 42 §4): xp_sampled chunks reader HOÀN CHỈNH — chunk
  layout xác thực trên dữ liệu thật (index = last−first+1 entries, cumulative
  trong file, data offset exact, tail 0); `SirilXpPackCollection` conesearch
  đa-chunk (chỉ mở chunk chạm cone), `xp_sampled_to_bp_rp` decode thật: M45
  median BP-RP 0.00 / NGC7023 −0.01 / NGC7293 −0.32 (biên độ −1.3..4.0 — hợp
  lý vật lý); `GaiaCatalogProvider` L1x-first (bp_rp đầy đủ) → astro pack
  fallback; writer hỗ trợ chunked; kill-switch `ASTROSTACK_SIRIL_XP_DIR`.
  7 chunks field canon cài đặt + verify (Zenodo 14738271, MD5 OK).

## 10. PCC end-to-end offline (2026-11-15, bench `scripts/bench_pcc_offline_20261115.py`)

Solve → PCC zero-network trên 4 master (kết quả JSON kèm):

| Field | Solve | Pairs/usable | outlier | r² | Gains (R,G,B) | Gate |
|---|---|---|---|---|---|---|
| M45 | header WCS | 88/88 | 0.159 | 0.82/0.71 | (0.432, 0.693, 1.0) | FAIL gain bounds |
| NGC 7023 | triangle raw-pool 29.5s (CRVAL đúng published 0.12°) | 59/58 | 0.069 | 0.87/0.87 | (0.517, 0.493, 1.0) | FAIL gain (cận) |
| M33 | quadhash 0.4s | 60/59 | 0.136 | 0.91/0.67 | (0.476, 0.763, 1.0) | FAIL gain (cận) |
| NGC 7293 | header WCS RÁC (median nearest-cat 176") | 7/0 | — | — | — | FAIL few |

Sửa trên đường:
1. **PCC match radius auto** (`match_radius_arcsec=None` → 3×pixel scale từ WCS,
   floor 3.0"): fixed 3.0" là 0.8px tại 3.74"/px — bắt 0-5/126 solver matches;
   auto 11.2" → 88/59/60 pairs. Explicit param vẫn được tôn trọng.
2. **Cross-check median trên top-n_bright detections** (count/ratio giữ trên
   full list): median full-list bị đuôi detections nhiễu bóp — NGC 7023
   121 matches THẬT median 8.05" (3.4px) bị từ chối oan; subset bright
   (centroids tin được) giữ đúng chức năng anti-nghiệm-giả (nghiệm giả vẫn
   cần ≥8 matches full-list + ratio ≥0.10).

Phát hiện mở (P2):
- **Gain gate [0.5, 2.0] chặn fit CHẤT LƯỢNG cao** trên 3 master thiên lam
  (Pleiades/NGC 7023/M33): r² 0.71–0.91, outlier ≤0.16 — nghi (a) master thật
  sự lệch màu mạnh, hoặc (b) expectation model cho sao nóng thiên lệch. Cần
  head-to-head Siril 1.4 SPCC (cài chunks của ta vào Siril) + kiểm tra
  transformation catalog→expected flux. KHÔNG nới gate im lặng.
- **M45 detections 74–149" lệch catalog** (ghost sao ở seam mosaic 4K?);
  NGC 7293 header WCS sai sâu (không phải flip — 4 biến thể đều ~130-175")
  và re-solve chưa khóa (best hypothesis scale 0.62"/px vô lý). Nghi cả hai
  master 4K là mosaic đa-tile có ghost — cần card riêng (star-mask/mosaic
  diagnostics), không block 2 field còn lại.
- **Auto dispatcher chậm** khi quad leg không có seed scale trên cone dày
  (NGC 7023 656s với 500 detections) — cần scale-aware budget (P2, card §9).

## 11. Next

- Head-to-head SPCC: tải Siril 1.4 portable + cài 7 chunk xp vào catalog dir
  của Siril → so gains trên cùng 4 master (đối chứng "vượt" bằng số).
- Teff-based white point (record `teff_k` đã decode) + uncertainty per gain.
- Seed-scale auto / blind solve PoC (grid scan toàn trời — card riêng).
- Mosaic-ghost diagnostics cho master 4K (M45/NGC 7293).


## 12. Head-to-head vs Siril 1.4.5 (2026-11-15)

Setup: Siril 1.4.5 UCRT64 portable (170MB zip → `D:/tapcode/siril145/`,
không đụng bản 1.2.6 cài sẵn). Catalog local Siril chỉ vào pack của ta qua
pref `catalogue_gaia_astro` (FILE astro) + `catalogue_gaia_photo` (DIR chunks)
trong `~/AppData/Local/siril/config.1.4.ini`. Chunk id = nside-2 NESTED
(M45→0, M33→2, NGC7023→15, NGC7293→47 — cả 4 field phủ bởi 7 chunk đã cài).

**Siril SPCC broken headless**: `spcc` segfault ở "Applying aperture
photometry" trên cả online + localgaia, cả ảnh lớn lẫn crop 800×600, cả
`setcpu 1` (bug class #1772/#1302). ⇒ KHÔNG có số SPCC gốc qua CLI; thay vào
đó: (a) đo **Siril PCC** (`pcc -catalog=localgaia`, hoạt động, offline) trên
4 master; (b) **reimplement đúng thuật toán SPCC** của Siril (đọc spec:
`src/algos/photometric_cc.c::get_spcc_white_balance_coeffs:372-665`,
`src/algos/spcc.c:88 flux_to_relcount` — photon weighting, normalise 550nm;
linear fit `image = a + b·catalog`; K = 1/(a+b·whiteref), max-normalised)
chạy trên pack L1x của ta: `scripts/bench_spcc_reimpl_20261115.py`.

| Field | Ours SPCC-reimpl | Siril PCC (đo) | Δ | Relative WB (R/G) |
|---|---|---|---|---|
| M45 | (0.729, 1.000, 0.926) | (0.745, 1.000, 0.922) | −2.2/0/+0.5% | 0.787 vs 0.807 (−2.5%) |
| NGC7293 | (0.837, 0.912, 1.000)* | (0.750, 1.000, 0.558) | *scatter 46 dex — fit rác | — |
| NGC7023 | (0.841, 0.699, 1.000) | (0.669, 0.554, 1.000) | tỷ lệ +26% đều | 1.202 vs 1.208 (**+0.6%**) |
| M33 | (0.727, 1.000, 0.851) | (0.786, 1.000, 0.842) | −7.5/0/+1.1% | 0.854 vs 0.933 (−8.5%) |

Đọc kết quả:
- **M45/M33: khớp ≤2% / ≤8%** — engine vật lý (XP spectra × sensor curves ×
  photon weighting + linear fit + whiteref) reproduces giải pháp màu của
  Siril từ pack OFFLINE của ta. Đây là con số "vượt" đầu tiên.
- **NGC 7023**: relative white balance khớp 0.6% (R/G:B/G); scale tuyệt đối
  lệch 26% đều (convention whiteref-eval — cần soi lại bước 7 của Siril).
- **NGC 7293: TA THUA** — background Helix chiếm trội (peak/bg ~1.1),
  aperture+annulus bị nhiễu nền → scatter 46 dex, K vô nghĩa. Siril thắng
  field này nhờ **PSF-fit photometry** (`psf_get_minimisation`,
  `phot_is_valid`) chứ không phải aperture thuần. Chẩn đoán "WCS header
  rác" hôm trước SAI — WCS NGC 7293 ổn (median offset ~5", 1px); vấn đề là
  DETECTION/PHOTOMETRY trên field nền sáng.
- Insight chiến lược: **Siril tự khuyến cáo local catalog vì TAP/mirror của
  họ không đáng tin** (thông điệp lỗi in sẵn); Siril PCC dùng Teff (query
  VizieR có cột Teff) — xác nhận hướng Teff-white-point của card 44.

