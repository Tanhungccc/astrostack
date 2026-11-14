# Research Card — Plate-solve quad-hash (tự implement theo ASTAP) + catalog Gaia DR3 offline

- Date: 2026-11-07 · Status: draft (chờ team review)
- Target phase: P2 (gate trước PC path) · Plan ref: R6_platesolve_wcs.md §6 (lộ trình P2) + BUILD_PLAN_FROM_SCRATCH.md §2.3 mục 2
- Primary sources: `D:\tapcode\research\astro-stackers\ASTAP\unit_star_align.pas` (quad + hash + LSQ + sanity), `unit_astrometric_solving.pas` (plate solve flow), `unit_star_database.pas` (DB format), `D:\tapcode\AstroStack\src\astrostack\celestial\plate_solving.py` (hiện tại), R6_platesolve_wcs.md (kết luận research trước). Read-only research — chỉ file này được viết.

Team rule: *research kĩ lưỡng rồi mới code* — no implementation before its card.

---

## 1. Goal

Thay solver triangle-hash+RANSAC hiện tại (`celestial/plate_solving.py`) bằng **quad-hash** chuẩn ASTAP: mỗi quad = 4 sao gần nhất, signature scale-invariant 5 ratios (6 distances sort + normalize), hash theo ratio lớn nhất với tol 0.007, median longest-ratio filter, affine LSQ 6 plate constants, goniometric sanity, clip-and-refit 20 px, 2-pass refine — giải **1 reference frame** từ seed RA/DEC có sẵn trong header Seestar, output `astropy.wcs.WCS` TAN (CD matrix) đạt **0.4–2″ (0.1–0.5 px sau bin 2)**, 0.2–1.5 s/frame CPU, offline hoàn toàn với catalog Gaia DR3 cache per-field. Không đụng tới stacking engines; không copy code ASTAP verbatim (MPL-2.0 → tự implement theo mô tả thuật toán, ghi attribution).

## 2. Algorithms (trích chính xác từ source ASTAP, file:line)

### 2.1 Build quads — `find_quads` (unit_star_align.pas:591)

1. Với mỗi sao i: tìm **3 sao gần nhất** bằng squared-distance (`disty < distance3` pre-check; `distance > 1` loại sao trùng — :627). 4 sao = 1 quad.
2. **Dedup** bằng hash bucket: key `(round x1+x2+x3+x4, round y1+y2+y3+y4)` (tổng vị trí round — bất biến với thứ tự), buck = `(ix*73856093 XOR iy*19349663) AND grid_mask`, `grid_mask` = 2^k−1 ≥ 2×nstars (:628-681).
3. Khi nrstars ≥ 150: sort theo X, `bandw = round(2*sqrt(nrstars))` giới hạn tìm trong dải X (tăng tốc ~30%); ngược lại `bandw = nrstars` (:625).
4. **6 khoảng cách** giữa 4 sao (dùng sqrt của 3 distance đã tính + 3 dx/dy mới), sort **descending** bằng 5-pass bubble sort (:727-758).
5. Lưu signature: `[d1, d2/d1, d3/d1, d4/d1, d5/d1, d6/d1]` (d1 = dài nhất, 5 ratios) + center `(mean x, mean y)` (:759-782).
6. **Ít sao** (`nrstars_image < 60`): `find_many_quads` (:269) — mode 5/6/7 sao gần nhất → 5/15/35 quads/group (C(n,4)) để bù mật độ quad (:597-616).

### 2.2 Hash matching — `find_fit_using_hash` (unit_star_align.pas:1007)

1. **Hash 1D trên ratio[1]** (d2/d1): `bin = trunc(ratio[1]/quad_tolerance)`; `hash_bins = round(1/tol)+2` clamp [4, 10000] (:1041-1062). Không mod wrap-around.
2. Với mỗi bin không rỗng, probe **±1 bin** (`NEIGHBOR_BINS=1`), ghép cặp toàn bộ quad trong 2 bin (:1100-1139).
3. Kiểm tra **5 ratios**: `abs(db_ri − img_ri) ≤ tol` — chuỗi short-circuit (≈98.6% cặp fail ở check đầu, ~5× nhanh hơn max()).
4. **Median longest-ratio filter**: với mỗi match, `ratio_k = db_d1/img_d1`; giữ match có `|median − ratio_k| ≤ tol×median` (:1160-1180) — loại outlier do sai kích thước.
5. Nếu ≥ `minimum_count` (3) match: build `A_XYpositions = [x_img, y_img, 1]` (center quad ảnh), `b_Xrefpositions/b_Yrefpositions` (center quad database).

### 2.3 Affine LSQ — `lsq_fit` (unit_star_align.pas:73)

- **Givens rotation QR** least-squares (p = A11/h, q = −A21/h, h = ±sqrt(A11²+A21²); khử dần tam giác dưới; back substitution) — giải `b = A·s` với A 3×n, ra `s = [a, b, c]` cho từng trục (X và Y riêng). Ổn định hơn normal equations khi ít matches.

### 2.4 Sanity + refine — `find_offset_and_rotation` (unit_star_align.pas:1805)

1. Nếu tổng quads < 120 → brute `find_fit` (:875); ngược lại → hash `find_fit_using_hash` (:1827).
2. `lsq_fit` cho X và Y → 6 plate constants.
3. **clip_and_refit** (:1758): residual position `rx = sx0·x + sx1·y + sx2 − b_x`; bỏ cặp quad có `rx²+ry² > (20px)² × (sx0²+sx1²)` (đổi sang arcsec²); refit 1 lần nếu có loại (giữ ≥ max(3, minimum_count)).
4. **Goniometric sanity** (:1862-1874): `xy_sqr_ratio = (sx0²+sx1²)/(1e-8+sy0²+sy1²) ∈ [0.9, 1.1]` (pixel vuông) và `skew = |sx0·sy0 + sx1·sy1|/sqrt(lenX2·lenY2) ≤ 0.04` (≈2.2° — hàng cột vuông góc). Fail → reset solution về 0.001, báo lỗi.

### 2.5 Plate solve flow — `solve_image` (unit_astrometric_solving.pas:1517)

1. FOV từ header (`HD.Height × |cdelt2|`) hoặc tham số; chọn database theo FOV.
2. **Binning**: height > 2500 → bin 2×2 (`report_binning_astrometric` :605) — pixel scale hiệu dụng ≥ 1″/px; `hfd_min = max(0.8, min_star_size_arcsec/(binning·arcsec_per_px))` loại hot pixels.
3. Star detection + `get_brightest_stars` (top N theo SNR, `max_stars=500` mặc định).
4. `nrstars_required = round(nrstars_image × Height/Width)`; `oversize` = 2 khi <35 sao, 1 khi >140, `2·sqrt(35/n)` giữa — mật độ database = mật độ ảnh (:1720-1724).
5. **Spiral search** quanh seed RA/DEC (step = FOV, radius tham số): mỗi vị trí `read_stars` (N sáng nhất trong search field) → build quads DB → `find_offset_and_rotation`.
6. **2-pass refine** (:1783-1906): sau solution đầu, re-seed tại center solved (`standard_equatorial` ánh xạ qua solution), pass 2 dùng toàn ảnh (`oversize2 = max(oversize, sqrt((W/H)²+1))`) — chính xác hơn và dùng mọi sao.
7. **WCS output** (:1900-1952): flip detection qua determinant `sx0·sy1 − sx1·sy0`; `CDELT1 = |flipped|·sqrt(sx0²+sx1²)`; `CDELT2 = sqrt(sy0²+sy1²)`; `CROTA2` từ position_angle của +1 px dọc CRPIX2; CD matrix: `cd1_1 = cdelt1·cos(crota1)`, `cd1_2 = −cdelt1·sin(crota1)·flipped`, `cd2_1 = cdelt2·sin(crota2)·flipped`, `cd2_2 = cdelt2·cos(crota2)`.

### 2.6 Params nguồn (đã verify)

| Param | Giá trị | Nguồn |
|---|---|---|
| `quad_tolerance` | **0.007** | unit_command_line_general.pas:52 (CLI default) |
| `max_stars` | 500 | solve_image (:1545) |
| `minimum_quads` | `3 + n_stars div 140` | solve_image (:1730) |
| `max_error_px` (clip) | 20 px | find_offset_and_rotation (:1842) |
| `max_skew` | 0.04 (sine ≈2.2°) | :1857 |
| `xy_sqr_ratio` gate | [0.9, 1.1] | :1862 |
| `NEIGHBOR_BINS` | 1 | find_fit_using_hash (:1017) |

## 3. Catalog offline — Gaia DR3 (design)

### 3.1 Lựa chọn (R6 §1.3)

| Option | Kích thước | Trade-off |
|---|---|---|
| **A. Patch per-field tự build (Khuyến nghị)** | **1–2 MB/field** (parquet: ra, dec float32, gmag, pmra/pmdec) | Query Gaia TAP 1 lần/field (`query_gaia_field` đã có retry + chunk hexagon); skim mag; cache cục bộ; offline sau lần đầu. Đủ cho restricted solve (FOV Seestar 2.2×4.0° → ~8.9 deg² × 5000/deg² ≈ 44.5k sao thô, giữ ~500–1000 sáng nhất). |
| B. ASTAP D50 (.1476, 1476 file, 5 B/star) | ~0.87–0.94 GB | Chuẩn công nghiệp, sẵn sàng mọi FOV ≥0.6°; phải đọc format binary riêng (RA 3-byte word, DEC 3-byte two's complement, header-record theo mag/dec — unit_star_database.pas:177-190) — thêm 1 module đọc DB. |
| C. D05 (500/deg²) | ~101 MB | Đủ cho verify sao thô; không đủ 1″ cho PCC. |

→ **Primary = A** (patch per-field) cho P2, **mở kiến trúc** để gắn B sau (interface đọc "N sáng nhất trong vùng tìm kiếm" chung). Mật độ chuẩn hoá theo **D50 = 5000 sao/deg²** (Gaia DR3, epoch J2025 — R6 §1.3), tức G mag limit từng field có thể tính bằng mật độ tích lũy thực tế.

### 3.2 Cấu trúc cache

```
data/catalogs/gaia_dr3/v1/
  {patch_key}.parquet      # patch_key = f"{ra:06.2f}_{dec:+06.2f}" (độ) — 1 file/field
  index.json               # metadata: build date, epoch, pixel scale, nside, license
```

- Cột: `ra` (deg), `dec` (deg), `gmag` (float32), `pmra`/`pmdec` (mas/yr, optional) — **hiệu chỉnh proper motion** về epoch sử dụng (J2026) lúc build: `ra += pmra/1e3 × Δyr / cos(dec)` (`pmra` ở dạng mas/yr; 10 yr → shift ≤ 0.2″ cho đa số; sao sáng gần có pm > 100 mas/yr → 1″+, cần xử lý).
- HEALPix: dùng `storage.radec_to_healpix` (nside=128, ~0.86°²/pixel) **chỉ làm bucket kiểm tra cache hiện hữu** (tìm field cache gần nhất), không bắt buộc chia file — mỗi field 1 parquet là đủ nhỏ.
- Download: Gaia TAP (`https://gea.esac.esa.int/tap-server/tap/sync`) — `SELECT source_id, ra, dec, phot_g_mean_mag, pmra, pmdec FROM gaiadr3.gaia_source WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius})) AND phot_g_mean_mag < {lim} ORDER BY phot_g_mean_mag LIMIT {n}`; `query_gaia_field` hiện có (AGENTS.md: retry 500s + chunk hexagon 7 cells R/2) — reuse.
- **License**: Gaia DR3 — ESA/Gaia/DPAC, open, ghi attribution trong index.json + about/credits (mẫu: ASTAP `acknowledgement of databases.txt:50-52`). D50 format ASTAP thuộc HNSKY/ASTAP (MPL-2.0) — nếu đọc .1476, ghi attribution.

### 3.3 Skim theo magnitude

- File đã sort theo `gmag` asc lúc build → đọc N dòng đầu (sáng nhất) = O(N); `N = nrstars_required × oversize²` (mật độ = ảnh).
- Nếu số sao trong field < N → fallback: nới bán kính cone (diện tích tăng 4×) hoặc dùng patch lân cận (dense-cover, mô hình sẵn có).

## 4. Data flow

```
[FITS ref frame] → debayer mono (GRBG) → bin 2×2 (nếu H>2500)
      → detect_stars (top 500) → (N,2) pixel
      → build_quads(image) → (Q,8) [d1, r2..r6, cx, cy]
            │
[Gaia patch parquet] → load per-field (RA/DEC seed từ header Seestar)
      → skim N sáng nhất → standard coords (tangent: x=(ra−ra0)·cos dec0, y=dec−dec0)
      → build_quads(db) → (Q',8)
            │
      → hash_match(db, img, tol=0.007) → matches (≥3)
      → median longest-ratio filter → ảnh LSQ (Givens) X+Y → 6 constants
      → clip_and_refit(20px) → goniometric sanity (xy-ratio + skew)
      → (pass 2 nếu có) → WCS TAN: CRPIX center, CRVAL = solved center, CD từ CDELT/CROTA + flip
            │
      → PlateSolution(wcs, matches, rms_arcsec, confidence, method="quadhash")
```

- Trên ảnh bin 2: pixel scale hiệu dụng ~1.87″/px; giải → WCS trên toạ độ bin; nhân pixel scale vào CDELT (0.5×) khi ghi WCS gốc. (Chi tiết chốt lúc code; golden test bắt buộc phủ cả 2.)

## 5. File map

| File | Hành động | Nội dung |
|---|---|---|
| `src/astrostack/celestial/plate_solving/quads.py` | **mới** | Pure numpy: `build_quads`, `hash_match`, `median_ratio_filter` — xp-compatible, không I/O (doctrine #3) |
| `src/astrostack/celestial/plate_solving/solver.py` | **mới** | `solve_plate_quadhash(image, catalog, ...)`: orchestration detect→quads→match→LSQ→clip→sanity→WCS; `clip_and_refit`, `goniometric_check`, `_make_wcs_cd` (formula CD chuẩn ASTAP :1934-1937) |
| `src/astrostack/celestial/plate_solving/__init__.py` | **mới** | re-export |
| `src/astrostack/celestial/plate_solving.py` | sửa | `solve_plate(..., method="quadhash")` — dispatch; giữ `_triangles`/RANSAC làm `method="triangle"` (back-compat `finish_guided.py:60`, `pcc.py:64`, `main_window.py:1617/1643/2444`) tới khi parity tests chứng minh thay được (doctrine #7) |
| `src/astrostack/celestial/catalogs/gaia_patch.py` | **mới** | Cache per-field: `get_field_patch(ra, dec, radius, cache_dir)` → parquet; skim N brightest; proper-motion correction; build từ TAP |
| `tests/test_plate_solving_quadhash.py` | **mới** | Golden + synthetic + real + parity (xem §8) |
| `reports/research_20261107/34_research_card_platesolve_quadhash.md` | file này | — |

Bỏ/nhận xét: `_triangles` giữ lại cho method cũ; `_tangent` reuse (đúng chuẩn gnomonic); `_fit_affine` (np.linalg.lstsq) thay bằng Givens `lsq_fit` port (hoặc giữ lstsq nếu golden chứng minh tương đương — quyết định bằng parity test).

## 6. Interfaces (pure, xp-compatible)

```python
# quads.py
def build_quads(stars: np.ndarray, *, max_stars: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """stars: (N,2) x,y. → quads (Q,8) [d1, r2..r6, cx, cy]; star_ids (Q,4) indices."""

def hash_match(db_quads: np.ndarray, img_quads: np.ndarray, *,
               tolerance: float = 0.007, min_matches: int = 3,
               ) -> tuple[np.ndarray, np.ndarray]:
    """→ (db_idx, img_idx) sau median longest-ratio filter; mảng rỗng nếu < min_matches."""

# solver.py
def solve_plate_quadhash(image: np.ndarray, catalog: np.ndarray, *,
                         max_stars: int = 500, tolerance: float = 0.007,
                         min_quads: int = 3, clip_px: float = 20.0,
                         skip_sanity: bool = False,  # test-only
                         ) -> PlateSolution:
    """catalog: (M,≥2) ra,dec(deg). Raise StackError nếu không solve được (không silent fallback)."""
```

- `PlateSolution` dataclass hiện có: thêm `method="quadhash"`, giữ `wcs`, `matches`, `rms_arcsec`, `confidence` (confidence = min(1, count/len(pixels))·exp(−rms/10) — giữ, đổi rms là sau clip).

## 7. Params & defaults

| Param | Default | Source |
|---|---|---|
| `tolerance` | 0.007 | ASTAP CLI unit_command_line_general.pas:52 |
| `max_stars` | 500 | ASTAP solve_image (:1545) |
| `min_quads` | 3 | ASTAP minimum_quads (:1730) |
| `clip_px` | 20.0 | ASTAP find_offset_and_rotation (:1842) |
| `xy_ratio` gate | [0.9, 1.1] | ASTAP (:1862) |
| `max_skew` | 0.04 | ASTAP (:1857) |
| `neighbor_bins` | 1 | ASTAP find_fit_using_hash (:1017) |
| `mag_limit` (cache) | theo mật độ D50 (5000/deg²) | R6 §1.3 |
| `epoch` | J2026 (build cache) | R6 §5 (Gaia J2016 → hiệu chỉnh pm) |

## 8. Edge cases

| Case | Hành vi mong đợi |
|---|---|
| < 4 sao / < 3 quads | Raise `StackError("fewer than 3 quads")` — degrade theo §10, không tiếp tục |
| 4–60 sao | `find_many_quads` mode 5/6/7 (5/15/35 quads/group) bù mật độ |
| Ảnh xoay 180° / flipped (kính phản xạ) | determinant flip detection (sx0·sy1 − sx1·sy0) → `flipped∈{±1}` đưa vào CD; skew gate bắt vuông góc, không bắt hướng |
| FOV nhỏ (<0.6°) | Patch radius nhỏ; nếu <50 sao trong patch → thử nới radius ×2; vẫn fail → degrade |
| Ít sao + background cao | Bin 2×2 + hfd_min gate (loại hot pixels) |
| Ratio trùng lặp (2D lattice đều) | Median longest-ratio filter + goniometric sanity + clip 20px loại false matches |
| Ảnh không có seed RA/DEC | `solve_plate` hiện tại không nhận seed → thêm optional `seed=(ra,dec)`; thiếu seed → mở rộng search sang spiral (P2.5) hoặc raise |
| Pole (|dec|>85°) | Tangent projection xử lý qua cos(dec0) ≥ 1e-6 (đã có `_tangent`); RA wrap qua `ang_sep`-style |
| Catalog đã chứa sao trùng (tile overlap) | Dedup hash (key tổng round) loại quad trùng trong cùng list; cross-list không cần |
| Đúng 3 matches | LSQ 3×3 có nghiệm duy nhất; clip có thể hạ xuống <3 → fail (nkeep < max(3, min_count)) |

## 9. Test plan

1. **Golden vector (pure, không I/O)**: synthetic field với WCS thật → project stars → pixels (thêm noise 0.3 px, hot pixel, 1 sao thiếu) → `solve_plate_quadhash` trả đúng WCS (RA/DEC center lệch < 0.1″ với truth khi SNR cao), rms < 1″.
2. **Parity**: `lsq_fit` Givens port vs `np.linalg.lstsq` (dùng làm reference) trên cùng input → ||Δcoeffs|| < 1e-9.
3. **Triangle vs quadhash parity** (cùng synthetic field): kết quả WCS quy về truth; quadhash phải vượt tolerance 0.04 → 0.007 và rms 5–15 px → <1 px.
4. **Real Seestar**: 5 raw frames M45 (`D:\Users\LENOVO\Downloads\M 45_sub-20261024T190531Z-1-002\M 45_sub`, 2160×3840 GRBG, RA/DEC = 57.15/24.19, 3.74″/px) → solve 1 ref → verify: (a) WCS center ≈ header RA/DEC (lệch < 1′), (b) RMS < 2″, (c) giữa các frame, WCS ref + affine registration khớp (dither < vài px).
5. **Regression**: toàn bộ suite hiện tại vẫn pass (863) — `solve_plate` callers không đổi API; `method="triangle"` vẫn pass tests cũ (`tests/test_plate_solving*` nếu có).
6. **Perf gate**: `timeit` trên M45 ref — budget §10; regression > 5% = reject (doctrine #8).

## 10. Perf budget

| Bước | Budget (CPU, 2160×3840 bin2) |
|---|---|
| Detect stars (bin2) | < 150 ms |
| Build quads (500 sao) | < 20 ms |
| Hash match (≤1k quads × 1k) | < 10 ms |
| LSQ + clip + sanity (2 pass) | < 5 ms |
| Catalog patch load (parquet cache) | < 50 ms |
| **Tổng** | **≤ 0.25 s/frame** (mục tiêu R6: 0.2–1.5 s) — trên máy RTX 5060 (CPU AMD hiện tại); không cần GPU |

Anchor đo: `py -3.13 -m pytest tests/test_plate_solving_quadhash.py::test_perf_m45_bin2 -q --durations=1`.

## 11. Fallback policy (no silent fallback — doctrine #5)

- `solve_plate_quadhash` fail → **raise `StackError`** kèm reason cụ thể: `"quadhash: <3 quads (n={n})"`, `"quadhash: <3 matches"`, `"quadhash: goniometric sanity failed (xy_ratio={r:.3f}, skew={s:.3f})"`, `"quadhash: no catalog patch for ({ra},{dec}) — run gaia_patch.build"`.
- Ladder (R6 §5): star-match affine (step 1) → nếu fail → plate-solve ref (step 2) → nếu fail → degrade rõ ràng: stacking vẫn chạy **không WCS** (WCS optional), GUI báo badge "no WCS (reason)", không im lặng.
- Nếu offline chưa có patch: checkpoint before solve, prompt build (hoặc tự build TAP khi có mạng — nhưng không block stacking).
- **Không bao giờ** nuốt `except Exception`; log telemetry-loud.

## 12. Open questions

1. **Givens vs lstsq**: port Givens (đúng 1-1 ASTAP) hay giữ `np.linalg.lstsq`? — Gate: parity test §9.2; nếu khác biệt < 1e-9 và golden pass, chọn phương án ít code (doctrine #7) — nhưng theo R6, Givens là chuẩn để đối chiếu. Liên quan: độ ổn định với n=3.
2. **2-pass có cần thiết với restricted solve?** — ASTAP luôn chạy (1–2% thời gian); với seed header chính xác, pass 1 đã đủ. Gate: đo rms pass1 vs pass2 trên M45 thật; nếu delta < 0.05 px, để pass 2 là optional param.
3. **SIP order 2**: defer (R6 §4) — đo residual map sau affine; chỉ thêm nếu RMS > 1 px và ≥ 40 matches.
4. **Patch mag limit**: D50 = 5000/deg² là giới hạn G~18–19; Seestar 10s đạt G~15–16? — cần đo mật độ sao detect thật trên M45; nếu detect ít, có thể giảm `max_stars`/tăng bin. Gate: thử nghiệm trên M45 thật.
5. **Motion epoch**: pm hiệu chỉnh đến J2026 — có cần lưu pm cột riêng (để rebuild theo năm) hay chỉ cần precompute? — Gate: test với sao pm cao (Vega, Barnard) cross-match chính xác.
