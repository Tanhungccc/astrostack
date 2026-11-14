# R6 — Restricted plate-solve / WCS bootstrap (ASTAP deep-dive)

- Ngày: 2026-11-07
- Tác giả: AI1 (nghiên cứu read-only)
- Context: Plan v5 §2.3 mục 2 "Restricted plate-solve / WCS bootstrap" (digest `reports/research_20261106/25_adjudication.md` §2.3, `37_build_order_core_map.md` hàng 10/39/101). AstroStack cần WCS cho Seestar FITS (KHÔNG có WCS trong header) để (a) verify star recovery với Gaia, (b) unblock P4 PCC/SPCC color gates, (c) absolute anchor cho quality scoring.
- Nguồn chính: source ASTAP (clone `D:\tapcode\research\astro-stackers\ASTAP`), source Siril (clone `D:\tapcode\research\astro-stackers\siril`), FITS header thật từ sample M45 (Seestar S30 Pro), web (hnsky.org, SourceForge, astrometry.net docs, Gaia).

## 0. Ground truth từ dữ liệu Seestar (đo trực tiếp, không suy đoán)

Header FITS thật (`Light_M 45_10.0s_IRCUT_20260812-042702.fit`, `D:\Users\LENOVO\Downloads\M 45_sub-20261024T190531Z-1-002\M 45_sub`):

| Key | Giá trị | Ý nghĩa |
|---|---|---|
| `TELESCOP` | `S30 Pro_98338f53` | Seestar S30 Pro |
| `NAXIS1/2` | 2160 × 3840 | 16-bit, BGRAW trong header: `BAYERPAT = 'GRBG'` (khớp AGENTS.md) |
| `FOCALLEN` | 160 mm | f/3.2 (APERTURE=5.0 cm) |
| `XPIXSZ/YPIXSZ` | 2.9 µm | plate scale = 206265×0.0029/160 = **3.74″/px** |
| FOV | — | 2160×3.74″ = 2.24° × 3840×3.74″ = 3.99° |
| `RA/DEC` | 57.15 / 24.19 | object pointing **có sẵn** — seed cho restricted solve |
| `CDELT/CRVAL/CTYPE` | không tồn tại | **Không có WCS** (xác nhận) |

→ Khuyến nghị dùng **D50 hoặc D80** (cho 6° > FOV > 0.15°) và **seed RA/DEC từ header** (không cần blind all-sky).

---

## 1. Thuật toán plate-solve của ASTAP (đầy đủ)

### 1.1 Tổng quan (từ comment flowchart trong source)

`unit_astrometric_solving.pas:16-103` mô tả chính thức "ASTAP astronomical plate solving method" — plate reduction tuyến tính (6 plate constants) + quads:

1. **Tìm nền/noise/star level** (`bin_and_find_stars`, unit_astrometric_solving.pas:505).
2. **Detect sao** → list (x,y) trong standard coordinates.
3. **Xây "quads"**: với mỗi sao, lấy 4 sao gần nhất → "irregular tetrahedron"; tính 6 khoảng cách + vị trí trung bình (mean x,y) của quad.
4. **Sort 6 distances**: `d1` = dài nhất … `d6` = ngắn nhất.
5. **Hash code**: scale chuẩn hóa `(d1, d2/d1, d3/d1, d4/d1, d5/d1, d6/d1)` — **bất biến tỷ lệ** (scale-invariant), chỉ còn 5 ratios.
6. **Match**: tìm quad có 5 ratios khớp trong tolerance (mặc định `quad_tolerance = 0.007`, `unit_command_line_general.pas:52`).
7. **Sanity bằng longest-side ratio**: tính median `d1_found/d1_reference` của các quad match; loại quad có ratio lệch quá `tolerance×median`.
8. **Affine LSQ**: build ma trận A (x,y,1 của quad center image) vs b (x,y của quad center database) → giải `Sx, Sy` bằng least squares (`lsq_fit`, `unit_star_align.pas:73`) → 6 plate constants.
9. **Xuất WCS**: từ solution + center equatorial của database → `CRVAL1/2`, `CDELT1/2`, `CROTA1/2` → chuyển sang ma trận **CD** (`unit_astrometric_solving.pas:1934-1937`).

### 1.2 Chi tiết triển khai (file:line)

| Thành phần | Vị trí | Ghi chú |
|---|---|---|
| `solve_image` (entry) | `unit_astrometric_solving.pas:111,1517` | chọn database, binning, lặp autoFOV, spiral search, 2-pass |
| Star detection + binning | `bin_and_find_stars` :505; `report_binning_astrometric` :605 | height >2500 → bin 2×2 (`:610-614`); giữ pixel scale ≥1″/px |
| Top-N stars | `get_brightest_stars` (`unit_star_align.pas:1183`) | mặc định `max_stars=500` (CLI), filter theo SNR |
| Build quads | `find_quads` (`unit_star_align.pas:591`) | 4 sao gần nhất/star, dedup bằng hash bucket `grid_head/grid_next` (key = sum(vị trí round)) |
| Build nhiều quads hơn | `find_many_quads` :269 | mode 5/6/7 sao gần nhất → 5/15/35 quads/star (khi ít sao) |
| Match hash | `find_fit_using_hash` :1007 | hash bin theo `ratio[1]/tol`, probe ±1 bin lân cận, 5 abs() checks |
| Match brute (ít quad) | `find_fit` :875 | quad ≤120 dùng brute O(n·m) |
| Median ratio filter | :950-976 | bỏ outliers theo median longest-side ratio |
| Affine LSQ | :1842-1845 (`lsq_fit` :73) | QR/Givens |
| Clip + refit | `clip_and_refit` :1758 | loại quad có residual >20 px, refit 1 lần |
| Sanity goniometric | :1850-1863 | `xy_sqr_ratio ∈ [0.9,1.1]`; `skew ≤ 0.04` (≈2.2°) — từ chối nếu lệch |
| Spiral search + multithread | `search_spiral` :1411, `solve_step` :1123 | step = FOV; thread/ring; **2nd pass** re-seed tại center solved (:1890) |
| SIP | `add_sip` :652 | bậc 3 hai chiều (xem §4) |
| Ghi WCS header | :1988-2005 | CRPIX/CRVAL/CDELT/CROTA/CD/PLTSOLVD |

**Đặc điểm quan trọng (2026):** `find_fit_using_hash` — hash bin được siết về `Round(1/tol)+2` bin, không mod wrap-around (`:1041-1043`); duplicate-check quads bằng hash bucket; 2-pass luôn chạy (mix ~1-2% thời gian).

### 1.3 Cần catalog gì? (kích thước, skim/cache, offline)

**Định dạng database (ASTAP):** `unit_star_database.pas:177-190`:
- Chia bầu trời thành **290 tile (.290)** hoặc **1476 tile (.1476)**; mỗi tile 1 file; header 110 byte; mỗi sao **5 byte** (RA 3-byte word, DEC 3-byte two's complement, magnitude 1 byte + header-record nén theo mag/dec-bin). Độ phân giải lưu trữ ~0.077″ RA / 0.039″ DEC.
- Wide-field W08: 1 file `w08_0101.001`, 41.246 sao ≤ mag 8, 3 single/star (`unit_stars_wide_field.pas:16-42`).

**Các database hiện hành (khuyến nghị chính thức từ hnsky.org + SourceForge):**

| DB | Nguồn | Density | Tải zip (.exe/.deb/.pkg) | Dùng cho FOV |
|---|---|---|---|---|
| **D80** | Gaia DR3 | 8000 sao/deg² | ≈1.2-1.3 GB | **6° > FOV > 0.15°** |
| **D50** | Gaia DR3 | 5000 sao/deg² | ≈0.87-0.94 GB | FOV ≥ 0.6° (phổ biến) |
| **D20** | Gaia DR3 | 2000 sao/deg² | ≈0.39-0.43 GB | FOV ≥ 0.6° |
| **D05** | Gaia DR3 | 500 sao/deg² | ≈0.10-0.14 GB | FOV ≥ 0.6° |
| G05 / V05 | Gaia eDR3 | 5000 sao/deg² | ≈0.10-0.15 GB | FOV > 6° |
| V50 | Gaia eDR3 | 5000 sao/deg² | ≈1.0-1.1 GB | photometry (Johnson V) |
| W08 | — | mag ≤8 | 0.33 MB | FOV > 20° |
| H17/H18/G17/G18/V17 | cũ | — | — | **obsolete — đừng dùng** (site: "can be uninstalled") |

Epoch cố định **J2025** (readme SourceForge). Nguồn: https://www.hnsky.org/astap.htm ; https://sourceforge.net/projects/astap-program/files/star_databases/ (URL cố định, 40 tập, 14.6 GB).

**Cách skim/cache (quan trọng cho thiết kế):**
- `read_stars` (`unit_astrometric_solving.pas:252`): đọc **N sao sáng nhất** trong vùng tìm kiếm từ tối đa 4 tile (tính bằng `find_areas`), chia theo phần diện tích `frac1..4`; `nrstars_required = nrstars_image × (Height/Width)` (`:1695`) rồi × oversize² — tức là **mật độ database = mật độ image**.
- Sắp xếp theo magnitude trong file → skim = đọc thuần tuần tự từ đầu file, dừng khi đủ N (cache tile theo `tile_set_stamp`/`open_database`, `unit_star_database.pas:2989-2994`).
- **Offline hoàn toàn** — file trên đĩa, không cần mạng.
- Số lượng thực tế cho Seestar: FOOV 2.2°×4.0° ≈ 8.9 deg² × 5000 = ~44.5k sao tiềm năng; nhưng chỉ giữ ~500 (max_stars) → đọc ~500-1000 bản ghi đầu (sáng nhất) — **micro-giây**; bottleneck là open file (OS cache).

---

## 2. Độ chính xác & tốc độ kỳ vọng (2160×3840, không WCS)

- **Binning tự động:** height 3840 > 2500 → bin **2×2** → làm việc ở 1080×1920 (pixel scale hiệu dụng ~1.87″/px sau bin 2 — vẫn >1″/px). Star detection trên ảnh bin rẻ hơn ~4×.
- **Số sao:** nền đô thị/IRCUT 10s → thường vài chục đến vài trăm sao ≥5σ (M45: giàu, 200-500). Quad count ≈ O(n×4 closest) → vài trăm→vài nghìn quads.
- **Tốc độ:** với seed RA/DEC từ header (restricted), spiral chỉ cần 1-2 vị trí; match hash O(q_db × bucket) cỡ ms; total **~0.2-1.5 s/frame** trên CPU hiện đại (ước lượng từ độ phức tạp + nhịp 30°/min của blind search multithread khi 30° radius — hnsky.org news 2026-10-30). KHÔNG cần GPU.
- **Độ chính xác:** ASTAP tự báo solution với typ. residual sau clip <20 px nhưng thực tế quad-center match + LSQ trên ảnh bin 2 đạt **~0.1-0.5 px (≈0.4-2″)** ở center; giới hạn vật lý = centroid noise (PSF ~2-3 px, SNR 20-100). Đủ cho: verify sao với Gaia (cần <1-3″), chiếu catalog, PCC/SPCC (cần WCS ≈1″).
- **Phụ thuộc #sao:** <20 sao → thất bại (minimum_quads = 3 + n/140, `:1730`); 20-100 sao → dùng find_fit brute + oversize 2 (·:1720-1724); >140 sao → hash nhanh.

---

## 3. Alternatives (so sánh nỗ lực)

| Option | Offline? | Cần gì | Nỗ lực tích hợp | Đánh giá |
|---|---|---|---|---|
| **ASTAP CLI** (shell out) | ✅ có (cần tải DB) | `astap_cli.exe` (Windows/Linux/mac) + D50/D80 (~0.9-1.3 GB) | Thấp: gọi subprocess, parse FITS header đầu ra; đã có `celestial/astrometry_net.py` pattern client | **Nhanh nhất, chuẩn công nghiệp**; nhưng thêm runtime binary + DB nặng; MPL-2.0 (fine nếu chạy ngoài process) |
| **astrometry.net offline** (`solve-field`) | ✅ có (tải index) | Index files: full set ≈10 GB; 1 index hợp (FOV 2-4° → 4107/4108/5202-5204, ~0.1-1.5 GB/index; tài liệu scale table: https://astrometry.net/doc/readme.html) | Thấp-trung bình; prebuilt binaries (conda/apt/win) | Blind solver mạnh nhất, nhưng index nặng hơn ASTAP DB, chậm hơn (giây-chục giây), GPLv2 (separate process OK) |
| **Tự implement quad-hash** (theo ASTAP) | ✅ | Chỉ cần catalog patch (Gaia cone, vài MB-100 MB) | Trung bình: đã có sẵn nền tảng trong `celestial/plate_solving.py` (triangle grid-hash + RANSAC) — nâng cấp sang quad-hash (5 ratios) + affine LSQ + sanity (đã có `_fit_affine`, cần thêm median-ratio filter + skew gate) | **Khuyến nghị** cho core AstroStack (đúng doctrine: pure math core, test golden); MPL-2.0 nếu sao chép code (ghi attribution) |
| `astropy.wcs` | — | không phải solver — thư viện model WCS (TAN/SIP/TPV) | Đã dùng trong `_make_wcs` | Bắt buộc dùng để emit/validate WCS |
| `plate_solve.py` hiện tại (affine brute) | ✅ | Gaia patch | đã có | accuracy 5-15 px (13-40″) — chỉ dùng để screen gross mismatch; KHÔNG đủ 1″ |
| astrometry.net online API | ❌ | API key, mạng | đã có client | không dùng cho pipeline production |
| **Siril internal solver** | ✅ | Gaia local `.dat` (trixel-indexed) | Trung bình (C, khó port) | Tham khảo thiết kế: `siril/src/algos/astrometry_solver.c` (internal solver + SIP disto `add_disto_to_wcslib` :300) |

---

## 4. SIP polynomial — khi nào cần, bậc nào

- **Khi nào:** chỉ khi residual của affine/TAN (sau `clip_and_refit`) vượt ngưỡng (ví dụ RMS >1-2 px ở mép). Với FOV 2.2°×4.0° fast optics (f/3.2), distortion quang học dạng radial/coma thường cỡ vài chục arcsec ở góc → **cần đo trước** (measure-first): solve affine → xem residual map. ASTAP luôn tắt `add_sip` mặc định (`add_sip1=false`, CLI) và chỉ bật khi user yêu cầu.
- **Bậc:** ASTAP dùng **3rd-order cubic cả hai chiều** (`add_sip` :652, `unit_calc_trans_cubic.pas`); Siril internal solver dùng order 1-3 (`trans_order`, `astrometry_solver.c:1413`). Với FOV nhỏ (≤4°): **bậc 2 đủ** (thêm 10+10 hệ số A/B cho mỗi chiều); bậc 3 có rủi ro overfit khi <~30 matches.
- **Rủi ro overfit:** SIP bậc n có (n+1)(n+2)/2 - 3 hệ số/chiều; cần ≥20 quads (ASTAP báo "Not enough quads" nếu <20, `add_sip` :676) và ≥4× số hệ số cho LSQ ổn định. Chiến lược an toàn: solve affine trước → nếu RMS >1 px và có ≥40 matches → thử SIP order 2 → chỉ giữ nếu residual giảm ≥30% (giống log cửa Siril: "try using a lower order or a linear solution" khi không invert được, :344).
- **Format:** WCS TAN + SIP keywords `CTYPE=RA---TAN-SIP`, A/B/AP/BP_ORDER + CD matrix (chuẩn Shupe et al. 2005, ADASS XIV, ASP Conf. 347, 491 — https://ui.adsabs.harvard.edu/abs/2005ASPC..347..491S/abstract; Spitzer docs: https://irsa.ipac.caltech.edu/data/SPITZER/docs/files/spitzer/shupeADASS.pdf).

---

## 5. Tích hợp AstroStack — input/output

**Input cần:**
- 1 ảnh reference (frame đại diện — chọn theo quality gate, xem `reports/research_20261106/25_adjudication.md` §3) đã debayer → mono hoặc trực tiếp từ raw FITS (detect stars trên GRBG mono).
- Seed RA/DEC từ header Seestar (`RA/DEC` keywords) — **có sẵn**.
- Catalog patch: Gaia DR3 (đã có `celestial/catalogs/query.py` k-d tree + `query_gaia_field` TAP với retry/chunk hexagon, AGENTS.md) → cache thành file `parquet` (`celestial/storage.py`) per-field hoặc per-hemisphere; hoặc dùng DB D05-pack kiểu ASTAP (101 MB) tự đóng gói.

**Output cần:**
- `astropy.wcs.WCS` (TAN, CD matrix, CRPIX at center) — extend `celestial/plate_solving.py::_make_wcs` (hiện đang lắp CD từ affine một cách gần đúng: `cd = coeff/cos_dec`, nên dùng formula chuẩn: cd1_1 = -cdelt1×cos(crota1)... theo ASTAP :1934-1937).
- Metadata: RMS (arcsec), #matches, method, conf → lưu kèm master FITS header (CRVAL/CRPIX/CD/CTYPE/PLTSOLVD) để downstream (PCC/SPCC, annotation, star verification) dùng.

**Solve từng frame hay 1 reference?** → **CHỈ 1 reference frame** (đúng plan v5: "ref solved once up front"). Lý do: registration đã cho affine frame→ref; WCS ref + affine = WCS mọi frame (lỗi ghép rất nhỏ). Per-frame solve chỉ cần nếu nghi ngờ dither lớn/rotation frame-to-frame (không phải case Seestar fixed mount).

**Verify star recovery với Gaia:** dùng WCS để chiếu vị trí sao recovered → so với Gaia (cross-match bán kính ~1-2″) → tỷ lệ false/true, flux vs Gmag. Đây là mục tiêu P4 (37_build_order_core_map.md:101).

---

## 6. Lộ trình khuyến nghị + rủi ro

### Lộ trình (phù hợp doctrine "make it work → right → fast")

**P2 gate (trước PC path — theo adjudication):**
1. **Refactor `celestial/plate_solving.py`** → quad-hash (5 ratios scale-invariant, tolerance 0.007) thay vì triangle-sig (giữ grid-hash matching đã có; thêm: 6 distances sort, median longest-ratio filter, skew/XY-ratio skew, clip-and-refit 20 px, 2-pass refine). Python thuần + NumPy là đủ (ms-1s); CPU reference path = golden tests.
2. **Gaia patch cache offline** (`celestial/catalogs/`): query 1 lần per-field (TAP) → lưu parquet; nếu offline chưa có cache → skip WCS với `StackError` loud (không silent fallback — doctrine #5) nhưng vẫn cho stacking chạy (WCS optional).
3. **Wired vào ladder** (degrades: star-match affine OK → nếu star-match fail → restricted plate-solve ref): output WCS + QC (RMS <1″ target, ≥4 matches, tolerance 0.7%).
4. **Verify end-to-end** trên M45 5-frame test (AGENTS.md) + golden test với synthetic patch (đã có pattern tests).

**Sau P2 (không gấp):**
5. Optional `--astap` external engine (dùng khi user cài ASTAP + DB; fallback internal) + `--anet` online optional.
6. SIP order 2 auto khi residual >1 px (chỉ trên ref).

### Rủi ro

| Rủi ro | Mức | Giảm thiểu |
|---|---|---|
| **Legal:** chép code ASTAP (MPL-2.0) phải giữ header/license + source availability; astrometry.net GPLv2; Gaia data usage (ESA) — miễn phí nhưng ghi attribution | trung bình | ưu tiên tự implement theo **mô tả thuật toán** (không copy verbatim) hoặc giữ license notice; external binary = separate process |
| **Tải nặng:** D50/D80 0.9-1.3 GB nếu dùng ASTAP DB; Gaia full patch lớn | trung bình | dùng Gaia cone cache nhỏ (per-field, vài MB-100 MB); D05 (101 MB) đủ cho star-verify nếu độ nhạy cho phép; cung cấp script download 1 lần |
| **Chạy lúc nào:** trước stacking (P2 gate) — chỉ 1 frame; nếu MẠNG mất và chưa có cache → degraded (status rõ ràng) | thấp | pre-cache khi có mạng (hoặc kèm patch M45 trong repo test) |
| **Overfit SIP** với ít sao | thấp | ngưỡng ≥20 quads + order 2 + chỉ giữ khi giảm residual ≥30% |
| **Chính xác không đủ 1″** nếu centroid kém (bin 2, PSF thoái) | thấp | dùng bin 2 giải; second-pass; đo residual thực tế; target "RMS <1″" trong điều kiện tốt, chấp nhận 1-3″ nếu cần |
| **Catalog epoch/proper motion** (Gaia J2016 vs 2026) | thấp | hiệu chỉnh ≥ motion cho patch (hoặc dùng ASTAP D-series epoch J2025) |

---

## Phụ lục — URL chính

- ASTAP site (features, DB selection, news 2026-10-30 multithread): https://www.hnsky.org/astap.htm
- ASTAP databases (sizes): https://sourceforge.net/projects/astap-program/files/star_databases/
- ASTAP source mirror: https://github.com/han-k59/astap (hoặc SourceForge `astap-program`)
- astrometry.net docs (index scale table): https://astrometry.net/doc/readme.html ; service: https://nova.astrometry.net
- SIP: Shupe et al. 2005 ADASS (https://ui.adsabs.harvard.edu/abs/2005ASPC..347..491S/abstract); Spitzer SIP doc (https://irsa.ipac.caltech.edu/data/SPITZER/docs/files/spitzer/shupeADASS.pdf)
- Gaia DR3 archive: https://gea.esac.esa.int/archive/
- Siril (PCC uses WCS): https://gitlab.com/free-astro/siril (local clone `D:\tapcode\research\astro-stackers\siril`)
