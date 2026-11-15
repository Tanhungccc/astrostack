# Research Card — REA Siril: catalog fetch + plate-solve matching (ung bảng P1 blockers)

- Date: 2026-11-15 · Status: findings complete, implementation pending
- Target: `siril-master` (full open-source tree — REA guidance routes complete source repos to direct source analysis; no binary decompilation needed)
- Evidence files (all cited `siril-master/...`): `src/io/remote_catalogues.c`, `src/io/local_catalogues.c`, `src/algos/astrometry_solver.c`, `src/registration/matching/match.c`, `src/registration/matching/atpmatch.h`

## 1. Câu hỏi REA

Siril xử lý thế nào (a) fetch catalog Gaia, (b) plate solve, (c) khớp detection↔catalog — tương ứng 2 blocker P1 của AstroStack (NGC 7293 TAP 500; NGC 7023 solve fail).

## 2. Findings (file:line evidence)

### 2.1 Catalog: local-first binary catalogs, TAP chỉ là fallback
- PCC/SPCC/solve mặc định dùng **local binary catalogs** `CAT_LOCAL_KSTARS / CAT_LOCAL_GAIA_ASTRO / CAT_LOCAL_GAIA_XPSAMP / CAT_LOCAL_GAIA_XPCTS` — `siril_catalog_conesearch` (`io/siril_catalogues.c:613-640`) rẽ nhánh local trước online.
- Format: **KStars binary catalogue + HTM trixel indexing** (`io/local_catalogues.c:20-27` dẫn KStars `Stars#BinaryFormat`; đọc per-trixel `read_trixels_of_target`, HTM qua `io/kstars/htmesh_wrapper.h`). Catalog rộng Gaia DR3 "Siril extract" cài offline bằng `Catalog_Installer.py`.
- Remote TAP/HTTP chỉ fallback; khi server chết thông điệp khuyên dứt khoát dùng local (`io/remote_catalogues.c:655-660`: *"This is not a Siril bug... We highly recommend using a local server such as the optimized Siril extract from Gaia DR3"*).
- Cache CSV online: `cat-idx-ra-dec-radius[-mag].csv` trong `download_cache` (`remote_catalogues.c:679-682`) — cùng hình thái cache CSV của AstroStack.

### 2.2 Plate solve: tolerant pattern matching + iterative recentering + near-solve
Pipeline `plate_solver` (`algos/astrometry_solver.c:886+`):
1. **Detection**: `peaker` trên brightest `BRIGHTEST_STARS`(≈500), CFA lấy **green-only** (`interpolate_nongreen`), downsample tuỳ chọn; ngưỡng mag adaptive theo mật độ: `compute_mag_limit_from_position_and_fov(ra,dec,fov,BRIGHTEST_STARS)` (`:213-218`) — *Galactic-plane aware*, không mag cứng.
2. **Matcher**: `siril_platesolve` (`:1343`) → `match_catalog` (`:1421`): lấy top **60** (`AT_MATCH_CATALOG_NBRIGHT`, `astrometry_solver.h:10`) brightest mỗi list, gọi **`new_star_match`** = package *match* của **Michael Richmond** (`registration/matching/match.c`, GPL; `atpmatch.h:97` `AT_MATCH_STARTN_LINEAR=6`) — **similar-triangles point matching** (`atFindTrans` + `atMatchLists`), invariant translation+rotation+scale trong biên `±percent_scale_range` quanh scale seed. Đây là điểm mấu chốt: matcher **chịu được seed lệch** — khác quad-hash của AstroStack (match-all-or-nothing quanh anchor).
3. **Iterative recentering**: sau linear match, **reproject catalog tại tâm vừa giải**, re-match, ≤ `max_trials=5` đến `CONV_TOLERANCE` (`:1478-1497`). Cone ban đầu chỉ cần "chạm" nghiệm.
4. **Sanity gate**: `check_affine_TRANS_sanity` + `check_affine_TRANS_scale` trong biên scale (`:1444-1452`) — tự vệ chống nghiệm giả (đúng bài học nghiệm giả NGC 7023 của AstroStack).
5. **Near-solve** (`:1241`): nếu tâm nghiệm lệch catalog center > 0.15·FOV → **re-fetch catalog tại tâm mới** + quét **grid centers song song** (thread pool, timeout `max_seconds_run`), mag level `BRIGHTEST_STARS/10`, rồi solve lại từ tâm đó.
6. **SIP**: fit bậc cao bằng `re_star_match` sau khi linear hội tụ; fail → `SOLVE_LINONLY` (giữ linear).
7. **Flip**: phát hiện và lật ảnh + `flip_bottom_up_astrometry_data` khi WCS nói ảnh bị mirror (`:1090-1105`) — AstroStack chưa có nhánh tương đương.

## 3. Giải pháp cho 2 blocker (thiết kế)

### A. NGC 7293 — TAP 500 (fetch reliability)
- **A1 (ngay, infra có sẵn)**: seed cache đúng cone `(336.5076, −19.9900, r≥2.25)` khi TAP window tốt; retry-loop đã viết trong seed script. Blocker còn lại chỉ là thời điểm mạng (nay WinError 10060 = mạng tới Gaia sập hoàn toàn từ host).
- **A2 (theo Siril, giảm phụ thuộc TAP)**: **adaptive/density mag limit** — chỉ fetch đủ mag cho ~500 sao/FOV thay vì G<16 cứng trên 15 deg² (7k+ rows); cộng **mag-paging** (12→14→16, cache per-mag) để query nhỏ dần, hợp với chunking không gian hiện có.
- **A3 (đích, matching Siril)**: mở rộng hệ patch local (đã có `data/catalogs/gaia_dr3/v1`) — precedence vendored→CSV→network của `GaiaCatalogProvider` là đúng hướng Siril; bench/production nên đi qua patch local trước.

### B. NGC 7023 — plate solve fail (detection↔catalog mismatch)
- **B1 (bằng chứng đã có)**: quad-hash (mọi scale) + triangle + `solve_field` coarse + mirror variants **đều fail/xâm giả** với catalog r=1.8°/mag14 quanh seed — không phải lỗi catalog size (quad-hash scale-invariant), không phải mirror đơn thuần. Root cause còn mở: seed/framing sai, hoặc detection trên master này không tương ứng Gaia.
- **B2 (theo Siril — P2 candidate "tolerant WCS matcher")**: implement (reimplement sạch, không copy GPL) **bounded similar-triangle matcher** (Groth 1986 / Valdes-style, ref Richmond match.c): top-60 vs top-60, triangle-space tolerance, scale bounds, RANSAC-lite + LSQ affine → sanity gate → **iterative recentering ≤5** → near-solve grid + re-fetch tại tâm mới. Verify: cross-check metric (full-xmatch ≥ N + median residual ≤ tol) **trước khi tin nghiệm** — anti-false-solution là gate bắt buộc.
- **B3 (fallback offline-free)**: astrometry.net client có sẵn (`celestial/astrometry_net.py`) — cần `AN_API_KEY` từ user.

## 4. Verification plan (khi triển khai B2)
- Synthetic: rotation+flip+scale±15%+seed lệch 2° → solve đúng, cross-check pass; seed lệch ngoài → fail loud typed.
- Real: NGC 7023 (case khó hiện tại) + 3 field canon → FWHM/star-peak so với translation baseline; benchmark vs quad-hash (gate ≥: thêm % frame solve được, không regress rms).
- CPU-only trước (doctrine #10); không GPU ở tầng này.

## 5. Open questions
1. Root cause B1 thật: seed sai hay detection lệch? — quyết định bằng blind search catalog r=6° mag≤10.5 (query nhỏ) khi mạng Gaia sống lại.
2. Có nên port htmesh/KStars format cho patch store lớn (thay parquet)? — nghiên cứu riêng, không gấp.
3. `solve_field` (coarse) nên nâng cấp cùng matcher mới hay bỏ? — quyết định khi B2 có parity.
