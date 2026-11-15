# Research Card — Offline-first Gaia: pack-based strategy (papers + Siril/ASTAP evidence)

- Date: 2026-11-15 · Status: approved for implementation
- Target: catalog access layer (`celestial/catalog_provider.py`, `catalogs/`, `gaia_patch.py`) + PCC/solve offline operation
- Build-on: card 41 (REA Siril), digests `07_astap_algorithms.md` (H18/tile format verified), `13_registration_astrometry.md`, `20_licensing_matrix.md` (Gaia license verified)

## 1. Goal

Toàn bộ plate solve + PCC chạy **offline sau một lần cài dữ liệu**; TAP không còn là dependency của vận hành (chỉ còn là công cụ build-once). Người dùng zero-network vẫn solve + color-calibrate được.

## 2. Nghiên cứu ngoài (verified)

### 2.1 Siril HEALpixel Catalog Format — spec mở, mời bên thứ ba dùng
- **Spec**: arXiv **2501.12466** *"Specification for the Siril HEALpixel Catalog Format"* (Zenodo 14697486). Header cố định **128 bytes**: title 48B; Gaia version enum (DR1..DR5); `uint8` HEALpix indexing level (Siril dùng 8); `uint8` **catalog type: 1=astrometric, 2=xp_sampled, 3=xp_continuous**; chunking bytes (chunked level, ví dụ 48 file = chunk level 1); `uint32`… Spec ghi rõ *"applications other than Siril use local values ≥128"* — tức format được thiết kế cho bên thứ ba đọc/viết.
- **Astrometric extract** (Zenodo **14692304**, 1.1 GB bz2 / ~1.5 GB installed): HEALpix level-8, **≤127 brightest per level-8 pixel, mag ≤ 20** — thiết kế **even-density** thay vì mag-limit toàn trời; đủ solve mọi field trừ ultra-deep, dùng được cho PCC.
- **Offline SPCC catalog** (Siril ≥1.4): Gaia DR3 `xp_sampled` extract, **chunked 48 file (HEALpix level 1)** — có phổ XP ⇒ BP-RP ⇒ PCC offline (readthedocs spcc.html).
- Installer: `Siril_Catalog_Installer.py` — cài theo toàn trời / theo latitude / theo theme; local catalog được **ưu tiên hơn remote** khi có (platesolving.rst).

### 2.2 ASTAP star databases — density-limited, có photometry
- D05/D20/D50/D80: **giới hạn theo mật độ** (500/2000/5000/8000 sao/deg²), epoch 2025, **sâu tới mag 21 ở vùng thưa**; D50 ≈ 951 MB (1476 tiles 0.5–1°); "Should be always enough database stars for navigation" (hnsky.org/astap.htm). Nguồn: SourceForge `astap-program/star_databases` (+ repack `open-astro/sky-data` GitHub releases).
- **V50/V05 photometry databases**: Johnson-V + **Gaia BP-RP**, density 5000/500 sao/deg² — bộ màu cho PCC-analog offline.
- Format record 5/6-byte (RA 3B, DEC 2B, +B−V byte), sort bright→faint theo nhóm 0.1 mag, block cache — verified trong digest 07 từ source ASTAP; parse được bằng numpy.

### 2.3 Papers (matcher + blind solve)
- **Groth 1986, AJ 91, 1244** — pattern-matching đầu tiên scale-invariant (triangles); scaling O(n³·m³) xấu nhưng đúng spirit (astrometry.net/biblio).
- **Valdes et al. 1995, PASP 107, 1119 (FOCAS)** — matching chịu **rotation + scale + inversion (flip!)** + magnitude passband khác nhau — bao phủ cả nghi vấn mirror của ta.
- **Pál & Bakos 2006, PASP 118, 1474** — biến thể thực dụng đã test real-world.
- **Lang et al. 2010, AJ 139, 1782 (Astrometry.net)** — blind solve bằng index files; nhiều trăm sources, dùng 50–300 brightest (digest 13).
- Tabur 2007 (PASA 24, 189) — tối ưu tốc độ triangle matching.
- KStars/HTM: Kunszt–Szalay–Thakar 2001 (HTM); Siril dùng KStars binfile + htmesh (card 41).

### 2.4 License (verified, digest 20:53)
- Gaia DR3: **CC BY-SA 4.0**; credit ESA/Gaia/DPAC bắt buộc khi công bố.
- **Cache/pack per-user ⇒ không phải redistribution** ⇒ không rơi share-alike. **Bundling vào exe ⇒ phải CC BY-SA + credit** → giữ packs là *user-installed* (như Siril installer), không đóng gói.
- Siril catalog: cite Zenodo record; ASTAP databases: "free if credit is given" (ESA data, compiled Han Kleijn) → ghi credit.

## 3. Thiết kế: bậc thang catalog offline cho AstroStack

| Bậc | Nguồn | Cơ chế | Trạng thái |
|---|---|---|---|
| **L0** | Vendored per-field patches (`data/catalogs/gaia_dr3/v1` parquet) | `GaiaCatalogProvider._query_vendored` | có |
| **L1 (mới)** | **Packs bên thứ ba**: Siril astrometric extract; Siril SPCC xp_sampled chunks; ASTAP D50/V50 | **Reader adapter** đọc trực tiếp format pack (spec arXiv 2501.12466; tile recipe digest 07) hoặc import một lần vào patch store | cần làm |
| **L2** | Per-user TAP-built cache (CSV) | `query_gaia_field` + mag-paged, resumable, detached | có, cần mag-paging |
| **L3** | Network TAP | `_fetch_gaia_field_network` | có |

Quy tắc precedence giữ nguyên (L0 → L1 → L2 → L3); `coverage()`/preflight nhìn thấy cả L1. **Không dùng TAP trong vận hành**: solve/PCC chỉ chạm L0/L1/L2.

## 4. Work items

1. **`SirilCatalogReader` (L1) — DONE 2026-11-15**: `celestial/catalogs/siril_pack.py` — header 128B parse/serialize (spec byte-golden test §6), index cumulative uint32, conesearch theo §7 (pixel touching → consecutive ranges → read → **post-filter angular per spec**), record 16B astro + 701B xpsamp, decode contract khớp Siril (`value = half / 10**fexpo`, verified từ `io/remote_catalogues.c:743`), writer cho golden roundtrip (dùng được cho type ≥128 của ta), `xp_sampled_to_bp_rp` prototype tam giác BP/RP (cần calibration về sau), third-party dtype injection. 11 tests (`tests/test_siril_catalog_format.py`); `astropy-healpix` thêm vào dependencies (BSD). Attribution: `data/catalogs/ATTRIBUTION.md`.
2. **(tiếp) Tải pack thật + integration offline — DONE 2026-11-15**: pack Zenodo 14692304 (sha256 OK, 1.52 GB decompressed) tại `data/catalogs/siril/`; **NESTED numbering xác nhận trên dữ liệu thật** (ang2pix(decoded) == grouping); conesearch M45 40k / NGC7293 40k / NGC7023 12.8k sao **23–78 ms, zero network**; `GaiaCatalogProvider` precedence vendored → pack → CSV → network; `ASTROSTACK_SIRIL_PACK` (unset=default, non-empty=explicit, empty=disable + conftest kill-switch hermetic); wrapper `query_gaia_field` nhận nhãn `siril_pack` (bug: rơi xuống network khi offline). Full suite 1538/0.
   - **B1 retest**: solve NGC 7023 với pack 1892 sao vẫn `wcs_no_match` ⇒ xác nhận blocker là matcher (B2), đúng card 41.
3. Patch builder v2 — density cap (≤127/px).  
4. Mag-paging cho L2 fetch.  
5. GUI Catalog Installer (P5).

## 5. Ảnh hưởng tới 2 blocker P1
- **NGC 7293 / NGC 7023 bench**: chạy qua **L1 packs ⇒ zero TAP**. NGC 7023 còn cần solve (card 41 B2 tolerant matcher) — pack chỉ bỏ blocker fetch, matcher là blocker riêng.
- Sau L1: bench 3 field chay offline; siết ngưỡng gate bằng số thật.

## 6. Verification plan
- Reader golden tests (spec-header byte-level).
- Roundtrip writer (value ≥128) → reader parity.
- Integration: solve + PCC trên M45 với packs, **tắt env mạng** ⇒ kết quả khớp run online (tolerance float32).
- License review trước khi thêm bất kỳ pack download tự động nào.

## 7. Open questions
1. Siril SPCC xp_sampled chunk format chi tiết (sau header 128B) — cần đọc spec PDF 14697486 + test pack thật.
2. Giữ packs ở format gốc (adapter) hay import vào parquet (consolidate)? — đề nghị: adapter-first (không nhân bản dữ liệu 1.5GB), import chỉ cho subset theo theme.
3. TAP flaky hiện tại: có nên build L0 patches theo theme (Milky Way, M45/7023/7293 fields) ngay khi mạng sống, thay vì per-field on-demand?
