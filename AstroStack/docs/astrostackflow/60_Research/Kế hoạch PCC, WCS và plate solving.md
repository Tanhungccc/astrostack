---
tags: [nghien-cuu, ke-hoach, thien-van, mau-sac, astrometry]
aliases: [Kế hoạch PCC WCS, PCC WCS plate solving plan, Rủi ro PCC WCS]
cap-nhat: 2026-11-16
nguon:
  - reports/research_20261106/44_research_card_pcc_v2_xp_spectra_physics.md
  - reports/research_20261106/47_research_card_psf_chromatism_verdict.md
  - src/astrostack/celestial/calib/pcc_v2.py
  - src/astrostack/celestial/calib/star_integrity.py
  - src/astrostack/celestial/catalog_provider.py
  - src/astrostack/photometry.py
  - src/astrostack/cli.py
  - git log 0ffb34c..937b7ce
  - src/astrostack/celestial/pcc.py
  - src/astrostack/photometric_calib.py
  - src/astrostack/color_calib.py
  - src/astrostack/celestial/plate_solving/solver.py
  - src/astrostack/registration/wcs_bootstrap.py
  - src/astrostack/cli.py
  - src/astrostack/gui/main_window.py
  - src/astrostack/celestial/catalogs/
  - data/catalogs/gaia_dr3/v1/
  - docs/astrostackflow/00_Index/Canon — Đã chốt.md
  - docs/astrostackflow/20_Modules/celestial.md
  - docs/astrostackflow/30_Algorithms/Plate solve quad-hash.md
  - docs/astrostackflow/60_Research/Kiểm kê thuật toán và kế hoạch vượt Siril.md
---

# Kế hoạch PCC, WCS và plate solving

> [!progress] Tiến độ P1 (2026-11-15)
> - **P1.1 DONE** — `GaiaCatalogProvider` là interface chính thức; regression network path đã ghim test (bug latent `ra_deg`/`CoverageInfo.complete` trong working tree đã sửa).
> - **R-CAT-2 DONE** — `assess_catalog_readiness()` (`catalog_provider.py`): 3 trạng thái `ok/insufficient_stars/uncovered` + guidance, offline-only, test ghim.
> - **R-CAT-3 DONE** — parity CSV↔vendored↔`GaiaStar` (`tests/test_catalog_schema_parity.py`): float32 tolerance, strict mag filter, cone, source_id semantics (vendored không có `source_id` — đúng contract `build_patch`).
> - **P1.2 DONE** — `photometry.py` + PCC dùng chung (commit `0ffb34c`).
> - **P1.3 core DONE** — gates (`min_matches`, `max_outlier_ratio=1/3`, gain bounds 0.5–2.0, r² warn-only) + `PCCProvenance` + `fallback_reason` + linear contract (`assume_linear`) trong `photometric_color_calibration`; card `reports/research_20261106/40_research_card_p1_pcc_gates_preflight.md`.
> - **P1.4 core DONE (2026-11-15, phiên 2)** — CLI `color-calibrate`: preflight + guidance in stdout, provenance/fallback in header cards `PCCSRC`/`PCCRSN`, `--no-fallback` giờ raise typed `StackError` (exit 2) thay vì rơi im lặng vào gray_world; fix latent: stacked RGB cube 3-axis làm `WCS(header)` 3-dim ⇒ Gaia path luôn fallback — giờ slice celestial axes như `cmd_spcc`. GUI `_download_gaia_field`: preflight trước khi tải, offline+uncovered báo guidance thay vì "cached 0 sao". `spcc` (cli_advanced) đã typed sẵn.
> - **Quyết định pcc.py (2026-11-15, phiên 3): DEPRECATE → LEGACY** — module docstring ghi rõ; không harden (doctrine #7 một-thuật-toán-một-implementation; không caller ngoài export; gates đã sống ở `photometric_calib`). Không wire vào auto flows.
> - **Bench thực địa (phiên 3, một phần)** — M45 đo được: `pairs=14, outlier_ratio=0.286 (4/14), r²=(0.883, 0.986), gains=(0.80, 0.94, 1.00)` → default gates PASS (0.286 sát nhưng dưới 1/3; r² 0.883 ≫ warn 0.5) — anchor thực địa đầu tiên cho ngưỡng 1/3. mag16: TAP 500 → fallback `star_wb` có nhãn (bằng chứng production-flow). **NGC 7293/NGC 7023 BLOCKED**: TAP 500 kéo dài ~40+ phút (full-field + hex-chunk; query nhỏ r≤2.24 mag12 vẫn qua lúc khác), NGC 7023 plate-solve fail (quad-hash no match mọi scale 3.4–4.5; triangle trả nghiệm giả 24"/px). Chi tiết `scripts/bench_pcc_gates_20261115.py` + `pcc_gate_bench_20261115.json`.

> - **Offline-first Gaia (phiên 4, card 42)** — hướng đi đã chốt: bậc thang L0 vendored → **L1 packs bên thứ ba (mới: Siril astrometric extract Zenodo 14692304 + SPCC xp_sampled chunks; ASTAP D50/V50)** → L2 per-user cache (mag-paged) → L3 network. Spec Siril mở (arXiv 2501.12466, 128B header, mời bên thứ ba dùng); giải pháp **density-cap per HEALpix** (≤127/px thay mag-limit) cho patch builder v2 — hết vấp TAP row-limit. Solve/PCC chạy offline hoàn toàn sau khi cài pack; TAP chỉ là build-once. License: per-user pack = không redistribution (an toàn CC BY-SA); bundling sau này phải kèm credit.

> - **Card 44 — PCC v2 engine (2026-11-15, `c3d4bee`)** — clean-room reimplement phần vật lý của Siril SPCC: `celestial/calib/synphot.py` (XP spectra × sensor response × white point) + `calib/psf_photometry.py` (forced-PSF, σ dùng chung 3 kênh) + `PCCv2Params`/`PCCProvenance` có `engine`, `scatter_dex`, **`sigma_gains`** (Siril không trả độ bất định). Parity head-to-head: M45 2.2%, NGC 7023 0.6%, M33 7.5%. Surface: CLI `color-calibrate --pcc-engine v2` (opt-in, mặc định v1). Card: `reports/research_20261106/44_...md`.
> - **Card 47 — nghiệm vụ PSF/sắc sai (2026-11-16, `937b7ce`)** — đo 4 field (M45, NGC 7023, M33, Helix sạch) với estimator ghim cửa sổ: **Δσ(B−R) = 0.000–0.040 px**, không field nào có bằng chứng "blue bloat" → **bác** đề mục chromatic COG. Việc "PSF" thật là **chọn estimator** (aperture r=6 / per-channel σ giảm scatter tới 2.9× trên M45) và **white reference** (swing 18% trên K_R Helix). P0 đi kèm: `calib/star_integrity.py` gate `no_stellar_signal` (peak/sky ≥ 2.0) chặn PCC chạy trên master mất sao.

> [!summary] Mục tiêu
> Đưa PCC/WCS/plate solving từ "dùng được từng phần" thành pipeline có **độ tin cậy đo được, offline-first, provenance rõ, và contract thống nhất** giữa CLI/GUI/stack. Kế hoạch này ưu tiên: **(P1) PCC offline + nền tảng photometry/catalog**, **(P2) hạ tầng detector chung**, **(P3) WCS propagation end-to-end**, **(P4) SPCC**, **(P5) annotation/reporting**. Không làm ngược thứ tự trừ khi có blocker có bằng chứng.

> [!important] Ràng buộc (theo [[Canon — Đã chốt]] / [[Coding doctrine]])
> - Chỉ biến đổi pixel khi có mô hình vật lý, provenance, opt-in và gate (flux/PSF/phantom). PCC/SPCC là hiệu chuẩn màu dựa trên catalog/photometry, không phải "AI fill".
> - Ảnh đầu vào PCC phải **linear** (chưa stretch phi tuyến). Sai không gian màu/độ sáng là lỗi hệ thống, không phải tuỳ chọn thẩm mỹ.
> - Không silent fallback: thiếu WCS/catalog/sao khớp/phép đo không tin cậy phải **raise hoặc telemetry-loud + trạng thái rõ**; không trả kết quả "trông ổn" mà không có bằng chứng.
> - Một thuật toán/một contract đo sao/photometry dùng chung (adapter migration), không nhân bản heuristic rẽ nhánh âm thầm.

## 0. Hiện trạng (grounded, 2026-11-14)

| Mảng | Trạng thái quan sát được trong mã | File / điểm neo |
|---|---|---|
| PCC (photometric, Gaia) | `photometric_color_calibrate` detect sao bằng `quality.star_detection.detect_stars_log`, plate solve gray (`solve_plate`), lấy cặp sao từ `sol.matches` + chiếu WCS (`wcs.all_world2pix`), đo flux aperture tròn `r=4` trừ median nền hình vuông `2r+4`, neutralize nền rồi fit model (`fit_photometric_model`) trên `StarMatch(measured_flux, gaia.bp_rp)`; fallback `star_white_balance` nếu match < 5 | `src/astrostack/celestial/pcc.py` |
| PCC/SPCC infra | `photometric_calib.py` có `GaiaStar/StarMatch/PhotometricCalibrationResult`, query Gaia (`astroquery`) + cache CSV tại `~/.astrostack/gaia_cache` (chọn cache phủ dày nhất theo offset+radius/mag; RA wrap), helper BP-RP→temp→RGB, và fit photometric model | `src/astrostack/photometric_calib.py` |
| Color calib (non-photometric) | Đường hiệu chuẩn màu khác tồn tại (`color_calib.py`, CLI `color-calibrate` chọn Gaia/photometric hoặc star white balance) | `src/astrostack/color_calib.py`, `src/astrostack/cli.py` (`_run_color_calibrate`, cmd `color-calibrate`) |
| Plate solving | Quad-hash solver offline, seed RA/Dec + scale nominal, typed errors (`wcs_seed_missing/wcs_no_catalog/wcs_few_stars/wcs_no_match/wcs_clip_exhausted/wcs_sanity_failed...`), dựng TAN WCS + SIP; solve core `solve_from_pixels` tách khỏi detect | `src/astrostack/celestial/plate_solving/solver.py` |
| WCS bootstrap (registration ladder) | Rung giải WCS tham chiếu (memoized) và đăng ký cặp qua compose WCS; catalog inject được; invoked có thứ tự trong ladder; per-frame WCS relative có thể compose từ ref WCS + affine | `src/astrostack/registration/wcs_bootstrap.py` |
| Catalog nội bộ | `celestial/catalogs/` có `CatalogQuery` (k-d tree, cone/batch, spherical), `gaia_patch.py`, importer/query; dữ liệu local có `data/catalogs/gaia_dr3/v1/*.parquet` + `index.json` | `src/astrostack/celestial/catalogs/query.py`, `.../gaia_patch.py`, `data/catalogs/gaia_dr3/v1/` |
| GUI/CLI WCS usage | GUI đọc/plate-solve/annotate/PCC theo WCS/cache; CLI có stack-time/command WCS bootstrap và color-calibrate. **Propagation/contract end-to-end giữa output FITS header ↔ GUI/CLI consumers ↔ layout chưa được coi là đã đóng** (cần audit có bằng chứng). | `src/astrostack/cli.py`, `src/astrostack/gui/main_window.py` |
| Star detection | Nhiều detector/heuristic: `quality/star_detection.detect_stars_log` (PCC đang dùng), `detection/source_extraction.py`, detector phục vụ registration/lattice/phase — API và ngưỡng chưa thống nhất | `src/astrostack/quality/`, `src/astrostack/detection/`, `src/astrostack/registration/` |

> [!note] Bằng chứng vận hành đã biết
> Gaia TAP rộng+mờ có thể 500 → retry/chia hexagonal 7 ô R/2; chọn cache offline theo phủ dày nhất + RA wrap (xem [[celestial]], commit `14a75b6` `ASTROSTACK_GAIA_OFFLINE` nêu "sparse cache is the offline answer" — cần thống nhất chiến lược cache/offline trong plan này).

## 1. Rủi ro và khoảng trống cần theo dõi

> [!info] Trạng thái từng R-ID (reconcile 2026-11-16, xem §2.0 cho bằng chứng commit)
> | Đã đóng | Một phần / còn mở |
> |---|---|
> | R-CAT-1 (provider + precedence), R-CAT-2 (`assess_catalog_readiness`/`coverage()`), R-CAT-3 (`test_catalog_schema_parity.py`), R-PCC-3 (gates `min_phot_stars`/scatter dex/gain bounds + `no_stellar_signal`), R-PCC-4 (`assume_linear` + `PCCProvenance.linear_input`) | **R-PCC-1**: contract aperture xong (`photometry.py`: annulus cấu hình, nền median+MAD, flags `saturated`/`crowded`/`edge`/`bad_background`), nhưng **path v2 dùng `psf_photometry.py` chỉ có flag `near_edge`** — chưa saturation/crowding trong PCC v2 · **R-PCC-2**: mới ở `photometry.py` (`saturation_adu` param tường minh, không default ẩn) · **R-PCC-5**: model + σ_K có, thiếu QE/filter data + extinction + model-version · **R-WCS-1/2/3/4**: có wiring test + fail-loud, thiếu ma trận propagation + RMS/SIP gate · **R-INFRA-1**: chưa làm (P2) · **R-INFRA-2**: `PCCProvenance` đã có n_detected/n_catalog/scatter_dex/sigma_gains, chưa có n_rejected theo lý do · **R-INFRA-3**: đóng cho catalog, còn mở cho solve/detect · **R-INFRA-4**: CPU-only, chưa có GPU photometry |

### R-PCC (Photometry / Color)
| ID | Rủi ro / khoảng trống | Ảnh hưởng | Trạng thái cần đạt |
|---|---|---|---|
| R-PCC-1 | **Aperture/background không nhất quán**: PCC dùng aperture tròn cố định + nền median vuông; không có annulus/crowding mask/PSF-aware flux; detector và đo flux tách rời registration/quality | Gain màu lệch khi sao dày, nebula, gradient nền, seeing khác nhau | Photometry module dùng chung: aperture/annulus cấu hình, ước lượng nền robust, cờ crowding/nebula contamination |
| R-PCC-2 | **Saturation / non-linear / clipped pixels** | Sao bão hoà kéo sai tỉ số kênh; PCC cho kết quả giả ổn định | Loại/cờ sao bão hoà theo ngưỡng + profile; báo `n_rejected_saturation` trong provenance/telemetry |
| R-PCC-3 | **Thiếu cổng chất lượng match/WCS residual**: fallback chỉ dựa `n_matched < 5`; chưa có gate RMS/dispersion/outlier rate/mag consistency | Match sai hình học → gain sai nhưng vẫn áp dụng | Gate đa tiêu chí: `n_matched`, RMS/median residual (px/arcsec), inlier ratio, phân bố màu/sáng, sanity gain range; fail loud hoặc hạ cấp có nhãn |
| R-PCC-4 | **Tính đúng của không gian linear/pre-stretch** chưa được ép thành contract ở mọi lối vào (CLI/GUI/postprocess) | PCC trên ảnh đã stretch cho màu sai hệ thống | Assert/telemetry trạng thái linear; chặn hoặc cảnh báo typed khi input không linear (trừ mode tường minh) |
| R-PCC-5 | **Sensor QE / filter / color terms / extinction** chưa mô hình hoá (SPCC-level) | PCC Gaia BP-RP xấp xỉ nhưng sai với hệ lọc/sensor thực | SPCC (P4): dữ liệu QE/filter, mô hình chuyển đổi, provenance model version |

### R-CAT (Catalog / Offline)
| ID | Rủi ro / khoảng trống | Ảnh hưởng | Trạng thái cần đạt |
|---|---|---|---|
| R-CAT-1 | **Hai chiến lược catalog/cache**: `photometric_calib` dùng CSV `~/.astrostack/gaia_cache` (+ online astroquery); `data/catalogs/gaia_dr3/v1/*.parquet` và `celestial/catalogs/*` là nguồn nội bộ khác; `ASTROSTACK_GAIA_OFFLINE` cần contract rõ | Kết quả/phủ khác nhau theo máy/cache; offline không tái lập | Một abstraction truy cập catalog (offline-first) với precedence rõ: vendored/packaged patch → user cache → network opt-in |
| R-CAT-2 | **Coverage / mag depth / field size**: cache thưa hoặc mag limit thấp → `wcs_few_*`/match yếu; không có metric "đủ sao dùng được" trước solve/PCC | PCC thất bại im lặng ở cảm nhận người dùng hoặc phải online | Preflight: ước lượng mật độ sao kỳ vọng trong FOV/mag; chọn patch sâu hơn hoặc báo thiếu dữ liệu có hướng dẫn |
| R-CAT-3 | **Sai khác schema/đơn vị** (RA/Dec deg, mag, BP-RP, source_id) giữa CSV/parquet/query API | Match/fit sai âm thầm | Typed catalog record + validation + test parity CSV↔parquet↔query |

### R-WCS (Astrometry / Propagation)
| ID | Rủi ro / khoảng trống | Ảnh hưởng | Trạng thái cần đạt |
|---|---|---|---|
| R-WCS-1 | **WCS propagation end-to-end chưa được chứng minh**: FITS header stack output, CLI report, GUI annotate/overlay/PCC reuse, layout (3,H,W)/(H,W,3) consumers | WCS "solve được" nhưng bước sau không thấy/dùng sai | Ma trận propagation + tests: solve → write header → reopen → annotate/PCC/reproject dùng đúng |
| R-WCS-2 | **Chất lượng WCS (RMS/pointing/SIP)** chưa thành gate/provenance chuẩn; SIP bậc cao có thể overfit | Annotation/PCC lệch mép trường, nhất là méo quang học | Báo RMS (px), n_inliers, SIP order, sanity checks; từ chối/hạ cấp khi RMS vượt ngưỡng cấu hình |
| R-WCS-3 | **Distortion / SIP edge effects**: solver fit SIP nhưng consumers có thể giả định TAN thuần hoặc bỏ SIP; composition WCS↔affine có thể tích luỹ sai | Sai vị trí sao ở góc ảnh; warp/WCS mismatch | Test tổng hợp có méo; đảm bảo mọi đường pixel↔world dùng cùng WCS object/API; document giới hạn affine-vs-WCS |
| R-WCS-4 | **Seed/scale/fov assumptions** (Seestar nominal 3.74"/px ±20%, header RA/DEC) | Thiết bị/scale khác fail | Param hoá seed/scale từ metadata/args; typed reason khi outside assumption |

### R-INFRA (Detection / Architecture / Observability)
| ID | Rủi ro / khoảng trống | Ảnh hưởng | Trạng thái cần đạt |
|---|---|---|---|
| R-INFRA-1 | **Detector API không thống nhất** (quality LoG, detection region-based, registration star extract) | PCC/solve/quality đo khác "sao" → match và metric không so sánh được | `StarDetection`/`DetectedSource` contract + adapters; config profile theo use-case nhưng cùng schema kết quả |
| R-INFRA-2 | **Match quality metrics thiếu hoặc rải rác** | Không audit được vì sao PCC tốt/xấu | Telemetry chuẩn: n_detected, n_catalog, n_matched, n_rejected{sat,crowd,edge,low_snr,outlier}, RMS, gains, model, catalog source, linearity flag |
| R-INFRA-3 | **Tái lập/hiệu năng**: query online, solve lặp, detect lặp giữa các bước GUI/CLI | Chậm, khác kết quả giữa lần chạy | Cache có key (field/radius/mag/WCS/detector params) + provenance; không cache sai ngữ cảnh |
| R-INFRA-4 | **Parity CPU/GPU và determinism** cho bước astrometry/photometry mới | Khác số giữa backend | Math cores pure + golden/parity tests khi thêm đường GPU/fast-path (sau CPU reference) |

## 2. Kế hoạch thực thi (theo thứ tự ưu tiên)

### 2.0 Trạng thái thực thi (reconcile 2026-11-16 — bảng này thắng các mô tả cũ bên dưới)

| Pha | Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|---|
| P1.1 | Catalog abstraction offline-first | **ĐÓNG** | `celestial/catalog_provider.py::GaiaCatalogProvider` — bật thang vendored parquet → Siril L1 pack → CSV cache → network chỉ khi opt-in; `assess_catalog_readiness` preflight + `coverage()`; `query_gaia_field` còn là wrapper. Commits `0ffb34c`, `bff41a1`, `263206e`, `7c0ee70`; nhóm test catalog/Gaia/WCS bootstrap 34 pass (2026-11-16) |
| P1.2 | Photometry contract | **ĐÓNG (aperture)** — PSF path riêng, chưa A/B | `src/astrostack/photometry.py::measure_star_photometry(image_linear, detections, params)` dùng chung `celestial/pcc.py` / `color_calib.py` / `photometric_calib.py`; `calib/psf_photometry.py` (forced-PSF + flags) là path của PCC v2. Hai estimator song song → N-47a |
| P1.3 | PCC gates + provenance | **ĐÓNG + mở rộng** | `PCCv2Params` (min_phot_stars, warn/fail scatter dex, gain bounds, `gain_not_significant`); `PCCProvenance.engine/scatter_dex/sigma_gains/sensor_profile/white_ref/linear_input`; gate mới `no_stellar_signal` (`calib/star_integrity.py`, `tests/test_star_integrity.py` 8 test, commit `937b7ce`) |
| P1.4 | CLI/GUI surface | **MỞ — còn GUI + `cmd_spcc`; đã đổi thành auto, không selector** | CLI v2 opt-in tại `cli.py:2075-2085` (`--pcc-engine v2`, `--white-ref`), **mặc định vẫn v1**. GUI chỉ có combo `none / star-wb / PCC (Gaia)` và đường PCC gọi `apply_post_colour` → **v1**; `cli_advanced.cmd_spcc:746` cũng v1. Hướng sửa theo directive của user: **app tự chọn engine** (N-47d), không bắt user chọn |
| — | `celestial/pcc.py` → legacy | ĐÓNG | `d8b9267 chore(pcc): P1 closure — pcc.py deprecated to legacy` |
| P2 | Detector chung (`DetectedSource`) | **CHƯA LÀM** | không có `DetectedSource`/`StarDetection` trong `src/`; detector vẫn rải: `quality/star_detection.detect_stars_log`, `registration/star_alignment.detect_stars`, `ai/real_holdout.detect_stars`, `detection/source_extraction` |
| P3 | WCS propagation end-to-end | **MỘT PHẦN** | `test_wcs_wire.py` (production wiring bootstrap→`stack_fits(wcs_header=...)`), `test_wcs_bootstrap.py`, `test_fused_wcs.py` (N5), `test_wcs_loud.py` (S7); `solve_plate_auto` (`a9c1498`). **Chưa**: ma trận write→reopen→GUI annotate/PCC/reproject + audit SIP-vs-TAN ở consumer |
| P4 | SPCC | **ĐẾN SỚM, ĐỔI ĐƯỜNG** (thuật toán xong, dữ liệu chưa) | card 44: `calib/synphot.py` XP spectra × sensor + white point + σ per gain; parity 0.6–7.5%. Sensor profile dạng short-name **đã chạy** nhờ bundled `calib/profiles/generic_osc_uvir.json`; **thiếu để đóng P4**: thư mục user-install `data/calib/sensor_profiles/` (mặc định của `PROFILES_DIR`) **chưa tồn tại trong repo** ⇒ `sed:<short-name>` và profile người dùng cài fail loud (phải dùng dạng đường dẫn, như bench đang làm: `sed:<path>/wb_avg_spiral.json`); chưa có model-version trong provenance; chưa có extinction |
| P5 | Annotation CLI/report | **MỘT PHẦN** | `d530922 feat(annotate): P1 CLI/report path + fix silent-empty projection bug` (đóng nợ "annotation chỉ có GUI"); GUI đã dùng provider; chưa nối PCC-v2 provenance/gates |

**Tiến độ tổng thể:** P1 ≈ 3/4 (chỉ còn surface), P4 đã xong thuật toán nhưng chưa xong format/dữ liệu, P3/P5 có khung + test từng mảng, **P2 chưa động**.
Suite 2026-11-16: **1589 passed, 23 skipped, 1 xfailed, 12 xpassed** (`py -3.13`).

> [!warning] Card 47 bác một động lực từng có của kế hoạch này
> "NGC 7293 là field bệnh lý (nền sáng, aperture flood, scatter ~4.6 dex)" — các số đó đo trên master
> **không còn sao** (peak/sky 1.75, star retention 0.046, `n_good=14/2335`). Trên master sạch
> `ngc7293_825_star_2key.fits`: engine `n_good=763`, dex `0.083/0.062`; aperture r=6 dex `0.037/0.020`.
> Kết luận cũ đã rút; benchmark cũ của field này phải chạy lại (N-47f).

### 2.0.1 Backlog mới từ card 47 (chưa có trong P1–P5 bên dưới)

> [!note] Trang này **không** quyết thứ tự. Bảng dưới giữ chi tiết kỹ thuật riêng của màu/WCS; **thứ tự + trạng thái** do [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] owned (`AP-nn`), ánh xạ ở Roadmap §3: N-47a→AP-7 · N-47b/c→AP-5/AP-8 · N-47d→AP-5 · N-47e→AP-11 · N-47f→AP-10 · N-47g→✅ · N-47h→AP-9 · N-47i→AP-14 🔒 · N-50→AP-2.

| ID | Việc | Gate chấp nhận | Ưu tiên |
|---|---|---|---|
| N-47a | A/B estimator trong production: PSF (σ chung) ↔ aperture r=kσ ↔ hybrid (aperture + nền model + COG tie-out) | scatter giảm ≥1.5× **và** \|ΔK\| ≤5% trên field reference; không merge engine khi chưa chứng minh parity (doctrine #7) | P1 (nối P1.2) |
| N-47b | White reference thành **output**: K cho `teff:6500` + ≥1 galaxy SED, đưa spread vào `sigma_gains`/provenance/UI | đo 18% swing K_R (Helix) ⇒ không được là ẩn số người dùng phải tự đoán | P2 |
| N-47c | Guardrail sắc sai: ghi `sigma_rgb` + `dconc_BR` vào provenance, flag khi \|Δσ\|>0.15 px hoặc \|Δconc\|>0.05 dex | **không** làm "blue-bloat correction" (đã bác: Δσ(B−R)=0.000±0.032…0.040 px, 4 field) | P3 |
| N-47d | **Auto-select engine, KHÔNG thêm bộ chọn cho user** (user directive 2026-11-16: app phải tự adjust để ra ảnh đẹp, không ngồi chỉnh manual). **Phase 1 = policy + CLI/headless**: `cli_advanced.cmd_spcc` + hàm lõi gọi chung một policy: v2 khi `star_integrity.ok` + `assess_catalog_readiness()` đạt; ngược lại v1 **kèm lý do**, ghi `PCCFALLBACK=<reason>` vào header + báo cáo. **Phase 2 = nối GUI** ⇒ xếp lại sau (xem N-47i) | test headless ghim từng reason; đóng P1.4 theo nghĩa *không có knob mới* | **P0** |
| N-47h | **Autopilot one-command** (card 50, chưa mở): một lệnh chạy hết chuỗi calib→register→stack→PCC→stretch với **mọi** quyết định do policy đo được chọn (engine đã auto, registration model + PCC engine + estimator chưa), kèm self-check từ chối xuất ảnh hỏng + báo cáo "đã chọn X vì Y" | card 50 trước khi code; mỗi decision = 1 tín hiệu đo + 1 ngưỡng có nguồn + 1 provenance card | **P0** |
| N-47i | **GUI là giai đoạn SAU** (user 2026-11-16: "GUI hay giao diện để làm sau khi phần mềm hoạt động đạt chỉ tiêu"). Không thêm/xoá knob GUI cho tới khi N-50 đóng được chỉ tiêu; việc duy nhất được phép ở GUI = không làm hỏng đường auto (headless path là sự thật) | deferred | P3 |
| N-50 | **Định nghĩa + đo "chỉ tiêu" trước mọi việc khác**: harness head-to-head với Siril CLI (`bench_siril/run.ssf`: link → register -2pass → seqapplyreg → stack rej 3 3 -norm=addscale) trên ≥3 field thật, trả về *matrix* số đo trung tính — FWHM/elongation, số sao giữ được, SNR/đơn vị thời gian, trung tính nền (ΔE sky), tồn dư hot/cold, gradient, số artifact — **chưa composite verdict** cho tới khi user chốt trọng số "đẹp" là gì | card 50 trước khi code; Siril 1.4.x đã cài ở `C:/Program Files/Siril*`; mỗi metric phải có nguồn + anti-self-deception (mask sao cô lập, edge margin, S/N ≥8) | **P0, trước hết** |
| N-47e | Vệ sinh API: (a) format profile người dùng — short-name `sed:<name>` sensor/whiteref phải resolve, hoặc doc/env contract cho `PROFILES_DIR` (`ASTROSTACK_SENSOR_PROFILES`) + tạo thư mục mặc định; (b) `synphot.load_sensor_profile` trả key **`RED/GREEN/BLUE`** (không phải `R/G/B` — đã gây `KeyError: 'R'` khi probe) và docstring nói "sensor × filter" nhưng `values` có thật sự đã nhân filter? | short-name fail loud **có hướng dẫn**; tên khớp giá trị (nhân sẵn hoặc đổi tên + test) | P4 |
| N-47f | Chạy lại head-to-head Siril trên `ngc7293_825_star_2key.fits` thay số đã rút | số mới + lệnh tái lập ghi trong card 47 §5 | P2 |
| N-47g | Golden test registration: frame dịch thật ~60 px **không** được im lặng trả `(0,0)` (đo trên 20 frame LP NGC 7293: 11/19 misregistered, median err 59.4 px, max 78.6 px) | raise/flag loud, không silent-wrong | **ĐÃ ĐO → card 48** (xem N-48) |
| **N-48** | **Gate star-support cho translation registration** — card 48 đo xong trọng tài (139 cặp, margin 54×, `s_min=0.25`) → **ĐÃ IMPLEMENT 2026-11-16** (policy (a)): `registration/support.py` + wire tiled CPU/GPU batch (cull frame) + drizzle v2 (raise); provenance `REGMETH=PHASE+SUPPORT`, HISTORY `state=override`, cache v2, telemetry `registration_support`, `ASTROSTACK_REG_GATE=off\|warn`, 21 test | ✅ 53/53 bắt được & 0/75 báo nhầm trên chính dữ liệu đo; e2e synthetic: gate bật 49 đỉnh sao/peak-sky 4.32 ↔ gate tắt 0 đỉnh; full suite xanh | **DONE (3/4 đường)** |
| **N-48b** | Port gate sang **fused device route** (`stacking/fused_gpu.py::_registration_shifts` → `phase_translation_batch_device`): hiện chỉ in notice + `REGGATE=NOT_APPLIED`; `--engine auto` mặc định đi fused nên lỗ hổng vẫn còn đường vào | không download cả frame về host (sẽ nuốt speedup 5×); cần centroid phía device; gate ≥ parity CPU | **P0 còn lại** |
| **N-48c** | Lớp `no_reliable_translation` (11/139): hiện mới khuyên `--registration-model star`; cân nhắc auto-handoff + `REGSUP`/`REGSTATE` per-frame trong `status.jsonl` | supervisor đọc được override rate đang tăng | P2 |

### P1 — PCC offline + nền tảng photometry/catalog (ưu tiên cao nhất)

**Mục tiêu:** PCC chạy offline tái lập trên field có catalog local, có gate chất lượng và provenance; fail loud khi không đủ điều kiện.

**Công việc:**
1. **Catalog abstraction (offline-first):** thống nhất truy cập Gaia/local catalog cho PCC và plate-solve bootstrap.
   - Định nghĩa `CatalogProvider`/query interface: `query_cone(ra,dec,radius,mag_limit,need_fields)` trả typed records.
   - Precedence rõ: `data/catalogs/gaia_dr3/v1` (vendored/parquet, `index.json`) → `~/.astrostack/gaia_cache` (CSV) → network chỉ khi opt-in và không offline-mode.
   - Chuẩn hoá `ASTROSTACK_GAIA_OFFLINE` / env/config: offline => không gọi astroquery; báo thiếu patch/coverage có gợi ý (field, radius, mag).
   - Parity schema CSV↔parquet↔k-d query (`CatalogQuery` / `gaia_patch`).
2. **Photometry contract tối thiểu (CPU reference):**
   - Tách `measure_star_photometry(image_linear, detections, params)` (pure/side-effect-free trên array): aperture + local background (annulus hoặc ring robust), SNR, saturation/crowding/edge flags.
   - PCC dùng contract này thay vì aperture ad-hoc nội tuyến; giữ tham số có nguồn (r_ap, r_in, r_out, sat_limit, min_snr).
3. **PCC hardening:**
   - Input contract: yêu cầu RGB linear; expose/record `linear_input` assumption.
   - Match quality gates: `n_matched`, WCS solve RMS/inliers, residual distribution, min stars sau lọc photometry, gain sanity bounds (config + default có nguồn).
   - Kết quả có provenance: `catalog_source`, `n_detected/n_catalog/n_matched/n_rejected_*`, `rms_px`, `gains`, `model`, `fallback_used`.
4. **CLI/GUI surface:** thông điệp lỗi typed, không silent; CLI exit code/log phản ánh fail thật; GUI hiển thị lý do (thiếu WCS/seed/catalog/sao khớp).

**Bằng chứng/gates:**
- Unit tests: catalog precedence offline, CSV/parquet parity, photometry trên synthetic stars + nền dốc + saturation + crowding, gain sanity/fallback labeling.
- Golden/integration: field có `data/catalogs/gaia_dr3/v1` patch → PCC deterministic, không network.
- Telemetry/provenance ghi đủ trường tối thiểu.

**Rủi ro cần canh:** thay đổi detector/photometry có thể đổi gain trên data cũ → cần benchmark trước/sau trên dataset chuẩn và ghi provenance version.

### P2 — Hạ tầng detector chung (shared star detection/measurement)

**Mục tiêu:** Một contract phát hiện/đo sao dùng chung cho PCC, plate solve, quality/registration (qua adapters), giảm phân kỳ heuristic.

**Công việc:**
1. **Chuẩn hoá schema:** `DetectedSource` (x,y, flux/peak, fwhm/hfr, roundness, background, flags: saturated/edge/crowded/low_snr, score, detector_id).
2. **Adapter hoá hiện trạng:** bọc `quality.star_detection.detect_stars_log`, `detection/source_extraction`, registration extractors để trả schema chung; không xóa đường cũ trước khi parity chứng minh.
3. **Chọn detector theo use-case có config tường minh:** photometry/PCC cần centroid+flux ổn định; registration cần số lượng/vị trí robust; phase/lattice có nhu cầu khác — profile, không heuristic ẩn.
4. **Benchmark:** recall/precision proxy trên synthetic + real frames (star-rich, nebula, bright star, sparse), chi phí CPU.

**Gates:** parity/không-regress cho caller hiện có (ít nhất PCC + plate solve path dùng detector mới), test contract, không đổi hành vi ngầm.

### P3 — WCS propagation end-to-end

**Mục tiêu:** WCS là artifact nhất quán từ solve/stack đến mọi consumer.

**Công việc:**
1. **Audit ma trận đường đi:** `wcs_bootstrap`/solver output → header writer (CLI `wcs_to_header` path, stack outputs) → FITS reopen → GUI `_current_wcs_*`/annotate/fetch Gaia/PCC → registration relative WCS. Liệt kê gaps thực tế bằng test/trace.
2. **Contract header/layout:** đảm bảo WCS/SIP keywords ghi đúng cho output channels-first/channels-last consumers; consumer đọc qua một helper (không parse rải rác).
3. **WCS quality object:** chuẩn hoá `WCSQuality` (rms_px, n_inliers, n_candidates, sip_order/order_requested, seed, catalog, solver_reason) và persist vào header/HISTORY/comments có cấu trúc hoặc sidecar/telemetry theo chuẩn repo.
4. **Distortion/SIP correctness:** mọi chuyển pixel↔world dùng `astropy.wcs.WCS` (hoặc wrapper chung) có SIP; test biên mép trường với WCS méo tổng hợp.
5. **Tái sử dụng WCS:** CLI/GUI reuse WCS đã solve hợp lệ thay vì solve lại không cần thiết; invalidation rõ khi input/params đổi.

**Gates:** integration tests: write→read→roundtrip pixel/world, annotate/PCC nhận WCS từ stack output, SIP không bị rơi ở consumer; typed errors khi WCS thiếu/sai.

### P4 — SPCC (sau P1–P3 ổn định)

**Mục tiêu:** hiệu chuẩn màu nhạy phổ tốt hơn PCC BP-RP xấp xỉ, khi có dữ liệu và gates.

**Công việc (research + implementation):**
1. **Data/model prerequisites:** sensor QE curve, filter transmission (RGB/OSC/filters), optional atmospheric extinction/reflection assumptions; định dạng lưu (`data/calibration/...` hoặc package data) + provenance version.
2. **Mô hình màu:** map catalog photometry (Gaia BP/RP/G, hoặc nguồn phù hợp) qua passband → expected channel response; fit gains/white balance có ràng buộc vật lý.
3. **Khả năng fallback:** nếu thiếu QE/filter data → PCC (P1) hoặc white-balance với nhãn rõ; không giả vờ SPCC.
4. **Validation:** so residual màu sao/catalog trên field chuẩn; regression test với dữ liệu mô hình cố định.

**Gate mở đầu:** research card/ADR nhỏ chốt nguồn dữ liệu QE/filter được phép phân phối và format.

### P5 — Annotation / reporting (CLI & GUI parity)

**Mục tiêu:** annotation là lớp hiển thị/report dựa trên WCS + catalog đã validate, không đoán.

**Công việc:**
1. Dùng WCS + catalog provider chung (P1) + match/provenance (P3).
2. CLI/report xuất danh sách object/label có toạ độ, magnitude/id, confidence/RMS context (khi có).
3. GUI overlay tái dùng cùng dữ liệu/logic, không duplicate query/match.
4. Không gán nhãn khi WCS/match dưới gate; hiển thị lý do.

## 3. Kế hoạch nghiên cứu / đo đạc bổ sung (trước và trong khi làm)

| Chủ đề | Câu hỏi cần trả lời | Đầu ra |
|---|---|---|
| Catalog coverage | `data/catalogs/gaia_dr3/v1` phủ field nào, mag limit bao nhiêu, mật độ sao/FOV đủ cho PCC/solve? | Bảng coverage + script kiểm tra preflight; tiêu chí "đủ sao" theo use-case |
| Offline strategy | Hành vi thực tế của `ASTROSTACK_GAIA_OFFLINE`, ưu tiên `~/.astrostack/gaia_cache` vs `data/catalogs`, trường hợp sparse cache | Research note/test matrix, chốt precedence |
| Photometry baseline | Sai số gain do aperture cố định vs annulus trên nebula/crowded/saturated stars | Benchmark synthetic + 3 dataset thật (M45/NGC7023/NGC7293 hoặc tương đương) |
| WCS residual | RMS/inlier distribution hiện tại của quad-hash trên frame chuẩn; ngưỡng chấp nhận cho PCC/annotation | Histogram + ngưỡng đề xuất trong config |
| End-to-end propagation | WCS có sống sót qua stack CLI, stack GUI, save/reopen, color-calibrate, annotate không? | Test matrix pass/fail theo đường đi |
| Detector divergence | `detect_stars_log` vs `source_extraction` vs registration detector: khác count/centroid/flux thế nào | So sánh định lượng, chọn adapter/profile |

## 4. Acceptance / Definition of Done (cho từng pha)

- **P1:** offline PCC chạy trên field có catalog local; không network khi offline; provenance đầy đủ; gate match/photometry hoạt động; tests synthetic + integration pass; fallback có nhãn. → *Đạt cho engine + CLI (P1.1–P1.3, preflight, typed fallback); **chưa đạt P1.4**: GUI/`cmd_spcc` chưa nối v2 (N-47d).*
- **P2:** contract `DetectedSource` + adapters; PCC/ít nhất một solve path dùng contract; không regress metric đã benchmark.
- **P3:** ma trận propagation xanh; WCS quality được ghi/đọc; SIP roundtrip đúng ở biên; consumers dùng helper chung.
- **P4:** có dữ liệu QE/filter + model + provenance; SPCC chỉ bật khi đủ dữ liệu; fallback rõ. → *Model + σ_K đã có (card 44); điều kiện "đủ dữ liệu" **chưa đóng**: thiếu `data/calib/sensor_profiles/` và model-version trong provenance (N-47e).*
- **P5:** annotation/report dùng cùng nguồn WCS/catalog/match; không nhãn khi dưới gate.

## 5. Liên kết

- [[Canon — Đã chốt]] · [[Coding doctrine]] · [[celestial]] · [[Plate solve quad-hash]] · [[registration]] · [[quality]] · [[star_recovery]]
- [[Kiểm kê thuật toán và kế hoạch vượt Siril]] (P1.1 WCS→pixel distortion, P2.3 PCC UX parity)
- [[Nợ kỹ thuật và rủi ro]] · [[Bản đồ báo cáo và research]] · [[Lịch sử và tiến trình]]

> [!question]- Tự kiểm tra
> 1. Vì sao PCC phải chạy trên dữ liệu linear và có provenance?
> 2. Ba cổng tối thiểu để tin một kết quả PCC là gì (match, photometry, WCS)?
> 3. Vì sao SPCC phải đứng sau PCC offline + WCS propagation?
> 4. "Offline-first" trong catalog nghĩa là precedence nào, và khi thiếu dữ liệu hệ thống phải làm gì?
> 5. Detector chung cần giải quyết bất biến nào giữa PCC, plate solve và quality?
