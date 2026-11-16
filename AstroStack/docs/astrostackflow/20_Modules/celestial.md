---
tags: [module, thien-van]
aliases: [celestial, Gaia, PCC, plate solve]
cap-nhat: 2026-11-16
nguon: [src/astrostack/celestial/, src/astrostack/photometry.py, reports/research_20261106/44_research_card_pcc_v2_xp_spectra_physics.md, reports/research_20261106/47_research_card_psf_chromatism_verdict.md, AGENTS.md]
---

# celestial

> [!summary] Vai trò
> Kết nối ảnh với bầu trời: catalog (Gaia, OpenNGC), plate solve, hiệu chuẩn màu quang trắc (PCC), annotation. Đây là cầu nối từ "ảnh đẹp" sang "dữ liệu đo được".

## Thành phần

| File | Việc |
|---|---|
| `catalogs/loader.py` | đọc catalog local (parquet/FITS/csv) |
| `catalogs/query.py` | `CatalogQuery` k-d tree, query theo cone |
| `catalogs/gaia_patch.py` | build patch Gaia theo field |
| `catalogs/siril_pack.py` | đọc/ghi Siril HEALpix Catalog Format (L1 pack, `xp_sampled`) — card 42 |
| `catalog_provider.py` | **cổng catalog duy nhất**: `GaiaCatalogProvider` (precedence vendored parquet → Siril L1 pack → CSV cache → network opt-in), `assess_catalog_readiness`, `CoverageInfo`/`coverage()`, `CatalogCoverageError` (loud khi offline không phủ) |
| `catalogs/openngc_importer.py` | import OpenNGC |
| `plate_solving/solver.py` | quad-hash solve → TAN WCS + SIP; dispatcher `solve_plate_auto` (card 43 §8) |
| `photometry.py` (gốc `src/astrostack/`) | **contract đo sao dùng chung**: `measure_star_photometry(image_linear, detections, params)` — aperture + annulus cấu hình, nền median+MAD, flags `saturated`/`crowded`/`edge`/`bad_background`; `PhotometryParams.saturation_adu` không có default ẩn |
| `calib/pcc_v2.py` | engine PCC v2: `compute_pcc_v2` (photometry thuần, không I/O) + `photometric_color_calibration_v2` (plumbing), `PCCv2Params` (gates), `PCCv2Error(reason)`, `PCCv2Result` + provenance `engine/scatter_dex/sigma_gains/sensor_profile/white_ref` |
| `calib/synphot.py` | vật lý SPCC: XP spectra (`xp_sampled`) × sensor response × filter, photon-weight, Planck blackbody cho `teff:<K>`, `sed:<…>` whiteref; bundled `calib/profiles/generic_osc_uvir.json` |
| `calib/psf_photometry.py` | forced-PSF photometry (σ ước lượng **chung 3 kênh**, Gaussian mẫu, flags `near_edge`) — đường đo của PCC v2 |
| `calib/star_integrity.py` | gate toàn dữ liệu trước calibration: `measure_star_integrity(rgb)` → `StarIntegrity(peak_sky_ratio, n_peaks, sky, nan_fraction, ok)`; mọi thống kê chạy trên **finite samples** (NaN border của stack dither lớn từng làm master tốt bị từ chối oan); `no_stellar_signal` khi peak/sky < 2.0 hoặc >50% frame không phủ (card 47 + phiên 4/11-16) |
| `pcc.py` | ~~`photometric_color_calibrate`~~ **LEGACY** (`d8b9267`) — không wire vào auto flow |
| `astrometry_net.py` | client online (tuỳ chọn) |

## Gaia TAP — bài học vận hành

> [!warning] Query rộng + mờ sẽ 500
> `query_gaia_field` retry rồi **chia hexagonal 7 ô bán kính R/2**. Cache offline chọn field **phủ dày nhất** (xét angular coverage + RA wrap). Đừng tự viết query TAP mới mà bỏ qua hai cơ chế này.

## PCC

**Hai engine, một số gate chung** (mặc định vẫn là v1 — v2 phải bật tường minh):

- **v1** `photometric_calib.photometric_color_calibration`: detect + aperture photometry qua `photometry.py`, khớp Gaia BP-RP, fit `fit_photometric_model`; gates `min_matches`, `max_outlier_ratio=1/3`, gain bounds 0.5–2.0, r² warn-only; `fallback_reason` + header `PCCSRC`/`PCCRSN`. Callers: CLI `color-calibrate` (mặc định), `cli_advanced.cmd_spcc`, và GUI Post-process → `color_calib.apply_post_colour(method="pcc")` (`main_window.py:2480-2495`, WCS lấy từ header hoặc offline plate solve).
- **v2** `celestial/calib/pcc_v2.py`: SPCC physics (XP × sensor, card 44) + forced-PSF photometry + **σ per gain**. Surface hiện tại: **chỉ CLI** `color-calibrate --pcc-engine v2 [--white-ref …]` (`cli.py:2075-2085`) — GUI và `cmd_spcc` chưa có selector engine nên vẫn đi v1 (N-47d).
- **Gate bắt buộc cho cả hai** (card 47): `no_stellar_signal` khi `peak/sky < 2.0` — master mất sao bị từ chối trước khi tra catalog; `min_phot_stars`, warn/fail scatter dex, `gain_bounds`, `gain_not_significant`.
- Đầu vào phải **linear** (`assume_linear` tường minh, `PCCProvenance.linear_input`). Field nghèo sao → fallback `star_white_balance` (có nhãn), `--no-fallback` → raise typed `StackError` (exit 2).
- `color-calibrate --method auto`: Gaia nếu có WCS (WCS cube 3 trục phải slice celestial axes — bug cũ làm Gaia path luôn fallback), ngược lại star WB.

**Số đo thực địa để hiệu chỉnh tham số** (4 field, card 47):

- Sắc sai **không** đáng kể: Δσ(B−R) = 0.000–0.040 px, không field nào chứng minh "blue bloat". Đừng sửa PSF theo kênh.
- **Estimator mới là chuyện chính**: trên M45 (60 sao sáng nhất) chuyển từ PSF-σ-chung sang per-channel σ hoặc aperture r=6 giảm scatter B/G ~2.9×, đổi K 10–25%. Path v2 **chưa có** flag saturation/crowding (chỉ `near_edge`).
- **White reference là hệ số chưa được báo**: `teff:6500` ↔ `sed:wb_avg_spiral` làm K_R (Helix) chạy ~18%.
- Sample nông vs sâu đổi kết quả: M45 `K_B` 1.12 (n=675) ↔ 1.41 (60 sao); baseline `cbg` 0.61–0.69 ⇒ ngoại suy ngoài vùng hiệu chuẩn.

## Plate solve

Chi tiết thuật toán ở [[Plate solve quad-hash]]. Điểm cần nhớ:

- Cần **seed RA/Dec** (từ header hoặc người dùng). Không có seed → `wcs_seed_missing`.
- `WCSBootstrapError` có bộ reason cố định; ladder bắt lỗi, log, rồi **tiếp tục stack không WCS**.
- Kết quả là TAN WCS + SIP; ghi vào header của master.

## Bẫy

- Gaia DR3 khác DR2 về zero-point; trộn catalog sẽ lệch màu ~0.02 mag.
- `photometric_color_calibrate` giả định ảnh **linear**, chưa trừ nền hoàn hảo vẫn chấp nhận được nhưng sai số tăng.
- **Master `NGC7293_master{,_v2,_v3}.fits` không còn sao** (peak/sky 1.14–1.75, retention 0.046): benchmark cũ trên file đó ("field bệnh lý", scatter 4.6 dex) đã **rút lại**; dùng `ngc7293_825_star_2key.fits` (peak/sky 13.55, n_good 763). Xem [[Dữ liệu thật và quy trình kiểm chứng]].
- `synphot.load_sensor_profile()` trả key **`RED`/`GREEN`/`BLUE`**, không phải `R`/`G`/`B` (đã gây `KeyError: 'R'` trong probe). Short-name `sed:<name>`/profile người cài cần `PROFILES_DIR` (`ASTROSTACK_SENSOR_PROFILES`, mặc định `data/calib/sensor_profiles` — **chưa tồn tại trong repo**); bench phải dùng dạng đường dẫn (`sed:data/calib/spcc_response_bench/wb_avg_spiral.json`).
- `psf_photometry.estimate_psf_sigma` chọn cửa sổ theo σ ⇒ **không** dùng để so bề rộng giữa các kênh (so sánh bias); dùng cửa sổ cố định. Card 47 có script đo chuẩn: `scripts/probe_psf_chromatic_20261116.py`.
- `query_gaia_field` chỉ là compatibility wrapper — mã mới phải dùng `GaiaCatalogProvider`; đừng tự viết query TAP mới, và nhớ `ASTROSTACK_GAIA_OFFLINE=1` cho test.
- `StarIntegrity.n_peaks` **không** phải thước đo chất lượng đăng ký: stack lệch biến một sao thành nhiều cực đại nên đếm đỉnh có thể *tăng* (đo 2026-11-16: gate tắt 160 đỉnh / peak-sky 7.82 ↔ gate bật 126 đỉnh / 8.97). Muốn biết đăng ký hỏng hay không: peak/sky, FWHM/aperture retention — không phải số đỉnh.
- `measure_star_integrity` từ 2026-11-16 chạy mọi reduce trên **finite samples** và báo `nan_fraction` riêng: trước đó NaN border của stack dither lớn làm `median/max` → NaN → `peak/sky=0` → **từ chối oan master tốt**. Đừng suy ra "pipeline sạch NaN" từ `nan=0.00%` nếu chỗ khác tự fill NaN.
- Registration CPU `estimate_translation_hierarchical` từng trả ~(0,0) khi pattern tĩnh thắng tương quan (session-scale: 53/139 cặp, max 812 px — card 48). Sai số này phá master **trước khi** PCC kịp thấy. Từ card 48b, đường tiled (CPU+GPU) và drizzle v2 có **star-support gate** cull/raise; chỉ còn fused device route chưa trọng tài (N-48b). Gate star-integrity vẫn là lưới chắn cuối — nó bắt hậu quả, gate registration bắt nguyên nhân.
- ~~Annotation chỉ dùng ở GUI; không có đường CLI/report~~ **đã đóng** (`d530922`): có CLI/report path + fix bug silent-empty projection.
- Trạng thái chung của kế hoạch PCC/WCS và backlog N-47a…g: [[Kế hoạch PCC, WCS và plate solving]] §2.0.

## Test bảo vệ

`test_celestial_catalogs.py`, `test_gaia_cache_selection.py`, `test_gaia_patch_build.py`, `test_catalog_schema_parity.py`, `test_plate_solving.py`, `test_wcs_bootstrap.py`, `test_wcs_wire.py`, `test_wcs_loud.py`, `test_fused_wcs.py`, `test_color_calib.py`, `test_pcc_gates.py`, `test_pcc_v2_synphot.py`, `test_pcc_v2_psf_photometry.py`, `test_star_integrity.py`, `test_cli_advanced_spcc.py`.

## Liên kết

- [[Plate solve quad-hash]] · [[registration]] · [[star_recovery]] · [[Telemetry và chẩn đoán]] · [[Kế hoạch PCC, WCS và plate solving]]

> [!question]- Tự kiểm tra
> 1. Vì sao Gaia query phải chia hexagonal?
> 2. Điều gì xảy ra khi plate solve thất bại giữa stack?
> 3. PCC cần hai đầu vào bắt buộc nào?
