# Research Card — P1 closure: catalog preflight + schema parity + PCC gates

- Date: 2026-11-15 · Status: draft → implemented same session
- Target phase: P1 (Kế hoạch PCC, WCS và plate solving §2.P1) · Plan ref: `docs/astrostackflow/60_Research/Kế hoạch PCC, WCS và plate solving.md`
- Primary digest(s): plan §1 R-CAT-2/R-CAT-3/R-PCC-3/R-INFRA-2; doctrine `26_clean_code_doctrine.md`; prior sessions 0ffb34c (photometry core), catalog-unification 2026-11-14.

## 1. Goal

Đóng phần còn lại của P1 mà không phá hợp đồng cũ: (a) regression test ghim đường network của `GaiaCatalogProvider` (bug latent tìm thấy trong working tree), (b) preflight "đủ sao dùng được" trước solve/PCC (R-CAT-2), (c) parity schema CSV↔vendored↔`GaiaStar` (R-CAT-3), (d) gates + provenance + linear contract cho `photometric_color_calibration` (R-PCC-3/4, R-INFRA-2).

## 2. Algorithms

Không có thuật toán mới — đây là contract/gating layer:

- **Preflight** = coverage check (`GaiaCatalogProvider.coverage()`, O(cache-list)) + đếm sao local bằng `query_cone(..., allow_empty=True)`; phân loại `ok / insufficient_stars / uncovered` với guidance fetch.
- **Gates PCC** (đa tiêu chí thay cho duy nhất `n < 10`):
  1. `n_matches >= min_matches` (hiện trạng 10 — giữ nguyên),
  2. outlier-reject ratio của repeated-median fit ≤ 1/3 (repeated-median/Theil-Sen có breakdown point 50% — quá 1/3 matches bị loại là quá sát breakdown, hình học/photometry bất nhất; sửa so với draft 0.5 vì >0.5 unreachable khi fit còn tin được),
  3. gain sanity `0.5 <= g <= 2.0` (gains max-normalized; field cân bằng đã đo NGC 7293 F42: channel means 1153/1160/1162 ⇒ gain ≈1.0; >2× tức "sửa màu" gấp đôi một kênh — không thể là hiệu chuẩn tuyến tính đúng, là match/photometry sai).
  - `r_squared` chỉ **warn** (không gate) — Siril SPCC không gate r², giá trị thực địa chưa đo.
  - Gate fail ⇒ **hạ cấp có nhãn** (star_wb/gray_world + `fallback_reason` trong provenance) — đúng mục tiêu "fail loud hoặc hạ cấp có nhãn", không raise vì CLI/GUI cần trả ảnh.
- **Linear contract**: ghi nhận giả định `linear_input` trong provenance + telemetry typed; uint8 input (display-range) ⇒ cảnh báo rõ vì không thể là dữ liệu linear.

## 3. Data flow

- Preflight: `(provider, ra, dec, radius, mag_limit)` → `CatalogPreflight(readiness, covered, source, n_stars, detail, guidance)`. Không network.
- Gates: `photometric_color_calibration(rgb, wcs, ...)` → counts qua `measure_star_photometry` flags + `fit_photometric_model` outputs → `PCCProvenance` gắn vào `PhotometricCalibrationResult`.

## 4. File map

- `src/astrostack/celestial/catalog_provider.py` — thêm `CatalogPreflight`, `assess_catalog_readiness` (+ `__all__`); sửa regression `_query_network` (field names, `CoverageInfo` construct, `_csv_cache_dir`); dọn khai báo trùng `CatalogQueryResult`.
- `src/astrostack/photometric_calib.py` — `PCCGateConfig`, `PCCProvenance`, gates trong `photometric_color_calibration`, `_fallback_calibration(reason)`.
- `tests/test_catalog_provider_offline.py` — + network-path regression test.
- `tests/test_catalog_schema_parity.py` — mới (R-CAT-3).
- `tests/test_pcc_gates.py` — mới (gates/provenance/linear).

## 5. Interfaces

```python
def assess_catalog_readiness(provider, ra_deg, dec_deg, radius_deg, mag_limit=None, *, min_stars=20) -> CatalogPreflight
@dataclass(frozen=True) class PCCGateConfig: min_matches=10; max_outlier_ratio=0.5; gain_bounds=(0.5,2.0); min_r_squared_warn=0.5
@dataclass(frozen=True) class PCCProvenance: catalog_source, n_detected, n_catalog, n_pairs, n_usable, flags_rejected, outlier_ratio, r_squared, gains, fallback_reason, linear_input
```

## 6. Params & defaults

| Param | Default | Nguồn |
|---|---|---|
| min_stars (preflight) | 20 | `query_gaia_field` CSV-cache threshold hiện có (>=20 sao = cache đủ dày) |
| min_matches | 10 | hiện trạng `photometric_color_calibration` (2 nơi) |
| max_outlier_ratio | 1/3 | breakdown point 50% của repeated-median/Theil-Sen ⇒ chốt cách mép breakdown; đo thêm trên real-field |
| gain_bounds | (0.5, 2.0) | field cân bằng đo được gain≈1.0 (F42); ±2× band hợp lý cho linear WB |
| min_r_squared_warn | 0.5 | chỉ warn; Siril SPCC không gate r² |

## 7. Edge cases

- Offline + uncovered → preflight `uncovered` + guidance; PCC vẫn chạy và hạ cấp có nhãn (không raise, giữ UX).
- Network path: monkeypatch `photometric_calib._fetch_gaia_field_network` trong test (đường import thật trong `_query_network`) — không chạm Gaia thật.
- uint8 input → typed warning linear.
- Fallback giữ chữ ký cũ (thêm kwarg có default) → không vỡ caller.

## 8. Test plan

- Golden: preflight 3 trạng thái trên tmp cache; parity CSV↔vendored cùng sao ⇒ records/GaiaStar giống hệt + strict mag filter; gates: outlier_ratio>0.5 ⇒ fallback có nhãn; gain ngoài band ⇒ fallback; provenance đếm đúng flags; linear warn trên uint8.
- Regression: network-path test (đã ghim).
- Suite liên quan: test_catalog_provider_offline, test_gaia_cache_selection, test_wcs_bootstrap, test_photometry_measurement, test_color_calib, test_cli_advanced_spcc.

## 9. Perf budget

- Preflight: <10 ms khi chỉ coverage(); đếm sao = 1 lần đọc cache (bỏ qua được khi coverage() đủ để báo uncovered).
- Gates: O(n_matches) — không đo được ảnh hưởng.

## 10. Fallback policy

- Gate fail ⇒ hạ cấp star_wb/gray_world với `fallback_reason` + `logger.error` (không silent).
- Preflight không bao giờ raise; chỉ phân loại + guidance.
- Không thêm bất kỳ nhánh `except Exception` nuốt lỗi mới; các fallback đã có đều ghi lý do.

## 11. Open questions

1. r² threshold thực địa? — cần đo trên 3 field canon (M45/NGC7023/NGC7293) trước khi gate cứng.
2. Preflight có nên tích vào GUI Gaia flow (fetch button) trước khi solve? — để P1.4/P5.
3. `celestial/pcc.py` (lộ trình triangle-solver) có caller thật không? — hiện chỉ export; nếu không dùng thì đánh dấu legacy trong vault, không double-hardening.
