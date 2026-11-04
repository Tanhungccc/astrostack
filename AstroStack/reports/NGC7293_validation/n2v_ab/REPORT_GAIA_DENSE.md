# Gaia offline dày hơn — mag 16 → 18

**Mục tiêu:** PCC offline khớp nhiều sao hơn cho field nghèo sao, nhờ cache danh mục sâu hơn (G < 18 thay vì 16) + logic chọn cache đúng.

## Thay đổi code

1. **Default mag-limit 16 → 18** — `photometric_color_calibration()`, `--gaia-mag-limit` (CLI), `apply_post_colour()` (GUI đường PCC). Provenance: header `PCCNMT` (số matches) + `PCCMAG` (mag-limit đã dùng).
2. **Chọn cache = field phủ dày nhất** — trước đây quét theo thứ tự tên file: cache thưa đứng trước có thể "chiếm" request dù field dày hơn cũng phủ; giờ chọn cache có mag-limit lớn nhất (rồi bán kính lớn nhất) trong các field **phủ đủ** request.
3. **Coverage là khoảng góc thật** — phép `hypot` phẳng cũ bỏ qua cos(dec) và không xử lý RA wrap 0°/360°: vừa loại nhầm cache hợp lệ lệch tâm, vừa chấp nhận cache không phủ. Giờ dùng `SkyCoord.separation` (chọn cache) và `(dra+180)%360−180` (lọc dòng).
4. **Chống sập TAP** — `query_gaia_field`: retry ×2 mỗi query; query đầy thất bại (HTTP 500 trên query rộng+sâu) → **fallback lục giác 7 ô** (tâm + 6 ô lệch R/2, bán kính ô R/2, phủ đúng R), gộp + khử trùng lặp theo `source_id`.
5. **Plate solve offline bằng chính cache Gaia** — GUI `_current_wcs_with_rms`: stars.csv (150 sao sáng) fail → thử lần lượt từng file cache Gaia (G<12). NGC 7293 trước đây không solve được offline bằng stars.csv, giờ rms 5.73″.
6. **Guard** `match_stars_to_catalog` trả `[]` khi catalog rỗng (trước đây crash `argmin` trên sequence rỗng).

## Kết quả đo (NGC 7293 v3 stack, 8.3 MP, hoàn toàn offline — network bị mock)

| | cache mag 16 (cũ) | cache mag 18 (mới) |
|---|---|---|
| sao catalog trong field | 6.476 | **16.446** (2.5×) |
| matches PCC (200 sao detect, radius 3×rms = 17.2″) | 20 | **28** (+40 %) |

Plate solve: rms **5.73″** qua cache Gaia G<12 (441 sao catalog, 25 s) — `gaia_337.4222_-20.8358_2.146_18.0.csv`.

## Field M45 (second proof)

Cache M45 chưa tải xong: Gaia TAP đang quá tải toàn cục (HTTP 500 mọi async job, sync timeout trên query thật — sáng cùng ngày vẫn bình thường, query đếm 6.489 sao NGC mag16 mất 2 phút). Script kiên nhẫn `dl_m45_patient.py` chạy nền: fine-grid radius/3 (19 ô 1.27°) mỗi 20 phút tới 4 giờ, fallback mag 18 → 17.5 → 17.0. Khi có cache, chạy lại `validate_pcc_offline.py` để có số M45.

## Phát hiện phụ (pre-existing, đã ghi nhận)

`solve_plate` với `min_matches=4` dễ **false solve**: stack M45 5-frame "solve" khớp tam giác nhiễu với cache field SAI (NGC 7293) cho rms 0.29″ kỳ hạn. Downstream an toàn: PCC yêu cầu ≥10 matches rồi mới áp, không đủ → fallback star-wb. Ứng xử sau này: nâng min_matches hoặc kiểm tra consistency center với catalog đã dùng.

## Test

`tests/test_gaia_cache_selection.py` (4 test: densest-covering-wins, RA-seam, reject-non-covering, mag-filter-on-cache-rows). Suite: **315 passed, 1 skipped**.
