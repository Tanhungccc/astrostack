---
tags: [module, thien-van]
aliases: [celestial, Gaia, PCC, plate solve]
cap-nhat: 2026-11-11
nguon: [src/astrostack/celestial/, AGENTS.md]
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
| `catalogs/openngc_importer.py` | import OpenNGC |
| `plate_solving/solver.py` | quad-hash solve → TAN WCS + SIP |
| `pcc.py` | `photometric_color_calibrate` |
| `astrometry_net.py` | client online (tuỳ chọn) |

## Gaia TAP — bài học vận hành

> [!warning] Query rộng + mờ sẽ 500
> `query_gaia_field` retry rồi **chia hexagonal 7 ô bán kính R/2**. Cache offline chọn field **phủ dày nhất** (xét angular coverage + RA wrap). Đừng tự viết query TAP mới mà bỏ qua hai cơ chế này.

## PCC

- Cần WCS + catalog màu.
- Trả `PCCResult` gồm gain R/G/B và residual.
- Field nghèo sao → fallback star white balance (nếu `--no-fallback` thì fail rõ ràng).
- `color-calibrate --method auto`: Gaia nếu có WCS, ngược lại star WB.

## Plate solve

Chi tiết thuật toán ở [[Plate solve quad-hash]]. Điểm cần nhớ:

- Cần **seed RA/Dec** (từ header hoặc người dùng). Không có seed → `wcs_seed_missing`.
- `WCSBootstrapError` có bộ reason cố định; ladder bắt lỗi, log, rồi **tiếp tục stack không WCS**.
- Kết quả là TAN WCS + SIP; ghi vào header của master.

## Bẫy

- Gaia DR3 khác DR2 về zero-point; trộn catalog sẽ lệch màu ~0.02 mag.
- `photometric_color_calibrate` giả định ảnh **linear**, chưa trừ nền hoàn hảo vẫn chấp nhận được nhưng sai số tăng.
- Annotation chỉ dùng ở GUI; không có đường CLI/report (xem [[Nợ kỹ thuật và rủi ro]]).

## Test bảo vệ

`test_celestial_catalogs.py`, `test_gaia_cache_selection.py`, `test_gaia_patch_build.py`, `test_plate_solving.py`, `test_wcs_bootstrap.py`, `test_color_calib.py`.

## Liên kết

- [[Plate solve quad-hash]] · [[registration]] · [[star_recovery]] · [[Telemetry và chẩn đoán]]

> [!question]- Tự kiểm tra
> 1. Vì sao Gaia query phải chia hexagonal?
> 2. Điều gì xảy ra khi plate solve thất bại giữa stack?
> 3. PCC cần hai đầu vào bắt buộc nào?
