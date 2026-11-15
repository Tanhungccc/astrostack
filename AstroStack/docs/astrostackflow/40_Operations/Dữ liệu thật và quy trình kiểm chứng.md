---
tags: [van-hanh, kiem-chung]
aliases: [Real data, Validation, NGC7293]
cap-nhat: 2026-11-16
nguon: [AGENTS.md, reports/acceptance_825/, docs/12_TEST_PLAN.md]
---

# Dữ liệu thật và quy trình kiểm chứng

> [!summary] Ý chính
> Test đơn vị không đủ cho astrophotography. Phải có **dữ liệu thật**, **số đo**, và **ảnh so sánh**. Một thay đổi chỉ được coi là đúng khi vượt qua cả ba.

## Bộ dữ liệu

| Bộ | Vị trí | Dùng cho |
|---|---|---|
| 5 frame M45 | `D:\Users\LENOVO\Downloads\M 45_sub-...\M 45_sub` | smoke test nhanh, kiểm tra màu |
| 30–50 frame NGC7293 | `NGC7293_benchmark20`, `reports/` | canary, registration, star recovery |
| 825 frame NGC7293 | ổ ngoài / report | acceptance, resume, hiệu năng |

> [!danger] Master NGC7293 cũ KHÔNG dùng được cho quang học (đo 2026-11-16, card 47)
> `NGC7293_master.fits` / `_v2` / `_v3` (REGMODEL=TRANSLATION, 825f) có **max/sky 1.14–1.75**
> trong khi 1 frame thô đạt 21.9 ⇒ **star retention 0.046** (aperture flux master/frame tại
> 16 sao sáng nhất); PCC v2 chỉ còn n_good 14/2335. Nguyên nhân: phase correlation trả
> `(0,0)` cho 11/19 frame thật nhảy 58–79 px ([[registration]]). File dùng được:
> `astro_masters/ngc7293_825_star_2key.fits` (max/sky 13.55, 748 peaks>10MAD, n_good 763,
> dex 0.083/0.062). Kiểm tra trước khi tin một master: `scripts/probe_psf_chromatic_20261116.py
> --master <file> --frames "<glob frame thô>"` — cần retention ≥0.8.
> Engine giờ **tự từ chối**: `celestial/calib/star_integrity.py` đo peak/sky + peaks>10MAD ngay
> đầu `pcc_v2.compute_pcc_v2`, raise typed `no_stellar_signal` khi peak/sky < 2.0
> (nguồn ngưỡng: 1.14–1.75 vs 10.5–17.8 ở trên). Test: `tests/test_star_integrity.py`, card 47 §4.

## Quy trình 5 bước

1. **Baseline** — chạy trước khi sửa, ghi số + ảnh.
2. **Canary** — theo dõi 16 ngôi sao mờ đã biết qua pipeline; FWHM master phải ≤4 px.
3. **Injection–recovery** — tiêm tín hiệu 8/16/32 ADU vào ring, đo recovery ≥0.90.
4. **So sánh tham chiếu** — Siril cùng input, cùng bước calibrate/register; so morphology (multi-scale corr), không chỉ pixel.
5. **Báo cáo** — số đo + ảnh + lệnh tái lập, ghi vào `reports/`.

## Dấu hiệu "ảnh đúng"

| Dấu hiệu | Cách kiểm |
|---|---|
| Không cast màu | mean R/G/B cân bằng sau khi trừ nền |
| Sao không bị smear | FWHM master ≈ FWHM raw (≤1.5×) |
| Sao không bị ăn | **star retention = aperture flux master/frame ≥0.8** tại 16 sao sáng nhất (đếm sao thôi chưa đủ); FWHM master ≈ FWHM raw (≤1.5×) |
| Ring/nebula còn | aperture flux trên vùng được biết |
| Không seam tile | kiểm tra biên tile ở nền trời |
| Không phantom | không có đốm sáng không tương ứng sao thật |

## Bài học đo lường

> [!warning] Số sinh ra từ model bị nghi không được dùng để tự bảo vệ
> Nếu nghi estimator sai, đừng dùng chính estimator đó để chứng minh nó đúng. Dùng tham chiếu độc lập (Gaia, ảnh chụp, Siril).

- Ảnh "trông đẹp" không phải bằng chứng: stretch có thể che lỗi.
- So sánh pixel tuyệt đối chỉ hợp lệ khi calibration + registration tương đương.
- Luôn giữ ảnh before/after; trí nhớ thị giác rất dễ tự lừa.
- **Input phải được kiểm tra trước khi kết luận về thuật toán**: "NGC7293 là field bệnh lý,
  aperture flood" (card 43 §12) thật ra là master không còn sao. Một kết luận algorithm chỉ
  đáng tin khi data-integrity gate (retention, max/sky, registration audit) chạy TRƯỚC nó.

## Liên kết

- [[Kiểm thử và golden tests]] · [[star_recovery]] · [[Bài học điều tra]] · [[Bản đồ báo cáo và research]]

> [!question]- Tự kiểm tra
> 1. Canary là gì và vì sao cần?
> 2. Vì sao không được so pixel tuyệt đối với Siril khi khác calibration?
> 3. Ba dấu hiệu nào chứng minh sao không bị ăn?
