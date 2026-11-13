---
tags: [van-hanh, kiem-chung]
aliases: [Real data, Validation, NGC7293]
cap-nhat: 2026-11-11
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
| Sao không bị ăn | đếm sao ở vùng đã biết; so với frame thô |
| Ring/nebula còn | aperture flux trên vùng được biết |
| Không seam tile | kiểm tra biên tile ở nền trời |
| Không phantom | không có đốm sáng không tương ứng sao thật |

## Bài học đo lường

> [!warning] Số sinh ra từ model bị nghi không được dùng để tự bảo vệ
> Nếu nghi estimator sai, đừng dùng chính estimator đó để chứng minh nó đúng. Dùng tham chiếu độc lập (Gaia, ảnh chụp, Siril).

- Ảnh "trông đẹp" không phải bằng chứng: stretch có thể che lỗi.
- So sánh pixel tuyệt đối chỉ hợp lệ khi calibration + registration tương đương.
- Luôn giữ ảnh before/after; trí nhớ thị giác rất dễ tự lừa.

## Liên kết

- [[Kiểm thử và golden tests]] · [[star_recovery]] · [[Bài học điều tra]] · [[Bản đồ báo cáo và research]]

> [!question]- Tự kiểm tra
> 1. Canary là gì và vì sao cần?
> 2. Vì sao không được so pixel tuyệt đối với Siril khi khác calibration?
> 3. Ba dấu hiệu nào chứng minh sao không bị ăn?
