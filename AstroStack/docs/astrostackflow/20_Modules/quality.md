---
tags: [module, do-luong]
aliases: [quality, QualityReport, FWHM]
cap-nhat: 2026-11-11
nguon: [src/astrostack/quality/, docs/09_HANDOFF.md]
---

# quality

> [!summary] Vai trò
> Đo thuộc tính ảnh **không sửa pixel**: background, noise, PSF/FWHM, độ tròn sao, tilt, aberration, chất lượng tổng. Là đầu vào cho auto-weight, filter frame, và GUI.

## API chính

| Hàm / class | Việc |
|---|---|
| `analyze_fits_quality(path, sample_size=...)` | đọc strided, trả `QualityReport` |
| `compute_quality_score(image, ...)` | `QualityScore` tổng hợp |
| `measure_image_fwhm`, `fit_psf_auto` | FWHM qua radial profile hoặc PSF fit |
| `measure_saturation` | fraction pixel bão hoà |
| `analyze_optics` / `OpticsQAPanel` | tilt, aberration, star shape |

## `QualityReport` chứa gì

background level, noise sigma, median FWHM, star count, roundness, eccentricity, saturation fraction, optional WCS. `to_dict()` là hợp đồng với GUI/JSON.

## Auto-weight dùng quality thế nào

`fits_stack._compute_auto_weights` không gọi `compute_quality_score`; nó tự chạy `detect_and_refine_stars` trên **center crop 50%** rồi score = `n_stars × fwhm_score × snr_score`. Lý do: rẻ hơn 4× I/O và đủ tương quan.

## Bẫy đã biết

> [!bug] `quality/tilt.py::_estimate_fwhm` từng dùng `2.355·std`
> Công thức đó chỉ đúng cho Gaussian; Moffat β≤2.5 có moment phân kỳ. Kết quả tilt có thể sai lệch. Theo HANDOFF 2026-11-07, hướng đúng là HFR gravity-center + aperture cut. Kiểm tra lại trước khi tin số tilt.

- PSF fit Moffat có thể "thành công" với β rất nhỏ → FWHM vô nghĩa. Luôn kiểm tra `r_squared` và β.
- Đo trên ảnh đã stretch là sai; quality chỉ nhận dữ liệu linear.
- `sample_size` nhỏ → nhiễu thống kê; đừng so sánh frame bằng chênh lệch <5%.

## Test bảo vệ

`test_quality.py`, `test_quality_estimation.py`, `test_optics_qa.py`, `test_tilt.py`, `test_quality_patch_mae.py`.

## Liên kết

- [[Công thức stretch]] · [[star_recovery]] · [[gui]] · [[Nợ kỹ thuật và rủi ro]]

> [!question]- Tự kiểm tra
> 1. Vì sao auto-weight dùng center crop thay vì cả frame?
> 2. Khi nào một PSF fit "thành công" nhưng vô dụng?
> 3. Quality đo trên ảnh stretch được không? Vì sao?
