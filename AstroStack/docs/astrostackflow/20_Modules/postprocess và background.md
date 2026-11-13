---
tags: [module, hau-ky]
aliases: [postprocess, background, ABE, denoise]
cap-nhat: 2026-11-11
nguon: [src/astrostack/postprocess.py, src/astrostack/background.py]
---

# postprocess và background

> [!summary] Vai trò
> Hậu kỳ **không sinh nội dung**: trừ nền, làm sạch ghost/transient, giảm nhiễu, deconvolution. Mọi bước ghi dấu vào header để truy vết.

## Luồng `process_background_and_noise`

```
probe luminance (strided)
 → ước lượng noise σ từ high-pass residual
 → chọn model nền: polynomial | RBF
 → trừ nền (giữ level trung tâm)
 → optional ghost mask / transient mask
 → optional denoise (wavelet | epf | nlmeans)
 → optional deconvolution (RL | Wiener)
 → ghi FITS + header
```

## Background model

| Model | Cách làm | Khi dùng |
|---|---|---|
| Polynomial | fit bậc thấp trên sample patch | gradient nhẹ, field nhỏ |
| RBF | `_rbf_surface` nội suy từ patch median inlier | gradient phức tạp, field rộng |

Sample là median của patch **inlier** (loại sao/tinh vân). Đây là điểm khác ABE "ngây thơ": không lấy trung bình toàn patch.

> [!danger] Cấm dùng sliding median kernel 31 làm nền
> Nó ăn sạch cấu trúc lớn (đo được trên vòng Helix: 0.0000 vs 0.0028). Kernel lớn chỉ được dùng cho mục đích cục bộ: star detection, hot pixel, noise map, hoặc "display aid".

## Denoise

| Mode | Đặc điểm |
|---|---|
| `wavelet` | à trous, threshold 3σ theo scale, giữ scale lớn |
| `epf` | bilateral/edge-preserving, Siril-style |
| `nlmeans` | non-local means, chậm nhưng giữ chi tiết |

Tất cả đều có `protect_stars` để không ăn sao. Denoise là **lossy** — header phải ghi.

## Deconvolution

- Richardson-Lucy (`deconvolution/rl_deconv.py`) có TV damping và chunk để giới hạn RAM.
- Wiener (`wiener.py`) cho trường hợp PSF biết trước.
- `_validate_deconv_args` chuẩn hoá tham số; `None` = tắt.
- Cần `psf_fwhm`; không có thì ước lượng từ ảnh nhưng kém chính xác.

## Bẫy

- `postprocess` đọc `memmap=False` (FITS uint16/BZERO crash).
- Đầu vào phải `(3,H,W)`. Nhận `(H,W,3)` → `StackError`.
- Deconv trên ảnh đã stretch là sai vật lý; chỉ chạy trên linear.
- Ghost/transient mask dùng full-resolution view — tốn RAM, đừng bật cùng lúc với tile lớn.

## Test bảo vệ

`test_background_rbf.py`, `test_defensive_pipeline.py`, `test_wave3_postprocess.py`, `test_deconvolution_golden.py`, `test_denoise_production_contract.py`.

## Liên kết

- [[Hai layout ảnh]] · [[stretch và export]] · [[fits_io]] · [[Công thức stretch]]

> [!question]- Tự kiểm tra
> 1. Vì sao sample nền phải là median patch inlier?
> 2. Khi nào được phép dùng median kernel lớn?
> 3. Deconvolution phải chạy trước hay sau stretch?
