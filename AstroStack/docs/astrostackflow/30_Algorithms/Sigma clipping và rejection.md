---
tags: [thuat-toan, thong-ke]
aliases: [Sigma clipping, Rejection, Winsorized, GESD]
cap-nhat: 2026-11-12
nguon: [src/astrostack/stacking/, src/astrostack/fits_stack.py, siril-master/src/algos/rejection_float.c]
---

# Sigma clipping và rejection

> [!summary] Ý chính
> Mỗi pixel có N mẫu (một mẫu/frame). Rejection quyết định mẫu nào bị loại trước khi lấy trung bình/median. Khác biệt giữa các method là **cách ước lượng tâm và độ rộng**, không phải "ngưỡng bao nhiêu σ".

## Phân loại

| Nhóm | Method | Loại bỏ hay kẹp | Bộ nhớ |
|---|---|---|---|
| Clipping | sigma-clip | loại | streaming moment |
| Clipping | weighted_sigma_clip | loại, theo weight | buffer |
| Clipping | winsorized-sigma | **kẹp** về biên | buffer |
| Robust | median | không loại (median tự bền) | buffer |
| Siril-exact | mad, median-sigma, percentile, gesd | loại | buffer |
| Fit | linear-fit | loại theo fit | buffer |

## Công thức cốt lõi

Với mỗi pixel, N mẫu `x_i`:

```
center = median(x)        hoặc mean(x) tuỳ method
spread = k · 1.4826 · MAD(x)     (MAD chuẩn hoá về σ)
giữ  x_i nếu center − σ_low·spread ≤ x_i ≤ center + σ_high·spread
```

`1.4826` là hệ số chuyển MAD → σ cho phân bố Gaussian.

### Sigma-clip lặp

```
pass 0: center0, spread0 từ toàn bộ mẫu
pass k: loại mẫu ngoài [center_{k-1} ± kσ·spread_{k-1}], tính lại
```

Số pass = `sigma_iterations + 1`. Trên mỗi pixel độc lập — không có thông tin không gian.

### Winsorized

Không xoá outlier; **thay** nó bằng giá trị biên. Vì vậy tổng flux không bị hụt. Đây là lựa chọn đúng cho vùng sáng yếu (rìa tinh vân) nơi một mẫu sáng thật có thể bị coi là outlier.

### GESD (Siril-exact)

Generalized Extreme Studentized Deviate: lặp loại điểm xa nhất, so với critical value λ_j theo phân bố Student-t. Tốt cho N nhỏ (3–10) nơi σ estimate từ chính mẫu rất bất ổn. Critical value lấy từ `median_and_mean.c:1437-1446`.

## Rejection map

Mask uint8 `(N,H,W)`: `1` = bị loại, `0` = giữ, `NaN` = chưa từng sample. Xuất FITS `(3,H,W)` float32 + card `REJMAP/REJN/REJPCT/MODE`. Drizzle đọc mask để không scatter mẫu bẩn.

## Bất biến

> [!important] Chia lô không được đổi kết quả
> Rejection phải tính trên **toàn bộ** frame của pixel. Nếu batch 24 frame rồi clip trong batch, đó là estimator khác. Test parametrized batch 1/3/7/24 chứng minh điều này.

## Bẫy

- `percentile` dùng `sigma_low/high` như **phân vị [0,1]**, không phải σ (Siril mặc định 0.2/0.1).
- `weighted_sigma_clip` cần ≥3 frame; ít hơn thì CLI hạ về `median` + telemetry `method_fallback`.
- Pixel không còn mẫu sống → `NaN` hợp lệ, không phải lỗi.
- Đừng so sánh rejected_fraction giữa các method khác nhau rồi kết luận "method nào tốt hơn".

## Liên kết

- [[TileStacker]] · [[fits_stack]] · [[Mô hình tile out-of-core]] · [[sentinel]]

> [!question]- Tự kiểm tra
> 1. Vì sao MAD được nhân 1.4826?
> 2. Winsorized khác sigma-clip ở điểm nào và vì sao điều đó quan trọng với rìa tinh vân?
> 3. Khi nào GESD tốt hơn sigma-clip?
## Ba estimator đang cùng tồn tại (2026-11-12)

| Đường | Estimator | Ghi chú |
|---|---|---|
| `fits_stack` (tile, production) | **winsorized sigma**: median + winsorize 1,5σ, σ' = 1,134·σ, lặp tới 0,05 % | cần cả `N` mẫu của một pixel trong RAM → chỉ làm được theo tile |
| `backends.weighted_sigma_clip` | median + **1,4826·MAD** | bền hơn, vẫn cần đủ mẫu mỗi pixel |
| [[Fused engine (frame-major)]] `combine="sigma"` | **kappa trên mean/σ** (hai pass streaming) | O(1) bộ nhớ; p99 lệch 6,39 → 9,61 so với winsorized |

> [!warning] Kappa có breakdown point
> Với 7 mẫu, một outlier 5000 cạnh 100 kéo σ lên 1715, nên ngưỡng 3σ = 5145 **không** loại được nó (|5000−800| = 4200 < 5145). Cần ≥15 mẫu trong test, hoặc estimator bền hơn. Đây không phải bug — là tính chất của kappa.
