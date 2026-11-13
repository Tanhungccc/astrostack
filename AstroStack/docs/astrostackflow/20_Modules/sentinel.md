---
tags: [module, thuat-toan]
aliases: [sentinel, Split-half, Trail detection]
cap-nhat: 2026-11-11
nguon: [src/astrostack/sentinel.py, docs/08_PROGRESS.md]
---

# sentinel

> [!summary] Vai trò
> Phát hiện **vệt vệ tinh / trail** bằng split-half: chia frame thành 2 nhóm, so hai nửa. Tín hiệu thật (sao, tinh vân) giống nhau ở hai nửa; trail chỉ có ở một nửa → z-map nổi lên.

## Toán cốt lõi

```
chia frame thành A/B (seeded, cân bằng weight)
 → moment từng nhóm: sum, sumsq, count
 → mean_A, mean_B, var_A, var_B
 → z_raw = (mean_A − mean_B) / sqrt(var_A/n_A + var_B/n_B)
 → khử cấu trúc lớn: trừ block-median (window)
 → chia σ dự đoán: mô hình gain/bias/read noise + floor
```

Hằng số mô hình (từ photon transfer 30 frame): **gain 19.4183 ADU/e⁻, bias 1018.3**.

## Xác nhận (confirmation)

1. **Trigger** |z| > `z_trig`.
2. **Hough** tổng quát: cell stat = |Σz| / √count (binary vote bỏ sót trail A=6σ ở occupancy thấp).
3. **Coherence + width + extension**: trail phải thẳng, hẹp, dài.
4. **Offender scoring**: P75 (không phải median — mask dilated làm median bị pha loãng).
5. **Repair**: box quanh mask → mở lại raw trong box → NaN-seed offender → re-combine bằng **main combiner** (không seam).

## Vì sao split-half thay vì "nhìn ảnh"

Median stack 825 frame không đủ để một trail 5 frame nổi lên; nhưng nếu dồn 5 frame đó vào một nửa, z-map sẽ thấy. Đây là phép thử thống kê, không phải thị giác.

## Bẫy thiết kế (đã trả giá)

> [!bug] Star mask tự bảo vệ trail
> psf-FDR star mask ban đầu có matched-filter ridge ~9 px quanh sao → trail đi qua gần sao bị "bảo vệ" 100%. Fix: dynamic blob gate (trigger solid ≥5 px) + registration-residual veto.

- Grouping seed phụ thuộc **mtime input** — là design intent (cùng input → cùng nhóm), không phải bug. Nhưng test tự sinh frame mỗi lần sẽ flaky.
- Repair vượt `cap_pixels` → `StackError`, không cắt bừa.
- Khi tắt sentinel, stack phải **byte-identical**. Có test chứng minh.

## Bật/tắt

`--sentinel-map`, `--sentinel-repair`, `--sentinel-k`, `--sentinel-cap`, `--sentinel-seed`, `--sentinel-grouping`.

## Test bảo vệ

`test_sentinel_analysis.py`, `test_sentinel_repair.py`, `test_sentinel_stack.py`.

## Liên kết

- [[Sigma clipping và rejection]] · [[star_recovery]] · [[Telemetry và chẩn đoán]] · [[Nợ kỹ thuật và rủi ro]]

> [!question]- Tự kiểm tra
> 1. Vì sao split-half nhìn thấy trail mà median stack không?
> 2. Vì sao offender dùng P75 thay vì median?
> 3. Tắt sentinel thì kết quả phải giống gì?
