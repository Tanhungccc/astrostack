---
tags: [thuat-toan, astrometry]
aliases: [Quad hash, Plate solve, WCS]
cap-nhat: 2026-11-11
nguon: [src/astrostack/celestial/plate_solving/solver.py, docs/09_HANDOFF.md]
---

# Plate solve quad-hash

> [!summary] Ý chính
> Tìm phép biến đổi từ pixel ảnh sang toạ độ trời bằng cách **hash hình học của 4 sao** (quad), rồi khớp với catalog. Không cần WCS ban đầu, chỉ cần một **seed RA/Dec** gần đúng.

## Các bước

```
1. detect stars (pixel)
2. cone mask catalog quanh seed (±radius)
3. chiếu catalog lên tangent plane quanh seed (arcsec)
4. với mỗi quad 4 sao: chuẩn hoá cạnh/góc → hash
5. so hash ảnh với hash catalog → ứng viên
6. fit affine 2×3 bằng Givens LSQ (ASTAP style)
7. clip residual + refit (clip_px, min_keep)
8. sanity: squareness/skew gate
9. dựng TAN WCS + SIP (bậc 2..order)
10. star-level matches → PlateMatch
```

## Vì sao quad

2 sao cho 4 bậc tự do (x, y, scale, angle) nhưng nhập nhằng. 3 sao cho tam giác — nhạy với centroid noise. 4 sao tạo **bất biến tỉ lệ** (cạnh/góc chuẩn hoá) đủ đặc trưng để hash mà vẫn bền với méo nhẹ.

## Gate và lỗi

`WCSBootstrapError` với reason cố định:

| Reason | Nghĩa |
|---|---|
| `wcs_seed_missing` | không có RA/Dec seed |
| `wcs_no_catalog` | không tìm được catalog phủ field |
| `wcs_few_stars` | ảnh quá ít sao |
| `wcs_few_quads` | không đủ quad |
| `wcs_no_match` | hash không khớp |
| `wcs_clip_exhausted` | refit loại quá nhiều |
| `wcs_sanity_failed` | méo/vuông góc vượt ngưỡng |
| `wcs_scale_out_of_range` | scale vô lý |
| `wcs_no_reference_wcs` | thiếu WCS tham chiếu |

Ladder bắt lỗi, log reason, rồi **tiếp tục stack không WCS** (loud-but-non-fatal). Core solver thì raise.

## Seed từ đâu

- Header frame đầu (`_wcs_bootstrap_seed`).
- Hoặc người dùng truyền RA/Dec.
- Không có seed → không solve. Không có cơ chế "blind solve" trong core (astrometry.net client là đường khác).

## Bẫy

- Catalog quá thưa trong cone → `wcs_few_stars`; tăng radius hoặc dùng catalog sâu hơn.
- SIP bậc cao có thể **overfit** centroid noise; mặc định bậc thấp.
- `solve_from_pixels` là pure core; `solve_plate_quadhash` mới detect star. Test core bằng pixel tổng hợp.
- Kết quả WCS phải được kiểm tra bằng **star match residual**, không chỉ "solve success".

## Liên kết

- [[celestial]] · [[registration]] · [[star_recovery]] · [[Bản đồ báo cáo và research]] · [[Kế hoạch PCC, WCS và plate solving]]

> [!question]- Tự kiểm tra
> 1. Vì sao cần seed RA/Dec?
> 2. Quad bất biến với phép biến đổi nào?
> 3. Plate solve thất bại giữa stack thì chuyện gì xảy ra?
