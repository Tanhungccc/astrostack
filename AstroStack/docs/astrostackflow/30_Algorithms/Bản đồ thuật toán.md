---
tags: [hub, thuat-toan]
aliases: [Algorithm map, Bản đồ thuật toán]
cap-nhat: 2026-11-11
---

# Bản đồ thuật toán

> [!summary] Trục xương sống
> Một photon đi qua: **CFA → chuẩn hoá → đăng ký → loại outlier → combine → drizzle → stretch**. Mỗi mắt xích có một note riêng.

## Chuỗi xử lý

```
raw mosaic
  │  [[CFA debayer và pattern]]        pattern → GRBG, debayer/split
  ▼
frame (linear)
  │  [[Chuẩn hoá IKSS]]                median/MAD, addscale
  ▼
frame (normalized)
  │  [[registration]]                  star RANSAC → lattice → WCS → phase
  ▼
frame (aligned)
  │  [[Sigma clipping và rejection]]   sigma/winsorized/Siril-exact
  ▼
master
  │  [[Drizzle]]                       scatter sub-pixel (tuỳ chọn)
  │  [[star_recovery]] + [[sentinel]]  sửa lỗi hệ thống
  ▼
linear master
  │  [[Công thức stretch]]             MTF/asinh/GHS + shared limits
  ▼
ảnh hiển thị
```

## Bảng chọn nhanh

| Bài toán | Thuật toán | Note |
|---|---|---|
| Màu sai ngay từ raw | pattern/offset | [[CFA debayer và pattern]] |
| Nền có seam | normalize global | [[Chuẩn hoá IKSS]] |
| Sao bị smear | phase correlation no-clip | [[registration]] |
| Sao bị ăn | star recovery + temporal gate | [[star_recovery]] |
| Trail vệ tinh | split-half sentinel | [[sentinel]] |
| Nhiễu cao, N nhỏ | GESD / median | [[Sigma clipping và rejection]] |
| Cần tăng resolution | drizzle | [[Drizzle]] |
| Ảnh tối, mất màu | shared-luminance stretch | [[Công thức stretch]] |
| Cần toạ độ trời | quad-hash plate solve | [[Plate solve quad-hash]] |

## Còn thiếu gì

- Kiểm kê + kế hoạch: [[Kiểm kê thuật toán và kế hoạch vượt Siril]] — 6 nhóm SOTA còn mở: proper coadd, distortion-aware stack/drizzle, NN star removal/DeepCR, kernel family + IBP, mosaic/overlap, variance map.

## Đọc công thức ở đâu

- Sigma/MAD/GESD: [[Sigma clipping và rejection]]
- MTF/asinh/GHS: [[Công thức stretch]]
- Drizzle scatter: [[Drizzle]]
- Quad hash: [[Plate solve quad-hash]]

## Liên kết

- [[AstroStack Brain]] · [[Bản đồ module]] · [[Bản đồ vận hành]] · [[Coding doctrine]]
- [[Kiểm kê thuật toán và kế hoạch vượt Siril]]
