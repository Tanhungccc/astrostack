---
tags: [nghien-cuu, chuong-trinh]
aliases: [Ảnh đẹp 2026-11, Beauty pipeline]
cap-nhat: 2026-11-11
nguon: [reports/beauty_20261111/00_BEAUTY_MASTER.md]
---

# Chương trình ảnh đẹp 2026-11

> [!summary] Một câu
> Đẹp của Seestar bị quyết định bởi **3 sai số dữ liệu** và **thứ tự pipeline**, không phải bởi model hay kernel cao cấp. Và hiện tại AstroStack **thua Siril 3/5 gate**.

Báo cáo gốc: `AstroStack/reports/beauty_20261111/00_BEAUTY_MASTER.md` (+ 01–06).

## 8 điều quyết định

1. **Chưa thắng Siril**: A/B 50 frame → Siril 3/5 gate, AstroStack 1/5. AstroStack giữ **0,681** flux sao vs frame gốc (Siril 1,155); FWHM 3,03 vs 2,83; CPU 346 s vs 9,7 s; file 3×.
2. **Mất flux nằm ở `--register-grbg`** (debayer từng frame + warp), không phải combiner/virtual dither. Đây là P0 mới.
3. **Ổ đĩa là lợi thế cấu trúc**: 12 GB raw → peak **116 MB** (0,97%) nếu in-place; Siril 24 GB cơ bản, ~200 GB thực tế.
4. **CFA drizzle là đòn bẩy quang học lớn nhất**: bilinear làm R/B rộng hơn G **9–10%**; CFA drizzle bỏ nội suy.
5. **Drizzle v2 thắng Siril ở 3 bất biến**: 398 MB vs 236 GB; weight f64 + context; counts + exact polygon + raw pixel.
6. **GPU chỉ 7% thời gian**: 77% là CPU/IO; S2 **2,5–3,0×**, S3 **3,4–9,4×**, trần 29–47×.
7. **AI chỉ 3 bước**: denoise master, deconvolution, CR/star mask. 6 bước phải deterministic.
8. **SETI/NVIDIA chỉ cho FPR protocol + Noise2Noise**, không cho model.

## Chuỗi vàng (rút gọn)

```
calibrate → cosmetic (warm_fraction=0) → CFA drizzle (counts, raw)
→ winsorized 3/6 → mean → background RBF → deconv (opt, có PSF)
→ denoise (opt, sau battery v2) → GHS HP=0,7 + SCNR
```

## Ngưỡng "thắng Siril"

FWHM ≤0,95 · flux ±0,05 cả 3 tercile · peak ≥1,05 · ring SNR & detail ≥1,10 · ΔE2000 ≤2,3.
≥3/5 mới được viết "vượt Siril".

## Liên kết

- [[Canon — Đã chốt]] · [[Chương trình 2026-11]] · [[Đo flux sao]] · [[Công thức stretch]] · [[registration]]
- [[Nợ kỹ thuật và rủi ro]]

## Mốc XONG (chốt 2026-11-11)

Định nghĩa XONG + critical path: `AstroStack/reports/beauty_20261111/14_DEFINITION_OF_DONE.md`

| Mốc | Ngày | Deliverable |
|---|---|---|
| M1 | 14/11 | Adapter CFA→RGB + scoreboard same-grid |
| M2 | 21/11 | Color/background + 16-bit + speed S2 |
| M3 | 05/12 | v2 out-of-core + GPU, 50 frame full-res |
| M4 | 15/01/2027 | 475 frame + Alcyone battery v2/E3/deconv |

Từ giờ không mở nhánh research mới trừ khi một gate trong DoD fail.
