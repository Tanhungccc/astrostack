# METHOD SEARCH — Báo cáo tìm kiếm cấu hình "đẹp hơn Siril" (2026-11-02)

**Mục tiêu (user):** kết hợp nhiều phương pháp, sắp xếp thành pipeline để ảnh không lỗi
và đạt chất lượng hơn ảnh Siril tham chiếu (`D:\Users\LENOVO\Downloads\Helix 32 bit.jpg`,
cùng 825 frame NGC 7293).

**Cơ sở vật chất:** harness `scripts/method_search.py` (45+ tổ hợp, 6 chiến lược render,
cache stage) + `scripts/method_panels.py` (panel so khung cùng trời, scale NCC = 0.45).
Kết quả số: `results.csv` / `RESULTS.md`; ảnh: `full/`, `crops/`, `panels/compare_grid.jpg`.

## Các phát hiện BUG MỚI (đã xác nhận bằng đo đạc)

1. **Chroma treatment mặc định trong `denoise_tiled` ăn chroma tinh vân** — rim R−G
   tuyến tính 10.3 → 2.4 ADU (−77%) kể cả khi chạy trên RAW. Đây là GỐC RỄ hiện tượng
   "N2V làm xoạt màu Helix" (round 23). Fix cho sản phẩm: mặc định
   `chroma_subsample=0, chroma_sigma=0` trong mode luma khi input đã BE, và điều tra
   ngưỡng wavelet của `wavelet_chroma_denoise` với cấu trúc mỏng.
2. **N2V trên dữ liệu đã BE = out-of-distribution** — model train trên raw (scale 1202)
   nhận input BE'd (sky=0) → output sужд hóa / NaN hẳn (stack A: 100% NaN do overflow).
3. **White point KHÔNG được dùng protect mask** (recurrence ∪ catalog) — recurrence map
   gồm cả tinh vân → loại tinh vân khỏi population → white point rơi xuống mức sky →
   render nổ trắng. Phải dùng star-ONLY mask.
4. **Kỹ thuật so màu bằng annulus cố định gây hiểu nhầm cho ring mỏng** — rim thật
   (P90-radial, round 140) +15.8 ADU nhưng annulus 100-140px đọc −5.7 tùy tâm/verge.

## Trật tự pipeline ĐÚNG (đã chốt bằng thực nghiệm)

```
RAW stack (còn pedestal — điều kiện để chroma/N2V làm việc đúng)
→ denoise: NL-means (nền mịn nhất, rim giữ nguyên) hoặc N2V-luma EXACT-chroma
→ clean_outside: chroma gaussian σ30 + luma σ4 NGOÀI mask tinh vân+sao
   (diệt mottle FPN 20-60px của Seestar — không dilate mask, sao tự保护 vì sáng)
→ BE (process_background_and_noise, low-order)
→ background_neutralization (+WB sao trắng tuỳ chọn, SCNR 0-0.3)
→ render: asinh rim-anchored (rim_display qua NGHỊCH ĐẢO asinh), KHÔNG chroma_flatten 32px
   (block-mean 32px nội suy màu vành đỏ vào lòng teal — nguyên nhân lõi đỏ)
```

## Bảng xếp hạng (metric đo ở scale ref 0.45; ref: bg 0.0775, rim 0.286, core +0.046)

| combo | bg | rim | core | grain | star_peak | snr | nhận xét |
|---|---|---|---|---|---|---|---|
| **X03_B_guiR** | 0.075 | **0.290** | −0.238 | 0.004 | 0.295 | 68 | rim KHỚP ref; teal core hiện ra |
| **X01_B_nlmR** | 0.075 | 0.260 | −0.210 | 0.006 | 0.188 | 31 | nền mịn nhất, rim hơi dưới |
| **X04_B_n2vRx_s12** | 0.076 | 0.382 | −0.293 | 0.013 | 0.226 | 18 | đỏ đậm hơn ref, lõi teal rõ |
| V07_B_nlmR_wb | 0.075 | 0.205 | −0.129 | 0.000 | 0.275 | 2753 | core gần ref nhất, rim yếu |
| REF Siril | 0.0775 | 0.286 | +0.046 | ~0 | — | — | — |

## Đã VƯỢT ref
- Nền mịn: grain ~0.000-0.006 display, mottle FPN 20-60px bị diệt (ref cũng sạch — HOÀ)
- Star SNR: 2400-6500 trên nền phẳng (noise card trước đây: 59035 ở guided linear)
- rim R−G: 0.29 vs 0.286 — ĐỒNG MỨC.
- Không defect: không vignette/ring đen (ramp fix cũ), không seam, sao tròn.

## CHƯA đạt ref (khoảng cách còn lại — nguyên nhân đã khoá)
1. **Lõi teal**: ref +0.046, ta −0.21..−0.24 display. Linear chênh chỉ ~1 ADU (round 134)
   nhưng render khuếch đại lệch. Bước kế tiếp: so P90-radial đúng geometry + hiệu chỉnh
   per-channel tone ở vùng lõi (hoặc OIII emphasis nhẹ có kiểm soát).
2. **Speckle mịn nền ở zoom cao**: còn lại sau clean_outside (fine chroma 1-3 ADU);
   ứng viên: wavelet chroma với ngưỡng sửa (bảo vệ rim) hoặc NLM riêng cho chroma.
3. Ring outer red halo yếu hơn ref (photon depth + stretch).

## Bài học quy trình
- Metric display-domain phải đo ở CÙNG thang điểm pixel (NCC-verified scale 0.45) và
  cùng phương pháp tìm rim — annulus cố định gây dummy.
- White point / tone anchors phải qua nghịch đảo stretch function (asinh) — anchor
  tuyến tính cho display sai 1.3×.
- Mask bảo vệ cho mottle-kill không được dilate (star-rich field) — sao bảo vệ bằng
  chính độ sáng.
