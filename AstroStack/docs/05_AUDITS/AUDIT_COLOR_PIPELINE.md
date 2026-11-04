# AUDIT — Vì sao ảnh AstroStack không "đẹp như Siril" (2026-11-01)

Chuỗi đối chứng: ảnh tham chiếu Siril của user (Helix 32 bit.jpg) vs các stage
của AstroStack trên cùng dữ liệu 50 frame NGC 7293.

## Số liệu chuẩn (ảnh Siril ref)
- Nền trời: median 0.077 (nâu-thẫm, KHÔNG đen tuyệt đối)
- Viền Ha: R−G = **0.286**, R/G = 2.41
- Tâm OIII: G−R = 0.044 (xanh ngọc nhạt)

## Kết quả audit từng stage (cùng crop Helix)

| Stage | rim R-excess | nền R−G / B−G | Chẩn đoán |
|---|---|---|---|
| 1. Linear stack (CFA drizzle) | âm (G trội)¹ | −21 / +6 | Kênh thô lệch tự nhiên (skyglow G>R 11 ADU) + drizzle CFA lệch thêm ~10 |
| 2. Sau BE | giống 1 | −22 / +6 | BE không đổi màu (đúng — chỉ trừ pedestal) |
| 3. Finish (WB+SCNR) | ~0 | 0.00 / 0.00 | **star-WB khử bão hòa tinh vân** (đã biết từ round-27) — mọi thứ về xám |
| 4. Render `calibrate_color=True` | xám xanh | — | **render áp WB lần 2** lên dữ liệu đã WB |
| 5. Photo render (không WB, sat 1.8) | **+0.146** | loang xanh | màu sống lại; chroma scale vừa × sat → đốm |

¹ argmax red-excess tìm sao đỏ thay vì viền — locator cần viết lại theo cấu trúc vòng.

## Nguyên nhân gốc xếp theo trọng lượng

1. **Render/export áp star-WB hai lần** (preview chain + export) → khử sat
   tinh vân. Siril không làm vậy: SPCC/PCC giữ màu tinh vân, chỉ trung hòa nền.
2. **Chroma noise ở MỌI thang quy mô** trên stack 48 frame: per-pixel (đã xử
   lý wavelet −91%), scale 16-100px (chưa xử lý — đốm xanh sau sat boost).
3. **Drizzle CFA lệch màu ~10 ADU** so với kênh tự nhiên (cần audit riêng:
   per-frame affine làm lệch parity pattern?).
4. **Không có photo-export module**: Siril xuất JPG với black point + saturation
   boost; ta render bằng preview chain cho phân tích chứ không phải để "đẹp".

## Kế hoạch tổng cải tổ (đã bắt đầu)

- [x] Wavelet chroma denoise (speckle −91%)
- [x] Agent tự chọn CFA drizzle; bỏ quality-gate tuyệt đối
- [ ] **P1 — render/export module mới** `photo_export()`:
      không star-WB, black point theo σ, asinh/GHS, sat boost tham số,
      chroma-flatten scale vừa (16-100px) TRƯỚC sat boost
- [ ] **P2 — audit drizzle CFA per-frame parity** (10 ADU lệch kênh)
- [ ] **P3 — PCC/thay star-WB** trong auto-finish cho broadband
      (PCC offline đã hoạt động: giữ màu tinh vân + trung hòa nền)
- [ ] **P4 — viết lại rim locator** (cấu trúc vòng, không argmax)
- [ ] **P5 — stream 825 frame qua CFA drizzle** (19 min GPU) — noise chroma
      giảm √16 so với 48 frame, đây là nút tăng chất lượng lớn nhất

## Bài học ghi nhận
- Toàn bộ chuỗi render "phân tích" (calibrate_color=True) KHÔNG PHẢI là
  render "đẹp" — hai mục đích, hai công thức. Không dùng preview chain để
  đánh giá mỹ thuật.
