# Card 164 — addscale fold vào device chain: PARITY vs host-combiner ĐẠT

Date: 2026-11-24 · Status: **landed, nghiệm thu ĐẠT — bug +3 % đóng**.

## 1. Thay đổi (đúng 3 ràng buộc user)

`normalization_affine(locations, scales, mode)` — **một implementation** cho
cả host lẫn device (doctrine #7): trả (scale, offset) per-frame per-channel
theo đúng công thức host (`add`: x+(loc0−loc_i) · `addscale`:
(x−loc_i)(scl0/scl_i)+loc0 · `mul/mulscale`: x·(scl0/scl_i)), gồm luật
anchor (frame 0 cho mono, median quần thể cho `-rgb`).  Device band áp
`warped * s + t` **ngay sau warp, trước combine** (đúng thứ tự host);
NaN tự giữ NaN qua số học; padding theo đúng semantics host (parity chứng
minh).  Mode chưa cài trên device → **BackendError nêu tên**
(`normalize_device_unsupported`) rơi host combiner tường minh — không bao
giờ bỏ qua ngầm nữa.

## 2. Nghiệm thu — bảng parity vs host-combiner (910550123)

| mục | trước fold | **sau fold** |
|---|---|---|
| max_abs_diff | 3203,7 ADU | **3,847 ADU** (= 0,008 % đỉnh 49154 — đúng mức bảng lượng tử hoá 1/32 px) |
| RMS | 15,70 | **0,0019 ADU** |
| Δpeak | +2,9…3,1 % | **+0,0000 %** |
| Δaperture flux | +3,1…3,3 % | **−0,0000 %** |
| FWHM · n_stars · ΔE_sky | — | **3,6743 · 1044 · 0,2831 = giống hệt** |
| DATASUM | 908133363 (đã HỦY làm mốc) | theo host-combiner ✓ |

Test hồi quy ghim vĩnh viễn: `test_normalize_device_fold.py` — scale=1.15,
offset=50 **khác nhau theo kênh**, 5 chế độ (add/mul/addscale/mulscale/
addscale-rgb) khớp host ≤1e-4; test pin cv2-vs-Keys-float32 (chênh nhỏ nhưng
không zero — cơ sở đúng của hợp đồng card 39).  6 passed.

## 3. Breakdown hot loop cho Card 165 (dữ kiện user yêu cầu)

`phase_combine_s = 102,1 s` (máy tải), trong đó timer đã gắn:
**d2h 14,33 s** (cp.asnumpy — tên lớn nhất được gán) · prep 5,56 + 1,78 s ·
h2d 0,02 s · **warp_dev 0,04 s** (GPU hoàn toàn, ~0 ms) · warp_cpu 0 ·
combine (device) 0.  Phần còn lại ~80 s = đọc `_read_tile` (wall chưa tách
khỏi thread-time) + tích luỹ/mask trong combine — trọng tâm Card 165.

A/B Siril xen kẽ: **24,22 s**.

## 4. Quyết định ghi nhận

- **DATASUM 908133363 chính thức bị HỦY làm mốc** (kết quả nhánh thiếu
  chuẩn hoá) — mốc tham chiếu = host-combiner.
- Hợp đồng card 39 GIỮ NGUYÊN (nội suy vô tội — card 163d).

## 5. Card 165 (uint16 H2D) — theo đúng phân đoạn user

Mục tiêu: d2h 14,3 s + đọc 17,2 GB float32 → uint16 (H2D/D2H nửa bytes);
ưu tiên phần ~80 s chưa gán trong combine.  Bit-exact yêu cầu trên cửa đọc.
