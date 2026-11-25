# Card 150 — Nâng cấp BE: model TILED thắng A/B, 3 bug của đường RBF

Date: 2026-11-24 · Status: **landed** · Nguồn: user (BE upgrade = ưu tiên
thẩm mỹ số 1; mục tiêu chênh tâm–góc < 0,2 ADU, không ăn quầng ngoài).

## 1. A/B model nền trên master thật (20-frame Helix LP, đã crop)

| model | spread vòng trời | CEN−vòng (vòm) | quầng ngoài (halo excess) | mức trời |
|---|---|---|---|---|
| input | 3,193 | −1,596 | 5,282 | — |
| **low-order (QUAD, cũ)** | 1,421 | **+2,091** | **6,501 (đội +1,22!)** | giữ ✓ |
| rbf (thin-plate) | 1,398 | −1,470 | 5,288 ✓ | giữ ✓ |
| **tiled** | **0,274** | **−0,190** ✓ | 5,579 (+0,30) ✓ | (đã sửa) |

**Phát hiện đáng chú ý**: QUAD không chỉ không ôm được vòm — nó **ĐỘI quầng
ngoài của tinh vân thêm 1,2 ADU** (nó coi quầng là một phần của mặt cong và
trừ âm ra ngoài).  Đây là nguồn trực tiếp của "vòm sáng tâm" user thấy.

Chuỗi nay dùng **`background_model="tiled"`** (`ServiceOptions.finish_bg_model`,
thẻ `BGMODEL` stamp vào header).  End-to-end trên product:

| | QUAD (cũ) | tiled (mới) |
|---|---|---|
| spread 6 ô trời | 1,431 ADU | **0,373 ADU (−74 %)** |
| TR / BR (ô sáng góc) | +0,46 / +0,76 | **−0,45 / −0,19** |
| noise G (ô trời) | 1,477 | **1,200** (tốt hơn luôn) |

Trung thực: mục tiêu < 0,2 ADU **chưa chạm** (0,373) — ô xấu nhất là TR
(−0,45).  Việc tinh chỉnh kế: tham số hoá `tile_size` (đang khoá cứng 64)
để quét, hoặc hai lượt fit — đã tên, không tự ý làm trong card này.

## 2. Ba bug của đường RBF bị bắt (khi A/B nó crash)

1. **Crash trên mọi ảnh KHÔNG VUÔNG**: `Rbf(x[None,:], y[:,None])` — scipy
   Rbf không broadcast ⇒ "Array lengths must be equal" khi H≠W.  Ảnh test
   vuông che nó tới tận master 3723×2080.  Sửa bằng meshgrid.
2. **Thin-plate NỔ khi mẫu thưa**: 4 mẫu (ảnh nhỏ, lưới 2×2) cho surface
   từ −24.658 đến +3.989 ADU trong khi mẫu chỉ trải 1001–1002.  Thêm sàn 9
   mẫu (lưới 3×3) + **tripwire có tên**: surface vượt 10× khoảng mẫu ⇒ lùi
   về mặt phẳng.
3. **Hai implementation một thuật toán** (doctrine #7): call-site tự dựng
   `Rbf` riêng thay vì dùng `_rbf_surface`.  Đã gộp về một.

**Và một mâu thuẫn hợp đồng**: đường polynomial **giữ mức trời** (audit A4)
trong khi RBF (và tiled) **trừ luôn mức trời** (sky → 0) — ba model ba kiểu
ra.  Đã chuẩn hoá: **mọi model giữ mức trời**, chỉ trừ phần trường.

## 3. Test

`test_background_rbf_works_on_non_square_images` (ghim bug #1 + hợp đồng
mức: gradient 12,8 ADU biến mất, mức ~1000 giữ, spread góc < 1,5).  Nhóm
finish 26 passed.

## 4. Còn treo (theo thứ tự user)

1. **Solver WCS** (card 143 §5 + ghi nhận mới: chọn cache field không ổn
   định giữa các run) → Gaia WB thoát fallback WBSTARS=1 → hết ngả tím nền.
2. Ba điểm audit lẻ: `plan.colour/finish.applied` theo service thật (S31);
   `peak_ram_mb` 4190 vs estimate 1028 (model RAM cần đo lại);
   `regime.dither` ghi từ REG map (đo được ±78 px) thay vì "header-claim:no".
3. Tinh chỉnh tiled BE xuống < 0,2 ADU (tham số hoá tile_size).
