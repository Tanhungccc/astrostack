# Card 156 — SCNRNPRO chốt + bản chất ngưỡng fwhm: LỆCH BASIS ESTIMATOR

Date: 2026-11-24 · Status: **landed** · Nguồn: user audit (2 điểm trước AP-29).

## 1. SCNRNPRO — user đoán đúng: run M45 chạy TRƯỚC commit vá

Run `m45_xval` nằm trước commit de70c16 nên thiếu thẻ; bản chạy lại
(`m45_xval3`) đã có **SCNRNPRO = 6336101**.  Thêm nữa: thẻ nay được ghi
**LUÔN LUÔN** — `0` là provenance trung thực ("SCNR chạy KHÔNG bảo vệ"),
thẻ vắng không phải.  Test ghim trực tiếp trên artefact
(`test_scnrnpro_is_stamped_on_the_written_artifact`) + ghim **đơn vị** của
SCNRGPRO/SCNRGSKY = **ADU** trong comment header (bảng card 155 của tôi ghi
"%" lần nữa — **lỗi nhãn lần 4**; header comment là hợp đồng, test soi nó).

Quan sát M45: Nprot = 6,34 M px = 76 % frame được bảo vệ (trường sao dày +
mở rộng) — SCNR gần như không hoạt động ở đâu, nhất quán với dịch chuyển lõi
nhỏ −0,14 ADU.  Ghi nhận như đặc tính đúng của protect mask trên trường dày.

## 2. Ngưỡng self-check fwhm — CĂN NGUYÊN: hai estimator khác nhau

Đúng nghi vấn user: ca 3 frame **không phải** lỗi cỡ mẫu.  Đo hệ thống trên
M45 (master qua `measure_master_evidence`, session qua analyzer):

| N | master (beauty) | session (beauty, đo lại) | ratio 1 basis | Δ quad |
|---|---|---|---|---|
| 3 | 3,595 | 3,364 | 1,069 | 1,27 px |
| 5 | 3,572 | 3,441 | 1,038 | 0,96 |
| 10 | 3,547 | 3,444 | 1,030 | 0,85 |
| 20 | 3,556 | 3,448 | **1,032** | 0,87 |

- **Master FWHM hằng số theo N** (3,55–3,60) ⇒ KHÔNG phải nhiễu cỡ mẫu.
- **Cùng một basis** thì ratio chỉ 1,03–1,07, sàn nội suy (debayer BILINEAR +
  warp keys-cubic) ~0,9 px theo bình phương — đúng giả thuyết user.
- Cái đẩy tỷ số lên 1,227 (và 1,385 ở N=3) là **lệch basis 1,21×**:
  `analysis["median_fwhm"]` (analyzer, 2,86 px) vs `measure_master_evidence`
  (beauty, 3,45 px) **trên cùng frame** — hai estimator đo cùng PSF.

**Sửa**: self-check nay đo session median **bằng chính estimator beauty**
(trên tối đa 3 frame) — hai bên cùng một basis, gate trở lại đúng việc nó
nên làm (chặn stacking làm rộng sao thật) thay vì chặn lệch thước đo.

## 3. Backlog (user: không cần làm ngay)

`regime.star_density_per_mpx` kẹt 3,62 trên cả NGC 7293 lẫn M45 vì bước
tiền phân tích cắt trần 30 sao (30/8,2944 Mpx) — chỉ số chưa phân biệt được
trường dày/thưa.  Sửa = bỏ trần hoặc nâng khi đo mật độ.

## 4. Test

32 passed (self_check + pilot_run) + 29 passed finish provenance.  Test mới:
SCNRNPRO trên artefact + đơn vị ADU.
