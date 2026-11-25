# Card 149 — Chroma-denoise tần số trung bình: 3 ràng buộc cứng, A/B ĐẠT

Date: 2026-11-24 · Status: **landed, 3/3 tiêu chí duyệt** · Nguồn: user
chốt 3 ràng buộc + bộ tiêu chí A/B.

## 1. Ba ràng buộc — mỗi cái một bằng chứng

**(a) Tách tuyến tính, KHÔNG CIE Lab.** `chroma_denoise_mid` dùng ma trận
BT.601 tuyến tính trên float32: `Y = 0.299R + 0.587G + 0.114B`,
`Cb = (B−Y)/1.772`, `Cr = (R−Y)/1.402` — khả nghịch, không phi tuyến.
Đúng như user cảnh báo: căn bậc ba của Lab sẽ gãy trên dữ liệu tuyến tính
có số âm (trời ≈ 0 với nửa âm).

**(b) Độ chói bất biến.** Chỉ Cb/Cr bị lọc; nghịch đảo
`R' = Y + 1.402Cr'`, `B' = Y + 1.772Cb'`, G' giải từ Y, cộng lại phần dư làm
tròn vào G.  Đo trên dữ liệu thật: **max |ΔY| = 0,000977 ADU** (làm tròn
float32) ⇒ **FWHM độ chói 0,000 %** đúng tiêu chí.  (Ghi chú trung thực:
`measure_master`/`_pinned_fwhm_ratio` đo **kênh green**, không phải độ
chói — instrument đó đọc −1,2 % vì phép tái phân bổ sắc độ chỉnh G ở các
sao mờ dưới ngưỡng ramp; bản thân Y bất biến.)

**(c) Bảo vệ ranh giới màu tinh vân, không chỉ lõi sao.** Mặt nạ = **dốc
SNR độ chói có feather**: full strength chỉ khi
`(Y_smooth − median(Y)) ≤ k·σ_Y` (trời tối), tắt dần qua `feather·σ_Y` khi
chạm vỏ Hα, lõi [O III] hay hào quang sao.  **Đã sửa một lỗi thật**: dùng Y
tuyệt đối khiến master còn pedestal 1200 ADU bị coi là "mọi nơi đều tín
hiệu" — ramp bảo vệ 100 % khung, bộ lọc thành no-op (đo được).  Ramp nay
theo Y **tương đối trung vị**.

## 2. A/B trên dữ liệu thật (20-frame Helix LP, artifact finish)

Quét tham số; điểm chấp nhận: **sigma_px=24, snr_k=2.0, feather_px=2.0**
(nay là default):

| Tiêu chí | Yêu cầu | Đo được |
|---|---|---|
| FWHM **độ chói** | 0,0 % | **0,000 %** (max ΔY = 0,001 ADU) |
| Mottle nền trời **băng trung bình** (32–100 px), RMS (R−G)/(B−G) trên ô trời 32 px | giảm ≥ 50 % | **−61 % / −66 %** |
| Màu tinh vân: lõi [O III] / vỏ Hα | lệch < 1–2 % | **+1,04 % / −0,53 %** |

Bẫy đo đã bắt hai lần: (1) RMS toàn trường lẫn ô tinh vân vào "nền trời"
— phải lọc ô theo cùng ramp; (2) RMS toàn phổ ≠ RMS **băng trung bình** —
tiêu chí nói "cỡ trung bình" nên phải high-pass 100 px trước khi đo (toàn
phổ chỉ giảm 19–25 %, băng trung bình giảm 61–66 %).

## 3. Kiểm tra phụ user nhắc

- **CATSNAP 234of11138 (walk) vs 58of284 (full-chain)**: do **hai cache
  field khác nhau** — walk giải `gaia_…_2.146_18.0.csv` (mag<18 → 11.138
  sao), full-chain giải `gaia_…_2.240_12.0.csv` (**mag<12** → 284 sao).
  **Không phải do crop** (crop chỉ mất 3–4 % diện tích).  Ghi nhận: việc
  solver chọn field theo thứ tự strongest-first là **không ổn định giữa các
  run** — một mục nhỏ cho card solver.
- **Vòm sáng tâm** (khuyết tật 1): sau crop trời trung tâm còn **+1,01
  ADU** vs góc −0,07/+0,04 — vòm ~1 ADU vẫn còn (crop chỉ hết biên); bước
  chroma-denoise này cắt phần sắc độ của nó (mid-band −61/66 %) nhưng phần
  đồng sắc (luminance dome) thuộc BE — nếu vẫn thấy sau B8 thì việc kế là
  BE bậc cao hơn hoặc mask biên mạnh hơn.

## 4. Test

`tests/test_chroma_denoise_mid.py` (4): Y bất biến + FWHM pinned ≈ 1,0;
chạy trên dữ liệu signed không clip; mottle giảm ≥ 50 % + tỉ số nebula
< 2 % trên synthetic có vỏ/lõi; strength=0 trả về bit-identical + validate
tham số.  Nhóm finish 31 passed.

Nối chuỗi: sau `chroma_flatten`, tag `+CHROMADN`, option
`ServiceOptions.finish_chroma_denoise` (mặc định True).
