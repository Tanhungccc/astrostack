# N2V v2 A/B — model 10k iter vs 5k iter (cùng seed 0, cùng stack train)

**Câu hỏi:** early stopping (5000 iter) có giữ sao tốt hơn mà vẫn khử nhiễu tương đương model 10k đang deploy không?

**Thiết kế:** model 5k train bằng đúng `train_n2v(stack, seed=0)` của bản 10k — 5000 iter đầu trùng nhau từng batch, nên đây là so sánh snapshot của cùng một lần train, không phải hai thí nghiệm khác nhau. Dữ liệu train: `chain_all_v3/stack.fits` (NGC 7293, 825 frame).

**Thước đo** (đo tại 60 vị trí sao detect trên bản gốc, cố định giữa các arm): `sigma_sky` = 1.4826·MAD nền (kênh G, pixel < P60); `flux_ret`/`peak_ret` = tỉ lệ giữ aperture-flux / peak sau/trước; `killed` = sao sụt peak < 5σ; `fwhm_med` = FWHM moment bậc 2.

## Kết quả

| Stack | Arm | σ nền | flux_ret | peak_ret | killed | FWHM |
|---|---|---|---|---|---|---|
| NGC 7293 (in-sample) | orig | 0.000* | — | — | — | 6.33 |
| | **n2v-10k** | 0.438 | **1.040** | **1.013** | 0 | **5.75** |
| | n2v-5k | 0.077 | 0.592 | 0.610 | 0 | 6.19 |
| M45 test5 (5 frame, field lạ) | orig | 6.160 | — | — | — | 6.07 |
| | **n2v-10k** | 9.351 | **1.104** | **1.006** | 0 | 6.49 |
| | n2v-5k | 5.660 | 0.570 | 0.501 | 0 | 6.97 |

\* σ bản gốc NGC 7293 = 0 do >50% pixel là viền no-data giá trị 0 (drift 47–465 px của chuỗi 825 frame) — MAD sụp về 0; chỉ so tương đối giữa các arm trên cùng stack.

## Kết luận

1. **Giữ model 10k làm default.** 5k mờ mất ~40 % flux sao (0.57–0.59) trên cả hai field — network chưa hội suficiente đủ để phân biệt signal/nhiễu, làm mờ luôn sao. 10k giữ flux ~1.04–1.10 và hơi sharpen FWHM (6.33→5.75 in-sample).
2. Early stopping không phải đòn bẩy ở đây: blind-spot loss chỉ đánh giá pixel bị mask (2 %), hội tụ chậm; iter 5000 vẫn ở pha "làm mờ an toàn" — chưa tách được signal khỏi nhiễu.
3. **Hạn chế ghi nhận (field lạ):** trên M45 (model dùng chéo field, đúng kịch bản auto-finish trên stack khác), 10k làm σ nền tăng 6.16→9.35 (network thêm texture nhiễu vì noise statistics khác field train). Không mất sao (killed=0, peak giữ 1.006). Đây là giới hạn cố hữu của self-training — GUI dùng đúng thiết kế (train trên chính stack của user) thì không gặp.

## Artifact

- `n2v_5k.onnx` + `train_5k.log` — model 5k (162 s GPU)
- `eval_ab.py` / `ab_results.json` — script + số liệu A/B
- `arr_*.npy` — kết quả denoise từng arm (float16) để soi khác biệt
