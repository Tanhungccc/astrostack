# Card 142 — AP-29: benchmark wall vs chuỗi scriptable của Siril (lớp OSC 100 frame)

Date: 2026-11-23 · Status: **measured** · Roadmap: **AP-29** (tiền đề của
AP-30: "wall chia sẻ theo AP-29").  S29: hai bên đều chạy **fresh**; S38:
mọi con số wall **stamp device**.

## 1. Kết quả — 2 reps, matched settings, cùng máy

Session: **100 frame OSC** (Seestar S30 Pro, M45 IRCUT, 10 s, GRBG,
3840×2160) — copy 100 frame đầu vào `D:/tmp/bench_ap29/in` (1,6 GB).
Harness: `scripts/bench_vs_siril_20261116.py` (card 50) — **đã sửa 2 lỗi
đo (§2)** trước khi chốt số.

| | Siril 1.2.6 scriptable | AstroStack (`stack`, engine-only) |
|---|---|---|
| recipe | link → register -2pass → seqapplyreg → stack **rej 3 3** -norm=addscale | stack --register --registration-model translation --combine **sigma-clip** --sigma-low/high 3 --normalize addscale --engine auto |
| wall rep1 | 16,0 s | 41,2 s |
| wall rep2 | 15,4 s | 45,4 s |
| **trung bình** | **15,7 s** | **43,3 s** |
| device stamp | (CPU-only, 32 luồng — kiến trúc của họ) | `ENGINE=FUSED`, `STACKDEV=CUDA`, `STACKMTH=SIGMA`, `NSTACK=100` |
| fwhm_px | 3,624 | **3,573** |
| n_stars | 912 | **956** |
| snr_per_sqrt_s | **0,854** | 0,805 |
| delta_e_sky | 0,2735 | **0,2683** |
| bg_gradient_pct | 0,686 | **0,387** |

**Kết luận trung thực: trên lớp pre-processing này ta chậm hơn 2,8×** (43,3 vs
15,7 s) trong khi **thắng 4/5 trục chất lượng** (sắc nét hơn, nhiều sao hơn,
trời trung tính hơn, gradient % thấp hơn; thua SNR 5,7 %).  Hai rep ổn định
(±5 % wall phía ta, ±2 % phía Siril — nhỏ hơn nhiễu máy đã biết ±10–30 %).

Hai con số tham chiếu, KHÔNG trộn (S29): DSPX claim **4,1× so WBPP** (104
frame M31, 2:03 vs 8:26) — đó là **máy của họ** và là **WBPP** (GUI); so sánh
của ta là với **chuỗi scriptable** `register+applyreg+stack` (các stage lõi
của WBPP) vì `wbpp` **không script được** trong Siril 1.2.6 (đo:
`Unknown command: 'wbpp' or not implemented yet`).  Khoảng cách wall với
WBPP thật có thể khác — nhưng 2,8× là con số **của máy này**.

## 2. Hai lỗi công cụ đo bị bắt (trước khi tin bất kỳ con số nào)

1. **Harness fairness nói mà không làm**: docstring hứa "rejection (sigma 3/3)
   pinned identical" nhưng `run_astrostack` truyền `--sigma-low/high 3` mà
   **không truyền `--combine`** ⇒ CLI mặc định `"mean"` (cli.py:274) — master
   ra `STACKMTH=MEAN` trong khi Siril chạy `rej 3 3`.  Lời hứa fairness thành
   lời nói dối vô tình.  Đã sửa (truyền `--combine sigma-clip`); số trong bảng
   trên là số **sau khi sửa**.  Rep-mean trước sửa (43,7 s / MEAN) chỉ còn giá
   trị như vật chứng của con bọ.
2. **Fused route không stamp `STACKDEV`** (S38: "a device-route wall claim must
   prove the route engaged"): `fits_stack.py:7295` stamp cho đường tiled, còn
   `fused_gpu.py` chỉ stamp `ENGINE=FUSED` ⇒ con số wall của fused **không có
   bằng chứng device**.  Đã thêm `STACKDEV=CUDA` tại chỗ build header của fused
   (`fused_gpu.py:1791`); stamp `CUDA` xác nhận trong rep2.

## 3. Nghĩa là gì cho roadmap

- Cửa **"ta nhanh hơn Siril" chưa mở cho lớp này** — và AP-29 tồn tại đúng là
  để biết điều đó trước khi AP-30 claim "wall chia sẻ".  Chất lượng (mục tiêu
  sản phẩm #2) đang thắng 4/5; **tốc độ engine là khoảng trống**.
- Đòn bẩy đã biết (AP-21 scoping, card 55/56): reads/frame **3,01 frame-
  equivalents** sau C1b, screening + warp + combine là các xô; Chronos lane
  đã đóng cho **cửa product 20 frame (41,7 s)** nhưng lớp **engine 100 frame**
  này cho thấy chi phí per-frame (0,43 s/frame) vẫn là việc của AP-21/đợt mở
  lại — đo tiếp bằng phase split trên 100 frame (việc kế của AP-29).
- So với DSPX-ref: nếu con số 4,1× của họ giữ trên máy chuẩn, DSPX sẽ nhanh
  hơn Siril — và Siril đang nhanh hơn ta ⇒ **khoảng cách với DSPX ở wall là
  thật**, đúng nhận định card 95 §7 "đòn bẩy tốc độ của họ là kiến trúc".
  Việc này **không** đổi quyết định chất lượng (mục tiêu #2 đang có lợi), nhưng
  nó đặt AP-21 (streaming Đ1–Đ4) thành đòn bẩy số 1 của mục tiêu "không nghẽn".

## 4. Tái lập

    PYTHONPATH=src PYTHONUTF8=1 TEMP=D:/tmp TMP=D:/tmp TMPDIR=D:/tmp       py -3.13 scripts/bench_vs_siril_20261116.py --name m45_osc100         --frames "D:/tmp/bench_ap29/in/*.fit" --max-frames 100         --work D:/tmp/bench_ap29/matched_r1         --json reports/research_20261121/142_ap29_m45_osc100_matched_r1.json

JSON hai rep nằm cạnh card này (`142_ap29_m45_osc100_matched_r{1,2}.json`) —
bao gồm matrix đầy đủ + recipe strings đã stamp.
