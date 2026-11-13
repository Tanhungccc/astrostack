---
tags: [kien-truc, hieu-nang]
aliases: [Fused engine, Frame-major engine, Đường thứ tư]
cap-nhat: 2026-11-12
nguon: [src/astrostack/stacking/fused_gpu.py, reports/research_20261111/02_research_card_s3_fused_gpu.md]
---

# Fused engine (frame-major)

> [!summary] Một câu để nhớ
> Đọc **mỗi frame đúng một lần**, calibrate + cosmetic + debayer trong một pass trên device, đăng ký phase với frame 0, warp Keys, cộng dồn vào accumulator toàn frame — **không tile loop**. Đây là đường nhanh nhất của repo: **1,80–1,90 s cho 50 frame 4K** (Siril 9,7 s).

## Nó là gì (và không là gì)

| | |
|---|---|
| File | `src/astrostack/stacking/fused_gpu.py` |
| Trạng thái | **auto-route mặc định cho đường eligible (ADR 33/F39)**: flag-eligible + Bayer CFA + CUDA; `--engine tiled` escape; force = `--engine fused` (loud-refuse) |
| Auto-exclude | E25 gate dùng chung core tiled (F37): splice trước hash+normalize, NEXCL/EXCLPOL |
| Output | channels-first `(3,H,W)` float32 |
| Registration | **translation only**, phase correlation với frame 0, affine cache lại |
| CFA | Bayer, tự phát hiện hoặc truyền `pattern` |
| Normalize | IKSS `add`/`mul`/`addscale`/`mulscale` — cùng estimator + cùng bộ hệ số (`_estimate_frame_normalization`) với đường tiled |
| Resume | sidecar đơn-file (meta ghi cuối, 1 fsync), khôi phục bit-exact; crash mất tối đa ~5 s (F34) |
| WCS | CLI giải seed frame đầu (`_wcs_bootstrap_seed`, hợp đồng tiled) → `wcs_header` stamp verbatim; None → không WCS keys (F38) |
| Filter | Siril `-filter-*` cùng core `analyze_fits_quality` (F40); read-fail → KEEP; culling-all → loud |
| Weight | `--weight auto`/`--quality-from` — weighted Σw·x/Σw + weighted kappa-sigma (F40); WHTSRC/WHTFILE/WHCLIP |
| Trần frame | **không** (accumulator O(1) theo N; trần 120 của prototype đã bỏ) |

## Ba chế độ

| `combine` | Cách làm | 50 frame |
|---|---|---:|
| `"mean"` | một pass: `sum`, `sum²`, `count` → `sum/count` | **1,80–1,90 s** (warm) |
| `"sigma"` | **hai pass** kappa-sigma: pass 1 ra mean/σ, pass 2 replay affine và chỉ cộng mẫu trong `±κ·σ` | **4,15 s** (warm), 8,07 s cold |

Sigma đắt ~2,2× vì prep + warp chạy hai lần. Không có đường rẻ hơn mà vẫn đúng: muốn clip theo thống kê toàn stack thì phải biết thống kê trước.

## Lỗ hổng năng lực (phải đóng trước khi thay đường production)

> [!success] Đo lại sau normalize (F31/F32, 50 frame `bench_siril/in`)
> fused-mean ≡ tiled-mean: median/p99 **0,000 ADU**, max 21,3. Fused-sigma vs tiled-sclip 3/3: median 0,000, p99 2,95. Wall một lệnh CLI: fused-mean 8,5 s · fused-sigma 10,2 s · tiled-mean 21,0 s · tiled-sclip 42,3 s.

1. ~~Thiếu normalize frame~~ — **đã đóng và đo lại (F29/F31, 2026-11-12)**: cùng `_estimate_frame_normalization` (1/4 downsample, ref = frame 0), áp `(x−loc)·k+b` sau warp; ref degenerate → raise. Đo 50 frame thật: fused-mean ≡ tiled-mean, median/p99 **0,000** (gap 2,882 → 0).
2. **Estimator khác bản chất**: fused dùng kappa trên mean/σ; tiled dùng **winsorized sigma** (median + winsorize 1,5σ). Sau normalize, residual p99 fused-sigma vs tiled-sclip 3/3 = **2,95 ADU**, median 0,000 — đúng khác biệt estimator, không phải lỗi cài đặt (F32). **N2 (F35): khác biệt này KHÔNG đổi verdict M45** — cả ba master (tiled-anchor / fused-mean / fused-sigma) đều B_WINS 3/5, gates lệch ≤0,04 %.
3. Chưa có multi-pattern ngoài Bayer; **winsorized estimator** (golden default vẫn tiled — F32/§12). ~~E25 ramp gate~~ — **đã có (F37, 2026-11-12)**: cùng core tiled, resume sau splice bit-equal. ~~resume/checkpoint~~ — **đã có (F34, 2026-11-12)**: bit-exact, mismatch loud. ~~WCS output~~ — **đã có (F38, 2026-11-12)**: cùng `_wcs_bootstrap_seed` + stamp verbatim như tiled; 5 test ghim.

## Vì sao nhanh (tóm tắt chuỗi tối ưu)

| Bước | Đòn bẩy | Cold | Warm |
|---|---|---:|---:|
| P4 | frame-major thay tile | 16,8 | — |
| P5 | reader thread 1 batch + phase device-side | 13,9 | 4,05 |
| P6 | radix select thay `ndarray.sort` (CUB 3,4 s/process) | 8,4–8,9 | 2,44–2,55 |
| P7 | kernel riêng thay `mean`/`std`/`argmax` (CUB 2,2–2,6 s) | 6,4–6,7 | 2,60 |
| **P8** | bỏ `.copy()` thừa + transfer uint16 rồi cast trên device | **5,2–6,0** | **1,80–1,90** |
| P9 | masters + kappa-sigma + bỏ trần 120 | 8,07 (sigma) | 4,15 (sigma) |

Chi tiết P6–P7: [[Bẫy CUB và reduce của CuPy]] · P5/P8 và cách đo: card `reports/research_20261111/02_research_card_s3_fused_gpu.md` §8–§12.

## Bẫy đã trả giá

- **`cp.asarray(host_uint16, dtype=float32)` convert trong numpy** (45,4 ms) chứ không phải trên device (10,3 ms). Phải transfer ở dtype gốc rồi `.astype()` trên device.
- **Cosmetic repair chạy trước mọi thống kê**, nên một pixel nóng đơn lẻ có thể bị sửa *trước* khi clip nhìn thấy. Test rejection phải dùng thứ cosmetic không đụng được (một frame sáng hơn hẳn), nếu không test sẽ **pass giả**.
- **Kappa có breakdown point**: với 7 mẫu, một outlier 5000 kéo σ lên 1715 nên 3σ = 5145 > |5000−800| → nó tự sống sót. Cần đủ mẫu (≥15 trong test) hoặc estimator bền hơn.

## Liên kết

- [[Ba engine xếp chồng]] · [[Bẫy CUB và reduce của CuPy]] · [[Sigma clipping và rejection]]
- [[backends]] · [[registration]] · [[Chương trình ảnh đẹp 2026-11]] · [[Lệnh chạy thường dùng]]

> [!question]- Tự kiểm tra
> 1. Vì sao `combine="sigma"` phải đọc stack hai lần mà vẫn O(1) bộ nhớ?
> 2. Khoảng cách 2,9 ADU so với đường tiled đến từ đâu, và vì sao biết?
> 3. Vì sao test rejection bằng một pixel nóng lại pass giả?
