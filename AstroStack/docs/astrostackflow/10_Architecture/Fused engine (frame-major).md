---
tags: [kien-truc, hieu-nang]
aliases: [Fused engine, Frame-major engine, Đường thứ tư]
cap-nhat: 2026-11-13
nguon: [src/astrostack/stacking/fused_gpu.py, src/astrostack/cli.py, docs/08_PROGRESS.md, docs/21_ADR_ENGINE_DEFAULT.md, docs/astrostackflow/2026-11-13.md]
---

# Fused engine (frame-major)

> [!abstract] Ý tưởng
> Đọc từng frame **một lần**, warp, rồi cộng dồn vào accumulator trên đĩa (memmap). RAM không phụ thuộc `T` (số frame), chỉ phụ thuộc `H×W` và `tile_size`. Hỗ trợ `mean`, `sigma` (2-pass), và các path winsorized/kappa-sigma đã được parity-verify theo tiến độ 2026-11-12/13.

## Mục tiêu

- **O(1) bộ nhớ theo số frame** (vs O(T) của đường gốc)
- **Ít I/O**: 1 lần đọc/frame cho mean; 2 lần cho sigma (pass-1 mean, pass-2 residual)
- Hòa giải ranh giới giữa tile bằng feather/accumulator, không có seam

## API

```python
from astrostack.stacking.fused_gpu import fused_stack_to_disk
```

`fused_stack_to_disk(frames, output_path, ...)` ghi trực tiếp ra `output_path` (thường là memmap `.npy` hoặc FITS).

## So sánh ba engine

| | Engine gốc | Tiled | **Fused** |
|---|---|---|---|
| Bộ nhớ | O(T·H·W) | O(T·tile²) | **O(tile²)** |
| Số lần đọc/frame | 1 | 1–2 (tùy) | 1 (mean) / 2 (sigma) |
| Seam | không | có rủi ro biên tile | feather, thường không |
| `combine` đã verify/parity rộng | mean, median, sigma, wmean... | mean/median/sigma/winsorized... | mean, sigma, winsorized mean, winsorized-sigma, kappa-sigma (theo các mốc parity); kiểm tra code/test cho combo cụ thể |
| N7 filters/quality weights | core/tiled paths | có | parity path có (`--fused-engine`, F40) — verify trước khi dùng combo mới |

Xem thêm [[Hai layout ảnh]].

## CLI wiring

- `--engine fused` ép dùng fused (khi combo được hỗ trợ).
- `--engine auto`: route fused cho `mean`/`winsorized` và, theo **ADR 33 amendment ACCEPTED (2026-11-13)**, `sigma` khi đủ điều kiện; trường hợp không đủ điều kiện rơi về tiled.
- N7 (filter/quality weights/`--quality-from`) có parity path fused theo F40; luôn kiểm tra code + tests hiện tại cho combo/cờ cụ thể.

## Trạng thái và guard (2026-11-13)

- **Provenance/output**: fused ghi `engine=fused`, `stacking_passes` (mean:1/sigma:2), `outlier_model` trong FITS/sidecar (P2).
- **Resource safety**: `_ManagedMask` (CPU) và `_ManagedCudaMask`/mask manager (GPU) theo hướng RAII + regression leak tests (P2/F47).
- **Exposure/normalize guard**: có alignment-scale guard và các fix normalize/per-channel RGB trên path liên quan (F42/F45/P1.12) — xem [[Canon — Đã chốt]], `docs/08_PROGRESS.md`.
- **Caveat dirty tree**: working tree hiện có thay đổi chưa commit ở stacking/registration/gpu; trạng thái thực thi cần xác nhận bằng test/regression.

## Winsorized sigma — parity ghi nhận

Trên 4 tile 128×128, 20 frame synthetic, `kappa=3`, `winsor=3`: fused và tiled cho kết quả **bit-exact** (max|delta| = 0). Đây là parity theo ngữ cảnh benchmark đó; không suy diễn cho mọi kernel/combo.

## Nơi dùng

- `src/astrostack/stacking/fused_gpu.py`
- `src/astrostack/cli.py` (chọn engine, flags)
- `src/astrostack/stacking/fused_checks.py` (nếu có) / guard rails

## Chưa hỗ trợ / cần kiểm tra khi thay đổi

- `linearfit-clip` rejection và một số outlier/weight/combo ngoài các path đã parity-verify
- Comet stacking, drizzle (fused path riêng)
- Resume bit-exact sau process death: yêu cầu reload cùng cấu hình

> [!warning] Parity
> Khi thay đổi logic rejection/weighting/normalization, phải có bằng chứng parity (tiled vs fused, CPU vs GPU nếu liên quan) trên fixture phù hợp; không đoán.

## Liên kết

- [[Hai layout ảnh]] · [[TileStacker]] · [[Sigma clipping và rejection]] · [[Lệnh chạy thường dùng]] · [[Canon — Đã chốt]]
- Kế hoạch/kiểm kê: [[Kiểm kê thuật toán và kế hoạch vượt Siril]]
- [[Nợ kỹ thuật và rủi ro]] · [[Lệnh chạy thường dùng]]

> [!question]- Tự kiểm tra
> 1. Vì sao `combine="sigma"` cần 2 pass trong fused và accumulator/state nào phải giữ?
> 2. Sigma auto-route hiện phụ thuộc điều kiện gì và nguồn quyết định là đâu (ADR/code)?
> 3. Khi thêm combo filter/weight/outlier mới vào fused, bằng chứng parity tối thiểu cần có là gì?
