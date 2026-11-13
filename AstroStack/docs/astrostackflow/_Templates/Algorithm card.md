---
tags: [mau]
aliases: [Algorithm card template, Research card]
cap-nhat: 2026-11-11
nguon: [reports/research_20261106/28_research_card_p2_pc_path.md]
---

# Algorithm card (mẫu)

> Dùng cho thuật toán mới **trước khi** viết code (doctrine §1). Note này là bản rút gọn để nhớ cấu trúc.

## 11 mục bắt buộc

1. **Domain contract** — dữ liệu vào là gì, đơn vị, đã calibrate chưa, layout.
2. **Algorithm** — mô tả bằng lời, từng bước.
3. **Công thức** — ký hiệu rõ, kèm điều kiện biên.
4. **References** — paper/Siril `file:line`/ASTAP.
5. **Parameters** — mỗi tham số có nguồn hoặc lý do.
6. **File map** — hàm nào ở file nào, public/private.
7. **Pure interface** — chữ ký hàm, xp-compatible, không I/O.
8. **Golden tests** — input tổng hợp → output kỳ vọng; tolerance.
9. **Perf budget** — giây/frame hoặc MB/tile; gate.
10. **Fallback** — lỗi thì raise gì, telemetry nào.
11. **Open questions** — cái chưa biết, gắn gate.

## Mẫu công thức

```text
y = ((m − 1)·x) / ((2m − 1)·x − m),   x,m ∈ (0,1)
```

## Mẫu test plan

| Test | Input | Kỳ vọng | Tolerance |
|---|---|---|---|
| golden | synthetic ramp | giá trị tính tay | 1e-6 |
| parity | cùng input CPU/GPU | giống nhau | 1e-6 |
| edge | x=0, x=1, m→0 | không NaN | — |

## Liên kết

- [[Coding doctrine]] · [[Bản đồ thuật toán]] · [[Kiểm thử và golden tests]]
