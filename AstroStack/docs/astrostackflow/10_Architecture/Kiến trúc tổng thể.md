---
tags: [kien-truc]
aliases: [Architecture, Kiến trúc AstroStack]
cap-nhat: 2026-11-11
nguon: [docs/01_ARCHITECTURE/ARCHITECTURE_MATSIX.md, src/astrostack/fits_stack.py, src/astrostack/backends.py]
---

# Kiến trúc tổng thể

> [!summary] Ý chính
> Bốn lớp tách bạch: **entry → orchestration → math core → plumbing**. Ranh giới quan trọng nhất là giữa *math core* (thuần, test được bằng golden vector) và *plumbing* (I/O, tile, checkpoint — nhàm chán nhưng là hợp đồng).

## Bốn lớp

```
ENTRY          cli.py        cli_advanced.py        gui/main_window.py
                 │                 │                       │
ORCHESTRATION  fits_stack.py   integration/pipeline.py   stacking/pipeline.py
                 │                 │                       │
MATH CORE      backends.py   stacking/*   registration/*   quality/*   cfa.py   stretch.py
                 │
PLUMBING       fits_io.py   atomic_memmap.py   representation.py   guards.py   device.py
```

| Lớp | Được phép | Không được phép |
|---|---|---|
| Entry | parse args, dựng config, in log | chứa công thức toán |
| Orchestration | quyết định thứ tự, tile grid, fallback | tự cài lại phép biến đổi |
| Math core | nhận mảng, trả mảng, thuần | mở file, đọc header, in ra stdout |
| Plumbing | I/O, memmap, FD, layout | quyết định thuật toán |

## Ba ma trận điều khiển toàn bộ hành vi

1. **Compute × backend** — mỗi phép có đường CPU và (tuỳ) CUDA; cột "fallback" nói điều gì xảy ra khi GPU lỗi. Xem [[Dispatcher thiết bị và fallback]].
2. **Combine × mode** — streaming / buffered / rejection-map / drizzle / normalize / GPU. Xem [[Sigma clipping và rejection]].
3. **Tích hợp Green/Red/Partial** — module đã nối thật hay chỉ tồn tại. Xem [[Nợ kỹ thuật và rủi ro]].

## Luồng dữ liệu một dòng

`FITS → discover → inspect → reject frame hỏng → weight/normalize → registration → tile loop (read → calibrate → cosmetic → debayer/split → remap → combine) → memmap → FITS + header + telemetry → postprocess`.

Chi tiết 14 giai đoạn: [[Luồng 14 giai đoạn]].

## Ba quyết định kiến trúc lớn

| Quyết định | Vì sao | Hệ quả |
|---|---|---|
| **Out-of-core theo tile** | dataset 825×2160×3840 vượt RAM | mọi hàm phải viết lại theo tile; luôn có `TileRegion` |
| **Memmap + checkpoint** | run 20 phút không được mất khi kill | resume cần fingerprint cấu hình; xem [[Mô hình tile out-of-core]] |
| **Hai frontend, một lõi toán** | CLI cần streaming, GUI cần preview nhanh | layout khác nhau → [[Hai layout ảnh]] |

## Chỗ hay bị hiểu sai

- `fits_stack.py` **không** phải "thư viện stacking"; nó là orchestrator khổng lồ (7.766 dòng). Toán nằm ở `backends.py`, `pipeline.py`, `stacking/*`.
- `integration/pipeline.py` là pipeline **in-memory** cho GUI, không dùng chung tile engine.
- Có **ba engine xếp chồng** thật sự, không phải một: [[Ba engine xếp chồng]].

## Liên kết

- [[Ba engine xếp chồng]] · [[Mô hình tile out-of-core]] · [[Hai layout ảnh]]
- [[fits_stack]] · [[backends]] · [[TileStacker]]
- [[Coding doctrine]] — vì sao math core phải pure

> [!question]- Tự kiểm tra
> 1. Nếu cần thêm một phép biến đổi pixel mới, đặt ở lớp nào và tại sao?
> 2. Ranh giới nào bị vi phạm nếu một hàm math core tự mở FITS?
> 3. Ba ma trận trả lời ba câu hỏi khác nhau nào?
