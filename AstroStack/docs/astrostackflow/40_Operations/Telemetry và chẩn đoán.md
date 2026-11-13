---
tags: [van-hanh, chan-doan]
aliases: [Telemetry, jsonl, Chẩn đoán]
cap-nhat: 2026-11-11
nguon: [src/astrostack/fits_stack.py, docs/11_PIPELINE_STAGES.md]
---

# Telemetry và chẩn đoán

> [!summary] Ý chính
> Mỗi run ghi một dòng JSON cho mỗi quyết định vào `.astrostack-telemetry.jsonl` **cạnh file output** (không phải cwd). Đây là "hộp đen" để biết run thật sự làm gì.

## Sự kiện

| Event | Khi nào | Trường chính |
|---|---|---|
| `frames_rejected` | loại frame đen/hỏng | count, reasons |
| `weights_auto` | xong auto-weight | zeroed, clip, scores |
| `normalize_stats` | xong normalize | mode, locations, scales |
| `method_fallback` | combine bị hạ | requested, used |
| `phases` | trước dispatch | inspect/filter/weights/normalize/registration/setup_s |
| `dispatch` | bắt đầu tile loop | device, tile_mb, workers, vram_free_mb |
| `gpu_pool` | mỗi tile | used_mb, freed |
| `oom_fallback` | OOM giảm chunk / sang CPU | attempt, tile_mb |
| `gpu_fallback` | lỗi CUDA non-OOM | attempt |
| `opt_wmean_cpu_fallback` | kernel `opt_wmean` fail → host winsorized | reason (một lần/combiner) |
| `vram_pool_free_failed` | `free_all_blocks()` fail | reason |
| `wsc` | xong weighted_sigma_clip | rejected_fraction |
| `done` | publish xong | elapsed_s |

## Cách đọc một run

1. `phases` — chuyện gì tốn thời gian **trước** khi chạm pixel.
2. `dispatch` — `vram_free_mb` thấp là dấu hiệu sớm của OOM.
3. `oom_fallback` / `gpu_fallback` — nếu có, `STACKDEV` cuối cùng sẽ là CPU; đừng tin benchmark.
4. `done` — tổng wall. Muốn tile-only: `done − (inspect+normalize+setup)`.
5. `gpu_pool` — `used_mb` tăng dần qua tile = fragment/leak.

## Bẫy đọc số

- `phases.normalize_s` và `weights_s` bằng nhau khi chạy song song — **không cộng dồn**.
- `done` của run có register gồm 898 s registration; so với run không register là so hai thứ khác nhau.
- Telemetry là best-effort: không được làm fail run. Nhưng từ 2026-11-11, **lần ghi lỗi đầu tiên** in một dòng stderr (`telemetry disabled: ...`) và tăng `_TELEMETRY_WRITE_FAILURES`; im lặng hoàn toàn là mất audit trail — xem [[Silent bugs và fallback]].
- `status.jsonl` (job dài) khác file này. Sau `--resume`, step có thể đi ngược → analyzer phải cắt tại resume boundary cuối.

## Công cụ

- `scripts/telemetry_monitor.py` — đọc JSONL, in bảng MD.
- `reports/acceptance_825/.astrostack-telemetry.jsonl` — bộ dữ liệu mẫu 90+ event.
- `docs/11_PIPELINE_STAGES.md` — bảng 14 giai đoạn + số đo.

## Liên kết

- [[Luồng 14 giai đoạn]] · [[Dispatcher thiết bị và fallback]] · [[Dữ liệu thật và quy trình kiểm chứng]]
- [[Nợ kỹ thuật và rủi ro]] · [[Silent bugs và fallback]]

> [!question]- Tự kiểm tra
> 1. Telemetry nằm ở đâu?
> 2. Vì sao hai phase có thể bằng nhau?
> 3. Event nào chứng minh đã rơi khỏi GPU?
