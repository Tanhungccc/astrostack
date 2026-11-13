---
tags: [hub, van-hanh]
aliases: [Operations map, Bản đồ vận hành]
cap-nhat: 2026-11-11
---

# Bản đồ vận hành

> [!summary] Ba câu hỏi
> Chạy bằng lệnh nào? Đo bằng gì? Tin kết quả đến đâu?

## 1. Chạy

| Việc | Note |
|---|---|
| Cài/kiểm tra runtime, biến môi trường | [[Runtime và môi trường]] |
| Lệnh test/CLI/GUI/build | [[Lệnh chạy thường dùng]] |
| Job dài, train, detached | [[ai]], [[Gotchas#Vận hành]] |

## 2. Đo

| Việc | Note |
|---|---|
| Đọc telemetry, tìm bottleneck | [[Telemetry và chẩn đoán]] |
| Hiểu 14 giai đoạn | [[Luồng 14 giai đoạn]] |
| Benchmark GPU, pool, OOM | [[Dispatcher thiết bị và fallback]] |

## 3. Tin

| Việc | Note |
|---|---|
| Test nào là bằng chứng | [[Kiểm thử và golden tests]] |
| Kiểm chứng bằng dữ liệu thật | [[Dữ liệu thật và quy trình kiểm chứng]] |
| Chỗ nào chưa xong | [[Nợ kỹ thuật và rủi ro]] |

## Checklist trước khi báo "xong"

- [ ] Đã chạy `py -3.13 -m pytest -q` (hoặc subset cùng tầng) và đọc output.
- [ ] Đã chạy 5 frame M45 nếu chạm CFA/registration/preview.
- [ ] Đã so sánh before/after bằng ảnh, không chỉ số.
- [ ] Đã kiểm tra header output (provenance).
- [ ] Nếu chạm GPU: đã mirror `CudaBackend.__init__` khi benchmark.
- [ ] Nếu có fallback: đã thấy notice + telemetry.

## Liên kết

- [[AstroStack Brain]] · [[Bản đồ module]] · [[Bản đồ thuật toán]] · [[Gotchas]]
