---
tags: [van-hanh, kiem-thu]
aliases: [Tests, Golden tests, Parity]
cap-nhat: 2026-11-12
nguon: [tests/, AGENTS.md, reports/research_20261106/26_clean_code_doctrine.md]
---

# Kiểm thử và golden tests

> [!summary] Ý chính
> Bằng chứng "sạch" không phải số dòng hay số test, mà là **golden vector** (input tổng hợp → output kỳ vọng) và **parity CPU/GPU**. Mỗi algorithm core phải có cả hai (nếu có 2 backend).

## Trạng thái

| Mốc | Số |
|---|---|
| 2026-11-06 (AGENTS) | 863 passed / 0 failed |
| 2026-11-11 `--collect-only` | 1287 collected |
| **2026-11-12 full suite** | **1415 passed / 1 failed / 5 skipped** (784 s) — fail duy nhất `test_gaia_cache_selection.py` do Gaia TAP 500→429 (**mạng**, không phải code); log `reports/beauty_20261111/full_suite_p9.log` |
| 2026-11-12 `--collect-only` | **1421 collected** |

## Bản đồ test theo mối quan tâm

| Muốn hiểu | Đọc test |
|---|---|
| Toàn pipeline từ số 0 | `test_firststep_golden_master.py`, `test_firststep_*.py` |
| Combine/rejection | `test_combine_methods.py`, `test_combine_validation.py`, `test_sigma_clip_global_parity.py` |
| CFA | `test_cfa_split_stack.py`, `test_equalize_cfa.py`, `test_fits_layout_cfa.py` |
| Registration | `test_registration*.py`, `test_fused_warp_parity.py`, `test_wcs_bootstrap.py` |
| GPU parity | `test_gpu_defaults.py`, `test_optwmean_gpu_parity.py`, `test_gpu_drizzle_wsc.py` |
| Sentinel | `test_sentinel_*.py` |
| Star recovery | `test_star_recovery.py`, `test_firststep_star_recovery.py` |
| GUI/preview | `test_preview.py`, `test_gui_status.py` |
| Hiệu năng | `test_bench_canary.py`, `test_perf_*.py`, `test_cost_model.py` |

## Golden master corridor

`tests/synth/frames.py` sinh fixture tổng hợp (bias/dark/flat + light GRBG). Các gate lịch sử:

| Gate | Nội dung | Ngưỡng |
|---|---|---|
| G2 | combine không cast màu | spread R/G/B ~0.55 ADU |
| G3 | determinism | sha256 giống nhau |
| G4 | provenance | header đủ BIASCOR/DARKCOR/FLATCOR/NSTACK |
| G5 | tốc độ | <30 s cho fixture |

## Quy tắc viết test đúng

1. **Test hành vi, không test implementation.** Đừng assert số lần gọi nội bộ.
2. **Golden vector sinh bằng CPU reference**, không sinh từ chính code đang nghi.
3. **Parity có tolerance theo phương pháp**, không phải "càng nhỏ càng tốt" (xem [[Bài học điều tra]] rule 6).
4. **GPU test skip gracefully** khi không có CUDA — nhưng phải skip *có lý do*, không nuốt lỗi.
5. **Không sửa assert để code xanh.** Nếu assert sai, chứng minh và ghi lý do.
6. **Test phải chứng minh được nó FAIL được.** Trước khi tin một test mới: làm code sai một cách cố ý, hoặc kiểm tra input có thật sự chạm đường đang test. Ví dụ thật: test rejection dùng một pixel nóng đã **pass giả** — `prep` chạy cosmetic repair trước mọi thống kê nên outlier bị sửa *trước khi* clip nhìn thấy. Phải đổi sang input mà bước trước không nuốt được (một frame sáng hơn hẳn) mới là test thật.
7. **Chọn đúng loại parity.** Hai loại, đừng lẫn:
   - *bit-identical* — khi chỉ đổi cách tính mà không đổi thứ tự số học (radix select thay sort: 0 pixel khác). Assert bằng `view(uint32)`.
   - *numeric tolerance* — khi thứ tự cộng đổi (float64 thay cây float32 của CUB). Assert rtol 1e-6…1e-9, và **đo tác động lên gate** (fused P7: max 0,0029 ADU, scoreboard hoà 5/5). Xem [[Bẫy CUB và reduce của CuPy]].

## Bẫy

- Chạy test khi đang có stack/benchmark khác → tranh VRAM → fail giả. Ghi rõ trong lệnh chạy.
- Sentinel có test flaky do tự sinh frame mỗi lần (grouping seed phụ thuộc mtime). Đọc kỹ trước khi kết luận code sai.
- `python -m pytest` từ sai thư mục sẽ không thấy `pythonpath`; luôn chạy từ repo root.

## Liên kết

- [[Lệnh chạy thường dùng]] · [[Coding doctrine]] · [[Dữ liệu thật và quy trình kiểm chứng]] · [[Nợ kỹ thuật và rủi ro]]

> [!question]- Tự kiểm tra
> 1. Vì sao golden vector phải sinh từ CPU reference?
> 2. Gate G3 kiểm tra gì?
> 3. Vì sao test GPU có thể fail giả?
