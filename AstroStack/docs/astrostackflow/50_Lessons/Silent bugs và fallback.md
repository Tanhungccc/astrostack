---
tags: [bai-hoc, silent-bug, fallback]
aliases: [Silent bugs, S1-S20, Không im lặng]
cap-nhat: 2026-11-11
nguon: [reports/program_20261111/01_silent_bugs.md, reports/beauty_20261111/08_CANON.md, src/astrostack/fits_stack.py, src/astrostack/registration/pipeline.py]
---

# Silent bugs và fallback

> [!danger] Kết quả sai mà không báo nguy hiểm hơn crash
> Crash thì biết phải sửa. Im lặng thì ảnh vẫn ra, test vẫn xanh, nhưng số sai — và không ai biết cho đến khi so với Siril hoặc đo lại flux. Mọi fallback, mọi cast, mọi `except` đều phải trả lời: **ai biết chuyện này đã xảy ra?**

## Ba tầng lỗi

| Tầng | Ví dụ | Cách chặn |
|---|---|---|
| Pixel (sai số ngay) | S1 weight dùng chung 3 kênh; S2 NaN→0 | golden/parity test + đơn vị counts |
| Đường lỗi (crash/mất dữ liệu) | S3 PNG fail trả file cũ; S4 flush rồi replace; S6 GPU fail rồi CPU cộng đè | fail loud, atomic, không fallback mù |
| Quan sát/hệ thống | S9 opt_wmean im lặng; S10 telemetry nuốt lỗi; S13 unlink sót sidecar | stderr + telemetry một lần, đếm lỗi |

## Trạng thái S1–S20 (2026-11-11)

| # | Vấn đề | Trạng thái | Test |
|---|---|---|---|
| S1 | drizzle `weight_map` dùng chung 3 kênh → tối 3× | ✅ | `test_drizzle_level.py` |
| S2 | export NaN→0 | ✅ | `test_export_silent_failures.py` |
| S3 | PNG `imwrite` fail trả file cũ | ✅ | cùng file |
| S4 | `AtomicMemmap` flush fail vẫn replace | ✅ | `test_atomic_memmap.py` |
| S5 | tile cache không mtime/size | ✅ | `test_tile_cache_freshness.py` |
| S6 | drizzle GPU fail → CPU re-scatter (flux ×2) | ✅ | `test_drizzle_gpu_fail.py` |
| S7 | WCS bị nuốt → "0 sao" | ✅ | `test_wcs_loud.py` |
| S8 | sidecar denoise hỏng → `scale=1.0` | ✅ | `test_onnx_sidecar.py` |
| S9 | `opt_wmean` GPU→CPU im lặng | ✅ stderr + `opt_wmean_cpu_fallback` | `test_silent_fallbacks.py` |
| S10 | telemetry nuốt lỗi ghi | ✅ dòng đầu + đếm | cùng file |
| S11 | mosaic cache ghi không atomic | ✅ temp + `os.replace` | `test_mosaic_cache_atomic.py` |
| S12 | resampling fallback im lặng; affine suy biến hạ cấp | ✅ log once + `StackError` | `test_silent_fallbacks.py` |
| S13 | sidecar `close`/`unlink` nuốt lỗi | ✅ stderr | cùng file |
| S14 | hai `stretch_to_8bit` lệch default `symmetry_point` | ⏳ open | cần chốt hành vi ảnh xuất |
| S15 | `64 * channels` không nguồn | ✅ hằng số có tên + nguồn | không đổi hành vi |
| S16 | sentinel `nanmean(axis=0)` giả định channels-first | ✅ từ chối channels-last | `test_silent_fallbacks.py` |
| S17 | normalize 3-D sai layout (nhánh chết) | ✅ nhận cả 2 layout, còn lại raise | cùng file |
| S18 | cosmetic chọn kernel theo `shape[0] <= 16` | ⏳ open | cần đo trước khi đổi |
| S19 | CUDA pool `free_all_blocks` fail im lặng | ✅ stderr + `vram_pool_free_failed` | không có GPU test |
| S20 | `OSError` bị xếp là "backend failure" | ✅ raise, không retry CPU mù | `test_silent_fallbacks.py` |

Bằng chứng tổng: full suite **1344 passed / 0 failed / 5 skipped** (587 s, 2026-11-11), log `reports/beauty_20261111/full_suite_s9_s17.log`; smoke 5 frame `--combine opt_wmean` finite 1.0, G/R 1,0095.

## Bốn luật rút ra

1. **Fallback phải loud một lần**, không phải mỗi frame: `print(..., stderr)` + telemetry event (`opt_wmean_cpu_fallback`, `gpu_fallback`, `vram_pool_free_failed`). Xem [[Dispatcher thiết bị và fallback]].
2. **Derived data được phép fail, nhưng phải atomic**: cache `.npy` ghi temp rồi `os.replace`; đọc hỏng thì recompute và **không** ghi đè entry hỏng.
3. **Telemetry best-effort nhưng không im**: lần ghi lỗi đầu in stderr + đếm; im lặng hoàn toàn là mất audit trail đúng lúc cần nhất.
4. **Layout là hợp đồng, không phải phỏng đoán**: sentinel từ chối channels-last; normalize nhận cả `(h,w,3)` và `(3,h,w)`; layout khác → `StackError`. Xem [[Hai layout ảnh]].

## Checklist khi thêm fallback mới

- [ ] Có telemetry event + một dòng stderr ở lần đầu (không spam).
- [ ] Nêu rõ kết quả **khác** gì so với đường chính (estimator/float order/PSF).
- [ ] Có test giả lập backend fail → kết quả vẫn đúng + event xuất hiện.
- [ ] Không nuốt `OSError`/`StackError` như "backend failure".
- [ ] Nếu ghi file: temp + `os.replace`, hoặc `StackError` nếu flush fail.
- [ ] Cập nhật [[Canon — Đã chốt]] §6 + note này + canvas.

## Liên kết

- [[Canon — Đã chốt]] · [[Coding doctrine]] · [[Dispatcher thiết bị và fallback]]
- [[Telemetry và chẩn đoán]] · [[Hai layout ảnh]] · [[Nợ kỹ thuật và rủi ro]]
- Nguồn: `reports/program_20261111/01_silent_bugs.md`

> [!question]- Tự kiểm tra
> 1. Vì sao `except Exception: pass` quanh một fallback GPU lại nguy hiểm hơn crash?
> 2. Telemetry fail thì run có fail không, và người dùng biết bằng cách nào?
> 3. Ghi cache mosaic atomic khác gì `np.save` trực tiếp, và mask được ghi trước hay sau?
> 4. Sentinel nhận `(H,W,3)` thì chuyện gì xảy ra, và vì sao phải raise thay vì transpose?
