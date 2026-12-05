---
tags: [module, qc]
aliases: [qc, self_check, beauty_metrics, stage_trace]
cap-nhat: 2026-12-05
nguon: [reports/research_20261106/50_research_card_beauty_metrics_harness.md, src/astrostack/qc/self_check.py, src/astrostack/qc/beauty_metrics.py, src/astrostack/qc/stage_trace.py, tests/test_self_check.py, tests/test_self_check_state_subset.py, tests/test_beauty_metrics.py]
---

# qc/ — kiểm định chất lượng ảnh, chốt chặn cuối chuỗi & truy vết giai đoạn

> [!summary] Một câu
> `qc/` biến đầu ra của pipeline thành các đại lượng vật lý có thể phản chứng (`beauty_metrics.py`), chặn lớn mọi master hỏng ở cuối chuỗi autopilot (`self_check.py` — **AP-8**), và ghi dấu vết từng chặng hậu kỳ (`stage_trace.py`).

## Ba file, ba vai trò

| File | Vai trò | Hợp đồng |
|---|---|---|
| `qc/beauty_metrics.py` (**AP-2**, card 50) | Tính 8 số đo độc lập trên master tuyến tính (`measure_master`) | Pure core, không I/O/stretch; không gộp điểm tổng hợp tùy tiện; **NaN là trạng thái, không phải giá trị** (S22) |
| `qc/self_check.py` (**AP-8**, card 67 / 70 / 95) | Kiểm tra cuối chuỗi (`measure_master_evidence` → `self_check` → `stamp_self_check`) | Từ chối lớn khi hỏng + giữ file chứng cứ; dập header `SELFCHK` (`OK` \| `REFUSED`) & `SELFWHY` |
| `qc/stage_trace.py` (card 136) | Ghi `*.stages.jsonl`, `*.stages.md` và ảnh preview từng bước | Dùng chung công thức `beauty_metrics.robust_sky` + `image_state_metrics` (F52/F53), chỉ phục vụ chẩn đoán |

## Cổng chặn cuối chuỗi `qc/self_check.py` (AP-8)

`self_check(ev, state_only=...)` kiểm định `SelfCheckEvidence` qua các hằng số có nguồn trong docstring:

| Điều kiện từ chối (`REFUSED`) | Hằng số ngưỡng | Ghi chú hành vi |
|---|---|---|
| `nan_fraction > NAN_MAJORITY` | `0.5` | Mọi frame/master thiếu quá nửa độ phủ là hỏng (S22) |
| `sat_fraction > SAT_MAJORITY` | `0.5` | Master cháy bão hòa quá nửa không mang dữ liệu |
| `content_range <= 0` | `p99.9 - p0.1 <= 0` | Bắt artifact phẳng / toàn 0 (như lỗi NaN-median trước đây ở `finish_guided`) |
| `peak_sky_ratio < MIN_PEAK_SKY_RATIO` | `2.0` | **Có điều kiện nền trời (`sky_level > 0`)**: artifact đã trừ nền (`BE`) đặt `sky ≈ 0`, chuyển sang kiểm `n_stars` |
| `n_stars == 0` | `0` | Master màu không có sao tách được (`state_only=False`) |
| `fwhm_px > session_fwhm_px * FWHM_REGRESSION` | `1.3` *(provisional)* | Neo theo FWHM ngay **trước** hậu kỳ (bỏ qua nếu thiếu anchor phiên) |
| `delta_e_sky > DELTA_E_REFUSE` | `2.0` *(provisional; warn `1.0`)* | Chỉ kiểm khi còn `sky_level > 0`; thiếu bằng chứng thì skip + warn, không đoán |

### Hai chế độ trạng thái & nhãn FITS (`SELFCHK` / `SELFWHY`)

1. **Master tuyến tính (`state_only=False`):** đo đầy đủ qua `measure_star_integrity` + `beauty_metrics.measure_master` và kiểm toàn bộ 7 điều kiện trên.
2. **Artifact sau hậu kỳ (`state_only=True`, card 70 / 95):** chỉ đo tập con bất biến theo trạng thái (`nan_fraction`, `sat_fraction`, `content_range` — bit-identical với đường full, ghim bởi `tests/test_self_check_state_subset.py`), tránh sập detector trên ảnh đã stretch (`8.4 s → ~0.12 s`).
3. **Provenance FITS (`stamp_self_check`):** ghi tối đa 67 ký tự ASCII vào `SELFCHK` (`OK` hoặc `REFUSED`) và `SELFWHY` (`"; ".join(reasons) or "ok"`) kèm dòng `HISTORY` của AP-8; **không bao giờ xóa file bị từ chối**.

## Liên kết

- [[Bản đồ module]] · [[pilot]] · [[Nợ kỹ thuật và rủi ro]] (`S22`, `S35`, `S37`) · [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] (`AP-2`, `AP-8`, `AP-13`)
