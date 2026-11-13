---
tags: [nghien-cuu]
aliases: [Reports, Research map, Báo cáo]
cap-nhat: 2026-11-11
nguon: [reports/, docs/]
---

# Bản đồ báo cáo và research

> [!summary] Quy ước
> `docs/` = kiến trúc và vận hành ổn định. `reports/` = bằng chứng một-lần (số đo, ảnh, quyết định). Đừng trích report cũ như thể là trạng thái hiện tại.

## `reports/`

| Thư mục | Chứa gì | Dùng khi |
|---|---|---|
| `acceptance_825/` | telemetry, log, benchmark Siril, ảnh final | cần số đo thật 412/825 frame |
| `research_20261106/` | doctrine, research cards, survey 10 app | viết card trước khi code |
| `research_20261107/` | astrometry.net, star size, tilt/aberration | sửa quality/detection |
| `research_20261108/` | wave nghiên cứu tiếp | tra thuật toán mới |
| `research_20261109/` | Alcyone, noise model | train denoiser |
| `research_20261113/` | S4: hybrid moments-winsorized cho fused (biên từ moment, không sort, O(1)) | kappa cao cấp — target peak-ratio ≥0,99 vs tiled-winsorized |
| `preview_speckle/` | ảnh side-by-side ASIF | kiểm tra hiển thị |
| `perf_cpu_gpu/` | probe parity, benchmark | trước khi đổi default GPU |
| `f50_validation_20261108/` | validate 50 frame | gate registration |
| `NGC7293_validation/` | báo cáo khoa học | so với Siril |
| `reg_bottleneck/` | phân tích registration | tối ưu pre-pass |

## `docs/` quan trọng

| File | Nội dung |
|---|---|
| `00_OVERVIEW/REPO_MAP.md` | cây, luồng, Green/Red, 3 rủi ro |
| `01_ARCHITECTURE/ARCHITECTURE_MATSIX.md` | 3 ma trận + dispatcher |
| `02_OPERATIONS/OPERATIONS.md` | CLI cookbook |
| `03_PARITY/SIRIL_PARITY.md` | đối chiếu từng feature |
| `08_PROGRESS.md` | nhật ký phiên (bắt buộc cập nhật) |
| `09_HANDOFF.md` | trạng thái mới nhất + việc tiếp |
| `11_PIPELINE_STAGES.md` | 14 giai đoạn + số đo |
| `12_TEST_PLAN.md` | kế hoạch test tuần tự |
| `14..19_*_GATES.md` | gate từng tầng |
| `20_RESEARCH_OPEN_SOURCE_STACKERS.md` | survey 7 app |

## Research card

Mẫu: `reports/research_20261106/28_research_card_p2_pc_path.md`.
Card phải có 11 mục: domain contract, algorithm, công thức, refs, params có nguồn, file map, interface pure, golden tests, perf budget, fallback loud, open questions.

Card đã viết (chờ duyệt/đã dùng): 44 HFR core, 45 tilt/aberration, 46 simplexy annotation.

## Cách đọc report đúng

1. Xem **ngày** và **commit** trong report.
2. Xem input là dataset nào (30/412/825 frame).
3. Xem kết luận có gate định lượng hay chỉ "trông đẹp".
4. Nếu số liệu quan trọng: mở telemetry gốc, đừng trích bảng.

## Liên kết

- [[Lịch sử và tiến trình]] · [[Coding doctrine]] · [[Dữ liệu thật và quy trình kiểm chứng]]

> [!question]- Tự kiểm tra
> 1. Khi nào đọc `reports/` thay vì `docs/`?
> 2. Research card phải có mục nào bắt buộc?
> 3. Vì sao không trích bảng số từ report cũ?
