# AstroStack — Documentation Index

Mỗi chủ đề có **một** nơi ghi nhớ. Đọc theo nhu cầu, đừng đọc hết.

```mermaid
flowchart LR
    ROOT["docs/README.md<br/>(index)"] --> MAP["REPO_MAP.md<br/>cây + luồng + Green/Red + rủi ro"]
    ROOT --> OPS["OPERATIONS.md<br/>CLI, GUI, GPU, telemetry"]
    ROOT --> ARCH["ARCHITECTURE_MATSIX.md<br/>3 ma trận + dispatcher"]
    ROOT --> PAR["SIRIL_PARITY.md<br/>đối chiếu từng tính năng"]
    ROOT --> HIST["PROJECT_HISTORY.md<br/>lịch sử, quyết định, bài học"]
    ROOT --> BUG["BUG_INVESTIGATION_2026-11-02.md<br/>audit 104 finding + §5 hậu kiểm"]
    ROOT --> VAL["../reports/NGC7293_validation/<br/>bằng chứng thực nghiệm"]
```

## Theo câu hỏi

| Câu hỏi | Đọc |
|---|---|
| Hệ thống gồm những gì, chỗ nào đứt gãy? | `REPO_MAP.md` |
| Chạy lệnh nào, flag nào làm gì? | `OPERATIONS.md` |
| Ba ma trận, dispatcher, fallback hoạt động ra sao? | `ARCHITECTURE_MATSIX.md` |
| AstroStack so với Siril ở từng tính năng? | `SIRIL_PARITY.md` |
| Vì sao có quyết định X, bug Y đã sửa thế nào? | `PROJECT_HISTORY.md` §3, `BUG_INVESTIGATION_2026-11-02.md` §5 |
| Kết quả NGC 7293 / so ảnh Siril? | `../reports/NGC7293_validation/REPORT.md`, `method_search/METHOD_SEARCH_REPORT.md` |
| Cài đặt môi trường, build exe? | `SETUP_GUIDE.md`, `../BUILD_GPU.md` |

## Theo giai đoạn (tài liệu lịch sử)

`project_plan.md`, `phase2a_quality_estimation.md`, `INTEGRATION_ARCHITECTURE.md`,
`cpp_backend_pseudocode.md`, `architecture.md`, `statistics_formulas_addendum.md`,
`PHASE4_CELESTIAL_DATABASE.md` — spec của từng phase. Trạng thái thực tế luôn lấy từ
`REPO_MAP.md`, không lấy từ các file này.

## Archive

`archive/` chứa báo cáo một-lần của các phase (`FINAL_REPORT`, `PHASE1..3`, `STATUS`,
`PROJECT_DASHBOARD`, `integration_summary`, `ARCHITECTURE` bản root). Nội dung đã được
tổng hợp vào `PROJECT_HISTORY.md`; giữ lại để tra cứu chi tiết, không dùng làm nguồn
trạng thái.
