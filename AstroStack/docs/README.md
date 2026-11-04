# AstroStack — Mạng lưới tài liệu (Tree Index)

> Quy ước: mỗi chủ đề có **một** nơi ghi nhớ. Đọc theo nhu cầu, đừng đọc hết.
> **Tiến trình công việc luôn được ghi vào `PROGRESS.md`** — mỗi phiên làm việc phải cập nhật file đó.

```mermaid
flowchart LR
    ROOT["docs/README.md<br/>(tree index)"]
    ROOT --> PR["08_PROGRESS.md<br/>tiến trình mọi phiên"]
    ROOT --> OV["00_OVERVIEW/REPO_MAP.md<br/>cây + luồng + Green/Red + rủi ro"]
    ROOT --> ARC["01_ARCHITECTURE/ARCHITECTURE_MATSIX.md<br/>3 ma trận + dispatcher + guards"]
    ROOT --> OP["02_OPERATIONS/OPERATIONS.md<br/>CLI, GUI, GPU, telemetry, setup"]
    ROOT --> GU["02_OPERATIONS/HUONG_DAN_SU_DUNG.md<br/>GUI manual (tiếng Việt)"]
    ROOT --> PA["03_PARITY/SIRIL_PARITY.md<br/>đối chiếu Siril + workflow appendix"]
    ROOT --> HI["04_HISTORY/PROJECT_HISTORY.md<br/>lịch sử + khó khăn + decision log"]
    ROOT --> BU["04_HISTORY/BUG_INVESTIGATION_2026-11-02.md<br/>audit 104 finding + §5 hậu kiểm"]
    ROOT --> AU["05_AUDITS/<br/>AUDIT_IMAGE_PROCESSING + AUDIT_COLOR_PIPELINE"]
    ROOT --> CE["06_CELESTIAL/PHASE4_CELESTIAL_DATABASE.md"]
    ROOT --> AL["07_ALGORITHMS/<br/>statistics_formulas + cpp_backend_pseudocode + algorithms/"]
    ROOT --> HD["09_HANDOFF.md<br/>trạng thái mới nhất + việc tiếp theo"]
    ROOT --> AR["archive/<br/>báo cáo một-lần các phase (đã tổng hợp vào HISTORY)"]
```

## Theo câu hỏi

| Câu hỏi | Đọc |
|---|---|
| Tiến trình mọi phiên, đã làm gì, còn dở gì? | `08_PROGRESS.md` |
| Hệ thống gồm những gì, chỗ nào đứt gãy? | `00_OVERVIEW/REPO_MAP.md` |
| Chạy lệnh nào, flag nào làm gì? | `02_OPERATIONS/OPERATIONS.md` |
| Ba ma trận, dispatcher, fallback hoạt động ra sao? | `01_ARCHITECTURE/ARCHITECTURE_MATSIX.md` |
| AstroStack so với Siril ở từng tính năng? | `03_PARITY/SIRIL_PARITY.md` |
| Vì sao có quyết định X, bug Y đã sửa thế nào? | `04_HISTORY/PROJECT_HISTORY.md` §3, `04_HISTORY/BUG_INVESTIGATION_2026-11-02.md` §5 |
| Kết quả NGC 7293 / so ảnh Siril? | `../reports/NGC7293_validation/REPORT.md` |
| Xây dựng môi trường, build exe? | `../BUILD_GPU.md` (+ §9 trong OPERATIONS) |
| Thuật toán tham chiếu? | `07_ALGORITHMS/` |
| Trạng thái mới nhất + việc tiếp theo? | `09_HANDOFF.md` |

## Archive

`archive/` chứa báo cáo một-lần của các phase (`FINAL_REPORT`, `PHASE1..3`, `STATUS`,
`PROJECT_DASHBOARD`, `integration_summary`). Nội dung đã được tổng hợp vào
`04_HISTORY/PROJECT_HISTORY.md`; giữ lại để tra cứu chi tiết, không dùng làm nguồn
trạng thái.
