---
tags: [hub]
aliases: [AstroStack Brain, MOC AstroStack, Bộ não AstroStack]
cap-nhat: 2026-11-12
nguon: [AGENTS.md, docs/README.md, docs/10_ARCHITECTURE_TREE.md, docs/11_PIPELINE_STAGES.md]
---

# AstroStack Brain

> [!summary] Một câu để nhớ
> AstroStack là **stacker FITS out-of-core**: chia ảnh thành **tile**, giữ accumulator trên **memmap**, checkpoint **sau mỗi tile**, và mọi phép toán chạy được trên **CPU (numpy) hoặc CUDA (CuPy)** với cùng một hợp đồng số học.

> [!important] CANON — đọc trước khi trích dẫn
> [[Canon — Đã chốt]] là nguồn duy nhất cho "chuẩn": hợp đồng AI, 12 bước method-of-record, 5 ngưỡng công bố, và danh sách OPEN.
> Note khác **link tới**, không copy.

Đây là điểm vào của mạng ghi nhớ. Mỗi note là một "nơ-ron": có **ý chính**, **cơ chế**, **bẫy**, và **câu hỏi tự kiểm tra** ở cuối.

## Đọc trong 30 phút (đường ngắn nhất)

0. [[Canon — Đã chốt]] — những gì không tranh luận lại.
1. [[Kiến trúc tổng thể]] — 4 lớp, 3 ma trận.
2. [[Luồng 14 giai đoạn]] — chuyện gì xảy ra khi gõ `astrostack stack`.
3. [[Mô hình tile out-of-core]] — vì sao không bao giờ nạp cả dataset.
4. [[Hai layout ảnh]] — `(3,H,W)` vs `(H,W,3)`, nguồn của rất nhiều bug.
5. [[Gotchas]] — những cái bẫy đã trả giá bằng máu.
6. [[Coding doctrine]] § *Quy trình bắt buộc cho một thay đổi* — checklist 9 bước;
   không tick đủ thì một thay đổi **chưa xong**.

## Sáu nhánh

### 1. Kiến trúc
- [[Kiến trúc tổng thể]]
- [[Ba engine xếp chồng]]
- [[Mô hình tile out-of-core]]
- [[Hai layout ảnh]]
- [[Dispatcher thiết bị và fallback]]
- [[Luồng 14 giai đoạn]]
- [[Fused engine (frame-major)]] — đường nhanh nhất, chưa làm production

### 2. Module
→ [[Bản đồ module]]

Trọng tâm: [[fits_stack]] · [[backends]] · [[TileStacker]] · [[cfa]] · [[fits_io]] · [[registration]] · [[quality]] · [[preview]] · [[stretch và export]] · [[postprocess và background]] · [[celestial]] · [[sentinel]] · [[star_recovery]] · [[gpu]] · [[gui]] · [[ai]]

### 3. Thuật toán
→ [[Bản đồ thuật toán]]

[[CFA debayer và pattern]] · [[Sigma clipping và rejection]] · [[Chuẩn hoá IKSS]] · [[Drizzle]] · [[Công thức stretch]] · [[Plate solve quad-hash]]

### 4. Vận hành
→ [[Bản đồ vận hành]]

[[Runtime và môi trường]] · [[Lệnh chạy thường dùng]] · [[Telemetry và chẩn đoán]] · [[Kiểm thử và golden tests]] · [[Dữ liệu thật và quy trình kiểm chứng]]

### 5. Bài học
[[Coding doctrine]] · [[Bài học điều tra]] · [[Silent bugs và fallback]] · [[Bẫy CUB và reduce của CuPy]] · [[Nợ kỹ thuật và rủi ro]] · [[Gotchas]] · [[Đo flux sao]] · [[Ôn tập nhanh]]

### 6. Nghiên cứu & lịch sử
[[Bản đồ báo cáo và research]] · [[Lịch sử và tiến trình]] · [[Chương trình 2026-11]] · [[Chương trình ảnh đẹp 2026-11]] · [[Kiểm kê thuật toán và kế hoạch vượt Siril]]

## Bản đồ theo câu hỏi

| Câu hỏi | Note |
|---|---|
| Vì sao stack không hết RAM? | [[Mô hình tile out-of-core]] |
| GPU lỗi thì chuyện gì xảy ra? | [[Dispatcher thiết bị và fallback]] |
| Vì sao ảnh ra bị lệch màu? | [[Công thức stretch]], [[preview]] |
| Vì sao master mất sao? | [[star_recovery]], [[Bài học điều tra]] |
| Thêm combine method mới ở đâu? | [[fits_stack#Bảng combiner|fits_stack § Bảng combiner]] |
| Sửa CFA pattern sai thế nào? | [[CFA debayer và pattern]] |
| Test nào là bằng chứng "sạch"? | [[Kiểm thử và golden tests]] |
| Sao chậm 898 s ở đâu? | [[Luồng 14 giai đoạn]] |
| Vì sao lần chạy đầu chậm hơn 3× lần sau? | [[Bẫy CUB và reduce của CuPy]] |
| Stack nhanh nhất hiện tại là đường nào? | [[Fused engine (frame-major)]] |
| Train Alcyone chạy nền ra sao? | [[ai]], [[Gotchas#Vận hành]] |
| Đã đủ thuật toán cao cấp chưa? | [[Kiểm kê thuật toán và kế hoạch vượt Siril]] |

## Quy ước

→ Luật biểu diễn đầy đủ: [[Quy tắc AI đọc vault]] (AI bắt buộc đọc trước khi viết/sửa note).

- **Nguồn số liệu**: mỗi con số đo đều ghi ngày + file telemetry/report. Số cũ không được trình bày như hiện tại.
- **Trạng thái**: note ghi `cap-nhat` ở frontmatter; repo đang dirty (HEAD `1a145b1`, 2026-11-10).
- **Liên kết hai chiều**: cuối mỗi note có mục *Liên kết*; Obsidian backlink sẽ nối ngược lại.

## Trạng thái tri thức (2026-11-11)

| Mảng | Độ tin cậy | Ghi chú |
|---|---|---|
| Kiến trúc, tile, layout | Cao | đọc trực tiếp `fits_stack.py`, `pipeline.py`, `backends.py` |
| Số đo hiệu năng | Cao (fused) / Trung bình (tiled) | fused đo lặp 2026-11-12 (5 mẫu, log card §8–§12); telemetry tiled vẫn là số 2026-11-04 |
| Test suite | Cao | **1438 passed / 0 failed / 23 skipped** (571 s, 2026-11-12, sau N7 — filters+weights fused) |
| Sentinel / Alcyone | Trung bình–thấp | nhiều WIP, xem [[Nợ kỹ thuật và rủi ro]] |

> [!warning] Đừng tin trí nhớ, hãy tin mã
> Mọi note ở đây là bản đồ, không phải bản sao. Trước khi sửa code, mở đúng file và đọc lại — số dòng đã trôi từ 2026-11-04.
