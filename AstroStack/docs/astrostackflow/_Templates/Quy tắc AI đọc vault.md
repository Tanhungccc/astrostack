---
tags: [quy-tac, ai-nav]
aliases: [Quy tắc AI đọc vault, AI vault contract, Vault-as-path]
cap-nhat: 2026-11-12
nguon: [docs/astrostackflow/Welcome.md, docs/astrostackflow/00_Index/AstroStack Brain.md, docs/astrostackflow/00_Index/Canon — Đã chốt.md]
---

# Quy tắc AI đọc vault

> [!summary] Một câu để nhớ
> Vault là **bản đồ đường dẫn**, không phải bản sao code. AI đọc note để biết *đi đâu tiếp* — code → card → note → hub và ngược lại. Mọi quy tắc dưới đây phục vụ một mục tiêu: **AI session mới đi đúng đường mà không lạc.**

## 7 quy tắc biểu diễn

| # | Quy tắc | Lỗi vi phạm gây ra |
|---|---|---|
| 1 | **`nguon` = bản đồ 2 chiều bắt buộc** — đường dẫn đầy đủ, parse được (`src/...`, `reports/...`) | AI không biết note này nối tới code/card nào → lạc |
| 2 | **Một sự thật, một nơi** — số liệu chỉ sống ở [[Canon — Đã chốt]] + card; note khác link + tóm tắt có mốc | Cùng 1 số ở 4 note, 1 note cũ → AI không biết nguồn nào thắng |
| 3 | **Trạng thái: ~~gạch ngang~~ + F-id + ngày** — pattern `~~cũ~~ — đã đóng (F29, 2026-11-12)` | AI không phân biệt được cái nào mở/cái nào đã đóng |
| 4 | **Tóm tắt phải khớp nơi chi tiết nằm** — không trỏ sai chỗ (bài học: "P5–P8 nằm trong Bẫy CUB" sai — Bẫy CUB chỉ có P6–P7, P5/P8 ở card) | AI đi theo tóm tắt → đến note không có chi tiết → lạc |
| 5 | **Tiêu đề = câu hỏi/cãi, không phải chủ đề** — "Bẫy CUB và reduce của CuPy" ✓, "GPU kernels" ✗ | AI không map được note → câu hỏi nào |
| 6 | **Không phụ thuộc ngữ cảnh phiên** — cấm "như đã bàn hôm trước"; mọi thứ nằm trong file hoặc wikilink | AI đọc vault lần đầu mỗi session → mất ngữ cảnh |
| 7 | **Khối Tự kiểm tra = test của note** — AI phải trả lời được 3 câu từ nội dung note, không cần mở code | Trả lời không được → note thiếu cơ chế hoặc thiếu số |
| 8 | **Một backlog, một nơi** — thứ tự + trạng thái công việc chỉ sống ở [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] (`AP-nn`). Nợ/bug = `S##` ở [[Nợ kỹ thuật và rủi ro]]; thuật toán = `card NN`; trang module/plan chỉ được **link** ID, không tự giữ list "còn làm" | 6 trang plan cùng giữ backlog (xảy ra 2026-11-16): trùng, mâu thuẫn thứ tự, AI phiên mới không biết trang nào thắng, việc bị quên |

## 4 anti-pattern

1. **Bảng số copy ở nhiều note** → drift, không rõ nguồn chuẩn.
2. **Số không mốc ngày** → AI trình bày số 2026-11-04 như hiện tại.
3. **Alias trùng / quá nhiều** → wikilink resolve mơ hồ.
4. **Backlog rải rác** → cùng một việc mang 3 ID khác nhau ở 3 trang (`N-47d` / `P1.4` / "A" trong hội thoại), không biết cái nào đã làm. Thuốc: quy tắc 8 + bảng ánh xạ ID ở Roadmap §3.

## Template 1 note

```markdown
---
tags: [kien-truc]          # 1-2 tag
aliases: [...]             # chỉ tên thật sự dùng
cap-nhat: YYYY-MM-DD
nguon: [src/.../file.py, reports/.../card.md]
---
# <Câu hỏi/cãi — không phải chủ đề>
> [!summary] Một câu để nhớ = claim + số + mốc

## Cơ chế (vì sao) — không liệt kê code
## Trạng thái: ~~cũ~~ → mới (F-id, ngày)
## Liên kết: hub · canon · code-adjacent
> [!question]- Tự kiểm tra (3 câu)
```

## Ba tầng trừu tượng (AI đọc theo cần)

| Tầng | Ví dụ | AI đọc khi nào |
|---|---|---|
| **Hub** | [[AstroStack Brain]], [[Bản đồ module]] | Định hướng, tìm note đúng |
| **Note** | [[Fused engine (frame-major)]], [[Bẫy CUB và reduce của CuPy]] | Hiểu cơ chế + vì sao |
| **Canon + card** | [[Canon — Đã chốt]], `reports/.../card.md` | Cần số chính xác / bằng chứng |

## Quy ước ID (F-id, N-id, P-id)

- **F-id** (F1–F…): sự thật đã đo, sống ở [[Canon — Đã chốt]] — `nguon` của Canon trỏ tới `reports/beauty_20261111/08_CANON.md`.
- **N-id**: nợ kỹ thuật, sống ở [[Nợ kỹ thuật và rủi ro]].
- **P-id**: bước/chuỗi tối ưu, sống ở note kiến trúc tương ứng (vd: P4→P9 ở [[Fused engine (frame-major)]]) — **không tách note riêng** (chuỗi nhân quả, xem [[Bẫy CUB và reduce của CuPy]]).
- ID là *nhãn vắn*; chi tiết thật nằm ở note/canon — tìm bằng `grep` theo ID nếu wikilink không trỏ thẳng.

## Liên kết

- [[Welcome]] · [[AstroStack Brain]] · [[Canon — Đã chốt]]
- Nguồn triết lý: cuộc thảo luận 2026-11-12 về "vault = đường dẫn cho AI"

> [!question]- Tự kiểm tra
> 1. AI đọc note mà không thấy `nguon` đầy đủ → vi phạm quy tắc nào?
> 2. Note nào là nơi duy nhất được phép chứa số liệu đo chính thức?
> 3. Vì sao P5–P8 không được tách thành 4 note riêng?
