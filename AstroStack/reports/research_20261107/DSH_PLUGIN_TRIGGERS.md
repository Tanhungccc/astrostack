# DSH Plugin — Trigger Manifest (2026-11-07)

Cơ chế dùng: các plugin DSH là **skills** (SKILL.md) — agent gọi theo tên khi chủ đề khớp,
không tự động chạy. Bảng này định nghĩa **khi nào** dùng cái gì.

## Đã cài vào `~/.dsh/profiles/web` (DSH 0.2.1-rc.2)

| Plugin | Skill | Trigger (khi user nói/hỏi) |
|---|---|---|
| `@tt-a1i/archify-dsh` | `archify` | "vẽ sơ đồ kiến trúc/workflow/sequence/dataflow", "diagram cái plan này", "mô tả luồng pipeline", "convert Mermaid" |
| `dsh-docs-mode` | `doc-quality` | "kiểm tra/soi/so sánh tài liệu", "check chất lượng docs", "đánh số lại", "Markdown → PDF", "chụp màn hình UI" |
| `dsh-docs-mode` | `tech-doc-deai` | "đi AI 味/khử AI vibe", "viết cho giống người", "chỉnh câu AI" (tài liệu kỹ thuật) |
| `dsh-docs-mode` | `doc-template-learning` | "học template tài liệu từ file này", "tạo skeleton tài liệu mới" |
| `@a9i5k4/dsh-auto-memory` | (plugin nền) | tự động — memory 3 lớp + handoff ledger khi dùng DSH web |
| `dsh-context` | (plugin nền) | tự động — dashboard insight context trong DSH web |
| `dsh-cost-meter` | (plugin nền) | tự động — hiển thị chi phí/token trong DSH web |
| `dsh-vision-router` | (plugin nền) | tự động — dán ảnh để model xem trong DSH web |
| `dsh-auto-review` | (plugin nền) | khi có approval request trong DSH — model 2 tự review |

## Hai môi trường dùng

1. **Môi trường ZCode (đang chat ở đây):**
   - Plugin DSH KHÔNG tự xuất hiện — ZCode chỉ thấy skills trong `~/.zcode/skills/`.
   - Muốn tôi dùng được trong session ZCode: mount (symlink) skill từ
     `~/.dsh/profiles/web/skills/pnpm-*` → `~/.zcode/skills/<tên>`.
   - Sau khi mount → các skill xuất hiện trong system-reminder → tôi tự gọi khi trigger khớp.
2. **Môi trường DSH web (`dsh web` sau khi restart):**
   - Tất cả plugin nền + skill hoạt động tự động (memory/context/cost/vision/auto-review).

## Trạng thái hiện tại
- [x] 7 plugin đã cài vào DSH profile web
- [ ] restart `dsh web` để load plugin (chưa làm)
- [x] mount skill vào ZCode (đã symlink archify/doc-quality/tech-doc-deai/doc-template-learning → `~/.zcode/skills/`)

## Kiểm tra nhanh
- DSH: `dsh --profile web --dump-config | grep -i "archify\|docs-mode\|auto-memory\|context\|cost\|vision\|review"`
- ZCode: `ls ~/.zcode/skills/ | grep -i "archify\|doc-quality\|tech-doc\|doc-template"`
