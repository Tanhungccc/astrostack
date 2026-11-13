---
tags: [mau]
aliases: [Module card template]
cap-nhat: 2026-11-11
---

# Module card (mẫu)

> Sao chép note này khi thêm một module mới vào vault. Xoá phần hướng dẫn.

## Frontmatter

```yaml
---
tags: [module, <domain>]
aliases: [<tên file>, <tên khác>]
cap-nhat: YYYY-MM-DD
nguon: [src/astrostack/<file>.py, docs/<...>.md]
---
```

## Thân note

```markdown
# <Tên module>

> [!summary] Vai trò
> Một câu: module này chịu trách nhiệm gì, không làm gì.

## API chính
| Hàm / class | Việc | Ghi chú |

## Hợp đồng (invariants)
- layout vào/ra
- dtype
- thứ tự đọc / determinism
- điều kiện raise

## Bẫy
> [!danger] ...

## Test bảo vệ
- tests/...

## Liên kết
- Note liên quan (dùng wikilink, không phải placeholder)

> [!question]- Tự kiểm tra
> 1. ...
> 2. ...
```

## Quy tắc

- Mỗi note **một** module. Không gộp "stacking" chung chung.
- Mọi khẳng định về hành vi phải có `file:line` hoặc tên hàm.
- Số đo phải ghi ngày.
- Nếu chưa chắc: ghi `> [!question] Chưa xác minh` thay vì đoán.

## Liên kết

- [[Bản đồ module]] · [[Coding doctrine]]
