---
tags: [bai-hoc, quy-trinh]
aliases: [Coding doctrine, Quy tắc code]
cap-nhat: 2026-11-12
nguon: [AGENTS.md, reports/research_20261106/26_clean_code_doctrine.md, reports/research_20261106/27_doctrine_red_critique.md]
---

# Coding doctrine

> [!summary] Tinh thần
> "Sạch, gọn, thuật toán cao cấp" — nhưng **sạch được chứng minh bằng parity/golden test**, không bằng số dòng. Plumbing nhàm chán là hợp đồng, không phải nợ kỹ thuật.

## 13 quy tắc (bản nhớ nhanh)

1. **Research card trước khi code** — algorithm, công thức, refs, params có nguồn, file map, interface pure, test plan, perf budget, fallback. PR mô tả = link card.
2. **Parity/golden test là bằng chứng chính** — không phải LOC. Mỗi core: golden vector + CPU/GPU parity nếu 2 backend.
3. **Math core pure** — xp-compatible, không I/O. Plumbing được phép "nhàm chán"; batch/tile/resume determinism là hợp đồng, đừng DRY nếu nó đổi số.
4. **Caps là tripwire tư vấn** — file ≤400/800 LOC, function ≤40/80, complexity ≤8/10, params ≤6 → frozen dataclass. Vượt phải `# CAP-EXCEED(why)` một dòng. Fused kernel (Numba/CuPy) được dài.
5. **No silent fallback** — GPU→CPU phải raise hoặc telemetry-loud. Không nuốt `except Exception`. Mô hình đúng (nêu **tên hàm**, đừng nêu số dòng — số dòng trôi): `stacking/drizzle.py::_scatter_gpu` raise `StackError` kèm lý do
   "CPU fallback sẽ scatter lại vào cùng buffer và nhân đôi flux".
6. **Formula + nguồn trong docstring** — docstring là parity contract, có test ghim.
7. **One-algorithm-one-implementation** — chỉ dedup khi parity chứng minh. Repo có 3 engine; `gpu/stacking_gpu.py::StreamingStack` tự ghi non-parity.
8. **Measure-first** — refactor hiệu năng phải có benchmark gate; regression >5% = reject. Caps không áp ngược cho vectorized one-liner.
9. **Magic constant phải có nguồn** — paper / Siril `file:line` / measured. Ngoại lệ: bit-parity contract như `np.empty(16)` cho K≤16.
10. **CPU trước, GPU sau** — make it work → right → fast. CPU reference pass golden trước; parity layer; rồi mới GPU/NVRTC, gate ≥2×. Không bao giờ xoá CPU path.
11. **Verify anchor trước khi ghi** — mọi script vá/`apply_patch` phải `assert count == 1` trên một đoạn **đủ dài và duy nhất**, rồi in lại vùng vừa sửa. Chuỗi 8-space từng khớp *bên trong* một dòng 12-space và làm hỏng một hàm khác; một anchor quá ngắn từng làm hỏng bảng Canon. File trong repo là **CRLF**: `apply_patch` gửi LF sẽ fail — đọc/ghi bằng `open(newline='')`.
12. **Đo cả cold và steady** — sửa xong phải đo hai trạng thái: process mới (cold, gồm JIT) và lần lặp (steady). Một cải thiện cold mà làm steady chậm đi là **reject** (đã xảy ra: thay `std` bằng hai temp toàn ảnh, 2,50 → 2,81 s).
13. **Test phải chứng minh được nó fail** — trước khi tin một test mới, cố tình làm code sai (hoặc kiểm tra input có thật sự chạm đường đang test). Test rejection từng **pass giả** vì cosmetic repair đã sửa outlier trước khi clip nhìn thấy.

## Quy trình bắt buộc cho một thay đổi

Checklist này là **định nghĩa xong** cho mọi thay đổi code. Không tick đủ thì chưa xong:

1. **Đọc code thật** của file sẽ sửa (không dựa vào note, số dòng đã trôi).
2. **Lấy baseline**: chạy đúng suite liên quan *trước* khi sửa, ghi lại pass/fail.
3. **Card hoặc đoạn docstring** nêu thuật toán + công thức + nguồn (rule 1, 6).
4. **CPU reference trước**, golden test xanh, rồi mới GPU (rule 10).
5. **Đo cold + steady**, ghi số vào card; regression >5% = reject (rule 8, 12).
6. **Chứng minh test fail được** (rule 13), rồi mới tin nó.
7. **Suite liên quan + full suite**, đọc hết output; fail lạ phải phân loại *(do mình / có sẵn / môi trường)* kèm bằng chứng.
8. **Cập nhật**: CANON changelog → note vault → wikilink + canvas → `docs/08_PROGRESS.md`.
9. **Báo cáo**: số đo kèm ngày + log, nói rõ cái gì **chưa** làm và cái gì **chưa** chứng minh.

## Áp dụng vào repo này

| Tình huống | Quy tắc |
|---|---|
| Thêm combine method | #2 (golden) + #7 (một implementation) + #9 (nguồn Siril nếu là Siril-exact) |
| Tối ưu registration | #8 (benchmark gate) + #10 (CPU reference trước) |
| GPU kernel mới | #5 (fallback loud) + #10 (gate ≥2×, parity ≤1e-6) |
| Sửa `fits_stack.py` | #4 (CAP-EXCEED), tránh thêm đường thứ 5 |
| Đổi magic number | #9, ghi nguồn ngay trong comment |
| Thay một reduce/sort của CuPy | #8 + #12, xem [[Bẫy CUB và reduce của CuPy]] |
| Sửa bằng script vá | #11 (anchor + CRLF) |

## Phản biện đáng nhớ (Red critique)

- Caps có thể khuyến khích chia nhỏ vô nghĩa → chỉ là **tripwire**, không phải KPI.
- "Pure" không có nghĩa là "không state"; nghĩa là **không I/O và deterministic**.
- Parity không phải "giống hệt bit"; là **cùng hợp đồng số học trong tolerance của phương pháp**.

## Liên kết

- [[Kiểm thử và golden tests]] · [[Bài học điều tra]] · [[Ba engine xếp chồng]]
- [[Bẫy CUB và reduce của CuPy]] · [[Fused engine (frame-major)]]
- [[Bản đồ báo cáo và research]]

> [!question]- Tự kiểm tra
> 1. Vì sao không dedup 3 engine ngay?
> 2. CAP-EXCEED dùng khi nào?
> 3. "No silent fallback" nghĩa là gì trong thực tế?
