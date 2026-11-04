# SKILL — AstroStack core engineering

Áp dụng skill này cho **mọi** thay đổi trong `D:\tapcode\AstroStack`. Mục tiêu của chủ dự án:
tối ưu, tối đa, tối tân, hoàn hảo — không có việc "làm nửa vời".

## 1. Chuẩn chất lượng (bắt buộc)

- Không ship code chết: không tham số nhận vào mà bỏ qua, không hàm viết xong không gọi,
  không docstring mô tả tính năng không tồn tại.
- Không để lại dòng thừa: import không dùng, biến gán-rồi-bỏ, nhánh `if` không thể chạm,
  comment lặp lại code. Khi sửa một khối, dọn luôn phần thừa quanh nó.
- Mọi kết luận phải kèm bằng chứng `file:line` hoặc số đo. Không nói "đã nhanh hơn" khi
  chưa đo; không nói "đã sửa" khi chưa chạy lại test.

## 2. Trước khi sửa: bản đồ ảnh hưởng (cross-file)

1. `code_search` tên hàm/hằng/flag **trước** khi đổi chữ ký — tìm cả `tests/`, `scripts/`,
   `docs/`, `examples/`.
2. Kiểm tra 3 thứ luôn đi cùng nhau:
   - **Layout**: CLI `(3,H,W)` channels-first vs in-memory `(H,W,3)` channels-last
     (`representation.py`); `postprocess` chỉ nhận channels-first.
   - **Header FITS**: key mới (`WHTSRC`, `WHCLIP`, `STACKMTH`…) phải có test đọc lại và
     tài liệu trong `docs/OPERATIONS.md`.
   - **Telemetry**: mỗi quyết định dispatch/fallback phải là một event JSONL.
3. Đổi hành vi ở một module ⇒ cập nhật: test discriminating, `docs/OPERATIONS.md`,
   `docs/SIRIL_PARITY.md` (nếu là tính năng đối chiếu Siril), và `docs/REPO_MAP.md`
   (nếu trạng thái Green/Red thay đổi).

## 3. Kiểm chứng (không được rút gọn)

```powershell
$env:PYTHONUTF8 = "1"
py -3.13 -m pytest -q                       # full suite, phải 0 failed
py -3.13 -m pytest tests/<file> -q -k <tên> # khi lặp một lỗi
PYTHONPATH=src py -3.13 -m astrostack.cli stack ...   # smoke thật
```

- Chạy test **sau** thay đổi cuối cùng; kết quả cũ không tính.
- Nếu test đỏ: sửa nguyên nhân, **không** nới assertion, không skip, không thêm `noqa`.
- Khi fixture sai chứ không phải code sai: sửa fixture + ghi comment nêu contract
  (ví dụ: pre-pass auto-weight chỉ chấm crop giữa 50%).

## 4. Phòng vệ (Chaos Check)

Mỗi thay đổi phải trả lời được 4 nhóm rủi ro:

| Nhóm | Câu hỏi bắt buộc |
|---|---|
| NaN/Inf | Điểm nối ma trận có gọi `guards.assert_no_nans` / `nan_fraction` chưa? |
| Bộ nhớ GPU | Có `cp.asarray` mới trong vòng lặp? pool có bị phình? OOM có halve-tile rồi fallback CPU? |
| Race/thread | Ai ghi vào memmap/tile? Có khoá hay phân vùng theo index? ThreadPool có chia sẻ state? |
| I/O & OS | `fits.open` có nằm trong `_OPEN_FITS_LIMIT`? memmap có `flush()` + `close()` trong `finally`? |

Đính kèm khối `[Chaos Check]` (2 kịch bản xấu nhất + hàng rào) khi mô tả thay đổi.

## 5. Đối chiếu Siril

- Siril trong `siril-master/` là **tham chiếu toán học** (GPLv3) — chỉ đọc, không copy code.
- Trước khi khẳng định "parity", mở đúng file và trích dòng:
  - rejection: `siril-master/src/stacking/rejection_float.c` (percentile: dòng 32–44)
  - stacking/weights: `siril-master/src/stacking/sum.c`
  - registration: `src/registration/matching/match.c`, `src/registration/3stars.c`
- Ghi kết quả vào `docs/SIRIL_PARITY.md` kèm `file:line` hai phía.

## 6. Môi trường & lệnh

- Runtime chính: `py -3.13` (GPU + PySide6 + pytest-qt). **Không dùng `python` trần**.
- `py -3.10` legacy GPU; `py -3.15` chỉ để xem drift CPU-only.
- Test: `py -3.13 -m pytest -q` (pythonpath=src từ `pyproject.toml`).
- GUI: `PYTHONPATH=src py -3.13 -m astrostack.gui.main_window`.
- Đường dẫn có dấu cách/tiếng Việt: luôn dùng `pathlib`, đặt `PYTHONUTF8=1`.

## 7. Khi kết thúc một phiên

Cập nhật **một** nơi ghi nhớ, không rải rác:
- `docs/REPO_MAP.md` — trạng thái tích hợp, rủi ro, routing plan.
- `docs/PROJECT_HISTORY.md` — quyết định/bài học mới.
- `docs/BUG_INVESTIGATION_2026-11-02.md` §5 — nhật ký sửa lỗi sau audit.
