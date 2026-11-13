---
tags: [module, gui]
aliases: [gui, PySide6, main_window]
cap-nhat: 2026-11-11
nguon: [src/astrostack/gui/, src/astrostack/gui/main_window.py]
---

# gui

> [!summary] Vai trò
> Ứng dụng PySide6 bọc pipeline in-memory: xem FITS, chấm quality, chạy stack, hậu kỳ, xuất ảnh. `main_window.py` ~2.693 dòng.

## Panel

| Panel | Việc |
|---|---|
| `FilePanel` | danh sách FITS + cột quality score |
| `PreviewPanel` | hiển thị + stretch controls + histogram |
| `ProcessingPanel` | cấu hình + start/stop |
| `PostProcessPanel` | gradient / denoise / export preview |
| `OpticsQAPanel` | tilt / aberration / star shape |
| `HistogramPanel`, `LogPanel` | phụ trợ |

## Worker (QThread)

`QualityWorker`, `ProcessWorker`, `AIEnhanceWorker`, `OnnxDenoiseWorker`, `AutoConfigWorker`, `OpticsQAWorker`. Mọi việc nặng phải ra khỏi UI thread; panel chỉ nhận signal.

## Preview

`_load_fits_preview` → `render_display_asif` → `_array_to_qimage`. Có cache metadata per file (`_load_linear_meta`) vì đọc lại FITS mỗi render rất chậm.

## Bẫy

> [!danger] `QThread.terminate()` có thể hỏng CUDA context
> Audit D-P2 ghi nhận GUI dùng terminate khi thoát giữa chừng. Hậu quả: context CUDA rác, lần chạy sau lỗi khó hiểu. Ưu tiên cooperative cancel (flag + kiểm tra giữa tile).

- Nhiều nút từng **chết** (Debayer/Align/Color/Denoise/Deconv) — audit F1/F3. Trước khi tin một nút, kiểm tra nó có gọi worker thật.
- Preview dùng chung một luminance stretch cho RGB; đừng "sửa" thành per-channel.
- `ndarray` không có `__dict__` → `setattr` im lặng fail. Đừng gắn metadata tuỳ tiện lên ndarray.

## Test bảo vệ

`test_gui_status.py`, `test_preview.py`, `test_interaction_matrix.py`, `test_apply_post_colour.py`.

## Liên kết

- [[preview]] · [[Hai layout ảnh]] · [[Nợ kỹ thuật và rủi ro]] · [[Lệnh chạy thường dùng]]

> [!question]- Tự kiểm tra
> 1. Vì sao không được gọi `terminate()` trên worker đang chạy CUDA?
> 2. GUI dùng layout nào?
> 3. Vì sao preview cần cache metadata?
