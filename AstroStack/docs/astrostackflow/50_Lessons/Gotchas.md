---
tags: [bai-hoc, canh-bao]
aliases: [Gotchas, Bẫy]
cap-nhat: 2026-11-12
nguon: [AGENTS.md, docs/09_HANDOFF.md]
---

# Gotchas

> [!summary] Cách dùng note này
> Đây là danh sách những thứ **đã từng làm mất thời gian thật**. Đọc trước khi sửa code, không phải sau khi bug xảy ra.

## CFA & dữ liệu

- `detect_cfa_pattern` chỉ trả pattern khi có `BAYERPAT` (+ `XBAYROFF`/`YBAYROFF`). Không có metadata → `None` (mono). **Không đoán.**
- `convert_pattern_to_grbg`: RGGB `[2,0,3,1]`, BGGR `[1,3,0,2]`, GBRG `[0,2,1,3]`. Không revert.
- Ảnh Bayer phải có `H, W` chẵn; lẻ → `StackError`.
- Shift tìm trên green superpixel phải **×2** khi ghi vào `source_map`.

## Hiển thị

- Stretch RGB phải dùng **một** cặp limit từ luminance; per-channel → color cast.
- `save_jpg_preview` saturation boost phải chạy trên **uint8**, không phải float 0–1.
- Preview white point **p99.99**; export **p99.9** (có test ghim). Đừng đổi lẫn.
- Thiếu sRGB encoding → midtone tối trên màn hình.
- Dữ liệu Seestar 12-bit phải scale ×16 khi hiển thị.

## Layout

- CLI stack → `(3,H,W)`; GUI pipeline → `(H,W,3)`; postprocess chỉ nhận channels-first.
- Đừng dùng `shape[0] == 3` để đoán layout.
- Ghi FITS từ GUI phải `moveaxis` trước `PrimaryHDU`.

## Vận hành

- Không bao giờ gõ `python` — dùng `py -3.13`.
- `torch.onnx.export` in "✅" → cần `PYTHONUTF8=1`; `python -I` bỏ env var → cp1252 error.
- Build exe: `dist/AstroStack` phải rỗng trước khi rebuild.
- Job train/stack dài phải launch **console-detached**; đóng console → MKL `forrtl: error (200)`.
- Gaia TAP 500 với query rộng + mờ; retry + chunk hexagonal 7 ô; cache chọn field phủ dày nhất.
- Sau `--resume`, `status.jsonl` có step đi ngược → cắt tại resume boundary cuối.

## GPU

- GPU là optional; test skip nếu không có CUDA.
- `--device auto` fail → CPU (notice); `--device cuda` fail → raise.
- Pool cap mặc định 512 MiB từng gây OOM + fallback im lặng. Kiểm tra `dispatch.vram_free_mb`.
- Probe không qua `CudaBackend.__init__` → kết quả parity giả.
- Transfer host→device ở **dtype gốc** rồi `.astype()` trên device; `cp.asarray(host, dtype=…)` convert trong numpy (45,4 ms thay vì 10,3 ms). Chi tiết + số đo: [[Fused engine (frame-major)]].
- **Reduce/sort của CuPy build device code 2,2–3,4 s mỗi process** (`sort`, `sum`, `mean`, `std`, `argmax`). Không phải cache/allocator. Xem [[Bẫy CUB và reduce của CuPy]].

## Sửa code bằng script / patch

- **File trong repo là CRLF.** `apply_patch` gửi LF sẽ fail (`apply_patch_match_not_found` dù nội dung đúng). Đọc/ghi bằng `open(newline='')` và tự dựng `\r\n`.
- **Anchor phải duy nhất và đủ dài.** Chuỗi `        values = ...` (8 space) từng khớp *bên trong* dòng 12-space của một hàm khác → hỏng cú pháp `try:` ở chỗ không định sửa. Luôn `assert s.count(old) == 1` rồi in lại vùng vừa thay.
- **Vá bảng markdown cũng là vá code.** Một anchor ngắn từng cắt mất cột thứ hai của nhiều dòng Canon và nối đuôi chúng vào cuối bảng. Sau khi sửa bảng, kiểm tra bằng máy: mọi dòng `| F… |` phải có đúng 4 dấu `|`.

## Test

- `pythonpath = ["src"]` trong `pyproject.toml`; chạy pytest từ repo root.
- **Test có thể pass giả** nếu một bước trước đó đã xử lý input hộ bạn (cosmetic repair sửa outlier trước khi rejection thấy). Xem [[Kiểm thử và golden tests]] rule 6.
- Đừng chạy test/bench song song với stack lớn — tranh VRAM gây fail giả.

## Liên kết

- [[Runtime và môi trường]] · [[Hai layout ảnh]] · [[CFA debayer và pattern]] · [[gpu]]

> [!question]- Tự kiểm tra
> 1. Ba gotcha nào liên quan layout?
> 2. Vì sao job dài phải detached?
> 3. Điều gì khiến probe GPU cho parity giả?
