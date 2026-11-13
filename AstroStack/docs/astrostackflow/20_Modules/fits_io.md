---
tags: [module, io]
aliases: [fits_io.py, FITS IO]
cap-nhat: 2026-11-11
nguon: [src/astrostack/fits_io.py, AGENTS.md]
---

# fits_io

> [!summary] Vai trò
> Cửa duy nhất mở FITS trong toàn repo. Giới hạn file descriptor, đọc tile, nhận diện CFA, kiểm tra input. Nếu một module tự `fits.open()` — đó là bug kiến trúc.

## Vì sao cần cửa duy nhất

Windows có giới hạn handle. Một run 825 frame × nhiều thread × nhiều tile có thể mở hàng nghìn handle → `Too many open files` hoặc crash khó hiểu. `OpenFitsLimiter` đặt budget toàn cục (`ASTROSTACK_MAX_OPEN`, mặc định **96**) và `open_fits()` là API duy nhất.

```python
with open_fits(path, memmap=True) as hdu:
    ...
```

`fits_stack._OPEN_FITS_LIMIT` **re-export chính object** của `fits_io` — không nhân đôi budget.

## API

| Hàm | Ghi chú |
|---|---|
| `discover_fits_files(dir)` | `*.fits/.fit/.fts`, sort theo tên |
| `read_tile(path, y0, y1, x0, x1)` | đọc dải hàng, không nạp cả ảnh |
| `inspect_inputs(paths, masters)` | primary HDU 2D, cùng `(H,W)` |
| `detect_cfa_pattern(header, override, shape)` | trả `None` cho mono |
| `integer_saturation_limit(path)` | ngưỡng bão hoà 8/16-bit |
| `open_fits(path, *, memmap=True, limit=True)` | context manager |

## Quy tắc detect_cfa_pattern

Chỉ phân loại là Bayer khi header có **`BAYERPAT`** (và áp offset nếu có `XBAYROFF`/`YBAYROFF`). Không có metadata → **`None`** (mono). Không được đoán từ histogram hay hình dạng.

> [!danger] Bẫy mono
> Một frame mono bị đoán thành RGGB sẽ bị debayer → mất nửa resolution và sai màu vĩnh viễn. "Không chắc thì trả None" là quy tắc an toàn.

## Saturation

`integer_saturation_limit` đọc `BITPIX`/`BZERO` để biết ảnh 16-bit thực hay 12-bit scaled. Dùng cho `--reject-saturated` và mask saturation trong combiner.

## Bẫy memmap

- FITS `uint16` + `BZERO` có thể crash khi `memmap=True` trên một số file. `postprocess` cố ý đọc `memmap=False` (audit F-P1).
- Mở memmap giữ handle lâu; luôn dùng context manager.
- Đừng giữ `HDUList` qua vòng lặp tile — mở/đóng theo nhu cầu.

## Test bảo vệ

`test_fits_open_guard.py`, `test_fits_layout_cfa.py`, `test_fits_stack.py`.

## Liên kết

- [[Mô hình tile out-of-core]] · [[cfa]] · [[postprocess và background]] · [[Gotchas]]

> [!question]- Tự kiểm tra
> 1. Budget FD mặc định là bao nhiêu và đổi bằng biến môi trường nào?
> 2. Khi nào `detect_cfa_pattern` trả `None`?
> 3. Vì sao postprocess không dùng memmap?
