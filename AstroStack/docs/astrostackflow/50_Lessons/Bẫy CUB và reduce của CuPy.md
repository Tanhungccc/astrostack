---
tags: [bai-hoc, hieu-nang, gpu]
aliases: [CUB trap, Bẫy CUB, Reduce của CuPy]
cap-nhat: 2026-11-12
nguon: [src/astrostack/gpu/select_kernels.py, reports/research_20261111/02_research_card_s3_fused_gpu.md §9-§10]
---

# Bẫy CUB và reduce của CuPy

> [!warning] Một dòng, 2–3,4 giây
> Trên máy này (CuPy 14.2 + CUDA 13.4 + RTX 5060), **lần đầu tiên một process chạm vào họ kernel reduce/sort của CuPy sẽ trả 2,2–3,4 s** để build device code. Phép toán thật chỉ ~1 ms. Nó không nằm trong cache đĩa, không phải allocator, không phải thiếu `CUPY_CACHE_DIR`.

## Số đo

| Op | Lần đầu / process | Sau đó |
|---|---:|---:|
| `(8, 2073600).sort(axis=-1)` | **3,415 s** | 0,030 s |
| `cp.sum(x)` | **2,205 s** | 0,000 s |
| `cp.mean(x)` | 2,26 s (kế thừa `sum`) | 0,002 s |
| `cp.std(x, axis=1)` | **2,590 s** | 0,026 s |
| `cp.argmax(x, axis=1)` | **2,470 s** | 0,034 s |

Kiểm chứng độc lập: chạy lại ở process mới **vẫn 3,39 s** (không phải cache thiếu); `malloc_async` không đổi (3,26 vs 3,34 s); đặt `CUPY_CACHE_DIR` từ ngoài process + `CUPY_CACHE_SAVE=1` cũng không cải thiện.

## Cách phát hiện

Đừng đoán. **Bọc từng hàm CuPy bằng timer rồi gọi đúng hàm production**:

```python
LOG = []
def wrap(obj, name):
    original = getattr(obj, name)
    def wrapper(*a, **k):
        t0 = time.perf_counter(); out = original(*a, **k)
        dt = time.perf_counter() - t0
        if dt > 0.03: LOG.append((name, dt))
        return out
    setattr(obj, name, wrapper)
for n in ("sum", "mean", "std", "argmax", "max", "abs"):
    wrap(cp, n)
```

Kết quả lộ ra theo kiểu **whack-a-mole**: sửa chỗ này thì CUB dời sang chỗ kế tiếp. Đã đi qua 5 vòng: `cp.mean(highpass)` → `cp.mean(flat,axis=1)` ×2 → `cp.std` → `cp.argmax(flat)` → `cp.argmax(win)` trên cửa sổ 17×17.

## Cách sửa

Gom vào **một RawModule** (`gpu/select_kernels.py`) — NVRTC compile 0,006 s, dùng lại mãi:

| Kernel | Thay cho | Ghi chú |
|---|---|---|
| `count_valid_k` | đếm phần tử hợp lệ | hỗ trợ 2 chế độ null |
| `radix_hist_k` | `ndarray.sort` để lấy median | radix **select** O(N), 4 pass byte |
| `sum_rows_k` | `cp.sum` / `cp.mean` | float64 accumulate |
| `sum_sq_rows_k` | `cp.std` | một pass cho sum + sum², **không temp toàn ảnh** |
| `argmax_rows_k` | `cp.argmax(axis=1)` | packed key + `atomicMax`, hoà → index nhỏ nhất |

Với cửa sổ nhỏ (17×17): kéo về host `cp.asnumpy(win).argmax()` — 1 KB, rẻ hơn reduce trên device.

## Cái bẫy phụ: temp toàn ảnh

Thay `cp.std` bằng "mean của `dev*dev`" nghe hợp lý, nhưng tạo **hai** temp toàn ảnh mỗi stage (133 MB × 2) và làm steady **chậm đi**: 2,50 → 2,81 s. Đúng cách là tính cả hai moment trong **một** pass. Bài học: sửa cold cost mà tăng steady là đổi một cái sai lấy một cái sai khác — luôn đo cả hai.

## Hệ quả với parity

Thay reduce **không** bit-identical: thứ tự cộng đổi (float64 thay cây float32 của CUB). Đo trên master 50 frame: max **0,0029 ADU**, nhưng scoreboard **hoà 5/5 gate**, FWHM ratio 1,000, ΔE 0,00 — dưới độ phân giải của chính bộ đo. Test ghim vì thế là test **số** (rtol 1e-6…1e-9), không phải test bit.

Riêng radix select thì **bit-identical** với bản sort (đã pin 13 case: gaussian, lẻ/chẵn, âm, magnitude nhỏ, ADU nguyên, ties, NaN/±Inf, hàng rỗng).

## Liên kết

- [[Fused engine (frame-major)]] · [[gpu]] · [[Coding doctrine]]
- [[Silent bugs và fallback]] · [[Kiểm thử và golden tests]]

> [!question]- Tự kiểm tra
> 1. Vì sao `CUPY_CACHE_SAVE=1` không cứu được chi phí này?
> 2. Vì sao thay `std` bằng hai temp lại làm steady chậm đi?
> 3. Chỗ nào trong repo dễ tái phát bẫy này nhất?
