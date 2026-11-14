# Research card — S3 fused pass (một pass đọc, frame-major)

> Ngày: 2026-11-11 · Trạng thái: **DESIGN — chưa implement**
> Mục tiêu: 50 frame 4K **< 9,7 s** (Siril cùng script), output parity với CPU.

## 1. Số đo hiện tại (đã trừ các fix guard/dither)

| Thành phần | Thời gian | Ghi chú |
|---|---:|---|
| GPU registration (guard off) | **11,1–11,4 s** | 50 frame, `PHASE` khớp CPU max 0,0 |
| GPU combine (sigma-clip) | **11,9 s** | tile loop |
| Wall tổng | **37,8 s** | gồm import 2 s + đọc lặp + WCS + setup |
| Siril | **9,7 s** | `link → register -2pass → seqapplyreg → stack` |

Nút thắt không còn là một kernel: **đọc lặp + prep lặp + tile loop + overhead**.

## 2. Kiến trúc S3

### Nguyên tắc

- **Một lần đọc mỗi frame** (frame-major), không đọc lại cho stack.
- **Online registration**: frame đầu là reference; mỗi frame tiếp theo prep **một lần** ra (RGB + luminance), ước lượng shift so reference, rồi warp + combine ngay.
- **Full-frame accumulator** trên device (không tile): mean/sigma-clip cần sum/sumsq/count; 4K×3 float64 ≈ 400–600 MB VRAM, vừa 8 GB.
- **Double buffer**: đọc frame i+1 (host/IO thread) trong khi GPU xử lý frame i.
- Bỏ `prefer_star_shift` (guard) trên đường này; phase parity CPU đã đạt.

### Luồng

```
ref_raw  = read(frame0)
ref_rgb, ref_lum = fused_prep(ref_raw)          # 1 lần cosmetic/calibrate/debayer
for i in 1..N-1:
    raw = read(frame i)                          # 1 lần
    rgb, lum = fused_prep(raw)                   # 1 lần
    (dx, dy) = phase(ref_lum, lum)               # GPU, không guard
    warped = warp(rgb, dx, dy, dither(i))        # Keys kernel
    combine_accumulate(warped, frame_weight)     # sum/sumsq/count
output = finalize(accumulators)
```

### Thay đổi cần có

1. **`fused_grbg_prep_batch` trả thêm luminance** (hoặc hàm mới `prep_rgb_lum`) để không cosmetic hai lần. Luminance phải **đúng bằng** `grbg_green_superpixels` sau cùng calibrate/cosmetic/pattern-convert.
2. **Full-frame warp + combine kernel/driver** thay tile loop: một lần warp mỗi frame, cộng vào accumulator full-frame.
3. **Online registration driver**: phase từng frame với reference luminance; không batch toàn bộ (hoặc batch nhỏ song song).
4. **Double buffer IO** (ThreadPool 1–2 worker đọc frame kế).
5. **Bỏ WCS bootstrap** khỏi đường đo tốc độ (hoặc chỉ chạy sau stack, off critical path).
6. **Đầu ra**: vẫn channels-first `(3,H,W)` float32, cùng header/provenance.

## 3. Gate

### Correctness (bắt buộc trước khi đo tốc độ)

- 1 frame identity, dither ON: CPU vs S3 **mean ≤0,01 ADU**, max ≤0,1.
- 50 frame: mean ≤0,2 ADU; % pixel >1 ADU báo cáo; shift parity CPU ≤1e-3 px.
- Full suite xanh; không silent fallback.
- So với path hiện tại (37,8 s) phải **cùng output**.

### Performance

- Cùng 50 frame `bench_siril/in`, cùng combine sigma-clip 3/3, cùng tile/không tile.
- Gate cứng: **<9,7 s** wall; nếu không đạt, ghi rõ thành phần nào còn.
- Benchmark 3 lần median; cold/warm ghi riêng.

## 4. File map dự kiến

| File | Việc |
|---|---|
| `gpu/registration_gpu.py` | `prep_rgb_lum` (fused prep), online phase helper |
| `gpu/warp_kernels.py` | full-frame warp đã có; thêm biến thể cộng accumulator? |
| `backends.py` | `fused_grbg_prep_batch` trả tuple hoặc hàm mới |
| `fits_stack.py` | driver `stack_fused_gpu` (mới), flag `--fused-gpu` |
| `cli.py` | flag + validate (chỉ register_grbg, translation, không cfa_split/sentinel) |
| tests | `test_fused_pass_parity.py` (1 frame/50 frame, CPU ref) |

## 5. Rủi ro

- VRAM full-frame accumulator + RGB + raw: ~1,5–2 GB; 8 GB đủ nhưng phải đo.
- Sigma-clip full-frame cần sum/sumsq/count; rejection lần 2 cần buffer; có thể chỉ hỗ trợ mean/sigma-clip streaming trước.
- Online phase per frame (không batch) có thể chậm hơn batch; cần batch nhỏ 4–8 frame hoặc chồng IO.
- WCS/plate solve hiện nằm trước stack: phải chuyển off critical path.
- Không được đổi output so path cũ; nếu đổi, phải gate lại scoreboard.

## 6. Thứ tự implement

1. **P1** `prep_rgb_lum` + parity 1 frame (không registration).
2. **P2** online registration trên luminance, so shift CPU 50 frame ≤1e-3.
3. **P3** full-frame warp + mean accumulator; parity 50 frame.
4. **P4** sigma-clip accumulator + double buffer IO.
5. **P5** benchmark; chỉ công bố khi <9,7 s và parity.

## 7. Kết luận

S3 không thể xong bằng một patch: cần thay đường điều phối (frame-major, full-frame) và ít nhất một kernel prep hợp nhất. Card này là hợp đồng; code sẽ đi theo P1→P5, mỗi bước có parity gate trước khi sang bước sau.

## 8. P5 — stream overlap (đã làm, 2026-11-11)

### Số đo lại trước khi sửa (falsify giả định của P5)

P4 được ghi là "phase ~5,9 s + read+prep ~5 s chạy tuần tự". Đo tách stage trên
50 frame `bench_siril/in` (batch=4, `--device auto`, mean) cho thấy giả định đó sai:

| pass | read | prep | phase | warp+acc | wall |
|---|---:|---:|---:|---:|---:|
| pass1 (kernel nguội) | 1,70 | 6,57 | 5,72 | 0,32 | **14,32 s** |
| pass2 (steady) | 2,03 | 2,94 | 1,02 | 0,31 | **6,31 s** |

⇒ 16,8 s của P4 = **6,3 s việc thật + ~8,3 s chi phí một lần/process**, không phải IO.
Đo first-call từng thành phần (process mới, lặp 3 lần, ổn định):

| thành phần | lần đầu | steady | chênh |
|---|---:|---:|---:|
| `prep_rgb_lum` | 4,57 s | 0,20 s | **4,37 s** |
| `prepare_phase_reference` | 2,57 s | 0,002 s | **2,57 s** |
| `phase_translation_batch` | 1,81 s | 0,061 s | **1,75 s** |
| `warp_device_batch` | 0,005 s | 0,001 s | ~0 |

Trong `prep`, phần nguội nằm ở `_cosmetic_class_mads` (chuỗi ~25 elementwise op),
không phải kernel fused: `get_cosmetic_module` chỉ 0,13 s. Async allocator
(`malloc_async`) không đổi gì (3,26 vs 3,34 s) ⇒ không phải cudaMalloc.
Set `CUPY_CACHE_DIR` từ ngoài process + `CUPY_CACHE_SAVE=1` cũng **không** cải thiện
(4,57 s cả hai lần) ⇒ các kernel này không tái dùng cache đĩa (nghi driver JIT,
xem `_astrostack_probe` / `cuda_fp8.h` đã ghi trong code).

### Thay đổi

1. `gpu/registration_gpu.py::phase_translation_batch_device(moving_gpu, *, prepared_reference)`
   — twin device của `phase_translation_batch`, bỏ D2H + `np.stack` + H2D
   (4 frame 4K = 133 MB mỗi chiều, mỗi batch). Cùng số học, cùng
   `prepare_phase_reference`.
2. `stacking/fused_gpu.py::_prefetched_batches(paths, span)` — một reader thread
   (`thread_name_prefix="as-read"`) giữ **đúng một batch phía trước**, nên FITS read
   của batch k+1 chạy trong lúc GPU prep/phase/warp batch k. Trần RAM = 1 batch
   (~133 MB ở 4×4K float32), không tăng theo số frame.
3. Vòng lặp dùng generator đó; `del raw` ngay sau `prep` để trả bộ nhớ cho reader.

### Kết quả đo (cùng máy, cùng 50 frame)

| | trước P5 | sau P5 |
|---|---:|---:|
| steady (run 2 trong process) | 6,58 s | **4,05 s** |
| cold (run 1) | 20,99 s | **13,98 s** |
| Siril 50 frame | 9,7 s | 9,7 s |

- Steady **2,4× nhanh hơn Siril** (4,05 vs 9,7).
- Parity: output P5 **bit-identical** với trước P5 — `max abs diff 0.0`, `n_diff 0`
  trên (3, 3840, 2160).
- batch=8 tệ hơn (4,38 s) ⇒ giữ batch=4.

### Trần còn lại (đo, không suy đoán)

Cold run 14 s ≈ 4 s việc thật + 10 s một-lần/process:
`prep` 4,4 s + `prepare_phase_reference` 2,6 s + phase 1,8 s + first-launch ~2,2 s.
**P5 không thể với tới ~11 s** vì phần lớn thời gian cold không nằm trên đường IO.
Đòn bẩy thật cho cold run là P6: fuse `_cosmetic_class_mads` vào `_COSMETIC_CUDA`
(oracle đã có: `tests/test_cosmetic_kernel_parity.py`), và thay `cupyx` gaussian
high-pass bằng kernel separable đã compile.

### Test

`tests/test_fused_p5_overlap.py`: 3 passed — thứ tự batch/không mất frame,
reader inject được, và `phase_translation_batch_device` == host (≤1e-6).

## 9. P6 — bỏ CUB: radix select thay sort (đã làm, 2026-11-12)

### Truy nguyên

Sau P5, cold run còn 13,94 s. Đo first-call từng phần thì `prep_rgb_lum` chiếm
4,57 s, và **toàn bộ 3,4 s nằm ở một dòng `ndarray.sort`**. Kiểm chứng độc lập
bằng process sạch, chỉ gọi `sort`:

| op | lần đầu | lần sau |
|---|---:|---:|
| `(8, 2073600).sort(axis=-1)` | **3,415 s** | 0,030 s |
| lặp lại ở process mới | **3,392 s** | 0,030 s |

⇒ không phải cache thiếu, không phải allocator (thử `malloc_async`: 3,26 vs
3,34 s), không phải thiếu `CUPY_CACHE_DIR`/`CUPY_CACHE_SAVE` (đặt từ ngoài
process vẫn 4,57 s). Đây là **CUB build device code lúc chạy, mỗi process một
lần**. Median chỉ cần hai order statistic, nên sort là O(N log N) cho một phép
chọn O(N) — và trả giá bằng 3,4 s.

Cùng bệnh, lộ ra ở chỗ thứ hai: `cp.nanmedian` trong `_prepare_phase_images` và
`prepare_phase_reference` (reduce có sort bên trong). Sau khi sửa cosmetic,
`prepare_phase_reference` **tăng** từ 2,57 lên 5,45 s vì nó là nơi đầu tiên
chạm CUB.

### Thuật toán

`src/astrostack/gpu/select_kernels.py` — RawModule 2 kernel, NVRTC compile
0,006 s lần đầu (so với 3,4 s):

1. `count_valid_k` — đếm phần tử hợp lệ mỗi hàng.
2. `radix_hist_k` — histogram 256 bin theo từng byte của key, lọc theo prefix
   đã chọn; 4 pass (bit 31–24, 23–16, 15–8, 7–0). Scan 256 bin làm trên host
   (8 hàng × 256 int = 2 KB, không đáng kể).

Key float→uint đơn điệu: `u = as_uint(f)`; nếu bit dấu bật → `~u`, ngược lại
`u | 0x80000000`. Đảo ngược để lấy lại float.

**Hai chế độ null, vì hai caller khác nhau và khác biệt là quan sát được:**

| `nan_only` | dùng ở | semantics |
|---|---|---|
| `False` | cosmetic (`_cosmetic_class_mads`) | NaN **và ±Inf** → key max, khớp `where(isfinite, x, +inf)` |
| `True` | phase prep | chỉ NaN → key max; ±Inf giữ nguyên vị trí cực trị, khớp `cp.nanmedian` |

Hợp đồng giữ nguyên: `k_lo = max((count-1)//2, 0)`, `k_hi = count//2`,
`0.5*(lo+hi)` trong float32, NaN khi hàng không có giá trị hợp lệ.

### Kết quả

| | P5 | P6 |
|---|---:|---:|
| cold (run 1) | 13,94 s | **8,42 s** |
| steady (run 2) | 4,01 s | **2,50 s** |
| Siril 50 frame | 9,7 s | 9,7 s |
| `prep_rgb_lum` lần đầu | 4,57 s | **1,33 s** |
| `prepare_phase_reference` lần đầu | 2,57 s | **2,44 s** |
| select 8×2073600 | — | **0,006 s** (sort: 3,4 s) |

Đo lặp (5 process độc lập, cùng 50 frame, batch=4):

| mẫu | cold (run 1) | steady (run 2) |
|---|---:|---:|
| 1 | 8,42 s | 2,50 s |
| 2 | 8,82 s | 2,49 s |
| 3 | 8,86 s | 2,49 s |
| 4 | 8,54 s | 2,44 s |
| 5 (ngay sau full suite) | 11,49 s | 2,84 s |

- **Steady 2,44–2,55 s** = **3,8–4,0× nhanh hơn Siril** (9,7 s). Đây là con số
  vững, độ tán nhỏ.
- **Cold 8,4–8,9 s** (mẫu 5 lên 11,5 s khi chạy ngay sau một full suite đầy I/O).
  So với Siril 9,7 s thì cold **xấp xỉ hoà, không phải thắng chắc**: số 9,7 s của
  Siril được đo ở điều kiện cache không ghi lại, nên chưa có A/B cùng protocol.
  **Không tuyên bố "nhanh hơn Siril" cho cold run.**
- Parity: fused output **bit-identical** với pre-P6 — `max abs diff 0.0`,
  `n_diff 0` trên (3, 3840, 2160). Không một pixel đổi.

### Còn lại (đo)

Cold 8,42 s ≈ 2,5 s việc thật + 5,9 s một lần: `prepare_phase_reference` 2,44 s
(cuFFT plan) + phase batch 1,78 s + prep 1,33 s (elementwise compile) +
first-launch. Muốn xuống nữa phải cắt cuFFT plan hoặc gộp chuỗi elementwise
thành RawModule — chưa làm, và **không cần cho gate hiện tại**.

### Test

`tests/test_select_parity.py` — 13 passed: 7 dạng dữ liệu (gaussian, lẻ, chẵn,
âm, magnitude nhỏ, ADU nguyên, ties) + NaN/±Inf/hàng rỗng/hàng hằng, cả hai
chế độ null, và lỗi khi đầu vào không 2-D. Bản sort được giữ trong production
(`_gpu_nanmedian_lastaxis_sorted`) **chỉ làm oracle**, không caller nào dùng.

## 10. P7 — quét tiếp: mọi reduce toàn ảnh đều CUB (2026-11-12)

### Cách quét

Thay vì đoán, bọc từng hàm CuPy (`sum`, `mean`, `std`, `argmax`, `rfft2`,
`irfft2`, `gaussian_filter`) bằng timer rồi gọi đúng hàm production. Kết quả
lộ ra từng chỗ một, theo kiểu "sửa chỗ này thì CUB dời sang chỗ kế tiếp":

| lần trace | call đắt nhất còn lại | chi phí |
|---|---|---:|
| sau P6 | `cp.mean(highpass)` | 2,26 s |
| sửa xong | `cp.mean(flat, axis=1)` trong correlate (2 chỗ) | 2,21 s |
| sửa xong | `cp.std(flat, axis=1)` | 2,59 s |
| sửa xong | `cp.argmax(flat, axis=1)` | 2,47 s |
| sửa xong | `cp.argmax(win)` trên cửa sổ 17×17 trong vòng lặp per-frame | 2,39 s |
| sửa xong | **không còn** | — |

Bài học: trên máy này **bất kỳ reduce/full-array nào của CuPy cũng kéo theo
2,2–2,6 s build device code một lần/process**, và bản thân phép toán chỉ ~1 ms.
Chi phí không nằm ở thuật toán mà ở chỗ "lần đầu chạm một họ kernel".

### Đã sửa

`gpu/select_kernels.py` thêm ba kernel, cùng RawModule (compile 0,006 s):

| kernel | thay cho | ghi chú |
|---|---|---|
| `sum_rows_k` | `cp.sum` / `cp.mean` | float64 accumulate |
| `sum_sq_rows_k` | `cp.std` | một pass cho cả sum và sum², **không** temp toàn ảnh |
| `argmax_rows_k` | `cp.argmax(axis=1)` | key packed `(ordered_float, 0xFFFFFFFF-index)` + `atomicMax` ⇒ hoà thì lấy index nhỏ nhất, đúng numpy |

Cửa sổ 17×17 trong vòng lặp per-frame chuyển sang `cp.asnumpy(win).argmax()`
(1 KB) thay vì reduce trên device.

### Kết quả

| | P6 | P7 |
|---|---:|---:|
| cold (4 mẫu) | 8,42–8,86 s | **6,41–6,65 s** |
| steady (4 mẫu) | 2,44–2,55 s | 2,60–2,63 s |
| phase batch cold | 4,18 s | **1,87 s** |
| `prepare_phase_reference` cold | 2,44 s | **0,18 s** |

Stage split với frame preload (bỏ hẳn đọc đĩa): wall **2,02 → 2,09 s**
(stack 0,29→0,38 | prep 0,93→0,95 | phase 0,48→0,45 | warp 0,32→0,31).
⇒ steady **không đổi trong nhiễu**; con số 2,60 của full run là nhiễu đọc/máy,
không phải regression của P7.

### Parity — khác P6, phải nói rõ

P7 **không còn bit-identical**. Hai phép reduce đổi thứ tự cộng (float64 thay
vì cây float32 của CUB) và std đổi từ hai-pass sang một-pass. Đo trên master
50 frame:

- `max abs diff` = **0,0029 ADU**, 1,43 M / 24,9 M pixel khác (5,7 %), không
  pixel nào khác quá 1 ULP của giá trị ~100 ADU.
- Scoreboard P6-master vs P7-master: **hoà cả 5 gate** — FWHM ratio
  **1,000** [1,000–1,000], ΔE2000 **0,00**, flux/peak/bytes tie.

Kết luận: thay đổi nằm dưới độ phân giải của chính bộ đo. Nhưng nó **không
phải** bit-identical, nên test ghim là test số (rtol 1e-6…1e-9), không phải
test bit — `tests/test_select_reductions.py`.

### Còn lại sau P7

Cold 6,4–6,7 s ≈ 2,1 s việc thật + 4,3 s một lần. Phần một lần còn:
cuFFT plan (~0,45 s), compile elementwise của `prep` (~1,2 s), first-launch
(~2,2 s), và phần còn lại của phase (1,87 s). Muốn xuống nữa thì phải gộp
chuỗi elementwise của `prep` thành RawModule — chưa làm.

## 11. P8 — hai fusion đảm bảo bit-identical (2026-11-12)

### 11.1 Bỏ `.copy()` thừa trong fused prep

`_prep_rgb_lum_fused` làm `cp.asarray(frames, float32).copy()`: `asarray` từ host
đã tạo buffer riêng, nên `.copy()` là **một lần ghi 133 MB nữa mỗi batch**.
Giữ lại một guard `if values is frames` cho trường hợp input là device (aliasing).

### 11.2 Transfer theo dtype gốc, cast trên device

Reader trả frame **uint16 như trong file** thay vì cast float32 trên host
(0,42 s cho 50 frame + `np.stack` gấp đôi băng thông).

Bẫy đã đo và loại: `cp.asarray(host_uint16, dtype=cupy.float32)` **convert trong
numpy** rồi mới transfer — 45,4 ms cho 4×4K, tệ hơn cả đường cũ (21,1 + cast).
Đường đúng là transfer ở 2 byte rồi widen trên device:

| cách | 4 × 4K |
|---|---:|
| `asarray(f32 numpy)` | 21,1 ms |
| `asarray(u16 numpy)` | 9,6 ms |
| `asarray(u16 numpy, dtype=f32)` | **45,4 ms** ← bẫy |
| `asarray(u16)` + `.astype(f32)` on device | **10,3 ms** |

### Kết quả (3 mẫu liên tiếp)

| | P7 | P8 |
|---|---:|---:|
| cold | 6,41–6,65 s | **5,24–5,99 s** |
| steady | 2,60–2,63 s | **1,80–1,90 s** |
| Siril 50 frame | 9,7 s | 9,7 s |

- Steady **1,80–1,90 s = 5,1–5,4× Siril**.
- Cold 5,24–5,99 s (vẫn chịu ảnh hưởng cache đĩa; so Siril 9,7 s chưa có A/B
  cùng protocol nên chỉ ghi nhận, không tuyên bố).
- **Parity: bit-identical** — `max abs diff 0.0`, `n_diff 0` so với master P7.

### Còn lại

Steady 1,85 s ≈ read/stack 0,3 + prep 0,95 + phase 0,45 + warp 0,31.
Chỗ đáng làm tiếp, theo thứ tự đo được: warp Keys (6,4 ms/frame, nền bandwidth
0,7 ms), chuỗi debayer trong prep (26 ms/batch), rồi mới tới phase.

## 12. P9 — masters + kappa-sigma + bỏ trần 120 frame (2026-11-12)

Bước 1 của việc đưa fused lên ngang năng lực đường production.

### Đã thêm

- **Masters**: `bias_path`/`dark_path`/`flat_path`/`dark_bias_subtracted` được
  truyền thẳng vào `prep_rgb_lum`; `flat_mean` tính theo đúng hợp đồng
  `fits_stack` (`backend.flat_statistics`, bias-corrected, chỉ pixel hữu hạn > 0),
  ghi vào header `FLATMEN`. Master sai shape → raise.
- **`combine="sigma"`** — kappa-sigma hai pass:
  1. pass 1 vừa đăng ký vừa cộng `sum`, `sum²`, `count` → `mean`, `σ`;
  2. pass 2 replay affine đã cache (không chạy lại phase), chỉ cộng mẫu thoả
     `-σ_low·σ ≤ x-mean ≤ σ_high·σ`.
  Ngưỡng tách riêng hai phía; pixel có < 3 mẫu dùng được thì không clip.
  Header: `STACKMTH=SIGMA`, `KAPPALO`, `KAPPAHI`, `NREJPIX`.
- **Bỏ `_MAX_FRAMES`**: accumulator là O(1) theo số frame, trần 120 chỉ là di
  sản của prototype. Có test khẳng định `_MAX_FRAMES` không tồn tại nữa.
- `accept_mask()` tách thành hàm thuần (xp-agnostic) để pin bằng numpy reference.

### Chi phí (50 frame 4K)

| combine | lần đầu | lần sau |
|---|---:|---:|
| mean (P8) | 5,2–6,0 s | **1,80–1,90 s** |
| sigma (2 pass) | 8,07 s | **4,15 s** |

Sigma đắt ~2,2× mean vì phải prep + warp hai lần. Đó là giá thật của việc clip
trên toàn stack với bộ nhớ O(1); không có đường rẻ hơn mà vẫn đúng.

### Rejection có tác dụng đúng chỗ (50 frame sạch)

| so sánh | median | p99 | max |
|---|---:|---:|---:|
| fused-sigma vs fused-mean | **0,000** | 5,20 | 679,6 |
| fused-mean vs tiled | 2,882 | 6,39 | 1085,1 |
| fused-sigma vs tiled | 3,130 | 9,61 | 1085,1 |

⇒ Trên dữ liệu sạch, clip **không đổi median** (0,000 ADU) và chỉ chạm ~1 % pixel
(p99 = 5,2). Nó là dao mổ, không phải bộ lọc toàn ảnh.

### Phát hiện mới: fused thiếu normalize frame

Khoảng cách ~2,9 ADU median với đường tiled **không đến từ clip**: nó đã có mặt
ở cặp fused-mean vs tiled. Nguyên nhân: lệnh tiled chạy
`--normalize addscale`, còn fused **không có bước normalize nào**. Đây là lỗ
hổng năng lực thứ tư (sau masters, rejection, trần frame) và phải đóng trước khi
fused được coi là tương đương đường production.

### Ghi chú về estimator

Fused dùng kappa-sigma trên mean/σ; đường tiled dùng **winsorized sigma**
(median + 1,5σ winsorize, σ' = 1,134·σ, lặp tới 0,05 %). Hai estimator khác nhau
về bản chất, không phải hai cách viết của một thứ. Hệ quả đo được: p99 6,39 →
9,61. Muốn bit-parity với tiled thì phải làm tile-based (chậm) hoặc cài
winsorized streaming (không khả thi vì cần median từng pixel).

## 13. Bước 2+3 — normalize trong fused, wire CLI, đo lại gap (2026-11-12)

### Đã thêm

- `stack_fused_gpu(normalize=...)`: 4 mode `add`/`mul`/`addscale`/`mulscale`,
  tái dùng `_estimate_frame_normalization` (cùng bộ hệ số với tiled, ref =
  frame 0) và áp cùng công thức `(x−loc_i)·(scl_0/scl_i)+loc_0` **sau warp**
  trong cả hai pass — đúng vị trí tiled áp. Ref degenerate → `StackError`
  (không bao giờ stack thiếu normalize ngầm). Header card `NORM`.
- CLI `--fused-engine` (khuôn drizzle v2): loud-refuse mọi flag chưa hỗ trợ
  (drizzle/resume/sentinel/filter/weights/combine lạ/model ≠ translation/
  reject-saturated/post-stack steps/`--device cpu`). `--sigma-high` resolve
  3,0 như `stack_fits`. `--combine sigma-clip` → `combine="sigma"`.
- Test `tests/test_fused_normalize.py` (6 test): formula pure khớp tay từng
  mode; ref NaN → raise + không ghi file; e2e offset +30 ADU và gain ×2 bị
  gỡ đúng (master về 100); `NORM` header pinned.
- Full suite sau thay đổi: 1414 passed / 1 failed (Gaia TAP 500→429, mạng) /
  12 skipped (7 = guard "GPU busy" môi trường; `test_fused_warp_parity`
  standalone 9/9).

### Đo lại gap — 50 frame NGC 7293 `bench_siril/in`, normalize addscale

Tiled chạy `--no-auto-exclude` để cả hai đường stack đủ 50 frame (fused chưa
có E25 gate). So sánh trên vùng finite chung:

| so sánh | median \|Δ\| | p99 \|Δ\| | max \|Δ\| |
|---|---:|---:|---:|
| **fused-mean(+norm) vs tiled-mean(+norm)** | **0,000** | **0,000** | 21,3 |
| fused-sigma vs tiled sigma-clip 3/3 | 0,000 | 2,95 | 487,7 |
| fused-sigma vs fused-mean (dao mổ) | 0,000 | 4,59 | 623,4 |
| tiled-sclip vs tiled-mean (sanity) | 0,000 | 6,52 | 759,0 |

⇒ **Gap 2,882 ADU (§12) đã đóng**: hai đường mean giờ **≡ nhau về số**
(median/p99 = 0,000; chênh chỉ còn max 21,3 ADU ở rìa — cùng warp kernel,
cùng hệ số normalize). Residual sigma (p99 2,95) là đúng khác biệt estimator
đã ghi ở §12, không phải lỗi cài đặt.

Wall-time một lệnh CLI (process lạnh, gồm interpreter + JIT CUB):
tiled-mean 21,0 s · tiled-sclip 42,3 s · fused-mean 8,5 s · fused-sigma
10,2 s. Con số warm in-process giữ nguyên §12 (1,80–1,90 / 4,15 s).

### Phát hiện phụ

`--combine winsorized-sigma` tiled trên 50×4K **chưa xong sau 900 s**
(2 tile lớn; buffer 50 frame × tile ≈ 5 GB RAM churn). Golden default hiện
không chạy nổi thực tế ở quy mô này, trong khi fused-sigma làm xong cùng
việc trong 10,2 s wall. Cần điều tra riêng (không thuộc card này).

### Trạng thái năng lực fused (sau bước 2+3)

Đã có: masters (bias/dark/flat + `FLATMEN`), kappa-sigma 2 pass, không trần
frame, normalize IKSS, CLI `--fused-engine`, parity mean ≡ tiled.
Còn thiếu: WCS output, resume/checkpoint, filter, quality weights,
multi-pattern ngoài Bayer, E25 ramp gate, winsorized estimator.

## 14. W1 — `--combine winsorized-sigma` tiled >900 s trên 50×4K (2026-11-12)

Phát hiện phụ của §13; đường production hiện tại (golden default) không chạy
nổi thực tế ở quy mô này. Đo trước, không đoán.

### Root cause (profiled, cProfile tại tile 480×640 × 50 frame)

1. **`_point_source_high_guard` = 64 % thời gian**: `np.nanpercentile(axis=0)`
   đi qua `apply_along_axis` — **921.600 lần gọi Python `_quantile`**
   (50,8 s cho tile 0,92 M px). Đo trực tiếp nanmedian ở 4K half-tile
   (50×2160×1920×3): **357 s/call**.
2. **`estimate_sigma`**: vòng hội tụ ~100 vòng × `np.nanstd` full-tile +
   `np.clip` full-buffer (57 s / 0,92 M px).

Chiếu lên 50×4K (2 half-tile): ≥19 phút — khớp quan sát ">900 s chưa xong".

### Sửa (fits_stack.py, CPU path — CPU trước, chưa đụng GPU)

- `_sorted_finite_columns` + `_median_from_order` + `_quantile_from_order`:
  sort một lần per call (last-axis contiguous, NaN → +inf), chọn bậc theo
  count. **Bit-exact với numpy cả hai code path**: không NaN → float32 lerp
  (fast path của `np.percentile`), có NaN → float64 lerp + nhánh `t>=0.5`
  của `_lerp`. nanmedian 357 s → 10,5 s (34×); guard ~690 s → ~10 s.
- Active-set sigma loop: pixel đã hội tụ không thể clip lại (bounds đóng
  băng) **trừ đúng một lần** ở vòng kế tiếp — cơ chế `carry` nợ đúng một
  vòng; scratch pixel-major `(P, N)` contiguous. **Mask bit-identical**;
  master lệch tối đa vài float32 ULP (0,0005 ADU @ 1200 ADU ≈ 4e-7) do
  pairwise-blocking của numpy trên subset — ghim bằng
  `tests/test_winsorized_guard_parity.py` (reference full-array embedded,
  atol 1e-3 ADU + parity anchor bit-exact cho median/quantile).
- Hợp đồng header giữ nguyên: `WITMAX=1000`, `SIGLOW/SIGHIGH`.

### Kết quả đo

| phép đo | cũ | mới |
|---|---:|---:|
| probe 480×640, N=16 | 48,9 s | **6,2 s** (7,9×) |
| probe 480×640, N=50 | 41,8–68,8 s | **15,8 s** (2,6–4,4×) |
| 50×4K CLI thật (bench_siril/in, registrovat+stack) | không bao giờ xong (>900 s cắt; chiếu ≥19 phút) | **7m26s xong** |
| nanmedian 4K half-tile | 357 s | 10,5 s (34×) |

Sanity trên dữ liệu thật: wsc median 1201,399 vs sigma-clip 1200,771
(đúng khác biệt estimator: winsorize giữ mass thay vì delete); p99 |Δ| 6,65.

Full suite: 1409 passed / 0 failed / 23 skipped — skip tăng do guard
"GPU busy" nhận nhầm `steam.exe` là compute process (môi trường).

### Còn lại (không chặn)

Share sort giữa guard và estimate#1 (tiết kiệm ~10 s/tile); fast-path
`np.partition` khi không có NaN; hai-moment std thay nanstd subset (đổi
thêm bit — chỉ làm khi có gate đo được).

## 15. N3 — fused resume/checkpoint (2026-11-12)

### Thiết kế

- **Single sidecar** `.astrostack-<token>.work.dat` (cùng namespace sidecar
  tiled): `[total f64][count f32][sq f64]?[clip_total f64]?[clip_count f32]?
  [affines f32 N×8][meta 8×i64]` — **meta ghi cuối, một flush + fsync**:
  crash giữa chừng hoặc để lại checkpoint đầy đủ, hoặc để lại file bị refuse
  loud — không bao giờ half-trust (loại bỏ cửa sổ hai-file của cặp
  work.dat+JSON). Section size deterministic theo (shape, combine, N) →
  validate như tiled checkpoint.
- **Config hash**: fingerprint (path, size, mtime_ns) của mọi frame + masters
  + combine/sigma/normalize/dither/warm/batch/pattern → lệch bất kỳ →
  `StackError` "differ from this run; use --overwrite".
- **Save policy**: time-throttled ≥5 s + force ở ranh giới stage
  (stats→clip). Crash mất tối đa ~5 s tiến độ; mỗi save ~300 MB (mean, 4K)
  → overhead ~5-8 %.
- **Resume**: accumulators khôi phục bit-exact (f64/f32), affine rows chia
  lại theo span, batch cursor; `prepared_reference` dựng lại từ frame 0
  (prep deterministic); stage `clip` resume giữa pass 2; HISTORY card ghi
  nhận resume. Publish xong xoá sidecar.
- CLI: `--resume` hoạt động với `--fused-engine`; refuse khi output đã tồn
  tại (`--overwrite` để bỏ checkpoint); refuse khi chưa có checkpoint.

### Bằng chứng

- `tests/test_fused_resume.py` (6 test): resume ≡ uninterrupted **bit-equal**
  cho cả mean và sigma (gồm `NREJPIX`); frame bị sửa giữa chừng → loud;
  không có checkpoint → loud; đổi setting → loud; output tồn tại → loud.
- Full suite: **1415 passed / 0 failed / 23 skipped** (539 s; 0 skip
  GPU-busy — mọi GPU test chạy thật).
- CLI 50×4K smoke: hai run độc lập **bit-equal**; refusal paths loud.

### Ghi chú

- Determinism của GPU prep/phase/warp là giả định đang được parity hiện có
  đỡ; nếu sau này thêm kernel non-deterministic (float atomics) phải revisit
  hợp đồng resume bit-exact này.

## 16. N2 — scoreboard M45 với fused (2026-11-12)

Câu hỏi: fused-sigma (kappa) có đổi verdict M2 không — chốt trước khi fused
được phép thay đường production (điểm khóa chéo estimator).

### Giao thức

20 frame M45 IRCUT (`_m45_20`), B = `_siril_m45_20/stacked.fit`, ref = frame
đầu, ring pinned theo geometry auto của baseline (3798, 2156, 129-244 —
frame portrait 3840×2160). Ba master A: tiled sigma-clip 3/3 + addscale
(anchor mới), fused-mean + addscale, fused-sigma + addscale.

### Kết quả (279 sao matched, cả ba)

| Gate | tiled-anchor | fused-mean | fused-sigma |
|---|---:|---:|---:|
| FWHM ratio | 0,9669 | 0,9610 | 0,9668 |
| Model flux | 0,9977 | 1,0000 | 0,9975 |
| Peak | 1,1086 | 1,1309 | 1,1090 |
| Ring SNR b/a | 1,0737 | 1,0697 | 1,0738 |
| ΔE chroma | 9,27 | 9,38 | 9,23 |
| Verdict | B_WINS 3/5 | B_WINS 3/5 | B_WINS 3/5 |

⇒ **Verdict KHÔNG đổi**: fused-sigma ≡ anchor trong 0,01-0,04 % trên mọi gate,
khớp pixel parity (median 0,000, p99 0,000 so với tiled cùng flags). Điểm
khóa chéo estimator được gỡ TRÊN DATASET NÀY.

### Phát hiện phụ

Verdict M45 ghi ở fair A/B (B_WINS 4/5) đo trên master **chưa normalize**
(NORM=None trong header); với addscale, model flux 1,472 → **0,998 (tie)**
và ring 1,039 → 1,074 (b). Verdict phụ thuộc protocol normalize — số mới
(normalized) là số hợp lệ cho protocol hiện tại.

### Bằng chứng

`score_pair_m45_20_{anchor,fused_mean,fused_sigma}.{json,md}` trong
`reports/beauty_20261111/` (đầy đủ CI, thresholds, sensitivity notes).

## 17. N4 — E25 dawn-ramp gate cho fused (2026-11-12)

- Core **dùng chung** với tiled: `_run_ramp_gate` (fused_gpu) gọi
  `quality.auto_exclusion.collect_ramp_stats` + `decide_exclusions` —
  one-algorithm-one-implementation, rule v1 không được copy.
- **Thứ tự hợp đồng**: gate splice TRƯỚC checkpoint hash + normalize
  pre-pass → IKSS ref = frame KEPT đầu tiên (cùng hợp đồng tiled); splice
  deterministic → resume re-derive cùng kept list, hash hợp lệ (test ghim).
- Header/telemetry: `EXCLPOL`/`NEXCL`/`EXCLUDED:` history + `RAMPKEPT` cho
  keep-override + event `frames_auto_excluded` — mirror đúng payload tiled.
- CLI: `--auto-exclude` (default on) + `--keep-ramp-frames` hoạt động;
  `--keep-ramp-frames` + `--no-auto-exclude` → StackError loud.
- Policy frozen v1: R1 >10× M*, R2 window rho≥0,9 — fixture test dùng ramp
  ~20× (kịch bản dawn thật, không borderline).

### Bằng chứng

- `tests/test_fused_ramp_gate.py` (4 test): trailing 3 frame 20× bị loại
  (NEXCL=3, master về level sạch 100 ADU; control không gate bị nhiễm
  >400); keep-override giữ 11 frame + audit; guard loud; **resume sau
  splice bit-equal** với reference.
- Full suite: **1419 passed / 0 failed / 23 skipped** (582 s).
