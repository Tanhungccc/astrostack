---
tags: [module]
aliases: [fits_stack.py, Tile engine]
cap-nhat: 2026-11-11
nguon: [src/astrostack/fits_stack.py, src/astrostack/cli.py]
---

# fits_stack

> [!summary] Vai trò
> Orchestrator out-of-core của CLI: `stack_fits()` nhận danh sách frame + ~45 tham số, chạy 14 giai đoạn, ghi FITS channels-first. **7.766 dòng** — file lớn nhất repo.

## API public

```python
stack_fits(input_paths, output_path, *, device="auto", tile_mb=None,
           bias_path=None, dark_path=None, flat_path=None,
           register_grbg=False, registration_model="translation",
           combine="mean", sigma_low=3.0, sigma_high=3.0,
           cfa_split=False, normalize="none", auto_weight=False,
           rejection_map=None, drizzle=False, overwrite=False, resume=False,
           sentinel_map=None, sentinel_repair=False, ...)
```

`StackResult` giữ thông tin run (đường dẫn, số frame, backend thực tế).

## Cấu trúc bên trong (theo thứ tự chạy)

1. **Validate** — trùng path, master phải khác nhau, `--dark-bias-subtracted` cần dark, ràng buộc combine (WSC ≥3 frame…).
2. **Inspect** — `inspect_inputs`: primary HDU 2D, cùng `(H,W)`; H/W chẵn nếu register/cfa-split.
3. **Frame rejection** — `_frame_rejection_reason`: <95% finite hoặc hằng số đen.
4. **Pre-pass song song** — `_compute_auto_weights` + `_estimate_frame_normalization`.
5. **Registration** — `_estimate_registrations` (+ cache JSON theo fingerprint).
6. **Backend + tile grid** — `create_backend`, `_stack_tile_shape`.
7. **Tile loop** — `aligned_frame_tiles()` chọn 1 trong 4 đường.
8. **Publish** — staged FITS → `os.replace`/`os.link`, header cards.
9. **Post** — rejection map FITS, drizzle, sentinel sidecar.

## Bảng combiner

| Method | Class | Kiểu |
|---|---|---|
| mean / sigma-clip / winsorized-sigma | `TileStacker` | streaming / moment |
| median | `_MedianTileCombiner` | buffer |
| weighted | `_WeightedTileCombiner` | streaming |
| weighted_sigma_clip | `_WeightedSigmaClipTileCombiner` | buffer + GPU path |
| linear-fit | `_LinearFitTileCombiner` | buffer |
| mad / median-sigma / percentile / gesd | `_SirilRejectionTileCombiner` | buffer, Siril-exact |
| sigma-clip + rejection map | `_SigmaClipRejectionTileCombiner` | buffer + mask |
| winsorized + rejection map | `_WinsorizedSigmaCombiner` | buffer + mask |
| opt_wmean | `_OptWMeanTileCombiner` | buffer + GPU |
| min/max/sum | `_MinMaxSumTileCombiner` | streaming |

Chọn ở `_make_tile_combiner`; danh sách hợp lệ ở `_STACK_COMBINE_METHODS`.

## Header output (một phần)

`NSTACK/NFRAMES/NCOMBINE`, `STACKMTH`, `STACKDEV`, `BIASCOR/DARKCOR/FLATCOR`, `TOTALEXP`, `SIGLOW/SIGHIGH/SIGITER`, `WHTSRC/WHCLIP`, `CFASPLIT/COLORORD/DEBAYER`, `REGMETH/REGMODEL` + HISTORY `REGFILE`/`REG`, `DRIZZLE/DRIZSC/DRZPFR`, `SATREJ/SATPIX`, `COSMWARM`.

> [!tip] Header là bằng chứng
> Muốn biết một master được tạo thế nào, đọc header trước khi đọc log. `BIASCOR=F/DARKCOR=F/FLATCOR=F` chứng minh flow no-calibration.

## Bẫy

- **CAP-EXCEED**: file vượt xa 800 LOC. Không "chia nhỏ cho đẹp" nếu làm đổi thứ tự đọc frame — thứ tự là hợp đồng (saturation counting, band bookkeeping).
- **Thêm đường chuẩn bị tile thứ 5** = tăng bề mặt parity theo cấp số nhân. Ưu tiên mở rộng đường generic.
- **`_telemetry` nuốt mọi exception** — cố ý. Đừng đặt logic quan trọng vào đó.
- **`_load_checkpoint` so size + hash**; sửa tham số là resume fail (đúng thiết kế).

## Test bảo vệ

`tests/test_firststep_golden_master.py`, `test_combine_methods.py`, `test_fits_stack.py`, `test_cfa_split_stack.py`, `test_rejection_map_fits.py`, `test_streaming_stack.py`.

> [!info] Card 54 / AP-18 — `equalize_cfa` giờ là mặc định của plan
> `_equalize_cfa_gains` / `_estimate_frame_cfa_gains` (parity Siril
> `calibrate -equalize_cfa`) từng tồn tại nhưng **không cửa tự động nào bật**.
> Sky của sensor thiếu đỏ 2,1 % ngay từ frame gốc; `addscale` chỉ bù một nửa,
> Siril bù gần hết — đó là toàn bộ khoản thua `delta_e_sky`.  Bật qua
> `recommend_config`: ΔE 1,243 → 0,0795 (thắng Siril 4,2×) với fwhm không đổi.
> **Hai điều kiện tắt**: có master flat (flat đã mang đáp ứng theo kênh, bù hai
> lần là bù thừa) và `cfa_split` (ở chế độ đó mỗi lớp Bayer *là một filter khác
> nhau — kéo về cùng mức là xoá tín hiệu đang đo).
> **Chi phí thật**: +92,5 ms/frame vì gain được ước lượng bằng một lượt
> **đọc lại cả frame** (`_read_tile(path, 0, shape[0])`) — phạm Đ4, và AP-21 sẽ
> gộp vào stream.  Nó cũng chặn fused + drizzle v2 → **AP-27**.

## Bản đồ lượt đọc của engine (card 55, đo 2026-11-17 — đơn vị là **frame-equivalents**)

`stack_fits`, CPU, `tile_mb=64`, `workers=1`, 4 frame Helix LP; kết quả tất định qua 3
lặp xen kẽ:

| call site | eq/frame | bản chất |
|---|---|---|
| `_prepare_aligned_tile` (36 lượt gọi) | **1,01** | producer tile của lượt combine |
| `_frame_rejection_reason` (8 lượt gọi) | **1,00** | guard khung-đen / thiếu finite |
| `_read_image` (4 lượt gọi) | **1,00** | đọc frame đầu / reference |
| `_estimate_frame_cfa_gains` (4, chỉ khi equalise) | **+1,00** | 33,2 MB float32 mỗi frame |
| **TỔNG** | **3,01 → 4,01** | **Đ4** ideal: ~1 cho thống kê + ~1 cho combine |

> [!warning] Ba bẫy đơn vị đã từng làm hồ sơ nói sai
> * **Một lượt gọi ≠ một lượt duyệt**: 36 lượt gọi của `_prepare_aligned_tile` **cộng
>   lại** chỉ di chuyển ~1 frame. Đọc "12 reads/frame" thành "12 lượt duyệt" là
>   over-claim 4×.
> * **"6,0× bytes trên đĩa" ≠ 6 lượt duyệt**: FITS lưu uint16 (16,6 MB) còn engine
>   vật chất hoá float32 (33,2 MB) ⇒ hệ số 2 chỉ là dtype. Đơn vị so sánh được là
>   **frame-equivalents**.
> * **Giảm số byte không đảm bảo giảm thời gian**: C1 (strided ¼ pixel) giảm I/O của
>   screening đi 4× mà wall vẫn **+2,5 %** — vi mô: sequential 24,5 ms ↔ strided
>   33,7 ms, chỉ hoà ở 1/9 (S33). Muốn tiết kiệm thật thì **gộp thống kê vào lượt duyệt
>   tuần tự vốn đã phải chạy** (C1b: `read_green` của registration), không re-sampling.

Tái lập:

```
TMPDIR=D:/tapcode/AstroStack/.zzscratch PYTHONPATH=src PYTHONUTF8=1 py -3.13 \
  scripts/probe_frame_read_multiplicity_20261117.py "bench_siril/in/*.fit" 4 4
```

Script in **cả hai đơn vị** (calls + eq) và tự gắn nhãn *WITHIN NOISE* cho cột wall khi
delta nhỏ hơn spread giữa các run — vì hai số sai (−36 % do cache registration dùng
lại, +8,5 % do trang lạnh) đều từng sinh từ việc chỉ nhìn median.

## Liên kết

- [[Mô hình tile out-of-core]] · [[Sigma clipping và rejection]] · [[Ba engine xếp chồng]]
## Bước cosmetic trước debayer (`astrostack/cosmetic.py`)

Chạy trên **mosaic Bayer thô** ( semantics Siril): defect một điểm còn tách được
khỏi tín hiệu thật; sau debayer nó đã loang thành blob RGB.

> [!warning] Card 53 / AP-23 — hai guard, đều có số — không phải đoán
> `WARM_MIN_EXCESS_SIGMA = 4.0` (sàn tuyệt đối theo local MAD) diệt **đuôi nhiễu**;
> `SPIKE_ISOLATION_RATIO = 0.75` với ρ = (centre−cross_median)/(centre−same_median)
> diệt **nhân sao undersampled** (ρ≈0,17) trong khi defect thật có ρ≈1,0.
> Trước hai guard này, `warm_fraction=0.3` sửa **1,78 %** khung hình và làm
> n_stars −50 %; gate hot thì ăn nhân sao (peak/sky −66 %).
> Có **bốn** bản sao của cùng một quy tắc (numpy, CuPy đơn frame, CuPy batch cho
> fused, NVRTC kernel) — kernel nhận literal qua `_guard_defines()` từ constant
> Python, và `tests/test_cosmetic_kernel_parity.py` +
> `tests/test_cosmetic_star_protection.py` giữ chúng khớp nhau.
> Default `warm_fraction` giờ là **0.0**: warm thật đo ở ~4 MAD, nằm *trong* đuôi
> nhiễu ⇒ không statistical per-frame nào tách nổi (xem AP-24).

- [[Luồng 14 giai đoạn]] · [[TileStacker]] · [[backends]]

> [!question]- Tự kiểm tra
> 1. Vì sao `stack_fits` không được tách thành nhiều module ngay?
> 2. Combiner nào buffer cả cube, và hệ quả lên tile size?
> 3. Header card nào chứng minh không có calibration?
