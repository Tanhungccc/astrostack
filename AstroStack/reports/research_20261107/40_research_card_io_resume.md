# Research Card — I/O + Out-of-Core + Resume (825-frame risk optimization)

- Date: 2026-11-07 · Status: draft (for team review)
- Author: AI2 (read-only research; only this file written)
- Scope: `src/astrostack/fits_io.py`, `src/astrostack/fits_stack.py` (tiled out-of-core combine + checkpoint/resume + registration cache)
- Sources: code `file:line` (below); measured evidence `reports/acceptance_825/.astrostack-telemetry.jsonl`, `reports/perf_cpu_gpu/PHASE3_RESULTS.md`, `probe_phase3_read_cost.py`, `pr45_default_posture*.json`, `reports/research_20261106/05_perf_rtx5060.md` §0/§1; web (astropy/fitsio docs, URLs in §6).
- Team rule: research trước code — no implementation before its card.

---

## 1. Goal

Vẽ luồng I/O hiện tại của stacker out-of-core, định lượng bottleneck ở quy mô **825 frame (2160×3840 uint16 ≈ 16.6 MB/frame ≈ 13.7 GB)**, audit cơ chế checkpoint/resume + registration cache, và đề xuất cải thiện có đo lường (measure-first) + budget disk + kill-resume drill. Không sửa code (read-only).

## 2. Luồng I/O hiện tại (đọc từ code)

### 2.1 Đọc FITS: quy tắc chung

- Mọi đọc đi qua `open_fits` (fits_io.py:52-63): `fits.open(mode="readonly", memmap=False/True)` dưới semaphore `OpenFitsLimiter` (mặc định 96 handle, `ASTROSTACK_MAX_OPEN`).
- `read_tile` (fits_io.py:79-97): `hdus[0].section[y0:y1, x0:x1]` → **chỉ đọc vùng cần, trả về copy** (astropy section semantics, §6) và cast `float32` (gấp đôi dung lượng: 16.6 MB → 33 MB).
- Đọc nguyên frame: `_read_image(path, shape)` = `_read_tile(path, 0, shape[0])` (fits_stack.py:73-74).

### 2.2 Các pha đọc

| Pha | Đọc gì | Số lần đọc | Cache/buffer |
|---|---|---|---|
| inspect | header từng file, memmap=True | N | handle budget |
| registration CPU | full-frame → GRBG → cosmetic → superpixel; reference giữ trong RAM (`reference_cache`, fits_stack.py:2415-2422) | N (mỗi frame 1 lần) | reference 1 frame |
| registration GPU | full-frame batch song song (ThreadPoolExecutor, fits_stack.py:2498-2506), prep trên device | N | reference trên device |
| combine — fused GRBG registered GPU (fits_stack.py:5862-5901) | master bias/dark/flat **1 lần/tile**; frame đọc theo batch (8–24) song song, source bounds nới ±2px + shift | N × T (full-width strips, overlap giữa tile không đáng kể) | không LRU |
| combine — cfa_split unregistered batched (fits_stack.py:6195-6202) | vùng identity 2× diện tích tile; dùng `_cached_read_tile` | N × T với overlap | **LRU 1 GB** (`_READ_TILE_CACHE`, fits_stack.py:77-98) |
| combine — generic per-frame `prepare` (fits_stack.py:6259-6318, `_prepare_aligned_tile` 2740-2844) | frame tile + **bias/dark/flat tile đọc lại mỗi frame mỗi tile** (2803-2844) | N × T × (1 + 3 masters) | chỉ page cache |
| OOM halving | chunk_rows ÷2 → đọc lại tile bị fail (fits_stack.py:6773-6795) | tăng | — |
| write | kết quả tile → `result_map` = np.memmap `.work.dat` float32, `flush()` mỗi tile (6750-6757); checkpoint JSON mỗi tile (6854-6861); cuối: staged FITS + checksum + `os.replace` (7172-7227) | — | memmap |

### 2.3 Đọc lại (re-read) chính

1. **Masters (bias/dark/flat) trong generic path**: đọc lại N×T lần (cùng nội dung). Với N=825, T=8 → ~19,800 lần đọc master (~16.6 MB mỗi lần ≈ 328 GB page-cache traffic). Đây là điểm đọc lại dư lớn nhất, **hoàn toàn tránh được** (xem §7.1).
2. Cfa_split LRU: overlap liên tile được bù bởi LRU 1 GB (key chính xác path+region).
3. Registered full-width strip: overlap chỉ ~2px biên + shift — không đáng kể.
4. OOM halving: chỉ khi fail.

### 2.4 Buffering

- OS page cache (Windows File Cache) làm phần lớn việc lặp đọc; `madvise` không có trên Windows.
- LRU 1 GB chỉ dùng cho cfa_split batched.
- Không có memmap cho input đọc (memmap=False), chỉ memmap cho output work file, rejection mask (`AtomicMemmap`), sentinel planes (fits_stack.py:5436-5452, 5523-5530).

## 3. Baseline đo được (anchor)

| Số liệu | Giá trị | Nguồn |
|---|---|---|
| Đọc tile: 720 reads (24 tile × 30 f), warm/cold | **0.66–0.73 s tổng ≈ 1 ms/frame** | `probe_phase3_read_cost.py`, PHASE3_RESULTS.md:13 |
| Prefetch ceiling so với GPU wall | ≈ 2.7 % → gate FAIL <10 % → đã STOP | PHASE3_RESULTS.md:41-45 |
| 825f sigma-clip no-register CUDA wall | **426.25 s** (tile loop ≈ 395 s) | telemetry 2026-11-04T14:43; digest 05 dòng 28 |
| 412f weighted-sigma-clip CUDA wall | 1029.6 s (registration 898.4 s) | digest 05 dòng 28 |
| Registration GPU | 0.157–0.172 s/frame (gồm read+prep) | digest 05 dòng 24 |
| Canary 30 GPU (pr45) | registration 5.8–6.8 s; combine 7.3–7.4 s; combine_write 7.6–7.9 s | `pr45_default_posture.json` |
| Disk | NVMe; read 1 ms/frame warm | digest 05 §0 dòng 20 |
| RAM | single-channel DDR5 ≈ 41.6 GB/s (hằm chế) | digest 05 §0 |

## 4. Ước lượng I/O thuần ở 825 frame

Chi tiết:
- 825 × 16.6 MB ≈ **13.7 GB** inputs.
- Tile non-robust (sigma-clip): 64 MiB budget → ~273 dòng × full width → **8 tile**. Đọc = 825 × 8 ≈ **6,600 reads** (mỗi read ~16.6 MB). Warm ≈ 6.6–10 s; decode float32 (33 MB × 6,600 = 218 GB) ≈ 5 s ở 41.6 GB/s → **toàn bộ ~10–15 s ≈ 2.5–4 % tile loop 395 s**. Khớp với ceiling 2.7 % đã đo.
- Tile robust (median/winsorized/linear_fit) ở N=825: `_stack_tile_shape` (fits_stack.py:3319) cấp pixels = budget ÷ (N × bytes_per_sample × channels) → CPU 6 B, GPU 8 B; với RGB channels=3: 64 MiB ÷ (825×24) ≈ **3,388 px → tile ~58×58 px** → ~646 tile → **N×T ≈ 533k reads nhỏ (~27 KB)**. Ở 1 ms/read → **~530 s — trở thành số hạng bậc nhất** (mới, khác Phase-3 30-frame).
- Registration GPU 825f: 825 reads full ≈ 0.8–1.5 s (warm) ≈ 1 % của 130–140 s registration.
- Cold SSD cả dataset: 13.7 GB @ 2–3 GB/s ≈ 5–7 s (1 lần quét); warm page-cache ~1 ms/frame.
- Kết luận sơ bộ: **I/O hiện không phải bottleneck cho phiên sigma-clip/GPU** (ceiling ~2.7 %); **rủi ro I/O thực sự phát sinh ở robust-combine N=825 do tile collapse** (đếm read ×~80) và ở redundant master reads.

## 5. Audit checkpoint/resume + registration cache

### 5.1 Thiết kế hiện tại

- Sidecar theo token `sha256(output_path)[:20]` (fits_stack.py:3335-3345): `.work.dat` (kết quả float32), `.checkpoint.json`, `.staged.fits`, `.registration.json`.
- `_checkpoint_config` (fits_stack.py:3517-3594): hash gồm fingerprint từng input (path/size/mtime_ns), masters, output_shape, **rows/cols_per_tile**, **backend.name**, combine + toàn bộ params (sigma, users, cfa_split, drizzle, opt_wmean, sentinel...).
- Ghi checkpoint: JSON + `flush` + `os.fsync` + `os.replace` (fits_stack.py:3597-3623), mỗi tile (6854-6861). `_load_checkpoint` xác thực version, hash, **work_size khớp**, completed_tiles hợp lệ (3626-3667). Resume tiếp từ tile completed+1 (5742-5743).
- Registration cache: bản 1, `_registration_cache_config` **hẹp hơn** — bỏ backend/combine/tile (fits_stack.py:3372-3415); gồm shape, model, min_quality, warm_fraction, saturation_limits, cfa_patterns, frame fingerprints. Hit → bỏ qua cả registration (4806-4871). File ~250 KB cho 825 estimates.

### 5.2 Các case làm mất cache/resume

| Case | Stack checkpoint | Registration cache | Ghi chú |
|---|---|---|---|
| Sửa/thay/đổi tên input (mtime_ns) | mất | mất | đúng thiết kế (S3-2) |
| Đổi `--tile-mb` / `--tile-rows` | mất (geometry đổi) | **sống** | cố ý |
| Đổi `--device` cuda↔cpu (backend.name) | mất | sống | cố ý |
| Đổi combine/sigma/reject/drizzle/sentinel | mất | sống | cố ý |
| Xóa `.work.dat`/`.checkpoint.json` | lỗi yêu cầu --overwrite | — | loud |
| **VRAM rảnh đổi giữa 2 lần chạy** | **mất**: `_stack_tile_shape` clamp budget theo `available_memory()//2` (fits_stack.py:3273-3274, 3311-3312) → geometry đổi → hash không khớp | sống | **case thực tế**: sau reboot/mở app GPU khác, resume bị từ chối |
| Chạy 2 job khác nhau → cùng output_path | xung đột sidecar (cùng token) | xung đột | limitation đã ghi nhận (3348-3357) |
| OOM fallback giữa chừng cuda→cpu rồi crash | resume phải dùng lại `--device cuda` (hash gốc), nếu dùng cpu → từ chối | sống | cần tài liệu hóa |

### 5.3 Đề xuất caching chiến lược

1. **Giữ nguyên bộ hash 2 tầng hiện tại** (registration cache hẹp + stack checkpoint đủ) — đúng thiết kế, không nới lỏng.
2. **Chống case VRAM-free**: dùng budget ổn định (ví dụ `min(tile_mb, total_memory//2)` thay vì free-memory) cho _auto geometry; KẺM KHÁC: nếu đổi, phải lưu `recommended_tile_mb` từ lần chạy trước vào state để resume khớp. Tối thiểu: tài liệu hóa "khôi phục môi trường trước khi --resume".
3. **Loại bỏ master re-read** (không phải cache mà là bỏ đọc dư, §7.1).
4. Không mở rộng LRU >1 GB (page cache đã làm; RAM 15.3 GB hẹp).

## 6. Web grounding (FITS tiled I/O best practices)

- **astropy `hdu.section`**: đọc đúng vùng không load cả mảng; trả về **copy** (không assign được); với compressed (CompImageHDU) section load từng tile 1 lần — đọc phần lớn dữ liệu thì `.data` nhanh hơn. URL: https://docs.astropy.org/en/stable/io/fits/usage/image.html
- **fitsio (CFITSIO)**: đọc subset không cần đọc cả hình; thread-safe khi **mỗi thread mở object riêng** (dùng chung phải khóa); release GIL trên Python 3.13+; hỗ trợ tile-compressed (RICE/GZIP/PLIO/HCOMPRESS). Không có benchmark chính thức trong README. URL: https://github.com/esheldon/fitsio
- **FITS tile compression (astropy)**: RICE_1/GZIP_1-2/HCOMPRESS_1; dữ liệu nén nằm trong heap binary table, truy cập vùng ngẫu nhiên phải giải nén tile liên quan; 64-bit chỉ GZIP; RICE/HCOMPRESS hạ xuống 32-bit. URL: https://docs.astropy.org/en/stable/io/fits/usage/unfamiliar.html
- **Kết luận áp dụng**: (a) giữ input **không nén** khi xử lý (nén làm đọc vùng chậm hơn; archive mới nén RICE/GZIP tile lớn); (b) `section` hiện tại đúng chuẩn; (c) đọc song song hiện tại (ThreadPoolExecutor) khớp khuyến nghị mỗi thread mở file riêng (fitsio) — `open_fits` đã mở riêng từng lần; (d) Windows: không có `posix_fadvise`/`madvise`; page cache tự động; có thể dùng `os.O_SEQUENTIAL` cho đọc tuần tự nếu mở qua fd riêng (astropy không lộ cờ này — chỉ áp dụng cho output/memmap tự quản).

## 7. Đề xuất thiết kế (ưu tiên theo measure-first)

### 7.1 [P0, an toàn] Hoist master-tile reads lên 1 lần/tile ở generic path

- Hiện trạng: `_prepare_aligned_tile` (fits_stack.py:2803-2844) đọc bias/dark/flat **mỗi frame mỗi tile** → N×T×3 reads. Chuyển thành đọc 1 lần/tile (như branch fused GPU đã làm, 5862-5901) rồi truyền xuống.
- Impact ước tính: 825×8×3 ≈ 19.8k → ~24 đọc master; tiết kiệm ~328 GB page-cache traffic; **số học không đổi** (cùng mảng, determinism giữ nguyên). Diff nhỏ, không đụng backend.
- Gate: chạy `probe_phase3_read_cost.py` trước/sau, đo bytes đọc (thêm telemetry byte counter §7.2).

### 7.2 [P0] Telemetry byte-read/đếm read theo pha

- Thêm 2 counter (cumulative bytes + count) vào `_telemetry` cho từng pha (inspect/registration/combine/write) — dữ liệu để ra quyết định sau này, ~20 dòng, không đổi số học. Hiện chỉ có wall time.

### 7.3 [P1, gated] Probe lại read ceiling ở robust N=825 TRƯỚC khi viết prefetch

- Phase 3 đã STOP vì ceiling 2.7 % ở 30f GPU. Nhưng 533k reads (robust) khác bản chất. Lệnh probe: chạy stack 825f robust với `--tile-mb 64` + đếm read (probe_phase3_read_cost.py phong cách) → nếu ceiling >10 % wall mới tính prefetch (double-buffer 1 batch, y hệt Phase 3) hoặc xét lại tile sizing robust.
- Không làm prefetch "phòng thủ" — đã có tiền lệ revert.

### 7.4 [P2] Ghi chú tài liệu hóa resume

- Bổ sung vào README/CLI help: resume yêu cầu **cùng `--device`, cùng môi trường VRAM, inputs bất biến**; nếu đổi → --overwrite. Case VRAM-free (§5.2) cần quyết định: ổn định hóa auto-geometry hoặc chỉ tài liệu.

## 8. Budget disk cho 825f

| Khoản mục | Kích thước | Ghi chú |
|---|---:|---|
| Inputs | 13.7 GB | bất biến |
| `.work.dat` + `.staged.fits` | ~100 MB + ~100 MB | preflight đã check (fits_stack.py:5415-5424) |
| Rejection cube (`--rejection-map`) | **6.85 GB** (825×3840×2160 uint8) | + FITS rejection bản sao transient → đỉnh ~13.7 GB khi ghi |
| Sentinel planes | ~133 MB | opt-in |
| `.registration.json` | ~250 KB | |
| Telemetry JSONL | nhỏ | lưu ý: file tracked bị dirty mỗi run (OPS_BASELINE §2.30) |

- Preflight hiện tại đã tính work + staged + rejection cube (5415-5424) — giữ nguyên; thêm FITS rejection bản sao vào ước tính free space nếu chưa.

## 9. Kill-resume drill checklist

1. Kill (Ctrl-C/SIGKILL) bất kỳ lúc nào — pha combine an toàn ở ranh giới tile (checkpoint sau flush, fits_stack.py:6757→6854).
2. Rerun **cùng lệnh** + `--resume`. Không đổi `--tile-mb`, `--device`, combine, params; không sửa/touch input.
3. Expect `Resuming from tile K+1/N` (5561-5564); `completed_tiles` tiến đều.
4. Sau khi xong: verify sidecars bị xóa (7290-7294), output checksum khớp chạy fresh.
5. Test chỉ có 1 `test_stack_resumes_after_last_committed_tile` (tests/test_fits_stack.py:248) + registration-cache invalidation (tests/test_sentinel_repair.py:213). **Khoảng trống test**: resume sau OOM fallback cuda→cpu; resume khi VRAM-free đổi; resume sau kill trong pha staged-write; 2 job cùng output_path.

## 10. Perf budget (tham chiếu)

- I/O combine sigma-clip 825f: ≤15 s (≈2.5–4 % tile loop) — **không đầu tư** trừ khi probe nói khác.
- I/O robust 825f: probe trước; nếu >10 % → mới thiết kế.
- Master hoist: phải là **0 % thay đổi số học** (bit-identical, `np.array_equal(equal_nan=True)`), giảm read count N×T×3 → T.
- Registration cache hit: tiết kiệm 130–140 s (GPU) / ~900 s (CPU cũ) cho 825f — đã có, giữ.

## 11. Fallback policy

- Không silent fallback: resume từ chối với lý do loud (3626-3655); registration cache miss → recompute + rewrite (4836-4871); GPU fail → CPU loud (6796-6847).
- Mọi thay đổi I/O phải giữ determinism bit-identical (parity contract).
- Nếu cài đặt mới gây trễ đọc (ví dụ nén input) → dừng, không nuốt.

## 12. Open questions

| # | Câu hỏi | Bằng chứng cần | Chặn |
|---|---|---|---|
| Q1 | Ceiling I/O thực của robust N=825 (tile collapse) là bao nhiêu % wall? | probe đếm read ở geometry thật (646 tile) | §7.3 |
| Q2 | Master hoist có giữ bit-identical trên mọi backend/combine? | golden + parity tests, canary sha256 | §7.1 P0 |
| Q3 | VRAM-free đổi có thực tế xảy ra giữa resume không (máy dev single-user)? | 2 tuần nhật ký resume | §7.4 |
| Q4 | Rejection cube 6.85 GB có cần giảm (nén RICE/uint8→bitmask) không? | đo nén RICE trên cube thật | §8 |
| Q5 | Có nên đọc `--tile-rows` mặc định cho robust mode để tránh tile collapse (ví dụ tối thiểu 256 dòng, chấp nhận buffer lớn hơn)? | budget RAM 15.3 GB vs 825×tile×3×4 B | §4 |

---

*End of card 40. No source file was modified (read-only research).*
