# 26 — AstroStack Clean-Code Doctrine

> Mục tiêu: hiện thực hóa chỉ đạo "sạch, gọn, thuật toán cao cấp" thành quy tắc kiểm tra được (checkable), không phải cảm hứng. Mọi điểm mới đều áp dụng; code cũ refactor dần theo từng lần đụng tới.
> Quy trình tiền điều kiện: **nghiên cứu trước khi code** — viết research card (template `reports/research_20261106/28`) cho mỗi module mới; PR description = link card. Source đã học: NumPy/astropy/scikit-image guideline, functional-core/imperative-shell, sep, dwarf3, HoshinoWeaver DAG, Siril (tóm tắt ở §Sources).

## A. Bằng chứng trong repo (tại sao cần doctrine)

| Điểm đau | Bằng chứng |
|---|---|
| File khổng lồ | `fits_stack.py` **6360 LOC**, 82 định nghĩa top-level; `main_window.py` 2868; `integration/pipeline.py` 2249 |
| Hàm + tham số phình | `stack_fits` **2903 LOC, 50 tham số** (fits_stack.py:3457); `_prepare_aligned_tile` 19 args (:2521); `_analyze_pass` 18 args (sentinel.py:1134) |
| 3 engine stack song song | CLI `stack_fits` vs GUI `IntegratedPipeline.process` (pipeline.py:956, 421 LOC) vs `StackingPipeline.stack_arrays`; rejection viết 2 lần (`stacking/winsorized.py` vs `_WinsorizedRejectionTileCombiner` fits_stack.py:1422) + lần 3 trong `fast_kernels.fused_rejection_stats` |
| Nuốt exception câm | 224 chỗ `except Exception` trong src/; câm thật: `device.py:44`, `atomic_memmap.py:56–79` (4×`pass`), `cfa.py:107`, `backends.py:571`, `auto_optimize.py:613` |
| Mẫu tốt đã có sẵn (chuẩn mực) | `stretch.py` 373 LOC hàm thuần nhỏ; `background.py` 78 LOC; `algorithms/fast_kernels.py` — docstring nêu công thức + nguồn (Huang 1979, sai số ≤0.5 ADU); `registration/star_alignment.py` — dataclass + hàm nhỏ; `stacking/` package 1 file 1 thuật toán; golden test `test_firststep_golden_master.py` |

Doctrine bên dưới = bắt buộc code mới theo **mẫu tốt hiện có**, cấm lặp lại mẫu xấu.

## B. Quy tắc (1 trang)

### B1. Hard caps
| Đối tượng | Target | Max | Vượt → |
|---|---|---|---|
| LOC / file | ≤ 400 | 800 | tách module, 1 file 1 trách nhiệm |
| LOC / function | ≤ 40 | 80 | tách hàm theo bước xử lý |
| Cyclomatic complexity | ≤ 8 | 10 | tách nhánh thành hàm/lookup dict |
| Tham số / function | ≤ 6 | — | gom thành `@dataclass(frozen=True)` config |

### B2. Pattern bắt buộc
1. **Pure core, imperative shell** — thuật toán là hàm thuần: nhận array, trả array; không I/O, không print, không global mutable trong core. Shell (CLI/GUI) lo đọc/ghi file và progress. Core dùng `xp` (array module của NumPy/CuPy) hoặc nhận `backend` từ registry → chạy được cả CPU/GPU, test được không cần GPU.
2. **Param object** — mọi API > 6 tham số dùng frozen dataclass (mẫu: `ProcessingConfig`, `StarCandidate`). Cấm signature kiểu `stack_fits` 50 args.
3. **Registry cho backend/phương pháp** — method/backend chọn qua dict registry + một hàm factory (mẫu: `_make_tile_combiner`, `gpu.adaptive_backend`); cấm chuỗi `if/elif` nhánh chọn lan qua code.
4. **Không fallback câm** — `except` phải (a) re-raise, (b) log/telemetry event có tên, hoặc (c) trả kết quả kèm lý do. `except Exception: pass/return None` cấm. Mẫu chuẩn: `fits_stack.py:5866` (fallback GPU→CPU nhưng phát event `gpu_fallback`). except hẹp hơn `Exception` khi biết loại lỗi.
5. **Docstring = công thức + nguồn** — hàm không tầm thường phải nêu công thức và nguồn/điều kiện, kiểu `fast_kernels.py` (Huang 1979; sai số ≤0.5 ADU). Hằng số magic phải đặt tên + comment nguồn (vd. `μ−2.8σ` — ASIFitsView, digest 19).
6. **Golden-vector test** — mỗi thuật toán ≥ 1 test input tổng hợp → output kỳ vọng con số (mẫu `test_firststep_golden_master.py`). Thuật toán mới không merge thiếu test này.
7. **Type hints** mọi hàm public; module = một trách nhiệm, tên file nói rõ (mẫu `stacking/winsorized.py`).
8. **Một thuật toán, một bản cài đặt** — cấm biến thể CPU/GUI/streaming tự viết lại thuật toán; các variant cùng sống trong 1 module, chia sẻ phần thuần.

### B3. Cấm (anti-pattern từ lịch sử repo)
- `bare except` / `except Exception` nuốt im lặng → fallback CPU không phát tín hiệu.
- Engine trùng lặp (CLI vs GUI vs lib viết lại cùng phép tính).
- Code chết: flag/button/branch không còn đường chạy; TODO/FIXME tồn dư khi merge.
- Hằng số không nguồn; độ phức tạp tự chế khi có công thức chuẩn đã research.

### B4. Ngoại lệ (ADR)
Hàm CÓ THỂ vượt cap chỉ khi có **một dòng ADR comment** tại chỗ vi phạm:
```python
# CAP-EXCEED(fused kernel): gộp median+MAD+winsorize 1 pass GPU, tách = 3x bandwidth
```
Không ADR → không merge. ADR hết giá trị → xóa cap-exceed cùng lúc sửa code.

### B5. Quy trình nghiên cứu-trước
1. Trước khi implement module: viết research card theo template `reports/research_20261106/28` (thuật toán, nguồn công thức, API dự kiến, golden test).
2. PR description = link card; reviewer check card có formula+nguồn trước khi đọc code.
3. Refactor đụng file nào, kiểm cap file đó theo B1 — không bắt buộc sửa nguyên file, chỉ cấm tệ hơn.

## C. Sources (đã verify)
- numpydoc style guide — https://numpydoc.readthedocs.io/en/latest/format.html
- Astropy coding guidelines (PEP8 + docstrings + tests) — https://docs.astropy.org/en/latest/development/codeguide.html
- scikit-image contributor guide (mọi code có test, doc chuẩn NumPy, thuật toán mới phải có reference) — https://scikit-image.org/docs/stable/development/contribute.html
- Functional core / imperative shell (Google Testing Blog 10/2025; gốc Gary Bernhardt 2012) — https://testing.googleblog.com/2025/10/simplify-your-code-functional-core.html
- Architecture Patterns with Python (Percival & Gregory) — áp dụng FCIS cho Python
- SEP: C core phụ thuộc-0 + wrapper Python mỏng — https://sep.readthedocs.io
- Local `_src/hoshinoweaver/docs/dag_node_definition.md` — node = 1 op, DAG khai báo, wiring tách khỏi thuật toán
- Digest 02 (Siril per-file single-purpose: `register_kombat`, `src/registration/global.c`), digest 08 (dwarf3 determinism exemplar), digest 19 (hằng số auto-stretch có nguồn)
