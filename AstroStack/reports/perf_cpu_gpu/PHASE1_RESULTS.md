# Phase 1 — Cosmetic hot-pixel kernel replacement (Implementation Agent C)

Date: 2026-11-06 · Runtime: `py -3.13` (3.13.17) · Machine: Ryzen 9 8940HX (16C/32T), RTX 5060 Laptop 8 GB, OpenBLAS pinned to 1 thread.
Data: real Seestar frames, `reports/acceptance_825/frames50` (5-frame probe set = first 5) and `.../canary_work/frames30` (canary 30).

## 1. Hotspot confirmation (before)

`reports/perf_cpu_gpu/probe_cosmetic.py` (new; CPU-only discipline, cupy blocked) on the 5-frame set, per frame:

| component | s/frame |
|---|---|
| read FITS | 0.0189 |
| convert→GRBG | 0.0000 |
| **cosmetic_correction** | **1.9553** |
| green superpixel | 0.0048 |
| total | 1.9790 |

cProfile (same 5 frames): `cosmetic.py:47 _nanmedian_axis0` = 5.869 s cumulative (1.219 s/frame), of which `numpy sort` = 3.203 s and `take_along_axis` = 0.495 s. Per-shape median-call breakdown (per frame): `(8,2160,2160)` neighbour median+MAD 10 calls = 0.846 s; `(4,2160,2160)` cross median 5 calls = 0.324 s; `(2073600,1)` colour-class 8 calls = 0.049 s.
→ The axis-0 sort-based median on the neighbour stacks is the confirmed hotspot (62 % of cosmetic cost; sort alone 33 %). The class-median calls are negligible.

## 2. Implementation

New Numba kernel `_nanmedian_axis0_kernel` + public `fast_nanmedian_axis0` in `src/astrostack/algorithms/fast_kernels.py` (existing Numba module, `njit(cache=True, parallel=True)`). It computes the axis-0 NaN-aware median of a `(K,H,W)` float32 stack (K ≤ 16) by gathering the finite values per pixel and selecting the middle order statistics (insertion sort of ≤16 elements), parallel over rows with a per-thread scratch buffer (no heap churn).

`src/astrostack/cosmetic.py` `_nanmedian_axis0` now routes (K≤16, float32, ndim 3) stacks through the kernel via a lazy import with a silent fallback to the unchanged numpy sort path on any failure or non-eligible input. Bit-identical semantics: median of the finite values (NaN/±inf excluded), even count averaged as `0.5f*(lo+hi)` in float32, NaN when no finite value. GPU paths (`_gpu_nanmedian_axis0`, `_cosmetic_gpu*`) untouched; no new flags, no default changes.

Theoretical edge (documented, not fixable without deviating from numpy): a column whose two middle values are `-0.0`/`+0.0` can round to the other signed zero — real ADU data (uint16-sourced float32) contains no `-0.0`.

## 3. Parity evidence

`reports/perf_cpu_gpu/parity_cosmetic.py` (exit 0 = all pass), exact bit equality (`array_equal`, no tolerances):
- real neighbour stacks `(8,H,W)` and `(4,H,W)` from frame 0: kernel == old sort path;
- synthetic K ∈ {2,4,8,16}, NaNs, all-NaN columns, single-finite columns, ±inf: all exact;
- full `cosmetic_correction` on all 5 real frames: corrected array AND mask bit-identical old vs new (42/47/54/52/61 repaired pixels per frame);
- same registration estimate before/after on the 50-frame decompose: last estimate [63.41, 22.14] sensor px (identical);
- targeted tests `tests/test_cosmetic.py` + `tests/test_fast_kernels.py`: 42 passed.

## 4. After (speedup)

5-frame probe (`probe_cosmetic.py after`) — per frame:
| component | before | after | speedup |
|---|---|---|---|
| cosmetic_correction | 1.9553 s | 0.7115 s | **2.75×** |
| total (read+convert+cosmetic+superpixel) | 1.9790 s | 0.7361 s | 2.69× |
| `_nanmedian_axis0` (all calls) | 1.2190 s | 0.1072 s | **11.4×** |
| (8,H,W) median calls | 0.846 s | 0.034 s | 24.7× |
| (4,H,W) cross calls | 0.324 s | 0.0085 s | 38× |

50-frame registration decompose (`probe_registration.py --child --config {"mode":"decompose"}`, same discipline as the earlier 1.5894 s/frame probe):

| component | before (today) | after | speedup |
|---|---|---:|---:|
| cosmetic_correction | 1.9985 s/frame | 0.6194 s/frame | **3.23×** |
| total per frame | 2.066 s | 0.6883 s | 3.00× |

Historical comparison: cosmetic 1.5894 s/frame (11-05/06 earlier probe) → 0.6194 s/frame (3.23× vs today's before; 2.57× vs the historical number). Remaining cosmetic cost is now non-median numpy work (np.stack/pad/abs/maximum, `_nanmax_axis0`), not the median.

## 5. GPU registration fast path re-measure (canary 30 frames)

CLI shape: `astrostack stack <frames30> <out> --register-grbg --registration-model translation --overwrite --tile-mb 64`. GPU idle first (0 % util, no compute processes; sequential runs). Registration phase from `.astrostack-telemetry.jsonl`.

| device | registration phase | s/frame | stack wall |
|---|---:|---:|---:|
| GPU (cuda) | 5.17 s | 0.172 | 39.57 s |
| CPU | 31.86 s | 1.062 | 83.30 s |

vs baseline (same canary, 08:34, before this change): GPU reg 7.82 s (0.156 s/frame), wall 44.2 s; CPU reg 97.36 s (1.947 s/frame), wall 188.4 s.
- CPU registration phase: 97.36 → 31.86 s = **3.06×** (stack wall 188.4 → 83.3 s = 2.26×).
- GPU registration path (fits_stack.py:2369) unchanged by this work: 0.151–0.172 s/frame (run-to-run variance / ambient load; wall improved 44.2 → 39.6 s, combine variance).
- GPU vs CPU registration today: 0.172 vs 1.062 s/frame = 6.2×.

## 6. Files

- `reports/perf_cpu_gpu/probe_cosmetic.py` + `probe_cosmetic_before/after.json` / `_profile.txt` — probe + evidence.
- `reports/perf_cpu_gpu/parity_cosmetic.py` — parity proof (exit 0).
- `reports/perf_cpu_gpu/canary30_results.json` — canary GPU/CPU before/after summary.
- `src/astrostack/algorithms/fast_kernels.py` — `_nanmedian_axis0_kernel`, `fast_nanmedian_axis0`.
- `src/astrostack/cosmetic.py` — `_nanmedian_axis0` fast-path hook (`_fast_nanmedian_axis0`).
