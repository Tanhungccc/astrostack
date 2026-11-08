# AstroStack Data-Flow / Timing Audit (acceptance 825)

Date: 2026-11-04. Read-only audit of `src/astrostack/fits_stack.py`, `backends.py`, `pipeline.py`, `fits_io.py` plus three measured CLI runs on scratch copies. No repo source modified; this report is the only new file.

## 1. Environment and data

- Machine: Windows, `py -3.13`, GPU backend (CUDA, RTX 5060-class, 7 041 MiB free VRAM at dispatch), `--workers 31`, `--tile-mb 64`.
- Data: first 100 frames of `NGC 7293_sub-20261029T203715Z-1-007\NGC 7293_sub` staged into `C:\Users\LENOVO\AppData\Local\Temp\audit\frames\001.fit..100.fit` (sequential names). Each frame: 3840 x 2160, 16-bit (BITPIX=16, BZERO=32768, BSCALE=1), BAYERPAT=GRBG, ~16.6 MiB raw.
- All three variants ran on the CUDA backend (no OOM fallback observed; `gpu_pool` events present in run c).

## 2. Pipeline stages (from `stack_fits` source)

| # | Stage | Input | Output | Backend |
|---|-------|-------|--------|---------|
| 0 | `inspect_inputs` (phase_inspect_s) | N frames (headers, memmap) | shape + first header | CPU |
| 1 | Black/corrupt scan (`_frame_rejection_reason`) | full strided read of every frame | kept-frame list | CPU, single-threaded |
| 2 | CFA pattern/metadata detection per frame | headers | patterns, exposure/saturation metadata | CPU |
| 3 | Normalization pre-pass (`_estimate_frame_normalization`) | full read of every frame | per-frame loc/scale coefficients | CPU, 31 threads |
| 4 | Registration pre-pass (`_estimate_registrations`) | full read of every frame -> GRBG -> cosmetic -> green super-pixels | per-frame `RegistrationEstimate` (source map) | CPU read/convert/cosmetic; GPU cuFFT batch |
| 5 | Setup (phase_setup_s) | device probe, backend construction, tile grid | CUDA pool + tile shape | CPU + GPU JIT |
| 6 | Tile work (dispatch..done) | per-tile reads of all N frames (registered: warped source regions) | stacked tile -> `.work.dat` memmap -> staged FITS | batched H2D / GPU kernels / D2H |
| 7 | Finalize | `result_map` memmap | staged FITS + `os.replace` | CPU/IO |

Telemetry coverage gap: **stage 1 (rejection scan), stage 2, and the per-frame pattern/metadata header opens are NOT covered by any `phases` field and are not inside `done.elapsed_s`** (`started` timer starts just before the tile loop). The `phases` event is emitted before `dispatch`; `done.elapsed_s` measures tile work + final FITS write only.

## 3. Measured runs (telemetry from `.astrostack-telemetry.jsonl` beside each output)

### (a) `--cfa-split` (mean), 100 frames
```
phases: inspect 0.042  filter 0.0  weights 0.0  normalize 0.0  registration 0.00007  setup 4.739
dispatch: device=cuda tile_mb=64 workers=31 vram_free_mb=7041
done: elapsed_s 48.22   (6 tiles, 3840/2 x 2160/2 out)
```
Per-tile average ~8.04 s.

### (b) (a) + `--normalize addscale`
```
phases: inspect 0.044  normalize 7.956  setup 1.781
done: elapsed_s 52.58   (6 tiles)
```
Normalize pre-pass adds ~8 s; inline per-tile `addscale` application adds ~4.4 s of tile work (48.22 -> 52.58).

### (c) `--register-grbg --cfa-pattern GRBG --registration-model translation --combine sigma-clip --normalize addscale`
```
phases: inspect 0.044  normalize 7.708  registration 38.947  setup 4.391
done: elapsed_s 90.50   (24 tiles, full 3840 x 2160 out, RGB)
```
Registration: `PHASE` method (dx/dy ~ 0.0-0.014 px). Per-tile average ~3.77 s; `gpu_pool used_mb` = 118.9 per tile.

### Supplementary micro-measurements (same 100 staged frames)
| probe | time |
|---|---|
| `inspect_inputs` | 0.042 s |
| Black/corrupt scan (single-threaded, full strided pass) | 4.31 s |
| CFA-pattern header detection x100 | 0.068 s |
| `_estimate_frame_normalization(workers=31)` | 8.18 s |
| single green-mosaic build (read+GRBG+cosmetic+superpixel) | 1.76 s (cosmetic ~1.72 s) |
| registration green build x99 (8 threads) ~ full phase 4 | ~38.9 s |

## 4. Estimated wall-clock and phase fractions

Total wall ~ pre-dispatch phases + untimed rejection scan + `done` (final FITS write is inside `done`):

| variant | wall est. | phase fractions of wall |
|---|---|---|
| a | ~57.3 s | tile work 84% , setup 8.3%, rejection scan ~7.5%, inspect 0.07% |
| b | ~66.7 s | tile work 78.8%, normalize 11.9%, rejection scan ~6.5%, setup 2.7% |
| c | ~145.9 s | tile work 62.0%, registration 26.7%, normalize 5.3%, rejection scan ~3.0%, setup 3.0% |

Read amplification (unique data 1.66 GB per full pass):
- a/b: pre-pass 1.66 GB (normalize) + 6 tiles x 100 x ~5.3 MiB = ~3.2 GB tile reads -> ~2.9x.
- c: rejection + normalize + registration + tile reads (24 x 100 x ~0.7 MiB = 1.68 GB) -> ~6.7 GB total -> ~4.0x.

## 5. Bottleneck ranking

1. **Tile work (stage 6)** — 62-84% of wall. GPU-bound, not IO-bound: the batched CUDA paths already do one H2D/D2H per batch; per-tile spacing is uniform (gpu_pool events ~3.6-4.1 s for each of 24 tiles in c), so the cost is steady-state kernel work (fused GRBG calibration + cosmetic + warping + sigma-clip robust median/MAD) plus the per-tile read of all 100 frames.
2. **Registration pre-pass (stage 4)** — 26.7% of wall in c (38.9 s). Almost entirely CPU: full read (1.66 GB) + per-frame cosmetic correction (~1.72 s/frame single-threaded; the GPU is used only for the final cuFFT phase correlation, not for the green-mosaic build).
3. **Normalization pre-pass (stage 3)** — ~8 s (11.9% of b). Reads every frame at FULL resolution even though the docstring promises a 1/4-downsampled read (see anomalies).
4. **Untimed rejection scan (stage 1)** — 4.31 s serial full pass, invisible to telemetry; adds up to ~7.5% of wall in a. Without `--normalize`/`--register` this is the only pre-pass, so it is a surprising invisible cost.
5. **Setup (stage 5)** — 1.8-4.7 s of CUDA backend initialization/JIT (+ tile-grid math); cold-start varies run to run.
6. Minor: per-band `result_map.flush()` and per-tile checkpoint writes are small; final FITS write ~0.2 s included in `done`.

## 6. Data-flow anomalies found

- **A1. `_estimate_frame_normalization` reads full frames, not 1/4-downsampled.** Docstring: "over a 1/4 downsampled read of the entire frame"; implementation `_read_tile(path, 0, shape[0])` then `np.median`/MAD over every pixel of every channel. Measured 8.18 s / 1.66 GB. A strided (every 4th row/col) read would cut both traffic and compute ~16x (~0.5-0.8 s).
- **A2. Three serial full-frame passes before any tile work** (rejection scan -> normalize -> registration). They are independent full reads of the same 1.66 GB; only normalize/auto-weight are overlapped by design (P1.4 comment). Rejection scan could be fused with the normalize pass (same strided read, single pass), saving ~4 s + one full read in every run.
- **A3. `calibrate_batch_device` is defined but unused in `fits_stack.py`.** The cfa-split batched CUDA path calls `backend.calibrate_batch(...)` (returns host array, D2H) and immediately feeds `_cosmetic_gpu_batch(...)` which re-uploads (H2D) the same batch — one redundant round-trip per batch per tile. `calibrate_batch_device` + `_cosmetic_gpu_batch_core` would keep the batch on-device and eliminate it.
- **A4. Per-frame host-side normalization copy:** `_apply_frame_normalization` does `np.asarray(tile, dtype=np.float32).copy()` per aligned tile (redundant copy after cast) on the CPU for every frame of every tile. In run c that is 100 x 24 x ~2.3 MiB = ~5.5 GB of extra copy traffic. Could be folded into the GPU batch or applied during accumulation.
- **A5. `_cached_read_tile` 1 GiB LRU (global) is keyed on exact (path, region) and is only used by the cfa-split batched path; for non-overlapping tile bands it never hits (verified conceptually: identity source regions are disjoint bands). It adds lock overhead without saving reads in the common cases.
- **A6. Per-frame GPU round-trips only exist in the generic fallback `prepare` path** (`_prepare_aligned_tile`): when the fused/batched conditions are not met (workers=1, similarity model, `--reject-saturated`, mixed patterns, small frames), each frame per tile does: `calibrate_frame` H2D+D2H, CPU cosmetic, CPU debayer, `remap_rgb` H2D+D2H — 2 round-trips/frame/tile (~9.3 MiB PCIe per 90-row RGB tile x 100 frames = 0.9 GB/tile). The fused path avoids this; worth noting the fallback is still hot for non-CUDA or special-flag users.
- **A7. Duplicate `np.stack` copies** are only the unavoidable batch-materialization ones in `TileStacker.run` (mean/robust) and the batched paths — no gratuitous copies found beyond A4.
- **A8. Telemetry gap** (correctness-of-reporting risk): rejection scan, pattern/metadata header opens, and phase-2 work are untimed; `done.elapsed_s` is tile work only, so users summing `phases + done` under-count wall time by ~4.5 s + setup of the scan.

## 7. Top-5 optimization suggestions (estimated impact on c-class / 100-frame runs)

| # | Change | Where | Estimated impact |
|---|--------|-------|------------------|
| 1 | Make `_estimate_frame_normalization` actually read 1/4-downsampled (strided read, as done in `_frame_rejection_reason`) | `fits_stack.py::_estimate_frame_normalization` | `phase_normalize_s` ~8 s -> ~0.7 s; saves ~7 s (5% of c, 11% of b) |
| 2 | Fuse the rejection scan into the normalize pass (one strided full read provides both black/corrupt detection and loc/scale stats) | `stack_fits` pre-dispatch block | saves one 1.66 GB pass + 4.3 s serial scan; ~3-7.5% wall |
| 3 | Move cosmetic correction of the registration pre-pass onto the GPU (reuse `cosmetic_gpu`/`_cosmetic_gpu_batch_core`) or parallelize it with the tile loop | `_estimate_registrations::read_green` | registration 38.9 s -> ~15-20 s; ~13-16% wall in c |
| 4 | Use `calibrate_batch_device` + `_cosmetic_gpu_batch_core` in the cfa-split batched path to keep batches on-device | `aligned_frame_tiles` cfa-split branch | removes one H2D/D2H round-trip per batch per tile (~2 x 5.3 MiB x batches x 6 tiles in a); small direct transfer saving, removes sync latency, simplifies code |
| 5 | Drop the redundant `.copy()` in `_apply_frame_normalization` and apply normalization inside the GPU batch (pass coefficients into `fused_grbg_batch`/`calibrate_batch`), or during accumulation | `fits_stack.py::_apply_frame_normalization`, `backends.py` | removes ~5.5 GB CPU copy traffic per run (c); ~2-4% wall plus cleaner host/device split |

Further-out (design-level): overlap tile processing with the next tile's reads (double buffering), and consider caching aligned frame tiles from the registration pre-pass for small stacks.

## 8. Correctness-risk observations

- **Normalize fallback seam risk:** when `_estimate_frame_normalization` returns None (reference frame degenerate), the stack silently falls back to per-tile statistics (`_normalize_aligned_tiles`) which the code itself documents as a grid-seam source; only a stderr notice is printed. A run where the first frame is degenerate gets seams without failing.
- **Per-frame normalization coefficients are scalar per mosaic channel** and are broadcast across all 3 super-pixel planes for `--cfa-split` (locations/scales from the raw mosaic, applied identically to R/G/B). Fine for global sky background, but not per-plane.
- **Registration `dx/dy` reporting units:** `_estimate_registrations` scales the translational part by 2 into the full-resolution source map but logs `estimate.dx/dy` in superpixel units (header REG cards use the same estimate fields). Not a data-flow bug, but a units trap for consumers of the header/telemetry.
- **`done.elapsed_s` misnamed if read as total wall** — it excludes all pre-dispatch work (see A8); any future perf telemetry should add a phase for the rejection scan and a total-wall field.
- No OOM fallback occurred in the three runs; `--tile-mb 64` with 7 GiB free VRAM kept the pool at ~119 MiB per tile, so tile sizing is well below GPU headroom.

## 9. Reproducibility

```
PYTHONPATH=src py -3.13 -m astrostack.cli stack <frames> <out> \
  --cfa-split --tile-mb 64 --workers 31 --overwrite            # (a)
# (b) same + --normalize addscale
# (c) --register-grbg --cfa-pattern GRBG --registration-model translation \
#      --combine sigma-clip --normalize addscale --tile-mb 64 --workers 31 --overwrite
```
Telemetry: `.astrostack-telemetry.jsonl` in the output directory (one JSON line per event: `phases`, `dispatch`, `gpu_pool`, `done`).
