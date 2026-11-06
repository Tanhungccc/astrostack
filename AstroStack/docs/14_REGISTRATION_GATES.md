# 14 — Slice 2: registration gates (translation truth + canary survival)

Slice 2 pins the EXISTING registration path (`stack_fits` with
`--register-grbg` / `registration_model="translation"`, device cpu — the
hierarchical estimator `estimate_translation_hierarchical` that replaced the
Nov-5 clip-bug path) against deterministic synthetic CFA frames
(`tests/synth/frames.py` shift mode + `tests/test_firststep_registration.py`).

**Gate results (2026-11-06, `py -3.13`):**

| Gate | Criteria | Result |
|---|---|---|
| G1 registration truth | 30 frames, shift error < 0.05 px incl. 60 px drift | PASS — mean 0.0186 px, max 0.0287 px; 60 px-drift frame error 0.0285 px |
| Canary survival | 30-frame canary, faint stars, flux preserved ≥ 99% | PASS — 16/16 stars, flux ratio mean 1.0113, min 1.0050 |
| GPU parity | CPU vs CUDA estimates < 0.12 px (same frames, idle GPU) | PASS (isolated run) — worst |delta| 0.0657 px; module run skipped UNTESTED while a foreign CUDA context held the GPU |
| Determinism | two identical runs → identical estimates | PASS — per-frame REG estimates identical; FITS data sha256 identical |
| G5 cost | module < 30 s CPU | PASS — 15–25 s |

**Preview:** `reports/firststep/slice2_registration_preview.png` (registered
30-frame synthetic stack, `scripts/render_master.py` defaults: MTF stretch +
sRGB).

**Run:** `py -3.13 -m pytest tests/test_firststep_registration.py -q`

**Notes:** shift fixtures are built so the green-superpixel plane is an exact
translate (full-res subpixel CFA shifts embed a sampling-phase artifact ≈ 0.1
px that is not a registration error); the large 60 px drift case is included
as a regression for the clip-bug class. GPU parity runs strictly sequentially
and self-skips when the GPU is busy.

# 14b — Real F50 (NGC 7293) registration parity: CPU hierarchical vs GPU hierarchical

Gate for flipping GPU registration to default (the slice-7 blocker: GPU
single-scale vs CPU PHASE_HIER determinants differed). GPU path is the
hierarchical twin (`phase_translation_batch` → `_correlate_translations_hierarchical`,
commit 90f2a7c). Probe: `reports/perf_cpu_gpu/probe_f50_parity.py`
(49 moving frames, first 50 of `NGC 7293_sub-20261029T203715Z-1-007`,
2160×3840 GRBG, workers=2, idle GPU).

**Gate results (2026-11-06, `py -3.13`):**

| Gate | Criteria | Result |
|---|---|---|
| Real-F50 parity | worst \|GPU−CPU\| < 0.05 px (superpixel units) | PASS — worst 0.0000 px, mean 0.0000 px, p99 0.0000 px (49/49 frames identical to 4 dp) |
| Estimates sanity | PHASE_HIER both paths, response parity | PASS — identical response values (same DFT refinement path) |
| Determinism | two identical GPU runs → identical estimates | PASS (existing sha256 gate) |

**Benchmark (same probe, registration phase only):**

| path | wall | s/frame |
|---|---:|---:|
| CPU | 49.1 s | 1.001 |
| GPU hierarchical | 51.7 s | 1.054 |
| Speedup | — | 0.9× |

Parity is bit-close, but the GPU registration prepass is currently wall-**neutral**
(~0.9×) on real 4K frames — batch size was at the max (8, VRAM-aware), so the
cost is per-frame fixed overhead (device luminance prep incl. cosmetic at 33 MB/frame,
coarse+fine cuFFT, D2H profile download for DFT refinement), not the correlation
math. CPU hierarchical is already fast (~1 s/frame direct call; the old 16.4 s/frame
in-pipeline anomaly is not present in this path). **Decision: do NOT flip default to
GPU yet** — the speed phase must first cut GPU per-frame prep/transfer overhead
(e.g. batched device prep without per-frame host round-trips, stream overlap) and
re-measure on F50 before a default change (target ≥ 3×).
