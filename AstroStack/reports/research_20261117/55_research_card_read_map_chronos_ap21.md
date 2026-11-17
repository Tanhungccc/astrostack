# Card 55 — the read map: what Chronos has to fix, measured before designing (AP-21)

Date: 2026-11-17 · Status: **measurement + increment plan; no engine change yet**
Runtime: `py -3.13`, CPU (deterministic), `workers=1`, `tile_mb=64` · Roadmap: **AP-21**
Governing laws: F51 / Chronos **Đ1–Đ4**, lessons **S27** (tile-invariance), **S29**
(cached artefacts must prove their inputs) · Data: `bench_siril/in` (Helix LP, 10 s,
3840×2160 GRBG, 16,6 MB/frame on disk)

---

## 1. Why measure first

AP-21's whole premise is Đ4 — *"one frame is read once, every statistic rides the
same stream"*.  The repo already had a partial figure for it ("pre-stack screening
re-reads every frame = 42 % of a 12-frame fused run", `docs/21_ADR_ENGINE_DEFAULT.md`).
Before designing a data-flow layer on top of a 6 000-line engine, the reads have to
be **enumerated per call site**, not estimated from one headline percentage.

Tool: `scripts/probe_frame_read_multiplicity_20261117.py` — wraps
`fits_stack._read_tile` (the tiled engine's pixel entry point), attributes every
read to its internal call site, and reports bytes moved against bytes on disk.

Three measurement hygiene rules the first version violated, each of which produced a
wrong answer.  Recorded because they are the repeatable kind:

| violation | what it produced | the rule now in the file |
|---|---|---|
| reusing one output dir per case | the second run hit the **registration cache** and reported equalise as **−36 % faster** — pure cache reuse, not I/O | every run gets its own `tempfile.mkdtemp()` |
| blocked repeats (all-A then all-B) | 24,2 s cold first run inside the median; the A/B delta was dominated by warm-up | **interleaved** A/B repeats, median of each |
| skipping `fits_stack.py` frames while walking the stack to find the caller | every read attributed to `?` — a useless map, because that file is where the call sites live | skip only the wrapper itself |

Also honoured: scratch under `TMPDIR=D:/tapcode/AstroStack/.zzscratch` — **C: is
nearly full** on this machine (flagged by a peer agent; my own earlier probes wrote
masters and `bench50/` dirs into `%TEMP%`, which is C:).

## 2. The read map (deterministic: identical across 3 repeats)

**4 frames, equalise off — 12 reads/frame, 399,8 MB moved = 6,0× the bytes on disk:**

| call site | reads/frame | what it is for |
|---|---|---|
| `_prepare_aligned_tile` (via `prepare`, fits_stack.py:3985) | **9** | the aligned-tile producer: the source window (with warp margin) for each output tile |
| `_frame_rejection_reason` (fits_stack.py:2897) | **2** | pre-stack screening / auto-exclusion — the known Đ4 violation |
| `_read_image` (fits_stack.py:102) | **1** | the first frame / reference load |

**1 frame, same settings — 6 reads = 3,0×** (`prepare` 3, `stack_fits` combine pass 2,
`_frame_cfa_gains` 1).  So the duplication is **per output tile plus per statistic**,
and it *grows* with the frame count (screening is group-based): 3,0× at n=1 → 6,0× at
n=4.  The bytes-per-frame moved at n=4 is 100 MB for a 16,6 MB frame.

**Equalise adds exactly one whole-frame read** (`_estimate_frame_cfa_gains`,
fits_stack.py:3117): 12 → 13 reads/frame, 6,0× → 8,0×, +33,2 MB/frame (the full
float32 mosaic materialised once per frame to compute four Bayer-class medians).

## 3. Correction to card 54 §6 (a number I can no longer reproduce)

Card 54 recorded "+92,5 ms/frame (+13,1 %)" for `equalize_cfa`, measured with CUDA on
20 frames.  This probe, CPU, interleaved and cache-isolated, measures
**21,41 s → 21,34 s (−0,3 %)**: the extra 33 MB/frame is served from the OS page cache
and costs no wall time here.  Both numbers are honest for their conditions, but only
one generalises, so the claim is restated:

* **The architectural cost is real and independent of timing**: one redundant
  whole-frame read per frame (Đ4) *and* a ~33 MB float32 allocation inside an
  out-of-core pipeline, which bypasses the Đ1 RAM budget.  On a machine whose page
  cache cannot hold the session (the actual target case: 50–800 frames), the same
  read is I/O, not cache.
* **The wall-time cost is condition-dependent**: measured +13 % on CUDA/20 frames,
  −0,3 % on CPU/4 frames.  It must not be quoted as a constant, and AP-21's gate is
  expressed in **reads/frame**, which are.

## 4. Increment plan (each lands alone, each has its own gate)

Nothing here is a rewrite of `fits_stack`.  Ordered by (bytes saved)/(risk):

| # | Increment | Law | Saves | Gate |
|---|---|---|---|---|
| **C1** | **Screening rides the combine stream** — `_frame_rejection_reason` currently opens the frame twice; its statistics must be accumulated from the tiles the producer already reads. | Đ4 | **2 of 12** reads/frame (the 42 % figure in `21_ADR_ENGINE_DEFAULT.md` is this) | `max \|Δ\| = 0` vs today on the same frames (pure I/O re-plumbing must not move a pixel); reads/frame measured by the probe |
| **C2** | **CFA gains from the strided read** — reuse the `read_tile_strided` pattern `_frame_stats` already uses instead of materialising the mosaic; class medians need both row parities, so two 1/4-height strided reads replace one full read. | Đ4, Đ1 | 1 full-frame read **and** the 33 MB transient | class medians within a measured tolerance of the whole-frame ones (report the actual ΔE/fwhm matrix, not just the gains) |
| **C3** | **Bounded tile queue sized by the RAM budget** (Đ1) + **backpressure** (Đ2): today the producer's cost is invisible; the queue depth must come from the budget, and a slow combine must stop the reader. | Đ1, Đ2 | peak RAM | RAM ceiling measured per `tile_mb`; output bit-identical |
| **C4** | **Tile-invariance before tile size becomes a knob** — the S27 defect (1503 differing px, max 548 ADU between 1-tile and 6-tile runs, median 0.000). AP-21's own gate: a RAM-budget tile size must not change pixels, or the border policy must be explicit and measured. | correctness | — | the inverted tripwire `test_tile_geometry_changes_pixels_tripwire_for_S27` flips to `max \|Δ\| = 0` |
| **C5** | **Conditional WCS bootstrap** — the fixed ~6,6 s of the 50-frame CLI wall time (measured in `21_ADR_ENGINE_DEFAULT.md:92`). | Đ3 | fixed overhead | 50-frame wall toward the 1,9–3 s target |

**C4 is the ordering constraint, not the last item.**  C1/C3 change *when* and *in
what chunks* pixels are read; on an engine that is not tile-invariant, that is exactly
the class of change that silently moves star cores (S27 measured max 548 ADU with
median 0.000 — a median-only parity gate would have called it "no regression").  So
either C4 lands first, or C1/C3 must be gated by `max |Δ| = 0`, which is what the
table above already says.  The card-54 lead is recorded for whoever picks C4 up:
turning `equalize_cfa` on collapsed the 1-tile vs 6-tile max |Δ| from **1973,6 → 1,85
ADU** on the S27 fixture, so whatever the gains pass touches is entangled with the
order dependence — the obvious explanation ("`addscale` estimates its statistics
per tile") was checked and is **false**: `_frame_stats` reads the whole frame strided.

## 5. What is explicitly NOT in this card

* No data-flow layer has been created yet, and no module is named "Chronos" in
  `src/`.  Per F51 the name belongs to the layer once it exists — naming working code
  for cosmetics is forbidden, and so is writing a framework before the first
  measurable increment.
* **zephyr** (`src/zephyr/`) is an independent upgrade track (user directive
  2026-11-17) and two council reviewers are working on it read-only in
  `.zscratch/council/`.  Nothing in AP-21 imports it, wires it into the production
  pipeline, or edits it; my scratch is `.zzscratch/` to stay out of their way.

## 6. Reproduce

```
TMPDIR=D:/tapcode/AstroStack/.zzscratch PYTHONPATH=src PYTHONUTF8=1 py -3.13 \
  scripts/probe_frame_read_multiplicity_20261117.py "bench_siril/in/*.fit" 4 3
```
