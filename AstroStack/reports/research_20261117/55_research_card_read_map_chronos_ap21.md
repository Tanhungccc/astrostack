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

---

# 7. C1 ATTEMPTED, MEASURED, REVERTED — and the law it produced

I implemented C1 (integer HDU ⇒ skip the provably-dead finite count; sample
strided instead of traversing) and measured it before shipping.  It was **not
faster**, so it is not in the engine.  What it bought is a design constraint that
no amount of reading the code would have given me.

## 7.1 What was built (and is now reverted)

* `_frame_is_integer_hdu(path)` — header-only BITPIX probe (0,55 ms).
* Integer, non-RGB frames took a fast path: no finite count (provably unable to
  fire — an integer FITS cannot encode NaN) and a single `read_tile_strided` at
  the sampling stride instead of band reads.
* Float/RGB inputs kept the exact old path (the guard's NaN coverage test is real
  there — lesson S22).

Verdict parity was established first (oracle re-implementation of the old rule in
`tests/test_frame_rejection_parity.py`), and pixel parity was strong: **max |Δ| = 0.0
over 24 883 200 samples** on 4 real frames between the two branches, and the
all-black frame was still rejected end to end on both.

## 7.2 The measurement that killed it

| what | value |
|---|---|
| screening pixel I/O | **1.00 → 0.25 frame-equivalents** (bytes down 4×) |
| total per frame | **3.01 → 2.26 eq** |
| wall, 8 frames, **interleaved pairs × 4** | fast **34.39 s** vs exact **33.55 s** → **+2.5 % (106 ms/frame) SLOWER** |
| run-to-run spread | 31.77 – 37.19 s, i.e. **larger than the effect** |
| micro-benchmark, same file | sequential 8.29 Mpx **24.5 ms** · strided 2.07 Mpx (¼) **33.7 ms = 1.38× slower** · strided 0.92 Mpx (¹⁄₉) 18.9 ms |

**The law: reading fewer pixels is not reading cheaper.**  A strided read trades one
sequential traversal for many seeks; below ~1/9 of the pixels it wins, between 1/4
and full it *loses*, even with the page cache warm.  This is why my first blocked
run even reported "+8.5 % slower" — the interleaved discipline in §1 was what turned
a wrong-looking number into a defensible one, and it also caught me breaking my own
rule #2 in the process.

## 7.3 What this changes about AP-21

* **C1 as specified is dead.**  Replaced by **C1b: fold the guard's statistics into
  the traversal that must read the frame anyway** — the registration pre-pass
  (`read_green` reads the whole frame sequentially, then cosmetic, then the green
  superpixels).  That removes a **whole traversal** (3.01 → ~2.0 eq) instead of
  re-sampling one, and stays contiguous.  Constraint inherited from this experiment:
  any statistic added to a pass must ride **the same contiguous read**; adding a
  strided sampler is how you end up with less I/O and less speed.
* The ordering problem C1b must solve is real and is now written down: today the
  rejection **precedes** registration, and the reference frame is the first *kept*
  frame.  Merging the two passes must preserve both, or a garbage frame can become
  the reference and every shift is measured against it.
* **C2 needs re-examination under the same lens.**  It was "estimate CFA gains from
  a strided read instead of the whole frame" — after §7.2, a strided ¼-sample is
  *slower* than the full read it replaces, so C2 is only worth doing if the gains
  ride the screening or registration traversal (i.e. merge, don't re-sample).
* Kept from the attempt: the dtype proof (integer HDU ⇒ no NaN possible) and the
  sampler's site-exactness test, both now pinned in
  `tests/test_frame_rejection_parity.py`, which is green on the reverted engine and
  is the safety net C1b will build on.

## 7.4 Bookkeeping

Engine state after the revert = HEAD (`fits_stack.py` untouched).  The five tests
are the only addition to `src|tests` from this experiment, and the numbers above are
reproducible with `scripts/probe_frame_read_multiplicity_20261117.py` plus the
micro-benchmark in this file's §7.2 table.

## 7.5 The measuring instrument was wrong too, twice

Both of these were caught by the numbers not adding up, which is the only reason
they are worth recording rather than fixing silently:

* the probe's first version divided **bytes** by a **pixel** count when converting to
  frame-equivalents, so every call site printed `0.00 eq` while the grand total was
  right — a table that contradicts its own sum.  Fixed: `site_bytes` is keyed by call
  site and the divisor is `frame_eq * 4 * frames * repeats`.
* the same first version reported `12 reads/frame = 6.0x the bytes on disk` as if that
  were 12 traversals.  It is **3.01 frame-equivalents**; the factor-2 gap is simply
  uint16 on disk vs float32 in memory, and the factor-4 gap is that a *call* is not a
  *traversal* (the combine pass makes 9 calls that together move ~1 frame).  §2 of this
  card now reads in frame-equivalents, and the probe prints both units with the
  distinction spelled out, because "reads/frame" invited exactly the wrong reading.
* **and the probe could not see other modules' bindings** (found 2026-11-17 while
  designing C1b, card 56 §1): it wrapped `fits_stack._read_tile` only, while the
  E25 gate pass (`quality/auto_exclusion.py:_frame_stat`) imports `read_tile`
  straight from `fits_io` — a different name for the same function object.  The
  gate's whole-frame read was invisible, the map said **3.01** and the truth was
  **4.01** frame-equivalents.  The probe now wraps **every** astrostack binding of
  the pixel readers, identity-based (hygiene rule 5).  Consequence for this card's
  §7.3: C1b's fold target `read_green` was chosen from that incomplete map — card 56
  re-targets the fold at the E25 pass (which §2 of this card never listed) because
  a `read_green` fold would let garbage frames reach `M*` and the normalize
  reference.  Lesson: **a monkeypatch of one module's name is not a measurement of
  the program** (Nợ S34).

The wall column now labels itself: with a run-to-run spread of 1.9–3.2 s, a −1.4 % to
−7.7 % median difference is **WITHIN NOISE — do not quote it**, and the deterministic
figures (MB and eq per frame) are the ones to cite.  Two false readings had already
come from quoting medians of blocked repeats here: −36 % (cache reuse) and +8.5 %
(cold pages).
