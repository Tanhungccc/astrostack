# Card 49 — a decimated device probe as the fused route's registration gate (N-48b)

Status: **implemented and verified end-to-end** (fused master now equals the
tiled master, §12) · Date: 2026-11-16 · Predecessors: card 48
(measurement of the arbiter), card 48b (gate in production, fused excluded)
Evidence: `49_fused_probe_evidence.json` (this directory) ·
Probe: `scripts/probe_fused_gate_probe_20261116.py` (read-only)

---

## 1. Problem

Card 48b put the star-support gate on every route that produces a
`translation` shift **except the fused device engine**, because the gate as
written needs the superpixel green plane on the host:

* tiled CPU — the plane is already host-side, gate is free;
* tiled GPU batch — `prepare_registration_luminance` already downloads it;
* drizzle v2 — pre-pass runs on the host;
* **fused** — pixels are uploaded once and never come back. Downloading the
  plane per frame to arbitrate is exactly the cost the fused engine exists to
  avoid, so card 48b shipped `warn_fused_gate_not_applied()` +
  `REGGATE=NOT_APPLIED` instead of pretending.

The measured consequence of that gap (card 48 §12): on the synthetic collapse
vector the fused master reaches peak/sky 2.27 with **0** star peaks, i.e. the
card-48 bug in full. So this is the last uncovered path, and it is the fast one,
so it gets used.

## 2. Question this card answers

Not "should the fused route be gated" (yes) but:

> **How much of the plane does the arbitration actually need?** If a coarse
> device-side probe suffices to *decide*, the fused route can be gated for a
> fraction of the download — and, crucially, without changing the answer the
> tiled route gives for the same frames (doctrine #7: one algorithm, one result).

Three sub-questions, each measured on real frames before any code:

* **Q1 — decision quality.** Does a decimated probe keep the card-48 class
  separation (good pairs vs collapsed pairs)?
* **Q2 — answer quality.** If the probe decides "this shift is unplaceable",
  is the probe's own *replacement* shift good enough to stack with?
* **Q3 — cost.** Bytes crossing PCIe and wall time per frame, versus the native
  arbitration.

## 3. Method

Input chain identical to card 48 (and to `fits_stack`): `_read_image` →
`convert_pattern_to_grbg` → `cosmetic_correction(sigma=8.0, warm_fraction=0.0)`
→ `grbg_green_superpixels`. The accepted answer fed to the gate is
`cfa.estimate_translation_hierarchical` — the same collapse-producing estimator
the CPU route runs, so a "failure" here is a real production failure.

Two probe families, three decimation factors, four tolerances, all compared
against the **native superpixel arbitration** (card 48's validated answer):

| family | construction | rationale |
|---|---|---|
| `boxmean` | `plane[:h//s*s, :w//s*s].reshape(h//s,s,w//s,s).mean(axis=(1,3))` | what a device block-reduction does; flux-conserving, no aliasing |
| `stride` | `plane[::s,::s]` | the tempting one-pixel-slice shortcut; sampled, not averaged |

Units are handled explicitly (`1 superpixel = 2 full-res px`, so a probe with
factor `s` has `1 probe unit = 2s full-res px`); tolerances are stated in
**full-resolution pixels** and divided by `2s` before reaching the gate, which
always works in the units of the plane it is handed.

77 frame pairs, 5 field/stride configurations — deliberately spanning both
classes:

| run | field | stride | pairs | native (baseline) verdicts |
|---|---|---|---|---|
| `helix825_s25` | NGC 7293 LP, 825-frame session | 25 (~5 min) | 16 | 15 `override`, 1 `ok` |
| `helix825_s50` | same | 50 (~10 min) | 16 | 9 `override`, 7 `unreliable` |
| `helix_consec` | NGC 7293 LP (50-frame set) | 1 | 20 | 20 `ok` |
| `m45_s20` | M 45 | 20 | 11 | 11 `ok` |
| `ngc7023_s20` | NGC 7023 | 20 | 14 | 14 `ok` |

"Flagged" = native accepted support < `s_min` (0.25) → 31 pairs; "good" = the
other 46. Dangerous directions are counted separately:

* **miss** — probe says `ok` while native flags it → the gate silently stops
  protecting the master (what card 48 was about);
* **false alarm** — probe flags while native says `ok` → a perfectly placed
  frame gets culled.

## 4. Measurements

### Q1 decision quality (boxmean, the family that survived)

| probe | tol (full-res px) | good-pair accepted support | flagged-pair accepted support | misses | false alarms | state flips vs native |
|---|---|---|---|---|---|---|
| **s=2** | **4** | **0.611 … 1.000** | **0.000 … 0.052** | **0/31** | **0/46** | 2/77 |
| s=2 | 6 | 0.733 … 1.000 | 0.000 … 0.146 | 0/31 | 0/46 | 7/77 |
| s=4 | 6 | 0.538 … 0.970 | 0.000 … 0.190 | 0/31 | 0/46 | 5/77 |
| s=4 | 4 | — | — | 0/31 | **1** (NGC 7023 `ok`→`unreliable`) | — |
| s=8 | ≤6 | — | — | 0 | many (`unreliable` everywhere) | ≥15/16 |
| stride s=2 | 4 | — | — | 0 | 5/16 (Helix s25) | — |
| stride s=4 | any | — | — | — | — | 14–16/16 |
| stride s=8 | any | — | — | — | — | all `unmeasured` (4 stars left) |

Readings:

* **The decision survives decimation by 2 with a 12× margin** (0.611 vs 0.052),
  i.e. the same 54× order-of-magnitude separation card 48 measured natively is
  not a delicate property of the full plane.
* **`stride` is rejected outright.** Sampling instead of averaging destroys the
  detections it depends on: the same reference frame yields 120 centroids
  natively, 88 under `boxmean` s=4, but **34** under `stride` s=4 and **4** under
  `stride` s=8 (`unmeasured` → the gate abstains, which is no gate).
* **Loose tolerances move the state labels, not the decision.** s=2 tol=6 keeps
  zero misses but flips 7 states versus native (mostly `unreliable`→`override`).
  Under the design in §5 that costs nothing, but tol=4 is the tighter, cheaper
  choice and is what is kept.
* tol must never be *tight*: s=4/tol=4 produced a false alarm on the sparse
  NGC 7023 field, and s=2/tol=2 mislabelled 11/16 Helix pairs.

### Q2 answer quality — the probe may **not** supply the shift

`max|Δ|` between the probe's replacement shift and the native one (full-res px):

| probe | tol 4 | tol 6 | tol 8 |
|---|---|---|---|
| s=2 | 2.8 | 4.5 | 4.5 |
| s=4 | 2.2 | 5.5 (7.5 on s50) | 4.4 |

A 3–7 px disagreement against the native answer is a visible registration error
on these PSFs (FWHM ≈ 3 px), and it would make the fused master differ from the
tiled master on the same frames — a parity break of exactly the kind doctrine #7
forbids. **Conclusion: the probe is a veto, not an estimator.**

### Q3 cost

| configuration | bytes/frame over PCIe | gate ms/frame (median) |
|---|---|---|
| native superpixel plane (current tiled-GPU gate) | 8.3 MB (1080×1920 f32) | 100 ms (max 571 ms over 77 pairs) |
| **s=2 `boxmean` probe** | **2.1 MB (4× less)** | **15 ms clean fields, 78–110 ms when it must score candidates** |
| s=4 `boxmean` probe | 0.5 MB (16× less) | 4–23 ms |

(NGC 7023's smaller frames scale everything by 4; the ratios hold.)

## 5. Decision — two-stage gate for the fused route

```
stage 1 (always)   probe = blockmean(plane, s=2)         2.1 MB/frame, ~15-110 ms
                   verdict = arbitrate(probe_ref, probe_mov, shift/2, tol_px=2)
                   # tol_px=2 probe units = 4 full-res px
                   if verdict.state in ("ok",):  accept the device shift unchanged
stage 2 (rare)     verdict.state in ("override", "unreliable", "unmeasured")
                   → download the FULL superpixel plane for that frame
                   → arbitrate natively (scale=2.0, tol_px=2.0) — the identical
                     call the tiled route makes, so the replacement shift and the
                     cull decision match engine-for-engine
```

* **Parity is structural, not hoped for:** the pixel-affecting answer always
  comes from the native arbitration. The probe only decides whether to pay for
  it. Measured: 0 misses in 31 flagged pairs, so nothing that native would flag
  is waved through; 0 false alarms in 46 good pairs, so nothing that native
  would place gets culled or pays stage 2 unnecessarily.
* `unmeasured` escalates too. A probe that cannot find stars is not evidence
  that the *plane* cannot; escalating means a star-poor field costs the native
  path instead of silently skipping the gate (no-silent-fallback rule, doctrine
  #5).
* Worst case (every frame flagged, as in `helix825_s25`) costs the native
  arbitration **plus** 2.1 MB/frame — bounded at ~1.25× the tiled-GPU gate. Best
  case (a normal session of consecutive frames, `helix_consec`) costs 2.1 MB and
  ~15 ms/frame and never downloads a plane. Since the fused route's failures are
  session-scale (card 48), typical runs sit near the cheap end.
* Rejected alternatives: (i) gate nothing (status quo, 0-star masters); (ii) let
  the probe choose the replacement shift (Q2: 3–7 px engine drift); (iii)
  device-side centroids (a new CUDA detector + clustering kernel to save
  6 MB/frame that PCIe already moves faster than the phase correlation itself —
  revisit only if a fused run is measured to be PCIe-bound); (iv) `stride`
  slicing (Q1: kills the detections).

## 6. Parameters and their sources

| parameter | value | source |
|---|---|---|
| `probe_scale` (s) | 2 | §4 Q1: 12× class margin, 0 misses/0 false alarms over 77 pairs; s=4 halves the margin (2.8×) and its extra saving is not the bottleneck |
| probe `tol_px` | 2 probe units = **4 full-res px** | §4 Q1: tol 2 mislabels 11/16, tol 6 costs 7 state flips and a looser residual ceiling; 4 is the tightest with zero errors |
| family | `boxmean` | §4 Q1: `stride` loses 72 % (s=4) to 97 % (s=8) of the centroids |
| `s_min`, `s_ok`, `r_max_px`, `max_stars`, `k_sigma`, `min_stars` | unchanged from card 48b | the same gate, just fed a coarser plane; re-tuning them here would confound the comparison |
| escalation states | `override`, `unreliable`, `unmeasured` | §5 rationale (doctrine #5) |

## 7. File map

| file | change |
|---|---|
| `src/astrostack/registration/support.py` | `blockmean_probe(plane, s)` (pure, xp-agnostic) + `probe_gate(...)` implementing stage 1 and telling the caller whether to escalate |
| `src/astrostack/stacking/fused_gpu.py` | call `probe_gate` on the device `lum` batch after `_registration_shifts`, escalate per flagged frame, stamp `REGGATE=PROBE|NATIVE`, tally into telemetry |
| `scripts/probe_fused_gate_probe_20261116.py` | the measurement itself (read-only, kept for re-runs) |
| `tests/test_registration_support.py` | probe-gate unit tests + the fused A/B |

## 8. Test plan (parity contract)

Implemented in `tests/test_registration_support.py` (29 tests). The fused
helpers take the `cp` module as an argument, so NumPy stands in and the whole
contract runs **without a GPU** — deliberate, because GPU coverage that skips
itself when another process holds the card is how S23 (§12.1) shipped.

1. `blockmean_probe` on a known integer pattern → exact expected block sums
   (formula pinned, xp-agnostic: same result for `np` and `cp`).
2. Stage-1 agreement: on the card-48 synthetic collapse vector, probe decides
   `override` (never `ok`) and escalation reproduces the *same* replacement
   shift the tiled gate produces (bit-for-bit `dx/dy`), i.e. engine parity.
3. Clean synthetic field: probe says `ok`, **no** full-plane download is
   requested (assert the download hook is never called) — this pins the whole
   economic point of the card.
4. Star-poor probe (`unmeasured`) → escalation requested, not silent abstention.
5. Device/host parity of the probe itself: `blockmean_probe` on `cp.asarray(x)`
   equals `blockmean_probe(x)` within 1e-6, and `arbitrate` on the two agrees in
   state and support for the synthetic vectors.
6. Header/telemetry: `REGGATE` value + `registration_support` event carry
   `route="probe"` and the escalation count; `REGMETH` gains `+SUPPORT` exactly
   when a shift was replaced.

## 9. Performance budget

Stage 1 must stay under 120 ms/frame and 2.5 MB/frame (§4 Q3 measured 15–110 ms,
2.1 MB). Gate total (stage 1 + escalation on the collapse-heavy Helix vector)
must stay under 1.25× the tiled-GPU native gate. Measure with
`--engine fused` on ≥16 frames before/after; regression >5 % against the
no-gate fused baseline ⇒ reject (doctrine #8).

Measured stage 1 alone on healthy fields: 15 ms (consecutive Helix) to 30 ms
(M 45) at 2.1 MB/frame, inside the budget. §12 runs the real route but on 6
frames, not the ≥16 the budget names — the wall-clock gate for a full session
remains open (recorded as N-49a).

## 10. Fallback

None silent. If `ASTROSTACK_REG_GATE=off`, the fused route keeps today's
behaviour with the one loud notice. If the device plane cannot be reduced (no
CuPy, odd shapes), the run uses the native single-stage gate and says so in the
notice; it never skips the gate because the fast path was unavailable.

Position in the project (user directive, 2026-11-16): the app is in the
**make it work → make it right** phase, so the CPU route is the contract and
the GPU route is the later speed-up.  Concretely: the arbitration itself is host
NumPy code shared by every engine; `--engine auto` on a machine without CUDA goes
to tiled rather than refusing; all 77 card-49 decision pairs were measured on
CPU; and the 30 gate tests run without a GPU.  What remains GPU-only (the
≥16-frame fused acceptance, `test_fused_warp_parity.py`) is deferred, not
dropped — it costs throughput, never correctness.

## 11. Reproduce

```
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_fused_gate_probe_20261116.py \
    --name helix825_s25 --stride 25 --max-pairs 16 \
    --frames "D:/Users/LENOVO/Downloads/NGC 7293_sub-20261029T203715Z-1-007/NGC 7293_sub/*.fit" \
    --scales 2,4,8 --families boxmean,stride --tols 2,4,6,8 --json <out>.json
```

Runs used for §4: `--stride 25/50` on the 825-frame Helix set, `--stride 1` on
`bench_siril/in/Light_NGC 7293_10.0s_LP_*.fit`, `--stride 20` on the M 45 and
NGC 7023 sets. Merged evidence: `49_fused_probe_evidence.json`.

## 12. End-to-end verification on real frames (2026-11-16)

Vector: 6 frames out of the 825-frame NGC 7293 LP session at indices 0, 25, 50,
75, 100, 125 (stride 25 ≈ 5 min baselines), 3840×2160 mosaic. Commands: the same
stack with `--engine fused` (gate default), `--engine fused` with
`ASTROSTACK_REG_GATE=off`, and `--engine tiled` as the parity reference.

| run | `REGMETH` | `REGGATE` | peak/sky | >10·MAD maxima |
|---|---|---|---|---|
| fused, gate on | `PHASE+SUPPORT` | **`PROBE+SUPPORT`** | **9.02** | 142 |
| fused, `REG_GATE=off` | `PHASE` | `OFF` | 5.56 | 157 |
| tiled, gate on | `PHASE+SUPPORT` | — | **9.02** | 142 |

Gate line printed by the run: `fused registration gate (card 49): scored=5
probe_ok=1 escalated=4 override=4 unreliable=0 unmeasured=0 downloaded=43.5 MB
gate=2.73 s`.  The same facts went to the audit log, alongside the untouched
tiled-route event:

```json
{"event": "registration_support", "ok": 1, "override": 4}
{"event": "registration_support", "route": "fused", "probe_scale": 2, "scored": 5,
 "probe_ok": 1, "probe_override": 4, "escalated": 4, "override": 4,
 "bytes": 43545600, "ms": 2729}
```

**Cross-engine parity, which is the whole point of §5's two-stage shape:**

| pair | median \|Δ\| | p99 \|Δ\| | corr |
|---|---|---|---|
| fused-on vs tiled | **0.000 ADU** | **0.00 ADU** | 0.99999 |
| fused-off vs tiled | 22.1 ADU | 94.4 ADU | 0.316 |

Every escalated frame reproduced the tiled gate's answer to the digit: `star_map
(30.85, 10.99)` at 79 % / residual 0.76 px, `mode (17.37, −20.37)` at 77 % /
1.01 px, `star_map (−7.30, 0.08)` at 73 % / 0.87 px, `mode (13.55, 2.78)` at
59 % / 1.15 px. Provenance landed as designed: `REGMETH=PHASE+SUPPORT`,
`REGGATE=PROBE+SUPPORT`, and per-frame
`HISTORY REG 0002 support=0.792 state=override (fused probe escalated to native
arbitration, card 49)`.

The 43.5 MB is the *worst* case this vector provokes (5 probes = 10.5 MB plus 4
full planes = 33.2 MB); a healthy session pays only the 2.1 MB/frame probe, which
is why §5 accepts the two-stage shape instead of claiming a uniform saving.

### 12.1 The bug this verification found (S23)

The tiled GPU run crashed before any comparison was possible:
`CudaBackend.add_frame_batch_device` → `add_frame_batch` → `staged_upload` →
`np.ascontiguousarray(cupy_array)` → `TypeError: Implicit conversion to a NumPy
array is not allowed`. R1 (commit `4a275d6`, pinned-staging pool) had replaced
the `cp.asarray` passthrough those card-39 device twins depended on, killing
every tiled-GPU device-warp stack (mean *and* sigma-clip moments). It shipped
because the only test covering those twins — `tests/test_fused_warp_parity.py` —
skips itself while another process holds the GPU (here: `steam.exe`). Fixed in
`gpu/staging.py`: a device array is returned after the same dtype cast, never
touched by NumPy. Pinned by `tests/test_staged_upload_device_passthrough.py`,
which runs against a stub `cp` so a busy GPU cannot hide the regression again.

Lesson for the vault (S23): a route whose coverage is conditional on the
environment is an uncovered route; keep a CPU-only pin beside any GPU-only test
that gates production code.
