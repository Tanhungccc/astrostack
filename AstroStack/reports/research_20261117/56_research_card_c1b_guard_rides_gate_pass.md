# Card 56 — C1b done right: the guard rides the E25 stats pass, not `read_green`

Date: 2026-11-17 · Status: **LANDED — every gate in §4 held (results §7)**
Runtime: `py -3.13`, CPU · Supersedes the C1b *plan* in card 55 §7.3 (the plan's
target pass was chosen from an incomplete read map — see §1) · Laws: Chronos
**Đ4** ("one frame is read once, every statistic rides the same stream"), **S27**
(gate = `max |Δ| = 0`), **S33** (merge into an existing contiguous pass; never
re-sample), **S29** (verify the instrument's inputs).

---

## 1. The map correction: the probe had a third blind spot (3.01 → 4.01 eq)

Card 55 §2 measured **3.01 frame-equivalents/frame** (`prepare` 1.01 +
`_read_image` 1.00 + screening 1.00). That map is wrong: the probe wraps
`fits_stack._read_tile` only, and the **E25 ramp-gate pass**
(`quality/auto_exclusion.py:_frame_stat`) imports `read_tile` **directly from
`fits_io`** — a different binding, invisible to the wrapper. Verified by
wrapping every binding and re-running (the fix is now in the probe itself,
`wrap_all_bindings` — hygiene rule 5, 2 real frames):

| pass | eq/frame | read entry | counted by card-55 probe? |
|---|---|---|---|
| black/corrupt guard (`_frame_rejection_reason`) | 1.00 | `fits_stack._read_tile` | yes |
| **E25 gate = normalize stats** (`_frame_stat`, card 41 §B.1 dedup) | **1.00** | **`auto_exclusion.read_tile`** | **no** |
| registration pre-pass (`read_green` → `_read_image`) | 1.00 | `fits_stack._read_tile` | yes |
| combine (`_prepare_aligned_tile`) | 1.01 | `fits_stack._read_tile` | yes |
| **true total** | **4.01** | | 3.01 measured |

`equalize_cfa` adds its own +1.00 (`_estimate_frame_cfa_gains`, counted).
This is the same disease as card 55 §7.5 twice over: **a monkeypatch of one
module's name does not see other modules' bindings**, and the map that names
the work must cover every binding. The fixed probe wraps each binding
separately (wrappers call the original function object, so no double count).

## 2. Why C1b must NOT fold into `read_green` (the card-55 plan is rejected)

Card 55 §7.3 chose `read_green` (the registration pre-pass) as the fold target.
Measured pipeline order in `stack_fits` says that violates invariant (1):

```
screening (5571) → --filter-* → E25 gate collect → normalize → auto-weight
                 → _estimate_registrations / read_green (6427) → combine
```

All three stages between screening and registration are **cross-frame consumers
of the kept set**: the E25 rule anchors on `M*` = median of per-frame medians;
normalize takes **the first frame in `paths` order as reference**
(`_estimate_frame_normalization`); auto-weight MAD-clamps across frames. A
guard verdict that arrives at registration time comes *after* those stages —
with a garbage frame in the set (the guard's whole purpose), the black frame
feeds `M*` and can become the normalize reference. The pinned hazard case is
session A below: `black.fit` sorts **first**, so a late verdict changes every
normalized pixel. Invariants (1) "screening before registration" and (2)
"reference = first kept frame" are exactly what a `read_green` fold breaks.

## 3. The fold that satisfies both invariants: share the E25 pass's read

The E25 pass already reads **the whole frame contiguously** per frame
(`read_tile(path, 0, H)`, then keeps a stride-4 subsample) at the right pipeline
position, and it is already the normalize stats pass (card 41 §B.1 dedup). C1b
merges the guard's statistics into **that** read:

* per frame (one `read_tile(path, 0, H)`): feed the guard's **exact** statistics
  (band-loop accumulator + band-relative `tile[::stride, ::stride]` sample sites,
  byte-for-byte the values `_frame_rejection_reason` computes today), then, only
  for guard-kept frames, compute the `FrameStat` from the same array;
* verdicts reach the splice at the same pipeline point as today → every later
  consumer sees identical lists; the reference rule (2) holds unchanged;
* registration (`read_green`) is untouched — its 1.00 eq stays (folding it would
  need the estimates before the final splice, which is §2's hazard).

Result: **4.01 → 3.01 frame-equivalents/frame**, one whole traversal removed,
every remaining traversal contiguous (S33). No statistic is re-sampled.

### Interfaces (pure core, boring plumbing)

* `fits_stack._frame_rejection_reason(path, shape, *, rgb_input=False, data=None)`
  — unchanged default behaviour (banded reads, same band/stride rule); with
  `data=` (a pre-read full frame, or the green plane for RGB) the identical
  rule runs on in-memory slices. The verdict function is **one implementation**.
* `auto_exclusion.frame_stats_from_data(path, data, shape, policy)` — the pure
  part of `_frame_stat` after the read; `_frame_stat` becomes read + delegate.
* `fits_stack._screen_frames(paths, shape, *, rgb_input, stat_policy, workers)`
  → `(rejected_frames, {path: FrameStat})`; one pooled pass at the current
  screening site. `stat_policy=None` (auto_exclude off or tiny frames) keeps the
  old serial banded screening exactly.
* RGB input is **not** merged (guard reads the green plane per band via
  `read_rgb_channel`; `read_tile` section semantics differ on 3-D HDUs — two
  reads, status quo). CFA/mono is the measured and merged path.

### Behaviour deltas that are not pixel deltas (audited)

* A frame whose read fails now dies loudly at the screening read (the guard's
  semantics) instead of *possibly* yielding NaN stats at the gate read — the
  gate docstring already said the black/corrupt reject "owns that failure".
* The gate stats no longer overlap the auto-weight pre-pass in wall time
  (P1.4); the merged pass is pooled at the top instead. Reads/frame is the
  currency (card 55 §3); wall is measured interleaved and reported.

## 4. Gate (each must hold, in this order of evidence)

1. **Pixel gate `max |Δ| = 0`**: golden master **data** sha256 captured on
   engine HEAD *before* the change, pinned in `tests/test_frame_stats_pass.py`:
   * A — black frame first + 4 good (hazard case of §2): `05b7c6cc…5574`
   * B — float frame with NaN block (finite-fraction branch): `05b7c6cc…5574`
   * C — R1 exclusion fires (12.5× M\*, mid-list): `bfd9b514…bdf8`, NFRAMES=5
   * D — same frames, `auto_exclude=False`: `bbc4cc42…bdc4`, NFRAMES=6
2. **Verdict parity**: old reader vs `data=` path over the synthetic battery
   (black / bias / constant-non-black / hot sites / NaN-heavy / RGB) — exact.
3. **FrameStat bit-parity**: `frame_stats_from_data` vs `_frame_stat` — every
   field equal on the same frames.
4. **No-reread tripwire**: `auto_exclusion._frame_stat` monkeypatched to raise
   ⇒ `stack_fits` still succeeds ⇒ the gate read is provably gone.
5. **Reads/frame** via the fixed probe: 4.01 → 3.01 (deterministic units only).
6. Wall: interleaved pairs old-vs-new, reported but NOT the gate (S33: a ~100 ms
   frame effect sits inside a 31–37 s run-to-run spread).

## 5. Out of scope (unchanged, tracked elsewhere)

`read_green`'s 1.00 eq (needs §2 to be solved first — a real re-architecture,
not an increment), `_estimate_frame_cfa_gains` +1.00 (AP-27/C2'), the strided
normalize estimator when auto_exclude is off (C2 re-examination), dark-optim
reads. C3 (bounded queue), C4 (tile-invariance), C5 (WCS bootstrap) untouched.

## 6. Reproduce

```
TMPDIR=D:/tapcode/AstroStack/.zzscratch PYTHONPATH=src PYTHONUTF8=1 py -3.13 \
  scripts/probe_frame_read_multiplicity_20261117.py "bench_siril/in/*.fit" 2 1
py -3.13 -m pytest tests/test_frame_stats_pass.py tests/test_frame_rejection_parity.py -q
```

## 7. Results (2026-11-17 — all gates held)

| gate | outcome |
|---|---|
| golden masters A/B/C/D (`max \|Δ\| = 0`) | **identical** pre/post (`05b7c6cc…`, `05b7c6cc…`, `bfd9b514…`, `bbc4cc42…`), NFRAMES 4/4/5/6 unchanged; pinned in `tests/test_frame_stats_pass.py` |
| real-data A/B, 8 Helix LP frames, registered | master data sha256 **identical** across HEAD-engine and C1b-engine: `50b873cb3abea272ee1b0b797ab5402fa5a2d97ca4c0acecdb78e4e2873c9287` (4 runs each, interleaved) |
| verdict parity (reader vs `data=`) | exact over the battery incl. RGB green-black |
| FrameStat parity (`_frame_stat` vs `frame_stats_from_data`) | field-identical (u16/f32/RGB) |
| no-reread tripwire | green (`_frame_stat` monkeypatched to raise; run succeeds) |
| reads/frame (fixed probe) | **4.01 → 3.01** eq (guard+gate merged: `_screen_frames._one` = 1.00 eq/frame); equalise-on 5.01 → 4.01 |
| wall, 4 interleaved pairs, 8 real frames | old median 73,1 s vs new 71,3 s (paired deltas +3,5 / +4,2 / −5,6 / +5,0 s) — neutral-to-better, **inside** the 68,6–76,0 s spread; informative only (S33) |
| full suite | 1832 passed / 23 skipped; the single failure is **unrelated and pre-existing**: `test_perf_60x60_under_budget` (2 s wall budget, measured 1,84–2,10 s on BOTH the HEAD engine and this one while peer jobs load the machine — a load flake in `celestial/plate_solving`, a module this change never touches) |

Two test seams moved with the architecture, contracts preserved:
`test_auto_exclusion.py::test_all_frames_ramping_raises_stack_error` now injects
its NaN stats at `frame_stats_from_data` (the fold deleted the
`collect_ramp_stats` call), and
`test_parallel_prepass.py::test_gate_stats_ride_the_screening_pass_before_auto_weight`
replaces the P1.4 barrier test — that overlap existed only to hide the second
read, which the fold deleted (§3); the new pin is strict ordering.
