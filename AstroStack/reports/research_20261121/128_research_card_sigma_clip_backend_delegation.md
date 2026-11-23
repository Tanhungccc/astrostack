# Card 128 — the sigma-clip combine rode the backend: 24-36 s -> 7.6 s,
# and the "GPU drift" waiver was two implementations

Date: 2026-11-23 · Status: **landed** · Lane: Chronos / AP-21 (the queue's
last structural item).

## 1. What the combine actually was

The telemetry timeline had two un-instrumented gaps (17.2 s + 8.1 s)
inside `phase_combine_s` — the buffered sigma-clip route's host mirror
(`_SigmaClipRejectionTileCombiner`): a 1.275 GB float32 cube and 3
passes x 19 frames of full-plane numpy (`isfinite`, clip masks, f32->f64
copy, two `where=` accumulates, in-place square).  The device sat idle:
the product warps on device, then hands host arrays to a host combiner.

## 2. The fix: one implementation (doctrine #7)

The class already claimed to "mirror the CPU backend's moment
accumulator exactly (`add_moment_frame` + `finish_moments`, which the
streaming and CUDA paths both run)".  Card 128 makes that literal: the
buffered combiner now DELEGATES the moments to the backend's own
methods and keeps only what the streaming route cannot — the per-sample
rejection mask (host-side, only when a sidecar is requested).  On the
CUDA backend the accumulation runs on the device.

Supporting changes (both bit-exact, pinned):
- `add_moment_frame` accepts the hoisted per-pass clip bounds
  (`can_clip`/`lower`/`upper` — card 87's hoist moves to the caller so
  neither route recomputes 3 full planes per frame);
- the CPU `add_moment_frame` squares the converted buffer IN PLACE
  after the total add consumed it (card 87's trick; the temp
  `values * values` is gone);
- a device failure (BackendError/OOM) is a NAMED loud fallback that
  re-runs the pass loop on `CpuBackend` and LATCHES the host backend for
  the rest of the run (user directive 2026-11-23).  Non-BackendError
  exceptions surface (pinned).

## 3. Parity

- the old mirror's arithmetic lives in `tests/test_sigma_clip_backend_
  delegation.py` as the ORACLE (a test fixture, not a second
  implementation): delegation is bit-identical on outliers/NaN/<3-sample
  cubes (`max |Δ| = 0`, identical NaN patterns), and the rejection-mask
  contract is unchanged;
- `tests/test_sigma_clip_route.py` (buffered vs streaming) green;
- the product master is **0.000000 ADU / 0 px** against the pre-card
  master (20-frame Helix LP).

Known edge (documented, pre-existing): the CUDA accumulator clamps
negative running totals (its documented semantics — and what the
streaming route already produced) where the host mirror did not.  The
two ROUTES now agree instead of disagreeing; all real masters keep
non-negative accumulated signal (measured: 0 px).

## 4. The waiver finding (lesson S40)

`tests/test_sigma_clip_global_parity.py` carried a module-level
`xfail` for "non-deterministic GPU floating-point accumulation drift",
with a "re-enable when stable" note.  One of its 13 tests was still
failing-as-expected before this card; after the delegation **all 13
pass, 3/3 consecutive runs**.  The "drift" was never the GPU: it was TWO
implementations of the same moments (the host mirror's sequential
grouping vs the batched device grouping) disagreeing at the last ulp,
and the disagreement changing with the batch partition.  Waiver lifted.
The 3 strictly-sequential GPU tests still skip honestly while Steam
holds the device (S23 discipline).

## 5. Numbers (product `process`, 20-frame Helix LP, same day/machine)

| | card 127 | card 128 |
|---|---|---|
| CLI wall | 62.89-70.71 s | **58.12 s** |
| `stack_fits` | 35.56-43.26 s | **28.65 s** |
| `phase_combine_s` (telemetry) | 24.2-35.6 s | **7.61 s** |
| master parity | 0 px | 0 px |

Wall ledger over the two cards: 129.87 -> 58.12 s (-55 %), with the
warm-flag bomb (127) and the host-mirror combine (128) as the two
measured causes.

## 6. What is left (the honest phase map now)

`stack_fits` 28.65 s (combine 7.6 s inside), screening 16.8 s
(class-MADs 9.4 s of it, serialised by the card-105b device lock),
`apply_services` 17.45 s (plate solve ~6 s, export ~1.5-4 s, guided +
protect ~2 s), analysis + gate ~6.4 s.  The next single lever: fold the
class-MAD floors INTO the warm-flag device pass (one device pass
computes both; today the floors ride their own serialised device call).
