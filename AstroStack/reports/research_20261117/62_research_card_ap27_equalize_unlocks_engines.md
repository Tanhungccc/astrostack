# Card 62 — AP-27: `equalize_cfa` stops locking the engines out

Date: 2026-11-18 · Status: **implemented (§6)** · Roadmap: **AP-27**
Root: card 54 made `equalize_cfa` the measured cure for AP-18 and the
autopilot turns it **ON by default** — but the fused engine refuses it
(`cli.py` fused-unsupported list) and it is one of the drizzle-v2 eligibility
clauses, so the brain's own default **self-locks the better engines** (the
same disease as the old `registration="star"` hardcode, card 51 §4).  AP-27
applies the gains where those engines actually read pixels and removes the
clauses.

## 1. Where the gains go (order matters — parity with the tiled path)

The tiled path's order is **calibrate → CFA gains → cosmetic → debayer**
(`_prepare_aligned_tile`), and the gains are per-frame, per-site-class
(`_apply_cfa_gains_inplace`, provider `_estimate_frame_cfa_gains`).  Both new
sites reproduce that order exactly:

* **drizzle v2** (`stacking/drizzle_io.py`, per-frame read): after
  `CpuBackend().calibrate_frame(...)`, before the normalize coefficients and
  the per-parity channel routing.  The CFA crop is already even-snapped
  (Bayer phase preserved), so parity-class gains apply to the crop
  identically to the full frame.
* **fused** (`stacking/fused_gpu.py::prep`): when equalise is on, the host
  calibrates each raw frame (`backend.calibrate_frame` — one algorithm),
  applies that frame's gains, and hands the *calibrated* frames to
  `backend.prep_rgb_lum(...)` with the calibration arguments neutralised —
  so the device pass still owns cosmetic + CFA convert, and the order is
  unchanged.  Only the equalise-on route pays the extra host pass; the
  equalise-off route is byte-untouched.

Both keep the one-implementation rule: the gain formula, its guard rails and
the site-class map are `_cfa_gains_from_medians` / `_apply_cfa_gains_inplace`
(fits_stack), reused, not re-derived.  Per-frame gain estimation reads the
whole frame once more per frame — the same known Đ4 cost the tiled path pays
(AP-21 **C2'** owns folding it into an existing stream; not expanded here).

## 2. Clauses removed (4 sites, kept in sync)

1. `cli.py` fused-unsupported list: `--equalize-cfa` entry gone.
2. `cli.py` v2-eligibility clause `and not args.equalize_cfa`.
3. `cli.py` v2 explicit-unsupported list entry.
4. `pilot/plan.py::choose_drizzle_engine` check
   (`"equalize_cfa", not request.get("equalize_cfa"), "equalize_cfa
   unsupported"`) — the relocated rule and the CLI stay verbatim-mirrored.

## 3. What is NOT claimed

* The fused route is CUDA-only; its equalise acceptance (fused+equalise end
  to end on a real GPU run) stays on the N-49a-style deferred list until a
  free GPU (doctrine #10: CPU first; the host-side composition —
  calibrate → gains → prep — is unit-tested with the CPU backend, which is
  the exact code the fused call runs).
* No pixel change anywhere when `equalize_cfa=False` — that is the parity
  gate of this card.

## 4. Test plan

1. `equalize_cfa=False` ⇒ **byte-identical masters** before/after this card
   (golden C1b A–D already pin this surface; re-run unchanged).
2. Drizzle v2 + equalise (CPU): the master changes exactly by the gains —
   A/B vs equalise-off shows the per-class gain signature; v2 eligibility
   now TRUE with equalise on (`choose_drizzle_engine` + the CLI clause test).
3. Fused prep composition (CPU backend): `prep` with gains = calibrate →
   gains → `prep_rgb_lum`, and equals the tiled-order reference on a
   synthetic frame.
4. `test_pilot_plan.py::test_each_blocker_names_itself` loses its
   `equalize_cfa` case (it is no longer a blocker) and gains the positive
   assertion.

## 5. Reproduce

```
py -3.13 -m pytest tests/test_pilot_plan.py tests/test_drizzle_v2*.py \
  tests/test_fused*.py tests/test_frame_stats_pass.py -q
```

## 6. Results (2026-11-18)

* **Clauses removed at 4 sites** (fused-unsupported list, CLI v2-eligibility,
  CLI v2-unsupported list, `choose_drizzle_engine`) — the plan mirror and the
  CLI stay in sync; `test_each_blocker_names_itself` lost its `equalize_cfa`
  case and gained the positive pin (`equalize_cfa=True` ⇒ v2).
* **fused**: the composition moved to module-level
  `prep_frames_with_gains` (calibrate → gains → `prep_rgb_lum` with the
  calibration args neutralised); unit-tested **without a GPU** via a
  recording backend — the order test uses a non-trivial bias so
  calibrate→gains ≠ gains→calibrate, and the equalise-off route asserts the
  historical call (byte-untouched: raw frames + original calib args).
* **drizzle v2**: `frame_gains_for` lands per site class after calibration —
  plane ratios == gains (R 2,0 / G 1,0 / B 0,5, finite drops only — the
  core's out-of-bounds NaNs are a state, not a value), `EQCFA` stamped on
  the gained output only.
* **Equalise-off parity**: no pixel surface changes (C1b golden A–D re-verify
  unchanged through the suite).
* Full suite **1882 passed / 6 skipped / 0 failed** (GPU families ran this
  pass).  The fused end-to-end equalise acceptance stays on the N-49a-style
  deferred list until a free GPU (doctrine #10; card §3 — claimed nothing
  beyond what the CPU-runnable composition proves).

Filled after implementation — see the commit message.
