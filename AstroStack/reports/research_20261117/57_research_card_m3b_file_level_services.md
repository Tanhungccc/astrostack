# Card 57 — M3b: the post-stack services become file-level steps, and `cli_advanced stack` moves to the pilot

Date: 2026-11-17 · Status: **implemented (see §7)** · Roadmap: **AP-4 / M3b**
Spec: card 51 §M3 — "`cli_advanced stack` → `pilot.run`, **after** the post-stack
services (palette, PCC, RL, deblend, auto-finish, export) exist as file-level
steps that run on the master; anything still unmoved must be *refused loudly*
when requested, not served by the RAM path."

---

## 1. Why

M3a moved the autonomous door onto `pilot.run` → `stack_fits` and thereby **lost**
the RAM pipeline's post-stack services — the narrowband palette, colour/PCC
calibration, RL deconvolution, deblending, auto-finish and preview export ran
only inside `IntegratedPipeline.process()` (recorded honestly as
`NOT APPLIED`, card 51 §1).  M3b lifts them onto the master file so every door
composes the same two stages: **plan → gated engine → services**.

## 2. Architecture

New module **`integration/services.py`**:

* `ServiceOptions` (frozen) — palette, color_calibrate, rl_iters/rl_psf_size,
  deblend(+min_distance), auto_finish(+scnr/denoiser/luma/chroma-flatten),
  export_format(+saturation_boost).  Same field semantics as the
  `ProcessingConfig` fields they replace.
* `apply_services(master, options) -> ServiceResult` — loads the master once,
  runs the chain, writes back **atomically** (tmp + `os.replace`; S32), stamps
  `PALETTE`/`RLITER`/`RLPSF`/`DEBLND`/`SERVICES` cards like `_save_result` did,
  writes `<stem>_sources.fits` (deblend) and `<stem>_finish.fits` (auto-finish)
  and the JPG/PNG previews next to the master.
* Per-service array functions (`apply_palette`, `guarded_color_calibrate`,
  `apply_rl`, `apply_deblend`) call **the same libraries** the RAM path used
  (`narrowband.map_planes`, `color_calib.color_calibrate`,
  `pipeline.improved_rl_deconvolution`, `deblending.pais`) — one algorithm, one
  implementation (doctrine #7).  The colour-gain guard (finite, 0.25 < gain < 4,
  else `neutralize_background`) moves out of `pipeline.process` into
  `services.guarded_color_calibrate`, which the RAM path now calls too.
* `run_auto_finish(...)` is **`IntegratedPipeline._auto_finish` extracted**
  verbatim (its body only reads `self.config.*` + `self.logger`); the method
  becomes a one-line delegate.  Same for the guided-pass tail — no behaviour
  change, pinned by the existing tests plus a file-level smoke.

### Layout contract

`stack_fits` masters are channels-first `(3, H, W)`; the RAM services were
written against channels-last `(H, W, 3)`.  `apply_services` converts to HWC on
the way in and back on the way out (mono 2-D passes through), so the shared
libraries see exactly the arrays they always saw.  The finished/side files keep
their historical conventions.

## 3. Door wiring

* **`pilot.run(..., services=ServiceOptions | None)`** — after the master and
  audit exist, `apply_services` runs and its `ServiceResult` lands in
  `RunResult.services` + `<master>.plan.json` (`"services"` section).  With
  `services=None` nothing runs and the audit is byte-compatible with M3a.
* **`RunResult.not_applied`** stays honest: `colour` leaves the list only when a
  colour service actually ran (palette mapping or colour calibration); `finish`
  only when `*_finish.fits` was written.  `EXECUTED_LABELS` is untouched (it
  still measures what reaches `stack_fits`).
* **`cli_advanced.cmd_stack` → `pilot.run` + services.**  The user's explicit
  flags are routed as *recommendation overrides + pins* (card 51 §3.3 contract:
  a pin is the user deciding, the value rides the recommendation):
  `--stack-method`→`combine`, `--reg-method`→`registration_model`,
  `--quality-threshold`, `--drizzle`→`drizzle`, `--no-gpu`→`device`,
  `--fast`/`--best`→quick_stack's documented mode semantics
  (fast: mean+30, best: sigma-clip+70+no-drizzle).
  `--color-cal`, `--palette`, `--no-auto-finish`, `--export`,
  `--saturation-boost`, `--deblend`, `--deconv-rl/--deconv-iters/--deconv-psf`
  map onto `ServiceOptions`.  The card-35 `--bg-*` and card-36 `--deconv-mode`
  passes already were file-level and keep their place after the services.
  `--no-auto-config` synthesizes the recommendation from the CLI values and pins
  everything (the user said "no brain"; the plan then says "pinned" per field).

### Loud refusal (card 51's rule, made concrete)

| requested | verdict |
|---|---|
| `--lucky` / `--lucky-fraction` | **refused** (`SystemExit`): lucky imaging is a RAM `StreamingStack` selection and has no file-level form yet — never silently served by the old path |
| `--sigma`, `--cfa-pattern`, `--drizzle-scale` ≠ defaults | **refused** with the exact flag: `to_stack_kwargs` has no decision field for them yet (the plan cannot audit a value it cannot name) |
| `--stack-method winsorized\|linear_fit` | **supported** (this flips `tests/test_adv_stack_method_loud.py`'s contract honestly: the refusal existed only because the *RAM* door could not express them; `_COMBINE_MAP` and `stack_fits` implement all 9 natively) |

## 4. Agent door repair

`auto_process` builds `ServiceOptions` from the plan/recommendation it already
has: `finish == "noise2astro"` → auto-finish on (denoiser "auto"),
`deconv_method == "richardson_lucy"` → `rl_iters=15` (the CLI's documented
legacy default), palette when `cfa_split` and palette ∈ SHO/HOO/FORAXX,
export jpg.  `not_applied` then no longer lists `colour`/`finish` for runs
where the services ran — the M3a regression is repaired, with evidence.

## 5. Test plan

1. **Service parity (bit-exact)**: palette / colour / RL / deblend applied
   file-level == the same library call on the same array (HWC), incl. the gain
   guard's reject path.
2. **auto-finish smoke**: `run_auto_finish` writes `<stem>_finish.fits` +
   preview; the master itself is unmodified (historical contract).
3. **Door e2e**: `cmd_stack` on a synthetic session → master + `_finish.fits`
   + `.jpg` + `plan.json` with a `services` section; `RunResult.not_applied`
   shrinks accordingly.
4. **Agent e2e**: `auto_process` summary carries `services`, `not_applied`
   without `finish`.
5. **Refusal**: `--lucky` exits loudly before any I/O; `--sigma 3` refused.
6. **Contract flip**: `--stack-method winsorized` now produces a master
   (replaces the old loud-reject pin; the pin's *reason* is recorded here).
7. Full suite green.

## 6. Out of scope

M3c (GUI worker → pilot; `process()` stays for preview/quality until then — the
GUI keeps its RAM path unchanged in this increment), real Gaia PCC v1/v2
(AP-5: `colour` is star-WB/neutralisation only here), fused/drizzle-v2 route
selection (`engine`/`drizzle_engine` stay `NOT APPLIED`), lucky imaging,
`--sigma`/`--cfa-pattern`/`--drizzle-scale` plan fields (their refusal is the
honest state until `Plan` grows them).

## 7. Results (2026-11-17 — all gates held)

| gate | outcome |
|---|---|
| service parity (bit-exact) | palette + RL file-level == the direct library call; colour guard reject path == `neutralize_background` |
| write-back | atomic (tmp + `os.replace`); pixels change only for palette/colour/RL; deblend is metadata-only but its `DEBLND` card lands (parity with `_save_result`); master gains `PALETTE`/`RLITER`/`RLPSF`/`DEBLND`/`SERVICES` |
| door e2e | `cmd_stack --stack-method winsorized` writes the master (`STACKMTH=WINSOR`, straight from `COMBINE_HEADER_CODES`) + `out.plan.json` with a `services` section + previews; agent door summary carries `services` |
| honesty invariant | `finish`/`colour` leave `not_applied` iff the service actually ran — pinned environment-independently |
| loud refusals | `--lucky` (fraction < 1), `--sigma`, `--drizzle-scale`, `--cfa-pattern` exit before any I/O; `--lucky-fraction >= 1` keeps its documented no-op meaning |
| contract flips (both documented) | `test_adv_stack_method_loud`: refusal → routing (all 9 combines are engine-native); `test_background_rbf`'s stub moved from `IntegratedPipeline` to the `pilot.run.run` seam; wave3 fixtures carry `BAYERPAT` (the pilot door stacks Bayer lights by scope) |
| full suite | **1852 passed / 23 skipped / 0 failed** (was 1832 + 1 load-flaky perf test) |

Two bonuses the implementation forced into the open:

* **S25 / AP-17 is fixed here**: `auto_finish` used to kill a whole one-command
  run at the last cosmetic step when the CUDA EP was missing.  The chain now
  falls back with NAMES (N2V-GPU → N2V-CPU → NL-means, reason printed and
  stamped into `FINCHAIN`), and `apply_services` guards the chain like the RAM
  door did — a finished stack can no longer die at auto-finish.
* **NaN-state correctness** (AGENTS: "treat NaN as a state, not a value"): real
  tiled masters carry NaN coverage borders (393 px measured on the 64×64
  fixture) and the services, written against NaN-free RAM masters, were dead
  on every real one (the RL guard always fired; the watershed found 0
  sources).  Measurement passes now see a finite-filled copy (median fill),
  pixel passes preserve the state (`apply_rl`'s guard fires only on NEW
  non-finiteness; `guarded_color_calibrate` restores the mask).

## 8. Reproduce

```
py -3.13 -m pytest tests/test_pilot_services.py tests/test_pilot_plan.py \
  tests/test_adv_stack_method_loud.py tests/test_agent_pilot_route.py -q
PYTHONPATH=src py -3.13 -m astrostack.cli_advanced stack <frames> -o out.fits
```
