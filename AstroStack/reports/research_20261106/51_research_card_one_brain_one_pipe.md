# Card 51 — one brain, one pipe: re-pointing the autopilot at the gated engines (AP-3/AP-4)

Status: **M1 + M2 implemented** (M2 = `pilot/run.py`, 15 tests in `tests/test_pilot_run.py`) — M3..M5 await the go-ahead
· Date: 2026-11-16 · Depends on: card 50 (the stick), cards 47/48/48b/49 (the gates), S24/AP-1
Roadmap: `AP-3` (this card) → `AP-4` (M2/M3) → gates `AP-18` (sky colour), `AP-19` (stellar content)

---

## 1. The problem, in measured facts

| Fact | Evidence |
|---|---|
| An autopilot already exists: it analyses a dataset, recommends parameters and respects user-pinned controls | `ai/agent.py:637 auto_configure`, `ProcessingConfig.pinned`, `gui/main_window.py:388 auto_config=True`, `cli_advanced.py:425` (on unless `--no-auto-config`) |
| It drives the **in-memory** pipeline: `process()` returns `stacked_image: np.ndarray` | `integration/pipeline.py:974 process`, `ProcessingResult` (180) |
| That pipeline stacks with `StackingPipeline` + `gpu/stacking_gpu.py::StreamingStack` (imported `pipeline.py:28`, used at `1731`), which **declares itself non-parity** | AGENTS.md ("`gpu/stacking_gpu.py::StreamingStack` tự ghi non-parity") |
| It exposes **4 of 9** combine methods, no IKSS normalization, no ramp/corrupt auto-exclusion, no star-support arbitration provenance, no PCC | `integration/pipeline.py:75 StackingMethod`, `StackingMethod`→`stack_map` in `agent.py:668-673`; `grep -c ikss integration/pipeline.py` = 0; colour limited to `color_calib.color_calibrate` at `pipeline.py:1183` |
| Meanwhile every gated engine (tiled CPU/GPU, fused, drizzle v2, telemetry, `REGMETH/REGGATE`, `star_integrity`) lives on the **CLI path** the brain never touches | `fits_stack.stack_fits` (~50 parameters, incl. `combine` with `hybrid/winsorized-sigma/opt_wmean/linear-fit`, `normalize`, `auto_exclude`, `filter_fwhm_*`, `sentinel_*`) |
| Card 50 §2.5 tally: the autopilot reaches **7 of 22** collected methods (3 partial, 12 unreachable) | `Roadmap` §2.5 |
| The brain **recommends 19 fields but consumes 10**: `debayer_method`, `denoise_method`, `deconv_method`, `source_extraction`, `quality_mask`, `device`, `tile_mb` are produced by `recommend_config` and dropped on the floor by `auto_configure` | returned keys at `ai/agent.py:616-635`; consumed fields at `ai/agent.py:678-715` |
| The **drizzle v2 eligibility rule** (15 clauses) lives inside a CLI branch, not in the brain | `cli.py:1713-1741` |

Those last two rows are the cheapest wins in this card: recommendations already computed and thrown away, and a decision rule that already exists but is unreachable from the autopilot.

Consequence, stated plainly: the intelligence of the app is wired to its weaker body. Any improvement landing in `fits_stack` (as cards 48b/49 did) is invisible to the one-command path, and the only end-to-end quality numbers we have (card 50) were produced by **hand-written CLI flags** — i.e. by a human being the autopilot.

## 2. Question this card answers

> What is the smallest architecture change that makes the brain drive the gated engines, without losing (a) the GUI's working path, (b) `--resume`/out-of-core behaviour, (c) any measured parity already pinned by tests — and how do we know at each step that the image did not silently get worse?

## 3. Target shape

Two new modules, one demotion, one deletion. Nothing else gains authority.

```
astrostack/pilot/plan.py       (pure)  analysis + constraints -> Plan  (frozen dataclasses, reasons)
astrostack/pilot/run.py        (thin)  Plan -> stack_fits -> colour(auto) -> postprocess -> self-check -> RunReport
astrostack/integration/pipeline.py     preview/analysis only (RAM); no longer the product path
astrostack/gpu/stacking_gpu.py         StreamingStack: deleted once nothing imports it (its non-parity is a standing trap)
```

`astrostack process <dir> -o master.fits` (AP-9) becomes the only user-facing verb; `astrostack stack` stays as the explicit manual path.

### 3.1 The Plan is data, not behaviour

```python
@dataclass(frozen=True)
class EngineChoice:
    value: str                 # "sigma-clip" | "winsorized-sigma" | ...
    reason: str                # one line, human readable
    evidence: str              # card id / metric name + value that decided it

@dataclass(frozen=True)
class Plan:
    combine: EngineChoice
    normalize: EngineChoice
    registration_model: EngineChoice
    engine: EngineChoice                 # auto | tiled | fused
    tile_mb: EngineChoice
    warm_fraction: EngineChoice
    cfa_split: EngineChoice
    auto_exclude: EngineChoice
    colour: EngineChoice                 # none | star-wb | pcc-v1 | pcc-v2 (AP-5 owns its rules)
    finish: EngineChoice                 # postprocess denoise/stretch policy (AP-17 owns the fallback)
    pinned: frozenset[str]               # fields the user set -> never overridden
    reasons: tuple[str, ...]
```

Every field carries **reason + evidence**, so the run report is generated from the Plan rather than re-derived from logs. This is what makes the autopilot auditable instead of magical, and it is the same discipline cards 47–50 used.

### 3.2 Field mapping (the boring contract, taken from the two real signatures)

| Brain knows today (`ProcessingConfig`) | Target (`stack_fits` / post chain) | Notes |
|---|---|---|
| `mode` (fast/balanced/best) | `tile_mb`, `device`, `workers`, `combine` | a 3-way label must not silently choose an algorithm; expand into explicit choices with reasons |
| `stacking_method` average/median/sigma_clip/weighted | `combine` ∈ mean/median/sigma-clip/hybrid/winsorized-sigma/weighted/weighted_sigma_clip/opt_wmean/linear-fit | **unlocks 5 methods** the brain cannot reach today |
| `quality_threshold` | `auto_exclude` + `filter_fwhm_min/max`, `filter_round_*`, `filter_bkg_*`, `quality_from` | replaces "reject by score" with the measured per-frame quality screen + ramp policy (`ramp-v1`) |
| `warm_fraction` | `warm_fraction` | same parameter, now with a sourced value (AP-7) |
| `cfa_split` | `cfa_split` | same |
| `use_drizzle`, `drizzle_scale/pixfrac/kernel`, `drizzle_cfa` | `drizzle`, `drizzle_*` + `--drizzle-engine v2` | **moves the autopilot from drizzle v1 to v2** (the structure-invariant engine) |
| `registration_method` star/dft/auto | `registration_model` translation/star/similarity/homography + `registration_min_quality` | unit change: the ladder answers per-frame affine, `stack_fits` answers per-frame shift; the gate (card 48b/49/S24) is applied on that path |
| `calibration_frames` (bias/dark/flat lists) | `bias_path/dark_path/flat_path`, `dark_bias_subtracted`, `dark_optim` | one master per type in `stack_fits`; the brain currently averages lists — must call `master` first and pass files |
| *(nothing today)* | `normalize=addscale` | **unlocks IKSS**, closing the measured 2.9 ADU gap and the `delta_e_sky` loss (AP-18) |
| `narrowband_palette` | post-stack palette step | stays host-side; applied to the master file, not to RAM frames |
| `auto_finish`, `finish_*`, `export_format`, `export_saturation_boost` | `postprocess` (`process_background_and_noise`: BGE/SCNR/denoise/stretch/export) | runs on the master file out-of-core; AP-17's labelled fallback lives here |
| `catalog_assisted_registration`, WCS | `wcs_header` (fed by `--wcs-bootstrap`/`--fused-wcs`) | the blind-solve path stays opt-in until card 45's PoC lands |

### 3.3 What must NOT move

* `stack_fits` keeps exclusive ownership of reading/registration/stacking (out-of-core, `--resume`, telemetry, headers). The pilot calls it; it does not re-implement it (doctrine #7).
* The finish chain stays a separate stage on the master file. Folding it into the stack loop is how the RAM pipeline ended up unable to see a whole frame's statistics.
* `pinned` keeps its exact contract: a control the user touched is never overridden. That is what lets us remove GUI knobs later (AP-14) without removing escape hatches.

## 4. Migration, with a parity gate at every step

> [!warning] A trap M1 surfaced, verified by `tests/test_pilot_plan.py`
> `recommend_config` sets `drizzle = n_lights >= 10 and star_count >= 20 and dithered`
> (`agent.py:547`) and `registration = "star"` unconditionally (`agent.py:472`).
> Since `registration_model != "star"` is one of the 14 drizzle-v2 clauses
> (`cli.py:1713-1741`), **whenever the brain recommends drizzle it also blocks the
> structure-invariant engine** — following the recommendation verbatim would ship
> drizzle v1 forever.  `Plan.drizzle_engine.reason` names that clause instead of
> returning a bare bool, and **AP-7 must un-hardcode the registration choice
> before M2 can claim the drizzle win**.

Each step is separately shippable; each ends with the card-50 matrix on the same 4 fields. **A step that changes a number must say which and why before it is committed.**

| Step | Change | Gate | Status |
|---|---|---|---|
| **M1** | `pilot/plan.py` + `Plan`/`EngineChoice` as pure data, translating today's `recommend_config` output verbatim; no behaviour change; unit tests for the mapping table (§3.2) | `test_pilot_plan.py`: every recommendation key is routed or explicitly deferred; unknown values raise | ✅ **done 2026-11-16** — 30 tests, incl. the key-set bound to the real `recommend_config` so a new key fails the suite |
| **M2** | `pilot/run.py` drives `stack_fits` **for the same inputs the RAM path used**, and the result is compared master-vs-master (median \|Δ\|, corr) on 4 fields | parity report appended here; regressions >5 % on any card-50 metric ⇒ reject (doctrine #8) |
| **M3** | `cli_advanced stack`, `agent` and the GUI worker call `pilot.run`; `IntegratedPipeline.process` kept **only** for preview/quality scoring, docstring says so | GUI smoke test (offscreen) still writes a master; no silent fallback (a pilot failure raises, does not drop back to RAM) |
| **M4** | colour auto-policy (AP-5) + finish fallback (AP-17) join the Plan; `delta_e_sky` must move toward Siril | AP-18 gate: ΔE ≤ Siril on 3 fields |
| **M5** | delete `StreamingStack` (and its AGENTS non-parity note) + remove the dead 4-of-9 method surface in the RAM path; `astrostack process` one-command (AP-9) | full suite green; matrix re-measured and stored as the new baseline |

## 5. Test plan

1. **Mapping completeness** — for each `ProcessingConfig` field, a test asserts the target argument it produces (or raises). No field may be silently dropped; this is where today's split brain lost 12 methods.
2. **Master parity M2** — `pilot.run` vs the engine, ONE plan and IDENTICAL kwargs: median AND max \|Δ\| = 0.000 ADU, corr = 1.0, NaN coverage patterns equal. The claim is about the *executor*, so tile geometry must be held equal on both sides — holding it unequal is what surfaced §5.3 / lesson S27.
3. **Matrix regression** — the card-50 harness run per step, JSON diffed against `50_headtohead_*.json`; a metric moving beyond its golden tolerance fails the step, with the delta printed.
4. **pinned contract** — a plan built with `pinned={"combine"}` never overrides combine, whatever the analysis says (this is the user's escape hatch; it must stay true after M3).
5. **No-silent-fallback** — with `--engine fused` unavailable, or `stack_fits` raising, `pilot.run` propagates a typed error; there is no `except` that quietly calls the RAM pipeline (doctrine #5, and the exact failure mode of S23/S24).
6. **Report honesty** — the run report's decision lines are generated from `Plan.reasons`; a test asserts every EngineChoice appears in the report text.

### 5.3 M2 result: the executor is exact, and it exposed a defect underneath

M2 landed as `src/astrostack/pilot/run.py`: `resolve_frames` (the CLI's own
discovery, so parity starts before the combiner) → `analyze` → `plan_for` →
`to_stack_kwargs` → `stack_fits` → read the header facts back → write
`<master>.plan.json` holding value/reason/evidence for all 14 decision fields plus
`deferred`/`pinned`.  No branch and no fallback: no frames, an unknown calibration
key, or a missing master raise `StackError`, because "fall back to the RAM
pipeline" is precisely the two-sources-of-truth bug M2 exists to end.

**Parity achieved**: with one plan and identical kwargs the two doors agree
bit-for-bit (median = max \|Δ\| = 0.000 ADU, identical NaN coverage, corr = 1.0).

Three things M2 had to fix about *itself*, all found by measurement:

1. **Invented header keys.** The audit read `COMBINE` and `NORMALIZ`; the engine
   writes `STACKMTH`, and for normalization it wrote **nothing** — a decision that
   rescales every pixel was unauditable from the master alone.  Fixed at the
   writer: `NORMALIZ` is now stamped and `COMBINE_HEADER_CODES` was hoisted to
   module scope so the auditor compares against the *writer's* table instead of
   re-listing it (same reason `DECISION_FIELDS` now exists: the label
   `registration` and the attribute `registration_model` were being conflated, and
   a private dict was being imported across packages).
2. **A broken assertion masquerading as a broken engine.** The parity line computed
   `\|a[selected]\|` — with no subtraction of `b` — and reported 119.83 ADU, which
   was simply the sky pedestal of the synthetic frames.  Difference first, then
   mask.
3. **Comparing two different tile geometries.** The test overrode `tile_mb` on one
   side only.  That is not an executor difference — it is an engine property:

> [!warning] Found while doing M2 — **the tiled engine is not tile-invariant**
> (lesson **S27**, tripwire `test_tile_geometry_changes_pixels_tripwire_for_S27`).
> Same plan, same frames, `tile_rows` 96 → 16 (1 tile → 6 tiles): **1503 differing
> pixels, median \|Δ\| = 0.000 ADU, max \|Δ\| = 547.9 ADU.**  Contributors, isolated
> by toggling one knob at a time: `virtual_dither=False` removes 43 % (1503 → 855);
> `auto_exclude=False` removes none (1503); `combine="mean"` is *worse* (2386
> pixels, max 817.6) — median robustness hides part of the effect instead of
> causing it.  Side observation: with `warm_fraction=0` on these tiny frames the
> star rung fails and the phase rung raises `PCRegistrationError` — typed and
> loud, which is the required behaviour.
>
> Roadmap consequence: **AP-21's acceptance gate cannot be "median \|Δ\| = 0".**
> Chronos turns tile size into a RAM-budget knob by design (Đ1), so a median-only
> gate would report "no regression" while star cores move by hundreds of ADU.  AP-21
> must demonstrate tile-invariance (or state a measured border policy), and when it
> does, this tripwire test is inverted to max \|Δ\| = 0 and S27 closes.

## 6. Risks

| Risk | Mitigation |
|---|---|
| GUI breaks when `process()` is demoted | M3 keeps `process()` alive for preview; GUI switches to `pilot.run` in the same commit as its smoke test |
| Out-of-core path is slower for small previews | keep the RAM path for ≤ N frames *as a preview*, chosen by an explicit `Plan.engine="preview"` value, not by an exception |
| Two "sources of truth" during migration | M1/M2 add no branch: `stack_fits` is the only executor from M2 onward; anything still calling `process()` is preview-only and named as such |
| Numbers move because of *unrelated* code drift | every step re-runs the fixed 4-field card-50 protocol (same frames, same pinned knobs) |
| Deleting `StreamingStack` breaks a hidden caller | grep-verified in M5; its own docstring says non-parity, and after M2 nothing on the product path imports it |

## 7. Open decisions (user's, not mine)

1. **May the autopilot change defaults that affect pixels?** (combine, normalize=addscale, drizzle v2, PCC v2). The vault rule says every new default needs evidence + a decision; M2/M4 supply the evidence.
2. **Weights of "đẹp"** (card 50 §7) — until then no composite score exists, so M2–M5 are judged per metric.
3. Frame-drop policy at the pilot level: today `auto_exclude` drops frames on quality grounds while the registration gate drops unplaceable frames; both are "cull with provenance", but a session that drops >25 % should probably stop rather than deliver a thin master. Proposed default: warn above 10 %, **refuse** above 25 % unless `--force`.

## 8. Reproduce the audit this card rests on

```
grep -c ikss src/astrostack/integration/pipeline.py                 # 0
grep -n "stack_map.get\|stack_method_map.get" src/astrostack/ai/agent.py  # 683, 842: 4-of-9 surface
grep -n "StreamingStack" src/astrostack/integration/pipeline.py     # 28 import, 1731 use
PYTHONPATH=src PYTHONUTF8=1 py -3.13 -m pytest tests/test_pilot_plan.py -q  # M1 (30 tests)
grep -n "drizzle = n_lights\|registration = \"star\"" src/astrostack/ai/agent.py  # 547, 472
PYTHONPATH=src py -3.13 scripts/bench_vs_siril_20261116.py --help   # the stick (card 50)
```


---

# M3a RECORD (2026-11-16) — the autonomous door moved, and the audit got honest

**Shipped**: `AstroStackAgent.auto_process` -> `pilot.run` -> `stack_fits`
(commit `41544e4`).  Gate of §4 M3 met for this door: no silent fallback (a pilot
failure returns `status=error`; the RAM pipe is not reachable and a test patches
`IntegratedPipeline.process` to raise if anything touches it).

| check | result |
|---|---|
| tests before the change | 5 new tests, **all red** on the old route (proved by stashing `agent.py`), all green after |
| real data, 4 Helix LP frames | `engine=stack_fits`, `warm_fraction=0.0`, fwhm **3.413** / n_stars **160** / peak-sky **18.70** vs card 52's pre-AP-23 `star` baseline 3.427 / 162 / 11.17 |
| coverage of this door before today | **none** — `auto_process` had no test at all, while carrying the "one command" promise |

## The two findings that mattered more than the wiring

**(1) decided != done.**  Writing the migration made the sidecar's lies visible:
it printed `finish = noise2astro` beside a master nobody denoised, and
`engine = auto` although **fused is dispatched from `cli.py:1563-1664`, not from
`stack_fits`** — so `pilot.run` is tiled-only today.  Fix: `plan.EXECUTED_LABELS`
names the fields whose value physically reaches the engine; `_plan_dict` stamps
`applied`, `format_audit` prints `[NOT APPLIED ...]`, `RunResult.not_applied` and
the agent summary expose it.  Measured un-applied set today:
`engine, quality_threshold, drizzle_engine, colour, finish`.
`tests/test_pilot_plan.py::test_executed_labels_are_derived_from_the_executor_not_from_prose`
derives the tuple by perturbing one field at a time and watching which kwargs move,
so the claim cannot rot into prose.

**This also names a real regression, not a rumour**: the RAM path applied
narrowband palette, PCC/colour calibration, RL deconvolution, deblending and
auto-finish; `stack_fits` applies none of them.  The agent door therefore *lost*
those services with M3a.  They are recorded as `NOT APPLIED` rather than silently
skipped, and moving them to file-level services is **M3b** — the reason M3 was
split instead of "done" in one commit.

**(2) the support gate is inert on the route the plan chose.**  Measured with the
env var, same 4 frames: `ASTROSTACK_REG_GATE=on|off|warn` -> **bit-identical**
masters (peak/sky 18.70, 564 NaN, `REGMETH=PHASE`).  `arbitrate` guards
*translation* estimates; with `registration_model=star` there is nothing for it to
arbitrate, so the star route's own weak fits (quality **0.19** measured here) are
protected only by the plausibility tripwire in `registration/pipeline.py:624-636`.
AGENTS' "all three routes are covered" is therefore true of the *translation*
routes and must not be read as "any route the plan may pick".  `summary()` stopped
printing `gate=tiled` (which reads as applied) and now prints
`gate=NOT_APPLIED(PHASE)` / `gate=PROBE+SUPPORT` derived from the header, plus
`route=<ENGINE>`.

**Bonus (S30)**: a degenerate probe session (identical/flat frames) raised
`ZeroDivisionError` from `_coarse_peak` — its `spread <= 0` check sat *underneath*
the division.  Typed `StackError` now, with 4 regression tests including the
symmetry tripwire that a real pair still passes.

## M3, restated

| step | scope | status |
|---|---|---|
| **M3a** | agent door -> `pilot.run`; decided-vs-applied stamped; gate wording honest | ✅ **done** `41544e4` |
| **M3b** | `cli_advanced stack` -> `pilot.run`, **after** the post-stack services (palette, PCC, RL, deblend, auto-finish, export) exist as file-level steps that run on the master; anything still unmoved must be *refused loudly* when requested, not served by the RAM path | 🔵 open — the real work left in AP-4 |
| **M3c** | GUI worker -> `pilot.run`; `IntegratedPipeline.process` kept for preview/quality scoring only, docstring says so; offscreen smoke test must still write a master | 🔵 open |
