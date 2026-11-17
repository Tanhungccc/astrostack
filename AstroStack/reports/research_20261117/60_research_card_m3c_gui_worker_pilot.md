# Card 60 — M3c: the GUI worker drives the pilot; `process()` is preview/quality only

Date: 2026-11-17 · Status: **implemented (see §6)** · Roadmap: **AP-4 / M3c**
Spec: card 51 §M3 — "GUI worker → `pilot.run`; `IntegratedPipeline.process`
kept for preview/quality scoring only, docstring says so; offscreen smoke test
must still write a master."  Roadmap acceptance: "GUI smoke test vẫn ra master,
không fallback ngầm."  Constraint standing (user, AP-14 🔒): GUI là phase cuối —
M3c chỉ **nối dây** cửa worker có sẵn vào pilot, không thiết kế GUI mới.

---

## 1. What the GUI worker is today

`gui/main_window.py::ProcessWorker(QThread)` collects the Processing-panel
values, discovers bias/dark/flat frame lists (Siril-style sibling folders),
builds `ProcessingConfig`, and runs `IntegratedPipeline.process`.  The preview
is already **file-based** (`_on_process_done` → `preview.show_fits(output)`),
so the result object only carries `processed_count` / `rejected_count` /
`processing_time` — the door swap needs no preview changes.

## 2. Door routing (one implementation for both doors)

New `pilot.plan.PANEL_PINS` + `route_user_choices(recommendation, choices,
pinned, mode=None)` — the single panel/flag vocabulary → plan-label map
(doctrine #7; `cli_advanced.cmd_stack` refactored onto it too):

| panel/flag key | recommendation key | plan label |
|---|---|---|
| `stacking` | `stacking` | `combine` |
| `registration` | `registration` | `registration_model` |
| `quality_threshold` | `quality_threshold` | `quality_threshold` |
| `drizzle` | `drizzle` | `drizzle` |
| `warm_fraction` | `warm_fraction` | `warm_fraction` |
| `cfa_split` | `cfa_split` | `cfa_split` |
| `use_gpu`/`device` | `device` | `device` |

A key pinned by the door ("user decided") copies its value onto the
recommendation and pins the mapped label (card 51 §3.3 contract — the plan's
reason then says "pinned by the user", never "the agent recommended").
`mode` ∈ fast/balanced/best keeps `quick_stack`'s documented semantics
(fast = mean + Q30; best = sigma-clip + Q70 + no drizzle) and loses to
explicit controls.

Services carry the cosmetic knobs directly (no plan pin): palette
(SHO/HOO/FORAXX), `auto_finish` + `finish_denoiser`, `export_format`.

## 3. Loud refusal at the GUI door (card 51's rule)

| control | verdict |
|---|---|
| CFA pattern override (`cfa_pattern`) | **refused** (worker `failed` signal with the reason): the Plan has no cfa-pattern decision field — never silently dropped |
| `catalog_assisted_registration` | **refused**: RAM-path-only registration assistance, no pilot form yet |
| calibration frame lists | **routed**: median master per kind written next to the output (`master_<kind>.fits`, `FRAMTYPE` card, same rule as `cmd_calibrate`) and passed as `bias_path`/`dark_path`/`flat_path` |

## 4. `process()`'s last job

Docstring now states: kept for preview/quality scoring and the GUI's
per-frame assessment only — the stack goes through the pilot; M3a's rule
(no fallback from pilot to RAM) holds at this door too: a pilot failure
emits `failed`, it never re-runs `IntegratedPipeline`.

## 5. Test plan

1. **Offscreen smoke** (`tests/test_gui_worker_pilot.py`, pytest-qt): the
   worker on synthetic BAYERPAT frames writes the master and reports
   counts from the engine header — the M3c acceptance.
2. **Refusal**: `cfa_pattern` / `catalog_assisted_registration` emit
   `failed` with the reason and write nothing.
3. **Calibration routing**: discovered bias list → median master file →
   reaches `pilot.run(calib=...)` (assert the master exists and the plan
   audit's engine kwargs carry `bias_path`).
4. **`route_user_choices` unit**: panel pins copy values + pin labels; mode
   semantics lose to explicit controls.
5. Full suite green.

## 6. Results (2026-11-17 — all gates held)

| gate | outcome |
|---|---|
| offscreen smoke (M3c acceptance) | `ProcessWorker.run()` on synthetic BAYERPAT frames writes the master through `pilot.run` (NFRAMES=4, counts from the engine header), `out.plan.json` carries the `services` section |
| loud refusals | `cfa_pattern` / `catalog_assisted_registration` emit `failed` with the card-60 reason and write **nothing** |
| calibration routing | discovered bias list → `master_bias.fits` (median, `FRAMTYPE=BIAS`, source header carried — the engine requires CFA metadata on calibration masters too) → `engine_kwargs.bias_path` in the audit |
| one vocabulary | `route_user_choices` unit pins (value copied + label pinned; mode loses to explicit controls; unknown control raises) — `cmd_stack` refactored onto the same map |
| no fallback | a pilot failure emits `failed`; `IntegratedPipeline` unreachable from the worker, `process()` docstring says preview/quality only |
| full suite | **1858 passed / 23 skipped / 0 failed** (6 tests added) |

With M1–M3c landed, every stacking door (agent, `cli_advanced`, GUI worker)
runs **plan → gated engine → file-level services**; the recorded-not-applied
set is now honestly small and route-level (`engine` fused dispatch,
`drizzle_engine` v2 selection — AP-21/C-series territory — and
`quality_threshold`, which no engine consumes yet).

## 7. Reproduce

```
py -3.13 -m pytest tests/test_gui_worker_pilot.py tests/test_pilot_services.py \
  tests/test_gui_status.py -q
```
