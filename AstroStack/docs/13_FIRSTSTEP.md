# 13 — Slice 1: golden-master corridor (data model + calibration + trivial combine + preview)

Slice 1 pins the step-0 vertical slice of the stacking pipeline (docs/12_TEST_PLAN.md
steps 0-2) to deterministic synthetic fixtures. It builds **no new pipeline code**:
it only adds a fixture factory, a golden-master test module, one preview artifact, and
this summary — the gate every future stage must pass through.

**What slice 1 pins down (5-line summary):**
1. A deterministic synthetic scene generator (`tests/synth/frames.py`) with known truth
   (sky level, Gaussian star table, Poisson-ish noise), exact-int and noisy modes,
   mono and GRBG CFA, and bias/dark/flat masters built on one shared bias model.
2. The existing `stack_fits` CPU mean-combine path (no registration, no sentinel, no
   rejection map, no drizzle, `virtual_dither=False`, `workers=1`) reproduces the
   analytic scene: sky within 2% RMS, CFA R/G/B sky planes within 1 ADU, and a full
   calibration chain (bias-inclusive dark + gradient flat) restores a known flat
   gradient to flat with exact math verified.
3. Output FITS data is byte-identical (sha256) across consecutive identical runs, and
   the header provenance (`BIASCOR/DARKCOR/FLATCOR/NSTACK/STACKMTH/STACKDEV/TOTALEXP`,
   no `REGMETH/REJMAP/VDITHER`) reflects exactly the masters and parameters invoked.
4. The display contract is fixed: MTF stretch + sRGB, rendered via
   `scripts/render_master.py` (defaults), producing a non-trivial preview
   (`reports/firststep/slice1_preview.png`).
5. The whole gate runs in ~11 s CPU on `py -3.13`, well under the 30 s budget.

**Measured gates (2026-11-06):**

| Gate | Criteria | Result |
|---|---|---|
| G2 combine correctness | sky vs analytic within 2% RMS; no CFA color cast (< 1 ADU) | PASS — mono exact-int bit-equal; CFA planes max spread 0.55 ADU, sky within 2% |
| G3 determinism | identical sha256 of output data across two runs | PASS |
| G4 provenance | header reflects actual masters + invoked params | PASS |
| G5 commit-gate cost | module < 30 s CPU | PASS — 10.6 s |
| G6 no regression | full suite state unchanged | recorded in full-suite run at slice landing |
| Calibration full-chain | calibrated vs uncalibrated differ correctly; gradient restored | PASS — left/right sky ratio 1.0002 calibrated vs 0.6973 raw (analytic 0.698, matched ± 2%) |

**Files (new):** `tests/synth/frames.py`, `tests/synth/__init__.py`,
`tests/__init__.py`, `tests/test_firststep_golden_master.py`,
`reports/firststep/slice1_preview.png`, this file.

**Run:** `py -3.13 -m pytest tests/test_firststep_golden_master.py -q`

**Out of scope (later slices):** registration (slice 2), star recovery, sentinel,
drizzle, rejection maps, sigma-clip, GPU, auto-weight, normalize, full-825 rerun.
