# Card 67 — AP-8: end-of-chain self-check (and the bug it caught on day one)

Date: 2026-11-18 · Status: **implemented (§3–4)** · Roadmap: **AP-8**

## 1. The gate (qc/self_check.py)

The one-command autopilot may not hand the user a broken image.  After the
engine and the file-level services, the FINAL artifact (the master, or
`<stem>_finish.fits` when the finish chain ran) is measured once and
checked against refusal conditions that each carry a named source
(doctrine #9):

| condition | bound | source |
|---|---|---|
| `nan_fraction > 0.5` | majority-unmeasured | star_integrity's NaN-is-a-state rule |
| `peak/sky < 2.0` | no stellar signal | card 47 clusters 1.14–1.75 vs 10.5–17.8 (the PCC gate's midpoint) |
| `n_stars == 0` | nothing to measure | beauty metric |
| `sat_fraction > 0.5` | majority-blown | same majority rule as NaN |
| `fwhm_px > session_fwhm × 1.3` | stacking widened the stars | PROVISIONAL — the AP-8 acceptance run is its named source |
| `delta_e_sky > 2.0` | sky colour drift | PROVISIONAL — measured band 0.08–0.42 ours / 0.11–0.655 Siril (card 63 §7) |

Two states rules, both learned the hard way:

* **pedestal-conditional**: peak/sky and ΔE are peak-over-sky quantities —
  on a background-extracted artifact (the auto-finish chain runs BE) they
  do not decide; star presence falls to the offset-robust `n_stars` and the
  ΔE check is skipped ("a sky colour needs a sky").
* **checks the evidence cannot support are SKIPPED, never guessed** (no
  session anchor → no FWHM regression check; unmeasurable ΔE → warn).

A refusal is loud and evidence-preserving: `SELFCHK=REFUSED` + `SELFWHY`
(≤ 8-char FITS keywords) stamped into the master, the record written to
`plan.json`, then `StackError` with the reasons and the file path (the
master is kept — never deleted, never silently passed).
`on_self_check="record"` keeps the RunResult instead (the policy knob the
door tests pin, like `quality_threshold=0` for the M4a gate).

## 2. Day-one finding: the guided finish wrote ALL-ZERO artifacts

The self-check's first real run refused a finish artifact with
`no_stars_detected` — and the artifact turned out to be **every pixel
zero**.  Root cause chain (all measured):

1. A real stacked master carries NaN where no input frame covered the
   pixel (1.1 % on the fixture master — the known tiled-stack NaN state).
2. `finish_guided.guided_finish_pass` computed `sig` with `np.median` over
   a NaN-containing selection → `sig = NaN` → the wavelet `delta` became
   NaN **EVERYWHERE** (the exact "NaN is a state" disease that fooled
   `star_integrity` in 2026-11-16 — second instance of the family).
3. `run_auto_finish`'s `np.where(isfinite, data, 0.0)` then zero-filled the
   whole image and wrote it as the user's final artifact.

Fix (root cause + defence in depth):

* `guided_finish_pass` fills non-finite pixels with their channel's finite
  median for the math and **restores the NaN state at the end**; the
  statistics are finite-safe.
* `white_balance_from_catalog` had the same family (`bgG = np.median(G)`,
  NaN stamps) — `np.nanmedian` + finite-stamp filter now.
* `run_auto_finish` guards the guided pass: a result that LOSES finite
  pixels is rejected with a named fallback (`+GUIDED-REJECTED` in
  `FINCHAIN`, loud warning) — never silently written (doctrine #5).

## 3. Open hazard recorded (S29 family)

`solve_stack_wcs` resolves against LOCAL Gaia cache files: the guided
pass's outcome (and thus the finish pixels) depends on hidden machine
state — the same input produced a skipped guided pass in one run and a
guided pass in the next.  A reproducibility hazard for benchmark reuse
(S29: never trust a cached artefact without verifying its inputs); the
guided pass also trusts a cache field without verifying it is the SAME
sky field.  Out of scope here; flagged.

## 4. Tests (10 new)

* `tests/test_self_check.py` (7): every refusal reason pinned; healthy
  measurement passes; skipped-not-guessed checks; the FWHM bound pinned to
  its exact value; wiring — a good master is stamped `SELFCHK=OK` and the
  summary says so, a starless master is refused loudly with reasons in the
  error AND the audit AND the header (the roadmap acceptance "vector
  master-starless bị chặn + in lý do"), `record` policy keeps the result.
* `tests/test_finish_guided_nan.py` (3): the guided pass keeps the finite
  interior finite and preserves the NaN state (regression pin on the exact
  bug); WB survives NaN edges; `run_auto_finish` on a NaN-edged master
  writes a USABLE artifact, not zeros.

Full suite **1891 passed / 24 skipped / 0 failed**.  Fixture lessons
(micro-fields): the finish chain's BE legitimately eats compact stars on
128×128 fixtures — tests whose contract is NOT image quality pin
`on_self_check="record"` / healthy evidence (the established gate-pin
pattern from the M4a quality gate).
