# Card 69 — AP-9 acceptance: one command, 0 parameters, 3 real fields

Date: 2026-11-18 · Status: **measured (§2) + 3 defects found and fixed (§3)** ·
Roadmap: **AP-9**

## 1. The run

`python -m astrostack.cli process <dir> -o ours.fits --quiet` — NOT ONE
processing flag — on 20 real frames per field, one exposure class each.
Siril = the harness's headless protocol (`scripts/bench_vs_siril_20261116.py:
run_siril`), metrics = the same card-50 protocol (`measure_side`: same
bilinear debayer for both sides, full sampling, equal exposure accounting).

Raw numbers: `.zzscratch/ap9_accept/ap9_acceptance.json`.

## 2. The matrix (ours vs Siril, 20 frames each)

| axis (better) | helix_lp 10s | m45 10s | ngc7023 20s |
|---|---|---|---|
| fwhm_px (low) | **3.456** / 3.663 | **3.497** / 3.638 | 3.629 / — |
| n_stars (high) | 299 / **350** | 831 / **842** (−1.3 % = parity) | 156 / — |
| snr_per_sqrt_s (high) | **1.493** / 1.396 | 1.992 / **2.168** | 1.038 / — |
| delta_e_sky (low) | **0.086** / 0.335 (3.9×) | **0.256** / 0.655 (2.6×) | 0.145 / — |
| bg_gradient_pct (low) | **0.067** / 0.164 | **0.342** / 0.544 | 0.082 / — |
| peak/sky (high) | 14.0 / **24.3** | 42.2 / **52.5** | 16.5 / — |
| robustness | ok / ok | ok / ok | ok / **Siril FAILS** (atFindTrans) |

Verdict, quoted as matrix not adjectives: **fwhm 3/3, delta_e 3/3,
bg_gradient 3/3, snr 1/2, n_stars at parity on M45 and −15 % on Helix
(the standing AP-19 deficit), peak/sky behind on both comparable fields.**
Siril cannot produce an image at all on NGC 7023 (the known ≥6-star
refusal) while the one command stacks 15 of 20 (see below).  Wall time:
ours 188–544 s vs Siril 5–6 s — the finish chain (guided pass + NL-means +
chroma flatten on 3840×2160, CPU) dominates; speed is Chronos/AP-21's
lane, recorded here as the honest cost of "0 parameters including finish".

The `process` door itself held its promise on all three fields: 0 knobs,
`SELFCHK=OK`, and the "chose X because Y" report printed from the plan.

**Quality gate on real data (first field evidence):** NGC 7023's brain
threshold (5.0) dropped 5 of 20 frames (scores 3.6–4.9) — recorded per
frame in `ours.plan.json`; the master says `NFRAMES=15`.  Not silent, not
guesswork.

## 3. Three defects the acceptance found (all fixed)

1. **The self-check misfires on post-processed artifacts** (card 70
   semantics): the real Helix `*_finish.fits` (BE + neutralise + SCNR +
   chroma flatten) has a 0.033-ADU pedestal — beauty reads 0 of the
   visibly-present stars (p99 17.2, max 18086) and `delta_E` reads 78.7.
   Linear-contract metrics are INVALID on that state and do not fail safe.
   Fix: the LINEAR master gets the full check; a post-processed artifact
   gets the state-robust subset (NaN majority / saturation majority /
   degenerate content `p99.9 − p0.1 ≤ 0` — which still catches the
   all-zero artifact this self-check caught on day one).
2. **The command ingested its own outputs**: a second `process` run in one
   directory fed the first run's RGB outputs (no CFA metadata) as lights
   and died on `--register`.  The door now excludes its own master /
   `_finish` / `_sources` from the input set, loudly ("excluded N previous
   output file(s)") — idempotence for a one-command product.
3. **`SELFCHK` stamped only the finish artifact** — the science artifact
   (the master) must carry the verdict too; both are stamped now.

Script-side: the printed verdict column had inverted logic for
lower-is-better axes (the JSON numbers were always right) — fixed.

## 4. Reproduce

```
PYTHONPATH=src py -3.13 .zzscratch/accept_ap9.py     # 3 fields, ~25 min
py -3.13 -m pytest tests/test_self_check.py   tests/test_one_command_process.py -q
```
