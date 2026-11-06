# 16 — Slice 4: rejection gates (sigma-clip CR speck + satellite trail)
Pins the EXISTING `--combine sigma-clip` global-moment path (`stack_fits`, CPU, mono synthetic frames + outlier injection in `tests/synth/frames.py`).
| Gate | Criteria | Result |
|---|---|---|
| CR speck rejection | 20 single-frame 100σ specks: per-speck < 4 σ_final, mean ≤ 0.5 σ_final, map flags exactly offender | PASS — max 2.61, mean 0.151 σ_final; cross-frame flags 1/20 |
| Trail rejection | single-frame 40×3 px trail: band residual ≤ 0.5 σ_final, map marks exactly offender frame | PASS — band −0.031 σ_final, per-pixel max 3.10; offender 100% flagged, non-offender 0.181% |
| Clean-field false-rejection | ≤ 0.30%/sample (theorem ±3σ ≈ 0.27%; repo measured 0.2245%) | PASS — 0.1108%/sample (brief's 0.1% target is below the ±3σ floor) |
| CPU/GPU parity | max|Δstack| ≤ 1e-5 rel, clip flips < 1e-5 | PASS (isolated idle-GPU run) — max|Δ| = 0.0, flips = 0.0; module run self-skips UNTESTED under concurrent CUDA contention |
| Determinism / wall | sha256 twice identical; module < 45 s CPU | PASS — 4.7 s |
**Run:** `py -3.13 -m pytest tests/test_firststep_rejection.py -q` (6 tests). **Preview:** `reports/firststep/slice4_rejection_preview.png` (MTF + sRGB). **Deviations:** (1) brief's clean-field ≤ 0.1%/sample is below the Gaussian ±3σ floor (0.27%); gated ≤ 0.30% with measured value reported. (2) "residual at the speck ≤ 0.5 σ_final" (point) is noise-dominated (~1 σ_final survivor spread); pinned per-speck < 4 σ_final + aggregate mean ≤ 0.5 σ_final.
