# 15 — Slice 3: normalize + combine gates (addscale / weighted / opt_wmean)

Slice 3 pins `stack_fits` normalize `--normalize addscale` (global IKSS median/MAD preflight) and combine `weighted`/`opt_wmean` against deterministic synthetic lights with per-frame scale/offset ground truth (`tests/synth/frames.py` variation mode; `tests/test_firststep_normalize_combine.py`).

| Gate | Criteria | Result |
|---|---|---|
| N1 normalize addscale | mono: sky ≈ reference ± 2%, per-star flux ± 5%; unnormalized control must be > 2% off | PASS — sky −0.02%, flux mean +2.2% (max 3.2%); control +9.3% |
| N2 CFA no color cast | GRBG cfa_split: R/G/B sky planes within 1 ADU of each other and of the reference ± 2% | PASS — spread 0.08 ADU, max dev 0.02% |
| W1 weighted SNR | known inverse-variance weights via `--quality-from`: combined σ matches 1/√(Σ 1/σᵢ²) ± 2%; sky matches analytic weighted mean ± 2% | PASS — σ 16.50 vs 16.49 (−0.03%); sky +0.002% |
| O1 opt_wmean | equals analytic winsorized mean (kappa=4) ± 1e-4; truth ± 2% sky / ± 5% flux | PASS — allclose 1e-4; sky +0.001%, flux max 2.4% |
| D1/G5 determinism + cost | identical runs → identical FITS data sha256; module < 30 s CPU (py -3.13) | PASS — sha256 equal; 15.0 s |

**Run:** `py -3.13 -m pytest tests/test_firststep_normalize_combine.py -q` · **Preview:** `reports/firststep/slice3_combine_preview.png` (16-frame synthetic normalize+mean stack, MTF + sRGB).
