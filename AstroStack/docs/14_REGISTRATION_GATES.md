# 14 — Slice 2: registration gates (translation truth + canary survival)

Slice 2 pins the EXISTING registration path (`stack_fits` with
`--register-grbg` / `registration_model="translation"`, device cpu — the
hierarchical estimator `estimate_translation_hierarchical` that replaced the
Nov-5 clip-bug path) against deterministic synthetic CFA frames
(`tests/synth/frames.py` shift mode + `tests/test_firststep_registration.py`).

**Gate results (2026-11-06, `py -3.13`):**

| Gate | Criteria | Result |
|---|---|---|
| G1 registration truth | 30 frames, shift error < 0.05 px incl. 60 px drift | PASS — mean 0.0186 px, max 0.0287 px; 60 px-drift frame error 0.0285 px |
| Canary survival | 30-frame canary, faint stars, flux preserved ≥ 99% | PASS — 16/16 stars, flux ratio mean 1.0113, min 1.0050 |
| GPU parity | CPU vs CUDA estimates < 0.12 px (same frames, idle GPU) | PASS (isolated run) — worst |delta| 0.0657 px; module run skipped UNTESTED while a foreign CUDA context held the GPU |
| Determinism | two identical runs → identical estimates | PASS — per-frame REG estimates identical; FITS data sha256 identical |
| G5 cost | module < 30 s CPU | PASS — 15–25 s |

**Preview:** `reports/firststep/slice2_registration_preview.png` (registered
30-frame synthetic stack, `scripts/render_master.py` defaults: MTF stretch +
sRGB).

**Run:** `py -3.13 -m pytest tests/test_firststep_registration.py -q`

**Notes:** shift fixtures are built so the green-superpixel plane is an exact
translate (full-res subpixel CFA shifts embed a sampling-phase artifact ≈ 0.1
px that is not a registration error); the large 60 px drift case is included
as a regression for the clip-bug class. GPU parity runs strictly sequentially
and self-skips when the GPU is busy.
