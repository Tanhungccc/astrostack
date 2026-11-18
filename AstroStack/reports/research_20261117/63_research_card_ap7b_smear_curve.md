# Card 63 — AP-7b: the FWHM-vs-smear curve (the resolution gate's missing number)

Date: 2026-11-18 · Status: **measured — AP-7b done** · Roadmap: **AP-7b**
Question (card 52 / lesson S26): `r_max_px = 1.5` is a **shift-acceptance**
tolerance, not a resolution threshold — how much FWHM/peak does a given
residual smear actually cost?  Probe: one star field (σ = 2,2 px,
Seestar-like), smear injected as known sub-pixel phases, three routes
(`.zzscratch/diag_ap7b_smear_curve.py`): **floor** = exact Fourier shift of
the data (geometry only), **keys** = our warp's `cv2.remap INTER_CUBIC`,
**driz** = drizzle v2 core at the same phase.  Metrics at known star
centres, ratios to t = 0.

## 1. The curve (FWHM / peak, ratio to t = 0)

| t (px) | floor | keys (our warp) | drizzle v2 |
|---|---|---|---|
| 0,125 | 1,001 / 0,997 | 0,998 / 0,999 | 1,005 / 0,976 |
| 0,25 | 1,009 / 0,987 | 1,006 / 0,993 | 1,018 / 0,952 |
| 0,5 | 1,036 / 0,950 | 1,032 / 0,966 | 1,049 / 0,904 |
| 0,75 | 1,071 / 0,890 | 1,057 / 0,908 | 1,080 / 0,858 |
| 1,0 | 1,120 / 0,813 | 1,120 / 0,813 | 1,120 / 0,813 |
| 1,5 | 1,258 / 0,628 | 1,255 / 0,636 | 1,269 / 0,611 |

Sanity: t = 1,0 (integer shift) is identical on all routes — no kernel
touches an integer translation.

## 2. The three numbers the gate needed

1. **Resolution threshold: residual smear must stay ≤ ~0,4 px** for < 2 %
   FWHM growth (and ≤ 0,25 px for < 2 % peak loss).  This is the number
   S26 asked for; `r_max_px = 1.5` remains what it always was — a
   shift-acceptance bound.  Card 52's measured 0,80 px smear predicts
   +7…9 % FWHM on this curve — the measured −9,3 % is consistent.
2. **The blur is geometry-dominated**: our Keys warp sits within ~1,5 % of
   the pure-geometry floor at every phase — the kernel adds essentially
   nothing (H1's conclusion, from the other side).
3. **The drizzle-v2 reward is NOT sub-pixel fidelity at scale 1**: at
   partial phases the v2 core (pixfrac 1, square) loses MORE peak than
   Keys (0,976 vs 0,999 at t = 0,125).  At scale 2 on a single frame,
   keys-upsampled matches it in PSF shape; and drizzle's peak ≈ 0,25× is
   its flux-conserving unit behaviour, not a loss.  The v2 unlock should
   therefore rest on its actual value — dithered multi-frame upsampling,
   CFA routing, drop keys (its 825-frame acceptance) — not on translation
   fidelity.  Multi-phase dithered reward stays with the drizzle
   acceptance family, out of this curve's scope.

## 3. Verdict

AP-7b closes with the threshold measured (**0,4 px / 2 % FWHM**), the
`translation`-vs-`star` verdict of card 52 re-validated by curve (keep
`auto` → star preference as installed), and the drizzle-v2 clause reward
re-scoped to where it is real.  No code change.

## 4. Reproduce

```
PYTHONUTF8=1 py -3.13 .zzscratch/diag_ap7b_smear_curve.py
```
