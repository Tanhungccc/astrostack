# Card 50 — measuring "better than Siril": a neutral head-to-head harness (AP-2)

Status: **implemented; first matrix measured on 4 fields** (§10) · Date: 2026-11-16
Successors: card 47 (measurement discipline), card 48/48b/49 (registration gates)
Roadmap items: **AP-2** (this card + harness), unblocks the acceptance gate of
**AP-4/AP-7/AP-9** · Evidence file: `50_beauty_metrics_golden.json` (this directory)

---

## 1. Question

The product goal (user, 2026-11-16) is: *one command, no manual knobs, an image
measurably better than Siril on the same data*. Before "better" can be a gate it
has to be a number. The repo already had `docs/03_PARITY/SIRIL_PARITY.md`, but
that is a **feature** matrix (present/absent), and every quality claim made in
cards 39–49 was a *within-our-own-pipeline* A/B (tiled vs fused, gate on vs off).
Nothing measured us against the competitor.

So the question of this card is narrow: **which numbers define "đẹp", how are they
computed so that neither pipeline gets an unearned advantage, and what does the
first run say?**

The card deliberately does **not** produce a composite verdict. Weighting
"sharp stars" against "clean background" against "true colour" is the user's call
(§7); publishing a single blended score before that decision would be the exact
self-deception the doctrine forbids.

## 2. Protocol (the fairness rules are the algorithm)

1. **Same inputs, both pipelines at their own default.** The claim being tested is
   the *autonomous* product, so neither side is hand-tuned. Ours:
   `stack --register --registration-model translation --engine auto`; Siril's:
   the scripted workflow in `bench_siril/run.ssf`
   (`link → register -2pass → seqapplyreg → stack rej 3 3 -norm=addscale`).
2. **Two knobs are pinned identical by hand**, because they change photometry and
   would otherwise confound the comparison: rejection = sigma 3/3, normalization
   = additive-with-scale (Siril's `-norm=addscale`; ours `--normalize addscale` — the
   IKSS estimator; note `--normalize` exposes the same family). Siril's default
   rejection type is `sigma` only when `rej k1 k2` is given, which is what the
   script does (source: `src/core/command_def.h`, `STR_STACK`).
3. **Every metric is measured at full sampling.** Our master is bilinear-debayered
   RGB (header `DEBAYER=BILINEAR`), so Siril's CFA master is put through the **same
   bilinear debayer** before any pixel-scale metric.  This is a *correction*: the
   first run (2026-11-16) compared a half-sampling green-mean plane (mean of the
   two green photosites — exact, no interpolation, but H/2 × W/2) against our
   full-sampling RGB plane, and produced a table claiming Siril found 4× more
   stars on M45 (207 vs 826).  Same pixel scale, same answer: 842 vs 826.  A
   metric that changes when you fix a sampling bug was never measuring what it
   claimed.  The green-mean plane survives only as a within-CFA diagnostic
   (`green_mean_diagnostic` in the JSON).
4. **Colour is therefore conditioned symmetrically**: one debayerer (ours,
   bilinear) for both sides, so ΔE isolates registration/stacking/normalisation
   rather than demosaicing.  Label: `colour_condition` in the JSON.
5. **Anti-self-deception, carried over verbatim from card 47**: isolated stars
   only (≥30 px to any neighbour), ≥24 px from the frame edge, non-saturating core
   (7×7 core < 0.98 · ceiling per channel), amplitude S/N ≥ 8 on every channel;
   cross-channel widths compared on a **fixed window**, never a σ-scaled one;
   growth curves share one aperture mask set and one common sky annulus; all
   reductions use robust statistics with `SE(median) = 1.2533·MAD/√n` — no naked
   means; **NaN is a state, not a value** (S22) so a coverage border cannot
   poison a statistic or fake a win.
6. **Both sides are measured on the same pixel budget.** `SNR` is reported per
   unit of *integration time* (summed exposure actually accepted into the master),
   because a pipeline that silently drops frames must not win a noise comparison
   for free. Frames dropped is itself a reported metric.
7. **Every run writes its command lines, versions and wall-clock into the JSON**,
   so any number in a report can be re-produced without reading this card twice.

## 3. The eight numbers

| # | Metric | Definition | Why it is in the set |
|---|---|---|---|
| 1 | `fwhm_px` | median Gaussian-equivalent FWHM of isolated stars, from second moments on a fixed 9×9 window, sky-subtracted with the common annulus | sharpness = registration + seeing preserved |
| 2 | `elongation` | median `a/b` of the same second moments | distinguishes "sharp" from "stretched by a bad shift" |
| 3 | `n_stars` | count of local maxima > sky + 10·MAD with the card-47 isolation/margin/saturation filters | a misaligned stack *splits* stars (card 48b: 160 vs 126 maxima) — so this catches what `n_peaks` alone cannot: read together with 1–2 |
| 4 | `snr_per_sqrt_s` | `median(star peak − sky)/σ_sky` on isolated stars, divided by `√(total accepted exposure)` | noise performance per minute of real sky time |
| 5 | `delta_e_sky` | median CIE76 ΔE of sky tiles against the neutral axis (a\*, b\* of the tile mean), after the §2.4 conditioning | colour fidelity / cast from normalization + calibration |
| 6 | `hot_residue` | count of >sky+50σ compact detections that appear in ≥80 % of the *inputs* but not in the reference star list | did the cosmetic/hot-pixel stage actually clean the frame |
| 7 | `bg_gradient_pct` | half peak-to-peak of a plane fitted to 8×8 sky-tile medians, **as a percentage of the sky level** (absolute ADU kept too) | masters live at different scales — Siril's came back with `sky_level ≈ 0.018` against our `≈ 1200` ADU, so only the relative form is comparable |
| 8 | `frames_kept / frames_dropped (+reason)`, `knobs_touched` | provenance counts, not image statistics | the product claim is *autonomy*; a pipeline that needs 6 flags has not won even if it looks sharper |

Deliberately **absent**: any stretched/scaled "beauty" number. Stretch is
display-side policy ([[Công thức stretch]]) and would let a contrast curve fake a
detection win.

## 4. Interface and file map

| file | role |
|---|---|
| `src/astrostack/qc/beauty_metrics.py` | **pure metric core** (numpy/xp-agnostic where possible): `measure_master(plane_or_rgb, *, exposure_s=…, ceiling=…)` → `BeautyMetrics`; no I/O, no subprocess |
| `scripts/bench_vs_siril_20261116.py` | orchestration only: build the Siril work dir + `.ssf`, run both pipelines, call the core, write JSON |
| `tests/test_beauty_metrics.py` | golden vectors (§5) |
| `reports/research_20261106/50_beauty_metrics_golden.json` | pinned expectations |

`BeautyMetrics` fields (all `float`, NaN when not computable): `fwhm_px`,
`fwhm_se`, `elongation`, `n_stars`, `snr_per_sqrt_s`, `delta_e_sky`,
`hot_residue`, `bg_gradient`, `nan_fraction`, `frames_kept`, `frames_dropped`,
`knobs_touched`, plus `notes: tuple[str, …]` for labelled degradations.

## 5. Test plan (the harness must be wrong in a testable way)

1. **Synthetic Gaussian field**: stars injected with FWHM 3.2 px on a flat sky ⇒
   measured `fwhm_px` within ±0.15 px, `elongation` within ±0.05, `n_stars` equal
   to the injected count that pass the isolation filters.
2. **Deliberately misaligned pair** (half the stars shifted 8 px) ⇒ `n_stars`
   rises and `fwhm_px` rises: the test pins the *direction* of the failure mode so
   the metric cannot be silently inverted later.
3. **Colour cast**: sky offset by (+6, 0, −6) ADU ⇒ `delta_e_sky` above a floor,
   and a neutral field below it.
4. **Gradient**: synthetic plane tilt of 0.4 ADU/px recovered within 20 %.
5. **Hot pixel**: static spikes surviving a 4-frame stack ⇒ `hot_residue` > 0; after
   `cosmetic_correction` ⇒ ≈ 0.
6. **NaN border** (S22 regression): a master with NaN holes reports finite
   statistics and a non-zero `nan_fraction` instead of NaN everywhere.
7. **Purity**: `measure_master` mutates nothing (input array compared before/after).

## 6. Performance budget (measured with this harness, 20 frames/field, 32 threads)

| step | wall time |
|---|---|
| Siril `link → register -2pass → seqapplyreg → stack rej 3 3 -norm=addscale` | **3.3–3.7 s** |
| ours `stack --register --engine auto` (fused route, card-49 gate included) | **6.1–20.1 s** |
| the metric core over both masters | ≈1–2 s per side |
| whole harness per field | 10–25 s |

Earlier drafts of this section carried invented numbers ("292 s"); they are
replaced by the row above because a perf budget that was never measured is not
evidence.  The open question is a **full session** (800+ frames), which belongs to
AP-9/AP-12, not to this card.

## 7. Open decision (the user's, not mine)

A composite `beauty_score` needs weights over metrics 1–7. Proposed default to
react to, **not applied anywhere in code**: sharpness 30 %, noise-per-time 25 %,
colour 20 %, flatness 15 %, artifacts 10 % — with `frames_dropped` and
`knobs_touched` as *gates* rather than weighted terms (a run that drops >25 % of
frames or needs extra flags cannot win regardless of score). Until this is
accepted, the harness prints the matrix and refuses to rank.

## 8. Fallback / refusals

No silent anything: if `siril-cli` is absent or the sequence step fails, the
harness exits with `SIRIL_UNAVAILABLE` and the reason, and does not emit a partial
comparison; if a master has fewer than 8 usable isolated stars the affected
metrics are NaN with a note (`insufficient_stars`) rather than a confident number.

## 9. Reproduce

```
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/bench_vs_siril_20261116.py \
    --name helix_lp --frames "bench_siril/in/Light_NGC 7293_10.0s_LP_*.fit" \
    --max-frames 20 --work C:/Users/LENOVO/AppData/Local/Temp/bench50 \
    --json reports/research_20261106/50_headtohead_helix.json
```

## 10. First result (2026-11-16, 20 frames/field, both pipelines at their defaults)

Evidence: `50_headtohead_helix_lp.json`, `50_headtohead_m45.json`,
`50_headtohead_helix_825.json`, `50_headtohead_ngc7023.json`.
**Honest headline: we do not beat Siril yet.** Three axes won, two lost, and both
losses are specific enough to be worked on:

| metric | helix_lp | m45 | helix_825 (offset 400) | tally |
|---|---|---|---|---|
| `fwhm_px` Siril / ours | 3.663 / **3.521** | 3.638 / **3.558** | 3.570 / **3.506** | **ours 3/3** (−3.9 %, −2.2 %, −1.8 %) |
| `elongation` | **1.127** / 1.140 | **1.108** / 1.143 | 1.144 / **1.142** | Siril 2/3 |
| `n_stars` | **350** / 261 | **842** / 826 | **276** / 224 | **Siril 3/3** (ours −25 %, −2 %, −19 %) |
| `snr_per_sqrt_s` | 1.396 / **1.595** | **2.168** / 2.034 | 1.524 / 1.512 | split, ~tie |
| `delta_e_sky` | **0.335** / 1.243 | **0.655** / 1.696 | **0.108** / 0.825 | **Siril 3/3, by 3–8×** |
| `bg_gradient_pct` | 0.164 / **0.067** | 0.544 / **0.338** | 0.641 / **0.317** | **ours 3/3** |
| `hot_residue` | 0 / 0 | 0 / 0 | 0 / 0 | tie |

**Robustness, measured not claimed**: on NGC 7023 (20 × 20 s) Siril produced **no
master at all** — `atRecalcTrans: only 5 stars in list(s), require at least 6`, its
asterism matcher refusing the field — while our pipeline stacked NSTACK=20 in
6.1 s on the same inputs.  The harness records `siril_status: failed` and keeps
going; a comparison where one side is absent is still a result.

Where the two losses go:

1. **`delta_e_sky` 3–8× worse on a linear master, with no colour calibration on
   either side.** Something in our normalization/debayer path leaves a larger sky
   chromatic offset than Siril's `-norm=addscale`.  **AP-5** is now judged by this
   number moving, not by the feature existing.
2. **`n_stars` 19–25 % lower on both Helix samples while FWHM is *better*** —
   tighter stars, fewer of them passing S/N ≥ 8 + isolation.  Candidates, in test
   order: the σ used by the floor (our sky ≈1200 ADU vs Siril ≈0.018 — check the
   MAD is not inflated by the gradient we carry), faint-peak loss through the
   fused rejection, and debayer smoothing.  **AP-7** gets the gate: reach Siril's
   `n_stars` without giving back FWHM.

Read §2.3 and §6 together with this table: the harness's first run produced a
*wrong* comparison (half-sampling) and this card carried *unmeasured* timings.  The
artifacts caught both — which is the only reason the table above is worth quoting.
