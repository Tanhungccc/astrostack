# Card 47 — PSF chromatism: re-checking the "PSF Diagnostics" proposal, and the starless NGC7293 masters

**Date:** 2026-11-16 · **Status:** measured, **P0 gate implemented + green** (see §4)
**Probe:** `scripts/probe_psf_chromatic_20261116.py` (read-only, optional `--json`, exit 2 = field has no usable sample)
**Gate:** `src/astrostack/celestial/calib/star_integrity.py` + `tests/test_star_integrity.py`
**Evidence:** probe output on M45 / NGC7023 / M33 / Helix (both the stale and the clean master), L1x XP packs,
`data/calib/spcc_response_bench/{seestar,seestar_lp,wb_avg_spiral}.json`
**Related:** card 43 §12, card 44 (PCC v2), vault `20_Modules/registration.md`, `40_Operations/Real data and verification.md`

> Language note (standing directive 2026-11-16): new research cards are written in English.
> Existing Vietnamese vault pages stay as they are until a deliberate sweep.

---

## 1. Question

The proposed next step ("PSF Diagnostics") rested on three claims:

1. The Seestar **Blue channel PSF is broader than Red** (chromatic aberration / blue bloat), so that
   error is baked into the fluxes PCC uses;
2. Measured r25/r10 (0.986 R vs 0.959 B) proves claim 1;
3. FIX: per-channel σ / an empirical chromatic curve-of-growth aperture correction in `psf_photometry.py`.

Task: verify by measurement, not by reasoning.

## 2. Method (anti-self-deception)

* Sample: isolated stars ≥30 px, edge margin ≥24 px, **non-saturating** (7×7 core < 0.98·ceiling in every
  channel), amplitude/noise S/N ≥8 on **all three channels**, 40–60 brightest stars.
* Per-channel width: Gaussian σ scan 0.8–8.0 step 0.2 in a **FIXED 12 px window**.
  Reason: `psf_photometry.estimate_psf_sigma` uses a σ-dependent (4σ) window, so cross-channel
  comparison with it is meaningless — measured 2026-11-16 it returns R=2.50/G=1.30/B=1.50 px on M45
  (wrong direction) while the fixed window gives 1.6/1.4/1.6, confirmed by moments.
* Growth curve: **identical masks** for the three channels + **one** common background annulus
  [14, 20] px (outside every measured radius ≤12 px) ⇒ the channel difference can only be shape,
  never background handling.
* Statistics: median ± SE(median) = 1.2533·MAD/√n, paired per star.
* PCC: repeated-median fit (engine v2) on `crg/cbg` from XP spectra × response, white reference
  `sed:wb_avg_spiral`; K reported with **G=1** (K is only meaningful as a ratio — Siril normalises
  max→1, our engine likewise ⇒ the two must be re-normalised into the same gauge before comparing;
  that comparison error is fixed in this card).

## 3. Measurements

### 3.1 Channel chromatism: **does not exist as the proposal describes it**

| Field | scanned σ median R,G,B (px) | Δσ(B−R) ± SE | frac(σ_B>σ_R) | Δconc(B−R) ± SE (dex) | ΔCOG(B−R) (dex) |
|---|---|---|---|---|---|
| M45 (60 stars) | 1.6, 1.4, 1.6 | **0.000 ± 0.032** | 17% | **+0.0059 ± 0.0077** | −0.0049 ± 0.0009 |
| NGC7023 (Siril, 60) | 2.0, 1.8, 2.0 | 0.000 ± 0.000 | 3% | +0.009 ± 0.002 | −0.021 ± 0.002 |
| M33 (Siril, 60) | 1.6, 1.4, 1.6 | 0.000 ± 0.032 | 23% | −0.004 ± 0.006 | −0.009 ± 0.001 |
| Helix **clean** (825f `star_2key`, 40) | 1.4, 1.4, 1.4 | 0.000 ± 0.040 | 18% | **+0.0316 ± 0.0050** | −0.0025 ± 0.0018 |

> ⚠ Δconc is **sample-size sensitive**: on the same nested M45 sample, n=40 gives +0.0262 ± 0.0089
> while n=60 gives +0.0059 ± 0.0077 (>2σ apart ⇒ heavy tail). So no conclusion is drawn about its
> magnitude. What holds: **no field shows B broader than R at any significance**
> (Δσ(B−R) = 0 ± 0.03–0.04 px in all four fields; |Δconc| ≤ 0.03 dex with a field-dependent sign,
> negative even on M33) — and where Δconc is positive (M45, Helix) the extended channel is **RED**.

* Δσ(B−R) = **0** everywhere (≤0.04 px ≈ 2% of width) ⇒ no blue bloat.
* The sign of Δconc is **positive** (B is *more concentrated* than R between 2 and 6 px) ⇒ the **RED**
  channel is the extended one — exactly the UV/IR-leak / red-halo signature that the response curve
  already carries. The proposal inverted its own data: the r25/r10 numbers it quotes
  (0.986 R vs 0.959 B) themselves say R is more extended than B; that was a reading error, not a
  measurement disagreement.
* Size of the flux effect: measured aperture correction ≤3% (COG 6→12 px), and for Gaussian-fit flux
  the width-mismatch bias is only 2σ_fσ_t/(σ_f²+σ_t²)−1 ≈ 0.4% (σ ratio 1.2).
  ⇒ **Proposal item 3 (chromatic COG correction): rejected.**

### 3.2 Shape *does* track the per-star residual — but it is not the global systematic

On M45 (n=60): corr(residual B/G, Δconc(B−R)) = **+0.67** (slope 1.00 dex/dex),
corr(residual, σ_G) = +0.58, corr(residual, Δσ(B−R)) = −0.65 — stars whose profile deviates from the
model get deviating colours too. On the clean Helix master these correlations **vanish**
(−0.09 / +0.12 / +0.06). Reading: on good data PSF shape is not the driver; the M45 correlation
concentrates in the brightest stars (narrow colour baseline).

### 3.3 The three things that actually move K (5–20× larger than chromatism)

**(a) The photometric estimator** (same stars, same catalogue colours):

| Field | E0 PSF, shared σ | C1 PSF, per-channel σ | A1 aperture r=6 px |
|---|---|---|---|
| M45 (n=60) | (0.825, 1, 1.412) dex (0.051, **0.095**) | (0.688, 1, 1.187) (0.026, 0.045) | **(0.684, 1, 1.169) (0.016, 0.033)** |
| Helix clean (n=40) | (0.829, 1, 0.934) (0.052, 0.028) | (0.781, 1, 0.932) (0.052, 0.031) | **(0.745, 1, 0.915) (0.037, 0.020)** |
| NGC7023 (n=60) | (1.163, 1, 1.761) (0.019, 0.022) | (1.083, 1, 1.647) (0.018, 0.034) | (1.098, 1, 1.572) (0.012, 0.017) |
| M33 (n=60) | (0.798, 1, 1.180) (0.050, 0.064) | (0.692, 1, 1.055) (0.034, 0.045) | (0.693, 1, 1.024) (0.012, 0.047) |

⇒ The estimator moves K by 10–25% **and** cuts scatter up to 2.9× (M45 B/G 0.095→0.033 dex).
Chromatism moves it by ≤3%.

**(b) The white reference** — clean Helix, full engine sample (n_good=763):
`teff:6500` → K_R=0.920; `sed:wb_avg_spiral` → K_R=0.776 (**18% swing**), K_B stable at 0.93.

**(c) Sample / colour baseline** — M45: K_B=1.12 at n=675 (mag≤14) but 1.41 for the 60 brightest stars
(cbg spans only 0.61–0.69 ⇒ extrapolation). Isolation at 30 px vs none: ~1% ⇒ **blending is not the driver**.

### 3.4 P0 FINDING — the NGC7293 masters used for benchmarking contain **no stars**

| File | max/sky | peaks>10·MAD | star retention (aperture, vs one frame) | PCC v2 n_good/2335 |
|---|---|---|---|---|
| `NGC7293_master_v3.fits` (REGMODEL=TRANSLATION, MEAN, 825f) | **1.75** | 48 | **0.046** | **14** |
| `NGC7293_master_v2.fits` (WINSOR) | 1.14 | — | — | — |
| single frame (`_gate_refs/NGC7293_ref1f`) | 17.75 | — | 1.00 (definition) | — |
| `ngc7293_825_star_2key.fits` (SIGMA, 825f) | **13.55** | 748 | — | **763**, dex (0.083, 0.062) |
| 50f re-stack, `--register-grbg --registration-model star` | 13.32 | 520 | 0.766 | 450, dex (0.098, 0.076) |
| 50f re-stack, `--registration-model translation` | 10.53 | 397 | 0.615 | 390 |

Registration audit on the production CPU path (`estimate_translation_hierarchical`, first 20 frames of
the session): **11/19 frames return exactly (0.00, 0.00)** while the truth (star matching, independently
confirmed by a flux grid search) is (−16,−60), (−23,+54), (−77,+8) ⇒ median error **59.4 px**, max 78.6 px.
The session dithers/re-centres in clusters of ~5 frames.

The root cause is **already documented** in the vault (`20_Modules/registration.md`: static sensor pattern
beats zero-lag; Eagle 475/475, NGC7293 681/780) and `cfa.py:345-347` describes `use_origin` *voluntarily*
overwriting the window peak with (0,0) when zero-lag is stronger. That is a silent wrong answer, which
violates doctrine #5 (AGENTS): the estimator measured a correct number and the plumbing discarded it
without raising.

Consequence: every conclusion of the type "NGC7293 is a pathological field (bright background, aperture
flood, scatter ≈46)" (card 43 §12 — the motivation for writing `psf_photometry.py`) and the Siril
head-to-head on this field were built on an **input with no stellar signal left**. On the clean master the
plain aperture r=6 estimator gives dex 0.037/0.020 — no flood at all.

## 4. Verdict and priority order (replacing "PSF Diagnostics")

* **P0 — star-integrity gate — DONE (2026-11-16).** New pure module
  `celestial/calib/star_integrity.py::measure_star_integrity` (sky = median(G),
  peak/sky = max(G)/sky, peaks > 10·MAD; threshold `min_peak_sky_ratio = 2.0` sourced in
  its docstring). Called at the top of `pcc_v2.compute_pcc_v2`, **before** the catalogue
  lookup, raising the typed `PCCv2Error("no_stellar_signal", …)`; through
  `photometric_color_calibration_v2` it degrades as a *labelled* fallback
  (`provenance.fallback_reason`), and `params.require_stellar_signal=False` is the
  documented diagnostics opt-out.

  Verification on the real files (engine, `mag_limit=14`, whiteref `sed:wb_avg_spiral`):

  | Master | integrity | result |
  |---|---|---|
  | `NGC7293_master_v3.fits` | peak/sky **1.75**, 48 peaks | **REFUSED** `no_stellar_signal` |
  | `NGC7293_master_v2.fits` | peak/sky **1.14**, 33 peaks | **REFUSED** `no_stellar_signal` |
  | `ngc7293_825_star_2key.fits` | peak/sky 13.55, 748 peaks | K=(0.776, 1, 0.932) dex (0.083, 0.062) n_good 763 |
  | `M45_master_v3.fits` | peak/sky 39.26, 2189 peaks | K=(0.782, 1, 1.113) dex (0.056, 0.080) n_good 1400 |
  | 50f re-stack (`--registration-model star`) | peak/sky 13.32, 520 peaks | K=(0.823, 1, 0.924) dex (0.098, 0.076) n_good 450 |

  Tests: `tests/test_star_integrity.py` (8) — healthy vs noise-only field, boundary
  (ratio ≈ 3.7 passes, 1.5 fails), non-positive sky, channels-first `(3,H,W)` rejected
  loudly, gate precedes the catalogue call, opt-out reaches `l1x_unavailable`, and the
  constants/docstring are pinned. Full suite: **1589 passed, 23 skipped** (2026-11-16).
  Remaining P0 work (procedural, not code): mark the stale `NGC7293_master*.fits` as
  not-for-photometry and re-run the Siril head-to-head on `ngc7293_825_star_2key.fits`.
* **P1 — the estimator is the real "PSF" work.** Measure-first A/B: PSF fit (shared σ) ↔ aperture
  r=kσ ↔ hybrid (aperture flux with model background + COG tie-out). Gate: scatter down ≥1.5× and
  |ΔK| ≤ 5% against a reference field; one-algorithm-one-implementation, no engine merge without parity proof.
* **P2 — white-reference sensitivity must be an output, not a hidden variable.** Report K for
  `teff:6500` plus ≥1 galaxy SED and put the spread (measured: 18% on Helix K_R) into `sigma_gains` /
  provenance as a systematic.
* **P3 — chromatism guardrail (cheap, not a project).** Record `sigma_rgb` and `dconc_BR` in PCC
  provenance; flag when |Δσ| > 0.15 px or |Δconc| > 0.05 dex. **Drop** the standalone
  per-channel-amplitude+σ "blue bloat correction" card.
* **P4 — API hygiene (source read, fix needed).** `synphot.load_sensor_profile` names the curve
  `sensor×filter` while `values` do **not** include the filter (synphot.py:129-137). It is only correct
  when the caller multiplies the returned `filt` list itself (pcc_v2 does). A name/value mismatch is a trap
  for the next caller: multiply eagerly or rename.
* **P5 — `estimate_psf_sigma` must not be used for cross-channel width comparison** (σ-dependent window);
  add the warning to its docstring or expose a fixed-window variant (the probe's `chan_scan` is the reference).

## 5. Reproduction

```bash
# 1) chromatism + estimator A/B (M45, clean Helix)
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_psf_chromatic_20261116.py \
  --master D:/tapcode/astro_masters/M45_master_v3.fits --name M45 \
  --master D:/tapcode/astro_masters/ngc7293_825_star_2key.fits --name Helix_clean --max-stars 60

# 2) master integrity + registration audit (needs the original frames)
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_psf_chromatic_20261116.py \
  --master D:/tapcode/astro_masters/NGC7293_master_v3.fits --name Helix_stale \
  --frames "D:/tapcode/AstroStack/bench_siril/in/Light_NGC 7293_10.0s_LP_*.fit"
# exit 2 = no usable sample, which is itself the finding

# 3) re-stack 50 frames to compare retention
PYTHONPATH=src PYTHONUTF8=1 py -3.13 -m astrostack.cli stack bench_siril/in out_star.fits \
  --register-grbg --registration-model star --combine mean --overwrite --tile-mb 64

# 4) engine PCC on the clean master
PYTHONPATH=src PYTHONUTF8=1 py -3.13 - <<'EOF'
# compute_pcc_v2(..., PCCv2Params(mag_limit=14, white_ref='sed:data/calib/spcc_response_bench/wb_avg_spiral.json'),
#                 sensor_profile='data/calib/spcc_response_bench/seestar.json')  -> n_good=763, dex=(0.083,0.062)
EOF
```

## 6. Budget / risks

* Probe ≈ 2–4 min per field, CPU only, no writes unless `--json`.
* Measurement risks: (a) 40–60 bright stars ⇒ narrow colour baseline, K drifts — cross-checked against
  n=675/1210 runs (§3.3c); (b) nebular background inflates moments — hence the fixed-window scan plus the
  common-mask aperture; (c) reference gains from Siril must be re-normalised into the same gauge before
  comparison (fixed here).
