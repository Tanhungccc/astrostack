# SIRIL FORENSICS — where the 46 % ring signal comes from (acceptance_825)

Date: 2026-11-05. Lane: pure forensics, no `src/` changes.
Data: the SAME 150 frames as the acceptance run (`reports/acceptance_825/test150/light0001..0150.fit`,
3840x2160 GRBG CFA uint16, FILTER=LP), copied to `reports/acceptance_825/siril_forensics/`.

## Method

Siril 1.2.6 (`siril-cli.exe -s`) ran the known-good recipe stage by stage in the forensics
workdir, keeping every intermediate:

```
calibrate light -cfa -equalize_cfa -debayer   -> pp_light0001..0150.fit  (3,3840,2160) f32, ADU/65535
register pp_light                             -> r_pp_light0001..0150.fit
stack r_pp_light rej 3 3 -norm=addscale -output_norm -rgb_equal -out=result -> result.fit
```

Every stage was measured with `scripts/ring_snr.py` (`ring_snr(path, cy=1880, cx=1089)`)
at the FIXED box (cy=1880, cx=1089) — the blob ring_snr auto-locates on our v11 master
(0.619 / frac 0.90 %, the mission's "ours" numbers). Note: Siril's master auto-locates at
(1873,1063) and scores **1.738** there — that is the acceptance number; at the fixed box
the same file scores 1.691. All numbers below use the fixed box so stages are comparable.
`frac_ring = (ring_med - local_med)/local_med` on the green plane (ring_med = DoG-masked
median in the 130x130 box); `frac_box` = same but with the plain (mask-free) box median.
ADU-eq = value x 65535 for the normalized (0..1) stages.

My rerun reproduced the acceptance run bit-for-bit at the metric level:
`result.fit` == `siril_ref/result_150.fit` (SNRloc 1.691, frac_ring +0.4683 both).

## Stage table (all values ADU-equivalent; green plane; fixed box)

| stage | bg (annulus med) | ring_med | box_med | sigma_annulus | SNRloc | frac_ring | frac_box |
|---|---|---|---|---|---|---|---|
| raw indiv light0001 (CFA)   | 1197.0 | 1234.0 | 1206.0 | 60.9 | 0.608 | +3.09 % | +0.75 % |
| raw indiv light0002 (CFA)   | 1199.0 | 1231.0 | 1209.0 | 61.2 | 0.523 | +2.67 % | +0.83 % |
| raw indiv light0003 (CFA)   | 1199.0 | 1227.0 | 1209.0 | 62.0 | 0.452 | +2.34 % | +0.83 % |
| raw mean20 (debayered)      | 1200.3 | 1216.3 | 1206.4 | 18.3 | 0.874 | +1.33 % | +0.51 % |
| cal indiv pp_light0001      | 1199.1 | 1228.9 | 1206.5 | 43.1 | 0.694 | +2.50 % | +0.63 % |
| cal indiv pp_light0002      | 1200.9 | 1227.0 | 1209.7 | 43.0 | 0.615 | +2.20 % | +0.79 % |
| cal indiv pp_light0003      | 1200.9 | 1221.9 | 1209.6 | 43.7 | 0.494 | +1.80 % | +0.78 % |
| cal mean20                  | 1200.3 | 1217.2 | 1206.5 | 17.4 | 0.974 | +1.41 % | +0.54 % |
| reg indiv r_pp_light0001    | 1199.1 | 1228.9 | 1206.5 | 43.1 | 0.694 | +2.50 % | +0.63 % |
| reg indiv r_pp_light0002    | 1201.1 | 1227.2 | 1210.1 | 41.6 | 0.637 | +2.20 % | +0.79 % |
| reg indiv r_pp_light0003    | 1201.1 | 1232.5 | 1210.0 | 40.9 | 0.778 | +2.65 % | +0.78 % |
| reg mean20                  | 1201.7 | 1217.2 | 1210.2 | 12.2 | 1.257 | +1.27 % | +0.69 % |
| **stack result.fit (Siril 150f)** | **77.4** | **113.6** | **101.2** | **21.4** | **1.691** | **+46.83 %** | **+30.81 %** |
| ref ours ngc7293_v11 (same box) | 1196.8 | 1207.6 | 1201.9 | 17.4 | 0.619 | +0.90 % | +0.42 % |

Reading: the mask-free ring signal above background (box_med - bg) is ~9-10 ADU in EVERY
individual frame (raw, cal, reg alike) and ~13-17 ADU in every 20-frame mean stage; the
DoG-masked frac_ring of noisy single frames (mask only 40-314 px) rides on noise and reads
high (1.8-3.1 %) — the mask-free frac_box is the comparable per-frame number (0.63-0.83 %
everywhere). Siril's calibrate (`-equalize_cfa`) and register do NOT amplify the ring per
frame: cal/reg rows match raw within noise. What changes in result.fit is (a) the background
collapses 1190 -> 77 ADU-eq and (b) contrast scales x2.5-2.8 — both produced inside the stack
output stage only.

## Stack-flag bisection + numpy replication (the exact transform)

All stacks of the same 150 r_pp_light frames, same fixed box:

| variant | bg | ring signal (ring_med-bg) | sigma_annulus | frac_ring | SNRloc |
|---|---|---|---|---|---|
| numpy mean of 150 (straight average)            | 1191.3 | 12.8 | 7.6 | +1.08 % | 1.694 |
| numpy avg of (f_i - med_i,channel)              | 3.6    | 12.8 | 7.6 | +357.9 % | 1.694 |
| previous + (x-min)/(max-min) [a]                | 2493.8 | 31.8 | 18.8 | +1.27 % | 1.694 |
| Siril `rej 3 3` (no flags; docs: default norm = additive+scale) | 1190.1 | 12.8 | 7.6 | +1.08 % | 1.690 |
| Siril `rej 3 3 -nonorm` (true no-norm)          | 1190.1 | 12.8 | 7.6 | +1.08 % | 1.690 |
| Siril `-norm=addscale`                          | 1176.4 | 14.0 | 8.3 | +1.19 % | 1.691 |
| Siril `-norm=addscale -output_norm`             | 106.3  | 32.4 | 19.2 | +30.48 % | 1.691 |
| Siril `-rgb_equal` alone                        | 1190.1 | 12.8 | 7.6 | +1.08 % | 1.690 |
| Siril full flags (`... -rgb_equal -output_norm`) = result.fit | 77.4 | 36.2 | 21.4 | +46.83 % | 1.691 |

Mechanism, flag by flag (note [a] explains the numpy min-max row):

1. `-norm=addscale` (and Siril's default stacking normalization) is **background-neutral**:
   it normalizes each frame as `(f - loc_i)*scale_i + loc_ref` — the reference background is
   ADDED BACK, so bg stays ~0.018 (1190 ADU-eq). (Proof by contrast: my numpy
   `mean(f_i - med_i)` keeps bg at 3.6 ADU-eq and frac_ring explodes to +358 % — Siril does
   NOT do that.) Ring signal, noise and SNRloc are unchanged (x1.09 at most).
2. `-output_norm` rescales the result into [0,1] via `(x-min)/(max-min)` (docs: "applies a
   normalization to rescale result in the [0,1] range"). The range is star-dominated
   (max ~0.40, min ~ bg-5sigma), so this is one uniform gain k = 1/(max-min) ~ 2.5 on the
   whole image — signal AND noise x2.53 (12.8->32.4, 7.6->19.2 ADU-eq) — while the background
   lands at only ~5 sigma above the new zero: bg 1190 -> 106 ADU-eq (x0.089).
   frac_ring: 1.19 % -> 30.48 %. **SNRloc unchanged (1.691).**
3. `-rgb_equal` "uses normalization to equalize color image backgrounds" (docs): G background
   x0.73 (106 -> 77 ADU-eq), contrast another x1.12. frac_ring -> **46.83 %**. **SNRloc still 1.691.**

[a] my numpy min-max row lands its background HIGH (2494 ADU-eq) because its min is a deep
negative outlier (debayer undershoot at -0.0153), unlike Siril's stack whose min sits ~5
sigma below the background — this row shows the other weakness of a min-max stretch: where
the background lands depends entirely on the most negative pixel in the image. It still
applies the same x2.5 contrast gain (signal 12.8 -> 31.8, sigma 7.6 -> 18.8) and leaves
SNRloc at 1.694.

SNRloc is INVARIANT (1.690-1.694) across every variant — it is a signal/sigma ratio, and the
flags only apply offset+gain. The 46 % "ring signal" is a background-crush display artifact,
not created signal.

## KEY answer

**The ring signal does NOT appear in individual pp_light frames (Siril's calibrate +
equalize_cfa does NOT amplify it per frame), and it does NOT appear at register either. It
appears — as a fraction of background — only through the stack OUTPUT flags
`-output_norm` + `-rgb_equal`.**

- Individual pp_light frames: frac_ring 1.8-2.5 %, frac_box 0.63-0.79 % — same as raw
  individuals (2.3-3.1 % / 0.75-0.83 %). equalize_cfa is background-neutral.
- cal mean20 (1.41 %/0.54 %) vs reg mean20 (1.27 %/0.69 %): registration changes nothing.
- Registered frames ARE on the raw grid: NCC of the brightest compact star (at y,x = 3118,1282
  in pp_light0001) gives shift (dy,dx) = (0,0) with NCC peak 0.92-1.00 for
  pp1-vs-rpp1, pp1-vs-pp2, pp1-vs-pp3, rpp1-vs-rpp2, rpp1-vs-rpp3, rpp1-vs-rpp150 — the
  sequence has no drift and Siril's resampling is effectively a no-op (r_pp_light0001 is
  bit-identical in stats to pp_light0001).
- The stack integrated ALL frames: log lines "Total: 0 failed, 150 registered.",
  "Rejection stacking complete. 150 images have been stacked.",
  "Integration of 150 images on 150 of the sequence" (same in the original test150/siril.log).
- Decisive cross-check: a straight numpy average of the 150 registered frames scores
  SNRloc 1.694 / frac_ring 1.08 % — statistically identical to Siril's full-flag master
  (1.691 / 46.83 %). Nothing in Siril's pipeline creates ring SNR that plain averaging
  doesn't already give.

**Implication for us:** our v11 master at the same box has ring signal 10.8 ADU vs the plain
average's 12.8 ADU (85 % — nearly fine) but annulus sigma 17.4 ADU vs 7.6 ADU (2.3x noisier),
which is the whole 0.62-vs-1.69 gap. Our pipeline's problem is stack noise (and note: v11's
green max is only 1415 ADU over bg 1198 — its dynamic range is compressed, so it is not a
plain linear average; if per-frame sigma is 43.1 ADU, sigma 17.4 corresponds to effectively
averaging ~7 frames' worth of noise), NOT a missing ring signal and NOT anything Siril's
normalization does.

## Recipe for us to replicate Siril's master

Debayer each raw GRBG frame to RGB and scale ADU/65535 (Siril's calibrate here is
offset-neutral: no darks/flats exist in the dir, `-equalize_cfa` only equalizes the four
Bayer sub-channel background levels per frame — measured background-neutral for the ring);
register against frame 1 (the frames are already aligned to the raw grid, shifts = 0, so
registration is a no-op); then SIGMA-REJECTED AVERAGE all 150 frames (`rej 3 3`; plain
`-norm=addscale` is fine — it adds the reference background back and is SNR/bg-neutral).
That average IS Siril's master informationally: SNRloc 1.69, frac_ring 1.08 %. Finally, for
the Siril LOOK, apply `-output_norm` + `-rgb_equal` semantics: `out = (f - min)/(max - min)`
(one global min-max stretch, k~2.5 — crushes bg to ~5 sigma ~ 106 ADU-eq and multiplies
signal+noise x2.5), then per-channel background equalization (G bg x0.73). This changes only
offset/gain — frac_ring goes 1.1 % -> 46.8 % because the denominator (background) collapsed,
while SNRloc stays 1.69. For a FAIR comparison against our stacks, compare at fixed box
without the min-max stretch: the target to beat is SNRloc 1.69 / frac_ring ~1.1 %.

## Artifacts (all under `reports/acceptance_825/siril_forensics/` unless noted)

- `forensics.ssf`, `bisect_*.ssf` — Siril scripts; `siril_cli_stdout.log`, `bisect_*.log` — logs
- `pp_light*.fit`, `r_pp_light*.fit`, `result.fit` — intermediates (kept)
- `raw_mean20.fits`, `cal_mean20.fits`, `reg_mean20.fits` — 20-frame stage means
- `npl_mean150.fits`, `np_addscale150.fits`, `np_addscale_outnorm150.fits` — numpy replications
- `bisect_nonorm.fit`, `bisect_truenonorm.fit`, `bisect_addscale.fit`, `bisect_add_on.fit`, `bisect_rgbeq.fit`
- `forensics_measure.py`, `bisect_measure.py`, `forensics_png.py` — measurement scripts
- `forensics_results.json`, `bisect_results.json` — machine-readable results
- `../SIRIL_FORENSICS.png` — 2x2 eyeball panel (raw-mean / cal-mean / reg-mean / stack, same
  per-panel linked STF: c0 = med-2.8sigma_robust, c1 = med+2.8sigma_robust, midtone target 0.25;
  the stack panel's white corners are the LP gradient amplified by the same bg-crush the flags apply)
