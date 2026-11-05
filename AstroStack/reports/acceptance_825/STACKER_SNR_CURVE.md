# Ring-SNR growth curve -- does the AstroStack CLI stack destroy ring signal?

_Generated 2026-11-05 07:02 by `scripts/snr_growth.py` (measurement lane; no src/ changes)._

**Setup.** Data: `reports/acceptance_825/test150/` (NGC 7293, 3840x2160 uint16 GRBG lights, first N frames per point). Metric: `scripts/ring_snr.py::ring_snr` on the green plane, blob pinned at **cy=1880, cx=1089** for every master; `ring_snr_local` = (ring median - local annulus median) / local annulus std (scale-free, comparable across normalization).

CLI runs: `--device cuda --tile-mb 256 --workers 31 --overwrite --register-grbg --cfa-pattern GRBG --registration-model translation --normalize addscale` with `--combine mean | sigma-clip | weighted_sigma_clip --weight auto`. Pure-mean baseline: `astrostack.cfa.debayer_any_pattern` (GRBG bilinear), identity alignment, plain numpy mean -- no CLI, no registration, no normalization.

## Ring SNR vs frame count

| N | pure-mean (numpy, identity align) | our-mean (CLI) | our-sigma-clip (CLI) | our-WSC (CLI, weight auto) |
|---|---|---|---|---|
| 10 | 0.945 | 0.932 | 0.941 | 0.912 |
| 30 | 0.815 | 0.866 | 0.932 | 0.903 |
| 60 | 0.317 | 0.324 | 0.327 | 0.336 |
| 100 | 0.256 | 0.266 | 1.222 | 0.832 |
| 150 | 0.760 | 0.578 | 0.597 | 0.548 |

## Local background std vs frame count (lower = less noise)

| N | pure-mean (numpy, identity align) | our-mean (CLI) | our-sigma-clip (CLI) | our-WSC (CLI, weight auto) |
|---|---|---|---|---|
| 10 | 19.94 | 18.92 | 19.35 | 19.83 |
| 30 | 18.11 | 16.53 | 16.76 | 16.75 |
| 60 | 19.64 | 16.95 | 17.09 | 16.97 |
| 100 | 22.68 | 18.04 | 18.17 | 17.95 |
| 150 | 24.9 | 19 | 19.13 | 18.94 |

## sqrt(N) fit and power-law growth

Fit SNR = a*sqrt(N) (least squares through origin) and SNR = A*N^b (log-log). Healthy stacking grows b ~ 0.5; b << 0.5 means the ring signal stops accumulating (progressive signal destruction); b < 0 means it decays.

**Do not read the b < 0 verdicts below as stacker fault** -- they are the acceptance metric's own mask instability on this field (see the n_mask table and the Verdict section); the fixed-aperture fits further down are the decisive ones.

| series | a (SNR = a*sqrt(N)) | R^2 (sqrt fit) | b (N^b power law) | growth verdict |
|---|---|---|---|---|
| pure-mean (numpy, identity align) | 0.062 | -1.440 | -0.296 | SNR DECREASES with N (signal destruction) |
| our-mean (CLI) | 0.057 | -1.689 | -0.357 | SNR DECREASES with N (signal destruction) |
| our-sigma-clip (CLI) | 0.086 | -1.322 | -0.119 | SNR DECREASES with N (signal destruction) |
| our-WSC (CLI, weight auto) | 0.073 | -2.475 | -0.185 | SNR DECREASES with N (signal destruction) |

## CLI mean vs pure-mean at equal N (ring-SNR ratio)

| N | our-mean / pure-mean | our-sigma-clip / pure-mean | our-WSC / pure-mean |
|---|---|---|---|
| 10 | 0.986 | 0.996 | 0.965 |
| 30 | 1.062 | 1.142 | 1.108 |
| 60 | 1.022 | 1.034 | 1.061 |
| 100 | 1.040 | 4.776 | 3.251 |
| 150 | 0.761 | 0.785 | 0.721 |

## Fixed-aperture cross-check (metric-independent)

The acceptance metric's DoG mask in the measurement box is unstable on this field: `sigma_hat` is computed over the whole interior, where the huge NGC 7293 outer halo **emerges from noise as N grows**, so the mask can empty (`n_mask = 0`) and `ring_med` falls back to the plain box median -- the score then craters no matter how the stack was built. To separate "the metric moved" from "the stack lost signal", every master is re-measured through a **fixed aperture**: the ring mask is defined once on the N=150 pure-mean master (box DoG 95th percentile) and applied unchanged to all masters; noise is the high-pass robust sigma in a fixed quiet corner region. `contrast` = fixed-mask median minus box-background median (linear stacking keeps this constant; a decay would mean real signal destruction). `noise` should fall ~1/sqrt(N) unless the data are fixed-pattern-noise limited.

### SNR with fixed aperture (contrast / corner noise)

| N | pure-mean (numpy, identity align) | our-mean (CLI) | our-sigma-clip (CLI) | our-WSC (CLI, weight auto) |
|---|---|---|---|---|
| 10 | 0.455 | 0.476 | 0.457 | 0.445 |
| 30 | 0.445 | 0.456 | 0.481 | 0.514 |
| 60 | 0.479 | 0.488 | 0.536 | 0.571 |
| 100 | 0.493 | 0.492 | 0.509 | 0.511 |
| 150 | 0.514 | 0.538 | 0.557 | 0.517 |

### Ring contrast (ADU of that master) and corner noise

| N | pure-mean contrast | pure-mean noise | our-mean contrast | our-mean noise | sigma-clip contrast | sigma-clip noise | WSC contrast | WSC noise |
|---|---|---|---|---|---|---|---|---|
| 10 | 7.50 | 16.501 | 7.51 | 15.802 | 7.50 | 16.410 | 7.55 | 16.978 |
| 30 | 5.91 | 13.282 | 5.55 | 12.191 | 6.01 | 12.511 | 6.41 | 12.482 |
| 60 | 6.35 | 13.272 | 5.61 | 11.508 | 6.25 | 11.663 | 6.62 | 11.596 |
| 100 | 7.11 | 14.439 | 5.68 | 11.545 | 5.93 | 11.667 | 5.89 | 11.526 |
| 150 | 7.90 | 15.361 | 6.33 | 11.771 | 6.60 | 11.845 | 6.08 | 11.761 |

### sqrt(N) fit on the fixed-aperture SNR

| series | a (SNR = a*sqrt(N)) | R^2 (sqrt fit) | b (N^b power law) | growth verdict |
|---|---|---|---|---|
| pure-mean (numpy, identity align) | 0.054 | -40.011 | 0.048 | essentially flat -- SNR saturation (see FPN note) |
| our-mean (CLI) | 0.055 | -37.063 | 0.041 | essentially flat -- SNR saturation (see FPN note) |
| our-sigma-clip (CLI) | 0.058 | -19.940 | 0.068 | essentially flat -- SNR saturation (see FPN note) |
| our-WSC (CLI, weight auto) | 0.057 | -19.435 | 0.055 | essentially flat -- SNR saturation (see FPN note) |

### Standard-metric mask stability (n_mask in the 130x130 box)

| N | pure-mean | our-mean | our-sigma-clip | our-WSC |
|---|---|---|---|---|
| 10 | 199 | 204 | 217 | 230 |
| 30 | 117 | 123 | 140 | 176 |
| 60 | 0 | 0 | 0 | 0 |
| 100 | 0 | 0 | 9 | 4 |
| 150 | 9 | 8 | 14 | 10 |

## Verdict

### Does the stack destroy ring signal as N grows?

Ring contrast through a FIXED aperture (mask defined once on the N=150 pure-mean master) stays flat from N=10 to N=150 within the estimator's own scatter for every combine -- linear stacking cannot and does not attenuate the ring. Calibration of that scatter: the pure-mean series, whose true ring contrast MUST be constant, itself swings 5.9-7.9 ADU (~+/-15%) across N, so the 12-20% contrasts of the CLI series at N=150 are not significant. No series shows a decay beyond that scatter.

- **pure-mean**: ring contrast 7.50 -> 7.90 ADU-equivalent (N=10 -> N=150), fixed-aperture SNR 0.455 -> 0.514, power-law exponent b = 0.048.
- **our-mean**: ring contrast 7.51 -> 6.33 ADU-equivalent (N=10 -> N=150), fixed-aperture SNR 0.476 -> 0.538, power-law exponent b = 0.041.
- **our-sigma-clip**: ring contrast 7.50 -> 6.60 ADU-equivalent (N=10 -> N=150), fixed-aperture SNR 0.457 -> 0.557, power-law exponent b = 0.068.
- **our-WSC**: ring contrast 7.55 -> 6.08 ADU-equivalent (N=10 -> N=150), fixed-aperture SNR 0.445 -> 0.517, power-law exponent b = 0.055.

(Pure-mean runs ~25% higher contrast AND ~25% higher corner noise than the CLI mean at N>=60 -- a level/normalization difference between the two products -- so their fixed-aperture SNRs coincide.)

### Why SNR stops growing like sqrt(N)

Independent per-frame noise averages away as 1/sqrt(N), but the pixel-scale residual floors out: per-frame corner high-pass noise is ~41-57 ADU (frames 1/75/150; the sky brightens through the session), yet the stacked masters floor at ~11-15 ADU. The difference is FIXED-PATTERN noise (sensor/flat structure, identical every frame), which mean-type combining cannot reduce. Fixed-aperture SNR therefore saturates by N ~ 60 for **every** series, pure mean included -- growth stops because the DATA are FPN-limited, not because the pipeline destroys signal.

### Which combine preserves the ring best

Fixed-aperture SNR at N=150 (high = clean ring, quiet floor): our-sigma-clip 0.557, our-mean 0.538, our-WSC 0.517, pure-mean 0.514. **our-sigma-clip preserves the ring best**; the rejection combiners (sigma-clip / WSC) trim a few percent more floor noise than plain mean at equal contrast. Differences between combiners are small compared with the FPN ceiling.

### Does the CLI pipeline lose signal vs pure-mean at equal N?

No. Fixed-aperture SNR of the CLI mean stack is 1.046x pure-mean at N=10, 1.024x pure-mean at N=30, 1.019x pure-mean at N=60, 0.998x pure-mean at N=100, 1.046x pure-mean at N=150 -- equal within the contrast estimator's own scatter. The CLI's addscale normalization, registration and debayer add no measurable ring-signal loss at any N.

### Why the standard metric swings wildly (read this before quoting the table above)

`ring_snr_local` derives `ring_med` from pixels with DoG > 3*sigma_hat inside the 130x130 box, where sigma_hat = 1.4826*MAD of the DoG over the WHOLE interior. On this field the huge NGC 7293 outer halo emerges from noise as N grows, so sigma_hat stops tracking noise and the box mask can empty entirely (n_mask = 0 at N=60/100): ring_med then falls back to the plain box median and the score craters -- for pure-mean and every CLI combine alike (identical curves). At N=100 sigma-clip the mask survives with 9 px and the score jumps to 1.22 -- a 9-pixel median, not a real gain. The annulus std (the denominator) also RISES with N (20 -> 25 ADU) as faint halo structure appears in the 'background' annuli. The N-series of the standard metric is therefore metric instability, and the 0.6-vs-1.7 gap to Siril is dominated by Siril's stretch (see RING_SNR_BASELINE.md caveat 1), not by stacking.

## Appendix: raw measurements

```json
{
 "10": {
  "pure_mean": {
   "ring_snr_local": 0.9451074682265599,
   "local_std": 19.944795930253733,
   "ring_snr_far": 0.9105649174641769,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 3.08089017868042,
   "n_ring_mask": 199,
   "ring_med": 1218.699951171875,
   "local_med": 1199.8499755859375,
   "far_med": 1199.9000244140625,
   "fixed": {
    "mask_median": 1214.0,
    "box_bg_median": 1206.5,
    "corner_noise": 16.500899084425928,
    "n_fixed_mask": 858,
    "contrast": 7.5,
    "snr_fixed": 0.454520687728994
   }
  },
  "mean": {
   "ring_snr_local": 0.9321875282981967,
   "local_std": 18.923115835210133,
   "ring_snr_far": 0.9100699489699124,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 54.72540640830994,
   "n_ring_mask": 204,
   "ring_med": 1217.2981567382812,
   "local_med": 1199.6582641601562,
   "far_med": 1199.665771484375,
   "fixed": {
    "mask_median": 1213.5882568359375,
    "box_bg_median": 1206.073974609375,
    "corner_noise": 15.802112860091343,
    "n_fixed_mask": 858,
    "contrast": 7.5142822265625,
    "snr_fixed": 0.4755238931079919
   }
  },
  "sigma_clip": {
   "ring_snr_local": 0.9409219642723157,
   "local_std": 19.352538475076983,
   "ring_snr_far": 0.9318378086699237,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 62.765894174575806,
   "n_ring_mask": 217,
   "ring_med": 1217.3682861328125,
   "local_med": 1199.1590576171875,
   "far_med": 1199.1502075195312,
   "fixed": {
    "mask_median": 1213.0574340820312,
    "box_bg_median": 1205.5602416992188,
    "corner_noise": 16.409821016002695,
    "n_fixed_mask": 858,
    "contrast": 7.4971923828125,
    "snr_fixed": 0.4568722824887189
   }
  },
  "wsc": {
   "ring_snr_local": 0.9117449473116066,
   "local_std": 19.830862271159997,
   "ring_snr_far": 0.907815943973319,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 149.79734182357788,
   "n_ring_mask": 230,
   "ring_med": 1217.1322021484375,
   "local_med": 1199.051513671875,
   "far_med": 1199.0117797851562,
   "fixed": {
    "mask_median": 1212.6041259765625,
    "box_bg_median": 1205.05126953125,
    "corner_noise": 16.97788986801812,
    "n_fixed_mask": 858,
    "contrast": 7.5528564453125,
    "snr_fixed": 0.44486426193281503
   }
  }
 },
 "30": {
  "pure_mean": {
   "ring_snr_local": 0.8154462488811612,
   "local_std": 18.108614249879277,
   "ring_snr_far": 0.8158322966545904,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 8.807929039001465,
   "n_ring_mask": 117,
   "ring_med": 1213.5999755859375,
   "local_med": 1198.8333740234375,
   "far_med": 1198.5333251953125,
   "fixed": {
    "mask_median": 1209.2416381835938,
    "box_bg_median": 1203.3333740234375,
    "corner_noise": 13.281602711857566,
    "n_fixed_mask": 858,
    "contrast": 5.90826416015625,
    "snr_fixed": 0.4448457229398574
   }
  },
  "mean": {
   "ring_snr_local": 0.8657644347667892,
   "local_std": 16.534805551220575,
   "ring_snr_far": 0.8842615036889857,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 121.5351357460022,
   "n_ring_mask": 123,
   "ring_med": 1213.5841064453125,
   "local_med": 1199.2688598632812,
   "far_med": 1199.005859375,
   "fixed": {
    "mask_median": 1209.0133056640625,
    "box_bg_median": 1203.4589233398438,
    "corner_noise": 12.191477134768622,
    "n_fixed_mask": 858,
    "contrast": 5.55438232421875,
    "snr_fixed": 0.4555955166727354
   }
  },
  "sigma_clip": {
   "ring_snr_local": 0.9315035676529815,
   "local_std": 16.76268615102284,
   "ring_snr_far": 0.9524154222682167,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 137.97717785835266,
   "n_ring_mask": 140,
   "ring_med": 1214.2482299804688,
   "local_med": 1198.6337280273438,
   "far_med": 1198.3796997070312,
   "fixed": {
    "mask_median": 1208.8283081054688,
    "box_bg_median": 1202.8165893554688,
    "corner_noise": 12.510553598248906,
    "n_fixed_mask": 858,
    "contrast": 6.01171875,
    "snr_fixed": 0.48053179284100234
   }
  },
  "wsc": {
   "ring_snr_local": 0.903170617578616,
   "local_std": 16.745207386641493,
   "ring_snr_far": 0.9297582464771391,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 272.8212323188782,
   "n_ring_mask": 176,
   "ring_med": 1213.8219604492188,
   "local_med": 1198.6981811523438,
   "far_med": 1198.4114990234375,
   "fixed": {
    "mask_median": 1209.32421875,
    "box_bg_median": 1202.9117431640625,
    "corner_noise": 12.482297915442368,
    "n_fixed_mask": 858,
    "contrast": 6.4124755859375,
    "snr_fixed": 0.5137255679504621
   }
  }
 },
 "60": {
  "pure_mean": {
   "ring_snr_local": 0.3165949562716546,
   "local_std": 19.63605130636786,
   "ring_snr_far": 0.3312630759153595,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 104.92221164703369,
   "n_ring_mask": 0,
   "ring_med": 1201.38330078125,
   "local_med": 1195.1666259765625,
   "far_med": 1194.8333740234375,
   "fixed": {
    "mask_median": 1206.2000122070312,
    "box_bg_median": 1199.8458251953125,
    "corner_noise": 13.272323203418614,
    "n_fixed_mask": 858,
    "contrast": 6.35418701171875,
    "snr_fixed": 0.4787546923271182
   }
  },
  "mean": {
   "ring_snr_local": 0.32357596192274946,
   "local_std": 16.953038385572757,
   "ring_snr_far": 0.3432298979408538,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 232.29474425315857,
   "n_ring_mask": 0,
   "ring_med": 1203.8564453125,
   "local_med": 1198.370849609375,
   "far_med": 1198.0623168945312,
   "fixed": {
    "mask_median": 1208.1416015625,
    "box_bg_median": 1202.5286865234375,
    "corner_noise": 11.508017965523264,
    "n_fixed_mask": 858,
    "contrast": 5.6129150390625,
    "snr_fixed": 0.48773950960783746
   }
  },
  "sigma_clip": {
   "ring_snr_local": 0.327464933487971,
   "local_std": 17.092605746477147,
   "ring_snr_far": 0.34521219280324633,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 219.02631282806396,
   "n_ring_mask": 0,
   "ring_med": 1203.31591796875,
   "local_med": 1197.7186889648438,
   "far_med": 1197.4501342773438,
   "fixed": {
    "mask_median": 1208.1936645507812,
    "box_bg_median": 1201.9462280273438,
    "corner_noise": 11.663498788424395,
    "n_fixed_mask": 858,
    "contrast": 6.2474365234375,
    "snr_fixed": 0.5356400027783993
   }
  },
  "wsc": {
   "ring_snr_local": 0.3358853101290678,
   "local_std": 16.965753462369396,
   "ring_snr_far": 0.35373499129796143,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 404.421603679657,
   "n_ring_mask": 0,
   "ring_med": 1203.5347900390625,
   "local_med": 1197.8362426757812,
   "far_med": 1197.5794677734375,
   "fixed": {
    "mask_median": 1208.8715209960938,
    "box_bg_median": 1202.2503662109375,
    "corner_noise": 11.595724489408532,
    "n_fixed_mask": 858,
    "contrast": 6.62115478515625,
    "snr_fixed": 0.5709996638160879
   }
  }
 },
 "100": {
  "pure_mean": {
   "ring_snr_local": 0.2557895474293994,
   "local_std": 22.67508147386622,
   "ring_snr_far": 0.2732721399319315,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 32.971535205841064,
   "n_ring_mask": 0,
   "ring_med": 1198.02001953125,
   "local_med": 1192.219970703125,
   "far_med": 1191.81005859375,
   "fixed": {
    "mask_median": 1203.3049926757812,
    "box_bg_median": 1196.1924438476562,
    "corner_noise": 14.438914185753095,
    "n_fixed_mask": 858,
    "contrast": 7.112548828125,
    "snr_fixed": 0.49259582380113914
   }
  },
  "mean": {
   "ring_snr_local": 0.26609427844059247,
   "local_std": 18.038902813901153,
   "ring_snr_far": 0.2848114863642122,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 347.25293374061584,
   "n_ring_mask": 0,
   "ring_med": 1202.2572021484375,
   "local_med": 1197.4571533203125,
   "far_med": 1197.1333618164062,
   "fixed": {
    "mask_median": 1206.546875,
    "box_bg_median": 1200.8710327148438,
    "corner_noise": 11.544955685898792,
    "n_fixed_mask": 858,
    "contrast": 5.67584228515625,
    "snr_fixed": 0.49162962938773525
   }
  },
  "sigma_clip": {
   "ring_snr_local": 1.2217277815424825,
   "local_std": 18.17264590574875,
   "ring_snr_far": 1.2407387395942444,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 339.4966731071472,
   "n_ring_mask": 9,
   "ring_med": 1219.0413818359375,
   "local_med": 1196.83935546875,
   "far_med": 1196.567138671875,
   "fixed": {
    "mask_median": 1206.2366943359375,
    "box_bg_median": 1200.3038330078125,
    "corner_noise": 11.666590315272254,
    "n_fixed_mask": 858,
    "contrast": 5.932861328125,
    "snr_fixed": 0.5085342990366718
   }
  },
  "wsc": {
   "ring_snr_local": 0.8315189806648817,
   "local_std": 17.948770863185757,
   "ring_snr_far": 0.8521591768552766,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 675.1357371807098,
   "n_ring_mask": 4,
   "ring_med": 1211.9935302734375,
   "local_med": 1197.0687866210938,
   "far_med": 1196.7696533203125,
   "fixed": {
    "mask_median": 1206.5899047851562,
    "box_bg_median": 1200.6971435546875,
    "corner_noise": 11.526074389963846,
    "n_fixed_mask": 858,
    "contrast": 5.89276123046875,
    "snr_fixed": 0.5112548323998136
   }
  }
 },
 "150": {
  "pure_mean": {
   "ring_snr_local": 0.7598698546431635,
   "local_std": 24.89905847653003,
   "ring_snr_far": 0.7754271376611896,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 42.822896003723145,
   "n_ring_mask": 9,
   "ring_med": 1204.106689453125,
   "local_med": 1185.1866455078125,
   "far_med": 1184.7467041015625,
   "fixed": {
    "mask_median": 1197.5567016601562,
    "box_bg_median": 1189.6566772460938,
    "corner_noise": 15.361051297779708,
    "n_fixed_mask": 858,
    "contrast": 7.9000244140625,
    "snr_fixed": 0.5142893061755722
   }
  },
  "mean": {
   "ring_snr_local": 0.5784207404259126,
   "local_std": 18.99587807862952,
   "ring_snr_far": 0.5967218907105412,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 506.85030698776245,
   "n_ring_mask": 8,
   "ring_med": 1207.7466430664062,
   "local_med": 1196.759033203125,
   "far_med": 1196.4207153320312,
   "fixed": {
    "mask_median": 1206.61865234375,
    "box_bg_median": 1200.287841796875,
    "corner_noise": 11.770739677704878,
    "n_fixed_mask": 858,
    "contrast": 6.330810546875,
    "snr_fixed": 0.537843051517508
   }
  },
  "sigma_clip": {
   "ring_snr_local": 0.5966367327313826,
   "local_std": 19.12729758960663,
   "ring_snr_far": 0.6150396451008272,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 523.5274698734283,
   "n_ring_mask": 14,
   "ring_med": 1207.609130859375,
   "local_med": 1196.1970825195312,
   "far_med": 1195.8583374023438,
   "fixed": {
    "mask_median": 1206.3580932617188,
    "box_bg_median": 1199.7581176757812,
    "corner_noise": 11.844701794199056,
    "n_fixed_mask": 858,
    "contrast": 6.5999755859375,
    "snr_fixed": 0.5572090965742876
   }
  },
  "wsc": {
   "ring_snr_local": 0.5481535291260968,
   "local_std": 18.936754890525634,
   "ring_snr_far": 0.5665506880293928,
   "blob": [
    1880,
    1089
   ],
   "mode": "color",
   "wall_s": 1249.0983896255493,
   "n_ring_mask": 10,
   "ring_med": 1206.7748413085938,
   "local_med": 1196.3945922851562,
   "far_med": 1196.0704956054688,
   "fixed": {
    "mask_median": 1206.1947631835938,
    "box_bg_median": 1200.1185302734375,
    "corner_noise": 11.761048906662973,
    "n_fixed_mask": 858,
    "contrast": 6.07623291015625,
    "snr_fixed": 0.516640391378178
   }
  }
 }
}
```
