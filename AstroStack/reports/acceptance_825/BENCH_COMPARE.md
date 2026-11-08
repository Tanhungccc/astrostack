# BENCH_COMPARE — Siril 1.2.6 vs AstroStack, NGC 7293 (200 frames)

Comparison of two full stacks of the same 200 light frames, in the same
display stretch. Both outputs are (3, 3840, 2160) float with 0% NaN.

## 1. Input sanity

| item | Siril `result.fit` | AstroStack `astrostack_out.fits` |
|---|---|---|
| STACKCNT | 200 | None |
| NSTACK | None | 200 |
| NAXIS1 | 2160 | 2160 |
| NAXIS2 | 3840 | 3840 |
| NAXIS3 | 3 | 3 |
| BITPIX | -32 | -32 |
| BZERO | 0.0 | None |
| BSCALE | 1.0 | None |
| NaN % | 0.00000 | 0.00000 |
| ch0 (R) median | 0.00118928 | 1190 |
| ch0 (R) p99.9 | 0.0027642 | 1319 |
| ch0 (R) p99.9/median | 2.32 | 1.11 |
| ch0 (R) sky pedestal (mode) | 0.00116174 | 1184 |
| ch0 (R) median - pedestal | 2.75388e-05 | 5.706 |
| ch1 (G) median | 0.00120615 | 1197 |
| ch1 (G) p99.9 | 0.00291218 | 1329 |
| ch1 (G) p99.9/median | 2.41 | 1.11 |
| ch1 (G) sky pedestal (mode) | 0.00115878 | 1193 |
| ch1 (G) median - pedestal | 4.73655e-05 | 4.178 |
| ch2 (B) median | 0.0011794 | 1202 |
| ch2 (B) p99.9 | 0.00255764 | 1323 |
| ch2 (B) p99.9/median | 2.17 | 1.1 |
| ch2 (B) sky pedestal (mode) | 0.00115867 | 1196 |
| ch2 (B) median - pedestal | 2.07317e-05 | 6.083 |
| border ring  4px: median (S/A) | 0.00144772 | 1203 |
| border ring  4px: ~0 px frac (S/A) | 0.0000 | 0.0000 |
| border ring 16px: median (S/A) | 0.00144365 | 1203 |
| border ring 16px: ~0 px frac (S/A) | 0.0000 | 0.0000 |
| border ring 64px: median (S/A) | 0.00142582 | 1202 |
| border ring 64px: ~0 px frac (S/A) | 0.0000 | 0.0000 |

## 2. Full-frame naive correlation (sky-anchored linear, unaligned)

| channel | Pearson r |
|---|---|
| R | 0.0570 |
| G | 0.0395 |
| B | 0.0670 |

## 3. Central crop geometry

| setting | value |
|---|---|
| downsample | 3840x2160 -> 1024x576 (inter-area) |
| central crop | 512x512 at (256, 32) |
| crop border ring (sky noise) | 16 px |
| max integer shift for corr | ±32 px |

## 4. Stretch: `arcsinh`

| ch | corr (best shift) | shift dy,dx | MAD/med S | MAD/med A | mean \|rel diff\| | sat% S/A | top0.1% S | top0.1% A | A/S flux |
|---|---|---|---|---|---|---|---|---|---|
| R | 0.0749 | +0,+4 | 0.1226 | 0.0094 | 12.5173 | 0.12/0.00 | 1452.6997 | 16.3889 | 0.011 |
| G | 0.0572 | +4,+20 | 0.0958 | 0.0060 | 10.8187 | 0.13/0.00 | 1638.3217 | 12.0369 | 0.007 |
| B | 0.0595 | +0,+4 | 0.1219 | 0.0103 | 11.1744 | 0.08/0.00 | 1236.1424 | 15.6219 | 0.013 |

## 4. Stretch: `mtf`

| ch | corr (best shift) | shift dy,dx | MAD/med S | MAD/med A | mean \|rel diff\| | sat% S/A | top0.1% S | top0.1% A | A/S flux |
|---|---|---|---|---|---|---|---|---|---|
| R | 0.0835 | +0,+4 | 0.1226 | 0.0094 | 23.8938 | 0.12/0.00 | 1452.6997 | 16.3889 | 0.011 |
| G | 0.0697 | +4,+20 | 0.0958 | 0.0060 | 17.0505 | 0.13/0.00 | 1638.3217 | 12.0369 | 0.007 |
| B | 0.0690 | +0,+4 | 0.1219 | 0.0103 | 22.9722 | 0.08/0.00 | 1236.1424 | 15.6219 | 0.013 |

## 4. Stretch: `log`

| ch | corr (best shift) | shift dy,dx | MAD/med S | MAD/med A | mean \|rel diff\| | sat% S/A | top0.1% S | top0.1% A | A/S flux |
|---|---|---|---|---|---|---|---|---|---|
| R | 0.0639 | +0,+4 | 0.1226 | 0.0094 | 3.5609 | 0.00/0.00 | 1452.6997 | 16.3889 | 0.011 |
| G | 0.0543 | +5,+0 | 0.0958 | 0.0060 | 3.8455 | 0.00/0.00 | 1638.3217 | 12.0369 | 0.007 |
| B | 0.0505 | +0,+4 | 0.1219 | 0.0103 | 3.0094 | 0.00/0.00 | 1236.1424 | 15.6219 | 0.013 |

## 5. Baseline: linear sky-anchored, unstretched crop

| ch | corr (best shift) | shift dy,dx | mean \|rel diff\| |
|---|---|---|---|
| R | 0.0176 | -7,-9 | 39.5091 |
| G | 0.0114 | -15,+6 | 27.3682 |
| B | 0.0218 | +0,+4 | 41.8417 |

## 6. Multi-scale correlation (linear, sky-anchored, central crop)

| ch | sigma=0 | sigma=4 | sigma=16 | sigma=64 |
|---|---|---|---|---|
| R | 0.0430 | 0.7082 | 0.9769 | 0.9948 |
| G | 0.0373 | 0.6230 | 0.9608 | 0.9930 |
| B | 0.0397 | 0.7160 | 0.9772 | 0.9939 |

Pixel-level agreement collapses to the noise floor while the
smoothed (large-scale) agreement is 0.9+: the two stacks describe
the same nebula morphology, but the small-scale pixel content is
dominated by different noise/registration/contrast, so per-pixel
comparisons are not meaningful on this pair.

