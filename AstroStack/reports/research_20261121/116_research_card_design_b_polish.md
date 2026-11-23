# Card 116 — Design B landed: the shared polish, parity exact at 2.71 s

Date: 2026-11-22 · Status: **landed (the user's decision, measured)** ·
Lane: closing the card-111 quality-parity line.

## 1. What changed (the user's call, card 115's option B)

`quality.star_detection.refine_centroid` is now THE refine definition
for both scorers: the intensity-weighted centroid polish (two rounds;
the background is the window's P25, the weights the clipped excess) —
replacing scipy's `minimize(Powell)` Gaussian fit.  The Powell cost
20 ms/star and was GIL-bound (card 115: the analysis wall 2.3 -> 13.2 s
under the exact-values twin); the polish is the same code on both paths
and costs microseconds.  The `window_size=15` parameter maps onto the
polish's `win=7` half-window exactly; `quality_gpu._refine_center` is
gone (the shared definition owns it).

## 2. Measured

| | Design A (card 115) | **Design B (this card)** |
|---|---|---|
| fwhm / score / snr, CPU vs GPU | bit-identical | **bit-identical** |
| analysis warm wall | 13.2 s | **2.71 s** |
| the fwhm values | 3.7727 (the historical Powell reading) | **2.9465** (the polish — both paths together) |

The parity goal of card 111 holds EXACTLY (one normalisation, one
detection+refine, one estimator); the values shift once, on both paths
in lockstep — which is what Design B traded for the wall.

One measured follow-up folded in: with the parity by construction the
device path is now pure overhead at this workload (one 1200-px frame:
680 ms vs the host's 394 ms — ~50 kernel launches of per-call cost on a
small array), so `assess_image_quality`'s default is the host path; the
device batch entries (`assess_images_gpu` / `iter_assess_files_gpu`)
keep their large-batch callers and `use_gpu=True` still selects the
device explicitly (same values, pinned).

## 3. Tests

`tests/test_quality_device_parity.py`: 5 green — the scorer parity (the
xfail is gone since card 115), the detection twin, the shared estimator,
the star-count agreement, the host determinism.  Full suite 2061 passed
/ 0 failed / 1 xfailed (the remaining xfail predates this line).

## 4. The queue continues

warm-map loop-merge (the Đ4 fold) · the read-back 2.1 s · the engine
reads (cache-conditional) · the other services 6.4 s · the export
context gap.
