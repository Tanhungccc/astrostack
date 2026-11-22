# Card 112 — one shared fwhm definition for both quality scorers

Date: 2026-11-22 · Status: **landed (the estimator gap closed; the
detection gap mapped and named)** · Lane: the card-111 warning-item.

## 1. The decomposition (what the 28 % gap was made of)

| cause | size | status |
|---|---|---|
| the ESTIMATOR (the GPU's fixed 32-px stamp vs the CPU's adaptive, nearest-neighbour-sized stamp) | 3.5407 vs 3.7727 on the SAME stars = **6 %** | **fixed here** |
| the DETECTION (two detectors' star lists: 12/30 overlap at 1 px; the refine steps differ) | the remaining **8 %** (3.4725 vs 3.7727) | named, its own card |

## 2. The shared definition

`quality.quality_score.median_fwhm_from_positions(image, positions)` —
the CPU path's documented algorithm (the saturation filter: profiles at
>= 0.98 of the ceiling are clipped; the adaptive stamp sized from the
nearest-neighbour distance, capped at 32 px, because a fixed 32-px
stamp swells the radial profile on crowded fields — the 10-star 64-px
crop measured 11.6 px for ~3 px stars).  Both scorers call it: the
CPU's `_median_fwhm_from_stars` is a thin Star-object wrapper, and the
GPU's `_score_from_stars` passes its positions through.  The GPU's
measured fwhm moves 2.9509 -> 3.4725 on the real frame (the fixed stamp
was reading too narrow).

Locked: `test_both_scorers_share_one_fwhm_definition` — given the same
stars, both paths' fwhm is IDENTICAL (green today).

## 3. The remaining gap is the DETECTION, and it is measured

Both detectors find 30 stars (the cap) but only 12 of 30 coincide at
1 px — the samples show the same stars with different centroids
(cpu (321.5, 1.7) vs gpu (321.8, 3.4)): the refine steps differ, not
just the thresholds.  Making the GPU detection a parity twin of
`detect_and_refine_stars` is the card-86/89-class work this needs —
same algorithm on device, parity pin — and then
`test_cpu_and_gpu_scorers_agree` (still xfail, its reason now points at
the detection) turns green.

Until then the quality gate is device-dependent — a measured 8 % on the
score's quality axis — and that is the state the xfail records.

## 4. Tests

`tests/test_quality_device_parity.py` (2 green, 1 xfail): the
shared-definition lock · the detections' star_count agreement · the
full parity (xfail: the detection gap).  Full suite 2058 passed /
0 failed / 2 xfailed.
