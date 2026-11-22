# Card 114 — `detect_stars_log` is now an xp-compatible device twin (bit-exact)

Date: 2026-11-22 · Status: **landed (parity measured, pins green)** ·
Lane: the card-111/112 quality-parity line (the detection half).

## 1. What changed

`quality.star_detection.detect_stars_log` takes an `xp` module
(`None`/numpy = the reference, cupy = the device path): the doctrine's
rule 3 made real — **a math core is xp-compatible**, so the GPU quality
path runs the SAME source as the CPU and the two detections cannot
drift.  The stages: the background estimate runs on the host for BOTH
(its coarse `zoom(order=1)` path has no device equivalent and the frame
is small — parity by construction there, transfers at the boundary),
then the LoG (`gaussian_filter`/`laplace` via scipy or cupyx), the MAD
threshold, the connected components (`ndimage.label`), the
bincount-weighted centroids, the brightness sort and the
min-separation filter — one code path, two array modules.

The GPU quality path (`quality_gpu.assess_images_gpu`) now uses it
instead of its own device-only `_detect_batch`, which found different
stars (card 111: 12/30 overlap at 1 px) and made the quality gate
device-dependent.

## 2. The parity, measured

Real 20-frame session (the prepared 1200-px frame):

| | CPU | GPU (xp=cupy) |
|---|---|---|
| stars detected | 655 | **655** |
| top-30 positions | — | **max delta 0.000000 px** |
| brightness | — | identical to the fp32 contract (1.2e-8 relative — the device array's float32 cast; it flips neither the brightest-first order nor the 0.98 saturation filter) |

The host reference is bit-exact through the refactor (the same-input-
twice pin).

## 3. Pins

`tests/test_quality_device_parity.py` (+2):
`test_detection_is_a_parity_twin_on_device` (the same lists, the
positions 1e-6, the brightness within the fp32 contract — skips without
CUDA) and `test_detection_twin_is_deterministic_on_the_host` (the
refactor cannot change the reference).  Full suite 2060 passed /
0 failed / 2 xfailed.

## 4. What remains (card 115)

The fwhm gap is now **21.9 % and entirely the REFINE step** (the
Powell-vs-polish question of card 113): the detection half is closed.
With the detection identical, syncing the refine means
`test_cpu_and_gpu_scorers_agree` turns green with no residual.
