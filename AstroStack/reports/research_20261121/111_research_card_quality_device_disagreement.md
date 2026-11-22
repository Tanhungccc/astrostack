# Card 111 — the quality gate is device-dependent (the CPU/GPU scorers disagree)

Date: 2026-11-22 · Status: **cost model settled; a correctness finding
pinned as strict xfail** · Lane: the card-109 queue's first named item.

## 1. The cost model (the item that started this)

The question was whether the scorer's GPU fast path is worth its cupy
import for a small workload (10 frames).  Measured on real 4K frames,
same input:

| scorer path | per frame |
|---|---|
| GPU (`assess_image_gpu`) | **191 ms** |
| CPU (`compute_quality_score`) | 1057 ms |

**The GPU path is 5.5x faster and earns its import** — no cost model
needed; the item closes as "keep both, the GPU path wins at this size".
(The first frame's 929 ms includes the cupy import.)

## 2. The finding: the two scorers disagree on the SAME prepared frame

While measuring, the two paths' outputs were compared.  `prepare_frame`
is byte-identical between them (its docstring claims "exactly like the
CPU path" — verified true), yet:

| metric | GPU | CPU |
|---|---|---|
| star_count | 30 | 30 |
| background | 1198 | 1198 |
| saturation | 0.004 | 0.004 |
| **fwhm** | **2.951** | **3.773** |
| snr | 3.012 | 2.959 |
| **score** | **8.736** | **6.950** |

Only the fwhm/snr ESTIMATORS diverge (28 % on fwhm!) — and the score's
quality axis rides fwhm.  **The quality gate's keep/drop decision is
therefore device-dependent**: the same session plans differently on a
CUDA machine than on a CPU-only one (`quality_threshold` is a plan
field).  This is the doctrine's CPU/GPU-parity requirement (rule #2)
applied to a metric, not a pixel — and it had no pin.

## 3. Pinned as strict xfail

`tests/test_quality_device_parity.py`:

- `test_cpu_and_gpu_scorers_agree` — **xfail(strict=True)**: the
  disagreement is real and unfixed; the test turns GREEN when the two
  estimators share one definition, and an unverified "pass" (e.g. both
  paths made equally wrong) fails the suite;
- `test_both_scorers_find_the_same_star_count` — green today: the
  detections agree, which is exactly what makes the fwhm divergence an
  estimator problem, not a detection one.

The fix (its own card): one shared fwhm/snr definition behind both
paths + the parity pin + the gate's decision A/B on both devices.

## 4. Why this matters more than its size

The product's whole thesis is measured selection — and the measurement
layer itself must not depend on which device answered.  A
device-dependent gate silently makes the plan (and therefore the
pixels) machine-specific, which is the class of bug card 88/89 fought
for tile geometry and card 105b fought for the memory budget.
