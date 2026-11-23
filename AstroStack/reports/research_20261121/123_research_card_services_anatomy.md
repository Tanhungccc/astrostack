# Card 123 — the services anatomy: the plan gates the expensive stages

Date: 2026-11-22 · Status: **measurement-only** · Lane: the Chronos
queue's "other services ~6.4 s".

## 1. The anatomy (the real master, each stage alone)

| service | wall |
|---|---|
| `color_calibrate` | 2.26 s |
| `rl_iters=20` (the RL deconvolution) | 6.36 s |
| **`deblend`** | **24.15 s** |
| the three together | 64.87 s (above the sum — the machine was loaded; stamped, not quoted) |

## 2. Why the product's number is 6.4 s and not 32 s

The plan GATES these stages by measurement: on the p20 session the
early plan reads `deconv = None — PSF fwhm 2.94 <= 4 px` (RL on a thin
PSF sharpens artifacts, not stars) and the deblend only fires for the
crowded-field cases it was built for.  The product's ~6.4 s of
"other services" is the local_bayes (card 97: ~5 s with its audit) plus
the colour calibration — the stages the plan actually enabled.

So the cost profile is conditional: a nebula field with a fat PSF would
pay the RL 6.4 s, a crowded field the deblend's 24 s.  Both are named
targets (the deblend is the biggest single service in the codebase).

## 3. What this means for the queue

- the deblend 24 s: its own anatomy card when a field exercises it (the
  wave3 work) — the biggest single-service lever in the codebase;
- the RL 6.4 s at 20 iterations: the iteration count is the knob the
  plan already tunes; an anatomy card when the plan turns it on;
- the colour calibration 2.26 s: small, and part of the shared-
  statistics class (the memo, card 98);
- the finish chain (the guide/BE/memo review) continues as queued.

The lesson class (cards 99/117 again): the queue's "6.4 s" was a
conditional number — measure what the plan ACTUALLY runs before
optimizing, and stamp the plan's gates on every service measurement.
