# Card 113 — the parity-twin design and the cost that decides it (measured)

Date: 2026-11-22 · Status: **measurement + design decision requested**
(the doctrine's named-decision rule: changing a metric's definition is
the user's call) · Lane: the card-112 ⚠️ item (the 8 % detection gap).

## 1. The CPU path's anatomy (947 ms per frame, measured)

| stage | wall | share |
|---|---|---|
| `detect_stars_log` (the median background, LoG, the MAD threshold, connected components, the weighted centroids, brightness sort, min-separation) | 320 ms | 34 % |
| **`refine_centroid` x30 — scipy `minimize(method='Powell')` per star** | **612 ms** | **65 %** |
| the shared fwhm (card 112) | 14 ms | 1 % |

And the Powell refine is **GIL-BOUND**: two batches in two threads took
1394 ms for 627 ms of work — serialized (measured).

## 2. What the parity twin costs

The card-112 direction ("make the GPU detection a parity twin") means
the GPU path must produce the CPU's star list — the same detection AND
the same refine.  The detection ports cleanly to the device (the
doctrine's xp-compatible math core, rule 3: `detect_stars_log` becomes
scipy-or-cupyx, parity by construction).  The REFINE does not: Powell
is a scipy CPU optimizer, and sharing it means the GPU path pays the
612 ms too — GIL-bound, so the analysis's 10-frame sample pays it
SERIALLY:

| design | analysis wall (10 frames, 2 workers) | device-independent gate? | what changes |
|---|---|---|---|
| **A. the exact-parity twin** (the GPU detection twin + the shared Powell refine) | 2.3 s -> **~6.5 s (+4.2 s)** | YES (the CPU's values) | nothing in the definition — but the product's wall regresses ~7 % |
| **B. one shared CHEAP refine** (the GPU's `_refine_center` weighted polish replaces Powell on BOTH paths) | 2.3 s (unchanged), and CPU-only machines drop 9.5 -> ~2.5 s | YES | the fwhm VALUES shift on both paths (3.7727 -> the polish's reading) — a metric definition change |
| C. keep as-is (xfail records it) | unchanged | NO | the gate stays device-dependent (the measured 8 %) |

## 3. The recommendation

**Design B**, with the numbers above as the argument: it achieves the
card-111 goal (a device-independent gate) at ZERO wall cost — and it
also fixes the CPU-only machines' 9.5 s quality sample — while Design A
buys exact historical continuity at +4.2 s of product wall, which the
doctrine's regression gate (rule 8: > 5 % = reject) points against.

Design B's cost is a METRIC DEFINITION change (the fwhm values shift
because the Powell Gaussian fit becomes a weighted-centroid polish),
which is exactly the class the doctrine reserves for the user (card
97's precedent).  The measurements are in; the choice is asked for.

Whichever is chosen, the implementation is the same skeleton: the
xp-compatible `detect_stars_log` (the device twin), one shared refine
function, and the parity pin that turns
`test_cpu_and_gpu_scorers_agree` green.

## 4. Nothing changed in this card

No source edits — the measurement and the design question only.  Suite
state unchanged (2058 passed / 0 failed / 2 xfailed).
