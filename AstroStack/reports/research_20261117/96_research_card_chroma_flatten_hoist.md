# Card 96 — chroma flatten: hoist the difference planes (3.12 -> 0.86 s) + an S22 gap

Date: 2026-11-19 · Status: **landed** (bit-exact hoist, measured) ·
Lane: AP-21 (services wall).

## 1. The waste

`flatten_background_chroma`'s tile loop evaluated
``(rgb[..., 0] - rgb[..., 1])[sl][m]`` **per tile** — a full 8.3 Mpx
subtraction for every one of ~131-226 tiles (~2.2 G ops).  The two
chroma-difference planes are now computed once before the loop.
Elementwise subtractions are order-free → the tile samples are
**bit-identical**; the samples feed the robust fit and the surface
subtraction, which are untouched code → the output is bit-identical.
Pinned: the hoisted samples equal the VERBATIM old expression exactly
(NaN state included).

Measured on the real finish artifact: **3.12 -> 0.86 s (3.6x)**.

## 2. The test that found a real gap (S22)

The functional test put ONE NaN pixel in the synthetic — and the flatten
silently did NOTHING (0 tiles): `np.percentile(lum, [10, 60])` returns
NaN when the plane contains a NaN, the sky mask went all-False, and the
function reported "too few background tiles" and returned unchanged.
The production chain hides this (`_finite_fill` runs before the flatten)
but the FUNCTION violated the S22 rule ("NaN is a state, not a value,
in every image-level gate").  Fixed: percentiles over the FINITE
samples (bit-identical on NaN-free data — same multiset) + a named
early-return for an all-NaN plane.

## 3. Test-semantics lessons kept

- the smooth field is subtracted EVERYWHERE by design; the protection
  is that the FIT never FOLLOWS the nebula (the sky-tile selection) —
  the first assertion ("nebula unchanged") tested the wrong semantics;
- the excess-preservation tolerance is the method's measured precision
  class (~1 ADU, card 71) — the first 0.5-ADU bar was tighter than the
  method's own noise.

## 4. Queue

the narrow frame-major (card 94) · local_bayes 5.1 s · guided 1.3 s ·
BE 1.1 s · NLM twin · micro.
