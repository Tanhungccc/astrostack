# Card 98 — per-run statistics memo: parity 0.000000 ADU, saving 120 ms (not 1.5-2 s)

Date: 2026-11-21 · Status: **landed (parity proven; the perf expectation
REFUTED and corrected)** · Lane: AP-21 (Chronos).

## 1. What was built

`astrostack/stats_memo.py::StatsMemo` — one instance per post-stack
services run (`apply_services` creates one; the auto-finish chain creates
one for its chroma flatten).  It caches the statistics the chain
computes more than once on the SAME array state: `luma`, the finite
mask, `median(lum[finite])`, `robust_sigma(lum[finite])` — Chronos ``Đ4``
at the image level: one state is measured once.  Threaded through
`denoise_local_bayes` -> `measure_noise_ratio` and
`flatten_background_chroma` (optional `memo=` everywhere; formulas are
the callers' own, unchanged — no decimation, no redefinition).

## 2. The invalidation contract (the spec's hard gate)

A cache key is bound to identity AND content, never to a name:

- luma/finite: `(id(arr), sampled-tripwire(arr))` — the tripwire hashes
  shape/dtype plus the `[::7]` grid.  Any mutation touching a sampled
  site auto-invalidates (locked by
  `tests/test_stats_memo.py::test_cache_self_invalidates_when_the_array_is_modified_in_place`).
  An in-place mutation confined to UNSAMPLED sites is undetectable by
  construction — same guard class as the `(path, size, mtime)` file
  caches — and the chain's contract is that a memoized array is never
  mutated in place (every stage returns a fresh array).
  `invalidate(arr)` is the explicit escape.
- the finite MASK is keyed by a FULL digest of its bytes (bool is cheap
  to hash exactly), so the denoise's `isfinite(lum)` and
  `measure_noise_ratio`'s `isfinite(li) & isfinite(lo)` — different
  objects, equal content — share one computation bit-exactly, while a
  differing mask can never borrow it.
- every product the memo hands out is marked READ-ONLY: mutating one
  raises instead of silently poisoning the cache.

## 3. The gates, measured on the real 20-frame master

**Parity — perfect.**  The full finish chain with the memo reproduces
the pre-memo reference artifact at **max|Δ| = 0.000000 ADU**, identical
NaN pattern, and every audit stamp identical (`BAYESN 0.0629`,
`BAYESF 0.9628`, `BAYESY`, `SERVICES`, `FINCHAIN`) — a grand parity
across cards 96 (chroma hoist), 97 (li_f hoist) and 98 at once.

**Wall — the expectation is refuted.**  The directive's gate asked to
confirm "~1.5-2 s at the finish chain" (the figure from card 97's
estimate).  Measured:

- the whole `denoise_local_bayes` call A/B (real master, CPU denoise,
  interleaved x3): plain 14.111 s vs memo 14.304 s medians — runs vary
  13.1-15.5 s, so the effect is BELOW the noise floor of the call;
- the exact duplicated sequence (denoise preconditions +
  `measure_noise_ratio`'s original side, the only guaranteed
  same-object share in the chain): **447 -> 327 ms, saved 120 ms** per
  services run.

So the honest number is **~0.12 s per run, not 1.5-2 s** — card 97's
estimate was off by ~10x (it priced the primitive statistics as if they
cost ~0.2 s each; measured they are 0.03-0.11 s).  The memo is kept
because (a) the parity contract is now PINNED at zero, (b) the
infrastructure is what the named "statistics memo" item asked for, and
(c) the chain's later stages (BE's own statistics, the fwhm anchor's
work-side) are the natural next consumers — each with the same
identity+content rule.

## 4. Test locks

`tests/test_stats_memo.py` (7): bit-identical values vs the direct
formulas · auto-invalidation on in-place mutation · explicit
`invalidate` · read-only products · distinct arrays/masks never collide
(equal-content masks DO share) · `measure_noise_ratio` parity · the
denoise service's pixels+audit parity (NaN-aware comparison: NaN is a
state, S22).
