# Ring-SNR baseline — acceptance_825 (NGC 7293)

Date: 2026-11-05 · runtime: `py -3.13` · tool: `scripts/ring_snr.py` (self-contained: numpy + scipy + astropy)

Purpose: formalize the ring-SNR metric that drives the "đẹp hơn Siril" acceptance,
so every pipeline change is **measured, not guessed**. The Siril master is the
reference; ours must score **≥ 0.9** of it on the primary metric `SNRloc(G)`.

## Metric definition

Per master, on the GREEN plane (R/B variants apply the same recipe to their own
plane with the same blob and the green-derived star mask):

1. **Band-pass map** `D = G(plane, σ=6) − G(plane, σ=18)` — keeps compact
   structure, rejects the large-scale light-pollution gradient. Linear in the
   data, so the metric is scale-free (ADU or normalized masters).
2. **Noise scale** `σ̂ = 1.4826 · MAD(D)` over the interior (15% border excluded
   on every side).
3. **Blob** `(cy, cx)`: the original spec called for `argmax(D)`; on the real
   masters the raw argmax provably lands on the brightest compact *star* (see
   transparency table below), so the locator instead:
   - labels components of `D > 3σ̂`, rejects star-like components
     (peak > 25σ̂ **and** rms radius < 25 px) and border-centred components;
   - integrates the cleaned map `S = G(D_clean, σ=40)`, takes `argmax(S)` in
     the interior and refines it to the S-weighted centroid of the connected
     half-max region (`S > 0.5·S[seed]`) — for a symmetric ring this is the
     ring centre.
   `cy/cx` pin the blob and skip the integration step (needed for v12, below).
4. **ring_med** = median of the plane over `{D_ch > 3σ̂_ch}` inside the
   130×130 box centred on the blob (empty mask falls back to the plain box
   median).
5. **Backgrounds**: local annulus `150 ≤ r < 250 px`, far annulus
   `300 ≤ r < 500 px` around the blob → median + std each.
6. **Scores**: `ring_snr_local = (ring_med − local_med) / local_std`,
   `ring_snr_far = (ring_med − far_med) / far_std`. Invariant to gain *and*
   offset; `SNRloc(G)` is the primary acceptance number.

## Baseline (2026-11-05) — trusted positions

Each master measured at its trusted Helix position (see auto-locate notes).

| master | pipeline | blob (cy,cx) | located how | SNRloc(G) | SNRfar(G) | SNRloc(R) | SNRloc(B) | local_std(G) | n_mask |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `test150/result.fit` | **Siril (reference)** | (1873, 1063) | auto | **1.738** | 0.866 | 2.673 | 1.567 | 3.20e-4 (norm.) | 3823 |
| `ngc7293_v11.fits` | ours | (1880, 1089) | auto | **0.619** | 0.640 | 0.373 | 1.304 | 17.44 ADU | 10 |
| `ngc7293_v12.fits` | ours + recovery | (1880, 1089) | pinned from v11 | **0.184** | 0.087 | 0.142 | 0.179 | 41.96 ADU | 428 |

**Acceptance ratios vs Siril (`SNRloc(G)`, target ≥ 0.90):**

| master | ratio | verdict vs target |
|---|---:|---|
| `ngc7293_v11.fits` | 0.356 | below target |
| `ngc7293_v12.fits` | 0.106 | below target |

> **Note:** the acceptance target is **≥ 0.90 with Siril as the reference
> (ratio 1.000)**. Current masters are below it; see caveat 1 before treating
> the ratios as a final verdict.

## Transparency: raw DoG argmax (what the literal spec would have found)

| master | raw argmax (border 15% excluded) | value | lands on |
|---|---|---:|---|
| `test150/result.fit` | (3118, 1282) | 0.0171 ≈ 920 σ̂ | bright star, not the ring |
| `ngc7293_v11.fits` | (810, 1035) | 7.93 ≈ 5.8 σ̂ | suppressed-star remnant |
| `ngc7293_v12.fits` | (3123, 1303) | 1062 ≈ 575 σ̂ | bright recovered star |

## Auto-locate reliability

- **Siril** → blob (1873, 1063) and **v11** → (1880, 1089): both verified
  against DoG previews to sit on the Helix ring (the two masters agree to
  ~26 px — the registration difference between the two pipelines).
- **v12** → (957, 1641): **wrong** — v12's star recovery adds compact clumps at
  all scales, and no unsupervised criterion tested (raw argmax, largest-area
  component, integrated DoG with star rejection at 25σ̂ or 12σ̂) isolates the
  faint ring from them. v12 is therefore measured **pinned** at the v11
  position `(1880, 1089)` (same stack/registration family; verified visually
  that the position marks the same field in both masters). Use
  `--cy/--cx` whenever a master's auto blob is not on the ring.

**Position sensitivity (control):** Siril pinned at (1880, 1089) scores
`SNRloc(G) = 1.691` vs 1.738 at its own auto centre — a 26 px blob shift moves
the score by −2.7%, a minor term.

## Caveats

1. **The Siril reference is a stretched/processed product.** `result.fit` is
   normalized to 0..1 (background 0.00125, local noise ≈ 26% of background)
   while ours are linear ADU stacks (noise ≈ 1.5% of background). A stretch
   boosts ring-vs-background contrast, which a contrast-based metric rewards;
   identical 150-frame inputs cannot differ 18× in background noise. The
   ratios above are therefore an *upper bound* on Siril's advantage; a
   like-for-like run should stretch ours identically (or score Siril's linear
   stack) before treating 0.356 / 0.106 as final verdicts. Numbers recorded
   as-is per the baseline mission.
2. **v11 barely resolves the ring above threshold** (`n_mask = 10` px over
   3σ̂): `ring_med` rests on the 10 brightest above-threshold pixels — noisy
   but deterministic; treat v11's `SNRloc(G)` as a lower-bound-ish estimate.
3. **v12's box contains recovered stars on/near the ring** (`n_mask = 428` vs
   10 in v11): its `local_std` (42 vs 17 ADU) is inflated by the recovered
   stars. That is partly what the acceptance judges (busier background), but
   it also dilutes `ring_med` via star pixels inside the box.
4. **Mask selection bias:** taking the median over pixels above 3σ̂ biases
   `ring_med` upward by roughly +3σ̂_DoG even over pure noise. The bias is
   identical across masters (same recipe), so ratios stay comparable.
5. **Annulus std includes real structure**, not only noise — intended
   ("prettier" = high ring contrast *and* quiet background), but it makes the
   score sensitive to residual LP structure and stars inside the annuli.
6. **Field-specific tuning:** locator constants (25σ̂/25 px star rejection,
   σ=40 integration) were validated on these masters plus synthetic tests.
   Re-check the blob coordinates whenever the field, framing or master size
   changes; the returned `dog_argmax`/`blob` fields exist for exactly that.

## Reproduce

From the repo root:

```
py -3.13 scripts/ring_snr.py reports/acceptance_825/test150/result.fit reports/acceptance_825/ngc7293_v11.fits reports/acceptance_825/ngc7293_v12.fits
py -3.13 scripts/ring_snr.py reports/acceptance_825/ngc7293_v12.fits --cy 1880 --cx 1089
py -3.13 -m pytest tests/test_ring_snr.py -q     # 5 passed — synthetic, deterministic
```

The test suite asserts the metric locates a synthetic ring (radius 60±6 px at
frame centre) within 15 px, scores `SNRloc > 2` on it, drops by a factor > 1.5
on a degraded variant (amplitude 30→8, noise 8→12; measured ratio 4.90), works
on mono `(H, W)` masters, and is invariant to a 100× gain change.
