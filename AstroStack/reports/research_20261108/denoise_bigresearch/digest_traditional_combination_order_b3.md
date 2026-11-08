# Digest B3 — Combining traditional denoise methods: interaction matrix, order, candidate pipelines

**Scope.** Investigation for the traditional (non-AI) denoise mode of AstroStack: how wavelet à-trous (starlet), NL-means (NLM), BM3D, EPF, and adjacent operations interact, and in which order they should run so they do not cancel or compete. Companion to B1 (algorithm deep dive) and A1-A3 (N2V AI branch). Legend: **[M]** measured in AstroStack harness/repo; **[V]** verified in repo source (ours or Siril clone) this session; **[C]** cited literature/community, not re-measured.

**TL;DR.** Order matters less than isolation: every denoise method is a shrinkage estimator, so chaining two smoothers compounds bias on faint structure (8-ADU ring) unless the second stage is star/object-masked or operates on the *residual* of the first. Verified current order (denoise after gradient removal with sky kept, before deconv) is fundamentally sound and matches Siril's documented guidance ("light noise reduction before deconvolution"). Recommended default P1 (cosmetic → star-masked wavelet → NLM finish) stays green; BM3D is opt-in and must never run after full background subtraction; deconv stays last among the linear steps.

## 1. Verified current order in AstroStack (ground truth)

1. **Cosmetic (hot-pixel) correction runs per-frame inside stacking** — `fits_stack.py:2485` (median-of-neighbors, sigma=8), *before* combine. Denoise always sees a cosmetic-corrected master; Siril docs also require cosmetic before denoise ([1]). **[V]**
2. **Star recovery** runs on the finished master at the *end* of `cli stack` (cli.py:1312-1331), *before* postprocess. Denoise is postprocess-only (postprocess.py:907; no per-frame denoise inside stack_fits — verified grep). **[V]**
3. **Postprocess ordering** (process_background_and_noise): per-tile ghost/transient mask fill → background surface fit → gradient/curvature removal *with sky level kept* (coefficient[0] never subtracted, postprocess.py:1171-1176; tiled model is the exception: `corrected = image - region_bg`, full pedestal removal, :1211-1216) → denoise on `corrected` (:1218-1270) → full-frame FFT RL/Wiener deconv on the tiled result (:1289-1343). So denoise runs AFTER residual-gradient removal, BEFORE deconv, with a positive pedestal for low-order/RBF models. Deconv uses a constant (sky-mean) init (rl_deconv.py:539) — measured to *suppress* background noise (G-D3 MAD 0.94-0.96) rather than amplify ([11]). **[V]**
4. **Denoise modes today**: legacy star-masked soft-threshold (denoise_mode=None: built-in star mask via detail≥4σ + 7×7 dilation, :1239-1253), NLM, EPF, wavelet (:1254-1259). **NLM/EPF/wavelet paths have NO star mask** — a key gap. BM3D is **not wired into postprocess** (only harness `bm3d_denoise`). **[V]**
5. **Sigma estimation**: wavelet per-scale MAD (wavelets.py:126-129); NLM skimage estimate_sigma or Immerkær (postprocess.py:609-642); BM3D global MAD (bm3d.py:28-40). No shared "minus sigma estimation step" exists yet. **[V]**

## 2. Interaction matrix (denoise-family × adjacent ops)

Mechanism = *why*; effect = known/expected cancellation (bias = systematic signal loss, not noise).

| Pair | Mechanism | Known/expected effect |
|---|---|---|
| wavelet ∘ NLM | Starlet kills W1-W2; NLM then patch-averages kept W3+residual noise. NLM weights on a *thresholded* image are biased → h≈σ over-smooths faint structure. | Residual survives in W3+; NLM erases it only if h too high. NLM-after-wavelet is a *finisher*, not a second denoiser ([M-pending]). |
| NLM ∘ wavelet | NLM first gives spatially *correlated* residual noise; per-scale MAD then underestimates σ for colored noise (MAD assumes i.i.d.) → under-threshold → leftover grain. | **wavelet→NLM preferred**; reverse wastes the wavelet pass. |
| BM3D ∘ wavelet | Both shrinkage estimators, different priors (collaborative grouping vs multiscale thresholding); BM3D's 3-D transform already embeds a 1-D Haar wavelet [3]. | Near-duplicate smoothing at full strength; useful only as BM3D (strong) + wavelet (W3+ residual cleanup). Precedent: BM3D + directional wavelet packets improves both when wavelet detail is preserved ([4]). |
| wavelet ∘ BM3D | Wavelet-first cleans BM3D grouping but bakes the wavelet bias into what BM3D treats as signal. | SNR better, ring bias compounds: wavelet eats ~7% of the 8-ADU ring ([12]); BM3D alone measures 0.866 → combined expected < 0.866. **Reject for faint-ring preservation**. |
| BM3D ∘ NLM | Both non-local; two in sequence double-smooth. | No SNR gain from chaining; costs add. Avoid without a residual/mask split. |
| EPF ∘ any | Bilateral/EPF preserves edges but flattens low-contrast in-region structure (halo/step artifacts at sigma_color mismatch). | EPF after NLM/wavelet re-smooths residual; EPF before adds nothing. Keep EPF display-only (B1). |
| cosmetic ∘ denoise | Cosmetic fixes hot/cold pixels pre-stack; NLM/BM3D can replicate surviving outliers via patch grouping. | Current order already correct (Siril-recommended [1]). Gate: hot-pixel population must not increase (BM3D grouping risk, [12]). |
| denoise ∘ background extraction | Bg-fit samples are drawn from the *un-denoised* image before denoise in the same function → denoise cannot bias the surface. A *later* full bg subtraction would hand denoise zero-centered data with negatives around bright structure. | Current design safe (gradient first, sky kept, then denoise). Full subtraction before denoise → BM3D z-clip (bm3d.py:81) biases the negative side; NLM min-max normalization is more tolerant. |
| denoise ∘ deconv | Deconv amplifies high-frequency noise; TV+early-stop control it. Denoise-before lowers the noise deconv sees → allows more iterations (Siril tip [2]); deconv-before makes ringing/noise *structured* for the denoiser to (mis)handle. | **Denoise→deconv is the documented order** ([2]); current code matches. Caveat: denoise bias propagates through the ill-posed inverse [7] — keep denoise light when deconv is on (Siril: modulation 50-60% [2]). |
| deconv ∘ denoise (reverse) | RL ringing and amplified noise are self-similar *texture*; NLM/BM3D preserve it. | Poor cleanup without an explicit ringing mask. Reject; FiDeR [5] shows the principled alternative (finite RL + reconvolution) — out of scope, pins the mechanism. |
| denoise ∘ star removal/recovery | Recovery runs on the master *before* postprocess denoise (CLI order, [15]). Denoise after recovery smooths synthetic Moffat recoveries; bg extraction after recovery can over-subtract rings around them (D2-4 [15]). | Current order safe; recovered stars are smooth cores — wavelet W1-W2 barely touches them, NLM may blur wings. Keep recovery before denoise. |
| star masking before denoise | Legacy path restores masked star pixels post-shrinkage (postprocess.py:1253). A mask prevents: halo smear by NLM, PSF-wing bias in BM3D grouping, ring-making on cores. | Strictly protective for all four gates (canary flux, hot pixels, ring, ΔE). Cost: faint signal under the mask is skipped — mask must be tight. Cheapest anti-cancellation control available. |
| per-channel vs luma denoise | Per-channel keeps ratios but risks independent bias → color drift; luma-only protects chroma but leaves chroma noise (N2V chroma collapse measured in B1; Siril SB deconv is luminance-only [10]). | Per-channel fine for the default (shared σ/κ preserves ratios) with a ΔE gate; luma-first is the safe option for aggressive denoisers (BM3D, N2V). |
| minus sigma estimation step | Passing the *stacking-domain* σ (σ₁/√N or opt_wmean σ-map) instead of per-layer MAD avoids "MAD on structured frame overestimates σ → over-thresholds faint rings" (B1: BM3D σ bias 8.99 vs true 20). | Expected to improve 8-ADU recovery for every method. A parameter change, not an order change; fold into card 55 §2.2 (per-region σ-map). |

## 3. Literature / Siril sequencing evidence (verified)

- **Siril docs "Noise Reduction" → "When to run Noise Reduction"** [1]: denoise performs best on *unstretched* images ("if white noise has a non-linear stretch applied, its characteristics change"); "It is strongly recommended to apply cosmetic correction ... before running denoise, and by default this command will apply cosmetic correction automatically" (denoise command auto-cosmetic unless `-nocosmetic`); modulation `out = m·d + (1−m)·in` is the explicit control for chaining without over-smoothing. **[V]** (readthedocs stable, 1.4.4).
- **Siril docs "Deconvolution: Usage Tips"** [2]: "To deal with amplification of background noise, you can try applying a little noise reduction before deconvolution. ... choose the Anscombe VST secondary denoising algorithm and leave the modulation quite low, try around 50-60%." Also: "A combination of Siril's A trous Wavelets tool and the Deconvolution tool gives excellent results" — wavelets first, then RL deconv. **[V]** — direct documentary support for P1/P3's denoise→deconv order and *light, modulation-limited* pre-deconv denoise.
- **Siril source** (clone): `wavelet_denoise.h` (soft vs hard, WD_BISHRINK intended default, PROPAGATED vs PER_BAND) [10]; `call_nlbayes.cpp` (NL-Bayes auto-σ + SOS) [10]; `DA3D.hpp` — DA3D is explicitly a "last-step denoising" taking the NL-Bayes/BM3D output as *guide* [10]; `deconvolution.c` (TV α=1/3000, stop=0.002) [10]. DA3D's design is itself a literature-grade argument that *final polish* denoisers run LAST, on a pilot-denoised image. **[V]**
- **Joint restoration literature**: plug-and-play ADMM (denoiser as regularizer inside the deconv solver) shows "before vs after" is a first-order split of a joint problem [7]; the least-cancelling sequential split matches [2]. **[C]**
- **BM3D+wavelet**: Averbuch et al. 2020 couple BM3D with directional wavelet packets and report gains — wavelet pre-processing that *preserves* detail helps BM3D grouping; aggressive thresholding does not [4]. **[C]**
- **Starlet+NLM**: multiscale-hybrid NLM (wavelet-domain patch similarity) [9] and astronomical dictionary-learning denoising [8] both support "wavelet first, NLM second" as the natural multiscale+non-local split. **[C]**
- **Deconv∘denoise mechanics**: FiDeR (2026) does finite-iteration RL then reconvolution — explicit admission that deconv output noise is what denoise must solve, with PSF preserved [5]. STARRED embeds starlet regularization *inside* deconvolution [6]. **[C]**

Community convention (PixInsight-style guides) likewise places linear denoise at the linear stage and deconvolution on the linear, background-extracted image; no community consensus on denoise-vs-deconv relative order — Siril's tip [2] is the only documentary "before" recommendation found. **[C]**

## 4. Candidate closed pipelines

All share: stack (cosmetic inside) → [star recovery if requested] → postprocess. Gate vocabulary: ring recovery ≥0.90 at 8/16/32 ADU (research gate; docs/18 uses 0.80 at 8), MAD drop ≥20%, background σ growth ≤10%, canary flux 0.8-1.2, hot pixels not increased, median ΔE2000 ≤2, module <90 s.

### P1 — Default (no behavior change + NLM finish)
`cosmetic (in-stack) → star-masked wavelet W1-W3 (soft, κ=3, per-scale MAD) → NLM residual finish (h≈0.5σ, star-masked) → deconv (opt-in) → …`
- Argument: wavelet kills the i.i.d. grain; NLM polishes the kept residual (W3+residual) edge-preservingly — the matrix's non-cancelling direction; star mask on BOTH steps protects cores/halos.
- Gate expectations: W1/W2/W3 ≈ today (0.927/0.933/0.946 [12]); MAD drop ≥87% retained; ring adds only NLM's small patch bias (h≈σ keeps faint rings); canary flux/hot pixels/ΔE unchanged; deconv sees a cleaner, still-pedestal image → G-D2/D3 safe.
- Risk: low. Cost: ~+NLM (tens of s on 4K RGB, est. [12]) — still <90 s.

### P2 — BM3D opt-in chain
`cosmetic → BM3D (opt-in; tile-MAD σ; luminance-first or per-channel with ΔE gate) → star-masked wavelet residual cleanup (W1-W2 only) → deconv …`
- Argument: BM3D first gives the ~2× SNR win ([12]) on *pedestal-retained* data (no z-clip); the wavelet pass then cleans only BM3D's residual low-amplitude noise — avoiding the rejected wavelet→BM3D compounding.
- Gate expectations: best SNR of all candidates; ring recovery is the open question (BM3D alone 0.866 @8 ADU [12]; wavelet-after cannot undo baked-in bias → must re-measure; if <0.90 for 8 ADU, P2 stays opt-in).
- Risk: moderate (σ sensitivity, per-channel color scale, GPL licensing [12], cost tens of s/channel → 4K RGB likely >90 s → needs tile/ROI or profile downgrade).

### P3 — Wavelet → deconv → NLM final polish (card-36 order)
`cosmetic → star-masked wavelet W1-W3 → deconv → NLM final polish (luminance-masked, h≈0.5σ) → …`
- Argument: matches card-36's literal order (deconv last of linear stages) but adds post-deconv NLM as the DA3D-style "last-step" finish [10] — it cleans deconv-amplified noise afterwards; its bias affects only display polish, not the science master.
- Gate expectations: deconv G-D1/D2 unchanged (input denoised, pedestal retained); NLM-after-deconv must not erase restored FWHM — the falsifiable risk: measure FWHM restore before/after NLM; if it broadens ≥5%, P3 fails G-D1 (FWHM restore ≥25% at >1.05× direct).
- Risk: moderate (only pipeline re-smoothing deconv output). Cost: NLM again on top of deconv.

## 5. Falsification test plan

**Harness extension (`scripts/inject_recover_ring.py`)** — minimal, additive:
1. Add `--chain <stage1,stage2,...>` (choices: `wavelet`, `nlm`, `bm3d`, `epf`, `star-masked-wavelet`, `deconv=rl,iters=12,fwhm=...`), replacing the single `--denoise-mode` branch; keep that path byte-identical for regression.
2. Refactor the stage loop: after `stack_fits`, apply stages in order, running `run_stage` after each (ring amp/frac, σ, SNR_pixel, SNR_integrated) — directly tests P1/P2/P3 and each pair.
3. Extend the summary with gates: ring recovery per amp, MAD drop vs no-denoise twin, σ growth ≤1.10×. Canary flux test is separate (`bench_canary.py` / docs/18) — run each chain against the 30-frame canary for flux 0.8-1.2, hot pixels, ΔE2000 ≤2 (needs an RGB fixture: currently mono; add RGB annuli with per-channel gains).
4. `--no-star-mask` toggle to falsify the mask's protective claim (expect canary flux drop / hot-pixel rise without it).
5. Determinism: run each chain twice, assert byte-identical output.

**Acceptance criteria per pipeline** (all must hold): 8-ADU ring recovery ≥0.90 (P2 expected fail — 0.866 base); MAD drop ≥20%; σ growth ≤10%; canary flux 0.8-1.2; hot pixels not increased; median ΔE2000 ≤2; deconv gates when on (FWHM restore ≥25%, ring overshoot ≤2% peak, bg MAD ≤1.05 [11]); wall ≤90 s 4K RGB CPU (P2 likely exceeds → documented opt-in).

**Real-master check** (data available): NGC7293 chain outputs (`reports/NGC7293_validation/chain_*`) and M45 5-frame set at `D:\Users\LENOVO\Downloads\M 45_sub-20261024T190531Z-1-002\M 45_sub`. Stack 10 M45 frames, postprocess with each chain, report channel-mean balance (no cast), preview structure/ring visibility, background σ, hot-pixel count, runtime — the [M] confirmation before any default change.

## 6. Recommendation

1. **Default traditional mode = P1** (unchanged wavelet default + NLM finish-chain, both star-masked): zero gate risk, matches Siril's documented order ([1][2]); NLM pass is cheap insurance, not a second denoiser.
2. **Deconv stays after denoise** (current code) — directly supported by Siril's tip [2]; reaffirm with a G-D3 re-run when P1 ships.
3. **Star masking mandatory for every denoise stage** in the linear master (extend the legacy 4σ+dilate mask to NLM/EPF/wavelet paths) — the single highest-value change from the matrix.
4. **Luminance-first only for aggressive denoisers** (BM3D, N2V); per-channel with shared σ/κ stays for the default (ΔE gate enforces).
5. **BM3D stays opt-in** (P2), gated on 8-ADU ring recovery and ΔE/hot-pixel gates; never on fully background-subtracted data (z-clip bias); consider a shared scale instead of per-channel p99.9 to cut ΔE risk.
6. **Leave opt-in**: EPF (display-only), deconv, star recovery (frozen: recovery before postprocess [15]).
7. **Open question to pin with data**: the "minus sigma estimation step" (pass stacking σ into postprocess) is expected to improve 8-ADU recovery across all methods — fold into card 55 §2.2 rather than a separate ordering change.

## References

1. Siril 1.4.4 docs — "Noise Reduction" ("When to run Noise Reduction"; denoise command: auto-cosmetic, modulation, VST) — https://siril.readthedocs.io/en/stable/processing/denoising.html (fetched 2026-11-08). **[V]**
2. Siril 1.4.4 docs — "Deconvolution: Usage Tips" (light noise reduction before deconvolution, VST, modulation 50-60%; wavelets-then-RL recipe) — https://siril.readthedocs.io/en/stable/processing/deconvolution.html (fetched 2026-11-08). **[V]**
3. Dabov K., Foi A., Katkovnik V., Egiazarian K. 2007, IEEE TIP 16(12):1652 — BM3D (2-D DCT + 1-D Haar collaborative transform).
4. Averbuch A. et al. 2020 — "Coupling BM3D with directional wavelet packets for image denoising", arXiv:2008.11595. **[C]**
5. Wang L. et al. 2026 — "FiDeR: Denoising Astronomical Images at the Observational Resolution", arXiv:2611.01657. **[C]**
6. Michalewicz K. et al. 2023 — "STARRED: a two-channel deconvolution method with Starlet regularization", arXiv:2305.18526. **[C]**
7. Chan S.H. 2018 — "Performance Analysis of Plug-and-Play ADMM", arXiv:1809.00020. **[C]**
8. Beckouche S., Starck J.-L., Fadili J. 2013 — "Astronomical Image Denoising Using Dictionary Learning", arXiv:1304.3573. **[C]**
9. Shamsi Z.H., Kim D.-G. 2013 — "Multiscale Hybrid Non-local Means Filtering Using Modified Similarity Measure", arXiv:1304.0839. **[C]**
10. Siril source clone `D:\tapcode\AstroStack\siril-master\`: `src/algos/wavelet_denoise.h`; `src/filters/nlbayes/call_nlbayes.cpp` (SOS, auto-σ); `src/filters/da3d/DA3D.hpp` (guide = NL-Bayes/BM3D output); `src/filters/deconvolution.c` (TV α=1/3000, stop=0.002); `src/filters/deconvolution/deconvBregman.cpp:110-127` (luminance-only SB). **[V]**
11. Card 36 `reports/research_20261107/36_research_card_denoise_deconv.md` (G-D1/D2/D3; RL constant-init measured bg MAD 0.94-0.96; NL-Bayes/DA3D default OFF). **[V]**
12. Digest B1 `reports/research_20261108/denoise_bigresearch/digest_traditional_denoise_b1.md` (wavelet W rings 0.927/0.933/0.946; BM3D 0.866 @8 ADU, ~2× SNR; N2V chroma collapse; ΔE gate rationale). **[M]/[V]**
13. `docs/18_DRIZZLE_DENOISE_GATES.md` (W1/W2/W3; MAD drop; module <90 s). **[V]**
14. AGENTS.md doctrine (measure-first; no silent fallback; parity/golden tests). **[V]**
15. `reports/research_20261107/51_recovery_interaction_matrix.md` (CLI order: recovery → palette → star removal → postprocess; D2-4 bg-extraction-over-recovery; D1-11 denoise postprocess-only). **[V]**

*End of digest B3. No source file modified.*
