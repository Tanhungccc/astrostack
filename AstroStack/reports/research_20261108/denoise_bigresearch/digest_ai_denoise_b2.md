# Digest B2 — AI denoise models: landscape, N2V-on-masters dissection, new-model proposal, research questions

Date: 2026-11-08 · Agent B2 · For Option 2 (user-selectable AI denoise) alongside traditional default (wavelet+NLM+BM3D dual-mode, card 55).
Inputs: digests A1/A2/A3, card 55 rev2, `src/astrostack/ai/n2v.py`, `onnx_denoise.py`, `model_manager.py`. Every claim re-verified against arXiv (abstract/full text) 2026-11-08; unverifiable IDs flagged.

## 1. Self-supervised/unsupervised landscape (2018–2026)

| Method | Ref | Core idea | Assumptions | Astro/low-light record & caveats |
|---|---|---|---|---|
| Noise2Void | [1] | Blind-spot: replace center pixel with random surrounding value; loss on masked pixels only | Signal not pixel-independent; noise conditionally pixel-independent | Standard N2V **underestimates faint-galaxy flux** in PAU (full-text verified) [3]. |
| N2V2 | [2] | BlurPool instead of MaxPool, non-residual U-Net, drop top-level skip, better replacement strategy | same | Fixes checkerboard; cheap upgrade to any N2V. |
| Noise2Self | [4] | J-invariant function family calibrates any denoiser from noisy data alone | noise independence in some dimension | Framework result, not a network. |
| Blind-Spot Networks (BSN) | [6] | Dilated-conv architecture blind spot; no inference-time masking | same | Efficient; attention variants leak blind-spot info via downsampling (TBSN [7]). |
| R2R | [8] | Recorrupt noisy image twice; equals supervised MSE for Gaussian | known noise model | Original R2R: **no arXiv** (CVPR 2021; A1's 2106.07604 was a geometry paper — wrong). GR2R [9] extends to Poisson/Gamma (unbiased; SURE special case); L2R [10] removes noise-model knowledge and handles spatially correlated noise. |
| Neighbor2Neighbor | [11] | Two sub-sampled neighbor views as training pair | local smoothness | Good when noise model unknown. |
| Self2Self (dropout) | [12] | Per-image Bernoulli masks; average dropout predictions | strong self-similarity | Slow; astro use verified (solar magnetograms 8→2 G; HST galaxies) [13]. A1's 2001.10024 was wrong (magnetism paper). |
| Noise2Fast / Domino | [14] | Checkerboard/domino downsampling splits; fast zero-shot | local smoothness | Fast; less accurate than Self2Self. |
| Split-blind family | [15] | Equivariant splitting & subsampling variants | varies | No arXiv paper literally titled "Split-Blind Denoising" exists (searched 2026-11-08); concept family [14][15] documented. |
| DIP | [16] | Untrained network as image prior | requires early stopping | Reject for this app (A1–A3). |
| MASH | [17] | Mask+shuffle weakens local noise correlation | correlated-noise scale knowable | Directly relevant to stacked masters (§2/§4). |
| Blind2Unblind | [18] | Reuse visible blind spots after masked loss | same as N2V | Better sample efficiency. |
| Noise2Score / Tweedie | [19] | Score matching under known noise; Tweedie denoiser | noise model known | Theoretically clean, heavier. |
| PG-BSN | [20] | Poisson-Gaussian blind-spot, hyperparameter-free, **test-time adaptation** to target image | PG noise | Supports RQ3 feasibility. |
| Poisson2Sparse | [21] | Sparsity prior; single-image Poisson | Poisson | Bioimaging. |
| GAP | [22] | Predict next photon arrival; MMSE + posterior sampling | shot noise | Excellent but generative sampling too heavy for v1. |
| Noise2Noise | [23] | Two independent noisy views of same signal | static scene, independent draws | Noise2Astro [24]: Poisson flux recovery 98.13% with N2N on simulated data — pair-based self-supervision preserves flux when noise model is right. |
| Supervised refs | [25]–[30] | DnCNN, FFDNet (per-pixel noise-level map — handy for astro sky-varying noise), NAFNet (SIDD 40.30 dB), SCUNet (blind noise + degradation synthesis), SwinIR, EDSR | paired clean/noisy | Only usable via synthetic pairs; no clean astro truth. |
| Astronomy-specific | [24][13][31][3][32][33][34] | Noise2Astro; Self2Self+TDR; ASTERIS; PAU N2V; U-Net on HST-like sims (Vojtekova); dictionary learning; deepCR | — | ASTERIS: multi-exposure spatiotemporal transformer; +1.0 mag depth at 90% completeness/purity, PSF+photometry preserved, JWST/Subaru; **needs per-exposure frames, not a master** [31]. deepCR is cosmic-ray inpainting, not denoising [34]. |

## 2. N2V on masters: what matters

**Failure mode (full-text verified).** PAU [3]: standard N2V flux-ratio for faint galaxies (NB645, 22≤i_AB<23) peaks far below unity. Cause: pixel-level MSE + learned prior favors smoother/lower-flux reconstructions at low SNR. Fixes: (a) **bounded-output = ELU(α=0.1) after final linear** (keeps gradient, lower bound −0.1); (b) **LoRA fine-tune** on frozen backbone with two aperture-flux losses — `L_pb` (MAE between input/output aperture flux of same stamp) + `L_pd` (paired-difference on repeated exposures), unweighted sum; both via a differentiable aperture-photometry operator. Result: repeated-exposure σ68 = 0.529 (~47% scatter reduction) with median flux ratio ≈1. Explicit conclusion: **evaluate photometrically, not by PSNR**; method preserves PAUS flux *scale*, not necessarily true flux.

**Blind-spot masking.** Original N2V masks the patch *center*, replaced by a random surrounding value [1 §3.4]. `n2v.py` masks 2% of pixels ±2px neighbor. Guidance: higher density accelerates convergence; N2V2 mean-neighbor replacement reduces artifacts [2]; use the *same mask across RGB channels*; architectural BSN (dilated [6]) needs care with U-Net skips (TBSN leak analysis [7]).

**RF vs PSF.** Seestar-class PSF FWHM ≈ 2–5 px (local knowledge). PAU measured weak residual autocorrelation in reduced images (readout-filter horizontal structure) [3 App. A]. 3-level U-Net RF ≈ 32–44 px (estimate) is marginal vs correlated pedestals; target RF ≈ 64–96 px (4 levels).

**Loss.** Ranked by evidence: masked MSE (baseline, flux-biased [3]) → +ELU bounded output (cheapest verified fix [3]) → +flux-aware losses when catalogs/repeats exist [3] → VST/Anscombe transform before masked MSE (low-cost Poisson approximation; proposal, unverified) → PN2V full likelihood (**rejected by PAU**: correlation-sensitive, background artifacts [3 App. A.2]).

**Normalization.** Fixed global p99.9 scale (sidecar) is the verified weak point: single-stack scale compresses faint structure, and per-crop scales at train break inference equivalence. Keep a per-master global scale defined after sky subtraction; sidecar must store absolute source hash (A2: dead relative path ⇒ silent NL-means fallback).

**Validation.** Single-object training memorizes one field's PSF/noise. Validate **by field**: hold out M45 when training on NGC7293+synthetic, and vice versa (A3 F5 cross-field σ gate).

**Hardware (RTX 5060 Laptop 8 GB; measured A2).** Tiny net: 5k iters ≈162 s GPU, 10k ≈320 s. PAU backbone: 200 epochs×2000 stamps ≈2 h (GPU unknown). Memory not binding at 128–256 crops, batch 8–16.

## 3. Proposal: Alcyone

**Interface.** 3-channel linear master crops, 128 (train)/256 (export); channels-first `(3,H,W)`; ONNX dynamic H/W; runs **before background extraction** (card 55 §2.1); luma-only at inference (existing `denoise_tiled` feathering).

**Backbone: U-Net, 4 levels, 24/48/96/192 ch, 2×(Conv3+ReLU)/block, BlurPool down, ConvTranspose up + skip cats, 1×1 out.** Justification: U-Net is validated by N2V [1] and astro U-Net work [32]; multi-scale context helps faint extended structure; N2V2 tweaks suppress checkerboard [2]; EDSR-style single-stream [30] is weaker multi-scale and needs explicit blind-spot care in its global skip. Params ≈1.5–2.5M (vs 0.5M today); RF ≈64–96 px (estimate); fits 8 GB.

**Recipe (staged).**
1. *Synthetic pretrain* (50k–100k crops): Poisson–Gaussian, Moffat PSF (α=1, β=4.76 [3 App. B]), sky calibrated to gain 19.42 ADU/e⁻, bias 1018.3, stars + nebula. Truth available → optional supervised auxiliary loss later.
2. *Real multi-field pretrain*: NGC7293 (50 fr) + M45 (221 fr) masters, ~2k–5k crops each (stride 64, d4 aug), N2V masking 2–4%, same mask across channels, masked MSE + ELU output.
3. *Deploy-time LoRA fine-tune* (PAU-style [3]): frozen backbone + low-rank adapters, `L_pb`+`L_pd`; M45 221-frame set split into two sub-stacks to *measure* σ68 for the gate.
4. Optional joint supervised masked+MSE on synthetic pairs.

**Data budget.** 2 real masters now (minimum viable with synthetic pretrain); grow to 4–6 over time; user fields contribute fine-tunes, not pretrains.

**Training time (estimate from A2).** 10k iters ≈15–25 min; 50k ≈1–2 h on RTX 5060; LoRA fine-tune minutes.

**ONNX/inference.** Export 256, dynamic axes. Tiled 4K (3840×2160), tile 512, overlap 32, luma: ≈1.5–3×10¹³ FLOPs fp32 → ≈1.5–3 s GPU fp32 / ≈0.5–1 s fp16; CPU ORT (today's only EP, A2) ≈5–20 s. Requirement: loud onnxruntime-gpu routing, no silent CPU fallback.

**Evaluation (photometric suite).** Reuse `inject_recover_ring.py`, `f50_metrics.py`, canary, cross-field σ; new: flux-ratio distribution, σ68 via M45 sub-stacks, ΔE2000 post-WB (A3 F2), purity on empty synthetic fields. Gates: faint-flux recovery ≥0.90; canary ratio 0.8–1.2; ring SNR ≥ baseline; bg σ growth ≤10%; cross-field no blow-up; 0 new spurious detections vs raw.

## 4. Novel research questions (hypothesis + cheap falsification)

- **RQ1 — Correlation-aware blind-spot training.** *H*: post-stack residuals are weakly correlated (PAU measured autocorrelation [3 App. A]); MASH shuffle [17] or L2R learnable recorruptor [10] should stop the net treating correlated residuals as signal. *Falsify*: plain N2V vs MASH-shuffled on identical NGC7293 crops; compare ring recovery + bg autocorrelation on holdout — no gain ⇒ H false.
- **RQ2 — Train on RAW frames vs stacked masters (two-stage denoiser).** *H*: per-frame noise is nearer i.i.d. Poisson; denoise-then-stack preserves faint flux (PAU used reduced images for pipeline compatibility, not optimality [3]). *Falsify*: synthetic frames with known sky → denoise-frames-then-stack vs stack-then-denoise; compare faint-flux recovery (reuse inject-recovery with `--n-frames`).
- **RQ3 — Test-time adaptation per observation night.** *H*: PG-BSN-style test-time adaptation [20] or minutes of LoRA fine-tune on the user's master closes the OOD gap. *Falsify*: split a master in half; fine-tune on half, evaluate on the other vs frozen model; held-out degradation ⇒ overfitting.
- **RQ4 — Star-mask-conditioned denoising.** *H*: conditioning on a star mask lets the net allocate capacity to background and protects PSF photometry (also interacts with Seestar ~13% per-frame suppression confound, A3 F4). *Falsify*: inject known-flux PSFs in a sky-only synthetic field; compare peak/flux retention with vs without conditioning; ringing/leak ⇒ reject.
- **RQ5 — Photometric vs PSNR rankings.** *H*: rankings disagree (PAU conclusion [3]). *Falsify*: train plain N2V / ELU-bounded / +flux-loss; rank by PSNR vs flux-ratio/σ68; report disagreement (mandatory deliverable).
- **RQ6 — Hallucination audit (hard negatives).** *H*: denoisers can invent faint sources in empty sky. *Falsify*: run existing detection (`stars_5sig`/extractor) on synthetic sky-only fields before/after denoise; gate: no detection increase vs raw.
- **RQ7 — Noise-model-aware loss at equal compute.** *H*: Anscombe/VST-masked-MSE beats plain masked MSE without PN2V's correlation sensitivity. *Falsify*: same arch/data, three losses, photometric suite.
- **RQ8 — Receptive-field sizing vs PSF.** *H*: RF ≥ 8×PSF-FWHM suffices; larger RF overfits sparse fields. *Falsify*: sweep depth 2–5 levels (RF 32–128 px) at fixed param budget; compare faint recovery + validation loss.
- **RQ9 — N2V2 tweaks transfer to astro.** *H*: BlurPool + mean-neighbor replacement + dropped top skip reduce checkerboard and hot pixels on masters. *Falsify*: residual autocorrelation flatness + hot-pixel counts (cheap A/B).
- **RQ10 — Synthetic-to-real transfer.** *H*: synthetic pretrain + small real fine-tune beats real-only at equal crop budget. *Falsify*: hold-out real fields; compare photometric gates.

## 5. Recommendation for Option 2

**Build (staged gates):**
- *Stage 0 (measure-first)*: extend `inject_recover_ring.py` with `n2v|nlmeans|epf|bm3d`; run the existing shipped N2V ONNX on the same harness; freeze photometric suite (flux-ratio, σ68 via M45 sub-stacks, canary, cross-field σ, purity). Fund Stage 2 only if Stage 0 shows the current N2V fails a gate a fixed model plausibly passes.
- *Stage 1 (minimal)*: fix `n2v.py` — mono/2D, sidecar absolute hash, validation split, determinism, augmentations; retrain; full gates.
- *Stage 2 (Alcyone)*: per §3; gates incl. faint-flux ≥0.90, canary 0.8–1.2.
- *Stage 3*: ONNX + loud ORT-GPU routing; ship as Option 2 beside traditional.

**Not to attempt (evidenced):** DIP [16] (slow/unstable); ASTERIS-style multi-exposure [31] (needs frames; park for future pre-stack mode); full PN2V likelihood [3 App. A.2] (correlation-sensitive artifacts); transformer-heavy backbones now (blind-spot subtlety [7], no astro photometric evidence); GAP-style generative sampling [22]; supervised training on real data without truth (synthetic pairs only auxiliary); star-removal inside the denoiser (separate problem).

## Verification notes
- Full text read today: PAU 2611.05447 (ELU(α=0.1); L_pb+L_pd; LoRA; PN2V rejection; App. A correlation), N2V 1811.10980 (§3.4), N2V2 2211.08512, GR2R 2412.04648, L2R 2603.25869, ASTERIS 2602.17205, MASH 2404.09389, TBSN 2404.07846, DnCNN 1608.03981, FFDNet 1710.04026, NAFNet 2204.04676, SCUNet 2203.13278, SwinIR 2108.10257, EDSR 1707.02921, Noise2Astro 2209.07071, DIP 1711.10925, PG-BSN 2002.09558, Poisson2Sparse 2206.01856, GAP 2307.06607, Self2Self+ 2307.10695, Noise2Fast 2108.10209, Domino 2212.02439, deepCR 1907.09500, Vojtekova 2011.07002, dictionary learning 1304.3573, Elad survey 2301.03362.
- Corrections to A1: R2R and Self2Self originals have no arXiv (CVPR 2021/2020; A1 IDs wrong); "Split-Blind Denoising" and "STARE" (radio transient project, astro-ph/9712330) not found as denoising methods.
- Local/physical: gain 19.42 ADU/e⁻, bias 1018.3, Moffat α=1 β=4.76 (PAU sims); PSF FWHM ≈2–5 px (local, not arXiv-verified).
- Estimates (not measured): RF values, GPU timings extrapolated from A2 (162s/5k), ONNX latency.

## Refs
1. N2V — arXiv:1811.10980 · 2. N2V2 — arXiv:2211.08512 · 3. PAU N2V — arXiv:2611.05447 · 4. Noise2Self — arXiv:1901.11365 · 6. Efficient BSN — arXiv:2008.11010 · 7. TBSN — arXiv:2404.07846 · 8. R2R — Pang/Zheng/Quan/Ji, CVPR 2021 (no arXiv) · 9. GR2R — arXiv:2412.04648 · 10. L2R — arXiv:2603.25869 · 11. Neighbor2Neighbor — arXiv:2101.02824 · 12. Self2Self — Quan et al., CVPR 2020 (no arXiv) · 13. TDR — arXiv:2502.16807 · 14. Noise2Fast — arXiv:2108.10209; Domino — arXiv:2212.02439 · 15. Equivariant Splitting — arXiv:2510.00929 · 16. DIP — arXiv:1711.10925 · 17. MASH — arXiv:2404.09389 · 18. Blind2Unblind — arXiv:2203.06967 · 19. Noise2Score — arXiv:2106.07009 · 20. PG-BSN — arXiv:2002.09558 · 21. Poisson2Sparse — arXiv:2206.01856 · 22. GAP — arXiv:2307.06607 · 23. N2N — arXiv:1803.04189 · 24. Noise2Astro — arXiv:2209.07071 · 25. DnCNN — arXiv:1608.03981 · 26. FFDNet — arXiv:1710.04026 · 27. NAFNet — arXiv:2204.04676 · 28. SCUNet — arXiv:2203.13278 · 29. SwinIR — arXiv:2108.10257 · 30. EDSR — arXiv:1707.02921 · 31. ASTERIS — arXiv:2602.17205 · 32. U-Nets astro — arXiv:2011.07002 · 33. Dictionary learning — arXiv:1304.3573 · 34. deepCR — arXiv:1907.09500 · 35. Elad survey — arXiv:2301.03362
