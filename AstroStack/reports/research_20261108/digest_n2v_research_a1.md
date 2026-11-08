# Digest A1 — N2V/DIP for master-frame denoising: right choice? What's better (2024–2026)?

Target: linear stacked master frames (Poisson-limited, no clean truth). Baseline: a-trous W1–W3 + NL-means + edge-preserving. Existing `ai/n2v.py`: blind-spot N2V, tiny U-Net 16/32/64, 400 iters, crop 128, batch 8, MSE on blind spots, 2% masks ±2px, global 99.9th-pct scale, ONNX export.

## TL;DR
N2V is the most-cited self-supervised denoiser and trains in minutes on an RTX 5060 — but peer-reviewed astronomy evidence (PAU Survey, Nov 2026) shows **standard N2V systematically underestimates faint-galaxy flux**, the identical failure mode AstroStack already observed ("N2V after background extraction eats faint signal"). DIP is not competitive (per-image, early-stopping, overfits). What is genuinely better in 2024–2026: (a) **noise-model-aware blind-spot variants** (Poisson-Gaussian), (b) **flux-aware N2V recipes** (bounded output + LoRA + flux losses, PAU), (c) **multi-exposure spatiotemporal self-supervised** (ASTERIS) — but (c) consumes per-exposure frames, which a master frame no longer contains. For a single master frame, **improving the classical pipeline (add BM3D-style collaborative filtering on linear data)** remains the lowest-risk, highest-certainty call.

## 1. SOTA self-supervised denoisers (no clean targets)
| Method | Anchor | Core assumption / notes |
|---|---|---|
| Noise2Void (N2V) | 1811.10980 | Blind-spot masking; assumes **pixel-wise independent noise** |
| Noise2Self | 1901.11365 | General J-invariant framework; same independence assumption (stated premise) |
| Efficient BSN | 2008.11010 | Same assumption; faster; 2024 transformer-BSN: 2404.07846 |
| Recorrupted-to-Recorrupted (R2R) | via GR2R 2412.04648 | Equivalent to supervised MSE for Gaussian; GR2R extends to **Poisson/Gamma** — key for astro |
| Neighbor2Neighbor | 2101.02824 | Sub-sampled neighbor pairs |
| Self2Self | orig 2001.10024 (ID recalled, not directly re-verified) | Per-image dropout ensemble; expensive; astronomy use verified below |
| Deep Image Prior (DIP) | 1711.10925 | Zero-shot, architecture prior; needs early stopping (noise fitting), per-image cost |
| Correlated-noise handling | MASH 2404.09389 | Masking/shuffling weakens local noise correlation — directly relevant to stacked data |
| Noise-distribution-agnostic recorruption | 2603.25869 (2026) | R2R generalization without knowing noise model |

**Astronomy successes (verified):**
- **Noise2Astro** (2209.07071): N2N on simulated survey data; Poisson flux recovery 98.13% — i.e. self-supervised *can* preserve flux when noise model/regime is right.
- **Self2Self solar magnetograms** (2502.16807): noise 8 G→2 G; HST galaxy structures clearer; includes deviation-threshold restoration step.
- **ASTERIS** (2602.17205): transformer, spatiotemporal across exposures; JWST/Subaru validation; +1.0 mag detection depth at 90% completeness/purity, PSF+photometry preserved; 3x more z>9 candidates. **Requires multi-exposure stacks — not applicable to an already-stacked master.**
- **PAU Survey** (2611.05447): N2V on real survey images (NB645): standard N2V flux-ratio distribution peaks **far below unity** (systematic faint-flux loss); fixed by bounded-output layer + LoRA fine-tune + two flux-aware losses (repeated-exposure flux scatter σ68 0.529 ≈ 47% reduction). Explicit conclusion: *evaluate with photometric diagnostics, not PSNR.*

## 2. Is N2V suited to astronomical master frames?
- **Verified (PAU):** standard N2V underestimates faint fluxes. Physics: self-supervised/MMSE training shrinks low-SNR estimates toward the prior mean — faint extended + PSF-limited sources get attenuated, mimicking the "NaN/OOD eats faint signal" report.
- **i.i.d. assumption breaks after background extraction** (verified via N2Self premise + MASH): stacking/registration interpolation and pedestal/background subtraction correlate residuals across pixels; blind-spot sampling then no longer draws an independent noise sample → network learns signal structure instead of noise. MASH mitigates correlated noise, but expects you know/measure correlation.
- **Poisson regime:** plain L2 on raw counts misweights bright vs faint pixels; Poisson/Gamma-aware losses (GR2R, Poisson2Sparse 2206.01856, PG-BSN 2002.09558, Blind2Sound 2303.05183) are the correct upgrade.
- **Current trainer specifics:** global 99.9th-pct scaling compresses faint structure toward noise floor; stochastic seeding makes training non-deterministic (doctrine conflict with golden/parity tests); ONNX export is a second inference-surface drift risk.

## 3. Classical non-DL baselines (proven, cheap, deterministic)
- **BM3D / VBM3D** (Dabov, IEEE TIP 2007; Zhao 2007): still the reference non-learning baseline (2408.05697); excellent on near-Gaussian; Anscombe/VST variant handles Poisson approximately. Suitable as collaborative-filtering addition to current pipeline.
- **NL-means** (Buades 2005): already in app; keep.
- **Multi-scale a-trous wavelets** (Starck & Murtagh 1994/2002): current W1–W3; standard in Siril/GraXpert-style astro denoise.
- **FastWhitening / frequency-domain whitening** (amateur-community tactic, no arXiv anchor — believed, not verified): stationarize noise before NLM; cheap, but no published quantitative astro benchmark.

## 4. "Train N2V really strong" reality check
- **Data:** need crops from *many* stacks covering target noise levels/objects; single-stack training memorizes that stack's PSF/noise (PAU trained on survey tiles + sims, fine-tuned per survey). Diversity >> iteration count.
- **Augmentations:** rotations/flips standard; helps blind-spot sampling.
- **Loss:** on blind spots only (current impl already does this); **bounded output** and **flux-conservation loss terms** (PAU) are the proven fixes for the observed failure.
- **Compute on RTX 5060 (16GB):** current tiny U-Net (~2M params), 128-crop, batch 8, 400 iters ≈ **1–3 min GPU vs ~15–40 min CPU** (estimate; sanity-checked against network size — not benchmarked). Compute is not the blocker; validation design is (photometric diagnostics, not PSNR).

## 5. Seestar S50 / ZWO CMOS landscape
- File app applies in-app processing (stacking incl. built-in flats/darks; AI denoise/sharpening toggles) — direct forum/thread verification blocked (CloudyNights behind Cloudflare; search engines geo-scoped/CAPTCHA'd today).
- **Verified (community GitHub guide, trent-pr1ntf/SeeStar-Processing-Guide):** consensus practice is to *bypass* app processing for science — save FITS and re-process externally (Siril + GraXpert denoise in the walkthrough; "Denoise" step, repeat if needed). I.e., the market's own denoise tooling is classical, and an in-app-AI-processed JPEG is not a denoising target.
- Conclusion: external denoise should operate on linear FITS stacks; Seestar-specific AI-denoise compensation is a non-goal for our app.

## 6. Recommendation matrix
| Option | Expected gain | Risk | Cost | Verdict |
|---|---|---|---|---|
| **A. Keep classical, improve it** (add BM3D/VBM3D on linear pre-stretch data; keep a-trous+NLM) | Moderate, certain; deterministic; no validation trap | Low | 1–2 dev weeks | **Recommended default** |
| B. Fix N2V per PAU recipe (multi-stack crops + bounded output + flux loss + photometric eval) | Real if validated on faint sources; unproven on our data | Medium (bias can persist) | ~1–2 weeks incl. golden flux tests | Conditional: run only with flux-conservation acceptance gate |
| C. ASTERIS-style multi-exposure self-supervised | Highest ceiling (+1 mag) | Medium-high (per-exposure data plumbing) | High | Defer; revisit for GUI pipeline pre-stack |
| D. DIP | Low (slow, needs early stopping) | High (overfit/noise) | Medium | Reject |

## Verification notes
- Verified via fetched abstracts: 1811.10980, 1901.11365, 2008.11010, 2404.07846, 2412.04648, 2101.02824, 2404.09389, 2603.25869, 1711.10925, 1803.04189, 2209.07071, 2502.16807, 2602.17205, 2611.05447, 2002.09558, 2206.01856, 2303.05183, 2408.05697.
- IDs recalled but not re-verified today: Self2Self original (2001.10024), BM3D/NL-means/a-trous classic journal refs, VBM3D, Anscombe.
- Estimated (not measured): RTX 5060 training time.
- Seestar in-app "AI denoise" existence: believed from product/community familiarity; forum-level confirmation blocked (Cloudflare) — treat as suspected until primary thread fetched.

## Refs
1. N2V — arXiv:1811.10980 (Krull et al. 2019)
2. Noise2Self — arXiv:1901.11365 (Batson & Royer 2019)
3. Efficient BSN — arXiv:2008.11010; Transformer-BSN — arXiv:2404.07846
4. GR2R — arXiv:2412.04648; Learning to Recorrupt — arXiv:2603.25869
5. Neighbor2Neighbor — arXiv:2101.02824; MASH — arXiv:2404.09389
6. Self2Self — arXiv:2001.10024 (recalled); astro use — arXiv:2502.16807
7. DIP — arXiv:1711.10925; Noise2Noise — arXiv:1803.04189
8. Noise2Astro — arXiv:2209.07071
9. ASTERIS — arXiv:2602.17205 (2026)
10. PAU N2V — arXiv:2611.05447 (2026)
11. Poisson2Sparse — arXiv:2206.01856; Self-supervised PG — arXiv:2002.09558; Blind2Sound — arXiv:2303.05183
12. BM3D vs deep baselines — arXiv:2408.05697; BM3D — Dabov et al., IEEE TIP 16(12) 2007; NL-means — Buades et al. 2005; a-trous — Starck & Murtagh 1994/2002
13. SeeStar Processing Guide — https://github.com/trent-pr1ntf/SeeStar-Processing-Guide (verified)
14. Seestar in-app AI processing — suspected; primary forum refs blocked (CloudyNights Cloudflare)
