# Signal-safe cleaning & protection — unified design (3-agent research, 2026-11-05)

User requirement: remove TRUE noise → reveal nebula/galaxy color and faint stars;
never mistake a real signal (e.g., a faint star next to a bright one) for noise.
All claims must be validated by injection-recovery. ~45 sources across 3 agents.

## Core principle (all agents agree)

**Every cleaning step must be GEOMETRIC or TEMPORAL, not flux-thresholded.**
The only statistical step (wavelet denoise) is conservative, joint-channel, and
gated against the robust stack.

## 1. Noise removal that cannot eat signal (agent 1)

| Noise | Method | Why signal survives |
|---|---|---|
| Read/shot | bias/dark; inverse-variance weighting; MAD | additive/symmetric; sources exceed coherently |
| FPN | dither + shift-and-combine | pattern fixed, stars move |
| Hot pixel | temporal persistence ≥70% frames at same detector coord; neighbor median | stars change coords per frame |
| Cosmic ray | L.A.Cosmic (Laplacian ℒ⁺/ℱ≈21 vs stars 0.7–1.8) | geometric test, not flux |
| Satellite/meteor | Hough/Radon on single-frame residual; length ≥20px, width ≤3px | PSF is compact |
| Sky/ring | mesh background ≥5×FWHM (≈64px); flat/dark | aggressive local sky carves faint color — banned |

Stack recipe: center=median, scale=1.4826·MAD; clip ±3σ **winsorize** (never delete);
N≥30 → inverse-variance weighted mean; N<30 → median.
Acceptance: ε(5σ)≥90%, CR removal ≥97%, star-flux residual <2%, Δcolor<0.05 mag.

## 2. Protect faint sources near bright ones (agent 2)

Golden rule: **never subtract a single-star model in isolation; fit overlapping
sources jointly; treat residual structure as signal until proven otherwise.**

Pipeline:
0. Empirical PSF (Moffat/Gaussian; iterate with neighbor fits).
1. Background2D with source mask (interpolate under detections, don't subtract
   inside PSF footprint).
2. Detect liberally: matched-filter + wavelet significance; flag inside_halo.
3. Group candidates (SourceGrouper ≥ PSF footprint) → **joint fit all members**
   (Σ αᵢ PSF + local polynomial bg, LM with positivity).
4. Subtract ONLY the group model; re-detect residuals; PSF-matching residual →
   promote to candidate; non-PSF residual → write to `uncertain` map (never delete).
5. BIC/AIC per group to decide companion vs single source.
6. Keep reliability flags.
Acceptance: ≥95% recovery at 5px, ≥85% at 3px for f≥0.1; 0% deletion f≥0.05.

## 3. Breakthrough denoise (optional stage, agent 3)

"GalDenoise": compact U-Net (~1M) trained self-supervised via Blind2Unblind on
real crops + **injection-regularized flux preservation** (loss on injected PSF
stars and nebula blobs). Output gated: F = min(D, S + kσ), star pixels fall back
to PSF-fit photometry. Validation identical injection suite + OOD gate on
held-out Seestar LP data.

## Recommended unified AstroStack pipeline

calibrate (bias/dark/flat if available)
→ per-frame CR (astroscrappy, sigclip 4.5-5)
→ streak mask (Hough/Radon)
→ register (hierarchical, cubic)
→ stack winsorized/weighted (joint mask)

→ sky (mesh ≥64px, masked)
→ wavelet denoise (3σ small scales, JOINT R/G/B mask)
→ (optional) GalDenoise gated
→ detect+joint-fit photometry (source protection)
→ render (MTF + sRGB)

Validation: one inject-recover suite for stars (SNR 3-25) + nebula color,
run per stage; CI-able via pytest (20-injection fixed suite).
