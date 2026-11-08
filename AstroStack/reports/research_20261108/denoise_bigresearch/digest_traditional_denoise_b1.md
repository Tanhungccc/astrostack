# Digest B1 — Traditional (non-AI) denoise branch: algorithms, integration, impact, recommendation

**Scope.** Classical denoise branch for AstroStack's linear master: wavelet à-trous, Non-Local Means (NLM), BM3D, sigma estimation, and their interaction with "stacked → nearly Gaussian noise". Companion to A1 (AI branch). Legend: **[M]** measured in AstroStack harness/repo; **[V]** verified in repo source (ours or Siril clone); **[C]** cited literature, not re-measured.

**TL;DR.** Current default (wavelet W1–W3 + NLM + EPF) is gate-green and lowest-risk. BM3D is the strongest SNR tool (~2× integrated SNR, measured) but faint 8-ADU ring recovery drops to 0.866 (gate 0.90) and per-channel normalization risks color drift. Recommended bundle: **wavelet default**, NLM as finish-chain smoother, BM3D opt-in (gated), EPF display-only.

## 1. Candidate algorithms — deep dive

### 1.1 Wavelet à-trous (starlet)
- Transform: separable B3-spline kernel [1,4,6,4,1]/16, hole stride 2^s per scale → N detail layers + smooth residual with **exact reconstruction** (`atrous_decompose`/`atrous_reconstruct`, wavelets.py:53/74). **[V]**
- Thresholding: (a) k-sigma (|w| > k·σ) — classic astro k=3 [1][2]; (b) hard vs soft — hard preserves amplitude but rings at τ; soft (`sign·max(|w|−τ,0)`) trades amplitude bias for continuity; code uses **soft** (wavelets.py:130) **[V]**; (c) FDR per-scale τ, adaptive to signal density, better weak-source protection [4]; (d) cycle-spinning [5] — marginal for undecimated a-trous, not implemented.
- Scale selection: Siril model σ_j = σ_global·e_j (propagation factors), k=3 default, per-scale f[j], sigma source PROPAGATED vs PER_BAND; methods THRESHOLD/BISHRINK/GSM (`siril-master/src/algos/wavelet_denoise.h`) **[V]**. AstroStack defaults: 5 scales, **kill_scales=2** (W1–W2), keep W3+residual, per-scale MAD when `noise_sigma=None` (wavelets.py:82). **[V]**
- Refs: Starck & Murtagh 1994 [1]; Starck et al. 2002 [2]; Siril ships the same constituent incl. optional Anscombe VST domain [12] **[V]**.
- Limits: fixed k can eat faint extended emission (8-ADU rings) when σ overestimated; per-scale MAD fixes scale variance, not global σ bias. Assumes ≈Gaussian; on Poisson subframes it fails — hence "denoise only the stack" rule (wavelets.py:102-104). **[V]**

### 1.2 Non-Local Means
- Mechanism: weight each pixel by patch-similarity across the image; preserves edges/filaments (Buades et al. 2005 [9]). Wrapper: `skimage.restoration.denoise_nl_means`, fast_mode, template 7/search 21, Immerkær Laplacian-based robust σ fallback (postprocess.py:609-624). **[V]**
- Astro usage: Siril ships **NL-Bayes** [11] and **DA3D** (`siril-master/src/filters/nlbayes`, `da3d` — verified; plain NLM absent there) **[V]**; NL-Bayes = NLM's Bayesian generalization (pilot means → Wiener on residuals), strictly stronger at similar cost; DA3D adds a depth/noise map; both default OFF in Siril (card 36).
- Limits: h must scale with σ (too small ⇒ no-op, too large ⇒ smoothing); faint rings survive when h≈σ, but NLM lacks the 3-D collaborative SNR gain of BM3D.

### 1.3 BM3D (Dabov et al. 2007 [10])
- Mechanics: (1) grouping of similar blocks (8×8, search 39×39 typ.) → 3-D stacks; (2) collaborative hard-threshold filtering (3-D transform: 2-D DCT + 1-D Haar, hard-threshold, invert, weighted aggregation); (3) Wiener second stage with first-pass pilot. ~2–3 dB over NLM at σ=25 [10][13].
- Sensitivity: σ (noise parameter) mismatch degrades the Wiener stage [14]; block/search size trades speed vs quality (search² dominates cost).
- Poisson limitation: assumes i.i.d. Gaussian; Poisson counts undersmooth bright regions and bias faint sources — fixed by Anscombe/VST [6][7] or Poisson-Gaussian models [8]. **Post-stack (CLT) the Gaussian assumption is *more* valid**; residual non-Gaussianity = spatially varying σ (opt_wmean) and correlated residual from registration.
- Wrapper (`denoise/bm3d.py`): GPL-3.0 `bm3d` PyPI package; per-channel: normalize by p99.9(|data|), σ_psd = clip(σ/scale, 1e-6, 1), **clip z to [0,1]**, run, restore scale; `estimate_sky_sigma` = 1.4826·MAD; docstring documents percentile-cut bias (8.99 vs true 20). Profiles `np/refilter/vn/lc/hi`. **[V]**

### 1.4 Sigma estimation × "stacked ≈ Gaussian"
- MAD σ = 1.4826·median|w−median w| [3] — used in wavelets.py:126, bm3d.py:40. **[V]**
- Anscombe/VST [6][7]: stabilizes Poisson → Gaussian; Siril integrates forward/inverse (ANSCOMBE_FLOAT_SCALE 65535) [12] **[V]**; AstroStack doesn't — fine for 10-frame mean stacks, matters at 8 ADU.
- Poisson-Gaussian models [8]: AstroStack calibrates gain 19.42 ADU/e⁻, bias 1018.3, read noise 0 (bm3d.py header) **[V]** — a per-pixel σ-map upgrade path exists (card 55 §2.2, flagged in wrapper).

## 2. Implementation & integration in AstroStack

- **Ordering.** Spec: denoise on linear master, before background extraction. Actual path (`process_background_and_noise`, postprocess.py:907): per-tile, fitted gradient/curvature surface removed but sky level (coefficient[0]) **never subtracted** (postprocess.py:1171-1173, audit A4), then denoise (lines 1254-1259), then card-36 deconv on bg-subtracted result → implemented order ≈ intended. Denoise must run **after** ghost/transient mask fill (1100-1158) and **before** deconv; telemetry records mode + σ (1446-1502). **[V]**
- **Mono vs RGB.** Postprocess requires RGB FITS (3,H,W) (line 990; mono rejected). Denoise is per-plane (`_wavelet_denoise_plane`, `_epf_denoise_plane`, `nlmeans_denoise`). CLI: `cli.py --denoise/--denoise-mode` (694-711, 1408). GUI finish (`integration/pipeline.py`): BE → neutralize → SCNR → denoise; `finish_denoiser="auto"` → N2V ONNX if installed else NL-means; `finish_denoise_luma=True` default (N2V chroma collapse measured: Ha rim red-excess 24 → −2 ADU, 83-98). `finish_guided.py`: luminance wavelet shrink (κ=2.5, outside protect mask) + chroma smoothing. **[V]**
- **Float robustness.** float32 + NaN masks; NaN-safe planes via finite-median fill before transform (postprocess.py:883-894). BM3D clips z to [0,1] — safe on pedestal, **would clip negative residuals if fed subtracted data**; document contract. **[V]**
- **Perf (4K CPU < few s).** Measured: wavelet W3 wall 8.4 s (suite, docs/18) vs 90 s gate; MAD drop 87.5%; ring recovery 0.927/0.933/0.946 @ 8/16/32 ADU. **[M]** BM3D docstring "4K mono ~ seconds", but RGB ×3 and search² cost → tens of seconds (estimate). **[V]/[C]**
- **Telemetry/fallback.** Denoise is lossy/non-invertible and changes downstream sigma-clipping stats — opt-in (`--denoise`, A13, 930-933). Failure contract: `StackError` raised (no silent fallback; doctrine 5). `_telemetry` JSONL (682) records mode; add σ_used/profile/per-channel ΔE.

## 3. Impact analysis (measured vs cited)

| Dimension | Wavelet W1–W3 | NLM (h≈σ) | BM3D |
|---|---|---|---|
| (a) Faint rings | 8/16/32 ADU recovery 0.927/0.933/0.946 [M]; harness 0.931 @ 8 ADU [M]; kill_scales=2 leaves W3+ intact | ≈wavelet when h≈σ [C] | **8-ADU recovery 0.866 < gate 0.90; integrated SNR 204→892 @ 32 ADU (~2×)** [M] |
| (b) Star PSF/flux | k-sigma spares cores (large scales); canary flux gate 0.8–1.2 passes [M] | slight PSF broadening [C] | canary gate passes [M]; hard-threshold stage can bias faint wings |
| (c) Background σ | MAD −87.5% (gate ≥20%) [M]; σ growth ≤10% passes | ~sqrt(patch averaging) [C] | strongest σ reduction [10][13] |
| (d) Hot pixels | no increase [C] | isolated hot pixel = unique patch, preserved [C] | grouping may replicate outliers → **gate: no increase must be verified** [M pending] |
| (e) Color ΔE | same κ/σ per channel keeps ratios; ΔE2000 ≤2 passes [M] | per-channel independent h may shift ratios [C] | per-channel independent p99.9 scale + σ ⇒ highest ΔE risk; gate required [M pending] |

Status: W-gates and BM3D harness numbers measured in-program (harness = synthetic 10-frame mean combine, σ=58; numbers from coordinator context, not re-run); BM3D PSNR margins [10][13], NLM edge preservation [9], NL-Bayes [11], σ-mismatch [14], VST optimality [7] cited.

## 4. Open problems — traditional branch
1. Bias–variance: all three are shrinkage estimators — ring recovery gate (BM3D 0.866) is a *bias* failure, not noise.
2. Edge artifacts/ringing: hard threshold + BM3D block artifacts; soft threshold + keep_gain guards today; cycle-spinning [5] not implemented.
3. σ dependence: BM3D hinges on σ; global MAD biased by structure (8.99 vs 20); recommend tile-MAD auto-σ + user override, gated on recovery.
4. Stacking-domain scaling: mean combine ⇒ uniform σ₁/√N; opt_wmean ⇒ spatially varying σ that single-σ methods misestimate; per-region σ maps (card 55 §2.2).
5. Weak-source thresholds: fixed κ=3 conservative for 8-ADU rings; FDR [4] or Siril-style f[j]/per-band factors adapt better; "protect faint" mode = kill W1 only, κ=2.5.
6. Auto-tuning: auto-σ (tile-MAD), auto-profile (residual kurtosis), auto-kill_scales (background SNR); keep deterministic (doctrine golden tests).

## 5. Recommendation matrix

| Algorithm | Faint preservation | SNR gain | Cost (4K CPU) | Risk | Default-worthiness |
|---|---|---|---|---|---|
| Wavelet W1–W3 | High (0.931 measured) | Medium (MAD −87.5%) | Low (8.4 s measured) | Low | **Default** |
| NLM | High (edge-preserving) | Medium | Medium | Low-mod (h) | Finish-chain companion |
| BM3D | **Low @ 8 ADU (0.866 measured)** | **High (~2× measured)** | High (tens of s, est.) | Moderate (σ, color, GPL) | **Opt-in, gated** |
| EPF bilateral | Medium | Medium | Low | Low (Siril-style display) | Not core denoise |
| NL-Bayes/DA3D | High | High | High | Moderate | Defer (card 36: OFF) |

**Suggested "traditional" default composition.** Wavelet W1–W3 (5 scales, per-scale MAD, soft, κ=3, kill_scales=2) on the linear master pre-background-extraction — unchanged. NLM stays the finish-chain smoother (already GUI fallback). BM3D exposed as `--denoise-mode bm3d` **opt-in** with: tile-MAD auto-σ, per-channel normalization guarded by ΔE2000 ≤2, and ring/star-flux gates (0.90 / 0.8–1.2) enforced before any default promotion. Rationale: only BM3D's faint-ring bias fails a hard gate, and its ~2× SNR is a display/measurement gain not required by the faint-source default.

**Verification notes.** [M] harness numbers from coordinator-provided injection-recovery context (not re-run) + repo docs/18 gates; [V] claims verified by reading cited repo files today (line numbers current); [C] canonical refs not re-fetched (A1 verified 2408.05697; Siril refs verified from local clone [12]).

## References
1. Starck & Murtagh 1994, A&A 288:342.
2. Starck, Murtagh 2002, PASP 114:1051.
3. Donoho & Johnstone 1994, Biometrika 81:425.
4. Abramovich, Benjamini, Donoho, Johnstone 2006, Ann. Statist. 34:716.
5. Coifman & Donoho 1995, *Wavelets and Statistics*, Springer.
6. Anscombe 1948, Biometrika 35:246.
7. Mäkitalo & Foi 2011, IEEE TIP 20(2):344.
8. Foi et al. 2008, IEEE TIP 17(10):1737.
9. Buades, Coll, Morel 2005, Multiscale Model. Simul. 4(2):490; CVPR 2005.
10. Dabov et al. 2007, IEEE TIP 16(12):1652.
11. Lebrun, Buades, Morel 2013, SIAM J. Imaging Sci. 6(3):1665.
12. Siril source (verified locally): `siril-master/src/algos/wavelet_denoise.{h,c}`, `anscombe.{h,c}`, `src/filters/{nlbayes,da3d}`.
13. BM3D vs deep baselines — arXiv:2408.05697 (verified in A1).
14. Mäkitalo & Foi 2013, EUSIPCO — noise-parameter mismatch.
