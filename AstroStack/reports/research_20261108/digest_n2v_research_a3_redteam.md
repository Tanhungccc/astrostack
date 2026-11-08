# Digest A3 — Red-team critique of Card 55 (master denoise: BM3D vs N2V rework)

Reviewer: Agent A3. Basis: card 55 draft + digests A1/A2, verified against `src/astrostack/ai/onnx_denoise.py`, `scripts/inject_recover_ring.py`, local audit.

## 1. Fatal/blocking findings

- **F1 — Gate execution data is deleted/undefined.** Canary star gates (canary_survival, f50_canary) run on F50 frames/masters, which A2 §4 confirms are GONE (`frames50/` empty). The card never says where canary flux and ΔE gates execute. As written, the gate table is not runnable. Must pin data per gate (NGC7293 bench master + M45 master).
- **F2 — ΔE2000 gate is not computable as stated.** Denoise arm runs on linear, pre-white-balance, pre-stretch data; ΔE2000 is defined in Lab on rendered RGB. "Median ≤2 on non-saturated" couples denoise with stretch/WB and is undefined without specifying the render path identical across arms. Either define end-to-end comparison or replace with a linear-domain residual gate.
- **F3 — BM3D's core assumption is unexamined.** Data is Poisson-limited (signal-dependent), read noise 0, gain 19.42 ADU/e-. BM3D collaborative filtering assumes near-Gaussian stationary noise; scalar σ derived from gain/bias is wrong on linear counts. No Anscombe/VST or sigma-map plan exists in §2.2. The "reference non-learning" citation (2408.05697) is an abstract-level benchmark citation, not a measurement on this data — violates measure-first doctrine.
- **F4 — Star-suppression confound absent.** Seestar per-frame star suppression (~13% intact) is referenced in the brief but appears NOWHERE in the card or digests. Injected synthetic stars are unsuppressed; real-star canary anchors carry suppression. The two flux standards will disagree; no source citation or handling policy.
- **F5 — The known failure mode has no gate.** A2 §6.3 measured cross-field background σ blow-up (6.16→9.35) on M45 — the exact N2V failure this card exists to fix. The only "bias" gate (train/valid loss ≤1.2×) is within-field memorization, not generalization. Cross-field σ must be a hard gate.
- **F6 — PAU transfer is overstated.** arXiv:2611.05447 is ~1 week old, a survey-pipeline preprint, verified only at abstract level (A1). The "two flux-aware losses" are not specified; card §2.3's "total-flux penalty on blind-spot masks" is mathematically sketchy (2% random masks are a noisy flux proxy and barely constrain faint extended structure). `flux_weight=0.3` is a placeholder carrying a false numeric default.
- **F7 — Scope mixing.** The card funds (A) and (B) implementation in parallel (file map includes n2v.py rework + ORT GPU EP), yet its own §1 makes (B) conditional on (A) insufficiency. The decision itself can be settled cheaper (see A1); implementation cards should follow.

## 2. Required card amendments

1. Insert Phase 0 (measure-first, no rebuild) before §2:
   > **Phase 0 — discriminator.** Extend `inject_recover_ring.py --denoise-mode` with `n2v|nlmeans|epf|bm3d`; run the EXISTING `~/.astrostack/models/noise2astro_n2v.onnx` and a pybm3d probe on the same harness. Report per-arm: ring-SNR, corner MAD, canary flux, cross-field bg σ. Decision rule: if BM3D ≥ wavelet gates AND faint-flux loss ≤5% → fund (A); else fund (B).
2. Gate table: split rows per arm and add:
   - `Hot pixels | count(|out−in|>5σ_bg) | 0 increase vs input`
   - `Background σ growth | MAD(G) post vs pre | ≤1.05×; M45 cross-field: no blow-up vs no-denoise`
   - `Faint flux (real) | injection amp≤4 ADU rings on holdout field | underestimation ≤5%`
   - `Noise reduction | corner MAD | drop ≥20% (W1 bar) per arm`
3. Replace ΔE row: "ΔE2000 median ≤2 on rendered output (identical stretch/WB across arms) vs no-denoise render; else per-channel linear MAE residual gate."
4. Add Evaluation-data subsection: canary/ΔE/σ gates run on (a) NGC7293 bench master, (b) M45 221-frame master; M45 is a GATE, not a diagnostic. Add note: "Seestar ~13% per-frame star suppression (source: <cite>) shifts real-star canary anchors; inject-recovery stars are unsuppressed — state per gate which standard applies and how offset cancels."
5. Params: change `flux_weight | 0.3` → `flux_weight | TBD — grid {0, 0.1, 0.3, 0.5} | measured Phase 0/1, not taken from abstract`.
6. §2.3 loss bullet: "Define L_flux = ||Σ_mask y − Σ_mask x|| / Σ_mask x on faint-source crops; PAU's second flux term is NOT transferred until paper full-text read (abstract only today)."

## 3. Nice-to-have

- `train_n2v(stack_paths: Sequence[Path], ...)` (multi-stack pretrain → finetune is in §2.3 but the signature takes one path); sidecar `source` semantics = corpus config hash.
- `bm3d_denoise(image, sigma, rgb=True, profile_cielab=True, block=8, search=16)` — rename tile/step; add per-plane σ or VST path.
- Named telemetry events in file map: `denoise_mode_selected`, `denoise_ort_ep_fallback`.
- `iterations=400` default is stale vs the 10k (§9) plan; align.
- ORT GPU EP: move out of this card to post-decision implementation (only if (B) wins); policy = loud telemetry + explicit `--denoise-exec gpu|cpu`, NOT unconditional raise — hard raise breaks previously-working CPU deploys (F7).
- Q3 (license/API probe) is Phase-0 work, not an open question.

## 4. Verdict

**needs-rework.** Skeleton and zero-regression default are right; blockade is F1/F2 (gates not executable as written), F3/F4 (BM3D and canary foundations rest on unmeasured assumptions), F5 (known failure ungated), F6 (PAU placeholder constants). Add Phase 0 and re-spec gates per §2; then it is ready for user review.
