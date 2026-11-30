# Research Card 166 — Alcyone v10: Physics-Informed / Noise-Conditioned & Flux-Preserving AI Denoiser

- Date: 2026-11-30 · Status: draft (approved roadmap step 2, pre-implementation R&D card)
- Target phase: AP-25 → AP-22 (isolated lab R&D first; zero edits to `src/astrostack/` until 100% gate pass)
- Primary digests & prior evidence:
  - `reports/research_20261109/PLAN_ALCYONE_FIRST.md` (§3, §14.16, §14.25, §14.30 — Alcyone v4–v9 failures & Local Bayes discovery)
  - `src/astrostack/ai/alcyone.py`, `scripts/verify_alcyone.py`, `scripts/verify_local_bayes.py`
  - `AGENTS.md` (Doctrines #1, #2, #5, #9, #10)

---

## 1. Goal

Build a generalizable, linear-domain AI denoiser (**Alcyone v10**) that replaces classical `NL-means` in the default `run_auto_finish` post-stack chain without per-stack retraining (unlike `N2V ONNX`), achieving deep smooth sky and low chroma confetti across 10–50 frame Seestar/OSC stacks while strictly preserving faint nebulosity/dark dust (`D9`, $1.5\sigma\text{–}5\sigma$), stellar PSF width (`ΔFWHM ≈ 0%`), and natural sky grain without dark-ring moats around bright stars.

---

## 2. Root-Cause Diagnosis of Prior Branches (`v8/v9` & `local_bayes`)

1. **Why `Alcyone v8/v9` failed `D9` (`faint_ratio = 0.820`, Eagle `0.670`):**
   - Adding real-noise patches in `v9` fixed sky cleaning power (`M42 noise 0.802 → 0.200`), proving noise mismatch was real (§14.16).
   - However, unpaired/half-stack N2N training forced the network to separate spatially correlated stack noise ($\rho_1 \approx 0.86\text{–}0.94$, kurtosis $9\times 10^3\text{–}3.5\times 10^4$) from real diffuse faint dust using only a single corrupted observation (`§14.30`: *"cần cặp dữ liệu thật để học selectivity"*).
2. **Why `local_bayes` (`gain=2.0`) caused 6-px RGB confetti around stars:**
   - Independent per-channel thresholding left un-denoised/mismatched channel residuals around mask feather boundaries.

---

## 3. Core Architecture & 4 Mandatory Technical Constraints

### Constraint 1 — Strict Disjoint Paired Dataset ($A \cap B = \emptyset$)
- Instead of N2N half-stack pairs with mismatched PSF or synthetic-only noise, construct **paired real training examples** from deep multi-hour sessions (e.g. Seestar LP & BB sessions $\ge 150\text{–}300$ frames):
  - Partition aligned frames of object $O$ cleanly into **disjoint subsets $A$ (input, $N_A \in \{5, 10, 20, 40\}$ frames) and $B$ (clean target master, $N_B \ge 120$ frames)** such that **$A \cap B = \emptyset$**.
  - Both $A$ and $B$ go through the **exact identical calibration + linear stack + `BE(tiled)` + pedestal neutralization** path (preserving negative Gaussian tails `clip_negative=False` and chromatic flat `PREFLAT`).
  - Because $A \cap B = \emptyset$, pixel noise $\epsilon_A$ and $\epsilon_B$ are statistically independent ($\text{Cov}(\epsilon_A, \epsilon_B) = 0$) while underlying faint dust, HII filaments, and true PSF match identically.
  - Supplement 20–30% batches with paired **synthetic faint wisps ($1.2\sigma\text{–}4\sigma$)** injected onto real-noise sky backgrounds (`label_clean` exact ground truth for extreme faint SNR).

### Constraint 2 — Soft Feathered `star_protect_mask` + Anti-Moat Guard (3–7 px annulus)
- **No hard cutoff ($\Delta = 0$ binary step)** at star boundaries (hard boundaries leave bright/noisy star skirts or abrupt grain transitions).
- Compute soft continuous blend weight $\alpha(y, x) \in [0, 1]$ from detected stars (`make_star_mask` + core/wing distance transform, Gaussian feather width $\sigma_f \approx 2.0\text{–}2.5$ px):
  - Core ($r \le R_{\text{core}}$): $\alpha \to 1.0$ (identity pass-through of star core; preserves peak ADU, saturation linearity, and FWHM).
  - Outer wing / nebula transition ($r \in [R_{\text{core}}, R_{\text{core}} + 7\text{ px}]$): smooth cosine/Gaussian taper $\alpha \to 0.0$.
  - Final prediction: $\hat{y} = (1 - \alpha) \cdot y_{\text{net}} + \alpha \cdot x$, where $y_{\text{net}}$ ALSO receives $\alpha$ as an input conditioning channel so the network sees the exact feather profile during end-to-end training.
- **Explicit Moat Loss + Gate (3–7 px annulus)**: Measure signed mean sky-subtracted flux residual inside annulus $3 \le r \le 7\text{ px}$ around stars brighter than $> 20\sigma$ (especially stars embedded in reflection nebulae like HD 200775 in NGC 7023). Any negative dip (dark moat) triggers explicit asymmetric penalty in training and FAILS the gate.

### Constraint 3 — Balanced `noise_ratio` ($\sim 0.25\text{–}0.35$) & Inference `strength` Control
- Avoid over-smoothing to `noise_ratio <= 0.20` where background texture collapses into lifeless "plastic" zero-grain surfaces. Target natural film/CCD residual grain at **`noise_ratio ∈ [0.22, 0.35]`** (strict gate ceiling `<= 0.38`, floor `>= 0.15` to reject plastic obliteration).
- Conditioning + user/policy **`strength ∈ [0.0, 1.0]`** support at inference (blended deterministically in linear space calibrated against $\sigma_{\text{ratio}}$, defaulting to calibrated sweet spot `strength = 0.85`).
- Enforce an **Anti-Plastic PSD Slope Loss**: match normalized high-frequency background power spectral ratio (`f ∈ [0.25, 0.50]` cycles/px) to a natural low-amplitude floor rather than allowing high-frequency spectral collapse to zero.

### Constraint 4 — Object-Level Holdout + Mandatory 5-Crop `AutoGHS3` Visual Inspection
- **Dataset Split Discipline**: Split strictly **by celestial object (`object_id`)**, NEVER by random crops or overlapping regions from the same target:
  - *Train set*: e.g. M 42, M 45, Eagle, Milky Way, subset of NGC 7293 LP patches.
  - *Blind Object-Level Holdout set* (never seen in train/val): minimum 1 **dark reflection/dust broadband object** (e.g. **NGC 7023 Iris**) + 1 **broadband spiral galaxy** (**M 33**) + 1 **narrowband dual-band LP nebula** (**NGC 7293** or equivalent unseen LP field).
- **Mandatory Visual Review Package**: Every candidate checkpoint must automatically export a **5-crop `AutoGHS3` contact sheet** (same display stretch pipeline used by `astrostack.export` / preview) covering:
  1. Faint dark dust border (outside bright core, e.g. NGC 7023 dusty halo)
  2. Bright star embedded in nebulosity (HD 200775 moat check 3–7 px)
  3. Empty background sky tile (grain/plastic & chroma confetti check)
  4. Fine nebula filament / HII knot (resolution/edge check)
  5. Corner star field (PSF elongation / seam artifact check)

---

## 4. Data Flow & Conditioning Tensors

- **Input layout**: Channels-first PyTorch / ONNX `(B, 6, H, W)` `float32`:
  - Channels `0..2`: normalized RGB `(x_rgb - med_rgb) / sigma_rgb` (per-channel sky median subtracted & scaled by high-pass MAD $\sigma_c$, computed outside the network in pure NumPy/CuPy).
  - Channel `3`: normalized log noise scale `log1p(sigma_luma) / 5.0` (constant or spatial tile map encoding actual SNR level).
  - Channel `4`: normalized local noise ratio `sigma_local / sigma_global` (tracks spatially varying stack coverage edges).
  - Channel `5`: soft feathered `star_protect_mask` $\alpha \in [0, 1]$.
- **Luminance-Chroma Coupling**:
  - Network head predicts noise residual $\Delta_{YUV}$ converted back cleanly to residual $\Delta_{RGB}$ (or direct $\Delta_{RGB}$ regularized by Opponent-Chroma Gradient Loss $\nabla(R-G), \nabla(B-G)$ on sky pixels) with bounded residual range `residual_scale * tanh(·)` (`residual_scale = 4.0`).

---

## 5. File Map (Isolated Lab First — Rule #1 & AP-25)

**Phase 1 (R&D Lab — `alcyone_lab_v10/` outside `src/astrostack/`, 0 edits to production):**
- `alcyone_lab_v10/build_disjoint_pairs.py` — creates $A \cap B = \emptyset$ linear pairs + metadata manifest.
- `alcyone_lab_v10/model_v10.py` — 6-ch Noise-Conditioned Residual UNet / NAF-Lite (`~1.5–2.5M` params, ONNX opset 17 compatible).
- `alcyone_lab_v10/losses_v10.py` — Charbonnier + asymmetric `D9` faint-band loss ($1.5\sigma\text{–}5\sigma$) + anti-moat (3–7 px) + opponent-chroma sky loss + anti-plastic PSD term.
- `alcyone_lab_v10/train_v10.py` — AMP mixed-precision trainer tuned for RTX 5060 8 GB VRAM (`256×256` crops, batch 8–12).
- `alcyone_lab_v10/eval_v10_gate.py` — quantitative gate suite + 5-crop `AutoGHS3` visual sheet exporter.

**Phase 2 (Production integration — ONLY after Phase 1 passes 100% gates + user visual sign-off):**
- Export ONNX + sidecar JSON (`normalisation: "noise_conditioned_v10"`, version, default `strength=0.85`).
- Wire into `src/astrostack/ai/onnx_denoise.py` & `integration/services.py` as clean opt-in/auto option with `FINCHAIN` stamp & named CPU/NL-means fallback (`S25`).

---

## 6. Acceptance Gate Matrix (Mandatory Pass Before Integration)

All metrics evaluated on **object-level unseen holdouts** at **pinned input star positions** (lesson S35) + `AutoGHS3` 5-crop visual inspection:

| Gate ID | Metric | Pass Criterion | Notes / Failure Mode Guarded |
|---|---|---|---|
| **P1–P4, P7** | ONNX parity / Tiled `512/32` seam / NaN / Sat `≥60k` | `max\|Δ\| < 1e-4`, `0` NaN/seam, monotone | From `scripts/verify_alcyone.py` |
| **G-NOISE** | High-pass sky MAD ratio (`noise_ratio`) | **`0.22 <= ratio <= 0.35`** (hard ceiling `0.38`) | Balances smoothness vs anti-plastic grain |
| **G-PLASTIC** | High-freq sky PSD slope retention | **PSD(f>0.3) ≥ 15% of natural clean target** | Prevents waxy/plastic 0-grain smear |
| **G-CHROMA** | Sky opponent chroma outliers (`> 4σ_bg`) | **≥ 75% reduction** vs noisy input | Prevents RGB confetti islands |
| **D9-FAINT** | Faint nebula/dust ratio (`1.5σ–5σ` above sky) | **`0.98 .. 1.05`** + holdout dust MS-SSIM `>= 0.95` | Prevents erasing dark dust (`v9` failure) |
| **P8@4σ** | Paired synthetic injection recovery (`peak=4σ`) | **`1.00 ± 0.15`** | Faint signal fidelity |
| **G-STAR** | Pinned aperture flux ratio (`flux_at`) | **`0.99 .. 1.01`** | Prevents star dimming |
| **G-FWHM** | Pinned `9×9` FWHM ratio (`fwhm_at`) | **`0.98 .. 1.02`**, `hot_residue = 0` | Prevents PSF bloat |
| **G-MOAT** | Bright-star 3–7 px annulus mean residual | **`>= -0.25σ_sky`** (no dark ring around stars >20σ) | Prevents dark moat around HD 200775 |
| **G-PERF** | ONNX-CUDA wall on 4K (`3840×2160×3`) RTX 5060 | **`<= 4.0 s`** | Keeps E2E `auto_finish` fast |
| **V-5CROP** | 5-crop `AutoGHS3` visual sheet (Unseen Holdouts) | Human visual approval (dust/moat/sky/filament/corner) | Final aesthetic truth |

---

## 7. Perf & VRAM Budget (RTX 5060 8 GB)

- Training (`256×256` crops, 6-ch FP16 AMP, batch size 8): peak VRAM `<= 4.5 GB`.
- Inference (`512×512` tiles, `32` px Hann overlap): peak VRAM `<= 1.2 GB`, wall target `<= 4.0 s` for 4K RGB.

---

## 8. Fallback Policy (Doctrine #5)

- Never fail a stacked master cleanly on missing ONNX/CUDA EP: loud named fallback `Alcyone-v10-GPU → Alcyone-v10-CPU → NL-means`, stamped explicitly in `FINCHAIN` header.
- Model sidecar must pin input normalization contract & checkpoint hash; mismatch raises loudly or falls back with named warning when `auto`.

---

## 9. Next Actions (After User Signs Off GUI `AP-14`)

1. Audit & inventory raw multi-hour sessions on disk suitable for disjoint $A \cap B = \emptyset$ splits (`M 33`, `NGC 7293`, `NGC 7023`, `M 42`, `M 45`).
2. Implement `alcyone_lab_v10/` isolated from `src/astrostack/`.
3. Build disjoint pair cache + synthetic faint injection set, verify $A \cap B = \emptyset$ invariant by manifest checksum test, then run baseline training + 11-gate evaluation + 5-crop visual inspection.
