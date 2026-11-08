# Digest — N2V vs alternatives research card prep (local audit)

Date: 2026-11-08 · Agent A2 · Read-only local audit (no web, no training, no code changes).

## 1. Current N2V trainer — `src/astrostack/ai/n2v.py` (158 LOC, exact behavior)

- **Architecture** `_tiny_unet()` (n2v.py:21-58): 3-level U-Net, 16/32/64 ch, 2×(Conv3x3+ReLU) per block, MaxPool2d(2) down, ConvTranspose2d(2,stride=2) up with skip cats, 1×1 out → 3ch. Untrained-params tiny (~0.5M), CPU-trainable.
- **Entry** `train_n2v(stack_path, out_path=None, iterations=400, batch=8, crop=128, seed=0)` (n2v.py:61-149). Reads whole FITS into RAM (`fits.getdata`), float32, `moveaxis` if channels-first `(3,H,W)` → HWC, `nan_to_num`→0. **Mono/2D stacks unsupported** (broadcast crash at n2v.py:116).
- **Normalization**: FIXED global scale = `max(percentile(|data|,99.9),1e-6)` (n2v.py:87), stored in a sidecar JSON next to the ONNX (`<model>.json` w/ scale/iterations/source; n2v.py:137-140) — docstring at :70-72 says "robust per-crop scale", code is per-stack-fixed. Inference must divide by the same scale.
- **Blind-spot masking**: 2% random pixels per crop, each replaced by a random neighbour within ±2px (clipped); target = original patch (n2v.py:107-117). Loss = **MSE over masked pixels only** (`blind = (x!=y_true).any(dim=1,keepdim=True)`, n2v.py:122-124).
- **Optimizer**: Adam lr=1e-3, no schedule, no momentum/wd notes, 400 default iters, batch 8 (n2v.py:92). Seed on torch+numpy.
- **ONNX export** (n2v.py:141-147): dummy `(1,3,256,256)`, dynamic axes batch/h/w, input/output "input"/"output".
- **CLI usage**: only `python ai/n2v.py <stack> [iters]` (`__main__`, n2v.py:152-158). Not wired into `cli.py`/`cli_advanced.py` subcommands. Default out = `~/.astrostack/models/noise2astro_n2v.onnx` (MODEL_DIR/MODEL_NAME, n2v.py:17-18).
- **Gaps** (research-card fodder): no validation split, no early stopping/best-checkpoint, no augmentations, no noise-model awareness (no sigma map/CFA-aware sampling), single-stack training only, no metrics (only loss log), no batch-normalization/instance-norm, fixed global scale couples train/inference, no CPU/GPU parity test.

## 2. Denoise wiring & shipped models

- **`ai/onnx_denoise.py`**: `OnnxDenoiser` (ORT session; `use_gpu=True` requests CUDAEP+CPUEP, :107-110), `denoise_tiled(image, tile=512, overlap=32, scale=None, mode="rgb", chroma_sigma=0.6, chroma_subsample=4)` feather-blended tiles (:126-230); luma mode runs net on luminance, restores chroma via `wavelet_chroma_denoise` (a-trous B3 MAD soft-threshold, k1=2.5/k2=2.0, :22-82). `try_create_denoiser()` (:249-262): env `ASTROSTACK_DENOISE_MODEL` → `default_model_path()` (`~/.astrostack/models/noise2astro_n2v.onnx`) → None (silent).
- **`ai/model_manager.py`**: ModelRegistry defaults = NAFNet/SCUNet ONNX from HuggingFace URLs (:57-86); `src/astrostack/models/` is EMPTY (no registry.json, no shipped model) → manager defaults are inert; not wired into pipeline.
- **postprocess.py classical paths**: `nlmeans_denoise` (skimage NLM, robust Laplacian sigma fallback, :588-656), `epf_denoise` (bilateral, :659-679), `preview_background_only` soft-threshold + star-mask protect (:454-585), `process_background_and_noise` (BE first; `--denoise-mode wavelet|epf|nlmeans` — cli.py:694-711,1408-1409).
- **Pipeline order** (`integration/pipeline.py::_auto_finish` :1863-1946): 1) background-extraction (`process_background_and_noise(..., denoise=False)`), 2) denoiser: config `finish_denoiser="auto"` (default) → `try_create_denoiser()`; "auto" only trusts sidecar `source` == the current stack, else falls back to NL-means (:1899-1924); 3) `denoise_tiled(tile=512, overlap=32, scale=sidecar, mode="luma")` (:1936-1938); 4) guided pass + catalog WB (:1948-1981); 5) neutralize/SCNR. GUI `main_window.py:512` dialog requires the ONNX model to exist (raises if missing). `auto_optimize.py` step 3.5 `_calm_speckle` (pre-stretch, :398,703-704) is a separate classical pass.
- **Model actually present**: `~/.astrostack/models/noise2astro_n2v.onnx` (46 KB) + sidecar `{"scale":40.634,"iterations":10000,"source":"reports\\NGC7293_validation\\chain_all_v3\\stack.fits"}` (relative, backslashes → won't resolve). **No ONNX ships in repo**; only research artifacts under `reports/NGC7293_validation/` (chain_050/n2v_{50,825,cfa}.onnx, n2v_ab/n2v_5k.onnx).

## 3. Existing evaluation gates

- **`scripts/inject_recover_ring.py`**: synthetic BG+noise+annulus frames → stack → per-stage amp-recovery fraction + pixel/integrated SNR (raw→combine→denoise) + wavelet band-wise recovery matrix vs signal-free twin (w1..w5+resid). **Only `--denoise-mode off|wavelet`** — the natural host for a N2V/NLM/EPF arm (needs an option extension).
- **`tests/test_firststep_drizzle_denoise.py`**: W1 gate — wavelet denoise recovers injected ring ≥0.90 (amp 8/16/32 ADU) AND corner MAD drop ≥20% (:449-477); W2 pipeline RGB wiring ring recovery ≥0.80 (:479-514).
- **Canary star survival**: `reports/acceptance_825/canary_survival.py`, `reports/f50_validation_20261108/f50_canary.py` / `f50_canary_master.py` — top-25 aperture-flux ratio vs S1 anchor; gates 0.8–1.2 (f50 results in `canary_*_vs_s1.json`).
- **Pinned F50 metrics**: `f50_metrics.py` — ring_snr_approx (CY,CX=1880,1089; 55–85 vs 150–250 annuli), chromatic_blobs (|R−G|>250), stars_5sig, R/G B/G, bg MAD(G), fwhm_g, NaN/sat. `metrics_main_v22.json` anchors: ring 0.931, chroma 258, stars 14026, MAD 7.33.
- **`scripts/ring_snr.py`** + `RING_SNR_BASELINE.md`: band-pass σ̂ blob locator; gate ≥0.9 of Siril reference.
- **ΔE2000**: gate exists for color/stretch tests (`tests/test_render_stretch.py`, `reports/research_20261106/22_validation_standards.md`) — **no denoise-vs-ΔE metric yet** (new metric need).
- **Falsif inject** (`falsif_v2_inject.py`/`_metrics.py`, card 50 §2): 20 Moffat stars, gates placements ≤1.5px, flux ratio median [0.8,1.2], max ≤3, 0 phantoms; work dir absent (not run/cleaned).

## 4. Data availability

- `reports/acceptance_825/frames50/` — **EMPTY** (0 files; F50 frames and `master_v22.fits`-class masters cleaned; only PNGs + JSON metrics remain).
- `bench_siril/in/` — **50 × NGC 7293 `Light_NGC 7293_10.0s_LP_*.fit`** (3840×2160 uint16, GRBG, 10s, LP), **792 MB** — usable stand-in F50 set; can build a channels-first master (CLI stack) for a trainer. NOTE: same object as the deleted 825-frame set (different session, 2026-07-24).
- `ab_milkyway/` — 10 × mono float32 384×512 frames (`light_0000..0009.fit`, 792 KB each) + `A_debayer.fits` (3,384,512) floats — small synthetic bench.
- M45: `D:/Users/LENOVO/Downloads/M 45_sub-20261024T190531Z-1-002/M 45_sub/` — **221 frames, 3.5 GB** (Seestar S30) + singleton `Light_M 45_10.0s_IRCUT_20260812-052003.fit`. `test5/` repo dir and `test5_out.fits` absent.
- **Master stacks consumable by trainer: none in repo.** The deployed model's training stack (`chain_all_v3/stack.fits`) is deleted — only `preview_asinh.png` remains. **Consequence: pipeline "auto" denoiser can never match sidecar source → always falls back to NL-means for any real run** until a model is retrained on the user's stack.

## 5. Environment (read-only checks)

- `py -3.13`: torch 2.11.0+cu128, `torch.cuda.is_available()=True`, RTX 5060 Laptop 8 GB (cap 12.0); cupy 14.2.0 sees the GPU (CUDA_PATH warning only).
- onnxruntime 1.31.1 — **CPU-only build** (providers: Azure+CPU only; no CUDAExecutionProvider) → `OnnxDenoiser(use_gpu=True)` silently runs on CPU today.
- Disk D: 139 GB free. Training cost reference: 5k iters ≈162 s GPU (n2v_ab/train_5k.log), 10k ≈~320 s.

## 6. Baseline & harness needs

- **Current default**: `_auto_finish` order = BE → N2V-ONNX (luma) **iff** sidecar source matches stack, else NL-means → guided → neutralize/SCNR. Today that effectively means NL-means always (sidecar source is dead/relative).
- **Minimal A/B harness**:
  1. Reuse `scripts/inject_recover_ring.py` — add `--denoise-mode n2v|nlmeans|epf` (currently off/wavelet); keeps amp-recovery + SNR-per-stage + band matrix; reuse W1 gates (≥0.90 recovery, ≥20% MAD drop) as A/B acceptance.
  2. Reuse `f50_metrics.py` pinned set on a common opt_wmean master per arm (orig / n2v / nlmeans / epf / wavelet) — scoreboard: ring SNR preserved, chroma not inflated, stars_5sig sane, R/G B/G, MAD(G) reduction.
  3. Reuse `evaluation_ab.py` skeleton (fixed star positions: sigma_sky, flux_ret, peak_ret, killed, fwhm_med, snr_top) — it already compares N2V vs baseline and quantified the cross-field σ blow-up (6.16→9.35 on M45).
  4. **New metrics needed**: (a) ΔE2000 color preservation under denoise on a known-color synthetic field; (b) star flux/PSF conservation gates for NN denoisers (peak_ret/flux_ret have no hard gate yet); (c) train/val noise-holdout split + a sigma/OOD agreement check to gate foreign-stack models; (d) cost/timing per denoiser (GPU s).
  5. Training data path: stack `bench_siril/in` (50fr) → opt_wmean master for training; cross-field eval on M45 221-frame subset (a few frames or 5-frame test5-equivalent). F50 originals gone — do not depend on them.
