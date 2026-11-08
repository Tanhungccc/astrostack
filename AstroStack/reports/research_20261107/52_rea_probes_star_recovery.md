# 52 — REA Probes: Star Recovery / AI-Denoise Suppression across other software

Agent A3 (REA PROBES), Star Recovery conference, 2026-11-07.
Method: REA CLI v6.8.0 `inspect-pe-imports` on ZWO binaries; ASCII keyword scans (`grep -aoiE`) on binaries; grep of source clones in `reports/research_20261106/_src/`, `siril-master/` (repo root), DSS clone. Read-only.

---

## 1. ZWO desktop suite (D:\ASIStudio) — the vendor's own stackers

### PE imports (REA `inspect-pe-imports`, format json)

- **ASIDeepStack.exe** (18,712,672 B, sha256 3a0cd24c…2907e): `Qt5Core/Gui/Widgets/Network.dll`, `opencv_core455.dll`, `opencv_imgproc455.dll`, `ASIStack.dll`, `ASIStarAlign.dll` (via), `ASIFits.dll`, `ASICamera2.dll`, `JKQTPlotterSharedLib.dll`, MSVC runtime, KERNEL32/SHELL32/USER32/OLEAUT32/ole32/dbghelp.
- **ASILive.exe**: same set + `QSsh.dll` (remote control), same OpenCV 455 core+imgproc.
- Notably **ABSENT** from both: `cuda*`, `cudart`, `onnxruntime`, `torch*`, `nvinfer`/TensorRT, `opencv_dnn*`, any NN/NPU runtime.

### Keyword scans (denoise/ai model tech)

`grep -aoiE "denois[a-z]*|denoice|onnx|libtorch|cuda[a-z]*|neural|deep_?learning|artificial_?intelligence|\.onnx|\.pth|inference|tensor"`:

- ASIDeepStack.exe: **0 hits** for the whole class. Only `ModelIndex`/`Model` (30/15, Qt item-model noise).
- ASILive.exe: **0 hits**, same.
- ASIStudio.exe / ASICap.exe: only `Model`/`ModelIndex`.
- ASIStack.dll, ASIStarAlign.dll, ASIStarCheck.dll: only `StarAlign`, `StarCheck`, `StarsList`, `StarListInfo`, `StarAlignPrivate`, `StarCheckPrivate`.

### Keyword scans (star / recover / restore / suppress / rescue)

- ASIDeepStack.exe real strings: `StarTriangle`, `StarSize`, `StarHFDScatterColor`, `StarDist`, `StarsList`, `starList` — star **detection/alignment metrics** (HFD = half-flux-diameter, triangle-pattern matching). Zero `starless`/`starremov`/`starnet`.
- ASILive.exe: `StarHfdPoints`, `starHfdFittingPoints`, `StarsMark`, `StarsList` — autofocus/alignment.
- ASICap.exe: the two `Recover` hits are UI strings `"Recover the default ROI list"`, `"Recover the default limit list"` (ROI/limit lists, not stars).

### Interpretation

ZWO's own **desktop** stacker is a pure classic-CV pipeline: OpenCV core+imgproc only, no NN runtime of any kind, and zero denoise code at all. The vendor's answer to AI-denoise star suppression is structural: **the desktop pipeline never applies AI denoise, so nothing needs recovering**. If you take Seestar sub-frames/stacks into ASIDeepStack you are by construction outside the firmware suppressor. ZWO ships NO star-recovery feature anywhere in the desktop suite.

---

## 2. Seestar firmware protocol (clone `reports/research_20261106/_src/seestar_alp/`) — ROOT-CAUSE probe

### The on-device AI denoiser (root cause identified, verbatim)

- `emulator/run.sh:216-222` (comment in the official ALP emulator launcher):

  > "# zwoair_imager loads on-device AI models (e.g. **dnoise_1.rknn** for the **raw-denoise pass on every Stack exposure**) from /etc/zwo/ai_model. Without this mounted, 'Open file model failed' is followed by a null-pointer SIGSEGV in at least firmware 3.3.1 (confirmed: 3.3.0/3.2.0/2.6.4 appear to tolerate the missing file, 3.3.1 doesn't)"

- `emulator/firmware/test_provision.py:472`: `"sysfiles/oem/zwo/ai_model/denoise.rknn": "model"` and `:489`: `assert (deb_out / "oem" / "zwo" / "ai_model" / "denoise.rknn").exists()` — firmware image carries `denoise.rknn` (RKNN = Rockchip NPU model).
- ⇒ The Seestar imager daemon (`zwoair_imager`) runs an NPU denoiser **on every stacked exposure**. In fw 3.3.1 the pass is effectively unconditional (crash without model). This is the mechanism that suppresses small stars at the source.

### Settings surface (JSON protocol)

- Methods: `get_setting` / `set_setting` (flat params) and `get_stack_setting` / `set_stack_setting` (stack params). `front/app.py:1201-1202`, `4351` (`{"method": "set_setting", "params": FormattedNewSettings}`), `AGENTS.md:30` "Support save variants: `set_setting` (`stack` payload), `set_stack_setting`, and `set_stack_settings`".
- The ONLY denoise switch exposed: **`wide_denoise`** — wide-angle camera only.
  - `front/app.py:4575`: `"wide_denoise": "Wide Camera Denoise"`
  - `front/app.py:4619`: `"wide_denoise": "Enable noise reduction for wide angle camera images."`
  - `front/app.py:4268`: `("wide_denoise", str2bool)` in the has_wide_camera(model) setter path.
  - `tests/test_front_app_state.py:1660-1661`: `test_get_device_settings_wide_denoise_sourced_from_stack_settings` — "wide_denoise is returned by get_stack_setting, not get_setting" ⇒ protocol write form:
    `{"method":"set_stack_setting","params":{"wide_denoise": false}}` (bool; ALP front-end coerces "true"/"false" strings).
  - Firmware seed DB `emulator/seed/ASIAIR_imager.xml:9`: `<wide_denoise type="8" date="20260825_000000">false</wide_denoise>` (default false in seed).
- **No `ai_denoice` / main-camera AI-denoise disable key exists anywhere in the ALP protocol surface** (grep `denoice` across the whole clone: 0 hits; `denoise` hits are only the items above). The imager's stack setting DB (`ASIAIR_imager.xml`) exposes `save_discrete_ok_frame`, `dbe`, `wide_denoise`, `light_duration_min`, `exp_ms` — no main-camera denoiser toggle.
- Other processing-adjacent stack settings seen: `stack_dither_*`, `exp_ms_stack_l`, `save_discrete_frame`/`save_discrete_ok_frame` ("Save Sub Frames"/"Save Failed Sub Frames"), `frame_calib`, `auto_lenhance`, `af_before_stack`.

### Does firmware stacking keep stars?

The stack output is post-denoiser ("raw-denoise pass on **every Stack exposure**"). There is no documented no-AI live-stack mode for the main camera in the ALP surface. Practical escape hatches evidenced here: (a) `save_discrete_ok_frame`/`save_discrete_frame` sub-frame saving (subs are the least-processed product), (b) stacking the subs yourself in AstroStack (out of the firmware stacker), (c) `wide_denoise=false` for the wide camera. Raw subs path ⇒ suppression avoided, matching what ZWO's own desktop stacker assumes.

---

## 3. OriginStack (clone `reports/research_20261106/_src/originstack/`)

- `src/auto_settings.py:302-303`: "# Stars are the target — never soften them. (Star removal is opt-in globally now via --remove-stars, so nothing to disable here.)"
- `src/star_removal.py:1-13` docstring: "Star removal: inpaint detected stars with local background. Produces a 'starless' sidecar image for downstream nebula/background work (aggressive stretch, external DBE-style extraction, **blended star recombination**) without a full ML star-extraction model (StarNet/StarXTerminator-style … out of scope for this project's no-heavy-ML policy)." Per-star footprint radius "scales with the star's measured peak brightness"; safety caps `_MAX_MASK_AREA_FRAC = 0.6`, `_MAX_STARS = 4000`.
- `src/cli.py:2001` `--no-proper-coadd` help: Zackay & Ofek 2017 proper coaddition — "the same frames are recombined weighting each spatial frequency by each frame's own measured PSF… **stars 1.3-2.7% narrower**" — star sharpness preserved in the stack itself.
- **Star REPAIR (recovery analog)** — `src/star_repair.py:1-17`: "Saturated star core repair… fits a Moffat profile to each star's *unsaturated* wing **per channel**, and refills the clipped core with the model… the rebuilt core keeps the star's real colour (the wing colour)… Moffat I(r) = bg + A / (1 + (r/alpha)^2)^beta … Only pixels inside the saturated core are altered."
- `src/star_n2n.py:1-9` (EXPERIMENTAL, no shipped model): learned star removal by Noisier2Noise — stars treated as an additive layer, U-Net trained per-session on donor-injected stars, `E[x|z] = z - (1+alpha)/alpha * (z - E[y|z])` (Moran et al. 2020).
- Presets: galaxy preset enables `star_reduce` (factor 0.5-0.6), starfield/lunar explicitly `star_reduce: False`.

**Model: avoid suppression in-stack (proper coadd) → opt-in removal as a *sidecar* → recombine → targeted repair of saturated cores (Moffat refill). No recovery of AI-suppressed stars anywhere.**

## 4. Siril (binary `C:\Program Files\Siril\bin\siril.exe` + clone `D:\tapcode\AstroStack\siril-master`)

Binary keyword scan:

```
101 starnet / 73 StarNet / 4 STARNET / 3 Starnet   ← bundled StarNet++ python-script integration
20 synthstar
17 starless
2 recombine
```

- `ChangeLog:51`: "Removed original Starnet C interface (now covered by the new python script)"; `ChangeLog:230`: "Use descreening instead of subtraction to generate starnet starmask, for better integration with **recomposition** tool".
- `src/filters/synthstar.c:42-56`: two ops — `star.synthstar` ("Synthetic stars") and `star.unclip` ("Unclip stars"); `reprofile_saturated_stars()` logged as "Star synthesis (**desaturating clipped star profiles**)" (synthstar.c:666-670).
- `src/core/command_def.h:231` STR_SYNTHSTAR (verbatim philosophy): "synthstar will fix [imperfect stars]… The output of synthstar is a fully corrected **synthetic star mask** comprising perfectly round star PSFs (Moffat or Gaussian profiles depending on star saturation) computed to match the intensity, FWHM, hue and saturation measured for each star detected in the input image. This can then be **recombined with the starless image** to produce an image with perfect stars."
- `command_def.h:232` STR_SYNTHSTARUNCLIP: "Re-profiles clipped stars of the loaded image to desaturate them…"

**Philosophy: never "recover" suppressed stars — keep the star layer, process starless, recombine synthetic/measured stars. Clipped cores are repaired by re-profiling, not by undoing suppression.**

## 5. DeepSkyStacker (clone `reports/research_20261106/_src/dss/`)

- `grep -rniE "denois|neural|onnx|\.rknn|libtorch"` across all `.cpp/.h`: **0 hits** — no denoise/AI of any kind.
- All `restore`/`recovery` hits are Qt window-geometry noise (`restoreGeometry`, `restoreOverrideCursor`, "Restore Default settings").
- `DeepSkyStackerKernel/avx_1.cpp:114-116`: entropy appears only as the `MBP_ENTROPYAVERAGE` **combine weighting method** (per-pixel entropy weighting during stacking) — it preserves stars through the combine, recovers nothing.
- `DeepSkyStacker/editstars.cpp` = registration star-list editing.

**Confirmed: DSS is a pure stacker. Stars must survive in the frames; there is no recovery and no suppression to recover from.**

---

# STRATEGIC INSIGHTS (for the Star Recovery conference)

1. **Root-cause fix is real but narrow**: the only protocol-visible AI-denoise switch in the Seestar firmware is **`wide_denoise`** — exact JSON: `{"method":"set_stack_setting","params":{"wide_denoise":false}}` (read back via `get_stack_setting`; UI label "Wide Camera Denoise", `front/app.py:4575,4619`). It covers the **wide camera only**.
2. **No main-camera AI-denoise disable exists in the documented protocol.** The S50 main-camera suppressor is the firmware's own NPU model (`dnoise_1.rknn` / `denoise.rknn`, `/etc/zwo/ai_model`), run as a "raw-denoise pass on every Stack exposure" (`seestar_alp emulator/run.sh:216-222`). In fw 3.3.1 it cannot even be skipped safely (SIGSEGV without the model). ⇒ Recovery cannot be fully replaced by a setting for main-camera frames.
3. **Practical no-suppression path = sub-frames**: `{"method":"set_stack_setting","params":{"save_discrete_ok_frame":true}}` (+ `save_discrete_frame:true` to keep failed subs), then stack the raw subs in AstroStack — exactly the input ZWO's own ASIDeepStack assumes (it has no AI at all).
4. **Nobody recovers AI-suppressed stars.** ZWO (no AI in desktop suite), DSS (no AI), OriginStack ("Stars are the target — never soften them"; removal is opt-in), Siril (starless + recombine synthetic stars) all *avoid* suppression upstream instead of reversing it. Recovery of already-suppressed stars would be novel — plausible only as a measured PSF re-injection (Siril synthstar-style: Moffat/Airy matched to measured intensity/FWHM/hue) rather than a de-blurring inverse problem.
5. **Two proven repair techniques to steal** (for saturated/bright stars whose cores clip): OriginStack `star_repair.py` and Siril `reprofile_saturated_stars` both fit a Moffat to the unsaturated wing per RGB channel and refill the core — colour-preserving, kernel-local, cheap. Direct fit for AstroStack postprocess; formula and per-channel fit contract already documented in both sources.
6. **Coaddition as star preservation**: OriginStack's Zackay & Ofek 2017 proper coaddition claims "stars 1.3-2.7% narrower" vs plain stacking (measured) — preserving star sharpness is achievable in the stack, which reduces how much "recovery" is ever needed. AstroStack already has a proper-coadd card (39_research_card_proper_coadd.md).
7. **Star-layer recombination pattern** (Siril STR_SYNTHSTAR, OriginStack star_removal): produce starless + star mask as sidecars, stretch/process starless aggressively, recombine — keeps every real star pixel untouched. AstroStack can adopt this as the non-destructive alternative to any destructive denoise on the stack.
8. Evidence hygiene: binary claims (0 denoise strings, Qt/OpenCV-only imports) are REA/ASCII-scan backed; missing strings in a 6-18 MB exe is strong but not absolute proof — but the import-table absence of any NN runtime (onnxruntime/libtorch/cuda/opencv_dnn) independently corroborates "no AI in ZWO desktop suite".
