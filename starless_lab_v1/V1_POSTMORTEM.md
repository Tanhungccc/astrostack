# AP-36b v1 Post-Mortem & v2 Pre-Conditions

**Status:** **REJECTED for merge** at Checkpoint 3 (2026-12-02). `src/astrostack/` remains frozen cleanly at Pha 1 commit `a7bebfc` (plus dormant opt-in `recompose_sparkling_stars` helper).

## Quantitative Gate Result (`gate_report_v1.json`)
- **PASS (9/11):** `G1 energy_err=0.0`, `G2 psnr=43.65 dB`, `G2b non_star_psnr=54.00 dB`, `G3 ssim=0.9910`, `G5 sky_mae=9.19e-4`, `G6 hard_neg_retention=0.9970`, `G7 chroma_scar=0.0132`, `G9 throughput_4k=3.485s` (`2.660s` @ `tile=640`), `G10 seam_512=0.0568 ADU`.
- **FAIL (2/11):** `G4 star_suppression=0.8223 < 0.985` (`cores > 0.08`: `0.8824`), `G8 onnx_cuda_parity=1.0824e-4 > 1e-4`.

## 5 Root Defects Observed on Real Holdout Images (`M45`, `M42`, `NGC7293`)
1. **Unremoved saturated Pleiades cores + large r=25..45 px haloes (`M45`):** Top 6–7 brightest stars remain intact in `Starless` because real `p99.65`-anchored `asinh` scaling placed saturated M 45 wings outside the synthetic `pleiades` training distribution, and `G4` never cleared `0.985`.
2. **Thin keyhole ringing outlines (`r = 3..5 px`) around erased medium/bright stars (`M45`, `M42`, `NGC7293`):** Model shaved peak cores while under-weighting outer PSF skirts (`r = 3..7 px`) where radial gradient is steepest; `star_mask` + loss weights need dilated shoulder coverage + higher star-deletion weight vs. `zero_neg`.
3. **Trapezium HDR core blown white flat patch (`M42`):** Dense bright 4-star Trapezium cluster sitting atop extreme H-α (`y_asinh > 0.85`) caused the model to hallucinate a flat grey-white cap inside `Starless`, destroying Huygens filament contrast after `Final Recompose`.
4. **Starless `AutoGHS` highlight-anchor blowup (`NGC7293` regression 94 → ~68/100):** Deleting stars drops the global `hi / dr_hi` percentile ceiling, causing `auto_ghs_stretch` on `Starless` alone to over-stretch dim emission into clipped neon-pink H-α shells, washed-out grey `[O III]`, and amplified corner mottle/tint. Fix before v2 E2E: lock `AutoGHS` `(D, B, LP, SP, HP, hi)` parameters from the pre-starless master.
5. **Faint star loss in `_color_preserving_asinh_stars` + corner elliptical/coma PSF gap + `G8` TF32 parity (`> 1e-4`):** Excessive noise-floor subtraction (`2.0 * percentile(nz, 45)`) + aggressive `core_tightness=1.18` dimmed faint field stars during recomposition; real Seestar S30 Pro corner PSFs also exhibit mild radial coma/ellipticity missing from the isotropic/round-filtered v1 PSF bank; disable TF32 or use strict FP32 reduction in ONNX parity check to clear `G8 <= 1e-4`.

---

# AP-36b v2 & v2b Checkpoints (2026-12-03, Unmerged R&D Log)

**Status:** **CHECKPOINT v2b (awaiting human review — `AstroStack/src/` stays frozen on `single-layer-v1-clean` `6acc356`).**

## Quantitative Progression (`v1` -> `v2` -> `v2b`)
- **Dataset & Bank (`psf_library.py`):** Expanded strictly Holdout-isolated (`M45, M42, NGC7293, C34, C33, NGC6960` blocked) bank to **20 sources** (`6` local + `14` USAC Cloud raw linear masters with `ensure_adu_scale` unifying `[0..1]` Siril floats -> `[0..65535]` ADU): `1,353` PSFs (`41×41`), `27` Super-PSFs (`129×129` Racine wings/haloes), and `93` purified `384×384` Hard Negatives (`0` foreground star leaks).
- **v2 (`Ep 24`, 3-ch `patch=256`, Display-Stretched Loss + Wide-ERF):** `PSNR 51.66 dB`, `nsPSNR 66.72 dB`, `SSIM 0.9956`, `G4 0.9440`, `HN 0.9985`, `Chr 0.0026`, `G8 8.34e-7`, `G9_4K 2.655s`, `G10 0.072 ADU`, `M87 99.04%`, `NGC7023 99.68%`. Visual holdout audit caught 3 remaining physical defects: ~70% faint star dimming from detached `asinh` star stretch, ~30 px blue-violet Trapezium hole in `M42` Starless, and `r = 15-35 px` saturated donuts around `Alcyone` (`M45`) and `52 Cygni` (`C34_LP`).
- **v2b (`Ep 28`, 6-ch Dual-Range + `CbCr` Chroma-Continuity Loss + `patch=384` + `GHS-Matched Star Stretch`):** `PSNR 51.70 dB`, `nsPSNR 69.45 dB`, `SSIM 0.9962`, `G4_core_apron 0.9582 (< 0.985)`, `G4_sat_donut 0.9466 (< 0.96)`, `SkyMAE 1.03e-4`, `HN 0.9987`, `Chr 0.0034`, `G8 8.34e-7`, `G9_4K 4.144s` (`standalone tile=768: 4.126s`, `tile=640: 6.321s`), `G10 0.0165 ADU`, `M87 99.34%`, `NGC7023 99.64%`, `8/8` pytest passed.
- **Holdout Visual Summary (`chk3_*_ap36b_v2b.png`):**
  - **Solved:** `GHS-Matched Star Stretch` (`T_star = clip((T(sky+Delta) - T(sky))/(1 - T(sky)), 0, 1)`) restores 100% of faint background stars cleanly matching `6acc356`; `Dual-Range 6-ch` + `CbCr` Continuity eliminates the `M 42` Trapezium blue-violet scar completely (`Starless` keeps continuous red H-α); `NGC 7293` is smooth and crisp across both layers.
  - **Remaining Gap:** Super-bright saturated halos/cores (`Alcyone` in `M 45` & `52 Cygni` in `C34_LP`) still retain a partial blue/orange halo (`G4_sat_donut=0.9466`), and `4K` throughput (`4.13-4.14 s`) exceeds the `3.5 s` budget for `in_channels=6` @ `tile=640/768`.
