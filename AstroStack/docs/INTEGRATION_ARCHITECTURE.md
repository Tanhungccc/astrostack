# AstroStack — Integration Architecture (Algorithms & Techniques Only)

## 1. Architecture Diagram

```mermaid
flowchart TB
  subgraph IO["I/O & CFA (RGGB native)"]
    I1[FITS tiled read (astropy) -> float32]
    I2[detect_cfa_pattern (BAYERPAT/XBAYROFF/YBAYROFF); mono -> None]
    I3[NO GRBG conversion: read RGGB matrix as-is]
    I4[Demosaic: VNG / AHD (edge-directed gradients, 8-dir) — not bilinear]
  end

  subgraph CAL["Calibration (float32 end-to-end)"]
    C1[Master Bias/Dark/Flat (sigma-clipped mean)]
    C2[I_clean = (I_obs - Dbar - Bbar)/(Fbar - B_flat)]
    C3[NO integer saturation ceiling; accumulation buffer float32 (BITPIX=-32)]
    C4[Cosmetic: hot/warm pixel repair (sigma + warm_fraction), raw mosaic]
  end

  subgraph REG["Registration (star geometry only)"]
    R1[Star detection: local maxima + sub-pixel CoM (3x3)]
    R2[Triangle hashing: edge ratios Lmax/Lmin, Lmid/Lmin (invariant)]
    R3[RANSAC: 3-point affine, inlier count, best matrix]
    R4[Affine warp: cv2.warpAffine INTER_CUBIC, NaN border]
  end

  subgraph STK["Stacking (out-of-core tiles)"]
    S1[Mean / Median / Weighted (float32 accumulation)]
    S2[Kappa-Sigma clipping (kappa 2.5-3.0)]
    S3[Winsorized sigma rejection]
    S4[Drizzle (np.add.at, NaN-safe weights, SB-conserving)]
    S5[Quality-weighted frame gating]
  end

  subgraph CLR["Color & Photometry (linear)"]
    CL1[Background neutralization: median pedestal shift (additive), no clip to 0 except floor]
    CL2[Star white balance: flux ratio gain (R,G ref, B) on unsaturated stars]
    CL3[Photometric color calibration: Gaia BP-RP -> RGB gain]
    CL4[PCC: plate-solve -> catalog color -> fit (fallback star WB)]
  end

  subgraph PP["Post-processing"]
    P1[Background surface fit (plane/quad/auto, 2.5 sigma inlier, constant retained)]
    P2[Robust patch-median surface removal]
    P3[Denoise (opt-in): Noise2Astro via ONNX Runtime (U-Net, float32)]
    P4[Unsharp masking: I + k*(I - I_smooth)]
    P5[Richardson-Lucy / MFBD deconvolution (spatial or FFT convolution)]
  end

  subgraph DET["Detection & Segmentation"]
    D1[Source extraction: SExtractor (multi-threshold + watershed)]
    D2[ProFound (single threshold + brightness-ordered watershed)]
    D3[NoiseChisel (below-bg threshold + morphology + Segment clumps)]
    D4[MTObjects (max-tree O(N log N) + statistical significance)]
    D5[Watershed deblending: peak_local_max + EDT]
    D6[PAIS: I_tilde = sum M_i ⊙ I, sum M = 1]
    D7[PCR: center-of-mass (sigma=8), contribution-vector (n=3), contribution-map]
    D8[SCARLET: constrained matrix factorization]
    D9[Bayesian optimization (GPyOpt) of tool params]
    D10[Metrics: Precision/Recall/F1, IoU, over/under-merging, area score, combined A/B]
  end

  subgraph ART["Artifact Detection & Masking"]
    A1[Hybrid: CNN classifier (fast screen) -> Mask R-CNN (detailed pixel mask)]
    A2[Mask R-CNN: ResNet-101 + FPN + RPN + RoIAlign + FCN; classes Rays/Bright/Faint]
    A3[Transfer learning (COCO) + augmentation; conf >= 0.8]
    A4[ONNX Runtime / TensorRT (offline, local, zero-copy)]
    A5[Ray-Tracing physical forward model fallback]
  end

  subgraph QEV["Image Quality Evaluation"]
    Q1[Autoencoder (conv + residual + instance norm), MSE loss on high-quality refs]
    Q2[Patch MAE scoring (patch size >= 2 x FWHM)]
    Q3[Threshold mask (1.25 cloud, 3.5 shutter) + dilation/erosion]
    Q4[Quality: FWHM (2D Gaussian, 2.3548 sigma), SNR, saturation, score 0-100]
  end

  subgraph CEL["Celestial / Astrometry"]
    E1[ICRS J2000 + proper motion correction]
    E2[5-param astrometry + radial velocity -> 6D]
    E3[Camera projection: (RA,Dec) -> unit vector -> R_app -> (x,y) pixel]
    E4[Catalogs: Gaia DR3, Hipparcos/Tycho-2, 2MASS, AllWISE, TIC, SAC, OpenNGC, Messier, HASH PN, HYPERLEDA, NED]
    E5[IVOA TAP + ADQL: cone/box/polygon]
    E6[SIMBAD / VizieR / HiPS / Aladin Lite v3]
    E7[Cross-match 1.5 arcsec + magnitude/color priority]
    E8[HEALPix + Parquet/SQLite (lsdb/hats)]
  end

  subgraph OUT["Output & Display"]
    O1[Shared luminance stretch: K = S(L)/L (no per-channel)]
    O2[Curves: GHS, asinh, MTF; SCNR, starless inpaint, black-point]
    O3[Export JPG/PNG (saturation boost on uint8)]
    O4[Preview PNG (display only, FITS untouched)]
  end

  subgraph GUI["GUI / CLI / Workers"]
    G1[PySide6 GUI (preview, panels, histogram, annotate, sliders)]
    G2[CLI (stack/preview/postprocess/calibrate)]
    G3[Post worker (background model + CLAHE preview)]
    G4[AI agent (workflow suggest, model manager)]
    G5[pybind11 zero-copy: NumPy arrays passed in RAM, no FITS round-trip]
  end

  IO --> CAL --> REG --> STK --> CLR --> PP --> DET --> ART --> QEV --> CEL --> OUT --> GUI
```

## 2. Stage -> Algorithms & Techniques

### I/O & CFA (RGGB native, no GRBG conversion)
- FITS tiled read into float32 arrays
- `detect_cfa_pattern`: BAYERPAT/XBAYROFF/YBAYROFF only; mono -> None
- Demosaic on raw RGGB matrix: VNG (8-direction gradients, threshold k*Gmin, color-difference R-G/B-G) or AHD
- GPU path: bounded tile batches use one H2D transfer, CuPy calibration/
  accumulation, and GPU interpolation before downloading the completed tile;
  CPU path: bounded worker pool/OpenMP
- No `convert_pattern_to_grbg`; no bilinear default

### Calibration (float32, no integer saturation)
- Master Bias/Dark/Flat via sigma-clipped mean
- `I_clean = (I_obs - Dbar - Bbar)/(Fbar - B_flat)`
- Accumulation buffer float32 (BITPIX=-32); output FITS float32
- Cosmetic: sigma threshold + warm_fraction on raw mosaic (pre-demosaic)

### Registration (star geometry, no phase correlation / ECC)
- Star detection: Gaussian smooth -> local maxima -> sub-pixel CoM (3x3 weighted)
- Triangle matching: hash by edge ratios (Lmax/Lmin, Lmid/Lmin); invariant to translation/rotation/scale
- RANSAC: 3 random pairs -> affine matrix (Cramer 3x3) -> inlier count (threshold 2 px) -> best matrix
- Warp: `cv2.warpAffine(..., INTER_CUBIC, BORDER_CONSTANT, NaN)`
- No DFT phase correlation, no ECC similarity

### Stacking
- Mean (1/sqrt(N)), Median (NaN-safe, min 2 valid), Weighted (seeing/FWHM/sky/transparency)
- Kappa-Sigma clipping (kappa 2.5-3.0); CUDA uses one-pass bounded
  median/MAD rejection per VRAM-sized batch to avoid rereading the full
  frame set for every iteration
- Winsorized sigma rejection
- Drizzle: np.add.at, NaN-safe weights, per-frame weight plane, SB-conserving
- Quality-weighted frame gating before stack

### Color & Photometry (linear)
- Background neutralization: median pedestal per channel (R/G/B), additive shift, retain floor (no clip to 0 hard)
- Star white balance: select unsaturated stars (0.8-0.99), flux ratio gain (G reference)
- Photometric color calibration: Gaia BP-RP -> RGB gain fit
- PCC: plate-solve -> catalog color -> fit (fallback star WB)

### Post-processing
- Background surface: plane/quad/auto, robust patch-median, rank check, 2.5 sigma inlier, constant retained (never subtracted)
- Denoise (opt-in): Noise2Astro (Noise2Noise, U-Net/DnCNN) via ONNX Runtime; Poisson 98.13% / Gaussian 96.45% flux recovery
- Unsharp masking: `I_sharp = I + k*(I - I_smooth)`
- Richardson-Lucy / MFBD deconvolution: spatial or FFT convolution, simultaneous object + PSF, non-negative constraint
- DIPLI: untrained CNN prior + lucky imaging + TVNet optical flow + SGLD

### Detection & Segmentation
- SExtractor: fixed multi-threshold + watershed, deblend by flux proportion
- ProFound: single threshold + brightness-ordered watershed + iterative dilation
- NoiseChisel: below-background threshold + binary morphology + Segment clumps
- MTObjects: max-tree O(N log N) + statistical significance test
- Watershed deblending: `peak_local_max` + EDT + `watershed(-image, markers, mask)`
- PAIS: `I_tilde = sum M_i ⊙ I`, `sum M = 1`, continuous fractional masks
- PCR: center-of-mass (2D Gaussian sigma=8), contribution-vector (n=3 nearest), contribution-map
- SCARLET: constrained matrix factorization deblending
- Bayesian optimization (GPyOpt) of tool params; 120 evals, local penalisation
- Metrics: Precision/Recall/F1, IoU, over/under-merging, area score, combined A/B, speed (Mpx/s)

### Artifact Detection & Masking
- Hybrid: CNN classifier (fast screen, ~86-96%) -> Mask R-CNN (detailed pixel mask)
- Mask R-CNN: ResNet-101 + FPN, RPN anchor boxes, RoIAlign bilinear, FCN mask head
- Classes: Rays (<10 CCD), Bright (1-3 CCD), Faint (10-30 CCD, LSB)
- Transfer learning (COCO); augmentation: rotation 270°, H/V flip; staged LR 4e-3 -> 4e-6; conf >= 0.8
- ONNX Runtime / TensorRT (offline, local, zero-copy VRAM)
- Ray-Tracing physical forward model fallback

### Image Quality Evaluation
- Autoencoder (conv + residual + instance norm), MSE loss on high-quality reference patches
- Patch MAE scoring; mask if MAE > threshold (1.25 cloud, 3.5 shutter)
- Patch size >= 2 x FWHM; dilation/erosion on mask
- Quality: 2D Gaussian fit (FWHM = 2.3548 sigma), chi-squared photometry, MAE/MSE, IoU

### Celestial / Astrometry
- ICRS J2000; proper motion: RA(t)=RA0 + mu_alpha*/cos(delta)*(t-t0), Dec(t)=Dec0 + mu_delta*(t-t0)
- 5-param (RA,Dec,parallax,pmra,pmdec) + radial velocity -> 6D
- Camera projection: (omega,psi) -> unit vector -> R_app -> (x,y) pixel
- Catalogs: Gaia DR3 (1.8B), Hipparcos/Tycho-2, 2MASS (471M), AllWISE (747M), TIC, SAC (6992), OpenNGC, Messier (110), HASH PN (3805), HYPERLEDA (1.55-5.37M), NED (1.107B)
- IVOA TAP + ADQL: cone/box/polygon search
- SIMBAD disambiguation, VizieR (25k catalogs), HiPS (HEALPix), Aladin Lite v3
- Cross-match: 1.5 arcsec radius, magnitude + color (BP-RP) priority
- Storage: SQLite/Parquet + spatial index, HEALPix partitioning (lsdb/hats)

### Output & Display
- Shared luminance stretch: `K = S(L)/L` rescales R,G,B together (no per-channel)
- Curves: GHS, asinh, MTF; SCNR, starless inpaint, black-point
- Export: saturation boost on uint8; JPG/PNG
- Preview: display-only, FITS untouched

## 3. C++ Modules (pybind11, zero-copy NumPy)

| Module | Function | Algorithm |
|---|---|---|
| `astro_debayer` | `debayer_rggb_vng(input)` | VNG edge-directed demosaic on RGGB (OpenMP, float32 HWC) |
| `astro_alignment` | `calculate_alignment(ref, tgt, thresh)` | Star detection (sub-pixel CoM) -> triangle hash -> RANSAC -> 2x3 affine |
| `astro_color` | `neutralize_background(img)` | Median pedestal shift per channel (additive) |
| `astro_color` | `star_white_balance(img)` | Flux-ratio gain on unsaturated stars (G reference) |
| `astro_ai_core` | `Noise2AstroONNX.denoise(img)` | ONNX Runtime (CUDA/TensorRT/CPU), HWC<->NCHW conversion |
| `astro_deconv` | `rl_blind_deconvolution(img, iters, psf)` | Richardson-Lucy, spatial/FFT convolution, non-negative |
| `astro_warp` | (via OpenCV) | `warpAffine(..., INTER_CUBIC)` on float32 |

### Integration Rules
- Core C++ receives `py::array_t<float>` (NumPy) directly in RAM; no FITS read/write in hot path
- ONNX Session created once at app load; reused across frames
- Algorithm thresholds (RANSAC inlier, star detection sigma, sigma-clip kappa, MAE mask threshold) exposed as parameters via GUI sliders -> Python -> C++ args (never hardcoded)
- VNG/AHD selectable at runtime; bilinear retained only as fast preview fallback

## 4. New Python Modules to Add

```
astrostack/
├── denoise/          # noise2astro.py (ONNX wrapper), unsharp.py, lucky_imaging.py
├── deconvolution/    # rl_deconv.py, mfbd.py
├── detection/        # sextractor.py, profound.py, noisechisel.py, mtobjects.py
├── deblending/       # pais.py, pcr.py, scarlet_wrap.py, watershed_deblend.py
├── artifacts/        # deepghostbusters.py (mask_rcnn via ONNX), ray_tracing.py, hybrid_classifier.py
├── quality_eval/     # autoencoder.py, patch_mae.py, mask_gen.py
├── ml/               # model_manager.py, training.py, inference.py
└── celestial/        # (extend) catalogs/, tap/, projection.py, crossmatch.py
```

## 5. Data Flow (Extended)

```
Raw FITS (RGGB Bayer, float32)
  -> I/O (CFA sniff, VNG/AHD demosaic -> RGB float32)
  -> Calibration (bias/dark/flat, cosmetic, float32 accum)
  -> Registration (star detect -> triangle hash -> RANSAC -> affine -> bicubic warp)
  -> Stacking (mean/median/sigma-clip/weighted/drizzle, float32)
  -> Color calib (BG neutralize additive -> star WB gain -> PCC)
  -> Post-process (BG surface, denoise opt-in via ONNX, MFBD opt-in)
  -> Quality eval (autoencoder patch MAE -> mask)
  -> Artifact detection (CNN screen -> Mask R-CNN via ONNX -> mask)
  -> Detection & deblending (source extraction + PAIS/SCARLET)
  -> Celestial (plate solve, catalog cross-match, overlay)
  -> Export/Preview (shared luminance stretch K=S(L)/L)
  -> GUI/CLI (pybind11 zero-copy, sliders -> param API)
```

## 6. Constraints (must not break)
- FITS on disk sacred; display knobs never write pixels
- Color ratio-locked: single luminance curve, K=S(L)/L
- Registration translation = correction (negated shift, applied once)
- Demosaic inputs RGGB native (no GRBG conversion); VNG/AHD default
- Accumulation buffer float32 (BITPIX=-32); no integer saturation ceiling
- Background fit additive pedestal removal; denoise/deconv opt-in, header-recorded
- NaN = missing data, propagated until final uint8
- Channels-first (3,H,W) CLI vs channels-last (H,W,3) GUI
- AI models run via ONNX Runtime/TensorRT, offline, local
- Algorithm thresholds exposed via API (GUI sliders), never hardcoded
- pybind11 zero-copy: NumPy arrays in RAM, no FITS round-trip in hot path