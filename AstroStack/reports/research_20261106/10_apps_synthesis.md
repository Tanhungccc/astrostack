# 10 — Apps Synthesis: what to steal from every stacker (2026-11-06)

Cross-app synthesis of source-mined digests 02/06/07/08/09. Intent: one adoption matrix for AstroStack's rebuild (BUILD_PLAN_FROM_SCRATCH.md v2).

## Coverage

| App | Language | License | LOC | Digest | Key unique algorithms |
|---|---|---|---|---|---|
| Siril | C/GTK4 | GPL-3.0 | — (vendored) | 02 | winsorized σ (1.134), IKSSlite, phase-correlation+star-match, PCC/SPCC, MTF auto, STF/HISTEQ display |
| DeepSkyStacker | C++ | BSD-3-Clause | ~38k core | 06 | **entropy average, auto-adaptive (Stetson) average, median-kappa-sigma**, circularity quality scoring + auto-threshold, large-triangle voting + corner-locked polynomial fits (rotation), rational background calibration, Bayer drizzle coverage normalization |
| ASTAP | Pascal | MPL-2.0 | ~171k | 07 | **quad+hash plate-solve (5 ratios, 0.007 tol, affine LSQ Givens QR + clip/refit)**, magnitude-sorted binary catalog skim w/ block cache, HFD annulus-MAD subpixel, one-pass variance sigma-clip, MZERO Gaia photometry, asinh luminance-preserving |
| OriginStack | Python+Rust | GPL-3.0-or-later (≤2.10.1 MIT) | ~67k | 08 | **streaming FrameStore (0.4–1.2 GB any N)**, proper coadd (Zackay-Ofek 2017, per-frame Moffat + per-frequency weights), IBP super-resolution, drizzle Lanczos-3/PSF-matched/kernel, wavelet combine, Gaia solar color cal (Theil-Sen, G2V white ref), 4-phase pipeline |
| dwarf3 | Python | MIT | small | 08 | **Bayer-domain stacking for EQ mounts** (even-pixel shifts, stack raw planes, debayer once), mask-aware sigma-clip + coverage maps, reproducibility/audit exemplar |
| HoshinoWeaver | Python+C++/CUDA | MPL-2.0 | ~45k | 09 | **YAML DAG operator engine (routes subgraphs, asyncio queues)**, Huber mean c=1.345, max-stack noise-equalization formula, windowed satellite median, fused rejection-accumulation σ-clip, sequence bundle adjustment |
| OpenSkyStacker | C++/Qt | MIT | ~6.5k | 09 | star-count feedback UX (60–80 stars), Bayer-domain calibration before debayer, FOCAS triangle matching + HFTI affine |
| seestar_alp | Python | GPL-3.0 | ~52k | 09 | exact Seestar uint16/GRBG ingestion + MJPEG streaming, firmware-gated feature detection (not a stacking algo source) |

## Adoption priority for AstroStack (consensus across digests)

1. **Plate-solve / WCS bootstrap** — ASTAP quad+hash + affine LSQ (07), or shell out ASTAP; unlocks Gaia color cal + arcsec star verification (closes open S5/Gaia question).
2. **Robust combine family** — DSS entropy + Stetson auto-adaptive + median-kappa-sigma (06); OriginStack proper coadd + wavelet combine (08); Hoshino Huber + fused rejection-accumulation (09). AstroStack already has winsorized/GESD/linear-fit/sigma/opt_wmean — these add diversity + a "best-of" default per N.
3. **Streaming memory (FrameStore pattern)** — OriginStack (08) confirms AstroStack's out-of-core direction; disk memmap for phase-1 arrays + banded/tiled combines.
4. **Drizzle variants** — DSS integer-scale drop splat + Bayer coverage normalization (06); OriginStack Lanczos-3/PSF-matched/IBP (08) extend the existing GPU drizzle.
5. **Display** — ASTAP asinh luminance-preserving (matches AstroStack shared-luminance gotcha); HFD annulus-MAD subpixel as quality metric; CCD-inspector-style 3×3 HFD map for optics QA.
6. **Pipeline orchestration** — HoshinoWeaver YAML DAG routes (09) aligns with plan's declarative pipeline; OpenSkyStacker star-count feedback loop feeds quality gating.
7. **Seestar ingestion** — seestar_alp uint16/GRBG decode + live-stack preview pattern (09) for Seestar-native workflows.

## Licensing notes
- Recipe/idea porting is safe everywhere except **OriginStack ≥2.11 (GPL-3.0)** — do not copy its code; port ideas only. StarNet v1 weights non-commercial (already flagged). All others (BSD/MPL/MIT) are permissive enough for the plan.

## Files
- Clones (read-only, not git-added): `reports/research_20261106/_src/{dss,astap,originstack,dwarf3,map_stacker,hoshinoweaver,openskystacker,seestar_alp}`
- Digests: `02_siril_algorithms.md`, `06_dss_algorithms.md`, `07_astap_algorithms.md`, `08_originstack_modern.md`, `09_hoshino_oss_seestar.md`
