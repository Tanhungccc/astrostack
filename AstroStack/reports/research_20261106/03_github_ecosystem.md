# 03 — GitHub Open-Source Ecosystem Survey

Date: 2026-11-06 · Research agent survey · Sources: GitHub API (repos + search), repo pages/READMEs, project sites, ESO/GitLab pages.

Scope: stackers, astropy ecosystem, FITS viewers, star-removal networks, automation, drizzle, plate solvers, smart-telescope (Seestar) tools.

---

## 1. Project matrix

| Project | Purpose | Lang | License | Stars / recency | Architecture | Key / unique algorithms | FITS open/display |
|---|---|---|---|---|---|---|---|
| **Siril** (siril-org; primary GitLab `free-astro/siril`; GH mirrors `lock042/siril`, `gnthibault/siril`) | Full deep-sky processing suite (stack + process + science) | C, GTK4 | GPL-3.0-or-later | GitLab ~9,095 commits, 35 releases, active | GUI + headless `siril-cli`; multi-threaded CPU (parallel stacking), no CUDA | Registration: global star align (OpenCV), manual, comet, SER/lucky; stacking + rejection: sum, average, median, percentile, sigma, median kappa-sigma, winsorized sigma, min/max; Gradient/DBE background extraction (RANSAC plane/Gaussian); photometric color calibration (PCC) vs Gaia; stretches: histogram, Asinh, GHT, auto-stretch; StarNet integration; scriptable; FWHM/HFR/roundness sequence diagnostics | Internal 32-bit TFLOAT FITS (planar RGB); integrated viewer w/ linked histogram & auto-stretch |
| **ASTAP** (hanjzcc; GH mirror `CanardConfit/ASTAP` 24★, `han-k59/astap` 13★) | Astrometric plate solver + stacker + fits viewer | Object Pascal (Lazarus) | MPL-2.0 | ~1,506 commits mirror; active | CPU, threaded; no GPU | Native plate solver w/ bundled H18 star databases (solves in seconds, PlateSolve2-compatible CLI); stacking w/ dark/flat, HFD & value filtering; WCS/SIP mosaic building; background equalizing; FITS viewer w/ swipe, CCD inspector, annotations; automatic photometry calibration vs Gaia (Johnson V / Gaia Bm); HyperLEDA/MPC annotations | Multi-extension FITS viewer, blink, photometry routines |
| **DeepSkyStacker (DSS)** (`deepskystacker/DSS`) | Classic Windows deep-sky stacker | C/C++ | Freeware w/ source (non-OSI) | 1,145★, very active (pushed 2026-11-01) | Win GUI; multithreaded CPU; no GPU | Registration by star "score"; stacking modes: average, median, maximum, minimum, kappa-sigma, **entropy**, **auto-adaptive weighted average**; **drizzle + super-resolution**; frame scoring; comet mode; 8/16-bit RAW+FITS | Built-in FITS/RAW preview with auto-stretch |
| **ccdproc** (`astropy/ccdproc`) | CCD reduction library | Python | BSD-3-Clause | 94★ active | Library (NumPy/astropy) | Overscan subtract/trim/gain; composable `ccd_process` pipeline; `combine` w/ sigma-clip/median; cosmic-ray L.A.Cosmic (via astroscrappy) | n/a |
| **photutils** (`astropy/photutils`) | Detection & photometry | Python | BSD-3-Clause | 315★ active | Library | DAOStarFinder/IRAFStarFinder, segmentation & deblending; background estimators (SExtractorBackground mesh, MMM, BiweightLocation, ModeEstimator); aperture/PSF photometry; centroids (COM/Gaussian/Moffat) | n/a |
| **sep** (`sep-developers/sep`) | SExtractor in C w/ Python bindings | C | BSD-3-Clause | 211★ (last push 2025-02) | C, multithreaded | Exact SExtractor: mesh background (32×32 + median filter + bicubic spline), multi-threshold deblending, Kron/Petrosian apertures, SPREAD_MODEL star/galaxy | n/a |
| **astroalign** (`quatrope/astroalign`) | Image registration by star patterns | Python | MIT | 165★ active | Library (scikit-image) | Invariant triangle/asterism matching → RANSAC robust fit → SimilarityTransform (rot/scale/translation); works across FOV/PSF differences; `register()`/`find_transform()` | n/a |
| **tweakwcs** (`spacetelescope/tweakwcs`) | Catalog→WCS refinement | Python | BSD-3-Clause | 12★ active | Library (STScI) | Source catalog matching; fits affine/polynomial WCS corrections; used in Hubble pipelines | n/a |
| **reproject** (`astropy/reproject`) | Resample to arbitrary WCS | Python | BSD-3-Clause | 128★ active | Library | `reproject_interp`, `reproject_exact` (analytic footprints), `reproject_adaptive` (dask, big mosaics), HEALPix | n/a |
| **astropy.visualization** (`astropy/astropy`) | Image scaling/stretch primitives | Python | BSD-3-Clause | 5,411★ active | Library | Interval objects: MinMax, Percentile, **ZScale**, Manual; stretch objects: Linear, Sqrt, Power, Log, Asinh, HistEq, ContrastBias; composable `ImageNormalize` (streaming) | n/a |
| **SAOImageDS9** (`SAOImageDS9/SAOImageDS9`) | Reference astronomical FITS viewer | C, Tcl/Tk | GPL-3.0 | 139★ active | Desktop; XPA automation protocol | zscale + 99.5%, min/max, sqrt/log/power/asinh scales; colormaps, regions, contour, 3D, blink, mosaics; **tiled display of very large FITS** | Reads FITS (any size) w/ on-demand tile loading |
| **QFitsView** (ESO; not on GitHub) | Minimal fast FITS browser | C++/Qt | ESO license | n/a | Desktop | Very fast previews; reads only the image planes needed; histogram/normalization options | Large-file efficient (no full read) |
| **jdaviz** (`spacetelescope/jdaviz`) | Interactive analysis (Imviz) | Python (glue-jupyter) | BSD-3-Clause | 178★ active | Jupyter widgets + desktop app | Linked multi-viewer; WCS/axes linking; aperture photometry plugins; Vizier catalog overlays; gaussian fitting | Render FITS via glue; handles cube slice |
| **Ginga** (`ejeschke/ginga`) | Embeddable FITS viewer toolkit | Python | BSD-3-Clause | 131★ active | Toolkit (Qt/Gtk) + plugins | Pan/zoom, color mapping, automatic cut-level algorithms; plugin framework (cuts, head, star pick/FWHM, catalogs); multi-window mosaics | numpy-array-based rendering |
| **StarNet v1** (`nekitmm/starnet`) | Neural star removal | Python/TensorFlow | MIT code; weights CC-BY-NC-SA (non-commercial) | 315★ (stale, 2022) | CLI; GPU (CUDA/DirectML) or CPU | Residual encoder-decoder CNN (pix2pix-style; L1 + adversarial + perceptual losses); trained on refractor data; ~700 MB weights | Reads 8-bit TIFF |
| **StarNet2** (original repo withdrawn; now `starnetastro.com` binaries by M. Misiura) | Neural star removal, v2 | (closed binaries: PixInsight module, CLI, Photoshop plugin) | closed (v1 repo gone) | n/a; active commercial-free | CLI/module; GPU | Larger, more diverse training (multiple scopes/FOVs); widely considered best-quality star removal; integrated as external tool in Siril/ASTAP; community wrappers (e.g. `adamhwoodworth/starnet-gui-macos`) | TIFF/FITS via CLI |
| **NINA** (`isbeorn/nina`; formerly IsarNet) | Acquisition/automation suite | C#/.NET WPF | MPL-2.0 | 258★, very active (~8k commits) | Desktop app; sequencer; plugin system | Plate solving (ASTAP/astrometry.net), framing wizard, HFR autofocus, dithering, full imaging sequences, scheduler, Advanced API, plugin ecosystem (no built-in stacking — uses DSS) | View (basic) while framing |
| **drizzlepac** (`spacetelescope/drizzlepac`) | HST drizzle pipeline | Python + C ext | BSD-3-Clause | 58★ active | Library/CLI | **AstroDrizzle**: pixfrac + drop-size, kernel shapes (square/point/gaussian/tophat), inverse-variance weighting, weight maps; cosmic-ray rejection via mini-drizzle/min-median; TweakReg alignment | n/a (HST FITS) |
| **astrometry.net** (`dstndstn/astrometry.net`) | Blind plate solving | C | GPL-3.0 | 876★ active | CLI/server; library | Geometric hashing over quads (precomputed index trees); robust to rotation/scale/focal length; index catalog downloads | n/a |
| **AstroImageJ** (`AstroImageJ/astroimagej`) | ImageJ-based astronomy suite | Java | GPL-3.0 (ImageJ) | 37★ | Desktop | FITS viewer, real-time instrument package, differential photometry, light curves, time-series reduction | FITS viewer plugin |
| **gimp-plugin-astronomy** (`funxiun/gimp-plugin-astronomy`, `gimp-plugins-justice` fork) | GIMP 2.10 astronomy plugins (G. Hennig) | C | (upstream GPL) | ~6★ niche | GIMP plug-in | Dark/flat subtraction, gradient, focus/star-removal filters | GIMP image import |
| **seestar_alp** (`smart-underworld/seestar_alp`) | Seestar S50 control + automation | Python | MIT/BSD/GPL mix | 299★ very active | Web UI + backend (Alpaca/INDI); MCP; RPi | Live stacking preview, scheduling, plate solving, device control, image download (FITS) | Receives FITS/RAW from Seestar |
| **OriginStack** (`hd152/originstack`) | Modern stacker for smart telescopes (Celestron Origin, Seestar S50) | Python 3.12 + Rust kernels | GPL-3.0 (≤2.10.1 MIT) | 3★ new, very active (1,119 commits) | Desktop + CLI; streaming memory (~0.4–1.2 GB for any frame count) | 4-phase pipeline: quality analysis → registration → stacking → postprocess; auto masters; stacking/rejection: sigma-clip, median, mean, winsorized, percentile, ESD, linear-fit clipping, inverse-variance, wavelet, proper coaddition, **drizzle super-resolution**; plate solve vs local Gaia DR3; Gaia-based color calibration; dynamic background extraction; star reduction; local contrast | Built-in FITS + XISF + SER + RAW |
| **OpenSkyStacker** (`BenJuan26/OpenSkyStacker`) | Simple cross-platform stacker | C++/Qt | MIT | 109★ active | GUI + CLI (`openskystacker-cl`); threads | Star-detection-based alignment (threshold configurable), average stacking → 32-bit TIFF; no rejection modes | RAW+FITS (limited) |
| **HoshinoWeaver** (`S-T-A-R-Laboratory/HoshinoWeaver`) | General preprocessing tool (star trails, denoise) | Python + C++/CUDA | MPL-2.0 | 17★ active | DAG/YAML operator engine; CLI + GUI; OpenMP; optional CUDA | Max stacking w/ noise equalization & satellite-line removal; aligned stacking w/ perspective/distortion models, sky/ground masks, per-region ops; sigma-clip/median/Huber mean; timelapse denoising | FITS pixels only |
| **StarTrckr** (`NikodemBartnik/StarTrckr`) | Open-source star tracker (purpose-built) | Python | (open) | 98★ | Hardware/software | Star tracking for long exposures | n/a |
| **dwarf3** (`ovitrac/dwarf3`) | Scriptable stacking pipeline for DWARF-3/Seestar-class FITS | Python | MIT | 5★ | CLI | Reproducible preprocessing→registration→stacking pipeline | FITS |
| **Astroberry / astroarch / awesome-astrophotography** (`rkaczorek/astroberry-server`, `devDucks/astroarch`, `lunohodov/awesome-astrophotography`) | RPi observatory OS + curated lists | Shell/System | open | 319★/118★/165★ | O/S | Ecosystem glue; catalog of all tools | n/a |

Note: DSS stars/activity from GitHub; Siril primary is GitLab (no star count exposed; mirrors carry few stars). ASTAP primary is SourceForge. StarNet2 source was withdrawn — only wrappers remain on GitHub. QFitsView not hosted on GitHub.

---

## 2. Unique features other projects have (Siril lacks) + adoption notes

1. **ASTAP: integrated plate solver + built-in star databases (H18).** Solves in seconds, PlateSolve2-compatible CLI. → AstroStack: do not implement a solver; shell out to ASTAP or astrometry.net; use WCS from solve to bootstrap registration (replaces/refines our translation-only registration).
2. **DSS: rejection richness — entropy, auto-adaptive weighted average; frame scoring.** → Add entropy + adaptive weighted-average rejections and pre-stack frame scoring (quality weight per frame) as drop-in modes.
3. **DSS/OriginStack: drizzle super-resolution with pixfrac/kernel (AstroDrizzle-style).** → Adopt drizzle as optional output mode: pixfrac, square/point/gaussian kernel, inverse-variance weighting; CR rejection via min-median of mini-drizzled frames.
4. **StarNet2 (and StarNet v1): dedicated ML star removal.** Siril only integrates StarNet externally. → AstroStack already ships onnxruntime-gpu + torch — we can integrate StarNet2 (or v1) as an optional GPU/ONNX stage. Caution: v1 weights non-commercial (CC-BY-NC-SA); v2 source is closed — verify license before redistribution.
5. **NINA: automation (sequencer, framing wizard, HFR autofocus, dithering, plugins, Advanced API).** → AstroStack can expose the pipeline as a callable library + CLI and add a headless "session" mode; genuine acquisition automation is out of scope but keep pipeline reusable for it.
6. **astrometry.net / tweakwcs: blind plate solving + catalog-matched WCS refinement.** → After stacking (or during registration), fit WCS via external solve; use tweakwcs-style matching for multi-frame astrometric consistency.
7. **astroalign: invariant triangle/asterism registration + similarity transform.** → Our translation-based registration is a special case; star-triangle matching generalizes to rotation/scale and is robust to FOV differences — good fallback registration strategy.
8. **sep/photutils: SExtractor-style mesh background, deblending, robust centroids.** → Adopt mesh background (32×32 median-filtered bicubic) and quality centroids for star detection (helps registration, HFR, and background subtraction).
9. **astropy.visualization / DS9 / Ginga: composable interval+stretch model (ZScale, Asinh, HistEq), ZScale default, plugin viewer architecture.** → Port ZScale + interval/stretch class model; give viewer plugin hooks and catalog overlays (Ginga-style).
10. **reproject: exact footprint resampling for mosaics.** → Use `reproject_exact`/interp for output projection instead of naive warping.
11. **OriginStack: streaming memory model + 4-phase pipeline + quality analysis; Rust hot kernels.** → AstroStack is out-of-core already; adopt quality-analysis phase (HFR/noise scoring per frame) and consider native kernels for hot loops.
12. **HoshinoWeaver: YAML operator DAGs, star-trail max stacking with noise equalization, satellite removal.** → Nice model for composable pipelines; satellite-line removal is a cheap, valuable rejection add-on.
13. **AstroImageJ: differential photometry/light curves.** → Out of scope, but variable-object detection could be a future science module.
14. **seestar_alp / seestar ecosystem (seestarpy, S50lib, originstack).** → Seestar S50 is the user's scope: seestar_alp controls the scope and pulls FITS; originstack already targets Seestar FITS — use it as the reference for Seestar-specific ingestion/live-stack previews.

---

## 3. Candidate inspiration per AstroStack module

- **Registration**: astroalign-style triangle matching as fallback/complement to translation; use photutils/sep for star detection; optionally WCS-based registration via ASTAP/astrometry.net (solved frames align directly).
- **Rejection**: add DSS family (entropy, auto-adaptive weighted average), winsorized sigma, ESD (OriginStack), min-median CR rejection (drizzle), satellite-line mask; pre-stack per-frame scoring.
- **Background**: SExtractor mesh background (sep) + Siril-style RANSAC/D polynomial gradient extraction; ASTAP-style background equalizing for mosaics.
- **Color**: photometric color calibration vs Gaia (Siril PCC, ASTAP/OriginStack Gaia calibration) — reuse local Gaia DR3 lookup; keep shared RGB stretch.
- **Stretch**: astropy.visualization interval/stretch classes (ZScale + Asinh + HistEq) to replace ad-hoc stretch; DS9 scale presets for the viewer.
- **Viewer**: ZScale default + interval/stretch composability; Ginga-style plugin architecture (cuts, star FWHM/HFR, catalog overlays, blink); tiled display approach for large FITS; XPA-like automation hook (optional).
- **Automation**: NINA-style sequencing/plugin model; expose stack pipeline as library + CLI (already CLI); headless batch mode; optional HTTP control API for future acquisition loops.

---

## 4. Caveats / follow-ups

- Siril source lives on GitLab (free-astro/siril), not GitHub; GitHub entries are mirrors.
- ASTAP original at SourceForge; GH mirrors are up-to-date-ish mirrors of the Pascal source.
- StarNet2 core source is withdrawn; only third-party wrappers remain. Verify license before any redistribution (v1 weights non-commercial).
- QFitsView is ESO software, not on GitHub; DS9 is on GitHub (`SAOImageDS9/SAOImageDS9`).
- Data captured 2026-11-06; star counts from GitHub API.
