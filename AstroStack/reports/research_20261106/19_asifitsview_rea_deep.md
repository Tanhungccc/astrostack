# ASIFitsView.exe — REA deep-dive (2026-11-06)

Target: `D:\ASIStudio\ASIFitsView.exe` (Qt5 Quick/QML FITS viewer, closed-source, 1.9 MB PE32+ amd64).
Tooling: REA CLI 6.8.0 + Ghidra 12.1.4 headless (Ghidra P0 x64 PE support). Read-only analysis; app never executed.

## What was possible

- **PE imports** (`rea inspect-pe-imports`): Qt5Quick/Qml/QuickWidgets/Widgets/Gui (QML UI hosted in a `QQuickWidget`), `ASIFits.dll` (FITS codec), `zhistogram.dll`, `JKQTPlotterSharedLib` (histogram plot), `opencv_core455`/`opencv_imgproc455`, `ASILog.dll`.
- **Strings** (`rea search --kind strings`; raw offset scan): metaobject slots `onHistStretch(nMin,nMid,nMax)`, `onHistAutoStretch(bAuto)`, `onChangeHistRange`, `onHistRestore`, `onAutoStretchClicked`, `setStretchBtnsEnable`, `moveStretchBtns`, `changeRangeAndMoveStretchBtns`; tooltips "Auto stretch the histogram of the image" / "Cancel the histogram auto stretching". Source path leaked: `...\ASIFitsView\dataproc\histprocthread.cpp` (HistProcThread), plus `ImageShowProcThread` (pixmap production).
- **Ghidra analysis**: 5475 procedures / 3472 defined strings in the exe. Procedure-name search for stretch/hist returned only EXTERNAL thunks -> stretch math lives in `zhistogram.dll` (exported `ZHistogram` class).
- **zhistogram.dll** (analyzed; exports listed): `getAutoStretchValue`, `getStretchParams`, `getNewStretchValue`, `runStretch` (4 DataType overloads), `runRAW16AutoStretch`, `runRAW8AutoStretch`, `runRGB24AutoStretch`, `runRGB48AutoStretch`, `runGrayStatistics`/`runRGBStatistics`, `isOverexposed`, `getEnlargeRange`. Exe imports `getStretchParams` + `runStretch(StretchRange)` + `runAutoWhiteBalance` + bin-hist functions.
- **Decompiled** (Ghidra pseudo-code): 4 meaningful internal functions (plus 3 thin exported wrappers).

## Stretch algorithm (reconstructed)

Data model: `StretchRange { double min; double mid; double max; }` (offsets 0/8/16 — matches nMin/nMid/nMax). All values normalized 0..1; pixel math on 16-bit gives a 65536-entry LUT.

1. **Auto-stretch range** (`FUN_180017700`, via `getAutoStretchValue`): computes histogram mean μ and std σ (normalized).
   - If μ > 200 (8-bit) or μ > 50000 (16-bit): no-op → min=0, mid=0.5, max=1 (already-bright image).
   - Else μ ≤ 0.76 (dark astro case): `min = clamp(μ − 2.8σ, 0, 1)`, `max = 1`, `mid = min + 0.85Δ/(0.7Δ+0.15)` with Δ = μ − min. Derivation: this choice puts μ at 15% gray (background ≈ black, faint signal visible).
   - Else (bright): symmetric — `max = clamp(μ + 2.8σ, 0, 1)`, min = 0, mid re-derived by inverse curve so μ lands at 85% gray.
2. **Manual midtone drag** (`FUN_18001a7d0`, `getNewStretchValue`): `mid' = mid − (mid − min) · k · 0.8` (k = slider delta, sign-carrying).
3. **Pixel mapping** (`FUN_180012580` for 16-bit; called by `runStretch(DataType=1)`):
   - Identity fast-path if min==0 AND mid ∈ {0.5, 1.0} (memcpy).
   - Else build 16-bit LUT (`FUN_18000a620`): for input x ∈ [0,65535],
     - x ≤ min → 0; x ≥ max → 65535;
     - else t = (x−min)/(max−min); y = 65535 · ((M−1)t)/((2M−1)t − M), M = mid − min.
   - This is the PixInsight-style STF midtone transfer function: input t = M maps exactly to 50% gray. LUT is then applied per-pixel (out = LUT[in]).
   - Stretch is **per-image/per-channel-set**, not a shared global LUT across channels (RGB overloads carry `StretchRanges` + `LensType`; AWB runs before stretch — `runAutoWhiteBalance` — so channels are pre-balanced and one stretch applies to the color image).
4. **Histogram/statistics**: `runGrayStatistics`/`runRGBStatistics` (mean/std/min/max) feed the histogram panel; `getEnlargeRange` recomputes display histogram range around the signal.

## Rendering path

Qt Quick QML front-end (embedded qrc `qrc:/ui/qml/*.qml`) hosted in `QQuickWidget`; `ImageShowProcThread` produces a QPixmap (`setReceivedPixmap`), zoom/pan/fit/rotate are QML-side (`zoomIn/zoomOut/fitWnd/rotateLeft/setCurrentScale/currentScale`). Histogram UI is Qt Widgets (custom `UIHistogramShow` + JKQTPlotter). 16-bit FITS → display is an explicit CPU stretch (LUT) via zhistogram.dll; no GPU/OpenCL path observed in imports.

## Limitations

- Ghidra headless on Windows: no PDB present (exe references `ASIFitsView.pdb`, GUID 2043958d-e761-4946-80c2-a132a8a2545d, not shipped) → many local types/names are auto-generated (`FUN_…`, `param_*`); struct tags (`StretchRange`, `StretchConfig`, `DataType`) recovered from exported mangled symbols only.
- `rea inspect-binary-layout` is ELF-only — could not dump PE section/symbol tables via that command; PE segments came from `rea analyze` instead.
- `rea search --kind procedures` on the exe surfaces only external thunks; internal C++ names are stripped (only Qt metaobject strings survive).
- Exact default `StretchConfig` values (e.g., AWB clip fractions, binning) not recovered — they live in the exe/ASIFits.dll call sites which were not decompiled (budget).
- zhistogram.dll internal helpers were decompiled out of context (no xrefs into `getStretchParams`' optional post-steps `FUN_1800173b0/`FUN_180019c90/`FUN_18001a820`); those are statistics/AWB/auto-stretch post-processing, not the curve itself.
- No runtime verification (app not run by policy).

## 3 implications for AstroStack viewer

1. **Reuse the STF midtone curve**: the transfer function `y = ((M−1)t)/((2M−1)t − M)` with `M = mid − min` (t = (x−min)/(max−min)) is a compact, proven auto-stretch formula. It maps input `mid` → 0.5 gray. AstroStack can implement this as a per-channel 16-bit LUT (65536 entries) — cheap, vectorizable, no GPU needed; matches ASIFitsView behavior including the `min=0, mid ∈ {0.5,1}` identity fast-path.
2. **Auto-stretch defaults**: dark-field heuristic `min = μ − 2.8σ`, `max = 1`, mid chosen so μ → 15% gray is a sensible default (background ≈ black). Note the anti-clipping guard (skip stretch if μ > 200/50000). AstroStack should adopt the same "mean-anchored, 2.8σ crop" rule and expose mid as the single manual control (linear drag: `mid' = mid − (mid−min)·k·0.8`).
3. **Linked vs per-channel**: ASIFitsView runs AWB *before* stretch and applies one stretch to the color image (per-image `StretchRanges`+`LensType`). AstroStack's viewer should keep the shared-luminance-stretch principle (already in GUI preview) — i.e., stretch a luminance/mean channel and apply the same LUT to all channels, which is exactly what this app does, while offering independent mono-RGB histograms only as diagnostics, not as separate transfer curves.
