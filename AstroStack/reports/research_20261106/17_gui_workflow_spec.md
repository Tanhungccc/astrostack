# 17 · AstroStack GUI Workflow Spec (number-step wizard, Siril-style)

Date: 2026-11-06 · Sources: Siril master (vendored `siril-master/`, docs rst from readthedocs), DeepSkyStacker source (`reports/research_20261106/_src/dss`), current `src/astrostack/gui/main_window.py` + `workflow_panel.py`.

---

## 1. What Siril proves (docs + source `gui-gtk4/`)

**Main window anatomy** (`siril.ui`, `siril-window.c`):
- Center: image/preview area; **right side vertical tab stack** = the workflow: `F1 Conversion → F2 Sequence → F3 Calibration → F4 Registration → F5 Plot → F6 Stacking → F7 Console`.
- Bottom toolbar: display modes (Linear/Log/SquareRoot/Squared/Asinh/AutoStretch/Histogram), negative view, false colour, histogram overlay, astrometry toggles, zoom, rotate.
- Header bar: open/recent, info bar (version, cwd, RAM, disk, thread count +/-), save/snapshot/bitdepth, burger menu (preferences, docs, **Keyboard Shortcuts dialog**, updates).
- Command line at bottom with **Stop** button (aborts a running process).

**Sequence tab** (`siril_sequence.ui`, `sequence_list.c`):
- Sequence selector dropdown + "Search sequences" (auto-loads if a single sequence matches) + "Clean Sequence" (menu: registration/statistics/selection/multipoint) + "Open Frame List".
- Frame selector/frame list = **table with a checkbox "Sel" column** (include/exclude), X/Y shift columns, **Quality column** (dynamic title; chosen metric: FWHM / wFWHM / ...), current frame bold, reference row highlighted with distinct background; **sortable by clicking column headers (e.g. FWHM)**; search box; "Reference image" button; framing indicator overlay over images.
- Exclusion is non-destructive: "Process included images only". Quality/shift data computed at registration and stored in the `.seq` sidecar, so re-stacking with different rejection is fast (no recompute).
- "Go to the stacking tab" button from export panel — cross-tab navigation exists.

**Calibration tab** (`siril_calibration.ui`):
- Expander "Image calibration": flat/dark/offset checkboxes + name entry + file-picker buttons + "Use it as default", Equalize CFA, Auto-evaluate normalization value, Dark optimize dropdown.
- Expander "Cosmetic correction": Enable checkbox, CFA toggle, **hot/cold sigma spinners + "Estimate" button that reports detected pixel counts live** (0 px labels).
- Master generation is a sequence operation (median-stack darks/flats/bias → master files), then calibration consumes them.

**Registration tab** (`siril_registration.ui`, docs `preprocessing/registration.rst`):
- Method combo (Global star matching = default, triangles + RANSAC; 1-2-3 stars; ...), transformation combo (Homography default), reference image picker, registration channel (Green default), 2-pass auto-reference option, max stars fitted (default 2000), star detection threshold; "Go register" button; preview via two points ("Set first/second preview").

**Stacking tab** (`siril_stacking.ui`, docs `preprocessing/stacking.rst`):
- Method combo: Sum / Average with rejection (default for lights) / Multi-point / Median (default for masters) / Pixel Max / Pixel Min; stitching options.
- **Normalisation combo**: None / Additive / Multiplicative / **Additive + Scaling (default, IKSS estimators)** / Multiplicative + Scaling; "Recompute" + "Faster normalisation" checkboxes. Stats cached in `.seq`.
- Internal notebook pages:
  - **Pixel rejection**: method combo (Percentile / Sigma / MAD / Median Sigma / **Winsorized Sigma (default)** / GESD / Linear Fit), **Sigma low / Sigma high spinners (defaults 3.0 / 3.0)**, Weighting combo (Number of stars / Weighted FWHM / Noise / Number of images / PSF signal / PSF SNR), Create rejection maps, Merge L+H. Rejection maps visualize e.g. a satellite trail removed — a compelling post-stack diagnostic.
  - **Image rejection**: criterion combo (all / selected / FWHM / wFWHM / roundness / background / nb stars / quality) + mode (% or k-σ).
  - **Result**: output name, overwrite, Output Normalization, RGB equalization, maximize framing, x2 upscale, Force 32b.
- **Progress/status**: async execution; progress in console + status; buttons get disabled while running; Stop aborts.

**Histogram / display** (docs `GUI/histogram.rst`, `GUI/toolbar.rst`):
- Histogram overlay (Ctrl+H) rendered over the image: per-channel curves (R/G/B, white for mono), auto log scale, real-time stats **μ / Med / σ**; stays visible across operations — great for checking balance/clipping.
- AutoStretch default controls: **HD (16/24-bit LUT), auto-refresh on image change, channel linking (chain, colour images), target background slider (default 0.25, double-click resets)**. Warning surfaced in docs: preview stretch ≠ saved data (must stretch before export).
- Linear mode black/white point sliders.

**Shortcuts** (docs, `siril-shortcuts.ui`): F1–F7 tab switches; Ctrl+H histogram overlay; Ctrl+0/1 zoom fit/100%; Ctrl+wheel zoom; Ctrl+drag pan; middle-double-click zoom preset; Space toggles included/selected rows in frame list (DSS also uses Space for check toggling).

## 2. What DSS proves (source `DeepSkyStacker/`)

- **Layout**: QMainWindow with left dock **ExplorerBar** grouped into sections — "Registering and Stacking" (Open: Lights / Darks / Flats / Dark Flats / Offset Bias; **Register checked pictures, Compute offsets, Stack checked pictures, Batch stacking**), "Processing" (DDP settings …), "Options" (Settings, Load/Save, **Recommended…**); bottom dock for status/progress; central stacked widget switches between the picture list and dialogs.
- **Picture list**: table (Qt) with per-row checkbox, editable cells (Type / ISO / Exposure …), context menu, sorting/filter toolbar, icons (thumbnail delegate). **Space bar toggles check on selected rows**. "Check above a threshold…" filters frames by quality score. Groups map to file types (Lights/Darks/Flats/…).
- **Stacking settings dialog** (`StackingParameters.ui`): combination method radio group — Average / Median / Kappa-Sigma / Median Kappa-Sigma / Auto Adaptive Weighted Average / Entropy Weighted Average (HDR) / Maximum; Kappa spinner; iterations; Debloom; Dark optimisation; bad-column/hot-pixel removal toggles. **Recommended Settings dialog** (`RecommendedSettings.cpp`) analyzes frame count/ISO and emits a *list of recommendations with one-click apply* (e.g. <N frames → Kappa-Sigma; more → Auto Adaptive Weighted Average).
- **Quality display**: `QualityChart` spectrogram per frame — star FWHM as a colour map (black→white), eccentricity (green→red); FWHM values > median+3σ replaced by median for stable display. Quality computed at registration, shown in list, usable for rejection.
- **Progress dialog**: global + partial progress bars, time-remaining label, processor count, Cancel. Non-blocking, modal-ish but cancellable.

## 3. Current AstroStack GUI — inventory & gaps

Current (`main_window.py` 2868 lines):
- **Left dock**: `WorkflowPanel` (13 numbered buttons: Load Images → Debayer → Align → Stack → Color → AI Denoise → Deconv → Plate Solve → Star Size → Tilt → Aberration → Gaia → AI Auto-Enhance; 3 disabled "no backend"; AI step + Manual Tweaks; progress bar + status label). `FilePanel` (table: filename, score, FWHM, SNR, stars, status) + `HistogramPanel` (matplotlib) stacked vertically.
- **Right dock** tabs: Processing (all pipeline params, AI-workflow-suggestion checkbox, read-only AI suggestion box, bar, Run/Stop), Post-process (export preview sliders), Optics QA.
- **Center**: PreviewPanel (GHS / stretch controls, zoom/pan, annotate, star size, CFA combo).
- **Bottom**: Log dock + status bar with GPU label.
- Workers all exist and are correct: `QualityWorker`, `ProcessWorker`, `AIEnhanceWorker`, `OnnxDenoiseWorker`, `AutoConfigWorker`, `OpticsQAWorker` (QThread + signals; progress callbacks).

Gaps vs. the Siril/DSS flow:

| # | Gap | Evidence |
|---|-----|----------|
| G1 | Steps are buttons, **not a guided state machine**: no per-step settings context, no step completion/validation state, no dependency gating (you can "Stack" with zero frames). | `workflow_panel.py` buttons only connect to handlers |
| G2 | Calibration (masters) is implicit inside Process; no dedicated calibration/co step with master generation and review. | pipeline auto-discovers calibration (`_discover_calibration`) |
| G3 | Cosmetic/CR is a single fixed sigma=8 hot-pixel pass; no user-controllable step with preview/estimate. | `pipeline.py` `cosmetic_correction(..., sigma=8.0)` |
| G4 | No **step-aware sequence table**: current table lacks quality-based sorting, include/exclude checkbox, rejection/registration columns, per-frame status for each stage. | DSS/Siril frame list |
| G5 | No **normalization as an explicit step**; no per-frame normalization statistics cache (.seq-analog). | Siril normalisation tab |
| G6 | Rejection options not exposed (fixed sigma-clip σ=4, no winsorized/IKSS, no weighting, no rejection maps). | `pipeline.py` `sigma_clip` σ=4.0 |
| G7 | No **settings presets** (DSS Recommended, Siril scripts) and no one-click AI-config → applied-state feedback (AI suggestion is read-only text). | ProcessingPanel |
| G8 | No histogram overlay on preview; histogram is a separate dock panel; no live μ/Med/σ readout; no autostretch target-background control. | HistogramPanel |
| G9 | No checkpoint persistence: on close, all loaded files/params/progress are lost; no resume. | no save/load anywhere |
| G10 | Error surfacing is status-bar-toast + log only; no per-step inline validation warnings (e.g. "0 lights", "no flats but darks set"). | `statusBar().showMessage` |
| G11 | No cross-step navigation (Siril "Go to stacking tab") nor step completion indicators (✓ / ⚠). | WorkflowPanel |
| G12 | Double progress reporting (right-panel bar + status bar) without stage list; unknown overall ETA. | ProcessingPanel/DSS progress dialog |

## 4. Target layout (numbered-step wizard)

```
┌────────────────────────────────────────────────────────────────────────────┐
│ Menu bar: File | Workflow | Tools | View | Help                             │
├───────────────┬──────────────────────────────────────────────┬─────────────┤
│ WORKFLOW (L) │  CONTEXTUAL SETTINGS (center-right, step-scoped) │  SEQUENCE  │
│ 1 Open/Add  │  ← only the active step's controls appear here   │  TABLE (R) │
│ 2 Calibration│  (header: step name, description, validation    │  [checkbox] │
│ 3 Cosmetic/CR│   warnings)                                     │  file name  │
│ 4 Registration│                                              │  FWHM/HFR  │
│ 5 Normalize  │                                              │  score      │
│ 6 Stack      │  ┌──────────────────────────────────────────┐ │  ΔX/ΔY     │
│ 7 Stars      │  │ PREVIEW / HISTOGRAM OVERLAY (bottom -)  │ │  status     │
│ 8 Post-process│ │ (stretch, histogram overlay Ctrl+H,       │ │  included?  │
│ 9 Export/Prev │ │  live per-step preview)                   │ │  …sortable │
│───────────────│  └──────────────────────────────────────────┘ │             │
│ ✓ step states │  Status bar: stage + progress bar + ETA + GPU │             │
│ Presets / AI │  (non-blocking workers; Stop always available) │             │
└───────────────┴──────────────────────────────────────────────┴─────────────┘
```

- Reuses the existing dock architecture: left dock = rewritten `WorkflowPanel`; right dock = central **StepSettingsStack** (QStackedWidget, one page per step) + SequenceTable; center-bottom = Preview + histogram overlay; bottom = Log + status bar.
- All heavy ops keep the existing QThread worker pattern; UI stays responsive.

## 5. Steps 1..9 — detailed spec

### Step 1 · Open/Add frames
- Controls: Add folder / Add files / Add a list.txt; quality assessment toggle (auto-run) with progress; camera/CFA profile (auto-detected `detect_cfa_pattern`, overridable); tile-memory indicator.
- Defaults: auto-detect CFA; auto quality scoring on load; tile size from `adaptive_config` (`tile_mb`).
- Debounce: none (immediate).
- Live preview: first frame auto-loaded into preview (current behavior) with auto-stretch (target background 0.25).
- Validation warnings: "0 light frames" blocks all downstream steps; mixed sizes exposure times warn; non-FITS ignored with count.
- On completion: mark step 1 ✓ enabled step 2/4/6.

### Step 2 · Calibration masters (Siril F3 analog)
- Controls: for each master type (Dark, Flat, Dark-flat, Bias/Offset): toggle + file path pickers (or "generate from sequence" section); master generation options — median method (default), sigma rejection off; flat normalization (auto-evaluate default); dark optimization (on).
- Defaults: dark master on/off auto-suggested from folder contents; normalize flats = multiplicative ("flat frames"); darks no normalization.
- Validation: if darks enabled but none found → inline warning; if flat enabled w/o darks in a light stack warning not blocking; exposure-time matching (within tolerance) between lights and darks/flats.
- Debounce: master settings changes mark existing calibration results stale (no recompute until step run).

### Step 3 · Cosmetic / cosmic-ray (Siril cosmetic correction)
- Controls: enable; hot-pixel sigma, cold-pixel sigma (spinners); "Estimate" button → runs detection on the reference/first frame and reports detected pixel counts (Siril pattern); preview overlay showing detected pixels on the preview image.
- Defaults: hot σ=8.0 (current pipeline default), cold disabled; warm_fraction current default.
- Live preview: after Estimate, detected-pixel mask overlaid on preview.

### Step 4 · Registration (Siril F4 analog)
- Controls: method (translation / rigid / homography / global-star + RANSAC — current `--registration-model` + catalog option); reference frame picker (auto "best" via 2-pass-style selection); registration channel; max stars fitted (default 2000); star detection threshold; output options (resample interpolation, crop-to-union).
- Defaults: translation for speed; auto reference = highest-quality frame (computable from step-1 scores).
- Debounce: 800 ms after parameter change → recompute registration preview on a single frame (thumbnail-scale) — non-blocking.
- Validation: needs ≥1 light; if star-based method, warn if median stars/frame < 10.

### Step 5 · Normalize
- Controls: method combo (None / Additive / Multiplicative / **Additive + Scaling (default)** / Multiplicative + Scaling); estimator (IKSS default, faster median/MAD toggle); "Recompute" force-cache; per-frame normalization factors table (in sequence table or small side view).
- Defaults: Additive + Scaling, IKSS; cache results (like Siril `.seq`) so re-stacking doesn't recompute.
- Debounce: 800 ms.

### Step 6 · Stack method + rejection
- Controls: method combo (Average w/ rejection default, Median for masters, Pixel Max for startrails, Sum); pixel-rejection method (**Winsorized σ default**, Sigma, MAD, Median Sigma, GESD, Percentile, Linear Fit); **σ low / σ high spinners (defaults 3.0 / 3.0)**; weighting (Number of stars default? or Noise — plan default Noise if available, else wFWHM; make combo with default according to registration type); create rejection maps (default on for diagnostics) + merge L+H; image-rejection filter (FWHM/wFWHM/roundness/background/nb-stars/quality; % or k-σ, default: include all included frames); output name + overwrite; output normalization (off for masters), RGB equalization (on), maximize framing (on), force 32-bit (on).
- Live preview: after a first stack, show rejection map thumbnail + "N frames rejected" stats; histogram overlay of stack.
- Validation: warn if rejection method/weight needs registration data (e.g. wFWHM) and step 4 hasn't run; warn if exposure mixing.

### Step 7 · Star recovery / removal
- Controls: starless/star-removal toggle (existing `starless` preview path), star mask threshold, star size scaler, protect-stars-on-rejection (applies mask to rejection), CFG-free.
- Defaults: off; if on — threshold mid-point, scale 1.0.
- Debounce: 800 ms; live preview of starless result.

### Step 8 · Post-process
- Controls (existing PostProcessPanel mostly reused): background/gradient removal (mode), color calibration (method: auto/gray-world/sRGB target; **sRGB output on**), stretch (MTF auto default — target background 0.25 slider), SCNR, denoise (ONNX toggle), CLAHE (preview-only), final bitdepth.
- Defaults: MTF auto stretch, sRGB, denoise off.
- Live preview: sliders re-render preview (existing `preview_requested`), FITS untouched until Run.
- Debounce: 400 ms slider → preview render (throttle via QTimer).

### Step 9 · Export / preview
- Controls: file format (FITS/JPG/PNG), embed stretched preview vs linear data warning, export path, overwrite; snapshot-to-clipboard; plate-solve/annotate export (existing tools).
- Defaults: FITS (32-bit) + JPG preview sidecar; sRGB profile metadata.
- Validation: warn if exporting stretched-only without saving linear master.

## 6. Cross-cutting design

**Step state machine** (drives everything):
- Each step has state: `inactive → ready → running → done(✓) / failed(✗) / warning(⚠)`. Steps are enabled only when dependencies satisfied (G1). A "Run" button per step (or workflow-wide Run-to-step). Persistent progress: done steps stay ✓; changing upstream settings invalidates downstream (dirty markers).
- Palette: ✓ green, ⚠ amber, ✗ red, running spinner. Model in a small `WorkflowState` dataclass; reuse existing `set_status(text, frac)`.

**Sequence table columns** (G4 — replaces today's 6-col fix):
`☑ Sel | File | Type (L/D/F/B) | FWHM | HFR | Score (0-100) | Stars | ΔX | ΔY | Status (per-step)` — sortable on every numeric column; Space toggles row check; reference row highlighted; group filter tabs (All/Lights/Darks/Flats/Bias). Quality metrics from `QualityWorker` (score/fwhm/snr/stars already computed — just add columns).

**Settings presets** (G7):
- Preset bar at top of step 6 and 8: defaults (plan), fast (σ=2.5, no maps, no weighting), deep (GESD, maps on), AI-recommended (fills from `AutoConfigWorker`/agent and marks which values are AI-set — a diff instead of a text blob).
- Presets are JSON files under user config; "Load/Save" like DSS.

**Error surfacing** (G10):
- Replace exclusive reliance on toasts: per-step validation panel (list of warnings/errors with severity icons), step buttons reflect blocked state with tooltip reason; failures from workers → rich dialog with short message + log excerpt + "copy" button; always keep the existing log dock writing the full trace.

**Non-blocking workers** (G12):
- Keep QThread pattern; add a central `JobManager` (queue + dedupe) so a step re-run kills/stops prior worker cleanly (workers already have stop request); single progress bar in status = with substage text + ETA (frames done/total is available from `progress` signals).
- Global **Stop** always visible (status bar / step 6). Never block the UI thread: all `run()` bodies already call pipeline functions; ensure `_collect()` reads are cheap.

**Checkpoint persist** (G9):
- Session file next to the sequence list (Siril `.seq` analog): `workspace.json` — loaded files, include flags, per-step params, computed quality/registration cache digests, step states. Auto-save on state change (debounced 1 s); "Resume last session" on launch; explicit Save/Open Session in File menu. Keeps the `.seq`-like caching benefit: re-stacking after rejection change is fast.

**PySide6 implementation notes**:
- `QStackedWidget` per step settings; `QTabWidget` only for non-workflow tools (Optics QA, Log).
- `QTableWidget` → `QTableView` + `QSortFilterProxyModel` for the sequence table (sorting needed).
- Histogram overlay = paint in `ImageView.drawBackground` from binned linear array (already have `get_linear_array`); re-render on zoom change is optional (bin to view).
- Debounce helper: `QTimer` single-shot pattern per control.
- All new workers reuse the existing `Signal` API; no new threading primitive.
- Keep matplotlib histogram panel as a second view (toggle), not replacement.

## 7. Defaults summary (single source of truth)

| Parameter | Default |
|---|---|
| Rejection method | Winsorized σ |
| σ low / σ high | 3.0 / 3.0 |
| Normalization | Additive + Scaling (IKSS) |
| Weighting | Noise (fallback wFWHM if no stats) |
| Registration | translation, auto-best reference |
| Stretch | MTF auto (target background 0.25) |
| Output color | sRGB |
| Rejection maps | on (L+H merged) |
| Output | 32-bit FITS + JPG preview |
| Autostretch preview | shared-luminance, channel-linking on |

Note: current `pipeline.py` defaults (sigma_clip σ=4, no normalization step exposed) remain for CLI; the wizard passes explicit step values (keep `PipelineConfig` fields — add `rejection_method`, `sigma_low/high`, `weighting`, `normalization`).
