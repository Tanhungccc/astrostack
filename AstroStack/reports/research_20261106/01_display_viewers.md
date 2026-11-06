# How other applications open FITS files and display them on screen

Research digest, 2026-11-06. Goal: answer "how do other apps open+render FITS"
and compare against AstroStack's current GUI preview chain (`src/astrostack/gui/main_window.py`,
`src/astrostack/preview.py`, `src/astrostack/stretch.py`, `src/astrostack/export.py`,
`src/astrostack/gui/post_worker.py`, `src/astrostack/fits_io.py`).

Sources: official docs / source where fetched (URLs inline). Siril findings are from the
vendored source in this repo (`siril-master/`). ASIFitsView is public-info only.

---

## 1. Viewer comparison

| Viewer | Parsing / file path | Transfer functions (screen stretch) | Interactivity | Performance tricks | Color |
|---|---|---|---|---|---|
| **SAOImage DS9** (docs: ds9.si.edu/doc/ref/command.html, how.html, rgb/index.html) | cfitsio; handles BITPIX 8/16/32/64 int + float, standard BZERO/BSCALE (unsigned 16-bit via BZERO=32768), NaN/blank values; WCS display. No built-in Bayer debayer. | Scale functions: `linear, log (exp <value>), pow, sqrt, squared, asinh, sinh, histequ`; scale mode: `minmax \| <n>% \| zscale \| zmax`; low/high clip limits; zscale params (contrast/sample/line); `-scale match / lock` (link scaling across frames); contrast/bias per color map. | Pan/zoom (`zoom in/out/to fit/to 1`), multiple frames w/ tiling/grid, RGB frames (3 layers), layer blending, regions, blink-style frame cycling. | "Large files" documented (clip via command line/scale dialog); pyramids/tiles historically; optional OpenGL/X11 backends; fast redraw. | Per-cmap contrast/bias (gamma-like); `-cmap load/invert`; RGB/HLS/HSV channels (`-red -green -blue -hue -lightness -saturation -value`); per-frame scales in RGB with "Lock" to apply one setting to all frames; colorbars. No ICC/sRGB pipeline. |
| **QFitsView** (MPE, Qt; mpe.mpg.de/~ott/QFitsView) | FITS via DPUSER/QFITS library; 64-bit builds Win/Linux/macOS; version 4.3 (2025-03). | Auto-scale and manual min/max cuts (documented at high level only). | Mouse zoom/pan, pixel readout, RGB combination of three images. | Lightweight; full-frame redraw (no tiling documented). | RGB planes; adjustable mixing. |
| **Siril** (vendored source: `siril-master/src/io/image_format_fits.c`, `gui-gtk4/image_display.c`, `callbacks.c`, `histogram.c`) | cfitsio; internal float conversion; unsigned 16-bit by adding 2^15; real BSCALE/BZERO (non-integer) physical scaling read as float and rescaled to [0,1] (image-wide min/max); BITPIX 8..64; NaN tolerated at display | STF "AutoStretch" display mode (cached params, auto-refresh toggle, target-background slider, 16-bit LUT by default, HD remap → deeper LUT for float images); histogram dialog stretches: GHT (Generalized Hyperbolic — STF-like), MTF (midtone), asinh/linear/log, Payne colour-stretch models (independent / human-luminance / even-luminance / saturation); ICC profiles. | Zoom/pan, fit, 100% preview, histogram panel with draggable cuts, blink/toggle-original, sequence handling. | **GPU texture tiles** (GSK/OpenGL-Vulkan): 2048² tiles with mipmaps (mip level k averages 2^k source px; guard bands), lazy full-image proxy tex at 2048 for zoom-out, per-channel LUT (x3 for RGB) + ICC rebuild kept off-thread, stale-texture keep during slider drags, redraw suppression during processing. | Per-channel LUTs, ICC color profile application, channel-linked or independent stretch. |
| **ASIFitsView** (ZWO, public info only) | No public spec; ZWO software pages list ASI Studio (stacking/processing/imaging) and per-camera tools; ASIFitsView is a FITS viewer component with basic display control. Internal parsing not public. | Advertised basic stretch/display controls (no public detail). | Zoom/pan, frame browsing. | Unknown. | Unknown. |
| **astropy** (docs.astropy.org/en/stable/visualization/) | `astropy.io.fits` (cfitsio backend) handles BITPIX, BZERO/BSCALE, unsigned 16-bit, NaN. Library, not a viewer. | Intervals: `MinMaxInterval, PercentileInterval, AsymmetricPercentileInterval, ZScaleInterval (IRAF zscale), ManualInterval`; stretches: `LinearStretch, SqrtStretch, PowerStretch, LogStretch, AsinhStretch, SinhStretch, HistEqStretch, ContrastBiasStretch`; composable with `+` (`stretch + interval`); `ImageNormalize` wraps both into a Matplotlib normalization (data → interval → stretch → colormap). | n/a (library). | n/a. | Colormap-agnostic (Matplotlib norm). |
| **jdaviz** (jdaviz.readthedocs.io) | astropy-based data loaders; image viewers for 2D + cube slicing. | Viewer-level stretch presets (linear/log/sqrt/asinh class) and colormaps (docs describe "Plot Options"/stretch settings; presets in UI). | Zoom/pan, cube slice animation, linked viewers (image+histogram+spectrum). | Matplotlib/bqplot-rendered; no GPU tiling. | Colormap selection; RGB composites limited. |
| **ImageJ/Fiji FITS** (imagej.net; FITS plugin) | Java FITS via nom-tam-fits (FITS_Reader plugin); honors BITPIX and BZERO/BSCALE incl. unsigned 16-bit, NaN; exposes data to ImageJ processors (byte/short/int/float). | Standard ImageJ display ops: autoscale (min/max), window/level, gamma, pseudo-color LUTs, stack "Display Range". | Pan/zoom, virtual stacks for large files, planes. | Virtual stacks / lazy planes for huge files. | LUT tables, composite RGB. |
| **Aladin / Aladin Lite** (aladin.cds.unistra.fr; github cds-astro/aladin-lite) | Desktop Java app + web Lite; Lite parses FITS with Rust `fitsrs`; overlay WCS via `mapproj`/HEALPix. | Aladin desktop color tool: auto stretch, logarithmic stretch, gamma + saturation sliders, colormaps. Lite: colormap + stretch params (basic). | Smooth zoom/pan on sky, pixel grid readout, catalog overlays. | **HiPS multi-resolution pyramid tiling** (pre-generated tiles; browser renders tiles, not full image). | Colormaps, gamma/saturation sliders. |

---

## 2. AstroStack's current preview chain

Files (all in `D:\tapcode\AstroStack`):

- `src/astrostack/gui/main_window.py` — GUI host; `PreviewPanel` (line 1154), `ImageView(QGraphicsView)` (line 106), `HistogramPanel` (line 1842).
- `src/astrostack/preview.py` — Qt-free core: `prepare_display_image` (121), `render_display_uint8` (152), `_fits_to_display_array` (527), `_load_fits_preview` (581), `create_preview` (CLI, 374).
- `src/astrostack/stretch.py` — `color_preserving_stretch` (189), `ghs_curve` (120), `asinh_curve` (140), `mtf_curve` (149), `background_neutralization` (79).
- `src/astrostack/gui/post_worker.py` — `preview_postprocessed` (16): optional background-model + CLAHE preview then same display chain.
- `src/astrostack/export.py` — JPG/PNG export chain (`stretch_to_8bit`, `save_jpg_preview`, `photo_export`).

### 2.1 Parse path (FITS → float32)

1. `fits.open(path, memmap=False)` — **full-file read** via astropy; first HDU with data wins (`_load_fits_preview` 595-610). BZERO/BSCALE and unsigned 16-bit are handled by astropy defaults (integer offsets applied; dtype preserved: 8/16/32/64-bit int, 32/64-bit float).
2. `prepare_display_image` (preview.py 121): if 2-D, `detect_cfa_pattern(header, override, shape)` (fits_io.py 125) reads `BAYERPAT`/`COLORTYP` + offset keywords `XBAYROFF/YBAYROFF`, `BAYOFFX/BAYOFFY`, `BAYER_XOFFSET/YOFFSET`, and `ROWORDER` bottom-up flip — defaults to RGGB only when offsets exist without pattern; no guessing from camera name. Then `debayer_any_pattern` → RGB.
3. `normalize_image_layout` → mono `(H,W)` or RGB `(H,W,3)` float32 (channels-last).
4. Downsampling: if `max(H,W) > 2048`, naive stride sampling `data[::step,::step]` (aliasing; not area-averaged).

### 2.2 Stretch (float32 → uint8) — `render_display_uint8`

Order: per-channel sky pedestal subtraction (median of ≤25th-percentile pixels) → `background_neutralization` (per-channel sky mode-of-hump, clip at 0; `calibrate_color=True` unless palette-mapped, `fits_palette` reads PALETTE keyword) → black-point clip (percentile 0.5–99.9 range scaled by slider; default 0) → SCNR (blend G toward min(R,B), slider 0–1) → optional starless (morphological white top-hat + inpaint, blended by strength) → stretch:

- `ghs` (default): GHS curve `S(x)=(asinh(D(x-SP))-asinh(D(0-SP)))/(asinh(D(1-SP))-asinh(D(0-SP)))`, evaluated on luminance; per-pixel gain `K=S(L)/L` multiplies R,G,B (color-ratio preservation). `SP` auto from `_auto_sp` (3rd/99.9th percentiles of luminance, median position clipped 0.01–0.5); `D` slider (default 5).
- `asinh`: luminance-shared factor `arcsinh(q·L)/(q·L)` applied as multiplicative gain (note: this variant differs from classic `arcsinh(q·x)/arcsinh(q)` used in `_fits_to_display_array` and `photo_export`).
- `mtf`: midtone curve with fixed `mid=0.12` (no user control in GUI).
- `linear`/legacy `_fits_to_display_array`: percentile 5/99.5 limits + optional negative shift.
- NaN/Inf → 0/1 via `np.nan_to_num` only at final uint8 quantization.
- **No sRGB/gamma encoding step**: the uint8 is written straight into a QImage as sRGB-ish display bytes; no color profile, no gamma slider, no dithering.

### 2.3 Desktop image build + interactivity

- `_array_to_qimage` (main_window.py 91): 2-D → `QImage.Format_Grayscale8`; 3ch → `Format_RGB888`, copying buffer (`img.copy()`).
- `ImageView.set_array` (166): QPixmap → `QGraphicsScene` → `fitInView(sceneRect, KeepAspectRatio)` (fit-to-window), zoom=1.0; wheel zoom ×1.25/×0.8 anchored under mouse; drag pan (`ScrollHandDrag`); `reset_zoom` re-fits. **No 100% (1:1) button** — 100% is the arbitrary "fit" zoom.
- Rendering is a single full-resolution-on-disk→2048 pixmap; raster smooth scaling by Qt. No tiles, no mipmaps, no GPU textures, no partial redraw.
- `PreviewPanel._render` (1393) runs **synchronously on the GUI thread**: every slider change re-opens the FITS, re-debayers, re-stretches (debounced 180 ms). `get_linear_array` (1353) re-opens the file a second time for the histogram.
- Histogram (`HistogramPanel`, 1842): matplotlib FigureCanvasQTAgg, log-y, computes on linear data (pre-stretch), passive (no draggable cuts; black point is a separate slider).
- WCS: read for annotations (`_wcs_for_current`, 1499) and overlays (circles/labels); no WCS pixel-grid display, no coordinate readout on hover.

### 2.4 What the current chain lacks vs the apps above (summary)

1. No zscale/zmax/% interval modes in GUI (ZScaleInterval only in CLI `create_preview`).
2. No log/sqrt/pow/histequ transfer functions; no gamma; no invert; no colormaps (mono always grayscale).
3. No 100% view; no proper 1:1; fit is the only "reset".
4. No blink/sequence/multi-frame support (one FITS per preview).
5. No channel link/unlink (per-channel limits) — everything is a single global curve; DS9/Siril allow per-channel.
6. No LUT caching / deferred re-stretch — every knob change re-reads the file on the UI thread.
7. No pyramid/tile/GPU rendering; full 2048² (or whole file) buffers recreated per render.
8. No sRGB/ICC color management; saturation not adjustable in preview.
9. No mouse pixel readout (value/WCS coordinates).
10. No layer/multicolor overlays; histogram not interactive.

---

## 3. Recommended display-engine architecture for AstroStack

```
FITS file ──► Parse (astropy, memmap+tile reads; BZERO/BSCALE default;
               CFA detect → debayer; NaN mask) ──► float32 linear (H,W[,3])
      │
      ▼
[Display state]  stretch kind {ghs|asinh|mtf|zscale|histeq|linear|log|sqrt}
                  params (D, q, midtones, SP, black, white%)
                  per-channel {linked|independent} limits
                  SCNR, starless, gamma, invert, colormap(mono), palette
      │
      ▼
[Stretch engine]  Compute LUT/curve once per parameter set (cache keyed by
                  params + data hash).  Map luminance (linked) or per-channel.
                  Quantize to uint8 (with sRGB/gamma optional table).
      │
      ▼
[Render layer]    QImage (RGB888 / Grayscale8; or ARGB for colormap).
                  View maintains per-zoom mip levels (area-averaged
                  downsampling, e.g. 2048→1024→512…), tile budget, and
                  scroll/zoom transforms.  Fit-to-window default;
                  100% (1:1) button; wheel zoom; pan.
      │
      ▼
[Interactions]    Debounced re-render off-thread (QThread/QRunnable);
                  LUT cache invalidated only on parameter change;
                  pixel readout (value via WCS); blink/sequence across
                  cached preview thumbnails.
```

Design reasoning

1. **Keep the existing two-stage philosophy** (linear float32 → display stretch → uint8). It is already correct and testable headless (`preview.py` is Qt-free); don't throw it away.
2. **Move stretch off the UI thread + add a LUT cache.** Today every slider move re-reads the FITS file (`_load_fits_preview`), re-debayers, and re-stretches on the GUI thread. Cache: (a) the processed float32 linear array once per file/CFA config; (b) the parametric curve (or per-pixel gain map) keyed by (stretch kind, params, data fingerprint); only re-apply on parameter change. This is the single biggest responsiveness win.
3. **Use area-averaged downsampling, not stride sampling**, for the preview (debayered full-res → block-average). Keep the 2048 cap for interactive work but render at *display resolution* (fit size), not at a fixed 2048; zoom-in can re-render at higher resolution from the cached float32.
4. **Add the missing transfer functions cheaply** — zscale (astropy `ZScaleInterval` already a dependency), `histeq`, log/sqrt, gamma, invert; all are 1-D curves on the same pipeline. A "black/white" percentile pair (0.5–99.5 defaults) mirrors DS9's minmax/n% mode.
5. **Channel link/unlink**: implement `linked=True` (current shared-luminance behavior — the color-preservation default) vs `linked=False` with per-channel upper/lower limits — like DS9 RGB Lock. Keep shared-luminance as default to avoid color casts (AGENTS.md gotcha).
6. **sRGB/gamma**: encode the final uint8 through an sRGB transfer (or a gamma slider default ~2.2) so screen output matches expectation; QImage RGB888 then represents sRGB values. No raw/gamma-free path today.
7. **Interactivity**: add explicit 100% (1:1) and Fit buttons; pixel/WCS hover readout; make the histogram panel interactive (draggable black/white + stretch curve overlay) instead of passive matplotlib.
8. **Performance ceiling**: DS9/Siril show the endgame — tiled GPU textures with mipmaps (Siril's 2048² tiles + lazy proxy at 2048) so 100% zoom on large mosaics stays smooth. That is a v2 goal; for now the cached float32 + display-resolution rendering + off-thread re-stretch removes the practical pain.
9. **Keep Qt (no OpenGL dependency)**: QImage/QPixmap raster path is adequate for ≤2048 px; defer GPU textures until needed.

### Concrete first-step plan

- Refactor `preview.py` into: (1) `DisplayImage` cache object per path (float32 linear, CFA-aware, mip levels); (2) `stretch_display(linear, params) -> uint8` pure function (already exists as `render_display_uint8` — extend with zscale/histeq/gamma/invert/per-channel limits); (3) `QImage` builder unchanged.
- `PreviewPanel._render` → move to `QThread`/`QRunnable`, keep 180 ms debounce, invalidate cache on param change only.
- Add `100%` button (`view.resetTransform(); view.centerOn(...)`), `zscale` stretch option reusing `ZScaleInterval` (already imported in `create_preview`), gamma + invert checkboxes, mono colormap combo.
- Extend `_display_knobs` and `_reset_display` defaults accordingly; keep FITS untouched (display-only) invariant.
