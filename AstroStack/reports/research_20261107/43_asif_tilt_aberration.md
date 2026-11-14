# 43 — ASIFitsView 1.22 Tilt Detection + Aberration Detection (reverse-engineered)

Date: 2026-11-07 · Researcher: AI-researcher #3 · Method: REA/Ghidra static decompilation
Target: `D:\ASIStudio\ASIFitsView.exe` sha256 `c9848e26a85c003433f61c5568b3ecfe1102410dd189172b75e125b416f9f4c2` (Qt 5.15, OpenCV, stripped; PDB referenced but absent).
All addresses are Ghidra image-base VAs (PE preferred base 0x140000000). Read-only session; nothing in D:\ASIStudio modified.

---

## 1. Architecture map (all decompiled-verified)

| Role | Class / function | Address |
|---|---|---|
| Stacking worker (emits analysis signals) | `AlgorithmData` (RTTI-named; ctor `FUN_140058f90`, vftable `0x1400a7ab8`, 21 meta-methods) | 0x140058f90 |
| Qt coordinator | `CMainDataProc` (ctor `FUN_140060ee0`; vftable RTTI-named) | 0x140060ee0 |
| Star detect + tilt + star-size core | `AlgorithmData::analyzeFrame` = `FUN_14005b510` | 0x14005b510 |
| Detector pre-process (blur, σ threshold) | `FUN_140057cc0` | 0x140057cc0 |
| Star list build + size filter | `FUN_140056ac0` (record class "Edge", stride 48 B) | 0x140056ac0 |
| Sort stars by size | `FUN_14004e990` (introsort, key = float[7] = size) | 0x14004e990 |
| Zone statistic (top-75% mean) | `FUN_14005af30(0.25, buf, 1, n)` | 0x14005af30 |
| Tilt arrow-tip geometry | `FUN_14005c150` | 0x14005c150 |
| Post-stack dispatcher (green-channel prep) | `CMainDataProc::FUN_140063a40` | 0x140063a40 |
| Signals | `toTellTilt(QVector<QPoint>, QVector<float>)`, `toTellStarSizeList(QVector<QPoint>, QVector<float>, QVector<float>)`, `toTellShowStarSizeMean(double)` | connected in FUN_140060ee0 |
| Aberration dialog | `UIAberrationDialog` (ctor `FUN_1400367d0`, vftable 0x1400a3670) | 0x1400367d0 |
| Aberration cell extractor | `FUN_1400370c0` | 0x1400370c0 |
| QQuickImageProvider | `AberrationImageProvider` (requestImage `FUN_140036b60`, vftable 0x1400a3a38, COL 0x140141b18) | 0x140036b60 |
| Aberration button handler (MainWindow) | `FUN_140040880` | 0x140040880 |

Key strings (addresses): `toTellTilt` 0x140092d07/0x140098ef1, signature `2toTellTilt(QVector<QPoint>, QVector<float>)` 0x1400a5aa0, `bisTilt` 0x14008ff91/0x1400930c1, `on_pushButton_Tilt_clicked` 0x1400902cc, `TiltDectEnableButton/DisabledButton` 0x1400a6698/0x1400a66b0, `Enable/Disable tilt detection` 0x1400a6838/0x1400a6820, `clickSensorTiltDetection` (settings key) 0x14013ea60, `find star num : ` 0x1400a7b20. Embedded QML `AberrationGrid.qml` at 0x1400bece4 (3x3 Grid, Repeater model 9, `image://aberration/<index>?v=<aberrationRefreshKey>`, fillMode Stretch).

---

## 2. Tilt detection algorithm (pseudocode, decompiled-verified)

Trigger: after a stack finishes, `CMainDataProc::FUN_140063a40` runs when the user toggles
Star-Size (+0x2f0) and/or Tilt (+0x2f1). Input = stacked frame, 16-bit; if color it is
debayered (`cv::cvtColor` Bayer→BGR per BayerPattern) and split; analysis runs on the
**green channel plane** (channel index 1 of the interleaved result when already debayered;
first Mat of `cv::split` output otherwise; mono passes raw). A 5th arg `100` is passed
(decompiled-verified, semantic inferred: per-frame analysis cap/flag, unused inside FUN_14005b510).

```
FUN_14005b510(this, uint16 *data, int W, int H, ?, bool doStarSize, bool doTilt):

  # ---- detection pre-process (FUN_140057cc0) ----
  A = copy(data) as CV_16U Mat(H, W)
  cv::GaussianBlur(A, A, Size(3,3))
  mu  = mean(A over all pixels)
  sd  = sqrt( sum((A-mu)^2) / (N-1) )          # population over full frame
  threshold = round(mu + 3.0 * sd)             # ctx->thresh (int16), 3-sigma above sky
  stars = segment/measure(A, threshold)        # FUN_140056cb0; internals not decompiled
  sort stars (FUN_140056180)

  # ---- record filter (FUN_140056ac0) ----
  Edge record (48 B, 12 floats): f[2]=x, f[3]=y, f[6]=sizeA, f[7]=sizeB
  keep stars with 1.5 <= sizeB < 30.0          # pixel units (tooltip: "HFD(pixel scale)")
  sort ascending by sizeB (FUN_14004e990)
  log(cout) "find star num : " << n

  # ---- TILT branch (doTilt) ----
  if n < 21:  emit toTellTilt(empty QPoints, empty floats); return
  cx=W/2; cy=H/2; halfDiag=sqrt(cx^2+cy^2)
  6 buckets (arrays of sizeB):
    TL: x<cx and y<cy | TR: x>cx and y<cy | BL: x<cx and y>cy | BR: x>cx and y>cy   (4 quadrants)
    CENTER: r < 0.25*halfDiag            (r = dist from center)
    OUTER:  r > 0.75*halfDiag            (sorted, but never reduced -> vestigial, see §5)
  if ANY of {TL,TR,BL,BR,CENTER} is empty: emit toTellTilt(empty, empty); return
  sort each bucket ascending
  q_Z = FUN_14005af30(0.25, bucket_Z, 1, n_Z)
        # = incremental mean over sorted[floor(0.25*n) .. n-1]
        # = MEAN OF THE TOP 75% of zone star sizes (drops the smallest 25%)
  q̄ = (qTL+qTR+qBL+qBR)/4
  R = 0.25 * sqrt(W^2 + H^2)                  # quarter of FULL diagonal
  for each corner k, angle θk: TL=315°, TR=45°, BL=225°, BR=135°:
      d_k = (1 + (q_k - q̄)/q̄) * R
      tip_k = ( round(cx + sin(θk)*d_k), round(H/2 - cos(θk)*d_k) )   # y grows downward
  emit toTellTilt(QVector{tip_TL,tip_TR,tip_BL,tip_BR},
                  QVector{qTL, qTR, qBL, qBR, qCENTER})    # pixel units

  # ---- STAR-SIZE branch (doStarSize) ----
  if 20 < n < 81:  erase smallest 10%, erase largest 10%      # FUN_14005b420 = vector erase (inferred)
  elif n >= 81:    erase smallest 10%, erase largest 30%
  else (n<=20):    no trim
  for each remaining star:
      points.push_back(QPoint(x, y)); va.push_back(sizeA * 3.0); vb.push_back(sizeB)
      sum += sizeB
  emit toTellStarSizeList(points, va, vb)
  emit toTellShowStarSizeMean(n>0 ? sum/n : 0.0)               # mean HFD, pixels (double)
```

### Interpretation / units
- Zone metric `q_Z` is a robust star-size in **pixels of the stacked, unbinned sensor grid**.
  Larger q in one quadrant ⇒ stars bigger there ⇒ sensor plane farther from the focal
  plane there (classic sensor-tilt signature). No arcmin conversion exists anywhere in the
  binary — the tilt is purely a pixel-space relative display (decompiled-verified: no plate
  solve / pixel-scale math in the chain).
- The "tilt vector" is not a plane fit; it is the 4 corner relative deviations rendered as
  arrow tips. A plane fit can be recovered from the 5 floats: fit plane
  `q(x,y) = a + b·x + c·y` through (corner centers of the 4 quadrant point sets) + center.
- Mean-q: `(1+(q_k−q̄)/q̄)` ⇒ a corner whose size is +10% above mean puts its tip at
  1.10·R along its diagonal. Perfect focus/flat sensor ⇒ all tips on a circle of radius R.

---

## 3. Aberration detection (decompiled-verified — it is a visual tool, no classifier)

`MainWindow::FUN_140040880` (Aberration toolbar button, tooltip "Aberration detection",
icon `:/ui/icons/nightmode/aberration.png`):
1. If dialog already visible → close (toggle behavior).
2. Grab the **currently displayed QPixmap** (post screen-stretch) via `FUN_140024070`.
3. If null → QMessageBox "No image is currently displayed." Else:
   - lazily `new UIAberrationDialog` (0x168 bytes; ctor FUN_1400367d0):
     owns 9 QPixmap at +0x38, `AberrationImageProvider*` at +0x158 (0x130 B = header + 9×QPixmap),
     `int aberrationRefreshKey` at +0x160; registers provider name **"aberration"** on the
     QQuickWidget engine; loads `qrc:/ui/qml/AberrationGrid.qml`.
   - `setWindowTitle(QFileInfo(fileName))`
   - `FUN_140036d80(dialog, pixmap)` → if pixmap non-null → `FUN_1400370c0`:
     ```
     cell = min(W,H) >= 256 ? 256 : clamp(min(W,H)/3, 1, ..)
     xs = [0, (W-cell)/2, W-cell]      ys = [0, (H-cell)/2, H-cell]
     for row 0..2: for col 0..2:
        c = pixmap.copy(xs[col], ys[row], cell, cell)
        dialog->m_pixmaps[row*3+col] = c;  provider->m_pixmaps[row*3+col] = c
     aberrationRefreshKey++;  setContextProperty("aberrationRefreshKey", key)
     ```
   - `resize(dialog, 804, 804)`; show/raise/activate.
4. `AberrationImageProvider::requestImage(id, size, requested)` (FUN_140036b60):
   `index = id.section('?',0,0).toInt()`; invalid or >8 → null QPixmap; else return
   `m_pixmaps[index]`, scaled only if requestedSize non-empty.

**Rendering:** each cell is the raw 3×3 spatial crop (corners, edge midpoints, center)
stretched to a square. There is NO star detection, NO coma/curvature classification, NO
heat overlay in the binary — the user compares star shapes across the 9 cells by eye
(coma = asymmetric stars, field curvature/tilt = size trend across the grid). The only
algorithmic content is the crop geometry above.

---

## 4. UI inputs/outputs

| Input | Meaning | Source |
|---|---|---|
| Toolbar toggles "Enable tilt detection" / Star Detection(HFD) | persist as settings keys `clickSensorTiltDetection` (0x14013ea60 table) → CMainDataProc +0x2f1 / +0x2f0 | theme/slot funcs |
| Stacked 16-bit result | analysis input (green channel) | CMainDataProc dispatcher |
| Currently displayed pixmap | aberration 3×3 crop input | FUN_140024070 |

| Output | Units | Consumer |
|---|---|---|
| `toTellTilt(QVector<QPoint> tips[4], QVector<float> q[5])` | screen px tips; q = HFD px | MainWindow slot → draws 4 diagonal arrow tips over the view |
| `toTellStarSizeList(QPoint[3] centers, float va[3](=A×3), float vb[3])` | px | MainWindow → draws per-star size circles/labels |
| `toTellShowStarSizeMean(double)` | px (mean sizeB) | status/label |
| `image://aberration/<0..8>` | 9 crops (≤256 px) | QML grid cells |

---

## 5. Confidence ledger

| Claim | Status |
|---|---|
| Class names AlgorithmData / CMainDataProc / UIAberrationDialog / AberrationImageProvider / Edge | decompiled-verified (RTTI vftables) |
| Signal signatures incl. `toTellTilt(QVector<QPoint>, QVector<float>)` | decompiled-verified (moc string + connect) |
| 4-quadrant partition by image center; buckets per-star sizeB | decompiled-verified (branch conditions) |
| CENTER zone = stars with r < 0.25·halfDiag | decompiled-verified |
| OUTER ring (r > 0.75·halfDiag) sorted but never reduced nor emitted | decompiled-verified (dead code; its malloc is overwritten by the QVector copy — apparent leak in ASI code) |
| Zone statistic = mean of top 75% (sorted sizes, skip floor(0.25n) smallest) | decompiled-verified (FUN_14005af30 index math) |
| Min 21 stars for tilt; ≥1 star per zone else empty emit | decompiled-verified |
| Arrow geometry R=diag/4, θ∈{45,135,225,315}, d=R·(1+Δq/q̄), py=H/2−cosθ·d | decompiled-verified (FUN_14005c150, angles are compile-time literals) |
| GaussianBlur 3×3 pre-filter; threshold = mean + 3σ (int16) | decompiled-verified (FUN_140057cc0) |
| Star size accepted window [1.5, 30.0) px; sort key = f[7] | decompiled-verified (FUN_140056ac0/0x14004e990) |
| sizeB = HFD | inferred (tooltip "Enable Star Detection(HFD(pixel scale))"; measurement core FUN_140056cb0 not decompiled) |
| sizeA×3 meaning (second metric) | unknown/inferred (likely FWHM-family; core not decompiled) |
| Trim = erase ranges (10%/10% or 10%/30%) | moderate (FUN_14005b420 read as std::vector::erase; bounds math decompiled-verified) |
| Analysis on green channel of stacked result | decompiled-verified (cvtColor+split, stride-3 pick of channel 1) |
| Aberration = 9 crops, cell=min(256, min(w,h)/3), no classifier | decompiled-verified (FUN_1400370c0) |
| Not decompiled: FUN_140056cb0 (peak segmentation/HFD integration), FUN_140056180, MainWindow tilt/star-size draw slots | residual unknowns |

---

## 6. AstroStack replication plan (Python)

Reuse the HFR/HFD detectors already cataloged in `42_star_size_psf.md` (§ detectors);
ASIFitsView's exact segmenter (FUN_140056cb0) was not recovered, so **do not chase bit-parity
with ASI** — replicate the *report*, not the detector. Proposed module `src/astrostack/analysis/tilt.py`
(research card first, per doctrine):

```python
# Core (pure, numpy, xp-compatible):
def star_metrics(img16_mono, blur=(3,3), nsigma=3.0, size_range=(1.5, 30.0)):
    """Detect stars on 16-bit mono plane; return (x, y, hfr, hfd) arrays.
       golden test: synthetic 5-star field -> known positions/sizes."""

def zone_report(x, y, size, w, h):
    """ASIF-style 5-zone stat. Returns dict with q = {TL,TR,BL,BR,C}, mean_q,
       n_per_zone; zones empty or n<21 -> empty report.
       q_Z = mean of top 75% of sizes (sorted ascending, skip floor(0.25n)).
       golden test: uniform sizes -> all q equal, tips on circle radius diag/4."""

def tilt_vector(q, w, h):
    """Recover ASIF arrow tips AND a proper plane fit from the 5 zone values:
       tips (display parity), plus slope vector (b, c) from least squares on
       (corner centroid coords, q) -> tilt magnitude = |(b,c)| px/px,
       direction = atan2. Report arcmin only if pixel scale known (WCS/header)."""

def aberration_grid(img, cell=256):
    """3x3 crops at [0, mid, w-cell]x[0, mid, h-cell] (cell=min(256,min(w,h)/3));
       emit for GUI review widget (no classifier — match ASI's visual tool)."""
```

Integration points:
1. **Post-stack analysis hook** in `fits_stack.py`/`integration/pipeline.py` after the
   stacked master is written: run `star_metrics` on the **green channel** of the
   channels-first `(3,H,W)` master (CFA: analyze the debayered G plane; mono: direct),
   then `zone_report` → `tilt_vector`. Emit JSON sidecar `*_tilt.json`
   (zone values, tips, plane-fit slope, direction, star count, mean HFD).
2. **DUAL-PURPOSE (same stats feed stacking decisions):** the per-star size list that
   feeds the zone report is exactly a frame-quality statistic. Wire the same
   `star_metrics` call into frame scoring: per-frame mean-HFD + star-count become
   quality weights / reject thresholds (frames with mean-HFD > k·session-median are
   soft-rejected); the zone report then reuses the *stacked* result for the tilt card
   so one detector serves both QC (per frame) and optical QA (per stack) — no
   one-algorithm-one-implementation violation, single core, two call sites.
3. **GUI card** (optional, later): QML-free Qt widget — 3×3 QLabel grid (crop preview,
   ASI-parity) + arrow overlay computed from `tilt_vector`; per-frame HFD histogram.
4. Constants to pin with sources in the research card: blur 3×3 (ASIF FUN_140057cc0),
   threshold 3σ (same), size window [1.5,30) px (FUN_140056ac0), zone min 21 stars /
   per-zone nonempty (FUN_14005b510), top-75% mean (FUN_14005af30), R=diag/4 + 4 diagonal
   angles (FUN_14005c150). Our own thresholds (min stars, trim fractions) may be tuned —
   ASIF's <21-star cutoff is UI-driven, not a law of optics.
5. GPU: defer (measure-first); the zone math is trivial; star detection cost is identical
   to the existing platesolve/PSF path — reuse whatever backend `42_star_size_psf.md`
   selects, keep CPU reference per doctrine rule 10.

Follow-ups (optional, if bit-parity with ASI ever wanted): decompile FUN_140056cb0
(segmentation + HFD integration) and FUN_140056180; recover the MainWindow draw slots
(tilt arrows + star circles) for pixel-exact overlay parity; FUN_14005b250 (overlay
clear/reset path).
