# 16. Seestar Sample Data Reality — 2026-11-06

Characterization of the real ZWO Seestar S30 Pro FITS subs our pipeline must handle, against actual sample captures. Read-only investigation; only this digest was written.

## Data locations

| Set | Path | Frames | Filter |
|---|---|---|---|
| M 45 | `D:\Users\LENOVO\Downloads\M 45_sub-20261024T190531Z-1-002\M 45_sub\` | 221 | IRCUT |
| NGC 7293 | `D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007\NGC 7293_sub\` | 825 | LP |
| Standalone duplicate | `D:\Users\LENOVO\Downloads\Light_M 45_10.0s_IRCUT_20260812-052003.fit` | 1 | — (identical to M45 tail frame) |

No NGC 7293 *raw* frames in `reports/acceptance_825/`; acceptance used `test150/` staged copies (first 150 of the 825). `AUDIT_DATAFLOW.md` states the same frame profile as found here (3840x2160, 16-bit, BZERO=32768, BAYERPAT=GRBG).

## Header profile (identical across ALL 221 + 825 frames)

Full card list (first frame of each set; every keyword present in both sets):

```
SIMPLE=True  BITPIX=16  NAXIS=2  NAXIS1=2160  NAXIS2=3840  EXTEND=True
BZERO=32768 (unsigned short offset)  BSCALE=1
CREATOR='ZWO Seestar S30 Pro'  PRODUCER='ZWO'  TELESCOP='S30 Pro_98338f53'
PROGRAM='8.46'  (firmware/software task version)
IMAGETYP='Light'  OBJECT='M 45' / 'NGC 7293'  FILTER='IRCUT' / 'LP'
EXPOSURE=10.0  EXPTIME=10.0  TOTALEXP=10.0
GAIN=200  CCD-TEMP=34.3/27.3 (varies up to ~37 °C)  BIAS=1110/1112
FOCALLEN=160.0  APERTURE=5.0  XPIXSZ=YPIXSZ=2.9 µm  XBINNING=YBINNING=1  CCDXBIN=CCDYBIN=1
EQMODE=1 (equatorial — frames are mount-tracked, no field rotation)  WIDECAM=0
FOCUSPOS=1225/1242  XORGSUBF=0  YORGSUBF=0
RA=57.15  DEC=24.190278 (degrees)  SITELONG=106.192  SITELAT=10.0798
DATE-OBS='2026-08-11T21:26:43.355602' (UTC)  DATE-EXP=...end time
BAYERPAT='GRBG'
```

**Absent keywords (assumption checks):** NO WCS at all (no CTYPE/CDELT/CRVAL/CRPIX/CROTA/PC/EQUINOX/RADECSYS), no COLORTYP, no XBAYROFF/YBAYROFF/BAYOFF*, no ROWORDER/ROW_ORDER, no BUNIT, no AI/denoise/processing stamps (the only software mark is `PROGRAM='8.46'`), no dark/flat keys, no ISO/OFFSET. EXTEND=True but zero extensions.

## Data profile (per-frame)

| Set | frame | median | mean | std | min | max | >65535 | peaks>12σ | bright>50σ |
|---|---|---|---|---|---|---|---|---|---|
| M45 | 042702 | 1251 | 1268 | 568 | 687 | 65535 | 233 | 810 | 430 |
| M45 | 042712 | 1254 | 1272 | 567 | 841 | 65535 | 244 | 811 | 439 |
| M45 | 042724 | 1257 | 1275 | 570 | 872 | 65535 | 234 | 783 | 415 |
| M45 | 045505 | 1328 | 1353 | 550 | 879 | 65535 | 212 | 616 | 332 |
| M45 | 052048 (tail) | 28311 | 34988 | 12475 | 21884 | 65535 | 667 | 0* | 0* |
| NGC7293 | 235042 | 1198 | 1202 | 68 | 670 | 33522 | 0 | 105 | 26 |
| NGC7293 | 235053 | 1200 | 1204 | 68 | 812 | 29565 | 0 | 105 | 26 |
| NGC7293 | 235105 | 1201 | 1205 | 68 | 871 | 36905 | 0 | 109 | 28 |
| NGC7293 | 013031 | 1141 | 1148 | 113 | 697 | 65535 | 1 | 76 | 11 |
| NGC7293 | 031856 | 1149 | 1156 | 94 | 726 | 15205 | 0 | 51 | 7 |

*Tail frame: whole frame near saturation (median 28k/65535) — star peak detection degenerates; see outliers.

**M45 full-set sweep (221 frames):** background medians 1245–28311; **38 frames (17%, idx 183–220) have mean >5000**, ramping monotonically 5k→35k during the last ~50 min (sunrise/dawn tail). NGC7293 sweep (every 10th of 825): medians 1135–1214, means 1141–1221 — stable, zero outliers.

**Star signatures:** M45 field is star-rich (~780–810 peaks >12σ, ~330–440 >50σ per frame, many at 65535 clip). NGC7293 LP is sparse (~50–110 peaks, 7–28 bright) with faint saturated-clip-free cores (max rarely reaches 65535; 1 clipped pixel in one frame).

**Antenna cases:** no NaN anywhere; zero pixels everywhere (physical pedestal floor ~500–900 ADU after in-camera bias subtraction BIAS~1110); saturated pixels are genuine clips at 65535 and occur in M45 (hundreds/frame) and sporadically in NGC7293.

## `detect_cfa_pattern` verification (src/astrostack/fits_io.py)

Read `fits_io.py` lines 125–182. Real headers carry only `BAYERPAT='GRBG'`; no COLORTYP, no XBAYROFF/YBAYROFF, no ROWORDER. Behavior on all 1046 frames:

- `header.get('BAYERPAT', header.get('COLORTYP',''))` → 'GRBG' → inside valid set → returned as-is. Correct.
- Offset aliases absent → `offsets_present=False` → no RGGB fallback triggered. Good (fallback would be wrong here).
- ROWORDER absent → no row flip. Good.
- Call with `image_shape=(3840,2160)` returns `GRBG`, matches raw declaration 100%. **No mismatch found.**
- `integer_saturation_limit`: BITPIX=16 → 32768 + 1*32767 = 65535, equals actual clip value. Verified 100% of frames.

## Assumptions: confirmed vs violated

Confirmed:
1. All Seestar subs are Bayer CFA, always GRBG; never mono. `detect_cfa_pattern` classifies correctly with zero overrides needed.
2. BITPIX=16 + BZERO=32768 + BSCALE=1 everywhere; astropy scaling yields physical uint16; post-scale range [~0, 65535].
3. No NaN / no zeros in real data; pedestal floor ~500–900 ADU. Pipeline's zero/NaN-safe ops won't trigger on nominal data.
4. Mount-tracked (EQMODE=1) → small translations between frames (prior research measured ~60 px), no rotation; translation-only registration appropriate. **No WCS to rely on** — registration must be pixel-based.
5. Saturation is a real, frequent phenomenon (M45: hundreds of clipped pixels/frame) — `--reject-saturated` threshold 65535 is exact. Per-frame star suppression is a real signature: hundreds of bright peaks in M45, dozens in NGC7293.
6. Backgrounds differ between sets (M45 ~1250–1350, NGC7293 ~1140–1210), so background subtraction/normalization must be per-set, not absolute.

Violated / important caveats:
1. **Background is not constant within a set.** M45's last 38 frames (17%) are a dawn ramp (mean up to 35k, median 28k) — likely to break naive global background estimation, hot-pixel/star rejection statistics, and possibly registration. Pipeline must be robust to per-frame sky variability (relative normalization, sigma-clipping rejection, and perhaps a quality gate that drops pathological frames).
2. **Whole-frame saturation may be near-complete** in worst-case frames (min 21884 ADU, median 28k) — a median/percentile-based sky estimate (e.g. percentile 50) is still computable, but naive `min`/noise estimators (MAD around median) will overestimate noise; star detection thresholds (median+12σ) exceed full scale → 0 stars found. Not a bug, a data property.
3. RA/DEC and DATE-OBS are per-frame (3–4 distinct RA/DEC pairs per set, ~54 min / 3.5 h UTC spans); any header sharing must not assume identical values across frames.
4. `EXTEND=True` is set although no extensions exist. Harmless, but if a writer ever mirrors it, keep extensions absent.

## Header fields to preserve in output masters

Recommend copying into the output FITS header (from first/median frame):

- Identity/astro: `OBJECT`, `RA`, `DEC`, `DATE-OBS` (or per-frame span), `SITELONG`, `SITELAT`.
- Instrument: `TELESCOP`, `CREATOR`, `PRODUCER`, `PROGRAM`, `INSTRUME` (absent — could synthesize `'Seestar S30 Pro'`), `FOCALLEN`, `APERTURE`, `FILTER`, `EXPOSURE`/`EXPTIME`, `GAIN`, `CCD-TEMP` (min/max or median), `BIAS`, `XPIXSZ`, `YPIXSZ`, `XBINNING`/`YBINNING`, `FOCUSPOS`, `EQMODE`, `WIDECAM`.
- Imaging/CFA: `BAYERPAT='GRBG'` (mandatory so masters stay debayerable), `BZERO`/`BSCALE` per output convention (outputs are float; drop BZERO/BSCALE, set `BUNIT`), `IMAGETYP='Light'` (or 'Stack').
- Processing provenance specific to AstroStack (not present in input): e.g. `HISTORY` cards recording stack params, frame count, per-frame rejection count. Inputs carry no AI stamps to forward.

Do NOT blindly copy: `NAXIS`-family (new shape), `EXPOSURE` (if stacking arbitrary, keep per-frame or mark `TOTALEXP` = sum), `DATE-OBS` (per-frame; write acquisition span), `DATE-EXP`. Also note `MIN`/`MAX` style keywords are absent from inputs — no expectation to fill them.

## Methods

Python `py -3.13 -I` (isolated; sys.path += `src`), astropy 8.0.2, numpy 2.5.4, scipy 1.18.1. Full-frame read (memmap=False; astropy refuses memmap under BZERO/BSCALE). Star counts via 2×2 max-pool + `ndimage.maximum_filter(15)` peaks over median+12·MAD. Sweeps: M45 all 221 frames, NGC7293 every 10th (83 frames), header-only consistency for all 1046. Scripts: `C:\Users\LENOVO\AppData\Local\Temp\seestar_research\{analyze_seestar,sweep,headers_consistency}.py`.
