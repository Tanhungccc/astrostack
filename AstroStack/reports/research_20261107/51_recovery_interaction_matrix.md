# 51 — Star-Recovery Bidirectional Interaction Matrix

Agent A2 (INTERACTIONS), Star Recovery conference, 2026-11-08.
Scope: `recover_suppressed_stars` (`src/astrostack/star_recovery.py`) vs every other pipeline step, grounded in file:line. Read-only audit.

## 0. Ground truth: pipeline order and the recovery call site

CLI `stack` (src/astrostack/cli.py):

| Order | Step | Location |
|---|---|---|
| 1 | per-frame load: bias/dark(×dark_scale)/flat | fits_stack.py:3121–3146 |
| 2 | equalize_cfa per-frame gains (whole-frame estimate) | fits_stack.py:3157–3178 |
| 3 | cosmetic hot-pixel median-of-neighbors (sigma=8) | fits_stack.py:2485; cosmetic.py:1–27 |
| 4 | E25 auto-exclusion splice (frame list reduced INSIDE stack_fits) | fits_stack.py:4713, 4871–4876 |
| 5 | registration (+virtual dither ±0.75–1.125 px on identity transforms) | fits_stack.py:2239–2251, 6397–6401 |
| 6 | normalize (add/mul/addscale/mulscale, full-frame IKSS) | fits_stack.py:95–145 |
| 7 | sentinel observer/repair (on prepared stream, pre-combine) | fits_stack.py:5027–5042; sentinel.py:20–30 |
| 8 | reject/combine (sigma clip eats the surviving stars — the premise) | fits_stack.py:699+ |
| 9 | drizzle (supersampled grid) | fits_stack.py:1756–1778 |
| 10 | **star recovery** — runs on the finished master with the ORIGINAL raw `input_paths` | cli.py:1312–1331 |
| 11 | `--palette` narrowband remap (in place, header preserved) | cli.py:36–75 |
| 12 | `--star-removal` (in place, STARREM card) | cli.py:76–111 |

Downstream, separate commands: `postprocess` (background+denoise, postprocess.py:907), `color-calibrate` (PCC, cli.py:1396–1433), `optimize`/auto_optimize (auto_optimize.py:398–540), `quality` (quality/analyzer.py), `export` (export.py).

Key structural fact: recovery re-reads the RAW frames directly (`_frame_planes` / `_frame_rgb`, star_recovery.py:88–111) with **no calibration, no equalize, no normalize, no registration remap**, and compares them to the fully-processed master. Everything in Direction 1 follows from that.

## 1. Direction 1 — steps that HARM recovery

| # | Step | Mechanism | file:line | Severity | Pinned by test? |
|---|---|---|---|---|---|
| D1-1 | Calibration (bias/dark/flat, dark_scale exposure-ratio per frame) | Master is calibrated; recovery's `planes` are raw. `floor` = master median+8·MAD (calibrated scale) vs raw planes (bias pedestal) → `count_above = n_frames` → `frac ≡ 1.0` → frac gate `(0.02 < frac < 0.7)` rejects **every** pixel → silent zero recovery. Spatially: dark amp-glow/flat vignetting structure survives in `diff0` (only the global median offset is removed, star_recovery.py:1085) → inflated `robust_sigma` → starvation. | star_recovery.py:1029–1034, 1060, 382–383 (legacy 1255–1259); fits_stack.py:3125–3146 | **HIGH (silent no-op)** | NO — firststep test passes no calibration (test_firststep_star_recovery.py:115–119) |
| D1-2 | normalize (`--normalize add/mul/addscale`) | Same scale family: master normalized, raws not → frac≡1 no-op, or (uniform offset only) amplitudes refit in raw scale blended into normalized master → over/under-bright recoveries. The single median-offset removal (star_recovery.py:1085) cannot fix per-frame multiplicative scales. | fits_stack.py:95–145; star_recovery.py:1029–1060 | **HIGH (silent)** | NO — `normalize="none"` pinned in test (test_firststep_star_recovery.py:126) |
| D1-3 | equalize_cfa per-frame gains | Master planes are gain-equalized per frame; raws are not. Per-plane thresholds/`robust_sigma` measured on the mixed-scale diff; blend writes ONE neutral scalar amplitude (`amp_base`, median across planes) into ALL admitted planes → recovered stars are achromatic and carry native-sensor ratios against the equalized background (the cast equalize was meant to remove, re-injected per star). | fits_stack.py:3157–3178; star_recovery.py:1229–1237, 867–868 | MEDIUM | NO |
| D1-4 | cosmetic (median-of-neighbors) | Master repaired, raws not → hot-pixel spikes flood `diff0` (mostly rejected by frac~1.0/gap gates, but raise `_local_noise_map`). Worse, the deviation detector (">8σ from same-colour neighbours AND cross-channel median") can eat a faint 1–2 px star core in exactly the few frames where it survived → starvation of second-max for faint stars. | cosmetic.py:10–14; fits_stack.py:2485; star_recovery.py:286–298 | MEDIUM-LOW | NO (hot-pixel rejection is tested, core-eating is not) |
| D1-5 | E25 auto-exclusion | stack_fits splices the frame list internally (fits_stack.py:4871–4876) but the CLI passes the ORIGINAL `input_paths` to recovery (cli.py:1317). Excluded ramp/cloud/trail frames still feed `max2` and the frac denominator; temporal gate `min_spread` uses `len(frame_paths)` including excluded frames (star_recovery.py:755) — inconsistent with the main loop's `n_frames`. | cli.py:1317; fits_stack.py:4871–4876; star_recovery.py:755 | MEDIUM | NO |
| D1-6 | Registration shifts (±28 px median + dither, `--register-grbg`) | rgb layout: master is registered+warped; `_frame_rgb` debayers raws with NO remap (star_recovery.py:98–111). Second-max field = intersection-corroded union of per-frame star positions; the cross-frame gate then compares FIXED 9×9 cells across unregistered frames (star_recovery.py:757–781) → verified counts < 2 → all candidates filtered → **silent no-op**; with `cross_frame_min<2` → Moffat fits on smeared phantom patches → false recoveries. Docstring admits the assumption ("intra-frame jitter ±0.75 px far below cell size", star_recovery.py:223–225) — true only for identity-tracking Seestar data. | star_recovery.py:98–111, 757–781, 1180–1192 | **HIGH (silent no-op / phantoms)** | NO — rgb tests are zero-shift fixtures (test_star_recovery.py:174–270); registration explicitly out of scope (test_firststep_star_recovery.py:24) |
| D1-7 | Virtual dither (±0.75–1.125 px, identity transforms only) | Sub-pixel master-vs-raw mismatch; shifts the residual master star core ≤1.1 px. Smoke test passes with it ON, so tolerated at that magnitude; not extrapolable to larger shifts. | fits_stack.py:2239–2251; star_recovery.py:223–225 | LOW-MEDIUM | Partially (CLI smoke runs with virtual dither default ON, test_star_recovery.py:239–270) |
| D1-8 | Rejection/combine eating survivors (v8) | This IS the premise (sigma clip rejects the 13% survivors). No additional harm to recovery beyond creating the star-less master recovery exists to fix. | fits_stack.py:699+ | LOW (by design) | YES — test_recovery_restores_suppressed_star (test_star_recovery.py:49) |
| D1-9 | Drizzle | Supersampled master shape matches neither full nor half raw size → `_resolve_master_layout` raises ValueError → CLI wraps in StackError (cli.py:1326). Loud, typed incompatibility — no corruption. | fits_stack.py:1756–1778; star_recovery.py:145–155 | LOW (loud) | NO |
| D1-10 | Sentinel repair (in-stack, pre-recovery) | Repaired master vs raw frames still containing the trail → trail spikes in `diff0`; virtual-dither smearing fattens them past aggregate gates (documented at star_recovery.py:196–214). The per-frame consistency + temporal gates are the designed defense; residual risk when a burst straddles non-consecutive frames. | fits_stack.py:5027–5042; star_recovery.py:196–232 | MEDIUM-LOW | Partially — test_frame_patch_evidence (test_star_recovery.py:411) |
| D1-11 | Denoise | No per-frame wavelet denoise exists inside stack_fits (grep: none); denoise is postprocess-only on the finished master (postprocess.py:907). No direction-1 mechanism. | postprocess.py:907 | N/A | — |

## 2. Direction 2 — recovery HARMS other steps

| # | Step | Mechanism | file:line | Severity | Pinned by test? |
|---|---|---|---|---|---|
| D2-1 | PCC / color-calibrate (after recovery) | PCC auto-detects 200 bright stars on luminance (`bg_sigma=4.0`), matches to Gaia ≤3″, aperture photometry, median-fit color model. Recovered stars are (a) forced neutral (one scalar amplitude in all planes), (b) in raw/unequalized scale, (c) capped at 3× patch peak — all wrong for photometry → color matrix biased whenever recovery ran first. | photometric_calib.py:556–560, 340–397, 435+; star_recovery.py:1229–1237, 918 | **HIGH** | NO |
| D2-2 | Star removal (CLI order: recovery → palette → star removal) | Same `stack` run with both flags: remove_stars detects and removes the synthetic Moffat recoveries it just received — double-handling, subtraction residuals where the removal model ≠ injected profile, wasted work. No guard/warning on the flag combination. | cli.py:1312–1340; star_removal.py (shared machinery star_recovery.py:71–76) | MEDIUM | NO |
| D2-3 | Palette (narrowband) after recovery | Recovery fits broadband amplitudes; `map_planes` then recolors everything incl. recovered stars (white stars become palette colors; HOO remap treats star flux as narrowband). Order is hard-coded (cli.py:1327→1334) — no way to recover after palette. | cli.py:36–75, 1327–1340; narrowband.map_planes | MEDIUM | NO |
| D2-4 | Background extraction / poly sampling | Sample-based engines (Siril-port patch medians, grid+tolerance+distance rejection) run on the recovered master in postprocess/auto_optimize: synthetic Moffat cores and capped peaks inflate patch medians; sigma-clip rejects most, but in dense recovered fields the surface rises locally → over-subtraction rings around recovered stars. | background.py:110–180, 31–94; postprocess.py:907+; auto_optimize.py:254+ | MEDIUM-LOW | NO |
| D2-5 | auto_optimize (stretch anchors, speckle) | Recovery-AWARE by design: `_calm_speckle` smooths recovered-star speckle clusters while restoring cores bit-identical (auto_optimize.py:398–466); `smart_stretch window="sky"` documented precisely because recovered stars dominate the percentile tail (auto_optimize.py:495–540); AIOPE cards stamped (741–745). Mitigated. | auto_optimize.py:398–540 | LOW (documented mitigation) | NO dedicated test found |
| D2-6 | Quality scoring / FWHM stats | Frame filters (`--filter-fwhm-*`) run pre-stack on raws (fits_stack.py:4641–4658) — no interaction. But `cli quality` (analyze_fits_quality) on a recovered master counts synthetic isotropic Moffats (sigma clamp 0.3–2.5 → FWHM 0.7–5.9 px, round) in its FWHM/star statistics → inflated scores. | quality/analyzer.py:159–217; cli.py:1406 | LOW | NO |
| D2-7 | Sentinel observer (timing) | Sentinel observes the prepared stream pre-combine (sentinel.py:20–30); recovery runs after the whole stack → sentinel NEVER sees recovery blends. A phantom recovery (e.g. a recovered satellite) is invisible to sentinel QA. No STARREC awareness anywhere in sentinel.py. | sentinel.py:20–30; fits_stack.py:5027–5042 | MEDIUM (QA blind spot) | NO |
| D2-8 | Export / EXIF provenance | Recovery stamps STARREC/STARNGAIN/STARNSRC/STARNCON (star_recovery.py:1279–1289); palette and star-removal helpers preserve the header (cli.py:55–62, 100–111) so the FITS chain is intact. But export.py has zero header/EXIF handling → provenance dies at JPG/PNG; recovery emits NO telemetry event at all (fits_stack `_telemetry` used 31×, none for recovery — only a stdout print, cli.py:1327–1331). | star_recovery.py:1279–1289; export.py:1–40; cli.py:1327–1331 | LOW-MEDIUM | NO |
| D2-9 | Zero-recovery provenance | `blended == 0` → early return WITHOUT any header card (star_recovery.py:1276–1277) → downstream can't distinguish "recovery not requested" from "requested, found nothing" (relevant after the silent no-ops in D1-1/D1-2/D1-6). | star_recovery.py:1276–1277 | LOW | NO |

## 3. Top-10 dangerous interactions (ranked)

1. **Scale mismatch → frac≡1 silent no-op** (D1-1/D1-2): any `--bias/--dark/--flat` or `--normalize` run makes recovery blend exactly nothing, no error. star_recovery.py:1029–1060 vs 382–383.
2. **Registered master + unregistered raws** (D1-6): with real ±28 px shifts, rgb-layout recovery either silently no-ops (cross-frame gate) or blends phantom blobs with `cross_frame_min<2`. star_recovery.py:98–111, 757–781.
3. **PCC after recovery** (D2-1): synthetic neutral, wrong-scale stars inside a Gaia-matched photometric fit → wrong color matrix applied to the whole image. photometric_calib.py:556–560.
4. **Gaia forced-photometry bypasses cross-frame verification** (S3 below): candidates appended AFTER the consistency filter, at a z_mf≥1.5 floor, with the docstring claiming otherwise. star_recovery.py:1193–1199 vs 638–639.
5. **equalize_cfa + neutral amp_base** (D1-3): native color-cast re-injected per recovered star against an equalized background. star_recovery.py:1229–1237.
6. **E25 splice ignored** (D1-5): recovery sees the pre-exclusion frame set; frac denominator and temporal-gate spread computed over frames the stack itself rejected. cli.py:1317, star_recovery.py:755.
7. **Star removal after recovery** (D2-2): same-run flag combo silently undoes recovery and leaves residuals. cli.py:1312–1340.
8. **Sentinel blind to recovery** (D2-7): phantom recoveries have no QA observer. sentinel.py:20–30.
9. **Cosmetic eats faint survivor cores** (D1-4): starves second-max exactly where recovery is supposed to win. cosmetic.py:10–14.
10. **Provenance/telemetry gaps** (D2-8/D2-9): no telemetry event, no header trace on zero-recovery, no EXIF at export — the silent no-ops of items 1–2 are undetectable after the fact.

## 4. Silent-bug candidates (exact sites, failure modes)

| ID | Site | Failure mode |
|---|---|---|
| S1 | star_recovery.py:1029–1034 (floor from master) + 1060 (`count_above` on raw planes) + 382–383 / 1255–1259 (frac gate) | Raw-vs-master absolute-scale mismatch (calibration, normalize, dark_scale) → `frac ≡ 1.0` everywhere → zero candidates, zero warning. The flagship silent no-op. |
| S2 | star_recovery.py:1054–1055 and 764–765 (`if planes.shape != master_shape: continue`) | Mixed-size frame sets silently shrink `n_frames`; if ALL frames mismatch after `_resolve_master_layout` only checked frame[0], frac=0 → silent no-op. |
| S3 | star_recovery.py:1193–1199 (Gaia candidates appended AFTER `_filter_candidates_by_consistency`) vs docstring 636–639 ("caller may additionally subject them to cross-frame verification" — it never does) | Gaia positions bypass aggregate shape gates AND cross-frame/temporal gates at z_mf≥1.5 (line 247) → warm pixels / noise spikes at catalog positions blend as PSF stars (per-plane 2σ gate and CLI min_color_planes=2 are the only remaining guards). Silent over-blend. |
| S4 | star_recovery.py:606–608, 614–616 (`_world_to_pixel`, bare `except Exception: return None`) | Broken/mismatched WCS silently empties the entire Gaia candidate set; `stats["gaia_candidates"]=[0,0,0]` looks like "no catalog stars" not "WCS broken". Doctrine-5 violation (no silent fallback). |
| S5 | star_recovery.py:1276–1277 (`if blended == 0: return stats`) | No STARREC-family card written on zero recovery → after a silent D1-1/D1-6 no-op there is no artifact to audit. |
| S6 | star_recovery.py:755 (`min_spread` from `len(frame_paths)`) vs 1041–1060 (`n_frames` = shape-matching frames only) | Temporal-gate spread threshold computed over a different frame population than the evidence counts (E25-excluded + mismatched frames included). |
| S7 | star_recovery.py:1250–1264 (legacy `psf_sharp=False` per-channel mask with per-plane `frac[c]`) | Legacy mode reintroduces the single-channel speckle the PSF path was built to kill — flag-gated, documented, but one `--psf-sharp false` away. |
| S8 | cli.py:1327–1331 | `--star-recovery` failures print "0 pixels blended" in the same format as success; no distinct warning path, no telemetry event (fits_stack.py:2092 `_telemetry` never called for recovery). |
| S9 | star_recovery.py:1291–1294 (in-place rewrite) | `header` copied from the original stack may carry stale CHECKSUM/DATASUM after rewrite; the star-removal helper strips them (cli.py:104–106), recovery does not. (Low confidence — verify astropy recompute behavior.) |
| S10 | star_recovery.py:867–868 (per-plane gate `< 2·robust_sigma → None`) | Inflated `robust_sigma` (vignette/dark structure per D1-1) silently drops real planes → falls below `min_color_planes=2` → real star silently skipped, no counter. |

## 5. Test-coverage verdict

`tests/test_star_recovery.py` (12 tests) + `tests/test_firststep_star_recovery.py` (G1–G5) pin: second-max mechanism, hot-pixel rejection, layout auto-detect + contradiction ValueError, PSF compactness/accuracy, cross-frame per-frame evidence (streak rejection), single-channel blob guard, color-ratio preservation of white stars, header stamps, determinism (sha256), aperture-flux ≥65%, wall clock.

Explicitly OUT of scope per the test's own header (test_firststep_star_recovery.py:24) and fixtures (`register_grbg=False` :119, `normalize="none"` :126, `drizzle=False` :130, `virtual_dither=False` :133, no calibration :115–118): **every single interaction in Sections 1–2 is unpinned.** The rgb-layout alignment assumption is tested only at zero shift (test_star_recovery.py:174–270), so D1-6 (±28 px) is not covered by "the registered test passes".
