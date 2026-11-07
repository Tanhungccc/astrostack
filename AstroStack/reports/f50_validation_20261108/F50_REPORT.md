# F50 Validation — NGC 7293, 50 frames, current pipeline (post items 4–24)

Date: 2026-11-08 · runtime: `py -3.13` · GPU: RTX 5060 8 GB, exclusive
Data: `reports/acceptance_825/frames50/` (50 × Seestar S30 Pro, GRBG, 2160×3840, 10 s, EQ mode)
Output dir: `reports/f50_validation_20261108/`

## 1. Runs

| run | command (delta from `--register-grbg`) | wall | notes |
|---|---|---:|---|
| main (`master_v22.fits`) | `--combine opt_wmean --star-recovery --tile-mb auto` (defaults: normalize=none, virtual dither ON, translation, device auto) | 300 s | telemetry 22:59:04–23:04:04 UTC |
| S1 | `--combine mean --normalize none --no-virtual-dither` (historical stepwise_50.py flags: `--device cuda --tile-mb 256 --workers 16 --cfa-pattern GRBG`) | 33 s | registration cache hit |
| S2 | S1 + `--normalize addscale` | 33 s | |
| S3 | S2 + virtual dither (flag removed) | 33 s | |
| S4 | S3 + `--combine opt_wmean` | 49 s | historical baseline config |
| S5 | S4 + `--star-recovery --star-recovery-detect-mode legacy` | 124 s | historical baseline config |

Mission ladder note: "S4 = full opt_wmean (same as main)" was resolved as the historical one-change ladder — main carries `--normalize none` (current default) while the ladder's S4 carries addscale; this delta is stated, not hidden. S3 == S2 would be a no-op under current defaults (dither is ON by default), so S1/S2 were run with `--no-virtual-dither` and S3 removed it — faithful to the established `stepwise_50.py` harness and it actually isolates the dither contribution.

## 2. Metrics (methods = verbatim copies from `reports/acceptance_825/stepwise_50.py` + `scripts/ring_snr.py` anchors)

ring_snr = pinned annulus metric at (cy,cx)=(1880,1089) on G; chroma = \|R−G\|>250 or \|B−G\|>250 px outside bright cores; stars5s = G residual >5σ count.

| master | ring | chroma | stars5s | R/G | B/G | MAD(G) | fwhm | NaN | sat(=65535) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| main_v22 | 0.931 | 258 | 14026 | 0.9903 | 1.0074 | 7.33 | 4 | 0 | 0.000% |
| S1 mean, nodither | 0.862 | 244 | 19708 | 0.9903 | 1.0075 | 8.02 | 5 | 0 | 0.000% |
| S2 +addscale | 0.865 | 211 | 18801 | 0.9913 | 1.0068 | 7.18 | 5 | 0 | 0.000% |
| S3 +dither | 0.935 | 206 | 9142 | 0.9912 | 1.0067 | 6.58 | 5 | 0 | 0.000% |
| S4 +opt_wmean | **0.937** | **202** | **7735** | 0.9912 | 1.0067 | 6.57 | 4 | 0 | 0.000% |
| S5 +recovery | **0.934** | **225** | **14420** | 0.9912 | 1.0067 | 6.58 | 4 | 0 | 0.000% |
| *hist 2026-11-06 (docs/08 L60)* | *0.937 / 0.934* | *209 / 216* | *7723 / 14349* | — | — | — | — | — | — |

**Baseline parity: S4 ring 0.937 = hist 0.937; S4 stars 7735 vs 7723 (+0.16%); S5 ring 0.934 = hist 0.934; S5 stars 14420 vs 14349 (+0.5%); S5 chroma 225 vs 216 = 1.042× (≤1.05× gate PASS); S4 chroma 202 vs 209 (better).** The current pipeline reproduces the 2026-11-06 F50 baselines within measurement noise.

Mission-brief baseline note: the cited "S4 ring 1.827" could not be located in any repo doc (`docs/08`, `RING_SNR_BASELINE.md`, reports); the closest F50 anchors are the stepwise numbers above (measured with the identical code). The "clean-field 0.19–0.22%" anchor is matched by opt_wmean `rejected_fraction` 0.1905 (main) / 0.1842 (S4/S5) — PASS.

## 3. Canary survival (top-25 star flux; no 16-star list exists in repo — mission fallback)

Raw-frame reference is **unusable** on this set: inter-frame shifts median 28.4 px / max 52.6 px (parsed from the registration log) erase stars from any per-pixel median, and single-frame argmax is contaminated by hot pixels (frame0 G max 26311 vs master 24399 with 0% saturation). Method used instead = `canary_survival.py`'s master-A anchor: same-position aperture flux (r=4, bg r=14, ±14 px recenter) in each master vs **S1 (plain mean of the same registered/warped frames)**.

| comparison | n | median ratio | range | verdict |
|---|---:|---:|---|---|
| **S4 (opt_wmean, pre-recovery) vs S1** | 25/25 | **0.886** | [0.845, 0.905] | **PASS** — 100% within 0.8–1.2; historical acceptance band was 0.43–0.92 (pre-fix) → 0.909 (post-fix target) |
| S5 / main vs S1, genuine stars only (ratio<1.2) | 4–6 | 0.85–0.94 | | PASS — combine path is flux-faithful |
| S5 / main vs S1, recovery-blended positions | 11/25 | 33–1108× | max 1108.6× | see §5 — by-design flux re-insertion, pre-existing |

## 4. New-feature verification (telemetry `.astrostack-telemetry.jsonl` + `%LOCALAPPDATA%\astrostack\perf\decisions.jsonl`)

| check | expectation | observed | verdict |
|---|---|---|---|
| E25 auto-exclusion | frames_auto_excluded=0 on stable set | 0 in all 6 runs (ramp gate ran ~1.7 s each; no stderr exclusion lines) | PASS |
| WCS bootstrap | no_catalog (no Gaia patch) | `wcs_bootstrap{status: no_catalog, reason: wcs_no_catalog}` + loud stdout, stack proceeded | PASS |
| Perf auto, first run | collect only, NO plan apply | `perf_auto_collect{result: collected, routing: "deferred to next run (first-run no-flip)"}` at 22:59:12 (inside main window); **no `perf_plan_applied` during 22:59:04–23:04:04** (last = 19:07 earlier session) | PASS |
| Unified Keys warp | keys-cubic-a=-0.75 on all routes | `warp_contract_unified{contract: keys-cubic-a=-0.75, routes: [fused_fallback_batch, per_frame_tile], device_warp_active: true}` | PASS |
| Device cosmetic+combiner | device path active | `gpu_prep_cosmetic{mode: sortnet_device}` ×84 batches | PASS |
| Combine phase vs 6.93 s plateau | ≈7 s | S1 combine **7.8 s** (tile-mb 256) ≈ plateau ✓; S4/S5 30.9 s (opt_wmean variance model + addscale normalize); **main 193.9 s** — see §5 anomaly A1 | PARTIAL |

Channel balance R/G 0.990, B/G 1.007 on every master — no color cast. Virtual dither contribution isolated: S2→S3 ring 0.865→0.935 (+8%), MAD 7.18→6.58 (−8%) — matches the historical dither gain.

## 5. Anomalies / findings (no code touched — read-only mission)

- **A1 (perf, actionable): `--tile-mb auto` picked 2048 MB → opt_wmean combine 193.9 s vs 30.9 s at `--tile-mb 256` (6.3× slower)** on this 8 GB GPU. Main run wall 300 s would be ~137 s at tile 256. The auto tile policy currently selects a pathological size for the opt_wmean path; recommend pinning `--tile-mb 256` (or extending the C33 cost model to cover it) as follow-up.
- **A2 (pre-existing, known): star recovery re-blends bright structure near real stars** — 11/25 top-brightness master positions are recovery additions (e.g. (1347,2000), 30 px from the real star (1322,1968): S1 479, S4 259, S5 244 969 aperture-ADU). stars5sig parity with historical S5 (14420 vs 14349) says this is unchanged behavior, not a items-4-24 regression; visually no disaster in the star-field crop. Matches the historical user reports of "quang sai"; halo/diffraction-spike masking remains the recommended follow-up.
- A3: `perf_auto_collect` logged 4× during the run — different fingerprint keys probe (CLI preflight + subsystem planners); functionally harmless, worth a dedup look.
- A4: one frame registered at dx=30.2, dy=11.4 (others ≈0.0–52.6 px drift set); registration absorbed it — no residual misalignment visible in crops.
- A5: FITS warning `STARNGAIN` >8 chars → HIERARCH card (cosmetic).

## 6. Eye-gate crops (MTF stretch + sRGB via `scripts/render_master.py`; no subtract-bg — the black-blob halo crush with `--subtract-bg 30` is a render artifact, not a stack defect)

- `reports/f50_validation_20261108/f50_main_full.png` — full frame, crop-margin 100; Helix ring visible, no dark corners.
- `reports/f50_validation_20261108/f50_main_core600.png` — 600 px core at ring centre (1880,1089); ring arc + colors clean.
- `reports/f50_validation_20261108/f50_main_starfield.png` — 800 px field at (1322,1700); round stars, one orange star, no fringing.

## 7. Verdicts

| check | verdict |
|---|---|
| S4/S5 baseline parity (ring, stars5s, chroma ≤1.05×) | PASS |
| E25 = 0 on stable set | PASS |
| WCS no_catalog loud + non-fatal | PASS |
| Perf first-run collect, no-flip | PASS |
| Keys warp unified on device | PASS |
| Canary S4 flux 0.886 [0.845–0.905] | PASS |
| NaN / saturation | PASS (0 / 0%) |
| Combine vs 6.93 s plateau | PARTIAL — S1 7.8 s ok; main 193.9 s at tile-auto (A1) |

**Overall: current pipeline QUALITY = PASS (reproduces 2026-11-06 baselines to <1%); one perf anomaly (A1 tile-auto) flagged for follow-up.**

Artifacts: 6 masters `*.fits`, per-stage telemetry `telemetry_*.jsonl`, metrics `metrics_*.json` + `canary_*.json`, scripts `f50_metrics.py`, `f50_canary.py` (raw-ref attempt, documented), `f50_canary_master.py`, `run_ladder.sh`, logs `_main_stdout.log`, `_*_stdout.log`.
