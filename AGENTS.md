# AstroStack — Agent Notes

Python astrophotography stacking app (CLI + PySide6 GUI). Source under `src/astrostack/`, tests in `tests/`.

## Runtime policy (2026-11-04)

- **Primary runtime: `py -3.13`** — full stack incl. GPU (cupy-cuda12x 14.2 → RTX 5060), PySide6, onnxruntime-gpu, torch 2.11+cu128. Full suite: 863 passed / 0 failed (2026-11-06).
- `py -3.15` (newest) — CPU-only bench: no cupy/PySide6/onnxruntime wheels yet (441 passed, 2 GUI errors). Use only to preview future-interpreter drift.
- `py -3.10` — legacy GPU runtime, keep working but no longer primary.
- **Never use bare `python`** (resolves to a dep-less 3.13 install).

## Commands

- Run tests: `py -3.13 -m pytest -q` (pythonpath configured in pyproject.toml: `src`)
- Single test: `py -3.13 -m pytest tests/test_preview.py -q`
- Single test function: `py -3.13 -m pytest tests/test_preview.py::test_rgb_preview_is_bounded_and_does_not_modify_fits_pixels -q`
- CLI: `PYTHONPATH=src py -3.13 -m astrostack.cli <command>` (entry point `astrostack`)
- GUI: `PYTHONPATH=src py -3.13 -m astrostack.gui.main_window`
- Build exe: `PYTHONUTF8=1 py -3.13 build_exe.py` (cleans `dist/AstroStack` first if rebuild fails with "not empty")

## Planning: one source of truth (2026-11-16 — user standing directive)

Work order + status live in **exactly one file**: `AstroStack/docs/astrostackflow/00_Index/Roadmap — Autopilot tới ảnh đẹp hơn Siril.md` (IDs `AP-1…AP-15`, old-ID mapping in §3). Do **not** start a second backlog anywhere — link the `AP-nn` id. Related namespaces, each with its own home: `S##` = debt/bug (`50_Lessons/Nợ kỹ thuật và rủi ro.md`), `card NN` = algorithm evidence (`reports/research_*/`), `F##` = locked decisions (`00_Index/Canon — Đã chốt.md`).

Product goal the roadmap serves (user): **one command, no manual knobs, an image measurably better than Siril on the same data**; GUI is explicitly the last phase (only after the target is met); CPU first, GPU after (doctrine #10). The autonomy layer already exists (`src/astrostack/ai/agent.py::auto_configure` + `ProcessingConfig.pinned`, ON by default in GUI/`cli_advanced`) but drives the in-memory pipeline, not the gated engines — see AP-1…AP-4 and lesson S24.

## Structure

- `src/astrostack/fits_stack.py` — out-of-core FITS stacking (channels-first output `(3,H,W)`).
- `src/astrostack/integration/pipeline.py` — in-memory GUI pipeline (channels-last output `(H,W,3)`).
- `src/astrostack/celestial/calib/psf_photometry.py` — forced-PSF flux used by PCC v2 (see also `star_integrity.py`: peak/sky + MAD-peak check that gates a master before calibration).
- `src/astrostack/cfa.py` — Bayer debayer (`debayer_any_pattern`, `convert_pattern_to_grbg`). Patterns: RGGB/GRBG/BGGR/GBRG.
- `src/astrostack/fits_io.py` — FITS discovery, `detect_cfa_pattern`, tiled reads.
- `src/astrostack/gui/main_window.py` — GUI, `_load_fits_preview`, `_fits_to_display_array`.
- `src/astrostack/pilot/plan.py` — card 51 M1 (pure, nothing imports it in production yet): `Plan`/`EngineChoice` turn `recommend_config` output into auditable decisions (`reason` + `evidence` per field), `to_stack_kwargs()` maps onto `fits_stack.stack_fits`, `choose_drizzle_engine()` owns the 14-clause v2 rule relocated from `cli.py:1713-1741`. Unknown/missing recommendation keys **raise** — see `tests/test_pilot_plan.py`.
- `src/astrostack/qc/beauty_metrics.py` — card 50 metric core (pure, no I/O): `measure_master(rgb_or_cfa, *, pattern, exposure_s, ceiling)` → `BeautyMetrics(fwhm_px, elongation, n_stars, snr_per_sqrt_s, delta_e_sky, hot_residue, bg_gradient, bg_gradient_pct, sky_level, nan_fraction, …)`; golden vectors in `tests/test_beauty_metrics.py` + `reports/research_20261106/50_beauty_metrics_golden.json`.
- `src/astrostack/export.py` — JPG/PNG export with MTF stretch.

## Coding doctrine (2026-11-06 — user standing directive: "sạch, gọn, thuật toán cao cấp")

Full rules: `reports/research_20261106/26_clean_code_doctrine.md` (+ Red corrections `27_doctrine_red_critique.md`). Summary:

1. **Research card trước khi code** — mọi module mới phải có card (template: `reports/research_20261106/28_research_card_p2_pc_path.md`): algorithm + công thức + refs + params có nguồn + file map + interface pure + test plan + perf budget + fallback. PR description = card link.
2. **Parity/golden tests là bằng chứng sạch chính** — không phải LOC. Mỗi algorithm core: golden-vector test (synthetic input → expected) + CPU/GPU parity khi có 2 backend.
3. **Math cores pure** (xp-compatible, device-agnostic, không I/O); plumbing nhàm chán được phép (batch/tile/resume determinism là hợp đồng, không merge DRY khi nó đổi số).
4. **Caps advisory tripwires:** file ≤400/800 LOC, function ≤40/80, complexity ≤8/10, params ≤6 → frozen dataclass. Vượt phải `# CAP-EXCEED(why)` một dòng. Fused kernels (Numba/CuPy) được dài — splitting làm vỡ fusion/compile cache; list exception được đặt tên.
5. **No silent fallback** — GPU→CPU phải raise/telemetry-loud (`StackError`), không bao giờ nuốt `except Exception` (fits_stack.py:5866 là mô hình đúng).
6. **Formula + nguồn trong docstring** mọi hàm không tầm thường; docstring là parity contract — có test ghim nó.
7. **One-algorithm-one-implementation** — dedup CHỈ khi parity chứng minh (repo có 3 stacking engines; `gpu/stacking_gpu.py::StreamingStack` tự ghi non-parity).
8. **Measure-first** — mọi refactor hiệu năng: benchmark gate, regression >5% = reject; caps không áp dụng ngược cho vectorized one-liners.
9. Magic constants phải có nguồn comment (số nguồn: paper/Siril source file:line/measured); exception: bit-parity contracts như `np.empty(16)` K≤16.
10. **CPU trước, GPU sau (make it work → right → fast):** mọi algorithm có CPU reference path trước (golden tests pass) → parity/determinism layer → chỉ sau đó GPU/NVRTC fast path, gate ≥2× measured; CPU path không bao giờ bị xóa (fallback đa máy + parity anchor).

## Gotchas

- `detect_cfa_pattern` must only classify as Bayer when `BAYERPAT`/`XBAYROFF`/`YBAYROFF` present; mono frames default to None.
- `convert_pattern_to_grbg` mappings: RGGB=[2,0,3,1], BGGR=[1,3,0,2], GBRG=[0,2,1,3]. Do not revert.
- GUI preview uses shared luminance stretch for RGB to preserve color; per-channel stretch causes color casts.
- `save_jpg_preview` saturation boost must run on uint8, not float 0–1.
- Output layout differs: CLI stack → channels-first `(3,H,W)`; GUI pipeline → channels-last `(H,W,3)`. Postprocess assumes channels-first.
- Tests use `pythonpath = ["src"]` from pyproject.toml; running pytest from repo root works.
- GPU (CuPy) optional; tests skip gracefully if unavailable.
- Build output dir must be empty before rebuild.
- `torch.onnx.export` prints "✅" — needs `PYTHONUTF8=1`; with `python -I` the env var is dropped → cp1252 UnicodeEncodeError.
- Gaia TAP 500s on wide+faint queries: `query_gaia_field` retries then chunks hexagonally (7 cells R/2); offline cache lookup picks the DENSEST covering field (angular coverage + RA wrap).
- Stale benchmark masters (2026-11-16, card 47): `astro_masters/NGC7293_master{,_v2,_v3}.fits` contain **no stars** (peak/sky 1.14–1.75, aperture retention 0.046) because they were stacked `--registration-model translation`, which returned (0,0) for 11/19 frames whose true dither was 58–79 px. Use `astro_masters/ngc7293_825_star_2key.fits` (peak/sky 13.55, PCC n_good 763). `pcc_v2` now refuses such input (`no_stellar_signal`); audit any master with `scripts/probe_psf_chromatic_20261116.py --master <file> --frames "<raw glob>"`.
- Registration zero-lag collapse is **session-scale, not per-frame** (card 48, 139 pairs): consecutive Helix LP frames register fine (20/20, star support 0.71–0.85), but at baselines ≥2–5 min `cfa.estimate_translation_hierarchical` returns (0,0) for 15/16 (stride 25) while the static pattern holds the whole surface (origin/global response 1.00 vs 0.03 on M45). The measured arbiter is **star-pair support of the accepted answer** — bad pairs ≤0.011, good ≥0.593 (54× margin, invariant to tol 1–3); peak-shape rules (origin branch 36/53, zero-lag ratio 0/13) are **not** sufficient.
- **Star-support registration gate is ON by default** (card 48b, 2026-11-16): `astrostack/registration/support.py` arbitrates translation shifts in `fits_stack._estimate_registrations` (CPU + GPU batch, policy = **cull the frame**), and `stacking/drizzle_v2_stack` (policy = **raise**). Consequences when working here: `REGMETH` can now read `PHASE+SUPPORT`; HISTORY gains `REG nnnn support=… state=override`; the registration cache is **version 2** (`support:null` must load as NaN — a `float(None)` there silently killed cache reuse once, caught by `test_sentinel_repair`'s version pin); telemetry event `registration_support`; env `ASTROSTACK_REG_GATE=off|warn` (off prints one loud notice). **All three routes are covered** (card 49, 2026-11-16): `--engine fused` (and `auto` when eligible) runs a **two-stage** gate — stage 1 `blockmean_probe(lum, 2)` on device + `support.probe_gate` (2.1 MB/frame, 15-30 ms on healthy fields), stage 2 only for frames the probe cannot pass, which calls the *same* `gate_translation_estimate` the tiled route uses. Measured on 77 real pairs: placed support 0.611-1.000 vs flagged 0.000-0.052 (12x margin, 0/46 false alarms, 0/31 misses), but the probe's own winner differs from native by up to 2.8 px — so the probe may decide, **never** answer; `blockmean`, never `plane[::s]` (striding loses 72 % of centroids at s=4, 97 % at s=8 → blind gate). Fused policy = **raise** (dropping a frame would desync its path list/resume). Acceptance on Helix LP stride 25: fused-on vs tiled median |Δ| **0.000 ADU**, corr 0.99999, peak/sky 9.02 vs 5.56 with `ASTROSTACK_REG_GATE=off`; header `REGGATE=PROBE|PROBE+SUPPORT|REPLAYED|OFF|NOT_APPLIED`. Per the standing CPU-first directive (doctrine #10, restated 2026-11-16), the GPU-bound leftovers — N-49a fused acceptance on ≥16 frames, `test_fused_warp_parity.py` on a free GPU — are **deferred, not dropped**: fused is a fast path, so without it nothing is lost but throughput. Verified on real data (tiled CPU, 4 frames, stride 25): gate on → `REGMETH=PHASE+SUPPORT`, peak/sky 8.97, 124 NaN px; `ASTROSTACK_REG_GATE=off` → `PHASE`, 7.82, 4320 NaN — the two `(0,0)` frames were repaired by `star_map`/`mode` at 77–79 % star support (residual 0.76–1.01 px). Tests: `tests/test_registration_support.py` (29). Reproduce: `PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_registration_zerolag_20261116.py --frames "<glob>" --stride 25 --max-pairs 16`; probe-scale sweep: `scripts/probe_fused_gate_probe_20261116.py`.
- **GPU test coverage is conditional on the machine — S23 shipped through that hole** (2026-11-16): `tests/test_fused_warp_parity.py` **skips itself while any other process holds the GPU** (here `steam.exe`), so the card-39 device twins had 0 % coverage while the suite stayed green at 1600+ tests. R1 (`4a275d6`) then replaced `cp.asarray` with `staged_upload`, whose `np.ascontiguousarray(cupy_array)` raises `TypeError: Implicit conversion to a NumPy array is not allowed` — **every** tiled-GPU device-warp stack died (`_stack_band_device_warp` → `add_frame_batch_device`). Fixed; rule going forward: any device twin whose contract gates production output needs a **CPU-runnable** pin (`tests/test_staged_upload_device_passthrough.py` uses a stub `cp`), and a `SKIPPED GPU busy` line in the suite is not a pass.
- Real stacked masters can contain **NaN** where no input frame covered the pixel (tiled stack of heavily dithered Seestar LP frames: 124 G-channel NaN = 1.5e-5). Any statistic that reduces the raw array (`np.median`/`np.max`) silently returns NaN — that made `star_integrity` report `peak/sky = 0.00` and **refuse a good master** (fixed 2026-11-16: finite-sample statistics + reported `nan_fraction`, refuse only above 0.5). Rule: treat NaN as a state, not a value, in every image-level gate.
- `StarIntegrity.n_peaks` is **not** a registration-quality metric: a misaligned stack turns one star into several local maxima, so the count can *rise* while the PSF degrades (measured Helix stride-25 A/B: gate off 160 peaks / peak/sky 7.82 vs gate on 126 peaks / 8.97). Use peak/sky, FWHM or aperture retention to judge alignment.
- **The RAM autopilot is a fourth registration route** (AP-1, `c08164f`): `integration/pipeline.py::_estimate_shift` (GUI + `cli_advanced stack`) calls `registration.support.measure_translation_support` — the same formula and the same `SupportGateParams` as `arbitrate`, but **veto-only** (no repair: this engine warps with the shift it is handed) and **keyed on the rung**, `metadata["pc"] or method == "dft"`. Keying on `transform_matrix is None` was wrong and made the veto dead code while the unit test stayed green — the PC rung returns a pure-translation matrix (`registration/pipeline.py:760`); a fake must carry the production shape. Real A/B (`--reg-method dft`, 4 Helix LP frames at +68/+108/+335 s): gate off → 4 frames, peak/sky 1.18, 0 star peaks; gate on → 1 frame, peak/sky 13.76, 64 peaks. Star-poor frames are accepted but recorded `UNVERIFIED` in `fallback_reasons`; `reg_support`/`reg_state` land in the per-frame report.
- **`auto_finish` can kill a whole one-command run** (S25/AP-17, open): with no CUDA ExecutionProvider the denoise step raises `StackError: onnxruntime session fell back to CPU…` **after** the stack is done, so `cli_advanced stack` produces nothing on such a machine. Loud is right, fatal at the last cosmetic step is not — the fix is a **named** fallback (N2V-on-CPU or NL-means, reason in the report), never a silent one.
- **Never compare metrics computed on planes of different sampling** (card 50, measured 2026-11-16): the first harness put Siril's stacked **CFA** through a green-photosite mean (H/2 × W/2) and our master through its full-resolution RGB green channel; the table then claimed Siril found 4× more stars on M45 (207 vs 826) while at equal sampling it is 842 vs 826. Debayer the competitor's mosaic with the *same* debayer before any pixel-scale metric; keep the green-mean plane only as a within-CFA diagnostic.
- **Siril scales its stacked master to ~[0,1]** (measured sky_level 0.018 against our 1200 ADU) ⇒ absolute-ADU metrics are meaningless across the two; compare `bg_gradient_pct` (% of sky), σ-relative SNR and pixel-scale widths, never raw ADU.
- **Siril headless facts** (1.2.6, `siril-cli -d <dir> -s <script>`): star registration needs **≥6 stars** else it dies with `atRecalcTrans: only 5 stars in list(s), require at least 6` (NGC 7023 → no master at all, while AstroStack stacked 20 frames in 6.1 s); `stack` must target the **`r_`** sequence (`stack r_seq rej 3 3 -norm=addscale`) after `seqapplyreg` or it reports "registration data … more than simple shifts"; copied inputs must not share the sequence prefix or the loader refuses ("doesn't start at the frame number 0 with the specified fixed size index"); mixed `EXPTIME` in one folder is rejected by our fused route too, so the harness picks one exposure class (`--offset` takes a different slice — the first 20 of the 825-frame Helix folder are the same files as `bench_siril/in`).
- **The autopilot recommends more than it consumes** (card 51 §1, 2026-11-16): `recommend_config` returns 19 keys, `auto_configure` uses 10; `debayer_method`, `denoise_method`, `deconv_method`, `source_extraction`, `quality_mask`, `device`, `tile_mb` are produced and dropped. Consequences found while mapping them: `registration="star"` is hardcoded (`agent.py:472`) while `registration_model != "star"` is one of the 14 drizzle-v2 clauses (`cli.py:1713-1741`) — so **whenever the brain recommends drizzle it also blocks the better drizzle engine** (pinned by `tests/test_pilot_plan.py`). Fix that (AP-7) before AP-4 claims the drizzle win.
- **Current standing vs Siril (card 50, 4 fields × 20 frames, both at defaults): NOT yet ahead on image quality.** We win `fwhm_px` 3/3 (−1.8…−3.9 %), `bg_gradient_pct` 3/3, robustness; we lose `delta_e_sky` by 3–8× (open **AP-18**, gate of AP-5) and `n_stars` by 19–25 % on Helix while being sharper (open **AP-19**, gate of AP-7); `snr_per_sqrt_s` ~tie. Quote the matrix, not adjectives.
- Seestar blue channel is **not** broader than red: measured Δσ(B−R) = 0 ± 0.04 px on 4 fields; Δconc says RED is the extended one. PCC gains are instead dominated by estimator choice (10–25% in K, up to 2.9× in scatter), white reference (18% on K_R) and sample depth — not by chromatic aberration.
- Job GPU/train dài (Alcyone, stack 800+ frame) phải launch **console-detached** (`DETACHED_PROCESS`, dùng `astro_models/_launch_detached.py` + `_supervise.sh`). Intel Fortran RTL (MKL) abort `forrtl: error (200) ... window-CLOSE event` khi console window bị đóng — đã mất 3 run vì lỗi này (2026-11-09). Không launch từ shell bạn sẽ đóng.
- Sau `--resume`, `status.jsonl` có step đi ngược → guard/analyzer phải cắt tại resume boundary cuối, không trộn segment.
- CUDA C++ policy (ADR 2026-11-07): default route = CuPy RawKernel/RawModule + NVRTC in-source (no SDK; C++17 patch in gpu/__init__.py); T2 gate = ≥2× canary + parity ≤1e-6 + loud fallback; nvcc 13.4 + MSVC 2022 installed (T3 deferred); "naive C slower than NumPy" (2026-11-05) was algorithmic (qsort vs introselect), not language.

## Testing with real data

Test with 5 raw frames from `D:\Users\LENOVO\Downloads\M 45_sub-20261024T190531Z-1-002\M 45_sub`:
```
mkdir test5 && copy first 5 .fit files into test5
PYTHONPATH=src python -m astrostack.cli stack test5 test5_out.fits --register-grbg --registration-model translation --overwrite --tile-mb 64
```
Verify channel means are balanced (no color cast) and preview renders structure.
