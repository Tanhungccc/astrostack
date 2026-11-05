# Ops Baseline — 2026-11-06 (AI 2 Sentinel)

Repo: D:\tapcode\AstroStack · Runtime: `py -3.13` only · Companion: `reports/sentinel_probe/PROBE_RESULTS.md`

## 1. Pre-flight (00:39, before any probe)

| Item | Value |
|------|-------|
| GPU | NVIDIA GeForce RTX 5060 Laptop, driver 617.42, CUDA UMD 13.4, WDDM |
| GPU state | 48 °C, P0, 13/115 W, 0 % util, **0 MiB / 8151 MiB VRAM, no compute processes** → GPU probes cleared |
| CPU | AMD Ryzen 9 8940HX, 16C/32T, load 21 % |
| RAM | 15.3 GB total, 5.8 GB free (62.1 % used) |
| Interpreter | `py -3.13` → 3.13.17 (MSC v.1944 x64) ✓ |
| CuPy note | harmless UserWarning "CUDA path could not be detected" on import; all GPU ops succeeded |

## 2. Test-suite baseline (regression reference for today)

Command: `py -3.13 -m pytest -q` (repo root)

```
750 passed, 2 skipped, 79 warnings in 251.33s (0:04:11)
```

- Matches the expected ~750 passed / 2 skipped. **Zero failures, zero errors.**
- Warnings reviewed, all benign: `RuntimeWarning: overflow encountered in cast/power` from
  `src/astrostack/guards.py:156/317` (intentional overflow tests in test_guards.py);
  astropy `VerifyWarning: Keyword name 'fromSCLIP' … HIERARCH` (FITS-card nit from
  rejection-map headers, tests/test_rejection_map_fits.py and 9 others).
- Ops observation: the run modifies the **tracked** file
  `AstroStack/reports/acceptance_825/.astrostack-telemetry.jsonl` → working tree dirties
  itself on every suite run (consider .gitignore / relocate telemetry; not done by me).

## 3. GPU management check

- Standing directive respected: nvidia-smi checked before and between GPU work; no compute
  processes at any point; the CUDA probe ran only after the suite (which itself may touch the
  GPU) had fully exited.
- CUDA backend construction + full probe pass on RTX 5060 (cupy-cuda12x); `recommended_batch_size`
  = 8 for 256×256 tiles; results bit-identical to numpy emulation of the same math.

## 4. Probe verdict (details in PROBE_RESULTS.md)

Suspected P0 (batch-local sigma-clip on CUDA) **partially confirmed, not outright P0 at
defaults**: trail rejection intact for A ≥ 6σ; A=4σ leaks ~0.14 σ_final (3× CPU). The always-on
divergence is **clean-sample false-rejection inflation: 3.42 %/sample = 12.7× theory, 84 % of
pixels lose ≥1 sample, max|Δ| CPU↔CUDA = 5.1 ADU (2.05 σ_final)**. Genuine P0-candidate: at
`recommended_batch_size` ≤ 2 (large tiles / low VRAM) CUDA sigma-clip rejects **nothing** —
a 100σ trail leaks at full 12.5 σ_final (measured 31.18 vs 31.25 ADU theory).

## 5. Junk-code inventory (nothing deleted — candidates only)

### 5.1 Unused imports (AST scan, `reports/sentinel_probe/check_unused_imports.py`)

- `src/astrostack/backends.py` — clean (only `__future__ import annotations`, intentional).
- `src/astrostack/pipeline.py` — clean (same).
- `src/astrostack/fits_stack.py` — three genuine unused imports:
  1. line 36: `estimate_translation` (only `estimate_translation_hierarchical` used, line 2325) — **safe** (no re-export consumers anywhere in src/ or tests/).
  2. line 54: `from astrostack.color_calib import color_calibrate` — **safe** (zero references in file, no re-export consumers).
  3. line 230: `OPEN_FITS_LIMIT as _OPEN_FITS_LIMIT` — imported "to keep the historical name used in this file's helpers" per its own comment, but **never used** — **safe but deliberate-looking**: confirm intent before removing.
- `astrostack_native` references: **none** anywhere in src/, tests/, pyproject.toml, build_exe.py. Clean.

### 5.2 Stray repo-root files (D:\tapcode\AstroStack)

| File | Size | Git | Disposition |
|------|-----:|-----|-------------|
| `open_3d_architecture.bat` | 49 B | untracked | **safe** to delete/move (opens docs\10_ARCHITECTURE_3D.html; docs dir not present at that path) |
| `proto_blend.fits` | **99.5 MB** | untracked | **safe** to delete — probe output artifact, largest single piece of junk in repo |
| `proto_blend.jpg`, `proto_mean.jpg`, `proto_p90.jpg` | 9.0–9.5 MB each | untracked | **safe** to delete (same probe session) |
| `RESEARCH_BATCH_REJECTION.md`, `RESEARCH_NOVEL_REJECTION.md` | 38/20 KB | untracked | **review** — research notes; archive under reports/ rather than delete |
| `run_milkyway.py`, `run_ab_milkyway.py` | 0.7/6.2 KB | **tracked** | **unsafe to delete outright** — tracked, unreferenced by anything else; decide keep-vs-remove deliberately |
| `AstroStack.bat` | 67 B | tracked | **unsafe**, and it launches with bare `python -m astrostack.gui.main_window` (violates the never-bare-python rule) — candidate to fix to `py -3.13` |
| `README_VI.md` | 4 KB | tracked | keep (docs) |

### 5.3 TODO/FIXME density

**Zero** TODO/FIXME/XXX/HACK comments across all 94 `src/astrostack/**/*.py` files. Clean.

### 5.4 Prioritized cleanup candidates

1. **safe** — delete `proto_blend.fits` + 3 `proto_*.jpg` (~127 MB) from repo root.
2. **safe** — delete `open_3d_architecture.bat` (dangling target).
3. **safe** — drop the 2 clearly-dead imports in `fits_stack.py` (lines 36, 54); decide on `_OPEN_FITS_LIMIT` (line 230).
4. **review** — move `RESEARCH_*.md` into `reports/` or docs; untrack-or-keep `run_*_milkyway.py` deliberately.
5. **review** — `AstroStack.bat`: bare `python`; telemetry JSONL tracked and dirtied by every test run (relocate/ignore).

## 6. Verdict — is the system running smoothly?

**Yes, with two flagged items.** Environment healthy (GPU idle/cool, RAM OK, py -3.13 intact),
suite at full expected strength (750/2, 0 failures, 4:11), no astrostack_native leftovers, zero
TODO debt, source imports essentially clean. Flags: (1) the CUDA sigma-clip batch behavior
documented in PROBE_RESULTS.md — material false-rejection inflation at batch=8 and a hard
degeneracy at batch ≤ 2; (2) repo-root clutter with ~127 MB of untracked probe artifacts.
