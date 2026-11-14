# R9 — Build / Release Risks: PyInstaller exe (PySide6 + CuPy + ORT-GPU), GUI viewer, licensing, validation gates

- Date: 2026-11-07 · Author: AI1 (research, READ-ONLY + web)
- Scope: plan v5 §4 (GUI), §5 P8 ("Exe rebuild 3.13 + REA-verify + THIRD_PARTY_NOTICES + release"), §7 quality gates.
- Method: source inspection + local empirical probes on `py -3.13` (this machine) + web sources (URLs inline).

---

## Tóm tắt (Executive summary)

1. The current `dist/AstroStack` (3.7 GB) was built with **Python 3.10** (`python310.dll` inside `_internal`; `astrostack.spec` has Python310 absolute paths). Plan P8 requires a 3.13 rebuild — the existing artifact is not a 3.13 build.
2. **`pyinstaller` is NOT installed in the 3.13 environment** — the rebuild cannot run `build_exe.py` yet.
3. Empirical probe: on 3.13, `cupy-cuda12x==14.2.0` **only depends on `cuda-pathfinder` + numpy** (no `nvidia-*` DLL packages auto-installed). `cupy.fft` fails standalone: `DLL load failed while importing cufft`. It only works inside the app because `astrostack.gpu._register_cuda_dlls()` adds `torch` 2.11+cu128's bundled `torch/lib` (contains `cufft64_11.dll`). **torch is not shipped in the exe** → the 3.13 exe would crash on any GPU FFT registration unless the nvidia DLL packages are explicitly installed and bundled.
4. `onnxruntime-gpu` is installed but **missing from the bundle** (AI denoise disabled in the shipped exe); cuDNN 9 DLLs are not bundled anywhere.
5. Size is dominated by `--collect-all PySide6` (addons: 3D/WebEngine/multimedia) and full nvidia CUDA lib set. Pruning can realistically cut ~3.7 GB → ~1.5-1.9 GB.
6. Standard GitHub-hosted Windows runners have **no GPU**; GPU parity/CI needs a self-hosted runner (this RTX machine) or Enterprise larger runner; CPU tests can run fully hosted.
7. Licensing: all binary deps are permissive (BSD/MIT/Apache) except **PySide6/Qt = LGPL-3.0** (dynamic-link compliance) and **NVIDIA CUDA DLLs** (NVIDIA redistribution EULA). Ideas-only ports (Siril GPLv3 etc.) carry no source obligation if no code was adapted — attribution line suffices.

---

## 1. PyInstaller + CuPy + ONNX Runtime GPU + PySide6 on Windows

### 1.1 CuPy hook status (PyInstaller ≥ 6)

- There is **no official cupy hook** in `pyinstaller-hooks-contrib` (confirmed: `hook-cupy.py` 404) nor in PyInstaller core. `--collect-all cupy` is the community workaround.
- **Known regression (PyInstaller 6.0.0, issue #7988, closed):** in v5, `collect_all("cupy")` swept `.pyd` files as `datas`; in v6 `.pyd` are treated as extensions and must land through `hiddenimports` via `collect_submodules()`, which **requires cupy to be importable at build time** (i.e. CUDA DLLs resolvable during the build). Failure symptom at runtime: `ModuleNotFoundError: No module named 'cupy._core._carray'`. Mitigation: run the build in the full GPU environment (this machine qualifies) and keep `--collect-all cupy/--collect-all cupy_backends` (already in `build_exe.py`).
- Optional missing-DLL warnings (`cuTENSOR`, `CUSPARSELT`, issue #7873) are benign (CuPy degrades gracefully); they already appear in legacy builds.
- `cupy_backends/cuda/libs/*.pyd` (cublas, curand, cusolver, cusparse, cutensor, nvrtc) are extensions, not data — they must be importable at build time; the current hidden-import list covers them.

### 1.2 PySide6 hooks

- PyInstaller core ships `hook-PySide6.py` (single-bindings guard, `shiboken6` hidden import, extra binaries) and the plugins (platforms/imageformats/styles/…) are collected via the package hooks — plugin dirs like `platforms/qwindows.dll` are included (verified present in current dist).
- **Size trap:** `--collect-all PySide6` bundles the whole `PySide6_Addons` (Qt3D, QtWebEngine, QtMultimedia, qt3d/designer/sqldrivers/… plugins). Current `_internal/PySide6` = 654 MB. Only `QtWidgets/QtGui/QtCore/QtOpenGL` + `platforms`, `imageformats`, `styles` are needed (~200-250 MB est.). Replace `--collect-all PySide6` with targeted `--collect-submodules PySide6.QtWidgets PySide6.QtGui PySide6.QtCore PySide6.QtOpenGL` + `--collect-data PySide6` filtered to the plugin dirs actually used (a small `hook`/`: or post-build prune script).
- PySide6 6.12.0 (installed) works with PyInstaller 6.x; keep `console=False` + `disable_windowed_traceback=True` for diagnosing startup failures on user machines.

### 1.3 ONNX Runtime GPU

- `hook-onnxruntime.py` in hooks-contrib only collects `onnxruntime/capi` provider plugin DLLs. The GPU build additionally needs `onnxruntime_providers_cuda.dll`/`_shared.dll` plus **cuDNN 9 + cuBLAS 12 DLLs** (see §2.3). CuPy's `_register_cuda_dlls` does not cover cuDNN — ORT's own `onnxruntime.preload_dlls()` should be used in the frozen app.
- Known ORT issue #24719: `onnxruntime-gpu` fails to find CUDA DLLs when CUDA is not installed globally — exactly the release risk on end-user machines without a CUDA toolkit.
- **Both `onnxruntime` and `onnxruntime-gpu` 1.31.1 are installed on the dev env** — the packages overwrite each other's files; keep only `onnxruntime-gpu` in the build env (it contains the CPU EP too). The app code already falls back to `CPUExecutionProvider` when CUDA EP is unavailable (`ai/onnx_denoise.py:107-110`).
- If AI denoise ships, bundle `nvidia-cudnn-cu12` + `nvidia-cublas-cu12` DLLs (≈0.5-0.7 GB) or drop the feature from v1.

### 1.4 Flags / runtime DLL summary (recommended build line)

```
--noconfirm --windowed --onedir
--paths src
--collect-all cupy --collect-all cupy_backends --collect-submodules cupyx
--collect-submodules PySide6.QtWidgets PySide6.QtGui PySide6.QtCore PySide6.QtOpenGL
--collect-submodules astropy cv2 scipy skimage   (keep; astropy data via --collect-data astropy)
--collect-all nvidia   (DLLs under _internal/nvidia/<pkg>/bin)
--add-binary <cufft64_11.dll etc.>   (already automated for nvidia/*/bin)
--hidden-import graphlib fastrlock ...
```
- Keep `onedir` (onefile slower startup + bigger temp extraction; SmartScreen often flags unsigned onefile).
- The app must call `_register_cuda_dlls()` (already at `gpu/__init__.py:33`) at startup — it handles frozen layouts (`_MEIPASS`/`_internal`).

---

## 2. Python 3.13 + cupy-cuda12x + NVIDIA driver

### 2.1 Wheel availability
- `cupy-cuda12x==14.2.0` ships `cp313-win_amd64` (98.8 MB) — 3.13 Windows is supported. (Also cp310-314.)
- cupy 14.2's dependency is now just `cuda-pathfinder (1.8.5, Apache-2.0)` + numpy — **no nvidia-* DLL packages are pulled automatically** (verified via `pip show`). This is the single biggest change vs the legacy 3.10 env, which had the full nvidia pip set.

### 2.2 Empirical GPU state on this machine (3.13)
| Probe | Result |
|---|---|
| `cupy.cuda.runtime` | OK (device 1) |
| `cupy.cuda.memory`, `cupy.cuda.compiler._NVRTCProgram`, `cupyx.scipy.ndimage` | OK |
| `cupy.fft.fft2` (p) | **FAIL: DLL load failed while importing cufft** |
| `from cupy.fft import fft2` | import OK, first call raises ImportError |
| + `os.add_dll_directory(torch/lib)` (torch 2.11+cu128 bundles `cufft64_11.dll`) | OK |
| `CUDA_PATH` env | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4` (system CUDA is 13.4; cupy 12.x expects 12.x libs) |

- Root cause: no `nvidia-cufft-cu12` (etc.) installed in the 3.13 env; the only reason tests pass is `_register_cuda_dlls()` discovering torch's bundled CUDA 12.8 DLLs. **This is a hidden environment dependency — not reproducible in a shipped exe (torch not bundled).**
- Also on 3.13, `cupy.cuda.cublas`/`cusolver`/`cusparse` module-level probes fail (they live in `cupy_backends/cuda/libs` .pyd + require DLLs). AstroStack code only uses `memory`/`compiler`/`ndimage`/`fft` — but the FFT dependency is load-bearing for `registration_gpu.py:728-755`.

### 2.3 Required actions for the 3.13 rebuild env
Install matching 12.x nvidia packages (versions align with cupy 14.2's CUDA 12.x):
```
py -3.13 -m pip install nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
    nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-nvjitlink-cu12 \
    nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12
```
(or `cuda-toolkit` meta). Then verify `cupy.fft.fft2` works standalone (no torch), and ensure `collect_cuda_binaries` picks them up (patterns already match `nvidia/*/bin/*.dll`).

### 2.4 Driver requirements (end users)
From NVIDIA CUDA release notes (Windows x86_64 minimum driver):
- CUDA 12.0 → 527.41; 12.4 → 551.61; 12.6 → 560.76; **12.8 → 570.65**; 12.9 → 576.02; 13.0 → R580 branch.
- This machine: driver **617.42** (RTX 5060 Laptop) → fine for everything.
- Ship with a minimum-driver check ≥ 570.65 (CUDA 12.8) if ORT-GPU 1.31 (12.8/13.0 build) is included; cupy-cuda12x works on 12.x drivers ≥ 527.

---

## 3. GUI viewer: current state + minimal high-performance architecture

### 3.1 Current implementation (read)
- `src/astrostack/gui/main_window.py`: `ImageView(QGraphicsView)` + `QPixmap`/`QImage`; preview panel with 180 ms debounced re-render; controls: stretch combo (auto/native/manual/linear/ghs), mono, AWB, manual lo/hi %, asinh q, GHS D, black point slider, SCNR, starless, annotation, CFA override, per-channel status.
- `src/astrostack/preview.py` (881 lines) is the render engine:
  - `_fits_to_display_array` (legacy): linear/asinh/mtf stretch on float64 with percentile window (deprecated path).
  - `render_display_asif` (REA-verified ASIFitsView-faithful): raw-scale, no pedestal removal; AWB gray-world; **4096-bin histogram statistics** (`asif_auto_params`: median+MAD, black = median − 2.8σ_MAD, midtones solved to screen 0.15, white = full scale); **65536-entry uint16 LUT** per channel (`asif_lut`) applied by integer indexing; `/257` → uint8. Handles 12-bit (Seestar) via 16× scale heuristic.
  - `render_display_uint8`: bg neutralization + luminance-shared stretch (GHS/asinh/MTF) with color-ratio preserving gain `K = S(L)/L`.
  - `stretch.py` (391 lines): pure NumPy `ghs_curve/asinh_curve/mtf_curve`, `background_neutralization`, `color_preserving_stretch`, `stretch_to_8bit`.
- Downsample-first (`max_dim=2048` step) then full-array numpy; no tiling for display.

### 3.2 Reference patterns (web + local Siril source)
- **Siril GTK4** (`siril-master/src/gui-gtk4/image_display.c`): display pipeline is a **per-channel BYTE LUT** (`lut[sv]`, `lut[roundf_to_WORD(...)]`), with a high-precision mode using 16-bit remap tables `gui.hd_remap_index[3]` (initialized in `src/main.c:336`); lazy per-tile materialization with mip levels; the LUT is the single place the stretch curve lives.
- **ASIFitsView** (reference app, REA-dissected — see `reports/research_20261107/siril_full_rea_dissection.md` and REA notes in `preview.py`): auto-stretch = histogram stats (median, MAD) → black/midtones/white → 16-bit LUT → `>>8`; AWB on-open; identity shortcut when stretch = {0, 0.5, 1}.
- Common pattern (Siril/ASIF/PixInsight-style): **once per dataset** compute stats; **per parameter change** rebuild LUT (65536-entry) not full image math; index LUT → uint8; keep source array in native float32/16-bit domain.

### 3.3 Minimal architecture proposal (keep current, add gaps)
1. **Centralize on the 16-bit LUT model** (already in `asif_lut`): every mode (auto/manual/linear/ghs/asinh/native) produces `(black, midtones, white)` or a 65536-entry LUT; then render = `lut[src16]` → uint8. This removes the duplicated float math in `render_display_uint8` for interactive use.
2. **Cache statistics per load** (4096-bin hist on the downsampled luminance, computed once on open); slider moves only rebuild the LUT (µs) and re-index (~10-20 ms at 2048²).
3. **Tiled/lazy display for ≥ 4k images** (Siril tiling): keep a `float32` downsampled pyramid (mip 0=full at 1:1, mip 1=half, …); when zoomed out use the appropriate mip; render only visible tiles (e.g. 512²). Bounded memory and smooth pan.
4. **Histogram panel**: draw from the cached 4096-bin histogram (no recompute); overlay per-channel stats; optional log-scale y.
5. **ICC / color management**: output `QImage.Format_RGB888` already; set `QColorSpace` for sRGB; do NOT do per-frame color space conversion — bake the display transform into the LUT path. Add an "ICC profile" metadata pass-through only at export (FITS has no embedded ICC; keep display-only).
6. **Interaction budget**: re-render ≤ 50 ms full at 2048², ≤ 20 ms incremental; use `QTimer` debounce (already 180 ms) plus `RenderHint` `SmoothPixmapTransform` only when zooming.
7. Keep the REA-verified ASIF semantics as the default "auto" (already implemented); label GHS/asinh as separate modes (already done).

---

## 4. Licensing compliance & THIRD_PARTY_NOTICES

### 4.1 Idea-porting (no code copy)
- Siril (GPLv3), DSS (BSD-3), ASTAP (MPL-2.0), SerStacker (CC0), OpenSkyStacker (MIT), AstraLite (MIT), Nightlight (GPLv3): if only algorithms/formulas/concepts are ported, **no copyleft obligations** — but include a "Design inspiration" section in the notices naming these projects (attribution is good practice; GPLv3 applies only to verbatim/derived code).

### 4.2 Installed binary dependencies (empirical, from dist-info metadata)
| Package | License | Notice duty |
|---|---|---|
| numpy 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 (per-component) | include BSD text |
| scipy 1.18.1 | BSD-3-Clause | include |
| astropy 8.0.2 (+ astropy-iers-data) | BSD-3-Clause | include |
| opencv-python-headless 5.0.0 | Apache-2.0 (bundles IJG/BSD components) | include Apache text |
| scikit-image | BSD-3-Clause | include |
| cupy-cuda12x 14.2.0 | MIT | include |
| cuda-pathfinder 1.8.5 | Apache-2.0 | include |
| PySide6 6.12.0 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | LGPLv3 dynamic-link compliance |
| onnxruntime / onnxruntime-gpu 1.31.1 | MIT | include (GPL had NVIDIA CUDA DLL deps → NVIDIA EULA) |
| torch 2.11.0+cu128 | BSD-3-Clause (dev-only, not shipped unless bundled) | include if bundled |
| pandas / matplotlib / Pillow | BSD-3-Clause / matplotlib license / MIT-CMU | include |
| nvidia-* pip DLLs (cublas/cufft/curand/cusolver/cusparse/nvjitlink/nvrtc/runtime) | NVIDIA software license (redistributable) | include NVIDIA license/EULA notice |
| Python 3.13 runtime / MSVC VCRUNTIME | PSF license / Microsoft redistributable | include PSF + VC runtime notices |

### 4.3 LGPL-3.0 (PySide6) obligations
- App links Qt dynamically → compliance = (a) include LGPLv3 license text, (b) provide a way for users to relink: keep libs as separate DLLs in `_internal` (don't statically merge) and document that replacing `Qt6Core.dll` etc. must be possible, (c) include a written "license notice and source availability" statement in THIRD_PARTY_NOTICES (Qt source offer link). No app source release required under LGPLv3 dynamic linking (Qt is unmodified upstream DLLs).

### 4.4 THIRD_PARTY_NOTICES checklist (for the release)
1. Section per package: name, version, license, copyright line, link to license text (embed full text for BSD/MIT/Apache/LGPL — do not link-only).
2. NVIDIA CUDA/cuDNN redistribution notice (if DLLs shipped).
3. Design-inspiration paragraph (Siril/DSS/ASTAP/SerStacker/OpenSkyStacker/AstraLite/Nightlight).
4. Build toolchain: PyInstaller (GPL-2.0+ — used at build time; bootloader binary is GPL → distribute the GPL-2.0-or-later notice and source offer for the bootloader; PyInstaller's licensing boilerplate exists for exactly this), PSF license for Python runtime.
5. Caution: do **not** copy GPL code from Siril; keep provenance comments in docstrings (doctrine 6). The README/GUI "About" should contain a "Licenses…" button opening the notices file.

---

## 5. Validation gates & CI

### 5.1 Suite reality
- `tests/` has 893 `def test_*`; collected run = 910 (parametrization), primary runtime `py -3.13`. GPU sections self-skip when `nvidia-smi` reports busy GPU or CuPy feature absent — **silent skip risk**: on 3.13 today cupy FFT is broken outside the app bootstrap, yet GPU tests pass only because pytest imports `astrostack.gpu` (which registers torch's CUDA DLLs). Gate: after building, **run the GPU tests in the frozen-app context** (not just pytest).
- GPU tests must run **strictly sequential** (existing `skip_if_gpu_busy()` + shared artifacts). Do not enable `pytest-xdist` on the GPU job.

### 5.2 CI topology (GitHub Actions)
- Standard hosted `windows-latest` runners: **no GPU** (docs: GPU only via "larger runners"/Enterprise custom VMs). Therefore:
  - Job 1 (hosted, every PR): CPU suite `py -3.13 -m pytest -q` (skip GPU) + lint + `build_exe.py` smoke (compile only).
  - Job 2 (self-hosted, label `gpu-win`, this RTX 5060 machine; nightly + release): full suite incl. GPU parity, determinism sha256, canary (`scripts/bench_canary.py` — gate ≥2× measured, regression >5% reject), and **exe smoke test**: run the built `AstroStack.exe` with `QT_QPA_PLATFORM=offscreen` + a `--self-test`/CLI stack on the real 5-frame set (`M 45_sub`), assert output sha256 matches expectations.
  - Job 3 (release): artifact upload + license notice check (script asserts THIRD_PARTY_NOTICES exists and lists every frozen package), `pyinstaller` clean-venv rebuild with pinned versions, final size budget check (<2.5 GB hard gate, <1.8 GB target).
- Determinism: pin `PYTHONHASHSEED`, seeds in tests already; sha256 of GPU stacked output asserted in tests (they exist: `test_gpu_stack_determinism_identical_sha256`).

### 5.3 Release gates (checklist)
- [ ] `py -3.13` fresh venv with pinned `requirements-lock.txt`; `pyinstaller` installed.
- [ ] `cupy.fft` standalone probe passes (no torch).
- [ ] Suite 910 green on 3.13 (with GPU).
- [ ] Exe smoke GPU FFT registration (dft method) on real frames — NOT just pytest.
- [ ] `dist/AstroStack` size budget + pruning done.
- [ ] THIRD_PARTY_NOTICES complete; PyInstaller GPL bootloader notice included.
- [ ] Canary + parity gates logged in release notes.

---

## 6. Release roadmap — blocker/risk register

| # | Risk | Severity | Mitigation |
|---|---|---|---|
| 1 | `pyinstaller` missing in 3.13 env | **blocker** | `py -3.13 -m pip install pyinstaller pyinstaller-hooks-contrib` |
| 2 | cuFFT/cuBLAS/cuRAND/cuSOLVER/cuSPARSE DLLs absent in 3.13 env (cupy 14 no longer auto-installs nvidia-*) | **blocker** | install nvidia-12.x packages (2.3); probe standalone fft |
| 3 | Hidden torch dependency for CUDA DLLs is not shippable | **blocker** | bundle nvidia/*/bin (build_exe already does) and verify in frozen exe |
| 4 | GPU FFT crash in exe if DLLs missing (uncaught ImportError in `registration_gpu.py:728`) | high | startup self-check: `gpu_available()` must also verify fft; loud `StackError` fallback (doctrine 5) |
| 5 | `onnxruntime`(CPU) + `onnxruntime-gpu` both installed | medium | keep only -gpu in build env; document version pin |
| 6 | ORT-GPU needs cuDNN 9 not bundled | medium | ship `nvidia-cudnn-cu12` DLLs or gate the feature off |
| 7 | Bundle size 3.7 GB (PySide6 addons 654 MB; nvidia 2.3 GB mostly cublas/cusparse/cusolver not needed for stacking) | medium | targeted Qt collection; only cufft/curand/nvrtc/runtime needed for stacking path (+cublas only if used); target 1.5-1.9 GB |
| 8 | Build disk/time (clean `dist` required; ~3× decompressed) | low | document; CI cleans dist |
| 9 | SmartScreen / unsigned exe | medium | code-sign (EV) before public release; onedir helps |
| 10 | LGPL-3.0 + NVIDIA EULA + PyInstaller GPL notice completeness | medium | §4 checklist |
| 11 | GUI tests with pytest-qt need display; offscreen on CI | low | `QT_QPA_PLATFORM=offscreen` |
| 12 | System CUDA_PATH v13.4 ≠ cupy 12.x (dev machine) | low | build env uses pip nvidia 12.x; `_register_cuda_dlls` registers them first |
| 13 | CPU-only fallback must survive GPU absence in exe (parity contract) | medium | existing tests `test_device_probe_gpu_absence_falls_back_to_cpu_same_output` rerun against exe |
| 14 | Time-to-release | medium | build ~10-30 min; smoke + GPU validation need self-hosted runner |

---

## Sources / URLs

- CuPy wheels: https://pypi.org/project/cupy-cuda12x/#files (14.2.0 cp313-win_amd64, 98.8 MB)
- PyInstaller cupy regression: https://github.com/pyinstaller/pyinstaller/issues/7988 (collect_all v5→v6 .pyd behavior; build-time importability)
- PyInstaller cupy missing optional DLLs: https://github.com/pyinstaller/pyinstaller/issues/7873
- PyInstaller hooks-contrib, onnxruntime hook: https://raw.githubusercontent.com/pyinstaller/pyinstaller-hooks-contrib/master/_pyinstaller_hooks_contrib/stdhooks/hook-onnxruntime.py
- PyInstaller core PySide6 hook: https://github.com/pyinstaller/pyinstaller/blob/develop/PyInstaller/hooks/hook-PySide6.py
- ORT CUDA EP system requirements (12.8/13.0 + cuDNN 9): https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
- ORT 1.31.1 wheels/reqs: https://pypi.org/project/onnxruntime-gpu/1.31.1/
- ORT CUDA-not-global issue: https://github.com/microsoft/onnxruntime/issues/24719
- NVIDIA minimum driver table (CUDA 12.x/13.0): https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html
- GitHub hosted runners (GPU only on larger runners): https://docs.github.com/en/actions/concepts/runners/github-hosted-runners
- Local: `siril-master/src/gui-gtk4/image_display.c` (LUT `lut[sv]`, `hd_mode` remap; init `src/main.c:336`), `src/astrostack/preview.py` (`asif_lut` 65536-entry, `asif_auto_params`), `src/astrostack/gui/main_window.py`, `src/astrostack/gpu/__init__.py` (`_register_cuda_dlls`), `build_exe.py`, `astrostack.spec`, `pyproject.toml`.
- Licenses (empirical dist-info): astropy BSD-3-Clause; opencv-python-headless Apache-2.0; numpy BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0; cupy-cuda12x MIT; cuda-pathfinder Apache-2.0; PySide6 LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only; onnxruntime(-gpu) MIT; scipy BSD-3-Clause; scikit-image BSD-3-Clause; torch BSD-3-Clause; pandas BSD-3-Clause; matplotlib (own license); Pillow MIT-CMU; astropy-iers-data BSD-3-Clause.
