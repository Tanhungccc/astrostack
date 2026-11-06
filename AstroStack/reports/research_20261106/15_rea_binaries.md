# 15 — REA Binary Analysis (Siril / ASTAP / ASIFitsView / AstroStack) — 2026-11-06

Method: REA CLI 6.8.0 (acts without MCP; Ghidra 12.1.4 available). Commands: `rea inspect-artifact`, `rea inspect-pe-imports`, `rea inspect-pe-resources`, raw keyword scan. Evidence bundles saved (`.evidence.json`).

## Results

| Binary | SHA-256 | Size | Format | Key imports / findings | Display keywords (counts) |
|---|---|---|---|---|---|
| `C:\Program Files\Siril\bin\siril.exe` | 440016ab… | 5.4 MB | PE64 amd64 | **libfftw3f_omp-3.dll (FFTW + OpenMP)**, ADVAPI32/Reg*, dbghelp/Sym*, GTK/GStreamer DLLs in bin | fits 437, stretch 290, asinh 124, histogram 85, bayer 89, debayer 64, autostretch 27, minmax 21 |
| `D:\astap\astap.exe` | 9b570dfc… | 5.2 MB | PE64 amd64 | kernel32 basic imports (mostly static-linked); resource dirs 8 | fits 180, stretch 46, bayer 45, histogram 19, gamma 3, asinh 1 |
| `D:\ASIStudio\ASIFitsView.exe` | c9848e26… | 1.96 MB | PE64 amd64 | **Qt5QuickWidgets.dll (Qt Quick/QML)** + Qt5 C++ (mangled symbols) | fits 142, bayer 72, stretch 39, debayer 37, histogram 28, **autostretch 25**, minmax 3 |
| `dist/AstroStack/AstroStack.exe` | 242e1e1a… | 27.4 MB | PyInstaller 2.1 | **python310.dll → built with Python 3.10 (stale)**; 5009 nodes, archive entries 17, integrity 0 contradictions | — |

## Findings

1. **ASIFitsView = Qt Quick (QML) app on Qt5** — rendering path likely Qt Quick scene graph (RHI/OpenGL). It ships **autostretch** (25×) — matches ZWO docs: auto-stretch default. Has bayer/debayer handling (72/37) and minmax. For display-engine design: Qt Quick GPU scene graph is the reference for smooth 100% zoom; our QGraphicsView raster path is fine for v1 but QML/GPU is the long-term option.
2. **Siril Windows build confirms FFTW + OpenMP** (`libfftw3f_omp-3.dll`) — so Siril's phase-correlation is threaded FFTW (matches source `fftwf_plan_with_nthreads`). Nice cross-check with vendored source.
3. **ASTAP** statically links most logic (no notable DLL imports beyond kernel32); string evidence confirms asinh/gamma/histogram present but light — consistent with its "board simple" FITS viewer.
4. **AstroStack.exe is stale** — PyInstaller with python310.dll, i.e. built under legacy `py -3.10`, not current primary 3.13. Must rebuild (`PYTHONUTF8=1 py -3.13 build_exe.py`), then re-verify with REA (expect python313.dll).

## Evidence bundles
- `rea_astrostack_exe.evidence.json` (18.5 MB)
- `rea_siril.exe.evidence.json`, `rea_asifitsview.exe.evidence.json`, `rea_astap.exe.evidence.json`

## Next deeper options (optional)
- Ghidra full decompile of **ASIFitsView** display/stretch routines (`rea function`/`decompile` + `rea search` requires opening binary via provider) — target the AutoStretch function to extract exact transfer math.
- `rea inspect-binary-layout` for section/symbol inventory per app.
