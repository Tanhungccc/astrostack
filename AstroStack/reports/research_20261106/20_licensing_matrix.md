# AstroStack — Third-Party Licensing / Compliance Matrix

Date: 2026-11-06. Scope: every third-party component AstroStack now uses or plans to adopt, for a **closed-source Windows exe** (PyInstaller onedir, per `astrostack.spec`). Licenses verified from primary sources on 2026-11-06 (repo LICENSE files, project READMEs, GitHub API SPDX metadata) unless marked "(well-known)".

Legend — type: P = permissive, C = copyleft, NC = non-commercial, Prop = proprietary. Risk: for shipping a closed exe.

---

## 1. Bundled Python dependencies (PyInstaller spec)

| Component | Version/scope | License | Type | Obligations | Risk / action |
|---|---|---|---|---|---|
| NumPy | >=1.24 (bundled) | BSD-3-Clause (well-known; GitHub SPDX quirk) | P | Retain copyright notice in binary distribution | Safe. Vendor notice |
| SciPy | >=1.10 (bundled) | BSD-3-Clause (verified) | P | Retain copyright notice | Safe. Vendor notice |
| OpenCV (`opencv-python-headless`) | >=4.8 (bundled) | Apache-2.0 (verified) | P | Include Apache license text + retain notices; explicit patent grant | Safe. Vendor full Apache-2.0 text |
| scikit-image | >=0.20 (bundled) | BSD-3-Clause (well-known) | P | Retain copyright notice | Safe. Vendor notice |
| astropy | >=5.3 (bundled) | BSD-3-Clause (well-known) | P | Retain copyright notice | Safe. Vendor notice |
| pandas | used by annotation/catalogs (bundled via astropy deps) | BSD-3-Clause (verified) | P | Retain copyright notice | Safe. Vendor notice |
| matplotlib | GUI extra | PSF / BSD-style (well-known) | P | Retain notice | Safe |
| PySide6 | >=6.6 (bundled GUI) | LGPL-3.0 **and** GPL-3.0 + Qt commercial | C | LGPL: dynamic linking only; must permit user to relink/replace Qt libs; provide relink instructions or object files; include LGPL text and copyrights | **Needs care.** PyInstaller already bundles Qt as separate `.dll`/`.pyd` (dynamic). Keep them unmodified, ship LGPL-3.0 text, state users may replace the Qt DLLs to relink. Do **not** statically link Qt into our code. Our app code stays proprietary |
| CuPy (`cupy-cuda12x`) | GPU optional | MIT (verified, LICENSE file) | P | Retain MIT copyright notice (Preferred Networks) | Safe. Vendor notice |
| Numba | not currently a dependency (planned?) | BSD-2-Clause (verified) | P | Retain notice | Safe if adopted |
| onnxruntime (`onnxruntime-gpu`) | used by `ai/model_manager.py`, `artifacts/deepghost.py`, `ai/onnx_denoise.py` | MIT (verified) | P | Retain MIT notice | Safe. Model weights are separate licenses (see §3) |
| PyTorch `torch` | dev-time N2V training + CUDA lib discovery (`gpu/__init__.py`) | BSD-3-style (well-known) + additional third-party notices; redistributes NVIDIA CUDA runtime under NVIDIA EULA | P/Prop | Keep torch's license files; keep NVIDIA EULA for bundled CUDA DLLs | Safe if vendor notices; NVIDIA part is proprietary but redistributable under EULA (do not modify DLLs) |
| NVIDIA CUDA runtime DLLs (`cublas`, `cufft` → `cudart`, `nvrtc`, `curand`, `cusolver`, `cusparse`, `nvjitlink`, `nvJitLink`) | bundled from pip `cuda-toolkit`/`nvidia-*` | NVIDIA proprietary EULA (proprietary) | Prop | Redistribution permitted under NVIDIA license agreement; include NVIDIA license; no reverse engineering; no modification | Safe as shipped wheels; vendor NVIDIA license text. Note `cufftw64_11.dll` exists (cuFFTW API) but we do not use FFTW itself |
| FFTW via **pyFFTW** | optional backend in `cfa.py` (`ASTROSTACK_FFT=pyfftw`) — **not bundled** by default | FFTW library = GPL-2.0-or-later (dual, commercial license available); pyFFTW wrapper = BSD-3-Clause | C | If you distribute FFTW DLLs, FFTW is GPL → source obligations for the GPL library (not your app, but you must offer FFTW source and comply) | **Avoid bundling.** Do not vendor FFTW in the closed exe. Default numpy/scipy FFT (pocketfft, BSD/MIT-style) satisfies the debayer path. Keep pyFFTW as an opt-in, user-installed performance path only |
| ZWO ASI SDK | **not used in code** (only a comment in `fits_io.py`); revisit if device control is added | ZWO SDK EULA (proprietary) | Prop | Linking is permitted; distributing the SDK runtime requires accepting/keeping the EULA; no copyleft; headers are free to use | Not currently a risk. If adopted: accept EULA, do not re-distribute SDK docs, add notice, confirm commercial redistribution clause with ZWO |

---

## 2. Algorithm provenance — porting vs. copying (the critical line)

| Algorithm / module | Origin | License of origin | What AstroStack does | Risk | Action |
|---|---|---|---|---|---|
| Star registration (triangle matching) — `registration/star_alignment.py` | "Based on the approach used in Siril's registration.c" | GPL-3.0 | Reimplemented in NumPy/SciPy, own structure, own triangle metrics | Triangle matching is a classic generic algorithm (Valdes et al. 1995; also DSS, astrometry.net). **A genuine independent implementation is idea-level and safe.** Only verbatim translation would create derivative work | Keep a clean-room note in the file stating it is an independent implementation from published descriptions, not a translation. Never copy Siril code/comment text. Add the same note to `plate_solving.py` (same method) |
| Background extraction — `background.py` | "Siril-style" tiled background | GPL-3.0 | Grid + robust statistics + interpolation, own code | Generic technique; low risk; same clean-room rule | Same as above |
| Cosmetic correction — `cosmetic.py` | Siril semantics ("runs BEFORE debayer") | GPL-3.0 | Standard hot-pixel filtering algorithm | Idea-level, safe | Keep boundary note |
| Rejection statistics (median/sigma/GESD/percentile) — `stacking/` | "Siril-exact" parameter semantics | GPL-3.0 | Standard statistical estimators (well-documented formulas) | Formulas are not copyrightable; semantics matching is fine | Document the formula sources |
| Drizzle 2× — `stacking/drizzle.py` | Siril-style 2× drizzle | GPL-3.0 | Standard drizzle algorithm (DrizzlePac literature) | Safe, idea-level | Cite the published algorithm |
| Generalized Hyperbolic Stretch — `stretch.py` (`ghs_curve`) | GHS formula (R. Brown, published; also implemented in Siril under GPL) | GPL-3.0 for Siril's implementation | Pure NumPy implementation of the published asinh-based equation; own code | The math/published formula is not copyrightable. Current code looks like an independent implementation (asinh with symmetry-point normalization) → **safe** | Confirm no lines were transcribed from Siril's `ghs.c`; note provenance (R. Brown, GHS description) in code |
| DeepSkyStacker algorithms | DSS source is **BSD-3-Clause** (verified from DSS `LICENSE`, 2006–2025) | BSD-3-Clause | Algorithm study (see `reports/research_20261106/06_dss_algorithms.md`) | BSD allows translation/derivation; only requires copyright retention | Safe to port with attribution in the license notice |
| ASTAP algorithms | Source MPL-2.0 (verified via `han-k59/astap` SPDX) | MPL-2.0 | Study only; no code vendored | **File-level copyleft.** MPL applies per-file: if *any* ASTAP source file is translated/adapted into AstroStack, that file must remain MPL-2.0 and its source made available; the rest of the app is unaffected. Ideas/semantics (plate solving flow, star database formats) are unencumbered | Keep ASTAP as a reference-only external tool. If a translation is ever made, mark the file MPL-2.0, keep it separable, and publish its source |
| OriginStack | GPL-3.0 (per task brief) | GPL-3.0 | Ideas only | Ideas are not copyrightable; no code adopted | Safe; no action |
| StarNet v1 | code = **MIT**; **weights = CC BY-NC-SA 4.0** (both verified from `nekitmm/starnet` LICENSE.md + README) | MIT (code) + CC BY-NC-SA 4.0 (weights) | AstroStack does **not** ship StarNet; `star_removal.py` is a self-contained algorithmic implementation (median background + Moffat PSF subtraction, NumPy/SciPy), deliberately no model downloads | Weights are **non-commercial**: bundling them would make the commercial exe non-compliant. Algorithmic replication is fine | Do **not** bundle StarNet v1 weights. Keep the self-contained implementation. (If v1 weights were ever included, the app must be non-commercial and CC BY-NC-SA 4.0 with attribution) |
| StarNet v2 | closed source (binary distribution, starnetastro.com) | Proprietary, closed | Not adopted | Redistribution of v2 binaries/weights requires permission; commercial use restricted | **Avoid.** Use only as an external tool installed by the user; never bundle |

---

## 3. Third-party data (bundled or cached)

| Data | Source/license | Used how | Obligations | Action |
|---|---|---|---|---|
| Gaia DR3 catalogue | ESA Gaia; **open and free to use, provided credit is given to ESA/Gaia/DPAC** (verified quote in ASTAP's `acknowledgement of databases.txt`); catalogue data declared **CC BY-SA 4.0** (I/355; DR1/DR2 were CC BY-SA 3.0) | `celestial/catalogs/query.py` TAP queries + offline cache; photometric calibration (`pcc.py`) | If you **redistribute** a derived subset (bundle in exe), the subset is CC BY-SA → must be shared under CC BY-SA 4.0 with attribution. A user's private local cache is not redistribution | If catalog data is only fetched at runtime and cached per-user, no share-alike obligation. If it is ever bundled into the exe, tag the bundle CC BY-SA 4.0 and ship the ESA/Gaia/DPAC credit. Recommend: keep runtime cache (current design) |
| ASTAP H17/H18 star databases | Extracts of Gaia eDR3/DR3 + bright Tycho-2 stars; freely downloadable from HNSKY/ASTAP (no explicit OSS license; underlying Gaia terms apply) | planned (external) | Redistribution carries Gaia CC BY-SA + credit; Tycho-2 component carries its own free-use terms | If bundled: same CC BY-SA handling. Simpler: ship as optional user-installed external files (ASTAP/HNSKY installers), not inside the exe |
| OpenNGC | CC-BY-SA-4.0 (well-known) | `openngc_importer.py` converts to local CSV | Any derived CSV is CC BY-SA 4.0; attribute OpenNGC | If bundled, mark CC BY-SA 4.0 + credit. This is the recommended replacement for the Siril CSVs (below) |
| Siril catalog CSVs (`siril-master/data/` `stars/messier/ngc/ic/sh2/ldn/openngc*.csv`) | Inside GPL-3.0 repo; upstream data licenses: Steinicke NGC/IC **non-commercial**, SAC81, HyperLEDA **non-commercial**, etc. | `annotation.py` reads them at runtime from the vendored `siril-master/` checkout (60 MB, present in repo root) | Paying CSV files in a closed exe = GPL work plus non-commercial data → **not shippable as-is** | The spec does not currently bundle them (annotation falls back gracefully when absent). Do **not** add them to the build. Replace with an OpenNGC-based compilation (CC BY-SA 4.0) + notice. Remove the vendored `siril-master/` tree from any distribution artifact |
| Astrometry.net online API | service use only (`celestial/astrometry_net.py` is a REST client; no code vendored) | API | Not redistribution; service ToS apply | Safe |

---

## 4. Required-notice text templates (ship in `THIRD_PARTY_NOTICES.txt` / About dialog)

- **BSD-3 (NumPy, SciPy, astropy, pandas, scikit-image, matplotlib, DSS-derived algorithm credit, pyFFTW)**
  > Copyright (c) <years> <holder(s)>. Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: (1) Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer. (2) Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution. (3) Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
- **MIT (CuPy, onnxruntime, StarNet v1 code if ever used)**
  > Copyright (c) 2015 Preferred Networks, Inc. (CuPy). Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
- **Apache-2.0 (OpenCV)** — full license text required (https://www.apache.org/licenses/LICENSE-2.0) + retained attribution notices from `THIRD_PARTY_NOTICES` of OpenCV; Apache grants patent rights.
- **LGPL-3.0 (PySide6 / Qt)** — required notice:
  > AstroStack uses Qt / PySide6, distributed under the GNU Lesser General Public License v3.0 (LGPLv3). The Qt libraries are dynamically linked and remain unmodified; you may replace them with your own builds under LGPLv3. Full license text: https://www.gnu.org/licenses/lgpl-3.0.html. Qt is Copyright (C) The Qt Company Ltd.
- **MPL-2.0 (ASTAP, only if a translated file is ever included)** — keep the file MPL-2.0, include the MPL header, and make that file's source available; MPL text: https://www.mozilla.org/en-US/MPL/2.0/.
- **CC BY-SA 4.0 (Gaia-derived catalog data / OpenNGC-derived data, only if bundled)**
  > This product contains data derived from the ESA Gaia mission (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC). Where: https://www.cosmos.esa.int/web/gaia/dpac/consortium. Funding for DPAC provided by national institutions participating in the Gaia Multilateral Agreement. This data is licensed under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Contains data from the OpenNGC catalogue (https://github.com/mattiaverga/OpenNGC), CC BY-SA 4.0.
- **NVIDIA (CUDA runtime, torch-bundled CUDA)** — include NVIDIA's license/notices as shipped in the wheel (`nvidia-*/LICENSE`, `torch/licenses`), no reverse engineering, no modification of DLLs.

## 5. Data export: shipping a Gaia subset inside the app

- Current design (TAP query + per-user offline cache) does **not** redistribute Gaia data → no share-alike obligation; still add the one-line ESA/Gaia/DPAC credit in About for diligence.
- If a bundled catalog is ever introduced: the derived subset is CC BY-SA 4.0; keep provenance (Gaia DR3, query magnitude cut), include the CC BY-SA notice above, and allow the user to see/replace the catalog file.

## 6. Patents (low priority)

- Nothing known: triangle-pattern registration is 1980s–90s public literature; GHS formula is published (no patent asserted); DSS/Siril/ASTAP assert no patents; OpenCV (Apache-2.0) and CUDA redistribution carry their own patent terms (Apache grants a patent license; NVIDIA EULA does not grant new patents).
- If a novel algorithm is patented in future, a patent search before launch is the only step to add.

## 7. Summary: top action items

1. **Do not bundle** `siril-master/` (GPL-3.0 tree + non-commercial data) in the exe; re-serve annotation catalogs from OpenNGC (CC BY-SA 4.0) with notice.
2. Keep PySide6/Qt dynamically linked, ship LGPLv3 notice + relink statement.
3. Never vendor FFTW (GPL) — keep default numpy/scipy FFT; keep pyFFTW opt-in.
4. Never bundle StarNet v1 weights (CC BY-NC-SA) or StarNet v2 (closed); keep `star_removal.py` algorithmic.
5. Keep ASTAP/Siril/OriginStack as reference-only (ideas), independent clean-room implementations; if a translator is ever made, MPL/GPL file rules kick in (MPL for ASTAP files; GPL for Siril-derived files — avoid).
6. Keep Gaia access runtime-cached (no redistribution); if bundled, CC BY-SA 4.0 + ESA/Gaia/DPAC credit.
7. Ship `THIRD_PARTY_NOTICES.txt` with the templates in §4; include all dependency copyright notices.
