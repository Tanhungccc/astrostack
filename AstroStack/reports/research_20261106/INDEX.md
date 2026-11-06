# AstroStack — Knowledge Base Index (2026-11-06)

> Tổng hợp toàn bộ dữ liệu nghiên cứu "Học trước, rồi làm" — 25 digest, 9 repo source clone, 18 evidence REA.
> Plan chủ: [`BUILD_PLAN_FROM_SCRATCH.md`](../../BUILD_PLAN_FROM_SCRATCH.md) **v5** — mọi mục dưới đây ánh xạ vào các section của plan.

---

## 1. Bản đồ kiến thức (theo chủ đề → digest → plan)

| Chủ đề | Digest | Phục vụ plan |
|---|---|---|
| **Display viewers** (DS9/QFitsView/Siril/ImageJ/jdaviz/Ginga/Aladin + chain hiện tại) | 01 | §4, §2.9 |
| **Siril C source recipes** (calibration/normalize/rejection/registration/PCC/SPCC/MTF/STF/threading) | 02 | §2.1–2.12 |
| **Ecosystem GitHub 30+ app** | 03 | §2 mọi mục |
| **Methods & papers ~35 ref verified** | 04 | §2 toàn bộ, §7 |
| **Perf RTX 5060 + Ryzen** (decision matrix 14 ops, fallback 4 tier, roadmap R0–R6) | 05 | §3 |
| **DSS source-mined** (entropy/Stetson/median-kappa-sigma, circularity, triangle+corner-locked) | 06 | §2.3, §2.5 |
| **ASTAP source-mined** (plate-solve quad+hash, H18 catalog, HFD annulus, MZERO Gaia, asinh) | 07 | §2.3, §2.8, §2.11 |
| **OriginStack/dwarf3/map_stacker** (streaming FrameStore, proper coadd, IBP, Bayer-domain) | 08 | §2.5, §2.6 |
| **HoshinoWeaver/OpenSkyStacker/seestar_alp** (YAML DAG, Huber, noise-equalization, Seestar ingestion) | 09 | §2.12, §4, §9 |
| **Apps synthesis** (adoption priority + licensing per app) | 10 | §2, §8, §10 |
| **Stacking theory** (proper coadd, IVW, PCD σ, GESD/NIST, drizzle kernels, Kahan/Neumaier) | 11 | §2.4, §2.5, §2.6 |
| **Color science** (PCC/SPCC, Montegriffo synthetic photometry, sRGB/Bradford, GHS engine) | 12 | §2.8, §2.9 |
| **Registration/astrometry** (detection/centroid, triangle/quad, RANSAC, subpixel PC, plate-solve/SIP, Seestar pitfalls) | 13 | §2.3 |
| **Perception/stretch** (asinh/MTF/GHS, beauty pipeline, acceptance gates) | 14 | §2.9, §7 |
| **REA binaries** (siril/astap/ASIFitsView/AstroStack.exe — PE imports, FFTW+OpenMP, Qt Quick, python310.dll stale) | 15 | §3, §5 P8, §8 |
| **Seestar data reality** (M45 dawn ramp 38f, NGC7293, GRBG/BZERO32768/GAIN200/no WCS; detect_cfa_pattern khớp 100%) | 16 | §2.4, §6 E25, §8 |
| **GUI workflow spec** (9-bước wizard, Siril/DSS UX mined, gaps workflow_panel.py) | 17 | §4, §5 P5 |
| **Risk predictions** (32 mục register từ lịch sử + top-10 + early-warning) | 18 | §8 |
| **ASIFitsView REA deep** (auto-stretch math recovered từ zhistogram.dll: min=μ−2.8σ, mid anchor 15% gray, LUT 65536, AWB trước stretch, shared curve) | 19 | §2.9, §4 |
| **Licensing matrix** (CuPy MIT, DSS BSD-3, ASTAP MPL-2.0, StarNet weights non-commercial không ship, Siril GPL không bundle, LGPL dynamic, FFTW không vendor, Gaia CC BY-SA) | 20 | §8, §5 P8 |
| **Auto-tune spec** (situation catalog 9 dims, utility U 6 metrics, guardrails, module `ai/auto_tune.py`) | 21 | §9, §2 |
| **Validation standards 12 stages** (metric/formula/target đo được/severity + validator validation + anti-gaming 8 vectors) | 22 | §7, §6 |
| **Blue position** (bảo vệ defaults v4) | 23a | §8, §9 |
| **Red critique** (3 must-fix: WCS-before-PC, combine data-driven, ramp auto-exclusion; robust-median anchor) | 23b | §2.3–2.5, §2.9 |
| **Open questions 34** (7 nhóm + TOP-5 plan-changing) | 24 | §11, §6 |
| **Adjudication** (6 verdict: AMEND ladder/combine/normalization/display/phases; CONFIRM GPU) | 25 | §2.3–2.5, §2.9, §3, §5 |
| **Block 1 — Star Detection & Centroiding** (3 detector subsystems; fixed-window COM contract; pixel-phase floor; cascade simplification 4×; E19 gate) | 33 | §2.13 B2 |
| **Block 2 — Registration geometry** (**4 warp contracts coexist = H2-1; cv2.INTER_CUBIC = Keys a=−0.75 measured**; fusion kernel design; triangle complexity table; direct-affine 10–20×) | 34 | §2.13 B3, PR1 |
| **Block 3 — Integration & Rejection** (exact math from source; **1.134 = exact winsorized correction — KEEP**; float64 in-kernel REQUIRED; semi-fused variant) | 35 | §2.13 B5, §2.5 |
| **Simplification-for-speed** (9 levers, 12-op table, top-10 wins ~5–10×; anti-gaming guardrails; 4 lần simplification ăn signal trong lịch sử) | 36 | §3, §2 mọi mục |
| **Build order + core map** (15-item order; LÕI/GHÉP full table; 3 gaps; **3 PRs đầu tiên frozen specs**) | 37 | §11 |
| **Red-team 3-block model** (→ 6 blocks + V spine; detection 3 consumers; 3 traps) | 38 | §2.13 |

---

## 2. Nguồn & artifact

### 2.1 Repo source clone (read-only, không git-add) — `_src/`
| Clone | App | License (đã verify [20]) |
|---|---|---|
| `dss` | DeepSkyStacker 6.2.2 | BSD-3-Clause |
| `astap` | ASTAP v2026.11.01 | MPL-2.0 |
| `originstack` | OriginStack v2.22.2 | GPL-3.0-or-later (≤2.10.1 MIT) |
| `dwarf3` | dwarf3 | MIT |
| `hoshinoweaver` | HoshinoWeaver | MPL-2.0 |
| `openskystacker` | OpenSkyStacker | MIT |
| `seestar_alp` | seestar_alp | GPL-3.0 |
| `map_stacker` | MapStacker (closed binary releases) | — |
| (`grepapp.json`) | artifact phụ trợ | — |

### 2.2 Evidence REA (JSON)
- `rea_astrostack_exe.evidence.json` (18.5 MB) — AstroStack.exe PyInstaller 2.1, python310.dll.
- `rea_siril.exe.evidence.json` — Siril PE64, FFTW+OpenMP imports.
- `rea_asifitsview.exe.evidence.json` / `rea_astap.exe.evidence.json` — PE overviews.
- `rea_analyze.json`, `rea_analyze_zhist.json`, `rea_search_*.json`, `zhist_*.json` (9) — Ghidra decompile ASIFitsView/zhistogram.dll (auto-stretch math [19]).

### 2.3 Scripts tạm (ngoài repo)
- `C:\Users\LENOVO\AppData\Local\Temp\seestar_research\` — analyze_seestar.py, sweep.py, headers_consistency.py (chạy `py -3.13 -I`, astropy 8.0.2).

---

## 3. Tóm tắt quyết định (Decision digest)

### 3.1 Đã chốt (v5)
| Quyết định | Verdict | Nguồn |
|---|---|---|
| Registration ladder: star-match affine primary → plate-solve/WCS bootstrap → PC last-resort → reject | AMEND | 23b, 25 |
| Combine default data-driven: FWHM CV >10% (hoặc E21) → proper coadd; ngược lại opt_wmean + winsorized; GESD N≥15 | AMEND | 25, 11 |
| Bỏ magic 1.134 → MAD/Sn/Qn hoặc exact winsorized-variance correction | AMEND | 11, 25 |
| Normalization: quality-gate auto-exclusion (median >10× series median / trend) — E25 warn-only FAIL | AMEND | 16, 23b, 25 |
| Display auto-stretch: công thức STF verified (ASIFitsView) nhưng anchor **median/MAD**, không μ/σ; display-only, master-invariant | AMEND | 19, 23b, 25 |
| GPU: gate duy nhất = H2-1 warp order=3; sau đó default GPU + telemetry + no-silent-fallback | CONFIRM | 05, 18, 25 |
| Phases: P0–P8 milestones + vertical shippable slices (canary image + eye-gate mỗi phase), preview sớm | AMEND | 17, 25 |
| Auto-tune: `ai/auto_tune.py` (presets → subsample 20-frame eval → apply; user override wins; offline eye-gate feedback) | ADD | 21 |
| Validation standards 12 stages: PASS/WARN/FAIL + anti-gaming 8 vectors | ADD | 22 |

### 3.2 Còn mở (phải trả lời bằng thí nghiệm — [24])
| Câu hỏi | Quyết định bởi |
|---|---|
| PC subpixel bias dưới undersampling? | Q9 → E3/P2 |
| Proper coadd vs IVW với PSF Seestar (FOCUSPOS/CCD-TEMP drift)? | Q8 → E21/P3 |
| Perf routing ≥90% forced-best? | Q17–Q20 → E18 |
| "Đẹp hơn Siril" định lượng + canonical datasets? | Q1/Q25/Q31/Q32 → E12/E24 |
| 1.134 vs MAD/Sn/Qn calibration? | Q7 → E2/P3 |
| Ngưỡng auto-exclusion (10×?) | Q10 → E25 |

---

## 4. Lộ trình đọc theo role (trước khi code)
- **Algorithm Lead:** 02 → 04 → 11 → 12 → 13 → 22 → 25.
- **Compute/Perf Lead:** 05 → 11 → 15 → 21 → 25.
- **GUI Lead:** 01 → 14 → 17 → 19 → 22 → 25.
- **Data/QA:** 16 → 18 → 22 → 24 → 25.
- **Release/PM:** 10 → 18 → 20 → 23a/b → 25.
- **Mọi người:** đọc `INDEX.md` này + Plan v5 §0–§1.

---

## 5. Thống kê
- 25 digest MD (≈ vài trăm KB) + 9 clone (464 MB tổng thư mục, gồm clone + evidence).
- 18 file evidence REA; 8 ứng dụng đã đào source; 4 binary đã phân tích bằng REA.
- 6 quyết định v5; 34 câu hỏi mở; 32 mục risk; 25 thí nghiệm E1–E25.
