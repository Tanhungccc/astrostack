# AstroStack — Master Plan v5 (2026-11-06): "Học trước, rồi làm" + Xây dựng như công ty + Decision Record

> **Nguồn:** 25 digest (`reports/research_20261106/01..25`) + 8 repo source clone (`_src/`) + 4 evidence REA binary. v5 = v4 + **Adjudication (25)** từ tranh luận Blue(23a)/Red(23b) + auto-tune spec (21) + validation standards (22) + open questions (24).

---

## 0. Baseline (2026-11-06)
- Suite **863 pass/0 fail**; primary `py -3.13`; Ryzen 9 8940HX 16C/32T, 15.3GB RAM single-channel, RTX 5060 Laptop 8GB GDDR7 (WDDM).
- Seestar reality [16]: M45 221f dawn ramp 38f (bg 1.3k→35k ADU); NGC7293 825f ổn định; GRBG/BZERO32768/GAIN200/EXP10/no WCS/no AI stamps; `detect_cfa_pattern` khớp 100%; M45 sat 65535 nhiều.
- REA CLI hoạt động; ASIFitsView auto-stretch math verified [19]; `dist/AstroStack.exe` stale 3.10 → rebuild 3.13.
- Open: warp H2-1, OB=31 oversubscription, psf_fdr chậm, chưa SPCC, viewer thiếu.

---

## 1. Kiến trúc (5 lớp — giữ)
Ứng dụng → Orchestration (pipeline DAG, quality scoring, flight recorder, telemetry, checkpoint) → Thuật toán (pure) → Compute abstraction (`perf/`; KHÔNG silent fallback) → I/O (FITS tiled, CFA, WCS, export). Bất biến: linear đến cuối; invalid=NaN/Inf; `(3,H,W)` float32; freeze tile/batch; float64.

---

## 2. Blueprint thuật toán (v5 — theo adjudication [25])

### 2.1 Calibration [02§1] — giữ v4.
### 2.2 Cosmetic/CR [02][04] — giữ v4.

### 2.3 Registration — ladder ĐƯỢC REORDER (AMEND [25]):
1. **Star-match triangle + RANSAC affine (primary — đã có trong `registration/star_alignment.py`)** với relaxed floors cho Seestar star-suppression.
2. **Restricted plate-solve / WCS bootstrap** (giải ref một lần → propagate affine; SIP khi residual cao) — **trước PC**; mở khóa P4 color gates.
3. **Phase-correlation path (PC)** — chỉ last-resort: degenerate/very-faint/large-translation (±60px)/ít sao. Hierarchical FFT + Hann + subpixel (Foroosh/Guizar-Sicairos), peak gate ≥1.5.
4. Degrade ladder 5 bước → reject có lý do.
Gate P2: synthetic <0.2px; F50 real; WCS bootstrap residual <1″; parity.

### 2.4 Normalization — AMEND: **quality-gate auto-exclusion** [25][16]:
- IKSSlite (clip ±6·MAD→median→bwmv·0.991) + additive/multiplicative/scale + overlap-based + RGB equalize.
- **Auto-exclusion policy:** frame bị gated nếu star-masked median >10× robust series median HOẶC monotonic-trend (ramp) — non-destructive, logged, user override. Reference-frame selection loại frame gated.
- **E25 phải PASS với auto-exclusion; warn-only KHÔNG accepted.**

### 2.5 Rejection/stacking — AMEND: **combine data-driven** [25][11]:
- Selection rule: **FWHM CV >10% (hoặc E21 thắng) → proper coadd**; ngược lại → opt_wmean + winsorized; GESD selectable N≥15.
- **1.134 GIỮ NGUYÊN — đảo ngược adjudication #2 [35]:** chứng minh exact — E[Xw²]=0.77847 tại clip z=1.5 → √(1/0.77847)=1.1334 ≈ 1.134. MAD/Sn/Qn chỉ là tùy chọn non-Gaussian.
- PCD σ maps từ frames đã calibrate; IVW w=1/σ² (hoặc w∝t/(bt+r²)); Kahan/Neumaier + chunk-fixed bitwise; Bayer-domain mode (dwarf3).
- Matrix giữ: sigma/MAD/median-sigma/percentile/linear-fit/entropy/Stetson/median-kappa-sigma/min/max; artifact masks (Gruen) + rejection maps.

### 2.6 Drizzle — giữ v4.
### 2.7 Background — giữ v4.
### 2.8 Color calibration — giữ v4 (PCC+SPCC).

### 2.9 Stretch/display — AMEND: **robust-median anchor** [25][19]:
- Formula giữ (ASIFitsView verified): `min=clamp(anchor−k·scale)`, `max=1`, `mid=min+0.85Δ/(0.7Δ+0.15)` (Δ=anchor−min; anchor 15% gray); LUT 65536; identity fast-path; AWB trước stretch + 1 curve chung.
- **Anchor = robust median/MAD, KHÔNG μ/σ** (μ sụp trên ramp tail/star-rich M45). Display-only, master-invariant; UI báo cáo quyết định; tùy chọn linear-raw ban đầu.
- LUT cache + off-thread + 100% + readout + interactive histogram + blink + sRGB + 4×4 dithering.

### 2.10 Denoise/deconv — giữ v4.
### 2.11 Star detect/recover — giữ v4 (+ loại sat 65535 khỏi detection).
### 2.12 Star removal — giữ v4 (không bundle StarNet weights [20]).

---

## 2.13 Pipeline Heart — mô hình 6 khối + V spine [33–38] (thay thế mô hình 3 khối)
Red-team [38] chốt: 3-khối là DAG spine đúng nhưng thiếu. Mô hình chuẩn:
- **B1 Calibration+Cosmetic (LÕI)** — pedestal/CFA cast là điều kiện sống còn Seestar.
- **B2 Detection (LÕI, 3 consumers)** — registration matches + recovery (consistency≥2 frames + temporal gates) + rejection-protection; fixed-window COM là contract (KHÔNG re-center — bias 0.17px đo được [33]); pixel-phase floor 0.05–0.10px.
- **B3 Registration (LÕI)** — **4 warp contracts cùng tồn tại = nội dung thật H2-1 [34]: GUI Lanczos-4 / GUI scipy B-spline / tile cv2 Keys−0.75 / GPU B-spline; cv2.INTER_CUBIC đo được = Keys a=−0.75 (unit-delta probe)** → unification là PR1.
- **B4 Normalization+Quality Gate (GHÉP)** — auto-exclusion E25.
- **B5 Robust Integration (LÕI)** — σ_pred model + determinism (float64 in-kernel BẮT BUỘC; float32+Kahan flip mask 1e-5 [35]) + Sentinel.
- **B6 Background+Color+Display (GHÉP)** + **V Verification spine (LÕI)** quan sát mọi mũi tên.
- Fused warp+combine kernel: two-phase gather Keys-taps in registers + inline finite-mask + Neumaier float64; grid (⌈W/32⌉,⌈H/8⌉), affine 6-float smem; ~32–40 regs/thread ~75% occupancy; combine 18.5→5–9s canary, 825f 395→130–200s; semi-fused variant = ship-first [34§2, 35§2].

## 3. Hiệu năng — AMEND: **GPU gate = chỉ H2-1 warp parity** [25]:
- Sau khi H2-1 pass (warp order=3): **default GPU với telemetry + no-silent-fallback + `--backend cpu`**; không chờ phase xong. Planner = budgeting-only.
- Giữ R0 thread/BLAS; R3 fused warp-combine; R4 fused prep; R5 adaptive scheduler; R6 CPU-small. Targets: 412f 1029s→250–350s; 825f 426s→~150s.

### 3.1 CUDA C++ tier policy (ADR 2026-11-07, digests 29–32)
- **Tiền đề "C/C++ tối ưu nhất" đã decompose:** CPU C thua NumPy về thuật toán (qsort vs introselect — benchmark 2026-11-05); NumPy/Numba/CuPy *là* tuned C. CUDA C++ chỉ thắng ở fusion (G1) + stencil/median/gather (G2).
- **Tier ladder:** T0 NumPy/Numba → T1 CuPy expressions → **T2 RawKernel/RawModule NVRTC (in-source CUDA C++, không cần SDK; gate ≥2× canary + parity ≤1e-6 + fallback loud)** → T3 nvcc+pybind11 (**deferred** — nhưng nvcc 13.4 + MSVC 2022 đã cài sẵn trên máy nên T3 khả thi nếu cần).
- **Order of work T2:** (1) fused warp+combine (2–4×, giải H2-1 by construction) → (2) cosmetic sorting-network mosaic (2–4×) → (3) graph replay → (4) à-trous separable → (5) batched PSF fit. Rejected: GHS/STF LUT, CPU C stats, numba.cuda.
- Precedent: `stacking/drizzle.py:138` RawKernel float64-atomics đã ship.

---

## 4. GUI — Workflow 9 bước [17] (giữ v4; preview/GUI kéo sớm hơn — xem §5 vertical slices)

---

## 5. Phases — AMEND: **always-shippable vertical slices** [25]:
- Giữ P0–P8 milestones + gate, NHƯNG mỗi phase kết thúc bằng một slice chạy được: canary image + eye-gate + CLI/GUI slice. Preview/display kéo lên sớm (sau P2). Release sau preview slice.
- P0 baseline + perf/ + R0 → P1 compute abstraction → P2 registration (ladder mới) → P3 stacking core (+E25) → P4 post → P5 display+GUI wizard → P6 orchestration → P7 perf → P8 validation+release (exe 3.13 + REA-verify + THIRD_PARTY_NOTICES).

---

## 6. Ma trận thí nghiệm (E1–E25)
E1–E24 giữ v4; **E25 dawn-ramp: auto-exclusion + normalize + stack không gradient giả, không mất sao — PASS bắt buộc (warn-only fail).**

---

## 7. Quality bar — giữ v4 + validation standards [22]:
Per-stage PASS/WARN/FAIL (block/warn/inform) với threshold đo được (bảng đầy đủ `22_validation_standards.md`): registration truth <0.05px; GPU parity <0.05px; canary ≥99%; sky ±2%; flux ±5%; CFA cast ≤1 ADU; clean false-rej ≤0.30%; CR residual ≤4σ; trail band ≤0.5σ; weighted SNR ±2%; opt_wmean 1e-4; drizzle PSF ≤1.05×; ring ≥0.90; noise cut ≥20%; bg σ growth ≤15%; FWHM ≤1.8×; roundness 0.85–1.0; ΔE2000 ≤2–3 median/≤5 p95; clip ≤0.1%; ring-SNR ≥0.90× Siril. Validator validation: injection-recovery + anti-gaming (8 vectors).

---

## 8. Rủi ro — Risk Register 32 mục [18] (giữ v4 top-10; bổ sung: thresholds cần chứng minh — Q7/Q9; auto-exclusion false-positive ăn sao; proper coadd chi phí khi bật nhầm).

---

## 9. Kế hoạch xây dựng như công ty [v4 §9 giữ] + bổ sung:
- **Production-team AI:** mỗi quyết định lớn → Blue vs Red → Adjudicator (đã chạy mẫu: 23a/23b/25). Ritual cố định cho mỗi GATE.
- Auto-tune [21]: `src/astrostack/ai/auto_tune.py` (scenario classify → presets → subsample eval 20-frame → objective U (6 metrics weighted) → apply → decision JSON; guardrails: hard bounds, no-regression, reproducibility freeze, user override wins, eye-gate feedback offline).

---

## 10. Tài liệu (25 digest + 8 repo + 4 evidence REA)
01–25; `_src/...`; `siril-master/`. Citation: Zackay & Ofek 2017 = arXiv:1512.06872/79; synthetic photometry = Montegriffo 2022 (arXiv:2206.06215); "Weiler 2022 A&A 666 A158" không tồn tại.

---

## 11. Next actions — BUILD ORDER 15 items [37] + 3 PRs đầu tiên
**Build order** (risk-retirement → perf/unlock → hoàn tất B3/B4 trước khi freeze B5 defaults → tail):
1. P0: baseline + bench harness chuẩn + `perf/` skeleton + R0 BLAS hygiene.
2. Sentinel offender redesign (mở khóa WIP standing).
3. Display slice (median/MAD anchor stretch) — eye-gate user.
4. **PR1 fused warp+combine semi-fused + Keys a=−0.75 unification** — gate ≤1e-5 rel vs cv2.remap, mask identical, batch pinned, ≥2×.
5. Warp-contract unification (4 kernels coexist — H2-1).
6. GPU default flip (telemetry + no-silent-fallback).
7. PR2 PC path restore + peak/secondary ratio gate (card 28).
8. PR3 E25 auto-exclusion — warn-only = FAIL.
9. Adaptive scheduler (`perf/` microbench cache).
10. WCS bootstrap + SIP.
11. Cosmetic sorting-network kernel (2–4×).
12. Data-driven combine / proper coadd (E21).
13. CI gates (digest 22 verdict rules).
14. PCC/SPCC.
15. Exe rebuild 3.13 + REA-verify + THIRD_PARTY_NOTICES + release.

**Optimization plan status: ĐÃ CÓ** (R0–R6, decision matrix 14 ops, tier T0–T3, kernel catalog, simplification discipline [36] — top-10 wins ~5–10× wall). **3 gaps:** (a) bench harness chuẩn hóa canary-30/50; (b) fused kernel design đã frozen nhưng code = 0 → PR1; (c) `src/astrostack/perf/` package chưa tồn tại.
5. Docs/08 + memory mỗi phiên; production-team debate mỗi gate.
