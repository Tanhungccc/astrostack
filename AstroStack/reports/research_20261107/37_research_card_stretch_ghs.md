# Research Card — Stretch family: MTF / GHS / asinh (Siril-grade GHS delta)

- Date: 2026-11-07 · Status: draft (for team review)
- Target phase: P2 · Plan ref: BUILD_PLAN_FROM_SCRATCH.md §2.9 (stretch family)
- Primary digest(s): `reports/research_20261106/14_perception_stretch.md` (perception/stretch), `reports/research_20261106/12_color_science.md`; primary source: Siril `src/filters/ght.c` / `ght.h` / `asinh.c` / `mtf.c` (master, GitLab mirror) + official docs `Processing.html#stretching` + Payne/Cranfield tutorial `siril.org/tutorials/ghs`
- Authors of the algorithm (verified): Dave Payne (proposed idea Sep 2021), Mike Cranfield (script/process). Siril integration summer 2022 by Adrian Knagg-Baugh & Cyril Richard. No peer-reviewed paper exists for GHS (community tool, GPLv3); asinh stretch has the canonical Lupton 1999 asinh-magnitude paper (astro-ph/9903081) and Lupton et al. 2003 RGB paper (astro-ph/0312483).

Team rule: *research kĩ lưỡng rồi mới code* — no implementation before its card.

---

## 0. Executive summary (đọc nhanh)

1. **AstroStack đã có GHS rồi** — nhưng nó là phiên bản "asinh-GHS" 2-tham-số (`SP`, `D`) trong `src/astrostack/stretch.py::ghs_curve`. Tôi đã chứng minh bằng số: công thức này **đồng nhất 1e-16** với Siril `STRETCH_ASINH` + `LP=0, HP=1` (tức Siril `modasinh` với default) — xem §2.3. Nhiệm vụ "chưa có GHS" trong task là thông tin cũ (working tree đã có `ghs` làm default từ 2026-11-06).
2. **Cái thiếu so với Siril GHS thật (Payne normal):** tham số `b` (bias/local stretch), `LP`/`HP` (shadow/highlight protection), `BP`, clip mode RGB-blend, saturation mode — đây là phần tạo nên lợi ích cốt lõi của GHS (highlight protection chống star bloat).
3. **Nên thêm:** mở rộng `ghs_curve` lên full Payne-GHS (b, LP, HP, BP) như một tùy chọn, **giữ nguyên mặc định hiện tại** (byte-exact với output hôm nay). Highlight protection `HP<1` là delta có giá trị đo được nhất (slope highlight giảm ~45% trong test của tôi, §4).
4. **Khi nào dùng cái nào (chốt):** GHS = dải động lớn + cần giữ chi tiết sao (mặc định cho preview/export); MTF = cân bằng nhanh 1 núm xoay (tốt sau GHS, autostretch); asinh = đơn giản, 1 núm, không có HP → dễ blowout sao, chỉ dùng khi muốn curve tối giản.

---

## 1. Goal

Provide the AstroStack stretch family with **Siril-grade GHS** (Payne generalised hyperbolic transform: `SP, b, D, LP, HP, BP` + RGB-blend clipping) as an opt-in extension of the existing `ghs_curve`, preserving the current default output byte-for-byte, plus a documented decision rule for MTF vs asinh vs GHS. Quality bar: parity with Siril formulas (≤1e-9 relative), golden vectors, and measured gates on ring SNR / star flux / ΔE2000.

## 2. Algorithms

### 2.1 Siril GHS (Payne normal) — exact formula from source

Verbatim from `src/filters/ght.c` (GHTsetup lines 60–141, GHT eval lines 279–346; `ght.h` enums). Stretch types: `0=PAYNE_NORMAL` (GHS), `1=PAYNE_INVERSE`, `2=ASINH`, `3=INVASINH`, `4=LINEAR`. Params: `B` (bias), `D`, `LP`, `SP`, `HP`, `BP`; color models `0=INDEP, 1=HUMANLUM, 2=EVENLUM, 3=SAT`; clip modes `CLIP / RESCALE / RESCALEGLOBAL / RGBBLEND`.

**Setup (PAYNE_NORMAL, B>0 — general case):**

```
q_lp = (1 + D·B·(SP−LP))^(−1/B)
q_0  = q_lp − D·LP·(1 + D·B·(SP−LP))^(−(1+B)/B)
q_wp = 2 − (1 + D·B·(HP−SP))^(−1/B)
q_1  = q_wp + D·(1−HP)·(1 + D·B·(HP−SP))^(−(1+B)/B)
q = 1/(q_1 − q_0)                    # global normalisation
b_1 = D·(1+D·B·(SP−LP))^(−(1+B)/B)·q
a_2 = −q_0·q ; b_2 = q ; c_2 = 1+D·B·SP ; d_2 = −D·B ; e_2 = −1/B
a_3 = (2−q_0)·q ; b_3 = −q ; c_3 = 1−D·B·SP ; d_3 = D·B ; e_3 = −1/B
a_4 = (q_wp − q_0 − D·HP·(1+D·B·(HP−SP))^(−(B+1)/B))·q
b_4 = D·(1+D·B·(HP−SP))^(−(B+1)/B)·q
```

**Evaluation (piecewise, C0-continuous by construction):**

```
y(x) = b_1·x                                , x < LP   (linear shadow ramp → shadow protection)
     = a_2 + b_2·(c_2 + d_2·x)^e_2         , LP ≤ x < SP (inverse-power segment)
     = a_3 + b_3·(c_3 + d_3·x)^e_3         , SP ≤ x < HP (inverse-power segment)
     = a_4 + b_4·x                          , x ≥ HP   (linear highlight ramp → highlight protection)
```

- `B = −1` → log kernel; `B = 0` → exp kernel; `B > 0` → power kernel (above); `B < 0` → reciprocal-power kernel (`ght.c:84–103`). Siril GUI default `B = 0.5`; CLI default `B = 0`; AutoGHS default `b = 13`.
- `D = 0` → identity (clamp to [0,1]).
- Continuity at LP/SP/HP is enforced by the constant definitions (verified numerically, §4).
- **CLI quirk:** the `ghs` command takes `-D=` in log scale and stores `D = expm1(D_cli)` (`command.c:3490-3492`); the GUI uses raw D ∈ [0,10]. Recommend GUI semantics for AstroStack (linear D).

**Validation constraints (command.c:3450–3480):** `0 < D ≤ 10` (CLI log units), `0 ≤ B ≤ 15` (Payne), `0 ≤ SP ≤ 1`, `0 ≤ LP ≤ SP`, `SP ≤ HP ≤ 1`; `BP` only for LINEAR type. These are the canonical input ranges.

### 2.2 Siril asinh and MTF — exact formulas

**asinh** (`asinh.c:67-69`): per-pixel gain `k = asinh(β·x)/(x·asinh(β))` with `x = (orig − blackpoint)·(1/(1−offset))`, applied to luminance `x = 0.2126R+0.7152G+0.0722B` (human) or mean (even); `β ∈ [1,1000]` typical. Docs: `pixel = (orig−bp)·asinh(orig·stretch)/(orig·asinh(stretch))`.

**MTF** (`mtf.c:126-135`): `MTF(x,m,lo,hi) = (m−1)·x_p / ((2m−1)·x_p − m)`, `x_p = (x−lo)/(hi−lo)`; `MTF(m)=0.5`, monotonic S-curve. Autostretch picks `(lo, m, hi)` from median/MAD (`find_linked_midtones_balance`, `mtf.c:299-365`).

### 2.3 Equivalence: current AstroStack `ghs_curve` ≡ Siril ASINH-type at defaults

AstroStack `stretch.py:120-137`: `S(x) = (asinh(D(x−SP)) − asinh(−D·SP)) / (asinh(D(1−SP)) − asinh(−D·SP))`. I proved by construction and measured (10k-point grid, `validate_ghs.py`):

| (D, SP) | max |S_astrostack − S_siril_asinh| |
|---|---|---|
| (5.0, 0.05) | 4.44e-16 |
| (10.0, 0.20) | 3.33e-16 |
| (2.0, 0.50) | 3.33e-16 |

So the shipped `ghs` default is exactly Siril's **modified asinh** GHS with `LP=0, HP=1` (a.k.a. `modasinh`). It does **not** include the Payne `b` bias, LP/HP protection zones, BP, or RGB-blend clipping.

### 2.4 What to implement — decision

Implement the **Payne-normal GHS** (`STRETCH_PAYNE_NORMAL` formula above) as the new curve kernel, with these compatibility rules:

- Keep `ghs_curve(x, stretch_factor, symmetry_point)` signature working (callers: export/preview/cli/auto_optimize) — it becomes a wrapper for the full kernel with `b=0.5, LP=0, HP=1, BP=0` … **but**: with `b=0.5` the Payne curve ≠ current asinh-type output. Two options:
  - **(A) default-preserving:** new full kernel exposed as `ghs_curve_full(x, D, SP, b, LP, HP, BP=0.0)`; the existing `ghs_curve` stays asinh-type forever (zero regression risk). New optional CLI `--ghs-b/--ghs-lp/--ghs-hp` + GUI spinners only change behavior when explicitly set.
  - **(B) full-swap:** change `ghs_curve` internals to Payne with defaults `b=0.5, LP=0, HP=1` — changes all current outputs (golden images break) for an arguably nicer curve (mild Payne curvature). Not worth the churn.
  - **Recommendation: (A).** Match Siril GUI defaults for the *new* params: `b=0.5`, `LP=0`, `HP=1`, `BP=0` (identical to current output only when HP=1 & LP=0 & asinh kernel — i.e. new params are opt-in).

## 3. Data flow

| Stage | Tensor | Shape | dtype | Notes |
|---|---|---|---|---|
| in | linear stacked frame | `(H,W)` mono or `(H,W,3)` | float32 (uint16→float32 at boundary) | channels-last GUI path; channels-first CLI stack gets transposed at export |
| prep | background neutralization | `(H,W,3)` float32 | float32 | existing `stretch.background_neutralization` (mode-of-sky-hump); unchanged |
| norm | shared luminance limits | `(H,W,3)` → [0,1] | float32 | existing `_shared_normalise` (one limit pair from luminance — never per-channel) |
| curve | `S(L)` on luminance `L` | `(H,W)` | float64 | full Payne-GHS kernel (§2.1) |
| gain | `K = S(L)/L` (L>1e-9 else 0) | `(H,W)` | float32 | identical mechanism to today |
| apply | `out = normed · K` | `(H,W,3)` | float32 | optional RGB-blend clipping (§2.5) before final clip |
| out | clip [0,1] → uint8 | `(H,W,3)` | uint8 | sRGB encoding unchanged (existing `_apply_srgb`/renders) |

Layout invariant: linear intensity until the stretch; NaN/Inf pass through as NaN until final uint8 quantisation (existing contract).

### 2.5 RGB-blend clipping (Siril RGBBLEND — the default clip mode)

From docs (`stretching.rst`): compute `(r',g',b')` = luminance-gain stretch, and `(r'',g'',b'')` = per-channel stretch; find largest `k` such that `k·r'+(1−k)·r'' ≤ 1` (and g, b); output `k·sf + (1−k)·tf` per channel. This is what prevents color fringes around nearly-saturated stars. Other modes: CLIP (fast, artifacts possible), RESCALE (per-pixel), RESCALEGLOBAL (global). Siril default = RGBBLEND; AstroStack today = CLIP-equivalent (plain `np.clip`). Recommendation: add RGBBLEND as the default for the new HP path (matches Siril), keep CLIP for the legacy `ghs` wrapper to preserve output.

## 4. File map (implementation plan — nothing modified by this card)

| File | Change |
|---|---|
| `src/astrostack/stretch.py` | ADD pure `ghs_payne_curve(x, D, SP, b=0.5, LP=0.0, HP=1.0, BP=0.0)` (vectorized, float64, formula §2.1, with B-branch dispatch); `ghs_curve` unchanged. ADD `rgb_blend_clip(rgb, sf, tf)`. |
| `src/astrostack/export.py` | `stretch_to_8bit`/`save_jpg_preview`/`save_png_preview`: new kwargs `ghs_b=None, ghs_lp=0.0, ghs_hp=1.0, clip_mode="rgbblend"` — when `ghs_b is None` use legacy path (zero change). |
| `src/astrostack/preview.py` | `render_display_uint8` + `DEFAULT_GHS_D`: same optional kwargs; when HP<1, apply HP segment (highlight protection) — this is the key user-visible win. |
| `src/astrostack/cli.py` | `preview --ghs-b --ghs-lp --ghs-hp` (and `stack/export` if applicable); help text: "ghs = generalized hyperbolic (best for faint nebulae); -ghs-hp<1 preserves star cores". |
| `src/astrostack/gui/main_window.py` | add `ghs_b_spin`, `ghs_lp_spin`, `ghs_hp_spin` (ranges: b [−5,15] step 0.1, LP/HP [0,1] step 0.01), wired to the same stretch combo "ghs". |
| `src/astrostack/auto_optimize.py` | `_optimize_stretch` curve loader extended with `ghs_b/ghs_lp/ghs_hp` if the optimizer ever searches them (out of scope: only accept/validate). |
| `tests/test_render_stretch.py`, `tests/test_export_stretch.py` | add golden + gate tests (§8). |
| `docs/` (if exists) | one paragraph: when to use MTF vs asinh vs GHS (§9). |

## 5. Interfaces (pure, xp-compatible)

```python
# stretch.py
def ghs_payne_curve(x, D, SP, b=0.5, LP=0.0, HP=1.0, BP=0.0):
    """Siril PAYNE_NORMAL GHS (ght.c formula). Raises ValueError on bad ranges."""
    ...
def rgb_blend_clip(rgb, sf, tf, amount=1.0):
    """Siril RGBBLEND clipping: k·sf + (1−k)·tf with largest k keeping all ≤ 1."""
    ...
# export.py / preview.py keep existing signatures; new optional kwargs only.
```

## 6. Params & defaults

| Param | Default | Source |
|---|---|---|
| `D` (amount) | 5.0 (existing `DEFAULT_GHS_D`; GUI 1–20) | AstroStack today; Siril GUI 0–10 |
| `SP` | 0.05 / auto-from-sky (median) | AstroStack today (`export.py:84-88`); Siril: user picks from histogram/sky |
| `b` (bias) | 0.5 | Siril GUI default (`histogram.c:62`); CLI default 0.0; AutoGHS default 13 (recommend 0.5) |
| `LP` | 0.0 | Siril default; range [0, SP] |
| `HP` | 1.0 | Siril default; range [SP, 1]; **recommend 0.7–0.9 for star-core preservation** |
| `BP` | 0.0 | Siril; only meaningful pre-shift |
| clip mode | `rgbblend` (new path) / `clip` (legacy) | Siril default RGBBLEND |
| color model | human luminance (Rec.709) | existing AstroStack; Siril human default |
| limits | shadows 3.0 %, highlights 99.9 % | existing |

## 7. Edge cases

1. LP/SP/HP ordering violations → raise `ValueError` (mirror Siril `command.c` checks), never silently clamp.
2. `D=0` or `b=0` → identity (clamp to [0,1]) — matches Siril `GHT()` D==0 branch.
3. `HP < 1` with `SP` near 1 → linear tail dominates; fine. `SP=0` → left segment degenerate, curve = normalized asinh — works.
4. Saturated 65535 stars: HP zone keeps them below clip; RGB-blend prevents channel clipping fringes. No NaN inputs (contract: caller passes finite floats).
5. Mono input: curve on the single channel, same gain path (existing handling).
6. Degenerate normalization (hi ≤ lo) → existing fallback (min/max) applies before curve.
7. `b` negative (power kernel branch with reciprocal power) — validated in Siril source; keep the `b<0` branch for completeness (b≈−1.4 approximates asinh per Payne/Cranfield tutorial; measured 0.021 max abs diff in my validation, §4.3).

## 8. Test plan

### Golden vectors (new, CPU pytest)
1. `ghs_payne_curve` vs hand-computed Siril reference values (fixed D=5, B=0.5, LP=0, SP=0.05, HP=0.7): assert `y(0)=0`, `y(1)=1`, `y(SP)=0.2751` (measured), `y(HP)=0.9322` (measured), `y(LP)=0` — tolerance 1e-9.
2. Continuity: `|y(LP⁻)−y(LP⁺)|`, same at SP, HP → ≤1e-12.
3. Monotonicity + bounded [0,1] on 4097-grid (mirrors `test_stretch_curves_are_monotonic_and_bounded_in_01`).
4. Legacy `ghs_curve` regression: unchanged bytes on 3 (D,SP) pairs vs pre-change reference (stored golden).
5. `rgb_blend_clip`: crafted (r,g,b) with one clipped channel → k found such that all outputs ≤1; equivalence to CLIP when nothing clips.
6. Edge: D=0→identity; bad ranges raise; mono path.

### Gates (the task's requested metrics — extend `tests/test_render_stretch.py` scene)

| Gate | Fixture | Pass criterion |
|---|---|---|
| Ring SNR (faint nebula contrast) | synthetic ring+stars scene (existing `_scene()`) | `GHS(HP=0.7)` ring contrast ≥ asinh-type (bias > 0) |
| Star flux preservation | same scene, `_aperture_flux` | `flux_GHS_HP / flux_asinh > 1.5` (existing sp-hp test already asserts >1.5 vs asinh a=300) |
| ΔE2000 color | synthetic RGB stars + sky, compare stretched vs reference primaries | ≤ 2.0 between GHS(HP=0.7) and GHS(HP=1) on non-saturated pixels; report table |
| Legacy parity | export/preview default render | byte-identical vs pre-change output (fix golden image) |

### E/G integration
- `test_preview.py::test_ghs_display_white_point_default_keeps_hot_pixels_below_clip` re-run with HP<1 — HP must *increase* hot-pixel margin.
- Determinism: two runs → identical uint8 (sha256).
- CPU only; GPU path unaffected (no GPU stretch kernel exists; stretch stays NumPy — note for future: Numba/CuPy fused kernel optional, gated ≥2×).

## 9. Perf budget

Curve = O(1) vectorized ops on float64 `(H,W)` + gain multiply; measured cost of the asinh-type path today is negligible vs JPEG/PNG encode. Payne kernel: ~6 extra power ops per pixel over the grid — still ≪1 ms/4K frame. RGB-blend requires second curve pass per channel (tf) → ~2× curve cost, still ≤ few ms. No gate needed; note in telemetry `stretch_kernel_payne=1` when active.

## 10. Fallback policy (no-silent-fallback)

1. `ghs_payne_curve` invalid params → `ValueError` with reason string (no clamp, no identity fallback).
2. Legacy `ghs_curve` never routes through Payne — if a caller passes `ghs_b` to an old code path, raise `TypeError` (explicit), don't ignore.
3. GPU/CPU: stretch is host-only; no device fallback exists (fine). If a future GPU kernel fails → CPU path with logged reason (mirror convention).
4. Telemetry: `{stretch, ghs_b, ghs_lp, ghs_hp, clip_mode, wall_ms}` in the existing stretch telemetry row.

## 11. Open questions

| # | Question | Evidence needed | Blocks |
|---|---|---|---|
| Q1 | HP default: 1.0 (parity with today) vs 0.7–0.9 (star preservation). Siril default is 1.0 but tutorials push HP<1 for star cores. | Golden real-data render on M45 + NGC7293: star FWHM/flux vs ring SNR tradeoff curve (§8 gates) — pick default only if win is consistent | HP default freeze |
| Q2 | b: keep 0.5 (Siril GUI) or expose but default 0.0 (Siril CLI)? | No measurable difference expected at HP=1/LP=0; decide by aesthetic A/B on 5 real frames | b default |
| Q3 | RGB-blend as default for new path vs keep CLIP? (changes output when channels clip: only hot cores) | ΔE2000 rings + star  fringes on M45 (saturated cores) | clip default |
| Q4 | CLI D units: linear (GUI-like) vs log `expm1` (Siril CLI)? AstroStack has no CLI GHS-D today except preview's fixed 5.0 | nothing — pick linear for consistency with GUI | CLI surface |
| Q5 | Should `auto_optimize` gain GHS parameter search (SP/b/HP)? | value only if Q1 shows HP matters on real data | auto-opt scope |

---

*Multi của card 37. Sources: Siril `src/filters/ght.c` (GitLab mirror, master), `ght.h`, `asinh.c`, `mtf.c`, `src/core/command.c` (process_ght_args / process_autoghs), `src/gui-gtk4/histogram.c` (GUI defaults), `uifiles/histogram_dialog.ui` (ranges), Siril docs `Processing.html#stretching` + tutorial `siril.org/tutorials/ghs` + `ghsastro.co.uk/information` (history). Measured: `reports/research_20261107/_tools/validate_ghs.py` (equivalence 1e-16, Payne continuity, slopes), `validate_bneg.py` (b≈−1.4 ≈ asinh). No source file in AstroStack was modified.*

---

## Appendix A — Stretch decision guide (chốt: khi nào dùng cái nào)

| Nhu cầu | Chọn | Lý do (nguồn) |
|---|---|---|
| Preview/export mặc định, dải động lớn, giữ chi tiết sao | **GHS** (SP≈sky, D tăng dần, HP<1 để bảo vệ sao) | Siril docs: "most capable and modern tool", HP "preserving highlight details and preventing star bloat"; tutorial workflow |
| Cân bằng nhanh, 1 núm xoay, autostretch | **MTF** | Siril docs: "easily automated and that's why auto-stretched view uses it" |
| Curve tối giản (1 tham số), không cần HP | **asinh** | công thức Lupton; không có vùng bảo vệ highlight → dễ cháy sao khi kéo mạnh |
| Bảo toàn màu khi clip mạnh ở điểm sáng | **RGB-blend** (mọi stretch) | Siril docs §clipping modes; mặc định của Siril |
| Bảo toàn màu tổng thể | human-luminance linked stretch | Siril docs: "luminance modes can be better at preserving colours" |

## Appendix B — Reflected parameter semantics (verbatim from docs)

- SP: "the point at which the stretch will be most intense"; pick just left of the main histogram peak for initial stretches (tutorial).
- b: "determines the concentration or focus of contrast addition around SP" — high b = narrow range = stronger local contrast; b≈−1.4 duplicates asinh (tutorial).
- LP: "shadow preserving range between 0 and SP where the stretch will be linear, preserving shadow detail".
- HP: "a region between HP and 1 where the stretch is linear, preserving highlight details and preventing star bloat".
- D: "the strength of the stretch, between 0 and 10" (CLI log units); increase slowly; back off if stars bloat or histogram bifurcates (tutorial).
