# Research Card — Overlap Normalization (Siril `normalization.c` port assessment)

- Date: 2026-11-07 · Status: draft (for team review)
- Target phase: P2/P3 normalization · Plan ref: `BUILD_PLAN_FROM_SCRATCH.md` §2.4 (AMEND: "additive/multiplicative/scale + overlap-based")
- Primary digest(s): Siril source `src/stacking/normalization.c` (read in full, `D:\tapcode\research\astro-stackers\siril\src\stacking\normalization.c`); AstroStack `src/astrostack/fits_stack.py` + `src/astrostack/integration/pipeline.py`; Brown & Lowe 2007 IJCV (gain compensation — verified via OpenCV `GainCompensator` docstring `@cite BL07` and Wikipedia "Image stitching" §Blending); plan §2.4.
- Decision préview: **DO NOT implement now** — overlap normalization only pays off with a full-canvas/mosaic output mode, which AstroStack does not have. Full algorithm + spec below so it lands as a self-contained PR when mosaic/full-canvas ships.

## 1. Goal

Specify the overlap-based normalization algorithm (Siril `normalization.c`) for AstroStack: per-pair robust statistics over the mutual registration overlap, then a global least-squares solve for per-frame offset/scale with the reference frame anchored. This card answers: how Siril does it (formulas, geometry, estimators), where it differs from AstroStack's current single-reference global-stats normalization, and when the port is worth it.

## 2. Algorithms

### 2.1 Siril pipeline shape (`normalization.c`)

`do_normalization` (`normalization.c:46-79`) chooses between two paths:
- classic path (`compute_normalization`, ref stats per frame) when `!overlap_norm`;
- **overlap path** (`compute_normalization_overlaps`, `normalization.c:666-938`) when `overlap_norm` set.
Overlap path is forced off if `!maximize_framing` (`command.c:11768-11770`), only allowed with mean stacking (`command.c:11577`), incompatible with noise weighting (`command.c:11776-11779`), warns > 30 images (`MAX_IMAGES_FOR_OVERLAP`, `stacking.h:8`). UI text is explicit: *"This option should normally be used to stitch stacked mosaic tiles, not subs"* (`gui-gtk4/stacking.c:213-216`).

Phase 1 — pairwise overlap statistics, cached in `seq->ostats[n][ijth]` (per layer `n`, per unordered pair `ijth`):
- `compute_overlap` (`normalization.c:420-456`): pure geometry from registration homographies. `translation_from_H(H, &dx, &dy)` → `dx = H.h02`, `dy = -H.h12` (`registration.c:317-320`). Integer rounding:
  - `dx = round(dxj - dxi)`, `dy = round(dyi - dyj)` (difference of the two frames' translations);
  - intersection rectangles: frame i box `[max(0,dx), max(0,dy)) × [min(rxi, dx+rxj), min(ryi, dy+ryj))`, frame j the mirror; 0 if no overlap (`x_tli < x_bri && y_tli < y_bri`).
- `_compute_estimators_for_images` (`normalization.c:458-599`): reads **partial FITS of the two overlap rectangles only** (`readfits_partial_all_layers`), concatenates paired pixels `(datai[k], dataj[k])`, skips zero pixels, requires `Nij > 3`.
  - Lite (`lite_norm`): median + MAD (`histogram_median_float`, `siril_stats_float_mad`).
  - Detailed: `IKSSlite(datai … &li, &si)` per side (`normalization.c:580-585`) — same IKSSlite as AstroStack `algorithms/statistics.py:120 compute_ikss_lite`.
- Switch `args->normalize` (`settings.h:34-40`): `NO_NORM, ADDITIVE, MULTIPLICATIVE, ADDITIVE_SCALING, MULTIPLICATIVE_SCALING`.

Phase 2 — global solve, `solve_overlap_coeffs` (`normalization.c:296-355`), per layer, dense N×N linear system (N = nb_frames − 1, reference fixed), GSL LU decomposition.

**Additive case** (offset `o_i`, ref `o_ref = 0`, locations `Mij[i][j]` = location of image j's overlap data as seen from image i's stats):

```
minimize Σ_{(i,k), k≠i} Nij(i,k) · [ (Mij(i,k) − Mij(k,i)) − (o_i − o_k) ]²

A[i][i] = Σ_{k≠i} Nij(i,k);   A[i][j] = −Nij(i,j)
b[i]    = Σ_{k≠i} Nij(i,k) · (Mij(k,i) − Mij(i,k))
output: poffset[i] = −o_i        (normalization.c:894)
```

**Multiplicative case** (scale `s_i`, ref `s_ref = 1`):

```
minimize Σ_{(i,k)} Nij(i,k) · [ s_i·Mij(i,k) − s_k·Mij(k,i) ]²

A[i][i] = Σ_{k≠i} Nij(i,k)·Mij(i,k)²;   A[i][j] = −Nij(i,j)·Mij(i,j)·Mij(j,i)
b[i]    = Nij(i,ref)·Mij(ref,i)·Mij(i,ref)          (reference term moves to RHS)
output: pmul[i] = s_i                   (normalization.c:903)
```

Both derive from gradient-zero (normal equations) of the quadratic — **this is exactly Brown & Lowe 2007 gain-compensation structure** (per-image gain from overlapping pixels, sparse linear system; OpenCV `GainCompensator` implements it, docstring cites BL07; Wikipedia "Image stitching" §Blending confirms the idea: "minimizing intensity difference of overlapping pixels"). Brown solves for gains `g_i` minimizing `E = ½ Σ_i Σ_j Σ_{p∈R(i,j)} (g_i I_i(p) − g_j I_j(p))²`; Siril's variant replaces raw pixels with **robust location/scale estimators per overlap** and adds the additive (offset) twin. [verified: Siril code; Brown & Lowe 2007 IJCV 24(8):965-986; OpenCV `modules/stitching/include/opencv2/stitching/detail/exposure_compensate.hpp` — `GainCompensator` `@cite BL07`]

**Combined modes** (`compute_normalization_overlaps` `normalization.c:875-906`):
- `MULTIPLICATIVE_SCALING` / `ADDITIVE_SCALING`: solve scale first using `Sij` (MAD or IKSS scale) with `additive=FALSE` → set `pscale`; **re-normalize** `Mij[i][j] *= pscale[i]`; then solve offset with the scaled `Mij` (`additive=TRUE`) → `poffset = −o`.
- `MULTIPLICATIVE`: solve with `Mij`, `additive=FALSE` → `pmul`.
- `ADDITIVE`: solve with `Mij`, `additive=TRUE` → `poffset = −o`.

### 2.2 What AstroStack has today (single-reference, global)

- CLI (`fits_stack.py`): `_estimate_frame_normalization` (`:134-194`) — per-frame global median + 1.4826·MAD over a 1/4-downsampled full-frame read, reference = first frame; `_apply_frame_normalization` (`:197+`) modes `add/mul/addscale/mulscale` all relative to frame 0; normalize pre-pass at `:4432-4544`, applied at warp time (`:6544-6559`), skipped if stats `None` (`:6996`). `_normalize_aligned_tiles` (`:101-131`) is the deprecated per-tile variant.
- GUI (`integration/pipeline.py`): **no per-frame normalization at all** — calibration/CC, alignment onto reference canvas, stack, then `_clip_to_common_overlap` (`:2111-2141`). Per-frame shifts available as `meta.registration_shift` (`:138`) and `_frame_valid_rect` (`:2078+`) already computes axis-aligned overlap rects on the reference grid.

**Structural difference:** AstroStack anchors every frame to one reference frame's *global* statistics; Siril overlap uses *pairwise, location-specific* evidence and solves so **all overlapping pairs agree simultaneously**. When every frame covers the full output canvas (the AstroStack case — output clipped to common overlap), the two methods converge; when frames only partially overlap (mosaic tiles, large dithers), the pairwise system is the only consistent estimator.

### 2.3 Decision (which variant to implement *if* ported)

Port `addscale`/`mulscale` (scale-first, then offset) as the default pf — matches Siril's `ADDITIVE_SCALING`; implement with the **lite** estimators first (median/MAD, reuse `compute_ikss_lite`), detailed IKSS only as an optional upgrade. Matches AstroStack's existing `_estimate_frame_normalization` stat choice and Siril's own default.

## 3. Data flow

Proposed (future module; no code written):

| Stage | Tensor | Shape | dtype | Notes |
|---|---|---|---|---|
| in | pairwise overlap rects | 2 rects per pair | int (x,y,w,h) | from `registration_shift` (translation) or `registration_matrix` affine corners (conservative bbox, same as `_frame_valid_rect:2089-2098`) |
| read | partial frames | `(2, H_o, W_o)` per pair/layer | uint16/float32 | reuse `_read_tile` tiling; skip if `Nij ≤ 3` |
| stats | per-pair location/scale | 2 values per pair per layer | float64 | median/MAD (lite) or `compute_ikss_lite` (detailed) |
| solve | dense `(N,N)` + `(N,)` | N = n_frames−1 | float64 | numpy `linalg.solve` (LU) — N ≤ ~100, trivial |
| out | `pscale`, `poffset`, `pmul` | `(n_layers, n_frames)` | float64 | fed into the existing `_apply_frame_normalization`-equivalent application path |

Layout invariant: linear intensity until final stretch; per-frame coeffs shared across tiles (never per-tile stats — the documented seam bug, `fits_stack.py:108-111`).

## 4. File map (when implemented)

| File | Change |
|---|---|
| `src/astrostack/algorithms/overlap_norm.py` | **NEW.** Pure xp-agnostic core: `compute_overlap_rects(shifts)`, `collect_pair_stats(paths, rects, mode)`, `solve_overlap_coeffs(Nij, Mij, Sij, additive)`, `solve_scale_then_offset(...)`. No I/O; I/O lives in the caller. |
| `src/astrostack/fits_stack.py` | EDIT. New `--normalize overlap` mode: compute rects from registration shifts (already available at normalize time? — verify ordering; registration runs before normalize in `stack`), reuse `_read_tile` partial reads, then existing apply path with per-frame coeffs. |
| `src/astrostack/integration/pipeline.py` | EDIT (only when full-canvas/mosaic output exists). Wire `normalize="overlap"` into `_clip_to_common_overlap`'s upstream; needs the pairwise rects from `registration_shift`. |
| `tests/test_overlap_normalization.py` | NEW. Golden vectors + parity (§8). |

Deliberately **not** touching `_normalize_aligned_tiles` (dead-ish, seam-prone) beyond what already exists.

## 5. Interfaces (proposed; pure, xp-compatible)

```python
# algorithms/overlap_norm.py
@dataclass(frozen=True)
class OverlapNormParams:
    mode: str = "addscale"            # add | mul | addscale | mulscale
    lite: bool = True                 # median/MAD; False = IKSSlite detailed
    min_overlap_px: int = 4           # Nij > 3, mirrors Siril normalization.c:567

def compute_overlap_rects(
    shifts: Sequence[tuple[float, float]],
    shape: tuple[int, int],
    matrices: Sequence[np.ndarray | None] | None = None,
) -> list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None]: ...
def collect_pair_stats(
    paths: Sequence[Path], rects: Sequence[...], mode: str, lite: bool,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:   # (Nij, Mij, Sij) triangles, float64
def solve_overlap_coeffs(
    Nij: np.ndarray, Mij: np.ndarray, Sij: np.ndarray | None,
    index_ref: int, additive: bool,
) -> np.ndarray:                                   # (N,) coeffs for non-ref frames
def solve_scale_then_offset(
    Nij: np.ndarray, Mij: np.ndarray, Sij: np.ndarray, index_ref: int,
) -> tuple[np.ndarray, np.ndarray]:               # (pscale, poffset)
```

Raises `StackError` with reason `overlap_no_pairs` (no pair has Nij > threshold), `overlap_singular_system` (LU pivot ~ 0 — happens if the frame graph disconnects), `overlap_deg_scale`.

## 6. Params & defaults

| Param | Default | Source |
|---|---|---|
| `mode` | `addscale` | Siril `ADDITIVE_SCALING` order (scale first, then offset) — `normalization.c:875-897` |
| `lite` | `True` | Siril `lite_norm` default path (`normalization.c:807-817`); AstroStack already uses median/MAD global stats |
| `min_overlap_px` | 4 (`Nij > 3`) | Siril `normalization.c:567` |
| `index_ref` | frame 0 | AstroStack `_estimate_frame_normalization` convention (`fits_stack.py:146`) |
| stat recompute | cache | Siril persists `ostats` to sequence file (`needs_saving`, `normalization.c:74,535`); AstroStack equivalent = reuse `ramp_norm_cache` pattern (`fits_stack.py:4494-4507`) |

## 7. Edge cases

1. **Disconnected overlap graph** (mosaic panels that never touch): the system splits; a singular `A` or NaN solve must raise `overlap_singular_system`, never silent identity. (Siril doesn't guard this — LU will just produce garbage; we must.)
2. **No overlap pair with `Nij > 3`**: raise `overlap_no_pairs` → caller falls back to the existing global per-frame normalize with a logged reason (explicit degrade, no silent behavior change).
3. **Zero pixels / NaN**: paired collection skips zeros (Siril `normalization.c:554-565`); NaN pixels must be skipped identically; all-invalid pair → pair contributes nothing.
4. **Rotation/scale overlap**: only translation (or affine-bbox conservative) rects — mirrors `_frame_valid_rect` bounds; for `registration_matrix` non-translation, use corner-bbox as in `:2089-2098` (conservative, never wrong).
5. **Saturation**: median/MAD are robust; a saturated bridge between frames biases location — acceptable, same as Siril; detailed IKSS clip (±6·MAD) mitigates.
6. **Reference-frame anchor**: if the reference is filtered out (auto-exclusion), re-anchor at the first surviving frame and re-solve (Siril `find_refimage_in_indices` at `normalization.c:690-696` requires the ref to be in the set; we re-anchor instead of erroring).
7. **RGB layers**: solve per layer independently (Siril loops `n < nb_layers`, `normalization.c:736-755`); do not mix channels.
8. **Determinism**: dense LU on float64 is deterministic given identical input order; thread pool must not reorder pairs (use fixed `(i,j)` iteration like Siril's `for j=i+1` nesting).

## 8. Test plan

### Golden vectors (`tests/test_overlap_normalization.py`, CPU pytest)

1. Two frames, 50 % overlap, synthetic constant + per-frame offset: `add` recovers the true offset within 1e-9 (pure linear system).
2. Two frames, multiplicative gain mismatch: `mul` recovers gain exactly; `mulscale` also correct.
3. Three-frame chain overlap A-B, B-C, **no A-C overlap**: system connected through B; offsets/gains consistent; solution equals least-squares optimum (compare against `np.linalg.lstsq` on the expanded pairwise residual).
4. Frame graph with a disconnected pair → `overlap_singular_system` raise.
5. `Nij ≤ 3` everywhere → `overlap_no_pairs`.
6. Rectangle geometry: shift (3, −5) → integer rects match `_frame_valid_rect` reference output; no-overlap shift (dx > w) → None pair.
7. Scale-then-offset order: synthetic data with both gain and offset → `addscale` scale result equals `mul`-only solve, then offset equals `add` solve on re-normalized locations (mirrors Siril `:881-886`).
8. Parity: GPU? (skip — solve is 2D dense tiny; no GPU path justified; CPU float64 is authoritative).

### Gates

- Golden vectors above are the gate for the module.
- End-to-end `stack --normalize overlap` on the 5-frame M45 fixture: channel means balanced, no color cast (same acceptance as existing normalize tests).
- Determinism: two identical runs → identical coeffs + sha256.

## 9. Perf budget

Machine: RTX 5060 8 GB + Ryzen 9 8940HX (digest 05).

| Item | Budget / anchor |
|---|---|
| Pair stats (partial reads + median/MAD) | per pair ≈ one tiled read of the overlap; for N=5 frames ≈ 10 pairs, ≤ 0.5 s total; for N=30 ≈ 435 pairs — this is why Siril caps/warns > 30 (`command.c:11797`) |
| Solve | trivial: dense N×N LU, N ≤ 100 → < 1 ms |
| Memory | only overlap rects held (Siril's memory-bounded thread count, `normalization.c:601-664` is a C-level concern; Python `_read_tile` cache already bounds) |
| Incremental cost | ~0 when the global norm is off; replaces global norm when on |

## 10. Fallback policy (no silent fallback)

1. `overlap_no_pairs` → explicit `StackError`; caller may retry with the existing global per-frame normalize + logged reason telemetry row `event: normalize_stats, mode: overlap_fallback_global`.
2. `overlap_singular_system` → raise; never identity.
3. Reference loss (auto-exclusion) → re-anchor, not error (differs from Siril which errors, `normalization.c:692-696`).
4. Telemetry: per run `(mode, lite, n_pairs, min_Nij, max_Nij, cond_number, wall_ms)`.

## 11. Open questions

| # | Question | Evidence needed | Blocks |
|---|---|---|---|
| Q1 | Does AstroStack ever need full-canvas output (mosaic mode) in v5 scope? Plan v5 has no mosaic/full-canvas item; Siril's own UI says overlap norm is for stitching mosaic tiles, not subs (`gui-gtk4/stacking.c:213-216`). | Plan triage; if no mosaic work, **this card closes as "spec only, no code"**. | implementation |
| Q2 | Are per-frame shifts available at normalize time in `fits_stack.stack` before warp? (Registration runs before normalize pre-pass — verify call order at `fits_stack.py:4432`.) | code-read | integration point |
| Q3 | Is the pairwise global solve empirically better than single-reference global stats on same-target subs (the only current output mode)? Expect ≈ equal when all frames cover the full canvas; quantify on the 5-frame fixture + a strong-gradient set. | A/B test | whether to even add a flag now |
| Q4 | Additive vs multiplicative vs both: which correction does the M45 ramp (dawn gradient) need? Siril defaults users to `ADDITIVE_SCALING` in GUI? (check `gui-gtk4/stacking.c` default) | GUI default check + A/B | default mode |

---

*End of card 32. Read-only research; no source file modified. All Siril citations are `D:\tapcode\research\astro-stackers\siril\src\stacking\normalization.c` unless otherwise noted.*
