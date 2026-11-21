# Card 100 — plate-solve candidates in one vectorised pass (2.47 -> 1.66 s)

Date: 2026-11-22 · Status: **landed (bit-exact, the card-91 pin green)**
· Lane: AP-21 (services wall) / the finish chain's solve.

## 1. Where the finish chain's wall was hiding

Instrumented every named stage of `run_auto_finish` on the real
20-frame master (device=cpu, denoise skipped by the card-81
double-denoise gate):

| stage | wall |
|---|---|
| **`solve_stack_wcs`** | **5.27 s** |
| `save_jpg_preview` | 1.44 s |
| `guided_finish_pass` | 1.17 s |
| `process_background_and_noise` (BE) | 1.01 s |
| `background_neutralization` | 0.72 s |
| `flatten_background_chroma` | 0.48 s |
| `build_protect_mask` | 0.43 s |
| `fits.writeto` | 0.32 s |
| `scnr_green` | 0.09 s |
| `white_balance_from_catalog` | 0.06 s |

Solve anatomy: `detect_stars` 0.97 s cold / 0.16 s warm, `read_csv`
0.01 s per cache file, **`solve_plate` 2.47 s per ATTEMPT** — and the
chain walks up to 106 Gaia cache files until one solves, paying a full
match per wrong guess.

## 2. The fix

`_grid_hash_candidates` spent **~49 % of the solve inside its per-image-
triangle loop** (six tiny numpy calls per triangle over ~3.9 M candidate
pairs: gather, denom, abs/sub/divide, max, keep — the per-call numpy
overhead, not the arithmetic).  Card 91 vectorised the top-200
SELECTION; this card vectorises the candidate CHECK: the (image,
catalog) pairs are gathered in the Python loop in the LEGACY order
(ii-major, then the 3x3 bin-probe extend order) and the errors are
computed in one pass.

**Bit-exactness:** the expression is the same fp64 ops on the same
values (elementwise — batching is IEEE-identical), and the pair order
matches the old per-triangle `acc_err.append(errors[keep])`
concatenation exactly, so the top-200 tie-breaking is unchanged.  The
card-91 pin (`tests/test_plate_matcher_selection.py`, selection vs the
verbatim legacy construction INCLUDING >200 truncation with ties) is
green without modification.

Measured on the real finish-artifact solve (warm, interleaved x4):
**2.47 -> 1.656 s (-33 %)**, `rms_arcsec` deterministic across runs.
The full finish chain: **10.81-14.69 s -> 8.29 s**.

## 3. The solve's remaining tail (named, next)

106 cache files are attempted in order; each wrong guess pays the full
1.66 s match.  A pre-filter (field coverage / catalogue-size check
before matching) or a first-guess ranking is the next lever there —
separate card, because it touches the offline-cache policy.
