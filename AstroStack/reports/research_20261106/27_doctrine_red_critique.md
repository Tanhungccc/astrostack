# 27 — RED Critique of the Clean-Code Doctrine

Date: 2026-11-06. Input: Blue's doctrine brief (`caps on file/function LOC, pure cores,
registries, formula-docstrings, golden tests`) — the draft file
`26_clean_code_doctrine.md` did **not** exist at critique time, so this attacks the brief
as stated. Evidence is grounded in the code at HEAD.

---

## (a) Rules that are dangerous as stated, with code evidence

### A1. "One implementation per algorithm / registry-driven dispatch" — MUST-FIX as stated
`src/astrostack/fits_stack.py::_make_tile_combiner` (L1586–1670) is a loud if/elif
factory returning 9 combiner classes, ending in `raise StackError(f"Unsupported tile
stack method: {method!r}")`. Converting it to a decorator-registry is cosmetic; the real
danger is the doctrine's usual companion — "prefer one canonical implementation". This
repo has **three** stacking engines (CLI `TileStacker` + backend accumulators;
`src/astrostack/stacking/pipeline.py` in-memory; `src/astrostack/gpu/stacking_gpu.py::
StreamingStack`) and `gpu/stacking_gpu.py` L48–53 *documents* that its `sigma_clip`
"intentionally does not claim parity with the CLI streaming sigma-clip … which is the
reference implementation". A doctrine that forces deduplication silently changes GUI
output; a doctrine that forces a registry with default fallback reproduces incident F2
(`--stack-method winsorized/linear_fit` silently degrading to sigma-clip —
`18_risk_predictions.md` R03) and the G1–G8 silent-fallback family (R01: masked GPU→CPU
fallback produced a *fake* "0.0000 px parity"; R22/G8: all-NaN output written silently).
Loud failure at the factory is the correct pattern here.

### A2. Function LOC caps on fused kernels — MUST-FIX as stated
`src/astrostack/algorithms/fast_kernels.py::_fused_rejection_stats_kernel` (L293–359) is
one long Numba kernel fusing median, MAD, winsorized rejection *and* the inverse-variance
weighted mean in a single pass; its docstring binds its arithmetic to
`_OptWMeanTileCombiner` (`fits_stack.py` L1167). A 30–50-line function cap forces the
canonical "extract `_median_and_mad()` helper" refactor, which (i) defeats the fusion the
kernel exists for, (ii) risks Numba type-inference drift (float32/float64 promotion is
inferred per-function — splitting changes specialization invisibly), (iii) multiplies
compile units (`cache=True` compile-once is per `@njit`; more kernels = slower first
call, more cache files). Same for `_nanmedian_axis0_kernel` (L157–195): `buf =
np.empty(16)` is a magic constant that a "no magic numbers" rule would demand be replaced
by `n` — but the fixed 16-slot buffer and the K≤16 bound are the *contract* that keeps it
bit-identical to `cosmetic._nanmedian_axis0` (sort + +inf placeholder, float32 pair
averaging). That constant is load-bearing.

### A3. DRY-merging near-identical backend twins — MUST-FIX as stated
`backends.py::calibrate_batch` (L753) vs `calibrate_batch_device` (L791) are ~95% byte
identical. The difference — host array vs device-resident result "so callers can chain
further device-side work … before a single D2H copy" — is the performance point. Merging
on `return_device: bool` forces an extra copy on the hot per-tile path or an API that
lies about residency. Same family: `add_frame` vs `add_frame_batch` vs
`add_moment_batch` — batching plumbing is boring, and its docstring (L705–716) carries a
numerical guarantee ("batch partitioning only changes the float64 summation grouping,
never the rejection statistics") plus the `ASTROSTACK_CUDA_BATCH` determinism override
(L638–649). Doctrine language like "extract shared logic" must be subordinate to measured
memory-transfer budgets.

### A4. File LOC caps — MUST-FIX as stated
`fits_stack.py` is 6,360 lines; `backends.py` 1,420; `fast_kernels.py` 850. A 300–500
line file cap forces splitting `_prepare_aligned_tile` / `stack_fits`, whose stage
ordering is an invariant currently kept honest only by comments: "equalize the raw CFA
colour-class gains to green BEFORE cosmetic correction and debayer … the saturation mask
was taken on the raw values first — sensor saturation … must not shift with the class
gains" (`fits_stack.py` L2635–2643, repeated at L2922). Splitting stage functions across
files makes such ordering invariants easier to violate, harder to see.

### A5. "Pure cores" applied to vectorized numpy/CuPy bodies — SEVERITY: HIGH
`backends.py::_weighted_sigma_clip_cpu` (L185–228) is ~45 dense vectorized lines whose
intermediates (`median`, `mad`, `accepted`, `wsum`, `vsum`, `survivor_mean`) are all
K×HW or HW arrays. Splitting into 5 "pure" helpers allocates the same arrays with weaker
locality, more peak memory on large tiles, and more GPU kernel launches on the CuPy twin
(`_weighted_sigma_clip_gpu` L231–292, whose parity to CPU is itself only a *tolerance*
contract: "atol 1e-4 on realistic ADU scales"). Compactness must be judged by
operations-and-memory, not by line count, for these bodies.

---

## (b) Corrected rule wording (what Blue should actually write)

1. **Measure first, refactor second.** No compactness change to a numeric path without a
   before/after: (i) parity test run (bit-exact where the contract is bit-exact:
   `tests/test_firststep_golden_master.py` G3 sha256; `test_fast_kernels.py`), (ii)
   tolerance parity where that is the contract (`test_optwmean_gpu_parity.py`: allclose
   1e-4 + identical rejection masks; `test_sigma_clip_global_parity.py`; warp order pinned
   by `test_fused_warp_parity.py` — R06), (iii) a timing benchmark from
   `reports/perf_cpu_gpu/` / `benchmarks/stack_backend_benchmark.py`. If the benchmark
   regresses >5% or parity fails, the refactor is rejected — compactness never buys a
   behavior change.
2. **Parity/golden tests are the primary cleanliness proof.** "Clean" = the golden suite
   is byte-identical before and after. LOC reduction, prettier abstractions, and registry
   conversions earn no credit without it. This inverts the doctrine's default.
3. **Boring plumbing is allowed; math cores stay pure.** Batch sizing
   (`recommended_batch_size`), tile-grid derivation, checkpoint/registration caches,
   OOM-drain-and-retry (`_cuda_operation_error`, `CudaOutOfMemoryError` docstring: "halve
   the tile size and retry"), and `_validate_combiner_frame` guards are *exempt* from
   "dead weight" criticism. The pure core is the estimator arithmetic (median/MAD/clip/
   weight); the plumbing around it exists for reproducibility (deterministic accumulation
   order needs `workers=1`, pinned `tile_mb` — see `test_firststep_golden_master.py`
   header) and must not be folded into the core.
4. **Fused kernels and matched twins are named exceptions.** Explicit allow-list:
   `_fused_rejection_stats_kernel`, `_nanmedian_axis0_kernel` (K≤16 contract),
   `calibrate_batch`/`calibrate_batch_device`, `_weighted_sigma_clip_{cpu,gpu}`. These
   may exceed function caps; edits require the parity tests in rule 1 and an updated
   allow-list entry explaining why. No new helper may be extracted from them without a
   benchmark win.
5. **Loud failure, never silent fallback.** Every method/backend/flag dispatch must end
   in a raise (pattern: `_make_tile_combiner`'s final `StackError`). Any fallback path
   (GPU→CPU, native→python, compile-fail→CPU) must emit `gpu_fallback` telemetry +
   stderr notice and gate runs assert zero fallbacks — this is already the repo's rule
   (`18_risk_predictions.md` R27 conclusion); the doctrine must codify it, not erode it
   with "graceful degradation".
6. **Formula docstrings are contracts, with a rot check.** `backends.py` docstring on
   `add_moment_batch` (batching ⇢ float64 grouping only), `_OptWMeanTileCombiner`
   (L1174–1194: weight uses the robust winsorized level, *not* the single sample — with
   the bias rationale), `fast_kernels.py` header (median-filter bin-width error bound
   ~0.5 ADU vs 1.0 ADU tolerance) are parity-grade statements. Rule: every formula
   docstring must name the test(s) that pin it, and any change to the formula must
   change the docstring, the test, and the number in the same commit.
7. **File/function caps are advisory tripwires, not gates.** Thresholds trigger a
   review question ("is there a real split line?"), never an automated rewrite. Caps are
   measured post-format and count *statement density* for vectorized bodies (a 45-line
   numpy body counts as ≤15 "simple statements"), so splitting dense math never wins LOC
   credit.

---

## (c) Three things Blue likely missed

### M1. Formula docstrings rot into lies — and here they are load-bearing (MUST-FIX)
Formula docstrings in this repo are not documentation decoration; they are the written
half of parity contracts (`_fused_rejection_stats_kernel` ↔ `_OptWMeanTileCombiner`
arithmetic; `_nanmedian_axis0_kernel` ↔ `cosmetic._nanmedian_axis0` "bit-identical";
`_weighted_sigma_clip_gpu` ↔ CPU "atol 1e-4"). A doctrine that *mandates* formula
docstrings without binding them to tests creates a second source of truth that rots
silently. Blue needs the rule-6 pairing (formula ⇢ named test ⇢ same-commit update).

### M2. Caps encourage micro-functions, which cost kernel launches and compile units (MUST-FIX)
The repo's recent performance work is precisely *anti*-micro-function:
`add_frame_batch` (one H2D transfer instead of N), `calibrate_batch_device` (one D2H
instead of two), the fused Numba kernels (one pass instead of four). Ten tiny "pure"
functions on a CuPy path = ten kernel launches + intermediate allocations; on a Numba
path = more `@njit` compile units (slower first call, more cache invalidation) and
silently different type inference. Doctrine must state the default direction explicitly:
fuse until measured otherwise, and treat "extract function" as a *cost* on hot numeric
paths, not a virtue.

### M3. LOC metrics punish vectorized math inversely, and goldens need the boring code (OPTIONAL→MUST word carefully)
A 45-line vectorized function (`_weighted_sigma_clip_cpu`) is the *most* compact
representation of that algorithm; splitting it into 5-line helpers both inflates function
count and multiplies peak memory. Any LOC-based scorecard rewards the wrong direction.
Related: the determinism that makes goldens meaningful (`workers=1` serial accumulation,
pinned `tile_mb`, `ASTROSTACK_CUDA_BATCH`, frozen tile grid — R13: VRAM-derived grids
made `config_hash` unstable and broke `--resume`) is exactly the "boring plumbing" a
compactness drive is tempted to delete. Blue must enumerate that plumbing as protected.

---

## (d) Severity summary

| # | Point | Severity |
|---|-------|----------|
| A1 | Registry / one-implementation rule (3 engines, F2/G1–G8 history) | **MUST-FIX** |
| A2 | Function caps on fused Numba/GPU kernels | **MUST-FIX** |
| A3 | DRY-merging backend twins / batch plumbing | **MUST-FIX** |
| A4 | File LOC caps vs 6,360-line tile machinery with ordering invariants | **MUST-FIX** |
| A5 | "Pure cores" applied to vectorized numpy/CuPy bodies | HIGH |
| M1 | Formula docstrings as unbound second truth | **MUST-FIX** |
| M2 | Micro-function incentive (launches, compile units) | **MUST-FIX** |
| M3 | LOC vs vectorized code; protected plumbing list | HIGH wording, otherwise OPTIONAL |
| R1–R7 (b) | Corrected rules (measure-first, parity-as-proof, exceptions list, loud failure) | — |

**One-line position:** in this codebase, cleanliness is proven by unchanged bytes in
golden outputs and unchanged benchmark numbers — not by line counts. Any doctrine rule
that cannot survive contact with `_fused_rejection_stats_kernel`, the
`calibrate_batch`/`_device` twins, and the documented 3-engine reality must be rewritten
before Blue ships it.
