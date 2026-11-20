# Card 85 — the CLI fixed cost is startup, not compute: 2.4 s of imports gone

Date: 2026-11-19 · Status: **landed** (measured) · Lane: AP-21 (the
~6.6 s fixed-cost item, roadmap C5).

## 1. Where the fixed cost actually lives (py-spy, fused CLI)

The roadmap called the ~6.6 s fixed overhead "C5 WCS bootstrap".  The
profile says otherwise — of a 5.6 s fused-CLI run:

| chain | wall |
|---|---|
| `collect_fingerprint` → `_probe_gpu` → `get_device_info` | **3.22 s** |
| ↳ of which `_register_cuda_dlls` → **`import torch`** | **2.38 s** |
| `registration.wcs_bootstrap` import chain | 0.46 s |
| core module imports (astropy/scipy/astrostack) | ~1.5 s |
| the actual fused compute + registration | ~1 s |

`_register_cuda_dlls` imported torch on EVERY run solely to locate
torch's bundled CUDA lib dir for CuPy's DLL search path — while the
site-packages path glob **right below it** already finds `torch/lib`
without importing anything (pip, conda, user-site and frozen layouts all
live under a scanned root).  The wcs_bootstrap chain (plate-solving
imports) was pulled eagerly by `registration.__init__` AND
`registration/pipeline.py:48`, even though only the WCS-bootstrap routes
need it.

## 2. The fixes

1. **path-first torch discovery** (`gpu/__init__._register_cuda_dlls`):
   the glob runs first; `import torch` is a LAST RESORT only when no
   `torch/lib` directory was found by path (exotic non-site-packages
   installs).  Same directory gets registered on every realistic layout.
2. **lazy wcs_bootstrap** (PEP 562 `__getattr__` in
   `registration/__init__.py`; `pipeline.py` keeps only string
   annotations + a lazy `_relative_wcs` forwarder).  `from
   astrostack.registration import WCSBootstrapper` still resolves.

Pins (`tests/test_startup_import_hygiene.py`, 3, CPU-runnable
subprocess tripwires): the package import does NOT pull wcs_bootstrap;
the lazy names still resolve; `_register_cuda_dlls` leaves `torch`
unimported when path discovery works.

## 3. Measurement

py-spy raw, same command before/after: **5.58 s → 3.16 s (−43 %)**;
probe chain **3.22 → 0.50 s**, wcs chain **0.46 → 0.00 s**.

**Measurement-context correction (honesty):** both profiled invocations
turned out to run the fused engine's LOUD REFUSAL path
(`--registration-model star on fused requires --no-auto-exclude`) — the
profiles captured startup + refusal, not a completed fused stack.  The
delta is startup cost, which is run-independent, so the numbers stand as
startup measurements; a real fused run (`--no-auto-exclude`) afterwards
completed cleanly and wrote its master.  Lesson folded in: read the
program's output while profiling it (same family as S38 — prove the path
you measured is the path you meant).

## 4. Residue (the fixed cost after this card)

- `collect_fingerprint` still costs 0.5 s (cupy import + NVRTC kernel
  probe + onnxruntime providers in `_probe_libs`) and is **log-only
  telemetry** (card 40 P0 skeleton) — deferring it behind the run or
  trimming its probes changes the fingerprint/cache-key semantics, so it
  is a separate measured item, not a drive-by;
- core module imports ~1.5 s (astropy/scipy) — further lazy-importing is
  diminishing returns with real blast radius;
- the fused route's flag contract (`star` + fused needs
  `--no-auto-exclude`) is worth a friendlier auto-route message someday.
