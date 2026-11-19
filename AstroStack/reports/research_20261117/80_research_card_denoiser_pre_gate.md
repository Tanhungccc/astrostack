# Card 80 — the model-identity gate runs BEFORE session init

Date: 2026-11-19 · Status: **landed** (0 px, measured) · Lane: AP-21 /
finish-chain wall.

## 1. The waste

`run_auto_finish` created the ONNX denoiser session FIRST and only then
applied the "auto" identity policy ("a model trained on a DIFFERENT
stack falls back to NL-means").  Profiling pinned `try_create_denoiser`
at **75.7 s cumulative** — CUDA-EP session initialisation — for a
session the policy then rejected (the installed model's sidecar source
is a NGC7293 validation stack, not this stack), stamping
`FINCHAIN: ...NLmeans+S25-FALLBACK...` either way.

## 2. The fix

`ai.onnx_denoise.resolve_model_path()` (extracted from
`try_create_denoiser` — one implementation of the path resolution) gives
the policy the model PATH for free; `run_auto_finish` now runs the
sidecar identity probe BEFORE session creation and skips the creation
entirely on mismatch.  The post-creation check is kept unchanged as the
authoritative gate, so the final state is identical by construction.

## 3. Measurements (honest)

- masters before/after the reorder: **0 px** (the NL-means path is
  untouched code).
- wall today shows no change (125.7 s vs the 124.6-130.9 s noise band)
  because this environment's ORT currently exposes **no CUDA EP**
  ("Available providers: Azure, CPU") — the session attempt costs only
  1.6 s here and raises loudly (the S25 chain stamps the fallback).  The
  75.7 s saving materialises exactly where the CUDA EP initialises (the
  profiled run).  ORT provider availability VARIES BY PROCESS STATE —
  recorded because it silently changes the finish chain's wall by tens
  of seconds.
- pins: `tests/test_pilot_services.py` +3 (mismatched model must not
  call `try_create_denoiser` AT ALL; a matching model must be attempted;
  explicit `finish_denoiser="onnx"` forces the model).  The pre-existing
  policy test (`test_finish_auto_rejects_foreign_n2v_model`) stubs only
  the factory — with the gate moved ahead of creation it must also point
  `resolve_model_path` at the stub model (updated; its intent — foreign
  rejected, own-stack applied — is preserved and now covers the earlier
  gate too).

## 4. Wall ledger for the chain after cards 77-80

engine ~35 s (1.7 s/frame) · NL-means block ~16 s · plate solve ~8 s
(was 24) · star mask ~5 s (was 31) · session init 75.7 s -> 0 on
mismatch (was unconditional).  The remaining services mass (~85 s incl.
the local_bayes service and BE) is the next profile target.
