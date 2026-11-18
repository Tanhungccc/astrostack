# Card 65 — Auto-PCC policy (AP-5): v2 vs v1 decided by measurement, stamped

Date: 2026-11-18 · Status: **implemented (§4)** · Roadmap: **AP-5**

## 1. What existed before

PCC v2 (card 44: forced-PSF photometry x XP spectra) and PCC v1
(detection x Gaia match) both existed behind manual doors: `astrostack-adv
spcc` called **v1** unconditionally, v2 had no production caller, and the
white reference (`teff:6500`, card 44 §3) was a buried parameter.  Nothing
decided which engine a given master deserved, and the master never said
what ran.

## 2. The policy (roadmap AP-5, verbatim — no selector)

```
v2  when  star_integrity.ok  AND  assess_catalog_readiness == "ok"
v1  otherwise
```

* **integrity gate** — `star_integrity.measure_star_integrity` (card 47
  signature: peak/sky >= 2.0; collapsed stacks measure 1.14-1.75, healthy
  10.5-17.8).  A star-free master cannot be photometrically calibrated by
  EITHER engine; v2 refuses it outright (`no_stellar_signal`) and v1 would
  confidently fit noise.
* **readiness gate** — `catalog_provider.assess_catalog_readiness` on the
  WCS-derived cone (offline preflight, never networked).  Anything else
  than `"ok"` degrades to v1 with a `catalog_<readiness>` reason — a NEW
  preflight label can never pass the gate by accident (pinned by test).

Pure decision core `decide_auto_pcc(...)` (no pixels, no I/O) + thin
dispatch `auto_pcc(rgb, wcs, ...)` in `celestial/calib/auto_pcc.py`.

## 3. The stamp + the white reference

* `PCCFALLBACK=<reason>` — `None` only for a clean v2.  Policy reason (why
  not v2) and inner-engine reason (why not photometric) **combine**; the
  inner one is more specific and is kept, never replaced.  `cmd_spcc`
  stamps `SPCCMETHOD` / `PCCFALLBACK` / `PCCWHITE` into the master header
  on every outcome (applied, skipped, engine error).
* **auto white-reference selection** = the policy carries `PCCv2Params.
  white_ref` (`teff:6500`) automatically and records it — deliberately no
  user selector ("không thêm selector").  A measured white-reference CHOICE
  (ensemble-derived, SED candidates) is a separate measurement programme,
  not guessed here.

## 4. Results / tests (2026-11-18)

* `tests/test_auto_pcc.py` (7): every fallback reason pinned headless —
  `no_stellar_signal` (REAL integrity gate on a flat frame), `catalog_
  uncovered`, `catalog_insufficient_stars`, unknown readiness label cannot
  pass, `wcs_unusable` degrades loudly to the labelled fallback (neither
  engine can run without WCS), inner v2 reason kept, policy+inner reasons
  combine.
* `tests/test_cli_advanced_spcc.py` gained the production-door stamp test:
  the master records `PCCFALLBACK` + `SPCCMETHOD` whatever the policy
  decides; `PCCFALLBACK=NONE` may only accompany `SPCCMETHOD=photometric_
  spcc_v2`.
* Existing SPCC tests unchanged and green (mono/SKIPPED semantics kept).
* Full suite **1885 passed / 14 skipped / 0 failed** (the known perf-budget
  flake under peer training load excluded).

## 5. Not in scope (recorded, not forgotten)

* PCC in the pilot's file-level service chain needs WCS on masters (plate
  solving door) — `cmd_spcc` is the wired door today.
* v2 queries the Siril XP pack while readiness probes the Gaia provider:
  readiness `ok` does not guarantee pack presence — v2's own labelled
  fallback covers that (`too_few_phot_stars` etc.).
