# Card 68 — AP-16: the post-process policy (measured choices, every one reasoned)

Date: 2026-11-18 · Status: **implemented (§3)** · Roadmap: **AP-16**

## 1. The gap this closes

`recommend_config` already PRODUCED post-process opinions — and they were
dropped or contradicted:

* `deconv_method` (its own measured rule: `richardson_lucy` only when the
  measured PSF fwhm > 4 px) sat in `DEFERRED_KEYS` as "M4" — produced and
  dropped (card 51 §1's exact failure mode).
* the plan's `colour` was hardcoded `"none"` with the reason "PCC
  selection is AP-5" — AP-5 landed earlier today (card 65).
* the agent door re-derived `auto_finish` from `denoise_method` while the
  plan audited a separate `finish` decision — two sources of truth for one
  choice (S31 waiting to happen).

## 2. One policy, one source of truth

`pilot.plan.recommend_postprocess(recommendation) -> {name: (value, reason)}`
decides **colour / finish / rl / denoise / stretch** from the brain's own
measurements and feeds BOTH surfaces:

* `build_plan` — the `colour` and `finish` decisions take the policy's
  value AND reason verbatim, and a new **`deconv`** decision carries the
  RL choice into the audit;
* the doors (`agent.auto_process`) — `ServiceOptions` maps from the SAME
  output (`color_calibrate`, `rl_iters`, `auto_finish`) and the summary's
  `postprocess` block reports every choice with its reason ("mỗi lựa chọn
  có reason" — the acceptance).

Choices and their rules (all sourced):

| choice | rule | source |
|---|---|---|
| colour | `star_wb` when `mean_star_count >= 5` | PROVISIONAL (AP-16 acceptance run); the WB's own `star_white_balance(n_stars=200)` fallback covers the tail |
| rl | `rl_iters = 15` iff `deconv_method == richardson_lucy` | the brain's measured fwhm > 4 px rule (recommend_config) + the engine's own default |
| finish | `noise2astro` ALWAYS | the acceptance ("output needs no manual finishing") + the chain self-guards (S25 named fallbacks) |
| denoise | rides the finish chain | one implementation |
| stretch | export-only | "the master stays linear" |

S31 honesty kept: `deconv_method` LEFT `DEFERRED_KEYS` and the new `deconv`
label leaves `not_applied` only when the RL service actually ran on the
master (`services.rl is not None`); `mean_star_count`/`median_fwhm` join
the closed recommendation vocabulary (the card 51 §5.1 extension
mechanism) with the `test_every_key_is_routed_or_deferred` table updated —
no key is silently dropped.

## 3. Tests (tests/test_postprocess_policy.py, 5)

* pure pins: the colour boundary at exactly `STAR_WB_MIN_STARS`; RL follows
  the brain's fwhm rule and an UNMEASURED PSF never enables deconvolution
  ("never guess"); finish is always on; **every choice has a non-empty
  reason**.
* derivation: `build_plan`'s `colour`/`finish`/`deconv` values AND reasons
  equal the policy's output (one source of truth).
* the agent door: `summary["postprocess"]` carries all five choices with
  reasons, and the services actually requested agree with the policy
  (`color_cal` present iff colour == star_wb; `finish_path` iff finish on).

Full suite **1896 passed / 24 skipped / 0 failed**.

## 4. Not in scope

* PCC at service level (needs WCS on masters — card 65 §5); the policy's
  colour choice records that boundary in its reason.
* The 3-field × 20-frame acceptance run is AP-9's integration gate.
