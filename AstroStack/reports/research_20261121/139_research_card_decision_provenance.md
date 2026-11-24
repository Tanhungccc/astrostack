# Card 139 — AP-31(b): the decision provenance (3 states) and the
# "who dropped it" record

Date: 2026-11-23 · Status: **landed (b); (a) named next** · Roadmap:
**AP-31** (the DSPX-observability follow-up, card 95 §6).

## 1. What landed

Every decision in `<master>.plan.json` now carries **`source`** — WHO
signed it, in the roadmap's three states:

- ``"user pin"`` — the user's pin (never overridden, card 51 §3.3),
- ``"rule"`` — a named rule with its reason + evidence,
- ``"engine default"`` — no rule claimed it; the engine's own default
  runs (today: `drizzle_engine=legacy` when drizzle is not requested).

It is provenance, not a second truth table: value/reason/evidence stay
the decision; `source` says who signed it (the S31 family: the audit
never lies about authority).

Every dropped frame carries **`dropper`** with the same grammar
(`rule:quality_threshold` or `user pin` when the threshold itself is
pinned), and the gate record carries `dropper_source` — "ai loại" is now
answerable from the sidecar alone.

First real run (20-frame Helix LP): 15 decisions `rule`, 1 `engine
default`, the dropped frame stamped `rule:quality_threshold`; master
**0.000000 ADU / 0 px** (the provenance is metadata only).  Suite: the
3-state pins (pinned/user-pin, rule, engine-default + the audit dict
carrying the field for every decision).

## 2. The false alarm (kept, it cost an hour): pin the DOOR in an A/B

The first parity check said **24.9 M px differ / max 36 ADU** between the
new master and the anchor (`card135.fits`) — with the SAME code (bisect
back to `c059bbb` reproduced the "new" value), the SAME frames (md5
20/20) and the SAME routes (telemetry: warp=rawmodule, sigma-clip
buffered, cuda — identical over 30 runs).  Noise sd differed 19.5 vs
23.1, FWHM 4.26 vs 3.48, n_stars 650 vs 279 — the anchor looked
*different data*.

The header had the answer: the anchor carried **`SERVICES: local_bayes`**
(BAYESD/BAYESF cards) — the master had been **denoised**.  The two runs
came from two **doors**: the anchor from `astrostack process`, which
passes `--local-bayes` by design (F52: the analytic denoise is ON in the
one-command autopilot), and the probe runs from `astrostack-adv stack`
without the flag (default off).  Re-running the anchor door (`process`)
vs `card135.fits`: **maxdiff 0.000000 ADU / 0 px, sd 19.511 both**.

**Lesson (S41):** a parity anchor must pin the **door + its service
flags**, not only the code and the input frames.  "Same code, same
frames, same routes" was true of both sides and still not comparable —
the door's default service set is part of the input.  The diagnostic
that cracked it: **look at the header's `SERVICES`/BAYES cards first**,
then measure noise/FWHM (a denoised master has ~3× lower sky noise and a
broader PSF), before suspecting the engine.

## 3. What remains of AP-31 — (a), named

The pre-run estimate (card 95 §6): wall/RAM/disk **before Start** with a
confidence learned from the local run history (seed 10 %, rescale per
completed run, ~10 runs within 10 % → 100 %, keep the last 200, never
sent anywhere).  It needs the estimator + the history file + the door
hook — sized for its own card.
