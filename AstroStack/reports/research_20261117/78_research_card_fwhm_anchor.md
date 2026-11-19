# Card 78 — the fwhm_regression anchor is the STACK's output, not the
serviced master (cross-lane interaction with the local_bayes service)

Date: 2026-11-19 · Status: **landed** · Lane: pilot self-check (card 67/69
contract), interaction with the card-61 estimator service.

## 1. What happened

Every `process` run began refusing: `fwhm_regression (master 4.23 px >
session 2.94 px x 1.3: stacking must not widen stars)` — while the
2026-11-18 acceptance of the SAME code and frames had passed.  The
investigation: engine bit-identical across eras (worktree A/B, 0 px),
masters bit-identical between old and new code (0 px) — yet different
from the acceptance master (median 7.4 ADU everywhere, identical channel
means: `normalize=addscale` forces the means to match, which is why the
differences hide in plain sight).

The header diff named it: `SERVICES: None -> 'local_bayes'`,
`BAYESF: None -> 0.9577`, `BAYESY: local_bayes rad6.0 fw1.5 k4.0 gain2.0`
— the peer's card-61 analytic estimator had landed in the master-level
service chain (user relay: "Estimator giai tich Card 61 da wire thuc
chien vao Autopilot").  Its gain-2.0 output measures fwhm 4.23 px where
the engine master measures 3.46 px (and 620 vs 299 detected stars — the
gain makes faint stars measurable).

## 2. The bug and the fix

The check's own words are "stacking must not widen stars" — but it
measured the POST-SERVICE master.  A PSF-modifying master service is
legitimate; the check must anchor the STACK's own output.  `pilot.run`
now captures the fwhm evidence BEFORE `apply_services` and anchors the
regression check on it (the state checks still see the final artifact).
A genuine engine regression still fires — both cases pinned by
`test_fwhm_anchor_is_the_engine_output_not_the_serviced_master`, which
steers the two measurement calls (call 1 = pre-service anchor, call 2 =
post-service) to prove WHICH call anchors.

## 3. Lessons

1. **Cross-lane service interactions change check semantics.**  When a
   peer lands a master-level service, every check whose anchor is "the
   master" silently changes meaning.  The header stamps (SERVICES/
   BAYESF) are what made this findable in minutes — decided-and-stamped
   (S31) paying off again.
2. **"Same code, same frames, different result" = a state/service
   input, not code.**  The worktree A/B (0 px) is what turned a code
   hunt into a header hunt.
3. `normalize=addscale` matches channel means BY DESIGN — a mean-level
   sanity check cannot see service-level pixel changes; compare pixels.
