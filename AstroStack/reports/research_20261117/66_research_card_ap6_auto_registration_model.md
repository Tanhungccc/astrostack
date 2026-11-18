# Card 66 — AP-6: the registration model auto-switches on unreliable translation

Date: 2026-11-18 · Status: **implemented (§4, tiled route)** · Roadmap: **AP-6**

## 1. Problem

Card 48 measured the session-scale zero-lag collapse: translation estimates
that are `(0,0)` while the true dither is tens of px, caught by the
star-support gate as `reg_state="unreliable"`.  The tiled route's answer was
to CULL those frames (and raise below 2 survivors) — a session that
collapses wholesale loses every frame and dies with an error the user
cannot act on.  The roadmap acceptance: *"Helix 825 stride 25: tự đổi
model, giữ ≥95% sao, không raise đột ngột"*.

## 2. The switch (fits_stack._estimate_registrations)

Before the support cull, if the gate marked more than
`AUTO_STAR_SWITCH_FRACTION = 0.05` of the moving frames unreliable, the
whole pre-pass re-estimates with the **star model** — same shape as the
existing `similarity → translation` quality fallback in the same function,
so no new machinery.  The star route has its own guards (the two-key
phase/star-support plausibility gate, `registration/pipeline.py`), and the
session keeps every frame the star ladder can place.

* **Threshold source** = the AP-6 acceptance criterion itself: >5 % lost
  frames spends the ≥95 % retention budget, and a culled frame deletes its
  own stars from the stack (frame retention is the operational proxy for
  star retention — recorded in the constant's comment).
* **No sudden raise**: the `< 2 survivors` StackError can no longer fire
  for a translation-collapsed session; the switch happens first.

## 3. The stamp (S31 honesty rule)

`REGMODEL=AUTO->STAR` (ASCII; the roadmap writes `AUTO→star`) is derived
from the **estimates** — when the caller asked for `translation` and the
estimates are `method == "star"`, the pixels are STAR and the header says
so.  Same precedent as the LATTICE/PHASE+SUPPORT derivation of `REGMETH`
(2026-11-11 Eagle audit).  A healthy session still stamps plain
`TRANSLATION`.

## 4. Tests (tests/test_ap6_auto_registration_model.py, 2)

* 100 % unreliable translation → the session **switches** (REGMODEL=
  AUTO->STAR), NFRAMES=NSTACK=6 of 6 (nothing culled), no raise, the
  notice is printed.  The star engine is stubbed at its documented
  boundary (`register_images` -> 3×3 correction) — what is pinned is the
  DECISION; the star ladder has its own suite.
* healthy gate control → REGMODEL=TRANSLATION, no switch.

Full suite 1885 passed / 17 skipped / 0 failed.

## 5. Not in scope (recorded)

* The real Helix 825 stride-25 field acceptance (self-switch + star
  retention measured on the real session) — the policy is pinned
  deterministically here; the field run is a follow-up measurement.
* Fused/drizzle pre-pass routes use the support gate with `on_unreliable=
  "raise"` and are GPU-deferred (N-49a family) — the switch is tiled-only
  for now.
