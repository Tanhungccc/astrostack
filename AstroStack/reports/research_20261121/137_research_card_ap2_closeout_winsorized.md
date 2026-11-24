# Card 137 — AP-2 CLOSE-OUT: the winsorized-sigma A/B (equal
# conditions, both sides fresh) — the default sigma-clip is signed

Date: 2026-11-23 · Status: **AP-2 closed** · Lane: Chặng 1 (the user's
roadmap step 2: "chạy buổi đo đối chuẩn ngang điều kiện với
combine='winsorized-sigma' trên Helix LP để ký biên bản chất lượng cuối
cùng").

## 1. The protocol (S29/S38 discipline)

Same 20-frame Helix LP session, same everything except the combine;
BOTH sides run fresh in the same session (no cached competitor figure,
no stale master); the metrics are the card-50 set measured on the two
masters (same sampling — both are our (3,H,W) masters).

## 2. The record

| metric | default (sigma-clip) | winsorized-sigma | w/d |
|---|---|---|---|
| engine wall (s) | **20.65** | **222.71** | **10.8x** |
| fwhm_px | 3.484 | 3.470 | 0.996 |
| n_stars | 278 | 272 | 0.978 |
| peak/sky | 13.132 | 13.129 | 1.000 |
| delta_e_sky | **0.0848** | 0.0979 | 1.154 (worse) |
| bg_gradient_pct | 0.0655 | 0.0665 | 1.016 (worse) |
| hot_residue | 0 | 0 | — |

## 3. The verdict (signed)

**The default `sigma-clip` is the correct default.**  Winsorized-sigma
costs **10.8x the engine wall** (20.7 -> 222.7 s — worse than the
earlier "+120 s" estimate) and delivers NO quality gain: fwhm −0.4 %
(noise class), n_stars −2.2 % (worse), peak/sky identical, delta_e_sky
+15 % WORSE, bg_gradient +1.6 % worse.  On every axis it is parity or
worse at a 10x wall cost.

The earlier decision ("do not switch the default combine to
winsorized-sigma") is now backed by the quality record as well as the
wall one.  The variant stays available as an option (it is a legitimate
robust combiner for outlier-heavy sessions) — it is simply not the
default, and this record is the reason.

## 4. AP-2 (the image-quality thesis) is closed

Signed at equal conditions (card 72) and now closed with the last
open A/B.  Everything in the thesis is either won, priced or locked:
the remaining product gap was TIME (the Chronos lane: 129.87 -> ~41.7 s
for 20 frames, cards 127-135) and the stage tooling (card 136) now
attributes any defect to its step.
