# Card 54 — AP-18: our sky was 2 % off in red, and Siril has been fixing it all along

Date: 2026-11-16 · Status: **cure wired + measured; default ON with two named costs**
Runtime: `py -3.13`, CUDA available (tiled route) · Roadmap: closes most of **AP-18**,
opens **AP-18b** and **AP-27**, hands AP-21 a measured price tag · Canon: F48
(pixel-affecting default), F51/Đ4 (one frame read once)

---

## 1. Why this was worth chasing

`delta_e_sky` was the axis where we lost worst and by the widest margin — 2,7–7,6×
worse than Siril on every field (card 50 §10, re-confirmed after AP-23: "untouched,
so it has an independent cause").  AP-5 (auto-PCC) was gated on it, and AP-7's
drizzle claim sits behind AP-19 which sits behind a clean colour axis.

## 2. First question: is the ruler lying?

Three checks before believing a 3,7× loss.

* **Scale invariance.** `_delta_e_from_rgb` normalises each tile mean by
  `max(rgb)`, so a master at 1200 ADU and one at 0,018 are compared the same way —
  verified directly: the same 0,8 %/0,7 % channel offsets give ΔE = 1,1169 at
  1200 ADU and 1,1169 at 1,8e-2 ADU.  Siril's [0,1] scaling (the F-rule about raw
  ADU comparisons) therefore does **not** invalidate this metric.
* **The gamma step.** The metric applies the sRGB inverse-OETF to *linear* data.
  That inflates absolute numbers (ours 1,2406 shipped vs 0,5524 in linear Lab) but
  **not the ranking** — both sides go through the same ruler.  Reported here so
  nobody mistakes "ΔE 1,24" for a perceptual Just-Noticeable-Difference claim.
* **NaN borders.** A tile with partial coverage is a median over fewer pixels and
  would wobble.  Measured: 0 tiles above 0,1 % NaN in either master (max 0,000 %).
  Refuted — the scatter is not a sampling artifact.

Conclusion: the loss was real, so the cause had to be in the data path.

## 3. The cause, measured one knob at a time

Per-channel sky medians (darkest-40 % pixels, scale-free ratios):

| stage | R/G | B/G |
|---|---|---|
| **raw frames**, per-Bayer-class (mean of 6, sd 0,0008/0,0021) | **0,97922** | 0,98986 |
| our stack, defaults (`median`+`addscale`) | 0,99200 | 1,01132 |
| our stack, `normalize=none` | 0,99156 | 1,01195 |
| our stack, `combine=mean` | 0,99189 | 1,01097 |
| **our stack, `equalize_cfa=True`** | **1,00148** | **1,00450** |
| Siril | 1,00251 | 1,00992 |

The sensor's sky is **2,1 % short in red** before any processing (light-pollution
spectrum + QQE + IR-cut, not a bug).  Our `addscale` closes about half of that
(0,979 → 0,992); Siril closes it almost fully, because its workflow runs
`calibrate -equalize_cfa` — per-Bayer-class gains `reference_level / class_median`
— and **we have that exact step implemented (`fits_stack._equalize_cfa_gains`,
R50/card 47) but nothing ever turned it on**: `stack_fits` defaults it to False,
`recommend_config` never emitted the key, and `pilot/plan.py` even had
`"equalize_cfa": False` **hardcoded** in the drizzle-v2 request while the CLI
exposes the flag.  So the autopilot was both missing a correction and pretending
the correction never existed when it judged drizzle eligibility.

## 4. Gate: measured on the card-50 harness (20 frames/field, both sides at defaults)

| field | ΔE Siril | ΔE ours before | **ΔE ours after** | fwhm_px | n_stars | snr/√s |
|---|---|---|---|---|---|---|
| helix_lp | 0,335 | 1,243 (3,7× worse) | **0,0795 → wins 4,2×** | 3,4734 → 3,4720 (=) | 279 → 279 | 1,503 → 1,518 (+1,0 %) |
| m45 | 0,655 | 1,739 (2,7× worse) | **0,2551 → wins 2,6×** | 3,552 → 3,558 (=) | 827 → 835 (+1 %) | 2,024 → 2,061 (+1,8 %) |
| helix_825 | 0,108 | 0,827 | **0,2121 (still 2× behind)** | 3,452 → 3,449 (=) | 225 → 225 | 1,598 → 1,646 (+3 %) |

Through the **autopilot door itself** (not a CLI flag) on 20 real frames:
helix_lp ΔE **0,0864** with `EQCFA=True` in the header, m45 **0,2550** — the win
lands through the plan, which is what "no manual knobs" is for.

No sharpness or detection cost: ΔE improved by 4–22×, everything else moved within
±3 %.  Doctrine #8's ">5 % = reject" applies to performance refactors; the speed
side of this trade is measured in §6 and handed to AP-21 rather than hidden.

## 5. Policy, including the hazard this created on the way

`recommend_config` now emits `equalize_cfa`, and the plan routes it into
`stack_fits` (added to `DECISION_FIELDS` + `EXECUTED_LABELS`, so it is audited *and*
declared applied):

* **OFF when a flat is present.** A master flat already carries the channel-
  dependent response and is the physically measured version of the same
  correction; doing both double-corrects.
* **OFF when `cfa_split` is on** — found while writing the rule, and the reason
  this card was worth doing carefully: in `cfa_split` mode each Bayer class *is a
  different filter* (that is the entire point of the mode), so forcing the classes
  to one level would erase the signal it exists to separate.  Pinned by
  `test_cfa_equalisation_never_runs_in_cfa_split_mode`.
* Mono/no-pattern data is safe by construction (`pattern is None → no gains`).

**Cost, named rather than smuggled**: `--equalize-cfa` is refused by the **fused**
engine (`cli.py:1223`) and is one of the **drizzle-v2** eligibility clauses
(`cli.py:1717`) because the v2 path never applies CFA gains (grep: no
`_apply_cfa_gains` anywhere under `stacking/`).  Both are genuine
"not-implemented-yet" guards, not conservatism.  The hardcoded `False` in the plan's
v2 request is replaced by the real value, so the clause now evaluates the decision
that will actually run — the same self-lock shape card 51 §1 caught for
`registration`.  Removing the conflict itself is **AP-27**.

## 6. Speed: +92,5 ms/frame, and why that is an I/O cost, not an algorithm cost

3 repeats each, same 20 frames, same machine, medians (first run of each batch is
warm-up: 24,2 s then 14,07/14,10):

> **Corrected 2026-11-17 by card 55.**  The figure below was measured with CUDA on 20
> frames.  Re-measured CPU, with interleaved repeats and per-run isolated output dirs,
> the same comparison gives **21,41 → 21,34 s (−0,3 %)**: the extra 33 MB/frame is
> served from the OS page cache and costs no wall time.  Both numbers are honest for
> their conditions; only the architectural one generalises, so quote card 55 for cost.

```
CUDA, 20 frames, blocked repeats :  median 14,10 s -> 15,95 s   (+92,5 ms/frame, +13,1 %)
CPU,  4 frames, interleaved x3    :  median 21,41 s -> 21,34 s   (-0,3 %)   [card 55]
reads/frame (deterministic)       :  12 -> 13 = +1 whole-frame read (33,2 MB float32)
```

The reason is visible in the code and it is a **Đ4 violation**:
`_estimate_frame_cfa_gains` computes its four class medians from
`_read_tile(path, 0, shape[0])` — the **whole frame**, materialised as float32
(~33 MB at 4K) — once per frame (cached under `cfa_gain_lock`), *in addition to*
the tile stream that then reads the frame again.  The gains themselves cost
microseconds; the redundant full read costs the 92 ms.  Fix belongs to AP-21: fold
the four class medians into the stream we already read (partial per-band
statistics, gains resolved before the first combine), which is exactly the "one
frame is read once" law this data path is supposed to obey.  It also matters for
Đ1: a whole-frame materialisation inside an out-of-core pipeline bypasses the RAM
budget.

## 7. What is left of AP-18 (→ AP-18b)

helix_825 still loses 2× (0,2121 vs 0,108) — but not for a colour *mistake*.  After
equalisation the **mean** ratios are as neutral as Siril's (R/G 0,99955 vs 0,99890,
ours marginally better); the residual is **tile-to-tile scatter concentrated at the
frame edges**:

| | B/G sd centre | B/G sd edge | worst tile |
|---|---|---|---|
| ours | 0,00176 | **0,00246** | corner (0,7), dev 0,0102 = 3,6× sd |
| Siril | 0,00116 | 0,00098 | (5,1), dev 0,0029 |

That signature is chromatic vignetting / dust-mote shadowing — wavelength-dependent,
spatially varying, and *not removable by any per-frame scalar gain*.  Two real cures,
both bigger than this card: a flat field (physical, the honest one) or a per-channel
2-D sky model (we already have the RBF machinery from card 35, but it fits one
luminance plane, not three colour planes).  Recorded as **AP-18b** rather than
tuned away with another global knob.

## 8. Reproduce

```
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_delta_e_decomposition_20261116.py <matrix.json>
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_sky_channel_balance_20261116.py <matrix.json>
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/probe_delta_e_nan_artifact_20261116.py <matrix.json>
PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/bench_vs_siril_20261116.py \
    --frames "bench_siril/in/Light_NGC 7293_10.0s_LP_*.fit" --name eq_helix_lp --engine tiled \
    --extra=--equalize-cfa          # note the '=' — a bare --extra swallows option-looking args
```

Full suite after the change: **1747 passed, 0 failed, 23 skipped** (GPU held).
