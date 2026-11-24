# Card 138 — AP-19 path 2: matched-filter detection (research card)

Date: 2026-11-23 · Status: **research + implementation** · Roadmap:
**AP-19** (the last quality axis vs Siril: `n_stars` −20 %/−18 % on
Helix; the gate is "n_stars ≥ Siril without losing FWHM").

## 1. What the deficit IS (the measured cause, card 61 §6b)

The warp keeps ~99 % of the peak at real shifts; virtual dither is ≤1 %
on real data; the residual −8…−11 % is **metric amplification**: a ~2 %
peak deficit sits at the detection floor and is amplified ~4× into
missing stars in DENSE fields.  It is not a bug — the lever is a better
detector (path 2).

## 2. The algorithm (why the matched filter)

The optimal linear detector for a source of known PSF `k` is the
normalised cross-correlation with that PSF (the matched filter):

    S(x) = ((I − B) ⋆ k)(x) / (σ_n · ‖k‖₂),    Σk = 1 (flux-conserving)

- `⋆` = correlation, `k` = the PSF kernel scaled to unit SUM (the
  flux-conserving form — a star of flux F reads S ≈ F / (σ_n‖k‖₂)),
- `σ_n` = the robust noise of I−B (1.4826·MAD — the same finite-sample
  statistic the beauty metrics use),
- `‖k‖₂ = sqrt(Σk²)` computed from the ACTUAL filter kernel (the delta
  impulse trick — no analytic approximation).

Unlike the LoG — which matches the SECOND DERIVATIVE of the profile and
therefore responds to curvature, not flux — the matched filter
integrates the whole source flux: it is the SNR-optimal statistic, so
at a FIXED false-positive rate it recovers fainter stars (exactly the
near-threshold population the deficit is made of).

Two structural choices:
1. **For a Gaussian PSF the matched filter IS a Gaussian smoothing with
   the same σ** (the kernel is its own reflection) — so the cost is one
   `gaussian_filter` pass, not an FFT convolution;
2. **the detection is by LOCAL MAXIMA**, not connected components: in
   dense fields components merge and silently lose stars (the same
   amplification mechanism); peaks are the maxima of S above τ within a
   `min_separation` window, then the brightest-first separation rule the
   LoG path already applies.

## 3. Interface (pure, xp-compatible like card 114)

`detect_stars_matched(image, *, sigma_psf, threshold_sigma,
min_separation, max_stars, border, xp)` → the same `StarDetection`
records as `detect_stars_log` (x, y, brightness = the image at the peak,
background, snr = (I−B)/σ_n).  The centroid start is the S-weighted 3×3
centre; the width/flux measurement is NOT done here — callers run the
shared `refine_centroid` (Design B, card 116), so the FWHM definition is
untouched by construction (the gate's "without losing FWHM").

`detect_and_refine_stars(..., method="log"|"matched")` — the default
stays `"log"` until the matrix gate (F48) passes.

## 4. Params and their sources

| param | value | source |
|---|---|---|
| `sigma_psf` | 2.0 (the LoG's sigma, same class) | the existing detector; the Seestar mosaic FWHM ≈ 2 px (card 53) |
| `threshold_sigma` | measured: the τ at the SAME noise-only false-positive rate as the LoG's `threshold=3.0` | the A/B below (the doctrine: no invented number) |
| `min_separation` | `ceil(1.5·sigma_psf)` | the LoG default (5) at σ=2 |
| `border` | 3 | the kernel half-support margin |

## 5. Test plan (the pins)

1. golden: a synthetic DENSE field (σ=2.2 stars + Gaussian noise) → the
   recovery count at the matched FP rate vs the LoG's;
2. noise-only: the detected count ≤ the bound (the FP rate pin);
3. the FWHM gate: `detect_and_refine_stars(method="matched")` returns
   widths from the SAME shared polish/estimator (the values move only
   because the SAMPLE changes, never the definition);
4. the LoG output is unchanged (the existing suite is the oracle);
5. perf: one `gaussian_filter` pass ≈ 0.1-0.3 s on 8.3 Mpx (the analysis
   budget; measured in the A/B).

## 6. Fallback / risk

The default does not change until the F48 matrix re-run passes (the
detector feeds the quality gate and the registration too — a detector
change moves the PLAN, so the matrix is the gate).  The LoG path is
never removed (doctrine #10: the reference stays).


## 7. The measurements (this session) — and the honest verdict

### 7.1 Synthetic calibration (the fixture of the pins)

| detector | noise-only FP | true hits (of 120) | false in field |
|---|---|---|---|
| LoG thr=3.0 | **155** | 111 | **52** |
| matched τ=4.5 | **0** | **112** | 1 |

The LoG's `threshold=3.0` is a false-positive MACHINE on white noise
(32 % of its dense-field detections are garbage).  The matched filter is
clean (1 false) and at least as complete on TRUE stars.  This is a real
finding about the scorer's detector (cards 111-116's detection input).

### 7.2 The real Helix master — the matched filter does NOT close n_stars

The metric's detector is `_candidate_peaks` (beauty metrics, the
`K_DETECT = 10` local maxima + the `MIN_SEPARATION_PX = 30` isolation
rule), NOT `detect_stars_log`.  Measured on the 20-frame master:

| response plane | candidates | fwhm @ pinned positions |
|---|---|---|
| raw (the metric today) | **301** (→ n_stars 279) | 3.000 |
| matched σ=1.2 | 301 | 4.200 |
| matched σ=1.48 (the measured PSF) | 277 | 4.600 |
| matched σ=2.0 | 242 | 5.800 |

Two refutations, both by measurement:
1. the matched response finds **no more candidates** on the real dense
   field — the smoothing MERGES close pairs (the local-maxima detector
   loses exactly the crowded population), so path-2 as imagined does not
   lift the near-threshold stars here;
2. measuring the width on the FILTERED plane inflates fwhm 3.0 → 4.2-5.8
   (the kernel widens the PSF) — the width must always be read from the
   raw plane at the detected positions (S35's pinned-positions rule).

### 7.3 What the deficit is NOT and what to measure next

It is not the warp (card 61 §6b), not the peak deficit at the WARP
level, and not the matched filter's completeness.  The remaining split
is between (a) our DETECTOR's threshold class (K_DETECT=10σ + the 30 px
isolation rule) and (b) the CONTENT of the two masters.  The decisive
experiment (named for the next run):

> run OUR `measure_master` on SIRIL's helix_lp master.  If our count on
> their master is ≈ 350, the gap is the master's content; if it is
> ≈ 279, the gap is our detection definition (and then the K_DETECT /
> isolation question is a METRIC change = the user's call, F52's
> spirit).

The `detect_stars_matched` implementation stays (tested, xp-compatible):
it is the SNR-optimal detector for the SCORER's star lists and it fixes
the LoG's false-positive problem; it is simply not the n_stars lever
the roadmap imagined.


## 8. The decisive experiment (run 2026-11-23, both sides fresh — S29)

`measure_master` (OUR definition) on BOTH masters of one fresh bench run:

| master | OUR n_stars | OUR candidates | our fwhm |
|---|---|---|---|
| ours | **279** | 293 | 3.473 |
| Siril's | **191** | 269 | 3.685 |

and the matrix's own row: Siril's detector counts **350** on Siril's
master.

**The split is decided: the gap is the DETECTION DEFINITION, not the
image content.**  Our master is star-RICHER than Siril's by our own
detector (279 vs 191); what differs is what each side COUNTS — ours is
"local maxima above 10σ, isolated ≥ 30 px, passing the moment rules"
(`K_DETECT`, `MIN_SEPARATION_PX`, card 47), Siril's is its own
detection.  Cross-detector counts are therefore not a like-for-like
quality axis.

## 9. The decision this leaves (the user's call — F52's spirit)

1. **Change what our n_stars counts** (the K_DETECT=10σ threshold
   and/or the 30 px isolation rule) so the number lands in Siril's
   class — a METRIC DEFINITION change: it must be named, and the
   historical matrix loses comparability unless BOTH numbers are
   reported;
2. **keep the definition and re-read the matrix**: the n_stars axis
   measures "isolated stars above 10σ", which is a stricter (and more
   reproducible) count than a detector-internal star list — then AP-19
   closes as "content parity proven (§8), definition difference
   documented", and the quality thesis's axes get a footnote;
3. **report both numbers** in the matrix (the strict count + a
   Siril-class count) — the compromise: comparable AND reproducible.

The measurement says our IMAGE is not missing stars.  What was called
"the last quality axis" is a counting-convention gap.
