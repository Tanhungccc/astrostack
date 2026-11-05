# RESEARCH_NOVEL_REJECTION.md — Prior-art audit for two candidate "novel" techniques

Date: 2026-11-05
Method: Web research (WebSearch + WebFetch) across radio astronomy RFI flagging, optical coaddition
(LSST/HSC/DES/DrizzlePac), satellite-streak mitigation 2023–2026, streaming/mergeable statistics,
and lazy/targeted reprocessing in other imaging domains. ~15 primary sources fetched or verified via
search summaries.

Golden rule context: our pipeline only allows GEOMETRIC or TEMPORAL cleaning (never flux-thresholded),
to protect faint real stars. Both candidate techniques were designed to respect that rule.

Verdicts at a glance:

| Technique | Verdict |
|---|---|
| A — Split-half sentinel + exception-driven pixel repair | **Partially novel** (every ingredient exists; the specific single-pass sentinel + cost-proportional raw re-read combination appears un-done) |
| B — Provenance monoid / mergeable robust stacking | **Mostly known; central "bit-exact" claim is refuted by known lower bounds** (mergeable moments = textbook; exact mergeable median/MAD = impossible; sketch-based application to coaddition = unpublished but approximate) |

---

## Technique A — "Split-half sentinel + exception-driven pixel repair"

Claimed: one stacking pass keeps TWO accumulators over dither-interleaved frame groups; the map
|m1−m2| cancels all reproducible sky signal and retains only non-repeating artifacts (satellites,
cosmic rays, planes) at exactly final-stack visibility; used as a TRIGGER, geometry confirmed
(Hough), then ONLY flagged pixels are re-opened from the original FITS frames (random access) and
re-combined robustly. Cost ∝ anomaly pixel count, not 2× stacking.

### Closest prior art found

1. **Split-half / jackknife difference maps are a standard systematics diagnostic in CMB and
   sub-mm/radio astronomy.** Data halves are mapped independently and differenced: true sky cancels,
   non-repeating signal (noise, systematics, glitches) remains. This is the *exact* statistical
   principle of the sentinel map.
   - Chiang et al. 2010, ApJ 711, 1123 (half-mission / detector-set difference maps for
     self-consistency): https://iopscience.iop.org/article/10.1088/0004-637X/711/2/1123
   - QUaD first-season spectra, Ade et al. 2008 (map-based jackknife tests):
     https://dash.harvard.edu/bitstreams/7312037d-cb9e-6bd4-e053-0100007fdf3b/download
   - HerMES/SPIRE map-making with jackknife maps, Levenson et al. 2010, MNRAS 409, 83:
     https://academic.oup.com/mnras/article/409/1/83/1994571
   - Planck jackknife difference maps to bound residual systematics, Phys. Rev. D 103, 042002:
     https://link.aps.org/doi/10.1103/PhysRevD.103.042002
   - NOTE: in CMB work these are *diagnostics* (power spectra, consistency checks), never a
     per-pixel repair trigger on an optical coadd.

2. **Half-stack differencing already exists in OPTICAL astronomy — at catalog level.**
   - Firestone et al. 2024, ApJ (narrowband Lyα selection): images split into two sets, two
     "half-stacks" built, objects with significantly different half-stack fluxes removed as spurious.
     Verified by fetch: operates on measured source fluxes, NOT pixels; no re-read of raw frames.
     https://iopscience.iop.org/article/10.3847/1538-4357/ad71c9
   - Hibon et al. 2010, A&A (similar half-stack usage): https://www.aanda.org/articles/aa/full_html/2010/07/aa12109-09/aa12109-09.html

3. **Reference-coadd difference imaging for coadd artifact rejection is standard in big-survey
   pipelines** (difference against a static-sky model rather than a self-split):
   - HSC PDR3: clipped-mean reference coadd built first, PSF-matched warps differenced against it to
     find transient/outlier artifacts: https://hsc-release.mtk.nao.ac.jp/doc/index.php/processing__pdr3
     (also Aihara et al. 2019, PASJ 71, 114: https://academic.oup.com/pasj/article/71/6/114/5602617)
   - LSST DMTN-080 "Coaddition Artifact Rejection and CompareWarp" — per-pixel sigma-clipped mean
     stacking plus difference-imaging artifact rejection:
     https://dmtn-080.lsst.io/DMTN-080.pdf
   - DES artifact masking incl. a two-pass flag expansion, Desai et al.:
     https://arxiv.org/html/1601.07182v2

4. **Per-frame inter-frame differential maps to isolate trails, then per-pixel masking — the closest
   single recent paper.** STARLINC (arXiv 2608.29145, verified by fetch): for each raw frame, an
   SSIM-based differential map against temporally adjacent exposures suppresses static sky and
   highlights trails; a U-Net converts it into a binary trail mask applied back to the original FITS
   so only contaminated pixels are rejected (~99.95% of pixels kept vs ~79.6% for whole-frame
   rejection). Difference is frame-vs-frames, not half-stack-vs-half-stack; detection is DL, not
   Hough; there is no re-combination of flagged pixels from raw data (they are masked, not repaired).
   https://arxiv.org/html/2608.29145v1

5. **Trail geometry confirmation via Hough/Radon is mature prior art:**
   - Automated detection of satellite trails in ground-based images (A&A 2024, Hough vs U-Net):
     https://www.aanda.org/articles/aa/full_html/2024/12/aa51663-24/aa51663-24.html and
     https://arxiv.org/html/2407.19461v1
   - StreakMind (A&A 2026): https://www.aanda.org/articles/aa/full_html/2026/04/aa58754-25/aa58754-25.html
   - Artificial Satellite Trails Detection Using U-Net + Line Segment Detector (PASP 2025):
     https://iopscience.iop.org/article/10.1088/1538-3873/ae051f
   - SatStreaks dataset + U-Net segmentation: https://github.com/jijup/SatStreaks

6. **Survey-scale mitigation policy: detect → mask in mask plane → exclude from coadd.**
   - Rubin Observatory FAQ (streak pixels flagged and excluded from deep coadds):
     https://rubinobservatory.org/for-scientists/frequently-asked-questions/leo-sats
   - Tyson et al. 2020, AJ 160, 226: https://arxiv.org/html/2006.12417
   - Hasan et al. 2022 (residual light after masking — the problem masking-only approaches leave):
     https://www.sciencedirect.com/science/article/pii/S2213133722000245

7. **Amateur-tool state of the art:** sigma-clip rejection during stacking (DeepSkyStacker,
   PixInsight ImageIntegration) removes trails when N is large; dedicated removal is post-stack
   inpainting (Siril "TrailCleaner" script — perpendicular strip median / Laplace–harmonic
   inpainting: https://www.svenesis.org/astronomy/siril-trailcleaner_en.html) or per-sub AI cleanup
   before stacking (SetiAstro Cosmic Clarity satellite tool — mentioned on Cloudy Nights:
   https://www.cloudynights.com/forums/topic/969653-how-do-i-eliminate-satellite-streaks).
   UNVERIFIED beyond these pages (forum-level sources).

8. **"Go back to raw data for flagged regions" pattern exists in other imaging domains:**
   - AstroDrizzle (HST): drizzle each input → median image → blot median back to each input →
     driz_cr flags CRs by comparing inputs against blotted median + derivative → final drizzle with
     masks. This IS a raw-data re-consultation after anomaly detection — but the final combination
     pass re-processes ALL pixels of ALL inputs (full second pass), not only flagged ones.
     https://drizzlepac.readthedocs.io/en/deployment/drizcr.html
   - CT metal artifact reduction (Kalender et al. 1987 lineage): detect metal in a first
     reconstruction, interpolate the corrupted sinogram, re-reconstruct — image-domain detection
     then raw-domain reprocessing. Region-level, and CT re-reconstruction is global, not
     per-pixel-cost.
     https://aapm.onlinelibrary.wiley.com/doi/10.1002/acm2.13255
     https://inserm.hal.science/inserm-00770481/document
   - ESA GPOD-style on-demand reprocessing of flagged data exists (granule-level, not pixel-level).
     https://acp.copernicus.org/articles/10/12091/2010/acp-10-12091-2010.pdf

9. **Radio RFI flagging (AOFlagger) does NOT use split-half statistics** — it uses local
   time–frequency self-consistency (SumThreshold on background-subtracted visibilities +
   scale-invariant-rank morphological expansion), i.e. a different axis of redundancy (within one
   raster) than subset differencing. Relevant as adjacent art:
   https://aoflagger.readthedocs.io/en/latest/introduction.html
   https://www.aanda.org/articles/aa/full_html/2023/02/aa45022-22/aa45022-22.html

### What remains genuinely un-done (as far as this search found)

- Keeping TWO dither-interleaved accumulators inside ONE out-of-core stacking pass, where the
  half-stack difference is used as an in-stack *sentinel* rather than a post-hoc diagnostic. All
  found half-split differencing is either post-hoc diagnostics (CMB) or catalog-level cuts
  (Firestone/Hibon); all found optical coadd artifact rejection is reference-coadd based (HSC
  CompareWarp, DES, Rubin), which needs the reference built from the same data first and does not
  cancel sky the way a self-split does.
- The cost model: re-opening ONLY flagged pixels from original FITS frames via random access and
  robustly re-combining them (repair, not mask), with total I/O ∝ anomaly pixel count. AstroDrizzle
  and DES perform full second passes; STARLINC masks without re-combination; no pipeline found with
  anomaly-count-proportional re-read.
- Trigger→confirm (statistical sentinel → geometric Hough verification) as a two-stage filter to
  protect the faint-star golden rule (the sentinel is data-driven, but no *rejection* happens until
  geometry confirms; nothing is flux-thresholded *away* — flagged pixels are repaired from raw data).

### Critical analysis (our own reasoning, not prior art — sanity-check before relying on it)

- Sensitivity: |m1−m2| of two independent half-means has std 2σ/√n (stack of n frames has σ/√n), so
  the sentinel is ~2× noisier than the final stack. "Artifacts at exactly the final-stack visibility
  threshold" is optimistic: the faintest artifacts visible in the final stack may be invisible in the
  sentinel. Mitigation: sentinel as low-FA (false-alarm-controlled) trigger + Hough confirmation, or
  widen to 3+ interleaved groups at higher memory cost.
- Blind spot by design: artifacts that repeat identically in both halves (persistent hot columns,
  repeating satellite planes on the same pixel) cancel in |m1−m2| and are NOT caught — consistent
  with the temporal-cleaning scope, but must be stated in docs.
- Dither-interleaved grouping is load-bearing: grouping by anything correlated with time (first N vs
  last N) leaks sky-level drift into the sentinel. Dithers must be time-randomized.
- Cosmic rays hit one frame, so they appear in exactly one half → sentinel catches them; but plain
  per-pixel sigma-clipping also catches CRs cheaply. The sentinel's unique value is correlated,
  multi-pixel artifacts (streaks) and cases where fewer frames remain per pixel.

### Verdict: PARTIALLY NOVEL

The statistical principle (split-half difference) is textbook in CMB/radio and exists at catalog
level in optical; difference-imaging-based artifact masking and per-pixel trail masks exist
(STARLINC, HSC, Rubin); raw-data re-consultation exists (AstroDrizzle, CT MAR) but always at
full-pass or region cost. The specific combination — single-pass dual accumulators, sentinel as
trigger, Hough confirmation, and anomaly-count-proportional random-access repair from raw FITS —
appears un-published and un-implemented. Publishable as an engineering contribution if framed as
"cost-proportional targeted repair", NOT as "first split-half difference idea".

---

## Technique B — "Provenance monoid / mergeable robust stacking"

Claimed: associative sufficient statistics (Σw, Σwx, Σw·residual², n, plus quantile sketches for
median/MAD) so hierarchical batch combination reproduces global sigma-clipped stacking BIT-EXACTLY;
proves hierarchy is a free choice.

### Closest prior art found

1. **Mergeable moment statistics are textbook.**
   - Welford 1962 online variance; Chan, Golub & LeVeque 1983 "Algorithms for computing the sample
     variance" give the standard parallel-combination (merge) formula for (n, mean, M2) — the exact
     algebra of Σw/Σwx/Σw·residual² merging:
     https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm
     (primary: Chan, Golub, LeVeque, Am. Stat. 37(3), 1983). KNOWN for four decades.

2. **Mergeable quantile sketches are all APPROXIMATE, and their exactness limits are theorems:**
   - Greenwald–Khanna ε-approximate quantile summary (rank-error guarantees):
     https://aakinshin.net/posts/greenwald-khanna-quantile-estimator — and critically, the GK summary
     is **not mergeable in its original form**; mergeable variants cost extra (Yi & Zhang / Agarwal,
     Ke, Li, Xu, "A Mergeable Summaries", TODS):
     https://users.cs.utah.edu/~jeffp/papers/merge-summ-TODS.pdf
   - Apache DataSketches KLL: mergeable, guaranteed RANK error (±ε on rank), explicitly not exact:
     https://datasketches.apache.org/docs/KLL/KLLSketch.html
     https://datasketches.apache.org/docs/QuantilesAll/QuantilesOverview.html
   - t-digest (Dunning & Ertl): mergeable with preserved relative-accuracy constraint:
     https://arxiv.org/html/1902.04023v1
   - DDSketch: fully mergeable, relative-error guarantees (VLDB 2019):
     https://www.vldb.org/pvldb/vol12/p2195-masson.pdf
   - **Lower bound:** Munro & Paterson, "Selection and Sorting with Limited Storage" (FOCS 1978):
     exact median in p passes needs Θ(N^(1/p)) memory — a single pass needs Ω(√N); approximate
     quantiles need Ω(1/ε) space (Guha & McGregor 2007).
     https://cs.au.dk/~gerth/madalgo/old-madalgo.au.dk/img/SumSchoo2007_Lecture%20slides/Bibliography/p10-Munroe_FOCS_78.pdf
     http://www.cs.umd.edu/~samir/498/munro-paterson.pdf
   - Consequence: **exact mergeable median/MAD without storing (essentially) all per-pixel samples
     is information-theoretically impossible.** For 16-bit integer pixels a per-pixel 65,536-bin
     histogram IS exact and mergeable, but its size is ~the data itself. So "bit-exact hierarchical
     median/MAD via quantile sketches" is refuted, not merely un-achieved.

3. **A second, independent break in the bit-exact chain: per-pixel sigma-clipping is not a function
   of mergeable moments.** Sigma-clip must decide, per sample, whether that sample violates the
   clip threshold computed from ALL samples. Moments (Σw, Σwx, Σw·r², n) cannot identify *which*
   samples violate; clipping inside each batch then merging (the only hierarchical option) is NOT
   equal to global clipping. Hierarchy is a "free choice" only for statistics whose decisions depend
   solely on merged sufficient statistics (plain weighted mean; mean-clip against thresholds fixed
   a priori), not for data-dependent per-sample rejection (sigma clip, MAD clip, median).
   (Our analysis; consistent with the streaming-limits literature above.)

4. **A third break: floating-point non-associativity.** Even the exactly-mergeable moments are
   bit-exact across merge orders only with exact accumulation (fixed-point/Kulisch superaccumulators
   or compensated summation with defined order); float32/float64 adds are order-dependent at ULP
   level. Bit-exact hierarchical stacking additionally requires deterministic accumulation
   representation. UNVERIFIED specifics (well-known FP property; not searched for a citation).

5. **The "provenance monoid" framing exists in database theory:** provenance semirings
   (Green, Karvounarakis, Tannen, PODS 2007) and monoid comprehension calculus (Fegaras & Maier),
   where aggregation is modeled by associative monoids for parallel query processing. The NAME and
   the algebraic framing are borrowed, not new:
   - https://www.cognica.io/papers/typed-carrier-algebra.pdf (cites Green et al. PODS'07)
   - http://tydeworkshop.org/2018-abstracts/paper2.pdf (Fegaras & Maier monoid comprehensions)
   - Mergeable summaries as first-class DB concept: https://dl.acm.org/doi/fullHtml/10.1145/3533737.3535095

6. **No application of per-pixel quantile sketches to image coaddition was found** in LSST/HSC/DES/
   DrizzlePac or elsewhere. Per-key streaming quantile estimation exists in DB venues (per-key KLL,
   "Near-Optimal Per-Key Streaming Quantile Estimation", SIGMOD:
   https://yangtonghome.github.io/uploads/KLL_Polymer_SIGMOD27.pdf) — per-KEY, not per-PIXEL, and no
   astronomy use found. The application slot is empty, but what would fill it is approximate.

### What remains genuinely un-done

- A streaming/hierarchical FITS coaddition design where per-pixel (or per-tile) sketches + moments
  produce robust (median/MAD/clip) stacks with controlled, measurable error vs the exact global
  result — as an APPROXIMATE method with error bars. Nothing found does this; it would be new as
  engineering, but it cannot carry a "bit-exact" claim.
- The honest synthesis inside our own architecture: Technique B's mergeable moments make an
  excellent approximate TRIGGER layer (per-pixel, per-tile anomaly statistics merged hierarchically),
  and Technique A's targeted raw re-read supplies the exact repair — together giving
  hierarchy-freedom for detection and exactness only where raw data is re-opened.

### Verdict: MOSTLY KNOWN / central claim refuted

- Mergeable moments for parallel variance/mean: **known** (Welford; Chan–Golub–LeVeque 1983).
- Mergeable quantile sketches with guarantees: **known**, and always approximate (KLL, t-digest,
  DDSketch; GK not even mergeable natively).
- Exact mergeable median/MAD: **known-impossible** (Munro–Paterson lower bound). The "bit-exactly
  reproduces global sigma-clipped stacking" claim fails for three independent reasons: sketch
  approximation, per-sample clip decisions not recoverable from moments, and FP non-associativity.
- Applying per-pixel sketches to FITS coaddition: **apparently un-done** (partially novel as an
  approximate streaming design), but the publishable/defensible form drops "bit-exact" and states
  rank-error guarantees instead.

---

## Search coverage and caveats

- Verified by direct fetch: STARLINC (2608.29145), Firestone et al. 2024 (half-stack method text),
  and the search-result summaries for AOFlagger, DataSketches, Munro–Paterson, Rubin FAQ, AstroDrizzle.
- UNVERIFIED (from search-result summaries only, not opened): HSC PDR3 processing details, DMTN-080
  content, Tyson et al. 2020 mitigation details, Siril TrailCleaner capabilities, Cosmic Clarity
  satellite tool behavior, CT MAR individual papers, t-digest worst-case paper.
- Negative claims ("no prior art found for X") are bounded by ~15 searches across English-language
  web/ADS-indexed venues; they mean "not surfaced by this audit", not "provably absent". Amateur
  forums and non-indexed tools are the weakest coverage area.
- CMB jackknife, Hough streak detection, mask-plane exclusion, and mergeable sketches were each
  independently confirmed by multiple sources; those are solid.

## Bottom line for the project

- Technique A: keep it, framed as **cost-proportional targeted repair with a split-half sentinel
  trigger** — cite CMB jackknife + STARLINC + AstroDrizzle + HSC CompareWarp as adjacent art, and
  fix the "exactly at final-stack visibility" language (sentinel is 2× noisier) and document the
  repeat-in-both-halves blind spot.
- Technique B: do **not** claim bit-exact hierarchy. Keep the associative-moments part (it is
  correct and standard — cite CGL83), either (a) drop quantile sketches, or (b) reframe as
  approximate with stated rank-error guarantees, or (c) fold B's merged statistics into A as the
  trigger layer, with exactness restored only by the raw re-read. "Provenance monoid" should not be
  used as a claimed-new term (PODS'07 semirings, monoid comprehensions).
