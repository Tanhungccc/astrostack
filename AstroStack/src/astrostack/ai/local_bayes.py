"""lab_local_bayes.py — locally adaptive wavelet shrinkage with source-footprint mask.

WHY THIS EXISTS (derived, not guessed — plan §14.17/§14.18):

  On a twin pair of real stacks (60 frames each, same field, independent noise) the
  measured power spectra of M45 give, at every spatial scale, signal power >> noise
  power:

      scale 2-3 px   S/N(PSD) = 6494      scale 160-400 px  S/N(PSD) = 5.3

  so the MMSE-optimal *linear shift-invariant* estimator is the identity
  (Wiener gain  0.842-1.000).  That is a theorem about these images, and it is why
  the v8 net under-denoises (noise 0.80-1.00) and why scaling its residual up makes
  noise worse (0.802 -> 3.808 for alpha 1 -> 4): there is no global "strength" knob.

  Denoising is therefore a SPATIAL decision, not a spectral one: leave structure
  alone, shrink only where the local evidence for signal is weak.

ESTIMATOR (provenance):

  * a-trous / starlet transform with the B3-spline kernel [1,4,6,4,1]/16, dilated
    by 2^j — Starck & Murtagh, "Astronomical Image and Data Analysis" (2006) ch. 4.
  * local BayesShrink threshold for each detail scale j:
        T_j(p) = sigma_j^2 / sigma_x,j(p)          (Chang, Yu & Vetterli 2000,
                                                    "Adaptive Wavelet Thresholding
                                                    for Image Denoising and
                                                    Compression", IEEE TIP 9(9))
    with sigma_j the robust noise scale of that detail plane (1.4826*MAD / 0.6745
    == 1.4826*MAD, normal-consistent) and sigma_x,j(p) the local observed std in a
    win x win window.  Consequence that matters: T -> sigma_j in pure noise (full
    soft threshold) and T -> 0 where local power is signal (no shrink).
  * guard |out - in| <= 3 sigma (card 53 / S28 rule: repair defects, never sources).

  * source-footprint mask: matched-filter peaks (Gaussian PSF) above k*sigma_local
    are dilated to radius rad and feathered.  The shrink is NOT applied inside it.
    Measured need for it: without the mask the local Bayes estimator loses 31-46 %
    of the *aperture flux* of bright stars on Eagle/M45 while their cores are
    untouched — the star WINGS are removed because they are indistinguishable from
    noise.  Shrinking a wing is "correct noise removal" and "wrong astronomy".

CANONICAL PARAMETERS (plateau centre from sweep_local_bayes.py, 41/45 configs pass on
all five fields; k_sigma lowered 5 -> 3 on 18-11 after a P8-style paired injection test):
gain=2.0, win=15, radius=8, k_sigma=3.0, j_levels=5, mean_preserve=True.
k_sigma=3.0 keeps 2-2.4x more flux of a 3-6 sigma point source at almost no noise cost
(Eagle 16 ADU peak: 0.364 -> 0.865; noise 0.079 -> 0.088).
Sweeping T-spatially (2/4/8 px) changes blockiness by <0.5 % -> the apparent mottling
is real nebulosity, not an artifact (structure agreement with the twin-average reference
is identical to the input at every scale, 0.9963-1.0000).

Pure NumPy/SciPy, no I/O, no training, deterministic.  CPU reference path first
(doctrine #10); a GPU twin would have to match this bit-for-bit on the golden test.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    binary_dilation, convolve1d, gaussian_filter, maximum_filter,
)

B3 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0


def robust_sigma(x) -> float:
    """Normal-consistent MAD: 1.4826 * median|x - median(x)|."""
    x = np.asarray(x, np.float64)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def luma(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def starlet(img: np.ndarray, j_levels: int = 5, dtype=np.float64):
    """Undecimated a-trous starlet transform. Returns (details[i], coarse).

    ``dtype`` exists so the fast path can run in float32 and match the GPU twin; the
    reference path keeps float64. The two are compared by test (<=5 % on noise), which
    is why a mixed-precision pair is acceptable here at all.
    """
    coarse, details = [np.asarray(img, dtype)], []
    for j in range(j_levels):
        step = 2 ** j
        kernel = np.zeros(B3.size * step - (step - 1))
        kernel[::step] = B3
        c = convolve1d(convolve1d(coarse[-1], kernel, axis=0, mode="reflect"),
                       kernel, axis=1, mode="reflect")
        details.append(coarse[-1] - c)
        coarse.append(c)
    return details, coarse[-1]


def local_bayes_detail(detail: np.ndarray, win: int = 15, gain: float = 1.0):
    """Soft-shrink one detail plane with T(p) = gain * sigma^2 / sigma_x(p)."""
    sig = robust_sigma(detail)
    mean = gaussian_filter(detail, win / 2.0)
    var = gaussian_filter(detail * detail, win / 2.0) - mean * mean
    sigma_x = np.sqrt(np.maximum(var, sig * sig))
    thr = gain * (sig * sig) / np.maximum(sigma_x, 1e-12)
    return np.sign(detail) * np.maximum(np.abs(detail) - thr, 0.0)


_MATCHED_HP_CAL: float | None = None


def matched_noise_sigma(matched: np.ndarray) -> float:
    """Noise scale of the matched-filter plane, measured on its HIGH-PASS part.

    Why not ``robust_sigma(matched)``: on a nebula-rich crop that statistic is inflated
    by real large-scale structure, the detection threshold rises with it, and injection
    tests show the mask then detects *nothing* (M42: a 4-sigma source recovered 0.477
    regardless of mask radius/feather, while M45/Eagle responded).  High-passing at 8 px
    removes the structure; the calibration constant below restores the un-filtered noise
    scale of the matched plane, measured once on synthetic white noise (fixed seed).
    """
    global _MATCHED_HP_CAL
    if _MATCHED_HP_CAL is None:
        rng = np.random.default_rng(0)
        probe = gaussian_filter(rng.normal(0.0, 1.0, (512, 512)), 1.2)
        hp = probe - gaussian_filter(probe, 8.0)
        _MATCHED_HP_CAL = robust_sigma(hp) / robust_sigma(probe)
    hp = matched - gaussian_filter(matched, 8.0)
    return robust_sigma(hp) / max(_MATCHED_HP_CAL, 1e-9)


def disk_structure(radius: int) -> np.ndarray:
    """Square boolean footprint of a disc; shared with the GPU twin.

    The reference used ``binary_dilation(iterations=radius)`` with scipy's default
    croix, i.e. a DIAMOND, while cupyx only implements brute-force dilation and was
    given a DISC -> the two paths protected different pixels and the GPU parity test
    read +10 % noise. One footprint, one truth.
    """
    r = int(max(radius, 1))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (np.hypot(yy, xx) <= r)


def matched_noise_sigma_map(matched: np.ndarray, scale: float = 32.0) -> np.ndarray:
    """Spatially varying noise scale of the matched plane. **MEASURED, REJECTED.**

    The idea (card 61 §16e) was that a bright Milky Way core has higher shot noise, so a
    global sigma over-detects there.  Wiring this map into `source_mask` made things far
    worse -- a LOCAL threshold on LOCAL noise detects the local noise everywhere:

        field   mask coverage (global -> local)   noise ratio (global -> local)
        M42          18.8 % -> 64.2 %                0.072 -> 0.529
        M45          12.6 % -> 45.6 %                0.106 -> 0.562
        Eagle         9.6 % -> 36.3 %                0.086 -> 0.202
        MilkyWay     36.8 % -> 40.5 %                0.192 -> 0.221

    Kept as documentation so nobody re-wires it: the mask needs a CONSERVATIVE (global)
    noise scale; only the *shrink* threshold may want a local one, which is a separate
    experiment that has not been run.
    """
    hp = matched - gaussian_filter(matched, 8.0)
    rms = np.sqrt(np.maximum(gaussian_filter(hp * hp, scale), 1e-12))
    ratio = robust_sigma(hp) / max(float(np.sqrt(np.mean(hp * hp))), 1e-12)
    return rms * ratio


def source_mask(lum: np.ndarray, k_sigma: float = 5.0, radius: float = 8.0,
                psf_sigma: float = 1.2, feather: float | None = None) -> np.ndarray:
    """Feathered footprint mask of matched-filter detections (0..1)."""
    matched = gaussian_filter(lum, psf_sigma)
    sky, sig = float(np.median(matched)), matched_noise_sigma(matched)

    peaks = (matched == maximum_filter(matched, 5)) & (matched > sky + k_sigma * sig)
    mask = np.zeros(lum.shape, bool)
    mask[tuple(np.nonzero(peaks))] = True
    mask = binary_dilation(mask, structure=disk_structure(int(max(radius, 1))))
    # Feather width matters more than it looks: with feather = radius/2 the mask is only
    # ~0.5 at r = radius, so a source's WINGS are half-shrunk even when the core is
    # protected. Measured on the 4-sigma P8 gate: feather radius/2 recovers 0.48-0.72
    # of an injected 4-sigma source; a sharper edge over a wider disc recovers more.
    fw = feather if feather is not None else max(radius / 2.0, 0.6)
    return gaussian_filter(mask.astype(np.float32), max(fw, 0.3))


#: THE canonical operating point (plateau centre + k_sigma=3 from the P8 envelope).
#: Call sites MUST use ``denoise_rgb(crop, **CANONICAL)`` (or the bare defaults, which
#: now equal this dict) — a call that silently dropped ``mean_preserve`` measured
#: faint 1.107 instead of 1.007 on a noisy stack and briefly looked like a method bug.
# Mask = source footprint, not a halo: with the high-pass noise scale (the real fix for
# 4-sigma detection) a 6-px radius at k=4 sigma protects the same faint flux as 10 px at
# 3 sigma while protecting far less area -> worst-case noise 0.332 -> 0.240 on the
# star-dense Milky Way window, P8@4sigma 0.918 -> 0.897 (still inside +-15 %).
CANONICAL = dict(j_levels=5, win=15, gain=2.0, radius=6.0, k_sigma=4.0,
                 guard_sigma=3.0, use_mask=True, mean_preserve=True,
                 mean_preserve_weight=1.0, feather=1.5)


def denoise_rgb(rgb: np.ndarray, *, j_levels: int = 5, win: int = 15,
                gain: float = 2.0, radius: float = 6.0, k_sigma: float = 4.0,
                guard_sigma: float = 3.0, use_mask: bool = True,
                mean_preserve: bool = True,
                mean_preserve_weight: float = 1.0,
                feather: float | None = 1.5) -> np.ndarray:
    """Local BayesShrink on every channel, protected by the source-footprint mask."""
    rgb = np.asarray(rgb, np.float32)
    mask = (source_mask(luma(rgb), k_sigma, radius, feather=feather)
            if (use_mask and radius > 0) else np.zeros(rgb.shape[:2], np.float32))
    out = np.empty_like(rgb)
    for ch in range(rgb.shape[2]):
        x = rgb[..., ch].astype(np.float64)
        details, coarse = starlet(x, j_levels)
        parts = []
        for w in details:
            sh = local_bayes_detail(w, win, gain)
            if mean_preserve:
                # amplitude-adaptive thresholds are sign-symmetric but NOT unbiased
                # on skewed regions (faint nebula): positive excursions inflate the
                # local sigma_x, survive, while negative ones are shrunk.  Measured
                # effect: faint band +10 % on M45.  Adding back the LOCAL MEAN of
                # the removed component restores the band mean (noise is zero-mean,
                # so noise removal is untouched), keeping the estimator unbiased.
                sh = sh + mean_preserve_weight * gaussian_filter(w - sh, win / 2.0)
            parts.append(sh)
        rec = coarse + sum(parts)
        sig = robust_sigma(x)
        rec = np.clip(rec, x - guard_sigma * sig, x + guard_sigma * sig)
        out[..., ch] = mask * x + (1.0 - mask) * rec
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Fast path (doctrine #10: the reference above stays; this one must match it).
# Measured on a 2048^2 RGB crop (12.6 Mpx):
#   reference 20.0 s -> fast 7.0 s on 2048^2 (2.9x); 4K RGB 33.3 s -> 11.8 s (2.8x)
# Two levers, both measured, neither changes the estimator's shape:
#   1. one thread per channel (scipy.ndimage releases the GIL): 14.3 s -> 6.4 s (2.2x);
#   2. Gaussian truncate 4.0 -> 2.5 (radius 30 -> 19 px): another 16 %.
# float32 throughout. Metric parity (not bit pattern) is what the test pins.
# ---------------------------------------------------------------------------
GAUSS_TRUNCATE = 2.5   # radius 2.5 sigma ~= 19 px for win=15; measured parity vs the
# reference's truncate=4.0: noise +1.6 %/-0.5 %/+1.3 %, faint/star < 1e-3, 16 % faster.
# truncate=2.0 was too aggressive (+8 % noise) and a 27 px box was +/-4 % -> neither used.


def _smooth_fast(a, win):
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(a, win / 2.0, truncate=GAUSS_TRUNCATE)


def _shrink_fast(detail, win, gain):
    sig = robust_sigma(detail)
    mean = _smooth_fast(detail, win)
    var = _smooth_fast(detail * detail, win) - mean * mean
    sigma_x = np.sqrt(np.maximum(var, sig * sig))
    thr = gain * (sig * sig) / np.maximum(sigma_x, 1e-12)
    return np.sign(detail) * np.maximum(np.abs(detail) - thr, 0.0)


def _channel_fast(x, j_levels, win, gain, mean_preserve, mp_weight):
    details, coarse = starlet(x, j_levels, dtype=np.float32)
    rec = coarse.copy()
    for w in details:
        sh = _shrink_fast(w, win, gain)
        if mean_preserve:
            sh = sh + mp_weight * _smooth_fast(w - sh, win)
        rec += sh
    sig = robust_sigma(x)
    return np.clip(rec, x - 3.0 * sig, x + 3.0 * sig)


def denoise_rgb_fast(rgb: np.ndarray, *, j_levels: int = 5, win: int = 15,
                     gain: float = 2.0, radius: float = 6.0, k_sigma: float = 4.0,
                     mean_preserve: bool = True,
                     mean_preserve_weight: float = 1.0,
                     threads: int = 3, feather: float | None = 1.5,
                     use_mask: bool = True) -> np.ndarray:
    """Same estimator as :func:`denoise_rgb`, ~2.9x faster.  Gate parity is pinned
    by tests/test_local_bayes_fast_parity.py (noise/faint/star/fwhm within 3 %)."""
    from concurrent.futures import ThreadPoolExecutor

    rgb = np.asarray(rgb, np.float32)
    mask = (source_mask(luma(rgb), k_sigma, radius, feather=feather)
            if (use_mask and radius > 0) else np.zeros(rgb.shape[:2], np.float32))
    # contiguous planes: scipy on a strided channel view diverged from the contiguous
    # result by ~0.5 ADU mean (caught by the GPU parity test), and cupy diverged the
    # same way. One representation for both backends.
    planes = [np.ascontiguousarray(rgb[..., ch]) for ch in range(rgb.shape[2])]
    with ThreadPoolExecutor(max_workers=max(1, min(threads, len(planes)))) as ex:
        recs = list(ex.map(lambda x: _channel_fast(x, j_levels, win, gain,
                                                   mean_preserve, mean_preserve_weight),
                           planes))
    out = np.empty_like(rgb)
    for ch in range(rgb.shape[2]):
        out[..., ch] = mask * rgb[..., ch] + (1.0 - mask) * recs[ch]
    return out


# ---------------------------------------------------------------------------
# Self-calibrating strength (card 61 §16e / directive A.1, 2026-11-18).
#
# Why: on a STAR-POOR field the source mask covers almost nothing, so the shrink is
# applied nearly everywhere and the *measured* noise reduction weakens (MilkyWay
# worst window: 0.307 against a 0.35 gate).  A field-specific constant would be the
# same "magic number" disease the P8 decision rejected, so the strength is closed in
# a loop: run, MEASURE the noise ratio on sky pixels, adjust gain, re-run.  The target
# is expressed in the gate's own units (noise ratio <= 0.35, aim 0.15) and there is no
# field-dependent constant anywhere.
# ---------------------------------------------------------------------------
def measure_noise_ratio(original: np.ndarray, denoised: np.ndarray,
                        *, memo=None) -> float:
    """High-pass noise ratio on sky pixels -- the gate's own `noise` axis, standalone.

    ``memo`` (card 98, :class:`astrostack.stats_memo.StatsMemo`) reuses the
    luma/finite/median/sigma the denoise preconditions already computed on
    the SAME arrays; formulas are unchanged, only recomputation is skipped.
    """
    from scipy.ndimage import gaussian_filter

    if memo is not None:
        li = memo.luma(original)
        lo = memo.luma(denoised)
        finite = memo.finite(li) & memo.finite(lo)
    else:
        li, lo = luma(original), luma(denoised)
        # NaN is a state, not a value (card 50 / S22): a real master with a few hundred
        # uncovered pixels made np.median return NaN and the whole metric collapsed.
        finite = np.isfinite(li) & np.isfinite(lo)
    if finite.sum() < 1000:
        return float("nan")
    if memo is not None:
        sky = memo.median(li, finite)
        sig = memo.robust_sigma(li, finite)
    else:
        sky = float(np.median(li[finite]))
        sig = robust_sigma(li[finite])
    # Card 97: one fill per plane (the old code built li_f twice — the
    # smooth's input and the high-pass's input were separate np.where
    # expressions over the same arrays).  Elementwise, bit-exact.
    li_f = np.where(finite, li, sky)
    lo_f = np.where(finite, lo, sky)
    smooth = gaussian_filter(li_f, 40.0)
    sky_mask = finite & ((smooth - sky) < 1.0 * sig)
    hp_i = li_f - gaussian_filter(li_f, 8.0)
    hp_o = lo_f - gaussian_filter(lo_f, 8.0)
    if sky_mask.sum() < 1000:
        return float("nan")
    return float(robust_sigma(hp_o[sky_mask]) / max(robust_sigma(hp_i[sky_mask]), 1e-9))


def denoise_rgb_auto(rgb: np.ndarray, *, target_noise: float = 0.15,
                     gain_start: float = 2.0, max_gain: float = 4.0,
                     max_passes: int = 3, **kw) -> tuple[np.ndarray, dict]:
    """Run the estimator, measure the noise it actually removed, adjust gain, repeat.

    Returns (result, report) where report records every pass (gain, measured noise) so
    the decision is auditable -- "packaged knob" is the failure mode this avoids.
    """
    gain = float(gain_start)
    best = None
    report = {"target_noise": target_noise, "passes": []}
    for _ in range(max(1, max_passes)):
        out = denoise_rgb_fast(rgb, gain=gain, **kw)
        ratio = measure_noise_ratio(rgb, out)
        report["passes"].append({"gain": gain, "noise_ratio": ratio})
        if not np.isfinite(ratio):
            return out, report
        if best is None or abs(ratio - target_noise) < abs(best[1] - target_noise):
            best = (out, ratio, gain)
        if ratio <= target_noise or gain >= max_gain:
            break
        # soft-threshold shrinkage responds sub-linearly: scale by sqrt(ratio/target)
        gain = min(max_gain, gain * np.sqrt(max(ratio, 1e-6) / max(target_noise, 1e-6)))
    report["chosen_gain"] = best[2]
    report["chosen_noise"] = best[1]
    return best[0], report
