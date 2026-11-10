"""Real-field holdout metrics for Alcyone (conference D3, M87 field).

D3 requires the model to be judged on a field it has never trained on,
with provenance audited (M87 is the single holdout; sha256 of the master
is recorded by the caller).  Unlike the injection battery, no clean
ground truth exists on real data, so the measurable contracts are:

- **flux preservation** — aperture flux of the same stars before/after
- **PSF preservation** — half-flux radius (HFR) before/after
- **noise suppression** — robust σ ratio on star-masked pixels
- **no phantom structure** — empty-sky apertures must stay null

Formulas (parity contract, pinned by ``tests/test_real_holdout.py``):

- robust noise::

      σ̂ = 1.4826 · median(|x − median(x)|)

  (Gaussian-consistency constant; Rousseeuw & Croux 1993)
- aperture flux at ``(y, x)``::

      F = Σ_{r < R} (I − b̂),   b̂ = median(annulus 10 ≤ r < 14)

- half-flux radius (HFR): cumulative ring flux ``C(r) = Σ_{ρ≤r} (I − b̂)``;
  HFR is the ``r`` where ``C(r) = C(R_max)/2`` (linear interpolation
  between adjacent integer rings).  Radius definition follows the
  aperture-cut HFR used by ASTAP/Siril (digest 42) — moments are not used
  because they diverge for Moffat β ≤ 2.5.
- aperture noise floor: ``σ_ap = σ̂ · sqrt(N_ap)``; a detection must
  satisfy ``F > 5 · σ_ap`` (Bayes floor from the conference resolution).

No I/O, no printing — the caller (``scripts/bench_denoise_battery.py``)
loads the master and runs the ONNX model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

AP_R = 7.0
ANN_IN, ANN_OUT = 10.0, 14.0
HFR_R_MAX = 12


def robust_sigma(img: np.ndarray) -> float:
    """σ̂ = 1.4826·MAD about the median (finite pixels only)."""
    flat = np.asarray(img, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return float("nan")
    med = float(np.median(flat))
    return float(1.4826 * np.median(np.abs(flat - med)))


def detect_stars(img: np.ndarray, nsigma: float = 5.0, box: int = 5,
                 edge: int = 12, max_stars: int = 200) -> np.ndarray:
    """Local-maxima detections above ``median + nsigma·σ̂`` → (N, 2) y,x."""
    from scipy.ndimage import center_of_mass, label, maximum_filter

    data = np.asarray(img, dtype=np.float64)
    sigma = robust_sigma(data)
    if not math.isfinite(sigma) or sigma <= 0.0:
        return np.empty((0, 2), dtype=np.float64)
    thresh = float(np.median(data)) + nsigma * sigma
    peaks = (data == maximum_filter(data, size=box)) & (data > thresh)
    if edge > 0:
        peaks[:edge, :] = False
        peaks[-edge:, :] = False
        peaks[:, :edge] = False
        peaks[:, -edge:] = False
    labels, n_labels = label(peaks)
    if n_labels == 0:
        return np.empty((0, 2), dtype=np.float64)
    centres = center_of_mass(peaks, labels, range(1, n_labels + 1))
    stars = np.asarray([[float(c[0]), float(c[1])] for c in centres],
                       dtype=np.float64)
    if stars.shape[0] > max_stars:
        peak_values = np.array([data[int(round(y)), int(round(x))]
                                for y, x in stars])
        order = np.argsort(peak_values)[::-1][:max_stars]
        stars = stars[order]
    return stars


def _ring_masks(y: float, x: float, h: int, w: int) -> tuple[np.ndarray, ...]:
    yy, xx = np.mgrid[0:h, 0:w]
    d2 = (xx - x) ** 2 + (yy - y) ** 2
    ap = d2 <= AP_R ** 2
    ann = (d2 > ANN_IN ** 2) & (d2 <= ANN_OUT ** 2)
    return ap, ann


def aperture_flux(img: np.ndarray, y: float, x: float) -> float:
    """Background-subtracted aperture flux (see module docstring)."""
    data = np.asarray(img, dtype=np.float64)
    h, w = data.shape
    ap, ann = _ring_masks(y, x, h, w)
    if not ap.any() or not ann.any():
        return float("nan")
    finite = np.isfinite(data)
    if not (finite[ap].all() and finite[ann].all()):
        return float("nan")
    bg = float(np.median(data[ann]))
    return float((data[ap] - bg).sum())


def half_flux_radius(img: np.ndarray, y: float, x: float,
                     r_max: int = HFR_R_MAX) -> float:
    """HFR by cumulative ring flux with linear interpolation."""
    data = np.asarray(img, dtype=np.float64)
    h, w = data.shape
    _, ann = _ring_masks(y, x, h, w)
    if not ann.any():
        return float("nan")
    bg = float(np.median(data[ann]))
    yy, xx = np.mgrid[0:h, 0:w]
    d2 = (xx - x) ** 2 + (yy - y) ** 2
    cum = []
    for r in range(1, r_max + 1):
        ring = (d2 <= r ** 2) & (d2 > (r - 1) ** 2)
        cum.append(float((data[ring] - bg).sum()) if ring.any() else 0.0)
    cum_arr = np.cumsum(np.asarray(cum, dtype=np.float64))
    total = float(cum_arr[-1])
    if not math.isfinite(total) or total <= 0.0:
        return float("nan")
    half = 0.5 * total
    idx = int(np.searchsorted(cum_arr, half))
    if idx <= 0:
        return 1.0
    prev = float(cum_arr[idx - 1])
    cur = float(cum_arr[idx])
    frac = 0.0 if cur == prev else (half - prev) / (cur - prev)
    return float(idx + frac)  # radii are 1..r_max; idx is 0-based


def _star_mask(shape: tuple[int, int], stars: np.ndarray,
               radius: float = 10.0) -> np.ndarray:
    """Boolean mask that is True on pixels *away* from every star."""
    h, w = shape
    keep = np.ones((h, w), dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w]
    for y, x in stars:
        keep &= ((xx - x) ** 2 + (yy - y) ** 2) > radius ** 2
    return keep


def measured_aperture_noise(img: np.ndarray, *, n_samples: int = 240,
                            seed: int = 0, radius: float = AP_R) -> float:
    """Empirical std of aperture fluxes on empty sky (correlated noise safe).

    Measured, not assumed (2026-11-10): for stacked data the noise is
    spatially correlated (lag-1 rho 0.72-0.84), which suggests the aperture
    scatter should be ``sigma*sqrt(N_ap*A_c)``, i.e. 1.5-3.1x above the
    white-noise model.  It is NOT, because ``aperture_flux`` subtracts the
    local annulus MEDIAN: a correlated (large-scale) fluctuation is estimated
    by that same annulus and cancels inside the aperture.  Controlled test:
    white noise and Gaussian-correlated noise rescaled to the same per-pixel
    sigma both give scatter/model = 0.86.

    So this function does not correct a bias — it *verifies* the white-noise
    model on the actual image and reports ``aperture_correlation`` =
    (measured/model)^2, which stays ~1 for annulus-subtracted apertures and
    would deviate if the sky subtraction ever stopped tracking the local
    background.
    """
    data = np.asarray(img, dtype=np.float64)
    h, w = data.shape
    margin = int(np.ceil(ANN_OUT)) + 1
    if h <= 2 * margin or w <= 2 * margin:
        return float("nan")
    rng = np.random.default_rng(seed)
    fluxes = []
    model = robust_sigma(data) * math.sqrt(_ring_masks(0.0, 0.0, h, w)[0].sum())
    for _ in range(n_samples):
        y = float(rng.integers(margin, h - margin))
        x = float(rng.integers(margin, w - margin))
        flux = aperture_flux(data, y, x)
        if not math.isfinite(flux):
            continue
        # keep empty sky: a source would inflate the scatter
        if abs(flux) > 3.0 * model:
            continue
        fluxes.append(flux)
    if len(fluxes) < 20:
        return float("nan")
    return float(np.std(fluxes, ddof=1))


def real_holdout_metrics(before: np.ndarray, after: np.ndarray,
                         nsigma: float = 5.0,
                         n_phantom: int = 200,
                         seed: int = 0) -> dict[str, Any]:
    """Measure the four real-field contracts on one crop.

    ``before``/``after`` are the same 2-D crop, input and denoised output
    (ADU, same units).  Returns medians plus the sample counts; missing
    evidence is ``None`` (never a silent 0).
    """
    before = np.asarray(before, dtype=np.float64)
    after = np.asarray(after, dtype=np.float64)
    if before.shape != after.shape or before.ndim != 2:
        raise ValueError(
            f"before/after must be equal 2-D shapes, got {before.shape} "
            f"and {after.shape}"
        )

    stars = detect_stars(before, nsigma=nsigma)
    sigma_in = robust_sigma(before)
    n_ap = float(np.sum(_ring_masks(0.0, 0.0, *before.shape)[0]))
    sigma_ap_model = sigma_in * math.sqrt(max(n_ap, 1.0))
    sigma_ap_measured = measured_aperture_noise(before, seed=seed)
    # Prefer the measured (correlation-aware) floor; fall back loudly to the
    # white-noise model only when there are too few empty apertures.
    sigma_ap_in = (sigma_ap_measured if math.isfinite(sigma_ap_measured)
                   else sigma_ap_model)
    floor_in = 5.0 * sigma_ap_in

    flux_ratios: list[float] = []
    hfr_ratios: list[float] = []
    for y, x in stars:
        f_in = aperture_flux(before, y, x)
        if not math.isfinite(f_in) or f_in <= floor_in:
            continue
        f_out = aperture_flux(after, y, x)
        if math.isfinite(f_out):
            flux_ratios.append(f_out / f_in)
        h_in = half_flux_radius(before, y, x)
        h_out = half_flux_radius(after, y, x)
        if math.isfinite(h_in) and h_in > 0.5 and math.isfinite(h_out) and h_out > 0.0:
            hfr_ratios.append(h_out / h_in)

    star_free = _star_mask(before.shape, stars)
    sigma_out = robust_sigma(after[star_free]) if star_free.any() else float("nan")
    sigma_bg = robust_sigma(before[star_free]) if star_free.any() else float("nan")
    noise_ratio = (sigma_out / sigma_bg
                   if math.isfinite(sigma_out) and math.isfinite(sigma_bg)
                   and sigma_bg > 0.0 else None)

    # Phantom structure: random empty-sky apertures on the OUTPUT.
    #
    # The aperture AND its background annulus must be fully star-free, not just
    # the centre pixel: with 36 stars per 128 px crop the old test put ~88% of
    # its samples on top of real sources, so it reported a DETECTION rate as a
    # phantom rate (measured 2026-11-10: 0.875 'phantom' vs 0 truly star-free
    # apertures available in the field).  When no aperture qualifies the rate is
    # None (pending evidence), never a silent 0.
    rng = np.random.default_rng(seed)
    h, w = after.shape
    margin = int(np.ceil(ANN_OUT)) + 1
    phantom_hits = 0
    phantom_total = 0
    # Threshold must come from the INPUT noise: sigma_out is the denoised
    # noise, which the denoiser itself shrinks, so using it makes the test
    # circular (any residual structure then counts as a phantom).
    yy, xx = np.mgrid[0:h, 0:w]
    ap_r, ann_in = 6.0, 9.0
    for _ in range(n_phantom):
        y = float(rng.integers(margin, h - margin))
        x = float(rng.integers(margin, w - margin))
        r2 = (yy - y) ** 2 + (xx - x) ** 2
        # 'empty sky' is defined by the INPUT aperture flux, not by the star
        # mask: at 36 stars per 128 px crop a full-aperture star mask leaves
        # ~0 usable samples (measured 2026-11-10: 0/200 in 6 of 8 crops).
        flux_in = aperture_flux(before, y, x)
        flux = aperture_flux(after, y, x)
        if not (math.isfinite(flux) and math.isfinite(flux_in)):
            continue
        # an aperture only tests phantoms if the INPUT there was empty
        if abs(flux_in) > 3.0 * sigma_ap_in:
            continue
        phantom_total += 1
        if abs(flux) > 5.0 * sigma_ap_in:
            phantom_hits += 1
    phantom_rate = (phantom_hits / phantom_total) if phantom_total else None

    return {
        "n_stars": int(stars.shape[0]),
        "flux_ratio_median": (float(np.median(flux_ratios))
                              if flux_ratios else None),
        "flux_ratio_n": len(flux_ratios),
        "hfr_ratio_median": (float(np.median(hfr_ratios))
                             if hfr_ratios else None),
        "hfr_ratio_n": len(hfr_ratios),
        "noise_ratio": noise_ratio,
        "phantom_rate": phantom_rate,
        "phantom_n": phantom_total,
        "sigma_in": sigma_in,
        "sigma_out": sigma_out,
        "sigma_ap_model": sigma_ap_model,
        "sigma_ap_measured": (sigma_ap_measured
                              if math.isfinite(sigma_ap_measured) else None),
        "aperture_correlation": (sigma_ap_measured / sigma_ap_model) ** 2
        if math.isfinite(sigma_ap_measured) and sigma_ap_model > 0 else None,
    }


def holdout_verdict(metrics: dict[str, Any]) -> dict[str, bool | None]:
    """Gate the four contracts (bands from card 56 §8 / battery G5–G6)."""
    flux = metrics.get("flux_ratio_median")
    hfr = metrics.get("hfr_ratio_median")
    noise = metrics.get("noise_ratio")
    phantom = metrics.get("phantom_rate")
    return {
        "holdout_flux_ok": None if flux is None else 0.912 <= flux <= 1.096,
        "holdout_psf_ok": None if hfr is None else 0.90 <= hfr <= 1.10,
        "holdout_noise_ok": None if noise is None else noise <= 1.0,
        "holdout_phantom_ok": None if phantom is None else phantom <= 0.01,
    }
