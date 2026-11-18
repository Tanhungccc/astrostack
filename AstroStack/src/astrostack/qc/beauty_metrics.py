"""Beauty metrics — the eight numbers of card 50, computed on a linear master.

Research card: ``reports/research_20261106/50_research_card_beauty_metrics_harness.md``
(formulas, fairness protocol, test plan). This module is the **pure core**: no
I/O, no subprocess, no display stretch — it turns a linear master into numbers.
The head-to-head orchestration (running Siril and AstroStack on the same frames)
lives in ``scripts/bench_vs_siril_20261116.py``.

Why these eight and not a score
-------------------------------
"Better than Siril" is a product claim, so it must be falsifiable per axis:
sharpness (1), shape (2), stellar content (3), noise per real sky-second (4),
colour cast (5), unresolved hot residue (6), flatness (7) and provenance counts
(8). A single blended score is deliberately **not** produced here: the weighting
is an open user decision (card 50 §7), and blending before that decision is the
self-deception the coding doctrine exists to prevent.

Anti-self-deception, inherited from card 47 (measured there, not stylistic)
--------------------------------------------------------------------------
* stars must be **isolated** (>= ``MIN_SEPARATION_PX`` to any other detection) and
  >= ``EDGE_MARGIN_PX`` from the border, otherwise PSF moments measure neighbours
  or clipped wings;
* cores must be **non-saturating** (7x7 core < 0.98 of the ceiling), since a
  clipped star reads as broad-and-flat rather than bright;
* amplitude S/N >= ``MIN_SNR`` on every available channel;
* widths use a **fixed** window (``FIXED_WINDOW``): a sigma-scaled window was
  measured in card 47 to bias cross-channel comparison;
* sky is subtracted from one common annulus per star;
* all summaries are medians with ``SE(median) = 1.2533*MAD/sqrt(n)`` — never a
  naked mean;
* **NaN is a state, not a value** (lesson S22): every reduction runs on finite
  samples, and ``nan_fraction`` is reported instead of poisoning the statistic.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

MIN_SEPARATION_PX = 30.0     # card 47 isolation rule (measured neighbour bleed)
EDGE_MARGIN_PX = 24.0        # card 47: PSF wings + annulus must fit inside frame
CORE_HALF = 3                # 7x7 core for the saturation test (card 47)
SAT_FRACTION = 0.98          # a core at 98 % of ceiling is clipped (card 47)
MIN_SNR = 8.0                # card 47 amplitude/noise floor for a usable star
K_DETECT = 10.0              # star = local max above sky + 10*MAD (star_integrity)
FIXED_WINDOW = 9             # cross-channel-comparable moment window (card 47)
ANNULUS = (12, 20)           # sky annulus radii, px — outside a 3-4 px PSF
SE_MEDIAN_FACTOR = 1.2533    # SE(median)/sigma for a normal sample
FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))   # 2.3548
UNRESOLVED_SIGMA_PX = 0.5    # moments tighter than this = single-pixel spike
# A PSF at this sampling (FWHM ~2-4 px) puts ~0.05-0.15 of its 9x9 window flux in
# the central pixel; one photosite holds most of its own flux.  0.5 sits far from
# both populations and is noise-robust, unlike a raw moment floor (measured on
# card-50 synthetic vectors: stars read 0.08, injected spikes 0.94, because a
# sub-pixel moment is inflated by positive sky noise in the window).
UNRESOLVED_CONCENTRATION = 0.5
MIN_STARS_FOR_STAT = 8       # below this, statistics are refused as NaN
SKY_TILES = 8                # 8x8 tile grid for colour / gradient fits
LAB_EPSILON = 0.008856       # CIE 1931 cube-root threshold
LAB_KAPPA = 903.3            # CIE 1931 linear branch
XN, YN, ZN = 0.95047, 1.0, 1.08883   # D65 white point

#: Green photosite parities per Bayer pattern (same convention as ``astrostack.cfa``:
#: the pattern names the top-left pixel, row-major, e.g. GRBG → G at (0,1),(1,0)).
GREEN_SITES = {
    "GRBG": ((0, 1), (1, 0)),
    "GBRG": ((0, 0), (1, 1)),
    "RGGB": ((0, 1), (1, 0)),
    "BGGR": ((0, 0), (1, 1)),
}


@dataclass(frozen=True)
class BeautyMetrics:
    """The card-50 matrix for one master. NaN = not computable (see ``notes``)."""

    fwhm_px: float = float("nan")
    fwhm_se: float = float("nan")
    elongation: float = float("nan")
    n_stars: int = 0
    snr_per_sqrt_s: float = float("nan")
    #: MAD-based SE of the median star S/N, same construction as ``fwhm_se``
    #: (deterministic, no bootstrap RNG — golden vectors stay exact; card 61
    #: §3 closes the "±5,7 % with no standard error" gap).  Same exposure
    #: contract as ``snr_per_sqrt_s``: NaN without ``exposure_s``.
    snr_se: float = float("nan")
    delta_e_sky: float = float("nan")
    hot_residue: int = 0
    bg_gradient: float = float("nan")     # ADU, tile-centre half peak-to-peak
    bg_gradient_pct: float = float("nan")  # same tilt as % of sky — the comparable form
    sky_level: float = float("nan")
    nan_fraction: float = 0.0
    frames_kept: int = -1
    frames_dropped: int = -1
    knobs_touched: int = 0
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        """JSON-safe view: NaN/Inf become ``null`` (strict JSON has no NaN)."""
        out: dict = {}
        for key, value in self.__dict__.items():
            if isinstance(value, float) and not math.isfinite(value):
                out[key] = None
            elif isinstance(value, tuple):
                out[key] = list(value)
            else:
                out[key] = value
        return out


@dataclass
class _Sky:
    """Robust sky description of a plane (finite samples only — S22)."""

    median: float
    sigma: float
    nan_fraction: float


def robust_sky(plane: np.ndarray) -> _Sky:
    """Median and 1.4826·MAD sigma over the **finite** samples of ``plane``."""
    values = np.asarray(plane, dtype=np.float64).ravel()
    finite = values[np.isfinite(values)]
    nan_fraction = 1.0 - finite.size / max(1, values.size)
    if finite.size == 0:
        return _Sky(float("nan"), float("nan"), 1.0)
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    return _Sky(median, 1.4826 * mad, float(nan_fraction))


def green_luminance(mosaic: np.ndarray, pattern: str = "GRBG") -> np.ndarray:
    """Mean of the two green photosites of a Bayer mosaic — **no interpolation**.

    The two green sites are the same colour, so averaging them is exact and is
    not demosaicing.  It halves the sampling in both axes though, which makes
    pixel-scale metrics (FWHM, elongation, margins) incomparable with a
    full-resolution RGB plane — measured the hard way on the first 2026-11-16
    head-to-head run.  Use it for a *within-CFA* diagnostic only; the harness
    compares masters after an identical debayer (card 50 §2.3).
    """
    if pattern.upper() not in GREEN_SITES:
        raise ValueError(f"unknown Bayer pattern {pattern!r}")
    (r0, c0), (r1, c1) = GREEN_SITES[pattern.upper()]
    a = mosaic[r0::2, c0::2]
    b = mosaic[r1::2, c1::2]
    height = min(a.shape[0], b.shape[0])
    width = min(a.shape[1], b.shape[1])
    return 0.5 * (a[:height, :width] + b[:height, :width]).astype(np.float32)


def as_planes(data: np.ndarray, *, pattern: str = "GRBG",
              ) -> tuple[np.ndarray, np.ndarray | None, tuple[str, ...]]:
    """Return ``(measurement plane, rgb | None, notes)`` for any master layout.

    Accepts ``(H,W)`` CFA mosaics, ``(H,W,3)`` and ``(3,H,W)`` RGB. RGB is used
    directly (green channel); a mosaic needs ``green_luminance``.
    """
    arr = np.asarray(data, dtype=np.float32)
    notes: list[str] = []
    if arr.ndim == 2:
        return green_luminance(arr, pattern), None, (
            f"plane=green_mean(pattern={pattern.upper()})",)
    if arr.ndim != 3:
        raise ValueError(f"unsupported master shape {arr.shape}")
    if arr.shape[0] == 3 and arr.shape[-1] != 3:      # channels-first (CLI stack)
        rgb = np.moveaxis(arr, 0, -1)
    elif arr.shape[-1] == 3:                          # channels-last (GUI/engine)
        rgb = arr
    else:
        raise ValueError(f"ambiguous 3-D master shape {arr.shape}")
    notes.append("plane=green_channel(rgb)")
    return rgb[..., 1].astype(np.float32, copy=False), rgb, tuple(notes)


def _candidate_peaks(plane: np.ndarray, sky: _Sky) -> np.ndarray:
    """Local maxima above sky + K_DETECT·sigma, edge-margin and NaN excluded."""
    from cv2 import dilate

    work = np.where(np.isfinite(plane), plane, -np.inf)
    size = FIXED_WINDOW if FIXED_WINDOW % 2 else FIXED_WINDOW + 1
    local_max = work >= dilate(np.nan_to_num(work, neginf=-np.inf),
                              np.ones((size, size), np.uint8))
    peaks = local_max & (work > sky.median + K_DETECT * max(sky.sigma, 1e-6))
    ys, xs = np.nonzero(peaks)
    margin = EDGE_MARGIN_PX
    keep = ((ys >= margin) & (ys < plane.shape[0] - margin)
            & (xs >= margin) & (xs < plane.shape[1] - margin))
    return np.stack([ys[keep], xs[keep]], axis=1).astype(np.int32)


def _isolation_mask(points: np.ndarray, min_sep: float) -> np.ndarray:
    """True for detections with no neighbour closer than ``min_sep`` (card 47)."""
    mask = np.ones(points.shape[0], dtype=bool)
    if points.shape[0] < 2:
        return mask
    from scipy.spatial import cKDTree

    pairs = cKDTree(points.astype(np.float64)).query_pairs(
        r=min_sep, output_type="ndarray")
    if pairs.size:
        mask[np.unique(pairs.ravel())] = False
    return mask


def _annulus_sky(plane: np.ndarray, y: int, x: int) -> float:
    yy, xx = np.mgrid[-ANNULUS[1]:ANNULUS[1] + 1, -ANNULUS[1]:ANNULUS[1] + 1]
    r = np.hypot(yy, xx)
    ring = (r >= ANNULUS[0]) & (r <= ANNULUS[1])
    patch = plane[y - ANNULUS[1]:y + ANNULUS[1] + 1,
                  x - ANNULUS[1]:x + ANNULUS[1] + 1]
    samples = patch[ring & np.isfinite(patch)]
    return float(np.median(samples)) if samples.size else float("nan")


def _moments(plane: np.ndarray, y: int, x: int, sky: float
             ) -> tuple[float, float, float, float]:
    """(sigma_eff, axis_ratio, peak−sky, concentration) from a fixed-window moment.

    ``C = Σ w·[dy dx][dy dx]ᵀ / Σ w`` on the sky-subtracted window (negative
    residuals clamped to zero, the standard moment-stabilisation choice); the
    eigenvalues λ1 ≥ λ2 give ``sigma_eff = sqrt((λ1+λ2)/2)`` and
    ``elongation = sqrt(λ1/λ2)``.  FWHM = 2.3548·sigma_eff.

    Window response (measured on synthetic Gaussians, pinned by the card-50
    golden vectors): an injected FWHM of 3.2 px reads 3.19, of 4.5 px reads 4.22
    -- the fixed 9x9 window truncates wide profiles, so the estimator is
    calibrated for FWHM <~ 4 px and must not be quoted as an absolute PSF width
    beyond that.  Monotonicity and relative comparison are what the harness uses.
    """
    h = FIXED_WINDOW // 2
    patch = plane[y - h:y + h + 1, x - h:x + h + 1].astype(np.float64)
    weight = np.clip(patch - sky, 0.0, None)
    total = float(weight.sum())
    if total <= 0.0:
        return (float("nan"),) * 4
    dy, dx = np.mgrid[-h:h + 1, -h:h + 1]
    my = float((weight * dy).sum() / total)
    mx = float((weight * dx).sum() / total)
    mu_yy = float((weight * (dy - my) ** 2).sum() / total)
    mu_xx = float((weight * (dx - mx) ** 2).sum() / total)
    mu_xy = float((weight * (dy - my) * (dx - mx)).sum() / total)
    trace = mu_yy + mu_xx
    det = mu_yy * mu_xx - mu_xy ** 2
    disc = max(0.0, trace * trace / 4.0 - det)
    lam1 = trace / 2.0 + math.sqrt(disc)
    lam2 = max(trace / 2.0 - math.sqrt(disc), 1e-9)
    return (math.sqrt(max((lam1 + lam2) / 2.0, 1e-12)),
            math.sqrt(lam1 / lam2), float(np.nanmax(patch) - sky),
            float(weight.max() / total))


def _saturated(rgb: np.ndarray | None, y: int, x: int, ceiling: float) -> bool:
    if rgb is None or ceiling <= 0:
        return False
    h = CORE_HALF
    core = rgb[y - h:y + h + 1, x - h:x + h + 1]
    return bool(np.nanmax(core) >= SAT_FRACTION * ceiling)


def star_positions_of(data: np.ndarray, *, pattern: str = "GRBG") -> np.ndarray:
    """The star sample ``measure_master`` would use, so a caller can PIN it.

    Lesson S35: FWHM and star flux are medians over an auto-selected sample, so a
    denoiser that merely changes which peaks are detected moves the median without
    touching a single PSF (measured: 3.228 -> 3.571 by auto-selection versus
    3.228 -> 3.147 at pinned positions).  Any A/B comparison must therefore pass the
    REFERENCE image's positions to ``measure_master(star_positions=...)``.
    """
    plane, _rgb, _notes = as_planes(data, pattern=pattern)
    sky = robust_sky(plane)
    if not np.isfinite(sky.sigma) or sky.sigma <= 0:
        return np.empty((0, 2), dtype=int)
    return _candidate_peaks(plane, sky)


def measure_master(data: np.ndarray, *, pattern: str = "GRBG",
                   exposure_s: float | None = None,
                   ceiling: float | None = None,
                   frames_kept: int = -1, frames_dropped: int = -1,
                   knobs_touched: int = 0,
                   star_positions: np.ndarray | None = None) -> BeautyMetrics:
    """Compute the card-50 matrix for one linear master.

    ``exposure_s`` is the **accepted** integration time in seconds: SNR is
    normalised by ``sqrt(exposure)`` so a pipeline that drops frames cannot win a
    noise comparison for free (card 50 §2.6). ``ceiling`` (ADU) enables the
    saturation rejection; without it the test is skipped and noted.

    ``star_positions`` pins the PSF/flux sample (lesson S35).  Pass the REFERENCE
    image's ``star_positions_of(...)`` when comparing two images; leaving it None
    keeps the historical auto-selection and is only valid for one-sided reporting.
    """
    plane, rgb, notes = as_planes(data, pattern=pattern)
    sky = robust_sky(plane)
    notes = list(notes)
    if ceiling is None:
        notes.append("saturation_test=skipped(no ceiling)")
    if not np.isfinite(sky.sigma) or sky.sigma <= 0:
        return BeautyMetrics(nan_fraction=sky.nan_fraction, n_stars=0,
                            notes=tuple(notes + ["degenerate_sky"]))

    if star_positions is None:
        points = _candidate_peaks(plane, sky)
        notes.append("stars=auto")
    else:
        points = np.asarray(star_positions, dtype=int).reshape(-1, 2)
        notes.append(f"stars=pinned({len(points)})")
    isolated = _isolation_mask(points, MIN_SEPARATION_PX)
    rows, unresolved = [], 0
    for index, (y, x) in enumerate(points):
        local_sky = _annulus_sky(plane, int(y), int(x))
        if not np.isfinite(local_sky):
            continue
        sigma_eff, ratio, peak, concentration = _moments(plane, int(y), int(x), local_sky)
        if not np.isfinite(sigma_eff):
            continue
        if ceiling is not None and _saturated(rgb, int(y), int(x), float(ceiling)):
            continue
        if peak < MIN_SNR * max(sky.sigma, 1e-6):
            continue
        if concentration >= UNRESOLVED_CONCENTRATION or sigma_eff < UNRESOLVED_SIGMA_PX:
            # A static single-photosite spike: hot/warm residue that survived
            # cosmetic repair. Counted for **every** candidate, not only the
            # isolated ones -- defects cluster on the detector and the 30 px
            # isolation rule exists to protect PSF moments, not defect counts.
            unresolved += 1
            continue        # a defect is not a star: keep it out of the PSF stats
        if isolated[index]:
            rows.append((FWHM_PER_SIGMA * sigma_eff, ratio, peak))

    metrics_note = list(notes)
    if len(rows) < MIN_STARS_FOR_STAT:
        metrics_note.append(f"insufficient_stars({len(rows)}<{MIN_STARS_FOR_STAT})")
        fwhm = fwhm_se = elong = snr = snr_se = float("nan")
    else:
        values = np.asarray(rows, dtype=np.float64)
        fwhm = float(np.median(values[:, 0]))
        elong = float(np.median(values[:, 1]))
        mad = float(np.median(np.abs(values[:, 0] - fwhm)))
        fwhm_se = float(SE_MEDIAN_FACTOR * mad / math.sqrt(values.shape[0]))
        snr_median = float(np.median(values[:, 2]) / max(sky.sigma, 1e-6))
        snr = (snr_median / math.sqrt(exposure_s) if exposure_s and exposure_s > 0
               else float("nan"))
        mad_snr = float(np.median(np.abs(values[:, 2] - np.median(values[:, 2]))))
        snr_se = (float(SE_MEDIAN_FACTOR * mad_snr / math.sqrt(values.shape[0])
                        / max(sky.sigma, 1e-6) / math.sqrt(exposure_s))
                  if exposure_s and exposure_s > 0 else float("nan"))
        if exposure_s is None:
            metrics_note.append("snr=per-frame(no exposure_s)")
        if fwhm >= 0.45 * FIXED_WINDOW:
            # Measured window response (golden vectors, this card §5): the fixed
            # 9x9 window is accurate to ~1 % up to FWHM 3.2 px but under-reads
            # 4.5 px by 6 % and 6.0 px by 18 %.  Near the ceiling two pipelines
            # can look equal while both are bad, so the harness says so.
            metrics_note.append(
                f"fwhm_near_window_limit({fwhm:.2f} of {FIXED_WINDOW} px window)"
                ": widen FIXED_WINDOW before comparing")

    delta_e, gradient = float("nan"), float("nan")
    if rgb is not None:
        delta_e = _delta_e_sky(rgb)
    else:
        metrics_note.append("delta_e_sky=needs_rgb(colour_condition, card 50 §2.4)")
    gradient = _bg_gradient(plane)
    pct = (100.0 * gradient / sky.median
           if np.isfinite(gradient) and sky.median > 0 else float("nan"))

    return BeautyMetrics(
        fwhm_px=fwhm, fwhm_se=fwhm_se, elongation=elong, n_stars=len(rows),
        snr_per_sqrt_s=snr, snr_se=snr_se, delta_e_sky=delta_e, hot_residue=unresolved,
        bg_gradient=gradient, bg_gradient_pct=pct, sky_level=sky.median,
        nan_fraction=sky.nan_fraction,
        frames_kept=frames_kept, frames_dropped=frames_dropped,
        knobs_touched=knobs_touched, notes=tuple(metrics_note))


def _tile_medians(plane: np.ndarray, tiles: int = SKY_TILES) -> np.ndarray:
    """Median of each ``tiles x tiles`` block, NaN-safe."""
    height, width = plane.shape
    ys = np.linspace(0, height, tiles + 1).astype(int)
    xs = np.linspace(0, width, tiles + 1).astype(int)
    out = np.full((tiles, tiles), np.nan)
    for i in range(tiles):
        for j in range(tiles):
            block = plane[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            finite = block[np.isfinite(block)]
            if finite.size:
                out[i, j] = float(np.median(finite))
    return out


def _bg_gradient(plane: np.ndarray, tiles: int = SKY_TILES) -> float:
    """Half peak-to-peak (ADU) of the least-squares plane fitted to tile medians.

    The fit spans ``tiles - 1`` tile pitches (the tile **centres**, not the frame
    edge), so a 0.4 ADU/px tilt on a 480 px frame with 8x8 tiles measures
    0.4 * 420 / 2 = 84 ADU (pinned by a golden test).  Absolute ADU: on masters
    with different normalisation compare it together with the sky level.
    """
    grid = _tile_medians(plane, tiles)
    finite = np.isfinite(grid)
    if finite.sum() < 6:
        return float("nan")
    ii, jj = np.mgrid[0:tiles, 0:tiles]
    a = np.stack([np.ones(finite.sum()), ii[finite].ravel(),
                  jj[finite].ravel()], axis=1)
    coef, *_ = np.linalg.lstsq(a, grid[finite], rcond=None)
    fitted = a @ coef
    return float(np.ptp(fitted) / 2.0)      # half peak-to-peak tilt, ADU


def _delta_e_sky(rgb: np.ndarray, tiles: int = SKY_TILES) -> float:
    """Median CIE76 ΔE of sky tiles from the neutral axis (a*, b* of the mean).

    Tiles are ranked by luminance and the darkest half is used, so nebular signal
    does not masquerade as a colour cast (the sky, not the target, defines neutral).
    """
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    grid = _tile_medians(lum, tiles)
    finite = np.isfinite(grid)
    if finite.sum() < 6:
        return float("nan")
    values = grid[finite]
    cutoff = float(np.median(values))
    height, width = lum.shape
    ys = np.linspace(0, height, tiles + 1).astype(int)
    xs = np.linspace(0, width, tiles + 1).astype(int)
    deltas = []
    for i in range(tiles):
        for j in range(tiles):
            if not np.isfinite(grid[i, j]) or grid[i, j] > cutoff:
                continue
            block = rgb[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            mean = np.nanmean(block.reshape(-1, 3), axis=0)
            if not np.all(np.isfinite(mean)) or np.any(mean <= 0):
                continue
            deltas.append(_delta_e_from_rgb(mean))
    if len(deltas) < 4:
        return float("nan")
    return float(np.median(deltas))


def _delta_e_from_rgb(rgb: np.ndarray) -> float:
    """CIE76 distance from the neutral axis for one linear RGB triple."""
    c = np.clip(rgb / max(float(np.max(rgb)), 1e-9), 0.0, None)
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = m @ lin
    def f(t: float, n: float) -> float:
        v = t / n
        return v ** (1.0 / 3.0) if v > LAB_EPSILON else (LAB_KAPPA * v + 16.0) / 116.0
    fx, fy, fz = (f(xyz[0], XN), f(xyz[1], YN), f(xyz[2], ZN))
    a_star, b_star = 500.0 * (fx - fy), 200.0 * (fy - fz)
    return float(math.hypot(a_star, b_star))
