"""Deterministic synthetic FITS frame generator for the first-step corridor.

This module is the fixture factory behind ``tests/test_firststep_golden_master.py``
(steps 0-2 of docs/12_TEST_PLAN.md: input/validate, guards, normalize no-op +
minimal combine).  Everything is deterministic and isolated: there is NO
module-level RNG.  Every function takes an explicit ``seed`` and creates its
own ``numpy.random.Generator``, so results are reproducible across calls and
independent of what other tests do.

Data-model notes (mirror ``src/astrostack`` semantics exactly):

- All FITS files are written float32, 2D primary HDU, same shape for lights
  and masters.  CFA scenes carry ``BAYERPAT``/``XBAYROFF``/``YBAYROFF``
  header cards so ``detect_cfa_pattern`` classifies them; mono scenes carry
  none and must default to ``None``.
- Dark masters are **bias-inclusive** by default: ``stack_fits`` with
  ``dark_bias_subtracted=False`` subtracts *only* the dark from a light, and
  uses the bias solely for the flat correction.  ``dark_signal`` below is the
  pure dark-current layer added on top of the bias pedestal, so the combined
  master equals ``bias + dark_signal``.
- Flat normalization (backends.py ``calibrate_frame``) is::

      calibrated = (light - dark) * flat_mean / (flat - bias)

  where ``flat_mean`` is the pipeline-computed mean of the finite positive
  pixels of ``(flat - bias)``.  The generator exposes ``flat_corrected`` so
  tests can compute the analytic expectation without re-deriving that.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from astropy.io import fits

DEFAULT_SEED = 20261106
EXPTIME = 120.0
SHIFT_PAD = 72  # edge padding for Fourier subpixel shifts (> max drift 60 px)


def _header(pattern: str | None = None, *, kind: str | None = None) -> fits.Header:
    header = fits.Header()
    header["EXPTIME"] = (EXPTIME, "Exposure time in seconds")
    if pattern is not None:
        header["BAYERPAT"] = (pattern, "Bayer CFA pattern")
        header["XBAYROFF"] = (0, "Bayer X offset")
        header["YBAYROFF"] = (0, "Bayer Y offset")
    if kind is not None:
        header["CALTYPE"] = (kind, "Calibration master type")
    return header


def _write_fits(path: Path, data: np.ndarray, header: fits.Header) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu = fits.PrimaryHDU(np.ascontiguousarray(data, dtype=np.float32), header=header)
    hdu.writeto(path, overwrite=True)


# ---------------------------------------------------------------------------
# Scene truth
# ---------------------------------------------------------------------------

def default_truth(seed: int = DEFAULT_SEED) -> dict:
    """Build the canonical scene spec shared by all slice-1 fixtures.

    Returns a dict with::

        sky_level   float  constant sky signal (ADU)
        stars       list[(x, y, flux)]  integer-ADU integrated star flux
        star_sigma  float  Gaussian PSF sigma in pixels
        gain        float  e-/ADU for the Poisson-ish noise model
        read_noise  float  ADU read-noise sigma
    """
    rng = np.random.default_rng(seed)
    h, w = 512, 512
    stars: list[tuple[float, float, float]] = []
    while len(stars) < 12:
        x = float(rng.uniform(30.0, w - 30.0))
        y = float(rng.uniform(30.0, h - 30.0))
        flux = float(rng.uniform(300.0, 2000.0))
        if all(math.hypot(x - sx, y - sy) > 40.0 for sx, sy, _ in stars):
            stars.append((x, y, flux))
    return {
        "sky_level": 2000.0,
        "stars": stars,
        "star_sigma": 1.6,
        "gain": 2.0,
        "read_noise": 6.0,
    }


def registration_truth(
    seed: int = DEFAULT_SEED,
    *,
    count: int = 14,
    flux_min: float = 15000.0,
    flux_max: float = 60000.0,
) -> dict:
    """A high-SNR scene for registration gates (G1: SNR >= 20).

    The default scene's stars (300-2000 ADU) peak below the per-pixel noise
    floor after green-superpixel averaging (~45 ADU at sky 2000), which phase
    correlation cannot register; these stars peak at 20-100x the noise.
    Fluxes are chosen so peak amplitudes stay well below typical saturation
    (max ~2400 ADU above a 2000 ADU sky).  Stars keep >= 30 px margins so
    the ±60 px drift case never clips them.
    """
    rng = np.random.default_rng(seed + 3)
    h, w = 512, 512
    stars: list[tuple[float, float, float]] = []
    while len(stars) < count:
        x = float(rng.uniform(30.0, w - 30.0))
        y = float(rng.uniform(30.0, h - 30.0))
        flux = float(rng.uniform(flux_min, flux_max))
        if all(math.hypot(x - sx, y - sy) > 40.0 for sx, sy, _ in stars):
            stars.append((x, y, flux))
    return {
        "sky_level": 2000.0,
        "stars": stars,
        "star_sigma": 1.6,
        "gain": 2.0,
        "read_noise": 6.0,
    }


def canary_truth(
    seed: int = DEFAULT_SEED,
    *,
    count: int = 16,
    flux_min: float = 250.0,
    flux_max: float = 900.0,
) -> dict:
    """A faint-star scene whose stars survive the 60 px drift window.

    All stars sit in the central band ``[110, 402]`` px so every shifted
    frame (drift up to ±60 px) still covers them, making the stars usable as
    registration-smear canaries (flux preservation after stacking).
    Fluxes are deliberately faint (250-900 ADU integrated) so a registration
    smear stands out against the sky pedestal.
    """
    rng = np.random.default_rng(seed + 7)
    h, w = 512, 512
    stars: list[tuple[float, float, float]] = []
    while len(stars) < count:
        x = float(rng.uniform(110.0, w - 110.0))
        y = float(rng.uniform(110.0, h - 110.0))
        flux = float(rng.uniform(flux_min, flux_max))
        if all(math.hypot(x - sx, y - sy) > 40.0 for sx, sy, _ in stars):
            stars.append((x, y, flux))
    return {
        "sky_level": 2000.0,
        "stars": stars,
        "star_sigma": 1.6,
        "gain": 2.0,
        "read_noise": 6.0,
    }


def _scene_image(
    shape: tuple[int, int],
    truth: dict,
    *,
    noisy: bool,
    seed: int,
) -> np.ndarray:
    """Constant sky + Gaussian stars (optionally noisy), float32."""
    h, w = shape
    base = np.full((h, w), truth["sky_level"], dtype=np.float64)
    sigma = truth["star_sigma"]
    y, x = np.mgrid[0:h, 0:w]
    for cx, cy, flux in truth["stars"]:
        amp = flux / (2.0 * math.pi * sigma * sigma)
        base += amp * np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / (sigma * sigma))
    if not noisy:
        return np.round(base).astype(np.float32)
    return _add_noise(base, truth, seed)


def _add_noise(base: np.ndarray, truth: dict, seed: int) -> np.ndarray:
    """Independent Poisson-ish + read-noise realization over a clean scene."""
    rng = np.random.default_rng(seed)
    variance = truth["gain"] * base + truth["read_noise"] ** 2
    return (base + rng.normal(0.0, np.sqrt(variance))).astype(np.float32)


def _shift_scene(
    scene: np.ndarray,
    dx: float,
    dy: float,
    *,
    pad: int = SHIFT_PAD,
) -> np.ndarray:
    """Subpixel-translate a scene by (dx, dy) full-resolution pixels.

    Exact for band-limited content: the scene is edge-padded (stars stay
    >= 30 px from borders, so pad copies contribute only sky), shifted in the
    Fourier domain, and cropped back to the original shape.  `out[r, c]` is
    `scene[r - dy, c - dx]`, i.e. a star at scene position (x, y) lands at
    (x + dx, y + dy).  Deterministic, pure-NumPy, no module-level RNG.
    """
    h, w = scene.shape
    big = np.pad(scene, ((pad, pad), (pad, pad)), mode="edge")
    H, W = big.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    phase = np.exp(-2.0j * np.pi * (dy * fy + dx * fx))
    shifted = np.fft.ifft2(np.fft.fft2(big) * phase).real
    # DFT shift theorem: shifted[r, c] = big[(r - dy) mod H, (c - dx) mod W],
    # so the original window starts at `pad` exactly (the phase carries the
    # full, possibly fractional, shift).
    return shifted[pad : pad + h, pad : pad + w].astype(np.float32)


def _render_frame(
    shape: tuple[int, int],
    truth: dict,
    *,
    noisy: bool,
    seed: int,
    shift: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Clean scene (optionally translated), then the per-frame noise draw."""
    scene = _scene_image(shape, truth, noisy=False, seed=seed)
    dx, dy = shift
    if dx != 0.0 or dy != 0.0:
        scene = _shift_scene(scene, dx, dy)
    if noisy:
        return _add_noise(scene, truth, seed)
    return scene


def sky_mask(
    shape: tuple[int, int],
    truth: dict,
    *,
    margin: float = 12.0,
) -> np.ndarray:
    """Boolean mask of pixels far from every star (safe for sky measurement)."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    mask = np.ones((h, w), dtype=bool)
    for cx, cy, _ in truth["stars"]:
        mask &= ((x - cx) ** 2 + (y - cy) ** 2) > margin * margin
    return mask


# ---------------------------------------------------------------------------
# Outlier injection (slice 4): cosmic-ray specks + one satellite trail
# ---------------------------------------------------------------------------

def rejection_truth(seed: int = DEFAULT_SEED) -> dict:
    """A compact scene for rejection gates (stars kept inside small shapes).

    Same noise model as :func:`default_truth` (gain + read noise), but all
    stars live inside a 256x256 canvas so the small (256, 256) rejection
    fixtures are statistically meaningful without 512x512 cost.
    """
    rng = np.random.default_rng(seed + 11)
    stars: list[tuple[float, float, float]] = []
    while len(stars) < 6:
        x = float(rng.uniform(30.0, 226.0))
        y = float(rng.uniform(30.0, 226.0))
        flux = float(rng.uniform(300.0, 1500.0))
        if all(math.hypot(x - sx, y - sy) > 45.0 for sx, sy, _ in stars):
            stars.append((x, y, flux))
    return {
        "sky_level": 2000.0,
        "stars": stars,
        "star_sigma": 1.6,
        "gain": 2.0,
        "read_noise": 6.0,
    }


def pixel_noise_sigma(truth: dict) -> float:
    """Per-pixel noise std (ADU) at sky level under the Poisson-ish model.

    Matches ``_add_noise``: ``variance = gain * base + read_noise**2``.
    """
    return float(
        np.sqrt(truth["gain"] * truth["sky_level"] + truth["read_noise"] ** 2)
    )


def make_outlier_plan(
    count: int,
    shape: tuple[int, int],
    truth: dict,
    *,
    seed: int = DEFAULT_SEED,
    n_specks: int = 20,
    sigma_mult: float = 100.0,
    trail_frame: int | None = None,
    trail_length: int = 40,
    trail_width: int = 3,
) -> dict:
    """Deterministic outlier-injection plan: CR specks + one satellite trail.

    Returns a dict (the ground truth of the injection)::

        count      int   total frame count
        shape      (h, w)
        sigma_mult float  outlier amplitude in units of per-pixel sky noise
        amplitude  float  absolute ADU amplitude applied (sigma_mult * sigma)
        specks     list[{"frame", "y", "x", "amplitude"}]  one per pixel,
                   pairwise disjoint, all on the sky mask
        trail      {"frame", "r0", "c0", "r1", "c1", "width", "amplitude"}
                   horizontal box band (r0..r1 x c0..c1, width rows) fully on
                   the sky mask, length >= 20 px, width <= 3 px; None if the
                   caller passes trail_length=0.

    All outlier pixels are restricted to ``sky_mask`` (away from stars) and
    keep a minimum separation, so the residual gates measure rejection of the
    injected signal, never of scene content.
    """
    h, w = shape
    if h < 32 or w < 64:
        raise ValueError("outlier plan needs at least 64x64 frames")
    if trail_width not in (1, 2, 3):
        raise ValueError("trail width must be 1-3 px")
    if trail_length < 20:
        raise ValueError("trail length must be >= 20 px")
    amp = float(sigma_mult) * pixel_noise_sigma(truth)

    rng = np.random.default_rng(seed)
    sky = sky_mask(shape, truth)
    border = np.zeros((h, w), dtype=bool)
    border[3 : h - 3, 3 : w - 3] = True
    usable = sky & border

    # Speck positions: greedy uniform draw with a 6 px exclusion radius.
    ys, xs = np.where(usable)
    n_usable = ys.size
    if n_usable < n_specks:
        raise ValueError("not enough sky pixels for the speck plan")
    order = rng.permutation(n_usable)
    chosen: list[tuple[int, int]] = []
    for idx in order:
        cand = (int(ys[idx]), int(xs[idx]))
        if all(math.hypot(cand[0] - y, cand[1] - x) >= 6.0 for y, x in chosen):
            chosen.append(cand)
            if len(chosen) >= n_specks:
                break
    if len(chosen) < n_specks:
        raise ValueError("could not place disjoint specks on the sky mask")

    # Each speck lives in its own frame (random permutation of frame indices).
    speck_frames = [int(f) for f in rng.choice(count, size=n_specks, replace=False)]
    specks = [
        {"frame": fi, "y": y, "x": x, "amplitude": amp}
        for fi, (y, x) in zip(speck_frames, chosen)
    ]

    trail = None
    if trail_length and trail_width:
        if trail_frame is None:
            used = {s["frame"] for s in specks}
            trail_frame = next(i for i in range(count) if i not in used)
        c0 = 8
        c1 = min(w - 9, c0 + trail_length - 1)
        if c1 - c0 + 1 < 20:
            raise ValueError("shape too narrow for the trail")
        band_rows = [r for r in range(4, h - 4) if np.all(usable[r - trail_width // 2 : r + trail_width // 2 + 1, c0 : c1 + 1])]
        if not band_rows:
            raise ValueError("no sky row fits the full trail band")
        r0 = int(band_rows[rng.integers(0, len(band_rows))])
        trail = {
            "frame": int(trail_frame),
            "r0": r0 - trail_width // 2,
            "c0": c0,
            "r1": r0 + trail_width // 2,
            "c1": c1,
            "width": trail_width,
            "amplitude": amp,
        }
    return {
        "count": int(count),
        "shape": (int(h), int(w)),
        "sigma_mult": float(sigma_mult),
        "amplitude": amp,
        "specks": specks,
        "trail": trail,
    }


def _outliers_for_frame(plan: dict, frame_index: int) -> tuple[list[dict], dict | None]:
    """(specks, trail_rect) entries targeting ``frame_index``."""
    specks = [s for s in plan["specks"] if s["frame"] == frame_index]
    trail = None
    t = plan.get("trail")
    if t is not None and t["frame"] == frame_index:
        trail = t
    return specks, trail


def apply_outliers(frames: np.ndarray, plan: dict) -> None:
    """Add the injected outlier signal to an (N, H, W) float32 frame array.

    Mutates in place (outlier amplitude is ADDED on top of scene + noise, as
    a real CR/satellite is). ``plan`` is a :func:`make_outlier_plan` output.
    """
    frames = np.asarray(frames)
    if frames.ndim != 3 or frames.shape[0] != plan["count"]:
        raise ValueError("frames must be (N, H, W) with plan['count'] frames")
    for s in plan["specks"]:
        frames[s["frame"], s["y"], s["x"]] += s["amplitude"]
    t = plan.get("trail")
    if t is not None:
        frames[t["frame"], t["r0"] : t["r1"] + 1, t["c0"] : t["c1"] + 1] += t["amplitude"]


def outlier_ground_truth(plan: dict, shape: tuple[int, int] | None = None) -> dict:
    """Boolean masks of the injected outliers (the plan's ground truth).

    Returns ``{"specks": (N, H, W) bool, "trail": (H, W) bool,
    "trail_frame": int | None}``.
    """
    h, w = plan["shape"] if shape is None else shape
    n = plan["count"]
    specks = np.zeros((n, h, w), dtype=bool)
    for s in plan["specks"]:
        specks[s["frame"], s["y"], s["x"]] = True
    trail = np.zeros((h, w), dtype=bool)
    trail_frame = None
    t = plan.get("trail")
    if t is not None:
        trail[t["r0"] : t["r1"] + 1, t["c0"] : t["c1"] + 1] = True
        trail_frame = t["frame"]
    return {"specks": specks, "trail": trail, "trail_frame": trail_frame}


# ---------------------------------------------------------------------------
# Calibration masters
# ---------------------------------------------------------------------------

def _bias_model(
    shape: tuple[int, int],
    *,
    seed: int = DEFAULT_SEED,
    bias_level: float = 100.0,
) -> np.ndarray:
    """The shared deterministic bias pedestal every master is built on.

    One model for all three master writers so ``flat - bias`` and
    ``dark - bias`` are exactly the layers the tests predict (no ramp
    mismatch between masters).
    """
    h, w = shape
    rng = np.random.default_rng(seed)
    return bias_level + 0.01 * np.arange(h)[:, None] + 0.005 * rng.uniform(-1.0, 1.0, (h, w))


def write_bias_master(
    path: Path,
    shape: tuple[int, int],
    *,
    pattern: str | None = None,
    seed: int = DEFAULT_SEED,
    bias_level: float = 100.0,
) -> Path:
    """Constant pedestal + a tiny deterministic row ramp (no noise)."""
    _write_fits(path, _bias_model(shape, seed=seed, bias_level=bias_level), _header(pattern, kind="BIAS"))
    return path


def write_dark_master(
    path: Path,
    shape: tuple[int, int],
    *,
    pattern: str | None = None,
    seed: int = DEFAULT_SEED,
    bias_level: float = 100.0,
    dark_signal: float = 12.0,
) -> tuple[Path, np.ndarray]:
    """Bias-inclusive dark: ``bias + dark_current_layer``.

    Returns the path and the pure dark-current layer array, so the test can
    verify subtraction against the documented pipeline semantics.
    """
    h, w = shape
    rng = np.random.default_rng(seed)
    layer = dark_signal + 0.002 * (np.arange(w)[None, :] + np.arange(h)[:, None])
    layer += 0.05 * rng.uniform(-1.0, 1.0, (h, w))
    _write_fits(
        path,
        _bias_model(shape, seed=seed, bias_level=bias_level) + layer,
        _header(pattern, kind="DARK"),
    )
    return path, layer.astype(np.float32)


def write_flat_master(
    path: Path,
    shape: tuple[int, int],
    *,
    pattern: str | None = None,
    seed: int = DEFAULT_SEED,
    bias_level: float = 100.0,
    flat_center: float = 2000.0,
    gradient: float = 0.0,
    constant: bool = False,
) -> tuple[Path, np.ndarray]:
    """Flat master as ``bias + corrected_flat``.

    ``corrected_flat`` is a horizontal gradient with ``flat_center`` at the
    image centre: ``center * (1 + gradient * (x/w - 0.5) * 2)`` (so
    ``gradient=0`` is constant, ``gradient=0.25`` spans ±25% edge to
    centre).  Returns the path and the ``(flat - bias)`` array the pipeline
    normalizes by.
    """
    h, w = shape
    rng = np.random.default_rng(seed)
    xx = np.broadcast_to(np.linspace(0.0, 1.0, w)[None, :], (h, w))
    corr = flat_center * (1.0 + gradient * (xx - 0.5) * 2.0)
    corr += 0.5 * rng.uniform(-1.0, 1.0, (h, w))
    _write_fits(
        path,
        _bias_model(shape, seed=seed, bias_level=bias_level) + corr,
        _header(pattern, kind="FLAT"),
    )
    return path, corr.astype(np.float32)


# ---------------------------------------------------------------------------
# Lights
# ---------------------------------------------------------------------------

def _simulate_raw_light(
    scene: np.ndarray,
    *,
    bias: np.ndarray,
    dark: np.ndarray,
    flat_corrected: np.ndarray,
    flat_mean: float,
) -> np.ndarray:
    """Invert the pipeline calibration: raw = scene * (flat-bias)/flat_mean + dark."""
    return scene * (flat_corrected / flat_mean) + dark


def make_frame_variation(
    count: int,
    *,
    seed: int = DEFAULT_SEED,
    scale_lo: float = 0.80,
    scale_hi: float = 1.30,
    offset_lo: float = 20.0,
    offset_hi: float = 100.0,
) -> dict:
    """Deterministic per-frame level/scale variation (normalize ground truth).

    Returns ``{"scales": ..., "offsets": ...}`` (float64 arrays of length
    ``count``): frame 0 is always the identity ``(scale=1, offset=0)`` —
    it is the normalization reference every other frame is mapped back to.
    Scales/offsets of the remaining frames are drawn from seeded uniform
    ranges, asymmetric around the identity so an *unnormalized* mean stack
    is measurably off (the gate discriminates): mean scale ≈ 1.05, mean
    offset ≈ 60 ADU.
    """
    if count < 1:
        raise ValueError("need at least one frame")
    rng = np.random.default_rng(seed + 11)
    scales = np.ones(count, dtype=np.float64)
    offsets = np.zeros(count, dtype=np.float64)
    for index in range(1, count):
        scales[index] = float(rng.uniform(scale_lo, scale_hi))
        offsets[index] = float(rng.uniform(offset_lo, offset_hi))
    return {"scales": scales, "offsets": offsets}


def make_frame_shifts(
    count: int,
    *,
    seed: int = DEFAULT_SEED,
    max_drift: float = 8.0,
    large_drift: float = 60.0,
    large_index: int | None = None,
) -> list[tuple[float, float]]:
    """Deterministic per-frame full-resolution translations in pixels.

    Returns ``count`` `(dx, dy)` pairs: frame 0 is always ``(0, 0)`` (the
    registration reference); the rest are drawn from a seeded generator with
    a mix of fractional and even-integer values in ``[-max_drift,
    max_drift]``, and one frame carries the large ``±large_drift`` drift
    (regression for the Nov-5 clip-bug class).  Exact odd-integer shifts are
    avoided deliberately: the green-superpixel registration grid (diagonal
    G1/G2 averaging) is only an exact translation of the scene for non-odd
    integer offsets, while fractional offsets are exact in the continuum.
    """
    if count < 1:
        raise ValueError("need at least one frame")
    rng = np.random.default_rng(seed)
    shifts: list[tuple[float, float]] = [(0.0, 0.0)]
    for _ in range(1, count):
        dx = float(rng.uniform(-max_drift, max_drift))
        dy = float(rng.uniform(-max_drift, max_drift))
        if dx == round(dx) and int(round(dx)) % 2 != 0:
            # Nudge an odd integer sideways so the pair stays fractional.
            dx += 0.25 if dx > 0 else -0.25
        if dy == round(dy) and int(round(dy)) % 2 != 0:
            dy += 0.25 if dy > 0 else -0.25
        shifts.append((dx, dy))
    if large_drift:
        index = large_index if large_index is not None else max(1, count // 2)
        sign = 1.0 if int(seed) % 2 == 0 else -1.0
        shifts[index] = (sign * large_drift, 0.0)
    return shifts


def write_lights(
    dirpath: Path,
    count: int,
    shape: tuple[int, int],
    truth: dict,
    *,
    mode: str,
    pattern: str | None = None,
    calib: dict | None = None,
    seed: int = DEFAULT_SEED,
    prefix: str = "lt",
    shifts: Sequence[tuple[float, float]] | None = None,
    outliers: dict | None = None,
    variation: dict | None = None,
) -> list[Path]:
    """Write ``count`` deterministic lights and return their sorted paths.

    ``mode`` is ``"exact-int"`` (no noise, integer-valued scene) or
    ``"noisy"`` (Poisson-ish noise, independent per frame).  Every light is
    the same scene (sky + stars at fixed positions) — a registered/tracked
    stack — with an independent noise realization per frame.

    ``shifts`` optionally gives per-frame full-resolution translations
    (``(dx, dy)``, see :func:`make_frame_shifts`); when given, frame
    ``index`` is the scene translated by ``shifts[index]``.  ``None`` keeps
    the historical behavior (all frames at the same position).  The ground
    truth is exactly ``shifts``; the first frame's shift is ignored by
    registration (it is the reference).

    ``calib`` may carry ``bias``/``dark``/``flat_corrected``/``flat_mean``
    arrays (as returned by the master writers); when given, the raw light is
    produced by the inverse-calibration model so the calibrated stack must
    return to the scene.

    ``outliers`` optionally carries a :func:`make_outlier_plan` plan; the
    injected CR specks / satellite trail are added on top of the rendered
    frame (scene + noise) right before writing, exactly as a real detector
    outlier would land.  The plan itself is the ground truth for the gates.

    ``variation`` optionally carries a :func:`make_frame_variation` plan
    (``scales``/``offsets`` arrays of length ``count``); frame ``index``
    becomes ``scene * scales[index] + offsets[index]`` (applied before the
    noise draw, so the noise variance tracks the varied signal).  The plan
    is the ground truth for the normalize gates — after ``--normalize
    addscale`` the stack must return to the reference frame's level/scale.
    """
    if mode not in {"exact-int", "noisy"}:
        raise ValueError(f"unknown generator mode: {mode!r}")
    if shifts is not None and len(shifts) != count:
        raise ValueError(f"shifts length {len(shifts)} != count {count}")
    if variation is not None:
        if set(variation) != {"scales", "offsets"}:
            raise ValueError("variation must carry exactly scales and offsets")
        if len(variation["scales"]) != count or len(variation["offsets"]) != count:
            raise ValueError("variation arrays must match the frame count")
    dirpath.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index in range(count):
        frame_seed = seed + 1000 * (index + 1)
        shift = shifts[index] if shifts is not None else (0.0, 0.0)
        scene = _render_frame(shape, truth, noisy=False, seed=frame_seed, shift=shift)
        if variation is not None:
            scene = scene * variation["scales"][index] + variation["offsets"][index]
        if mode == "noisy":
            scene = _add_noise(scene, truth, frame_seed)
        if calib is not None:
            scene = _simulate_raw_light(
                scene,
                bias=calib["bias"],
                dark=calib["dark"],
                flat_corrected=calib["flat_corrected"],
                flat_mean=calib["flat_mean"],
            )
        if outliers is not None:
            specks, trail = _outliers_for_frame(outliers, index)
            if specks or trail is not None:
                frame = scene.astype(np.float32, copy=True)
                for s in specks:
                    frame[s["y"], s["x"]] += s["amplitude"]
                if trail is not None:
                    frame[
                        trail["r0"] : trail["r1"] + 1,
                        trail["c0"] : trail["c1"] + 1,
                    ] += trail["amplitude"]
                scene = frame
        path = dirpath / f"{prefix}_{index + 1:05d}.fits"
        _write_fits(path, scene, _header(pattern))
        paths.append(path)
    return sorted(paths)


def write_variable_lights(
    dirpath: Path,
    count: int,
    shape: tuple[int, int],
    truth: dict,
    *,
    mode: str,
    pattern: str | None = None,
    calib: dict | None = None,
    seed: int = DEFAULT_SEED,
    prefix: str = "vr",
    shifts: Sequence[tuple[float, float]] | None = None,
    outliers: dict | None = None,
    variation: dict | None = None,
) -> tuple[list[Path], dict]:
    """Write ``count`` lights with per-frame level/scale variation.

    Returns ``(paths, variation)`` — the ground truth for the normalize
    gates (see :func:`make_frame_variation`).  When ``variation`` is None a
    fresh deterministic plan is generated from ``seed``.
    """
    if variation is None:
        variation = make_frame_variation(count, seed=seed)
    paths = write_lights(
        dirpath,
        count,
        shape,
        truth,
        mode=mode,
        pattern=pattern,
        calib=calib,
        seed=seed,
        prefix=prefix,
        shifts=shifts,
        outliers=outliers,
        variation=variation,
    )
    return paths, variation


def write_registration_lights(
    dirpath: Path,
    count: int,
    shape: tuple[int, int],
    truth: dict,
    *,
    mode: str,
    pattern: str = "GRBG",
    seed: int = DEFAULT_SEED,
    prefix: str = "rg",
    shifts: Sequence[tuple[float, float]] | None = None,
) -> list[Path]:
    """Write lights whose green-superpixel plane is an EXACT translate.

    The phase-correlation estimator operates on the green-superpixel image
    (diagonal G1/G2 average).  Building a full-resolution CFA scene and then
    shifting it subpixel does **not** yield an exact half-resolution translate
    (two green sites sample different fractional phases), which injects an
    SNR-invariant ~0.1 px artifact.  This factory instead synthesizes the
    half-resolution luminance ``L`` directly (stars at half coordinates,
    ``star_sigma / 2``), shifts it with the same Fourier translate as
    :func:`_shift_scene`, and stamps every 2x2 block site with ``L`` — so
    ``grbg_green_superpixels`` returns exactly the translated ``L`` while
    the full registered/debayered stack is the box-upsampled scene.  ``None``
    shifts mean all frames share the reference position.
    """
    if mode not in {"exact-int", "noisy"}:
        raise ValueError(f"unknown generator mode: {mode!r}")
    if shifts is not None and len(shifts) != count:
        raise ValueError(f"shifts length {len(shifts)} != count {count}")
    h, w = shape
    if h % 2 or w % 2:
        raise ValueError("registration lights need even dimensions")
    sp_h, sp_w = h // 2, w // 2
    sigma = truth["star_sigma"] / 2.0
    base = np.full((sp_h, sp_w), truth["sky_level"], dtype=np.float64)
    y, x = np.mgrid[0:sp_h, 0:sp_w]
    for cx, cy, flux in truth["stars"]:
        amp = flux / (2.0 * math.pi * sigma * sigma)
        base += amp * np.exp(
            -0.5 * ((x - cx / 2.0) ** 2 + (y - cy / 2.0) ** 2)
            / (sigma * sigma)
        )
    base = np.round(base).astype(np.float32) if mode == "exact-int" else base.astype(
        np.float32
    )

    dirpath.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index in range(count):
        frame_seed = seed + 1000 * (index + 1)
        dx, dy = (shifts[index] if shifts is not None else (0.0, 0.0))
        lum = _shift_scene(base, dx / 2.0, dy / 2.0)
        if mode == "noisy":
            lum = _add_noise(lum, truth, frame_seed)
        mosaic = np.empty((h, w), dtype=np.float32)
        mosaic[0::2, 0::2] = lum
        mosaic[1::2, 1::2] = lum
        mosaic[0::2, 1::2] = lum
        mosaic[1::2, 0::2] = lum
        path = dirpath / f"{prefix}_{index + 1:05d}.fits"
        _write_fits(path, mosaic, _header(pattern))
        paths.append(path)
    return sorted(paths)


def ramp_sky_offsets(
    count: int,
    truth: dict,
    *,
    ramp_start: int,
    sky_end: float,
) -> list[float]:
    """Per-frame background offsets for the E25 dawn-ramp fixture (card 41 B.4).

    Frames ``[0, ramp_start)`` stay at the truth sky level; frames
    ``[ramp_start, count)`` ramp the BACKGROUND linearly from the truth sky
    up to ``sky_end`` ADU in ``n_ramp`` equal per-frame steps (the first ramp
    frame is already one step above the stable level, so the monotone tail
    starts exactly at ``ramp_start``).  Stars are untouched — they become
    progressively buried, matching the digest-16 tail signature.  Returned
    offsets are applied ADDITIVELY to the clean scene before the noise draw
    so the Poisson variance tracks the brightened sky (write_lights
    ``variation`` semantics, scales all 1.0).
    """
    sky0 = float(truth["sky_level"])
    if not 0 <= ramp_start < count:
        raise ValueError(f"ramp_start {ramp_start} must be inside [0, {count})")
    n_ramp = count - ramp_start
    offsets = [0.0] * count
    for k in range(n_ramp):
        offsets[ramp_start + k] = (k + 1) * (float(sky_end) - sky0) / n_ramp
    return offsets


def write_ramp_lights(
    dirpath: Path,
    count: int,
    shape: tuple[int, int],
    truth: dict,
    *,
    mode: str,
    ramp_start: int,
    sky_end: float,
    pattern: str | None = None,
    seed: int = DEFAULT_SEED,
    prefix: str = "rp",
) -> list[Path]:
    """Write the E25 dawn-ramp fixture (card 41 §B.4) and return sorted paths.

    ``count`` frames of one static scene (``truth`` sky + stars): frames
    ``[0, ramp_start)`` at the stable sky, frames ``[ramp_start, count)``
    with the background ramped linearly to ``sky_end`` ADU while the stars
    stay unchanged — the tail signature of a series that ran into dawn.
    Deterministic per the module contract (per-frame seeds, no module RNG).

    ``pattern=None`` writes mono scenes through :func:`write_lights` (the
    ``variation`` offset mechanism); a CFA ``pattern`` writes
    :func:`write_registration_lights`-style all-sites-equal mosaics with the
    ramp applied to the half-resolution luminance before the noise draw, so
    the gate statistic and the registration path both see the ramp.
    """
    offsets = ramp_sky_offsets(count, truth, ramp_start=ramp_start, sky_end=sky_end)
    if pattern is None:
        return write_lights(
            dirpath,
            count,
            shape,
            truth,
            mode=mode,
            pattern=None,
            seed=seed,
            prefix=prefix,
            variation={"scales": np.ones(count, dtype=np.float64), "offsets": offsets},
        )
    if mode not in {"exact-int", "noisy"}:
        raise ValueError(f"unknown generator mode: {mode!r}")
    h, w = shape
    if h % 2 or w % 2:
        raise ValueError("registration lights need even dimensions")
    sky0 = float(truth["sky_level"])
    sp_h, sp_w = h // 2, w // 2
    sigma = truth["star_sigma"] / 2.0
    base = np.full((sp_h, sp_w), sky0, dtype=np.float64)
    y, x = np.mgrid[0:sp_h, 0:sp_w]
    for cx, cy, flux in truth["stars"]:
        amp = flux / (2.0 * math.pi * sigma * sigma)
        base += amp * np.exp(
            -0.5 * ((x - cx / 2.0) ** 2 + (y - cy / 2.0) ** 2) / (sigma * sigma)
        )
    dirpath.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index in range(count):
        frame_seed = seed + 1000 * (index + 1)
        lum = base + offsets[index]
        lum = np.round(lum).astype(np.float32) if mode == "exact-int" else lum.astype(
            np.float32
        )
        if mode == "noisy":
            lum = _add_noise(lum, truth, frame_seed)
        mosaic = np.empty((h, w), dtype=np.float32)
        mosaic[0::2, 0::2] = lum
        mosaic[1::2, 1::2] = lum
        mosaic[0::2, 1::2] = lum
        mosaic[1::2, 0::2] = lum
        path = dirpath / f"{prefix}_{index + 1:05d}.fits"
        _write_fits(path, mosaic, _header(pattern))
        paths.append(path)
    return sorted(paths)


def write_shifted_lights(
    dirpath: Path,
    count: int,
    shape: tuple[int, int],
    truth: dict,
    *,
    mode: str,
    pattern: str | None = None,
    calib: dict | None = None,
    seed: int = DEFAULT_SEED,
    prefix: str = "lt",
    **shift_kwargs,
) -> tuple[list[Path], list[tuple[float, float]]]:
    """Write ``count`` shifted lights and return ``(paths, ground_truth)``.

    Ground truth is the :func:`make_frame_shifts` output the frames were
    generated from (frame 0 is the ``(0, 0)`` registration reference).
    """
    shifts = make_frame_shifts(count, seed=seed, **shift_kwargs)
    paths = write_lights(
        dirpath,
        count,
        shape,
        truth,
        mode=mode,
        pattern=pattern,
        calib=calib,
        seed=seed,
        prefix=prefix,
        shifts=shifts,
    )
    return paths, shifts


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def stack_sky_level(stack: np.ndarray, truth: dict) -> float:
    """Median of the stacked image on the away-from-stars mask."""
    mask = sky_mask(stack.shape[-2:], truth)
    if stack.ndim == 3:
        mask = np.stack([mask] * stack.shape[0])
    return float(np.median(stack[mask]))


def plane_sky_levels(stack: np.ndarray, truth: dict) -> list[float]:
    """Per-plane (R/G/B) sky medians for a ``(3, H, W)`` stack."""
    if stack.ndim != 3 or stack.shape[0] != 3:
        raise ValueError("plane_sky_levels expects a (3, H, W) stack")
    return [float(np.median(stack[c][sky_mask(stack.shape[1:], truth)])) for c in range(3)]


# ---------------------------------------------------------------------------
# Star-recovery fixtures (slice 5): known stars with per-frame suppression
# ---------------------------------------------------------------------------

def snr_to_flux(snr: float, truth: dict) -> float:
    """Integrated star flux (ADU) for a per-frame peak SNR.

    A star's peak amplitude is ``flux / (2 pi star_sigma^2)``; the per-frame
    pixel noise at sky level is ``pixel_noise_sigma(truth)``.  Conversion
    exactly matches ``recovery_truth``'s flux assignment.
    """
    return snr * pixel_noise_sigma(truth) * 2.0 * math.pi * truth["star_sigma"] ** 2


def recovery_truth(
    seed: int = DEFAULT_SEED,
    *,
    shape: tuple[int, int] = (512, 512),
    snr_tiers: tuple[float, ...] = (5.0, 6.0, 7.0, 10.0, 20.0),
    per_tier: int = 4,
    pair_bright_snr: float = 20.0,
    pair_faint_snr: float = 5.5,
    pair_sep: float = 10.0,
) -> dict:
    """A sparse known-star field for the star-recovery gates.

    Same noise model as :func:`default_truth` (sky 2000, gain 2, read noise
    6), but stars are *specified by their per-frame peak SNR* (see
    :func:`snr_to_flux`) — the physical quantity the recovery/evidence
    gates are measured in.  The table contains:

    - ``per_tier`` isolated stars per tier (5/6/7/10/20 sigma) with >= 50 px
      mutual separation (the ``"neighbor must never be treated as noise"``
      population sits in the 5-7 sigma tiers);
    - one dedicated bright+faint pair at ``pair_sep`` px (bright
      ``pair_bright_snr`` sigma, faint ``pair_faint_snr`` sigma) — the
      explicit "không oan" (do-not-wrong) case: the faint member must
      survive next to a bright star.

    The returned truth dict mirrors ``default_truth`` (``stars`` is a list
    of ``(x, y, flux)`` 3-tuples, safe for ``sky_mask``/``_scene_image``)
    and additionally carries ``snr`` (per-star SNR, aligned with ``stars``)
    and ``neighbor_pair`` (``{bright, faint, separation}`` star indices).
    """
    h, w = shape
    sky = 2000.0
    sigma_psf = 1.6
    gain, read_noise = 2.0, 6.0
    rng = np.random.default_rng(seed + 23)
    stars: list[tuple[float, float, float]] = []
    snr_list: list[float] = []
    for snr in snr_tiers:
        placed = 0
        tries = 0
        while placed < per_tier and tries < 500:
            tries += 1
            x = float(rng.uniform(40.0, w - 40.0))
            y = float(rng.uniform(40.0, h - 40.0))
            if all(math.hypot(x - sx, y - sy) > 50.0 for (sx, sy, _), _ in zip(stars, snr_list)):
                flux = snr_to_flux(snr, {
                    "sky_level": sky, "gain": gain, "read_noise": read_noise,
                    "star_sigma": sigma_psf,
                })
                stars.append((x, y, float(flux)))
                snr_list.append(float(snr))
                placed += 1
    bright = (120.0, 120.0, float(snr_to_flux(pair_bright_snr, {
        "sky_level": sky, "gain": gain, "read_noise": read_noise,
        "star_sigma": sigma_psf,
    })))
    faint = (bright[0] + pair_sep, bright[1] + 3.0, float(snr_to_flux(pair_faint_snr, {
        "sky_level": sky, "gain": gain, "read_noise": read_noise,
        "star_sigma": sigma_psf,
    })))
    idx_b = len(stars)
    idx_f = idx_b + 1
    stars.append(bright)
    stars.append(faint)
    snr_list.append(float(pair_bright_snr))
    snr_list.append(float(pair_faint_snr))
    return {
        "sky_level": sky,
        "stars": stars,
        "star_sigma": sigma_psf,
        "gain": gain,
        "read_noise": read_noise,
        "snr": snr_list,
        "neighbor_pair": {"bright": idx_b, "faint": idx_f, "separation": float(pair_sep)},
    }


def write_recovery_lights(
    dirpath: Path,
    count: int,
    shape: tuple[int, int],
    truth: dict,
    *,
    seed: int = DEFAULT_SEED,
    pattern: str = "GRBG",
    prefix: str = "rc",
    p_present: float = 0.35,
    min_frames: int = 3,
) -> list[Path]:
    """Write ``count`` CFA lights with per-star AI-suppression.

    Each truth star is *present* in a frame with probability ``p_present``
    (deterministic, seeded; the Seestar LP denoiser measures ~0.13, but a
    denser value keeps every frame's star count high enough for the
    recovery evidence gates); every star appears in at least
    ``min_frames`` frames (the recovery temporal gates require >= 2).  A
    frame is the clean scene restricted to that frame's present stars, plus
    the usual Poisson-ish + read-noise draw (``seed + 1000*(index+1)``).
    The suppression plan is the ground truth; the star table (``truth``)
    is NOT modified.
    """
    h, w = shape
    stars = truth["stars"]
    n_stars = len(stars)
    rng = np.random.default_rng(seed + 29)
    plan: list[np.ndarray] = []
    for _ in range(n_stars):
        flags = rng.random(count) < p_present
        if int(flags.sum()) < min_frames:
            idx = rng.choice(
                np.flatnonzero(~flags), size=min_frames - int(flags.sum()), replace=False
            )
            flags[idx] = True
        plan.append(flags)
    dirpath.mkdir(parents=True, exist_ok=True)
    sigma = truth["star_sigma"]
    gain = truth["gain"]
    read_noise = truth["read_noise"]
    sky = truth["sky_level"]
    yy, xx = np.mgrid[0:h, 0:w]
    paths: list[Path] = []
    for index in range(count):
        base = np.full((h, w), sky, dtype=np.float64)
        for i, (cx, cy, flux) in enumerate(stars):
            if not plan[i][index]:
                continue
            amp = flux / (2.0 * math.pi * sigma * sigma)
            base += amp * np.exp(
                -0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (sigma * sigma)
            )
        frame_seed = seed + 1000 * (index + 1)
        rng_f = np.random.default_rng(frame_seed)
        variance = gain * base + read_noise ** 2
        frame = (base + rng_f.normal(0.0, np.sqrt(variance))).astype(np.float32)
        path = dirpath / f"{prefix}_{index + 1:05d}.fits"
        _write_fits(path, frame, _header(pattern))
        paths.append(path)
    return sorted(paths)
