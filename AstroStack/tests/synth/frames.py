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
    """
    if mode not in {"exact-int", "noisy"}:
        raise ValueError(f"unknown generator mode: {mode!r}")
    if shifts is not None and len(shifts) != count:
        raise ValueError(f"shifts length {len(shifts)} != count {count}")
    dirpath.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index in range(count):
        frame_seed = seed + 1000 * (index + 1)
        shift = shifts[index] if shifts is not None else (0.0, 0.0)
        scene = _render_frame(
            shape, truth, noisy=mode == "noisy", seed=frame_seed, shift=shift
        )
        if calib is not None:
            scene = _simulate_raw_light(
                scene,
                bias=calib["bias"],
                dark=calib["dark"],
                flat_corrected=calib["flat_corrected"],
                flat_mean=calib["flat_mean"],
            )
        path = dirpath / f"{prefix}_{index + 1:05d}.fits"
        _write_fits(path, scene, _header(pattern))
        paths.append(path)
    return sorted(paths)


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
