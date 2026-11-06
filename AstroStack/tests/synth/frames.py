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
    rng = np.random.default_rng(seed)
    variance = truth["gain"] * base + truth["read_noise"] ** 2
    return (base + rng.normal(0.0, np.sqrt(variance))).astype(np.float32)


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
) -> list[Path]:
    """Write ``count`` deterministic lights and return their sorted paths.

    ``mode`` is ``"exact-int"`` (no noise, integer-valued scene) or
    ``"noisy"`` (Poisson-ish noise, independent per frame).  Every light is
    the same scene (sky + stars at fixed positions) — a registered/tracked
    stack — with an independent noise realization per frame.

    ``calib`` may carry ``bias``/``dark``/``flat_corrected``/``flat_mean``
    arrays (as returned by the master writers); when given, the raw light is
    produced by the inverse-calibration model so the calibrated stack must
    return to the scene.
    """
    if mode not in {"exact-int", "noisy"}:
        raise ValueError(f"unknown generator mode: {mode!r}")
    dirpath.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index in range(count):
        frame_seed = seed + 1000 * (index + 1)
        scene = _scene_image(shape, truth, noisy=mode == "noisy", seed=frame_seed)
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
