"""Slice 3 gates: normalize (--normalize addscale) + combine (weighted /
opt_wmean) on the golden-master corridor.

Pins the step-0 normalize/combine slice of the stacking pipeline against
deterministic synthetic fixtures (tests/synth/frames.py variation mode):

- N1  normalize addscale + mean combine recovers the reference frame's sky
       level within 2% and per-star flux within 5% (frames carry known
       per-frame scale/offset variation; the unnormalized control is
       measurably off, so the gate discriminates).
- N2  same on CFA (GRBG, cfa_split): R/G/B sky planes equal within 1 ADU
       (no color cast) and match the reference within 2%.
- W1  weighted combine with known inverse-variance weights (via
       --quality-from): combined sky matches the analytic weighted mean
       within 2% and combined per-pixel noise matches 1/sqrt(sum 1/sigma_i^2)
       within 2%.
- O1  opt_wmean on clean synthetic stays within 2% (sky) / 5% (flux) of
       truth and equals the plain mean within tolerance.
- D1  determinism: two identical normalize+mean runs -> identical FITS
       data sha256.
- G5  whole module wall time < 30 s CPU (py -3.13).

All stack runs pin the slice-1 deterministic configuration: device="cpu",
workers=1, tile_mb=16, virtual_dither=False, no calibration, no
registration, no rejection.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.fits_stack import stack_fits
from tests.synth import frames as fx

WALL_CLOCK_BUDGET_S = 30.0
SHAPE = (512, 512)
N_LIGHTS = 16
APERTURE_R = 8.0
ANNULUS = (8.0, 14.0)


@pytest.fixture(scope="module", autouse=True)
def _module_wall_clock() -> dict:
    """Module-scoped wall clock: first test in this module to last."""
    clock = {"start": time.perf_counter()}
    yield clock


@pytest.fixture(scope="module")
def truth() -> dict:
    return fx.default_truth()


def run_stack(
    lights: list[Path],
    output: Path,
    *,
    combine: str = "mean",
    normalize: str = "none",
    quality_from: Path | None = None,
    opt_gain: float = 1.0,
    opt_rn: float = 0.0,
    cfa_split: bool = False,
) -> Path:
    """Invoke the EXISTING out-of-core stack with the slice-1 pinned config."""
    stack_fits(
        lights,
        output,
        device="cpu",
        workers=1,
        tile_mb=16,
        bias_path=None,
        dark_path=None,
        flat_path=None,
        dark_bias_subtracted=False,
        register_grbg=False,
        cfa_pattern=None,
        registration_model="translation",
        combine=combine,
        reject_saturated=False,
        warm_fraction=0.0,
        cfa_split=cfa_split,
        normalize=normalize,
        auto_weight=False,
        allow_method_fallback=False,
        rejection_map=None,
        drizzle=False,
        overwrite=True,
        resume=False,
        virtual_dither=False,
        quality_from=quality_from,
        opt_wmean_gain=opt_gain,
        opt_wmean_bias=0.0,
        opt_wmean_read_noise=opt_rn,
    )
    return output


def data_sha256(path: Path) -> str:
    # Hash exactly the bytes on disk (FITS data is big-endian float32).
    data = fits.getdata(path)
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def read_stack(path: Path) -> np.ndarray:
    """Read a stack as native-endian float32 (FITS on disk is big-endian)."""
    return np.asarray(fits.getdata(path), dtype=np.float32)


def star_fluxes(
    stack: np.ndarray,
    truth: dict,
    *,
    r: float = APERTURE_R,
    annulus: tuple[float, float] = ANNULUS,
) -> tuple[np.ndarray, np.ndarray]:
    """Aperture flux per star minus a local annulus pedestal.

    Returns ``(measured, truth_flux)`` arrays aligned with ``truth["stars"]``.
    The annulus pedestal (not the global sky median) is used so the helper
    is exact even under a sky gradient.
    """
    h, w = stack.shape[-2:]
    y, x = np.mgrid[0:h, 0:w]
    measured: list[float] = []
    for cx, cy, _ in truth["stars"]:
        r2 = (x - cx) ** 2 + (y - cy) ** 2
        disk = r2 <= r * r
        ann = (r2 >= annulus[0] ** 2) & (r2 <= annulus[1] ** 2)
        pedestal = float(np.median(stack[ann]))
        measured.append(float(stack[disk].sum()) - pedestal * int(disk.sum()))
    truth_flux = np.asarray([f for _, _, f in truth["stars"]], dtype=np.float64)
    return np.asarray(measured, dtype=np.float64), truth_flux


def assert_sky(stack: np.ndarray, truth: dict, *, rel: float = 0.02) -> None:
    sky = fx.stack_sky_level(stack, truth)
    assert sky == pytest.approx(truth["sky_level"], rel=rel)


def assert_star_fluxes(
    stack: np.ndarray, truth: dict, *, tol: float = 0.05
) -> None:
    measured, truth_flux = star_fluxes(stack, truth)
    rel = (measured - truth_flux) / truth_flux
    assert np.all(np.abs(rel) < tol), (
        f"star flux outside {tol:.0%}: {rel}"
    )


# ---------------------------------------------------------------------------
# N1 — normalize addscale + mean combine
# ---------------------------------------------------------------------------

def test_normalize_addscale_recovers_reference_level_and_fluxes(
    tmp_path: Path,
) -> None:
    """Per-frame scale/offset variation is undone by --normalize addscale:
    sky returns to the reference frame's level (within 2%) and per-star
    flux to truth (within 5%).  The unnormalized control is off by > 2%
    (the gate discriminates)."""
    truth = fx.registration_truth()
    lights, variation = fx.write_variable_lights(
        tmp_path / "lights", N_LIGHTS, SHAPE, truth, mode="noisy", prefix="nm"
    )
    assert variation["scales"][0] == 1.0 and variation["offsets"][0] == 0.0

    normalized = read_stack(run_stack(lights, tmp_path / "norm.fits", normalize="addscale"))
    assert_sky(normalized, truth, rel=0.02)
    assert_star_fluxes(normalized, truth, tol=0.05)

    # Negative control: without normalize the asymmetric variation biases the
    # stack sky by ~8% (mean scale ~1.05 + mean offset ~60 ADU).
    raw = read_stack(run_stack(lights, tmp_path / "raw.fits"))
    raw_sky = fx.stack_sky_level(raw, truth)
    assert abs(raw_sky - truth["sky_level"]) / truth["sky_level"] > 0.02


# ---------------------------------------------------------------------------
# N2 — normalize addscale on CFA (no color cast)
# ---------------------------------------------------------------------------

def test_normalize_addscale_cfa_no_color_cast(tmp_path: Path, truth: dict) -> None:
    """CFA (GRBG) mosaics carry the same global scale/offset variation;
    after normalize + mean combine the debayered R/G/B sky planes are equal
    within 1 ADU and each matches the reference within 2%."""
    lights, _ = fx.write_variable_lights(
        tmp_path / "cfa",
        N_LIGHTS,
        SHAPE,
        truth,
        mode="noisy",
        pattern="GRBG",
        prefix="cf",
    )
    out = run_stack(
        lights, tmp_path / "cfa_norm.fits", normalize="addscale", cfa_split=True
    )
    stacked = read_stack(out)
    assert stacked.shape == (3, SHAPE[0] // 2, SHAPE[1] // 2)

    planes = fx.plane_sky_levels(stacked, truth)
    assert max(planes) - min(planes) < 1.0
    for level in planes:
        assert level == pytest.approx(truth["sky_level"], rel=0.02)


# ---------------------------------------------------------------------------
# W1 — weighted combine with known inverse-variance weights
# ---------------------------------------------------------------------------

def test_weighted_combine_inverse_variance_snr(tmp_path: Path, truth: dict) -> None:
    """Known per-frame inverse-variance weights: the combined sky matches the
    analytic weighted mean within 2% and the combined per-pixel noise
    matches 1/sqrt(sum 1/sigma_i^2) within 2% (SNR = signal/noise matches
    the optimal weighted expectation)."""
    sky = truth["sky_level"]
    lights, variation = fx.write_variable_lights(
        tmp_path / "lights", N_LIGHTS, SHAPE, truth, mode="noisy", prefix="wt"
    )
    frame_variance = (
        truth["gain"] * (sky * variation["scales"] + variation["offsets"])
        + truth["read_noise"] ** 2
    )
    weights = 1.0 / frame_variance
    scores = tmp_path / "scores.json"
    scores.write_text(
        json.dumps([float(w) for w in weights]), encoding="utf-8"
    )

    out = run_stack(
        lights, tmp_path / "weighted.fits", combine="weighted", quality_from=scores
    )
    assert fits.getheader(out)["WHTSRC"] == "FILE"

    stacked = read_stack(out)
    mask = fx.sky_mask(SHAPE, truth)
    sky_pixels = stacked[mask]
    expected_sky = float(np.sum(weights * (sky * variation["scales"] + variation["offsets"])) / np.sum(weights))
    expected_std = float(np.sqrt(1.0 / np.sum(weights)))

    measured_sky = float(np.median(sky_pixels))
    measured_std = float(np.std(sky_pixels))
    assert measured_sky == pytest.approx(expected_sky, rel=0.02)
    assert measured_std == pytest.approx(expected_std, rel=0.02)


# ---------------------------------------------------------------------------
# O1 — opt_wmean on clean synthetic
# ---------------------------------------------------------------------------

def test_opt_wmean_matches_truth_on_clean_synthetic(tmp_path: Path) -> None:
    """opt_wmean over unvaried clean frames is the winsorized mean: it must
    equal the analytic winsorized mean (per-pixel median/MAD, clamp beyond
    +/- kappa * 1.4826 * MAD, then mean — weights are identical across
    frames, so they cancel) within 1e-4, and stay within 2% (sky) / 5%
    (flux) of truth."""
    truth = fx.registration_truth()
    lights = fx.write_lights(
        tmp_path / "lights", N_LIGHTS, SHAPE, truth, mode="noisy", prefix="op"
    )
    opt = read_stack(
        run_stack(
            lights,
            tmp_path / "opt.fits",
            combine="opt_wmean",
            opt_gain=truth["gain"],
            opt_rn=truth["read_noise"],
        )
    )
    assert_sky(opt, truth, rel=0.02)
    assert_star_fluxes(opt, truth, tol=0.05)

    # Analytic expectation: winsorize per pixel over the frame axis, then
    # mean (opt_wmean weights are pixel-constant across frames -> cancel).
    frames = np.stack(
        [np.asarray(fits.getdata(p), dtype=np.float32) for p in lights]
    )
    with np.errstate(invalid="ignore"):
        median = np.nanmedian(frames, axis=0)
        scale = 1.4826 * np.nanmedian(np.abs(frames - median), axis=0)
        clipped = np.clip(frames, median - 4.0 * scale, median + 4.0 * scale)
    expected = np.nanmean(clipped, axis=0).astype(np.float32)
    np.testing.assert_allclose(opt, expected, rtol=1e-4, atol=1e-3)


# ---------------------------------------------------------------------------
# D1 — determinism
# ---------------------------------------------------------------------------

def test_determinism_sha256_identical_normalize_addscale(tmp_path: Path) -> None:
    """Two consecutive identical normalize+mean runs -> byte-identical FITS
    data."""
    truth = fx.registration_truth()
    lights, _ = fx.write_variable_lights(
        tmp_path / "lights", N_LIGHTS, SHAPE, truth, mode="noisy", prefix="dt"
    )
    out1 = run_stack(lights, tmp_path / "det_a.fits", normalize="addscale")
    out2 = run_stack(lights, tmp_path / "det_b.fits", normalize="addscale")
    assert data_sha256(out1) == data_sha256(out2)


# ---------------------------------------------------------------------------
# G5 — module wall clock
# ---------------------------------------------------------------------------

def test_module_wall_clock_under_30s(_module_wall_clock: dict) -> None:
    elapsed = time.perf_counter() - _module_wall_clock["start"]
    assert elapsed < WALL_CLOCK_BUDGET_S
