"""Slice 1 golden-master corridor: data model + calibration + trivial combine + preview.

Pins the step-0 vertical slice of the stacking pipeline (docs/12_TEST_PLAN.md
steps 0-2) against deterministic synthetic fixtures (tests/synth/frames.py):

- G2  stacked sky matches analytic expectation within 2% RMS; no color cast
       (channel means equal within tolerance) for CFA.
- G3  sha256 of the output FITS data is byte-identical across two identical runs.
- G4  output header provenance reflects the masters actually used and matches
       the invoked parameters.
- G5  whole module wall time < 30 s on CPU (py -3.13).
- Calibration full chain: master-calibrated stack vs uncalibrated differs
       correctly; flat fielding restores a known gradient to flat.

Out of scope by design: registration (register_grbg=False), sentinel,
rejection maps, drizzle, GPU, sigma-clip, normalize (no-op "none").

All stack runs pin a deterministic configuration: device="cpu", workers=1
(serial -> stable accumulation order), tile_mb=16, combine="mean",
virtual_dither=False, dark_bias_subtracted=False (dark masters here are
bias-inclusive).
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.fits_stack import stack_fits
from tests.synth import frames as fx

WALL_CLOCK_BUDGET_S = 30.0
SHAPE = (512, 512)
N_LIGHTS = 8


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
    bias: Path | None = None,
    dark: Path | None = None,
    flat: Path | None = None,
    cfa_split: bool = False,
) -> Path:
    """Invoke the EXISTING out-of-core stack with the slice-1 pinned config."""
    stack_fits(
        lights,
        output,
        device="cpu",
        workers=1,
        tile_mb=16,
        bias_path=bias,
        dark_path=dark,
        flat_path=flat,
        dark_bias_subtracted=False,
        register_grbg=False,
        cfa_pattern=None,
        registration_model="translation",
        combine="mean",
        reject_saturated=False,
        warm_fraction=0.0,
        cfa_split=cfa_split,
        normalize="none",
        auto_weight=False,
        allow_method_fallback=False,
        rejection_map=None,
        drizzle=False,
        overwrite=True,
        resume=False,
        virtual_dither=False,
    )
    return output


def data_sha256(path: Path) -> str:
    # Hash exactly the bytes on disk (FITS data is big-endian float32).
    data = fits.getdata(path)
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def read_stack(path: Path) -> np.ndarray:
    """Read a stack as native-endian float32 (FITS on disk is big-endian)."""
    return np.asarray(fits.getdata(path), dtype=np.float32)


def _cfa_masters(tmp_path: Path):
    """Bias-inclusive dark + constant flat (no gradient) for the CFA run."""
    bias = fx.write_bias_master(tmp_path / "bias.fits", SHAPE, pattern="GRBG")
    dark, dark_layer = fx.write_dark_master(
        tmp_path / "dark.fits", SHAPE, pattern="GRBG"
    )
    flat, flat_corr = fx.write_flat_master(
        tmp_path / "flat.fits", SHAPE, pattern="GRBG", gradient=0.0
    )
    # Bias-inclusive dark array (what the pipeline subtracts) and the flat
    # correction (what it normalizes by).
    bias_arr = np.asarray(fits.getdata(bias), dtype=np.float32)
    dark_arr = bias_arr + dark_layer
    return bias, dark, flat, flat_corr, dark_arr


def _cfa_calib(bias: Path, dark_arr: np.ndarray, flat_corr: np.ndarray) -> dict:
    flat_mean = float(np.mean(flat_corr[flat_corr > 0]))
    return {
        "bias": np.asarray(fits.getdata(bias), dtype=np.float32),
        "dark": dark_arr,
        "flat_corrected": flat_corr,
        "flat_mean": flat_mean,
    }


def _mono_calib(tmp_path: Path, *, gradient: float, seed: int):
    bias = fx.write_bias_master(tmp_path / "bias.fits", SHAPE, seed=seed)
    dark, dark_layer = fx.write_dark_master(
        tmp_path / "dark.fits", SHAPE, seed=seed
    )
    flat, flat_corr = fx.write_flat_master(
        tmp_path / "flat.fits", SHAPE, seed=seed, gradient=gradient
    )
    bias_arr = np.asarray(fits.getdata(bias), dtype=np.float32)
    dark_arr = bias_arr + dark_layer
    flat_mean = float(np.mean(flat_corr[flat_corr > 0]))
    return bias, dark, flat, dark_arr, flat_corr, flat_mean


# ---------------------------------------------------------------------------
# G2 — combine correctness
# ---------------------------------------------------------------------------

def test_g2_mono_exact_int_stack_equals_scene_bits(tmp_path: Path, truth: dict) -> None:
    """No-noise integer arithmetic: the mean of identical frames is the scene,
    exactly (float32 bit-exact), on the sky region and at every star core."""
    lights = fx.write_lights(
        tmp_path / "exact", 3, SHAPE, truth, mode="exact-int", prefix="ex"
    )
    out = run_stack(lights, tmp_path / "exact_stack.fits")
    stacked = read_stack(out)
    assert stacked.shape == SHAPE
    assert stacked.dtype == np.float32

    scene = fx._scene_image(SHAPE, truth, noisy=False, seed=0)
    np.testing.assert_array_equal(stacked, scene)

    sky = fx.stack_sky_level(stacked, truth)
    assert sky == pytest.approx(truth["sky_level"], abs=1e-3)
    for cx, cy, flux in truth["stars"]:
        yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
        core = (xx - cx) ** 2 + (yy - cy) ** 2 <= 9.0
        assert np.max(stacked[core]) >= truth["sky_level"] + 0.015 * flux


def test_g2_cfa_com_cast_and_sky(tmp_path: Path, truth: dict) -> None:
    """No color cast after debayer: R/G/B sky planes equal within 1 ADU, and
    each matches the analytic sky within 2% (full master calibration)."""
    bias, dark, flat, flat_corr, dark_arr = _cfa_masters(tmp_path)
    calib = _cfa_calib(bias, dark_arr, flat_corr)
    lights = fx.write_lights(
        tmp_path / "cfa",
        N_LIGHTS,
        SHAPE,
        truth,
        mode="noisy",
        pattern="GRBG",
        calib=calib,
        prefix="cf",
    )
    out = run_stack(lights, tmp_path / "cfa_stack.fits", bias=bias, dark=dark, flat=flat, cfa_split=True)
    stacked = read_stack(out)
    assert stacked.shape == (3, SHAPE[0] // 2, SHAPE[1] // 2)

    planes = fx.plane_sky_levels(stacked, truth)
    assert max(planes) - min(planes) < 1.0
    for level in planes:
        assert level == pytest.approx(truth["sky_level"], rel=0.02)


# ---------------------------------------------------------------------------
# G3 — determinism
# ---------------------------------------------------------------------------

def test_g3_deterministic_shas256_identical(tmp_path: Path, truth: dict) -> None:
    """Two consecutive identical runs -> byte-identical FITS data."""
    lights = fx.write_lights(
        tmp_path / "det", N_LIGHTS, SHAPE, truth, mode="noisy", prefix="dt"
    )
    out1 = run_stack(lights, tmp_path / "det_a.fits")
    out2 = run_stack(lights, tmp_path / "det_b.fits")
    assert data_sha256(out1) == data_sha256(out2)


# ---------------------------------------------------------------------------
# G4 — provenance header
# ---------------------------------------------------------------------------

def test_g4_provenance_reflects_masters_and_params(tmp_path: Path, truth: dict) -> None:
    bias, dark, flat, flat_corr, dark_arr = _cfa_masters(tmp_path)
    calib = _cfa_calib(bias, dark_arr, flat_corr)
    lights = fx.write_lights(
        tmp_path / "prov",
        N_LIGHTS,
        SHAPE,
        truth,
        mode="noisy",
        pattern="GRBG",
        calib=calib,
        prefix="pv",
    )
    calibrated = run_stack(
        lights, tmp_path / "prov_cal.fits", bias=bias, dark=dark, flat=flat, cfa_split=True
    )
    mono_lights = fx.write_lights(
        tmp_path / "prov_mono",
        N_LIGHTS,
        SHAPE,
        truth,
        mode="noisy",
        prefix="pm",
    )
    raw = run_stack(mono_lights, tmp_path / "prov_raw.fits")

    with fits.open(calibrated) as hdul:
        h = hdul[0].header
        assert h["NSTACK"] == N_LIGHTS
        assert h["NFRAMES"] == N_LIGHTS
        assert h["NCOMBINE"] == N_LIGHTS
        assert h["STACKMTH"] == "MEAN"
        assert h["STACKDEV"] == "CPU"
        assert h["BIASCOR"] is True
        assert h["DARKCOR"] is True
        assert h["FLATCOR"] is True
        assert h["TOTALEXP"] == pytest.approx(N_LIGHTS * fx.EXPTIME)
        assert "REGMETH" not in h
        assert "REGMODEL" not in h
        assert "DRIZZLE" not in h
        assert "VDITHER" not in h
        assert "REJMAP" not in h
        assert h["CFASPLIT"] is True
        history = " ".join(" ".join(h.get("HISTORY") or []).split())
        assert "bias-inclusive, exposure-matched" in history
        assert "bias-corrected pixels" in history

    with fits.open(raw) as hdul:
        h = hdul[0].header
        assert h["BIASCOR"] is False
        assert h["DARKCOR"] is False
        assert h["FLATCOR"] is False


# ---------------------------------------------------------------------------
# Calibration full chain (P1-4 gate) — flat fielding restores a gradient
# ---------------------------------------------------------------------------

def test_calibration_full_chain_exact_math(tmp_path: Path) -> None:
    """Exact-int constant scene: the calibrated stack reproduces the scene
    precisely (bias/dark subtracted, flat gradient normalized away)."""
    sky_truth = fx.default_truth()
    sky_truth["stars"] = []
    sky_truth["sky_level"] = 1200.0

    bias, dark, flat, dark_arr, flat_corr, flat_mean = _mono_calib(
        tmp_path, gradient=0.25, seed=fx.DEFAULT_SEED
    )
    calib = {
        "bias": fits.getdata(bias),
        "dark": dark_arr,
        "flat_corrected": flat_corr,
        "flat_mean": flat_mean,
    }
    lights = fx.write_lights(
        tmp_path / "chain_exact",
        2,
        SHAPE,
        sky_truth,
        mode="exact-int",
        calib=calib,
        seed=fx.DEFAULT_SEED,
        prefix="ch",
    )
    out = run_stack(lights, tmp_path / "chain_exact.fits", bias=bias, dark=dark, flat=flat)
    stacked = read_stack(out)
    scene = fx._scene_image(SHAPE, sky_truth, noisy=False, seed=0)
    np.testing.assert_allclose(stacked, scene, rtol=1e-5, atol=1e-3)


def test_calibration_full_chain_gradient_restored(tmp_path: Path, truth: dict) -> None:
    """Noisy scene: calibrated stack flattens a known flat gradient (left/right
    sky ratio ~1, matching analytic expectation); the uncalibrated stack keeps
    the gradient (ratio matches the analytic raw model, far from 1)."""
    bias, dark, flat, dark_arr, flat_corr, flat_mean = _mono_calib(
        tmp_path, gradient=0.25, seed=fx.DEFAULT_SEED
    )
    calib = {
        "bias": fits.getdata(bias),
        "dark": dark_arr,
        "flat_corrected": flat_corr,
        "flat_mean": flat_mean,
    }
    lights = fx.write_lights(
        tmp_path / "chain_noisy",
        N_LIGHTS,
        SHAPE,
        truth,
        mode="noisy",
        calib=calib,
        seed=fx.DEFAULT_SEED,
        prefix="cn",
    )
    calibrated = run_stack(lights, tmp_path / "chain_cal.fits", bias=bias, dark=dark, flat=flat)
    raw = run_stack(lights, tmp_path / "chain_raw.fits")

    h, w = SHAPE
    mask = fx.sky_mask(SHAPE, truth)
    left = mask & (np.arange(w)[None, :] < w // 4)
    right = mask & (np.arange(w)[None, :] > 3 * w // 4)

    cal_left = float(np.median(read_stack(calibrated)[left]))
    cal_right = float(np.median(read_stack(calibrated)[right]))
    raw_left = float(np.median(read_stack(raw)[left]))
    raw_right = float(np.median(read_stack(raw)[right]))
    assert cal_left / cal_right == pytest.approx(1.0, rel=0.05)
    assert raw_left / raw_right < 0.85  # gradient clearly present uncalibrated
    assert raw_left / raw_right != pytest.approx(1.0, abs=0.1)

    # Analytic expectation for the raw stack from the known arrays.
    scene = fx._scene_image(SHAPE, truth, noisy=False, seed=0)
    raw_model = fx._simulate_raw_light(scene, bias=calib["bias"], dark=calib["dark"],
                                       flat_corrected=calib["flat_corrected"],
                                       flat_mean=calib["flat_mean"])
    exp_left = float(np.mean(raw_model[left]))
    exp_right = float(np.mean(raw_model[right]))
    assert raw_left / raw_right == pytest.approx(exp_left / exp_right, rel=0.02)

    # Calibrated sky is back on the analytic sky level.
    assert fx.stack_sky_level(read_stack(calibrated), truth) == pytest.approx(
        truth["sky_level"], rel=0.02
    )


# ---------------------------------------------------------------------------
# G5 — module wall clock
# ---------------------------------------------------------------------------

def test_g5_module_wall_clock_under_30s(_module_wall_clock: dict) -> None:
    elapsed = time.perf_counter() - _module_wall_clock["start"]
    assert elapsed < WALL_CLOCK_BUDGET_S
