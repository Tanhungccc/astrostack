"""Slice 2 registration gates: registration truth (G1), canary survival, GPU parity.

Pins the EXISTING registration path (``stack_fits`` with
``--register-grbg`` / ``registration_model="translation"`` on synthetic CFA
frames, device cpu) to measurable gates (per RESEARCH_FIRST_STEP_BUILD.md +
RISK_AUDIT_FIRST_STEP.md, slice 2):

- G1  recovered per-frame shifts within 0.05 px of ground truth over 30
       synthetic frames, INCLUDING the large 60 px drift case (regression
       for the 2026-11-05 highpass clip-bug class: (0,0) on 60 px drift).
       The CPU translation path uses the hierarchical estimator
       (``estimate_translation_hierarchical``, stack_fits' translation
       default; header ``REGMETH=PHASE``).
- Canary survival: 30-frame synthetic canary with known faint stars (reuse
       ``frames.py`` star table) — stacked star flux at known positions is
       preserved (>= 99% within tolerance): no registration smear.
- GPU parity: when the GPU is idle, CPU vs CUDA registration estimates on
       the same synthetic frames agree within 0.12 px; if busy, the test is
       skipped and marked UNTESTED in the docs (run strictly sequentially).
- Determinism: two identical runs -> identical estimates (and byte-identical
       FITS data).
- Module wall clock < 30 s (CPU, py -3.13).

Fixture notes: shifted frames are generated with
``tests/synth/frames.py::write_registration_lights`` (bai) — the
green-superpixel plane the estimator sees is an EXACT translate of the
reference, so the measured error isolate the registration pipeline, not the
generator's sampling phase.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.fits_stack import stack_fits
from tests.synth import frames as fx

WALL_CLOCK_BUDGET_S = 30.0
SHAPE = (512, 512)
N_FRAMES = 30
SHIFT_ERR_PX_TOL = 0.05
CANARY_MIN_RATIO = 0.99
CANARY_MAX_RATIO = 1.02
GPU_PARITY_TOL_PX = 0.12
GPU_PARITY_SIZE = 1024
GPU_PARITY_FRAMES = 12


@pytest.fixture(scope="module", autouse=True)
def _module_wall_clock() -> dict:
    """Module-scoped wall clock: first test in this module to last."""
    clock = {"start": time.perf_counter()}
    yield clock


@pytest.fixture(scope="module")
def workdir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("slice2_registration")


@pytest.fixture(scope="module")
def reg_truth() -> dict:
    return fx.registration_truth()


@pytest.fixture(scope="module")
def canary_truth() -> dict:
    return fx.canary_truth()


def run_stack(lights: list[Path], output: Path) -> Path:
    """Invoke the EXISTING out-of-core registered stack (slice-2 pinned cfg)."""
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
        register_grbg=True,
        cfa_pattern=None,
        registration_model="translation",
        combine="mean",
        reject_saturated=False,
        warm_fraction=0.0,
        cfa_split=False,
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


def read_registrations(path: Path) -> dict[int, dict[str, float]]:
    """Parse per-frame REG history cards -> {index: {dx, dy, response}}.

    The estimate is recorded in registration (green-superpixel) units; the
    full-resolution ground truth is the frame's shift / 2.
    """
    header = fits.getheader(path)
    out: dict[int, dict[str, float]] = {}
    for card in header.get("HISTORY", []):
        if not card.startswith("REG "):
            continue
        parts = card.split()
        index = int(parts[1])
        fields = {}
        for token in parts[2:]:
            key, value = token.split("=", 1)
            if key in ("dx", "dy", "response"):
                fields[key] = float(value)
        if fields:
            out[index] = fields  # map0/map1 lines carry no dx/dy/response
    return out


def data_sha256(path: Path) -> str:
    data = fits.getdata(path)
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def shift_error_px(estimate: dict[str, float], truth: tuple[float, float]) -> float:
    """Full-resolution error: estimate is in superpixel units (x2)."""
    return math.hypot(2.0 * estimate["dx"] - truth[0], 2.0 * estimate["dy"] - truth[1])


# ---------------------------------------------------------------------------
# Module-level fixtures: the 30-frame synthetic canary sets
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def g1_lights(workdir: Path, reg_truth: dict) -> tuple[list[Path], list[tuple[float, float]]]:
    """30 shifted noisy registration frames + ground-truth shifts."""
    shifts = fx.make_frame_shifts(N_FRAMES, max_drift=8.0)
    paths = fx.write_registration_lights(
        workdir / "g1_lights",
        N_FRAMES,
        SHAPE,
        reg_truth,
        mode="noisy",
        pattern="GRBG",
        shifts=shifts,
    )
    return paths, shifts


@pytest.fixture(scope="module")
def canary_lights(workdir: Path, canary_truth: dict) -> tuple[list[Path], list[tuple[float, float]]]:
    """30 shifted noise-free canary frames (faint stars) + truth shifts."""
    shifts = fx.make_frame_shifts(N_FRAMES, max_drift=8.0)
    paths = fx.write_registration_lights(
        workdir / "canary_lights",
        N_FRAMES,
        SHAPE,
        canary_truth,
        mode="exact-int",
        pattern="GRBG",
        shifts=shifts,
    )
    return paths, shifts


@pytest.fixture(scope="module")
def g1_stack(tmp_path_factory: pytest.TempPathFactory, g1_lights) -> Path:
    """The 30-frame registered stack (shared by G1 and determinism)."""
    paths, _ = g1_lights
    out = tmp_path_factory.mktemp("slice2_g1") / "g1_stack.fits"
    return run_stack(paths, out)


def full_coverage_region(shifts: list[tuple[float, float]], n: int = SHAPE[0]):
    """Output rectangle covered by every frame (all shifts fully sampled)."""
    x0 = int(math.ceil(max(-dx for dx, _ in shifts)))
    y0 = int(math.ceil(max(-dy for _, dy in shifts)))
    x1 = int(math.floor(min(n - dx for dx, _ in shifts)))
    y1 = int(math.floor(min(n - dy for _, dy in shifts)))
    return x0, y0, x1, y1


# ---------------------------------------------------------------------------
# G1 — registration truth
# ---------------------------------------------------------------------------

def test_g1_registration_truth_under_005px(g1_lights, g1_stack: Path) -> None:
    _, shifts = g1_lights
    out = g1_stack

    header = fits.getheader(out)
    assert header["REGMETH"] == "PHASE"
    assert header["REGMODEL"] == "TRANSLATION"
    registered = read_registrations(out)
    assert len(registered) == N_FRAMES
    assert registered[0]["dx"] == 0.0 and registered[0]["dy"] == 0.0

    errors: list[float] = []
    large_index = max(range(len(shifts)), key=lambda i: abs(shifts[i][0]))
    for index in range(1, N_FRAMES):
        err = shift_error_px(registered[index], shifts[index])
        errors.append(err)
        assert err < SHIFT_ERR_PX_TOL, (
            f"frame {index}: recovered shift {registered[index]['dx'] * 2:.4f},"
            f"{registered[index]['dy'] * 2:.4f} vs truth {shifts[index]} "
            f"(error {err:.4f} px)"
        )
    # The large-drift frame must be recovered (regression for the clip-bug
    # class that returned a 0,0 estimate on 60 px drift).
    assert abs(shifts[large_index][0]) == 60.0
    large_err = shift_error_px(registered[large_index], shifts[large_index])
    assert large_err < SHIFT_ERR_PX_TOL
    assert not (registered[large_index]["dx"] == 0.0 and registered[large_index]["dy"] == 0.0)

    print(f"\nG1: 30-frame shift error mean={np.mean(errors):.4f} px, "
          f"max={max(errors):.4f} px, large-drift (60 px) error={large_err:.4f} px")


def test_g1_canary_survival_flux_preserved(tmp_path: Path, canary_lights, canary_truth) -> None:
    """Registered stack preserves flux at every known faint-star position."""
    paths, shifts = canary_lights
    out = run_stack(paths, tmp_path / "canary_stack.fits")
    stack = np.asarray(fits.getdata(out), dtype=np.float64)
    assert stack.shape == (3, *SHAPE)
    luminance = stack.mean(axis=0)

    x0, y0, x1, y1 = full_coverage_region(shifts)
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    ratios = []
    for cx, cy, flux in canary_truth["stars"]:
        assert x0 + 12 <= cx <= x1 - 12 and y0 + 12 <= cy <= y1 - 12, (
            f"canary star {(cx, cy)} must sit inside the full-coverage region"
        )
        core = (xx - cx) ** 2 + (yy - cy) ** 2 <= 25.0
        recovered = float(luminance[core].sum())
        expected = flux + canary_truth["sky_level"] * float(core.sum())
        ratio = recovered / expected
        ratios.append(ratio)
        assert CANARY_MIN_RATIO <= ratio <= CANARY_MAX_RATIO, (
            f"star ({cx:.1f},{cy:.1f}) flux {flux:.0f}: recovered {ratio:.4f} "
            f"of expected (smear loss)"
        )
    print(f"\nCanary: {len(ratios)} faint stars, flux ratio mean={np.mean(ratios):.4f}, "
          f"min={min(ratios):.4f}")


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_registration_determinism_identical_estimates(tmp_path: Path, g1_lights, g1_stack: Path) -> None:
    paths, _ = g1_lights
    out_a = g1_stack
    out_b = run_stack(paths, tmp_path / "det_b.fits")
    reg_a = read_registrations(out_a)
    reg_b = read_registrations(out_b)
    assert list(reg_a) == list(reg_b)
    for index in reg_a:
        assert reg_a[index] == reg_b[index], f"frame {index} estimates differ"
    assert data_sha256(out_a) == data_sha256(out_b)


# ---------------------------------------------------------------------------
# GPU parity (idle GPU only)
# ---------------------------------------------------------------------------

def _gpu_idle() -> tuple[bool, str]:
    """(idle, reason): compute apps empty and utilization < 5%."""
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        compute = [line.strip() for line in apps.stdout.splitlines() if line.strip()]
        if compute:
            return False, f"GPU compute processes active: {compute}"
        util = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        text = util.stdout.strip().splitlines()
        if not text:
            return False, "nvidia-smi utilization query returned no data"
        percent = int(text[0].strip().rstrip("%"))
        if percent >= 5:
            return False, f"GPU utilization {percent}% >= 5%"
        return True, ""
    except Exception as exc:
        return False, f"nvidia-smi unavailable ({exc})"


def test_gpu_parity_cpu_vs_cuda(tmp_path: Path, reg_truth: dict) -> None:
    idle, reason = _gpu_idle()
    if not idle:
        pytest.skip(f"GPU busy or unavailable ({reason}) — parity UNTESTED")
    try:
        from astrostack.gpu.registration_gpu import (
            phase_translation_batch,
            prepare_registration_luminance,
        )
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"GPU stack unavailable ({exc}) — parity UNTESTED")

    from astrostack.cfa import (
        convert_pattern_to_grbg,
        estimate_translation_hierarchical,
        grbg_green_superpixels,
    )
    from astrostack.cosmetic import cosmetic_correction

    shifts = fx.make_frame_shifts(GPU_PARITY_FRAMES, max_drift=4.0)
    paths = fx.write_registration_lights(
        tmp_path / "parity",
        GPU_PARITY_FRAMES,
        (GPU_PARITY_SIZE, GPU_PARITY_SIZE),
        reg_truth,
        mode="noisy",
        pattern="GRBG",
        shifts=shifts,
    )
    mosaics = [np.asarray(fits.getdata(p), dtype=np.float32) for p in paths]

    def green(mosaic: np.ndarray) -> np.ndarray:
        mosaic = convert_pattern_to_grbg(mosaic, "GRBG")
        mosaic, _ = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=0.0)
        return grbg_green_superpixels(mosaic)

    greens = [green(m) for m in mosaics]
    reference = greens[0]
    cpu = [estimate_translation_hierarchical(reference, g) for g in greens[1:]]

    luminance = prepare_registration_luminance(mosaics, patterns=["GRBG"] * len(mosaics))
    gpu = phase_translation_batch(luminance[0], luminance[1:])

    worst = 0.0
    for index, (c_est, (g_dx, g_dy, _response)) in enumerate(zip(cpu, gpu), start=1):
        delta = max(abs(c_est.dx - g_dx), abs(c_est.dy - g_dy))
        worst = max(worst, delta)
        assert delta < GPU_PARITY_TOL_PX, (
            f"frame {index}: CPU ({c_est.dx:.4f},{c_est.dy:.4f}) vs "
            f"CUDA ({g_dx:.4f},{g_dy:.4f}) delta {delta:.4f} px"
        )
    print(f"\nGPU parity: CPU vs CUDA worst |delta| = {worst:.4f} px "
          f"(tol {GPU_PARITY_TOL_PX}) on {GPU_PARITY_FRAMES - 1} frames")


# ---------------------------------------------------------------------------
# G5 — module wall clock
# ---------------------------------------------------------------------------

def test_module_wall_clock_under_30s(_module_wall_clock: dict) -> None:
    elapsed = time.perf_counter() - _module_wall_clock["start"]
    assert elapsed < WALL_CLOCK_BUDGET_S
