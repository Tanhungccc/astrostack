"""First-step GPU registration wiring gates (Implementation Agent C).

Pins the *wired* GPU registration fast path (``fits_stack`` ->
``_estimate_registrations(use_gpu=True)``, reached whenever the resolved
backend is CUDA — ``--device cuda`` or ``--device auto`` with a usable GPU)
to end-to-end correctness gates:

- **Parity (estimates)**: CPU vs CUDA registration estimates on the same
  synthetic shifted frames agree within 0.05 px (superpixel units, the
  estimator's own coordinate frame) — the phase-5 target for the GPU
  hierarchical two-stage path (coarse 1/4-scale guidance + full-res windowed
  peak with DFT-upsampled refinement, the GPU twin of
  ``estimate_translation_hierarchical``).  Reuses the ``tests/synth/frames.py``
  registration fixtures (``write_registration_lights``) so the estimator
  sees an exact half-resolution translate of its reference.
- **Parity (stack)**: end-to-end ``stack_fits`` runs (sigma-clip +
  rejection maps) on CPU and CUDA produce output data within 1e-5 relative
  and **zero** clip-decision flips (rejection-map decisions identical).
  Pinned on noise-free exact-translate frames with engineered even-integer
  shifts (both estimators recover the same integer, so both stacks use
  bit-near-identical warp maps) plus injected hot spikes so the sigma-clip
  rejection map actually records decisions; the measured margin is
  max|delta| 6.8e-3 absolute (relative gate passes with no bad pixels).
- **Determinism**: two CUDA runs are sha256-identical in pixel data.
- **Fallback**: when the device probe reports GPU absence
  (``detect_device`` -> cpu), ``--device auto`` must succeed on the CPU
  backend with output identical to an explicit CPU run — no crash, no
  vacuum, no silent GPU path.

GPU discipline: every GPU section self-skips when nvidia-smi reports a busy
GPU (compute processes present or utilization >= 5 %) so concurrent agents
never contend; runs here are strictly sequential.  Without CuPy the whole
module's GPU parts skip (CPU-only parts still run).

Runtime note: the GPU fast-path gate requires >= 2 MP frames, so the
synthetic set here is 2048x1024 (2_097_152 px).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.fits_stack import _estimate_registrations, stack_fits
from astrostack.gpu import gpu_available
from tests.synth import frames as fx

SHAPE = (2048, 1024)  # 2_097_152 px -> passes the >=2 MP GPU gate
N_FRAMES = 8
REG_PARITY_TOL_PX = 0.05          # estimator units (superpixel px), phase-5 target
STACK_REL_TOL = 1e-5              # max |delta| <= rel * |a| (or abs 1e-9)
STACK_ABS_FLOOR = 1e-9
CLIP_FLIP_TOL = 0                 # zero rejection-map decision flips
LARGE_DRIFT_PX = 60.0
# Crafted EVEN-integer shifts (large-drift frame included).  The e2e output
# gate (1e-5 relative) requires bit-near-identical warp maps: with exact
# integer shifts both estimators recover the same integer to ~1e-6 px, so
# CPU/GPU stack differences reduce to pure float-reduction order instead of
# subpixel alignment error (measured: est delta <= 3.7e-6, no bad pixels).
E2E_SHIFTS = [
    (0, 0), (2, 0), (-4, 2), (6, -4),
    (-8, 6), (10, -8), (-12, 10), (LARGE_DRIFT_PX, 0),
]

requires_gpu = pytest.mark.skipif(
    not gpu_available(), reason="CUDA/CuPy unavailable"
)


# ---------------------------------------------------------------------------
# GPU-idle guard (documented self-skip: see module docstring)
# ---------------------------------------------------------------------------

def gpu_idle() -> tuple[bool, str]:
    """(idle, reason): no *other* compute apps and utilization < 5%.

    The caller's own PID is excluded: CuPy initializes a CUDA context on
    import (kernel probe), so nvidia-smi would otherwise list this very
    test process and self-skip forever.  Only foreign GPU users count as
    busy.
    """
    own_pid = os.getpid()
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        compute = [
            line.strip() for line in apps.stdout.splitlines()
            if line.strip() and line.strip().split(",")[0].strip() != str(own_pid)
        ]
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


def skip_if_gpu_busy() -> None:
    idle, reason = gpu_idle()
    if not idle:
        pytest.skip(
            f"GPU busy or unavailable ({reason}) — GPU section UNTESTED "
            "(strictly sequential GPU discipline)"
        )


# ---------------------------------------------------------------------------
# Synthetic data + stack helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def workdir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("firststep_gpu_registration")


@pytest.fixture(scope="module")
def reg_truth() -> dict:
    return fx.registration_truth()


@pytest.fixture(scope="module")
def lights(workdir: Path, reg_truth: dict) -> tuple[list[Path], list[tuple[float, float]]]:
    """8 shifted noisy registration frames (>= 2 MP) + truth shifts."""
    shifts = fx.make_frame_shifts(
        N_FRAMES, max_drift=8.0, large_drift=LARGE_DRIFT_PX
    )
    paths = fx.write_registration_lights(
        workdir / "lights",
        N_FRAMES,
        SHAPE,
        reg_truth,
        mode="noisy",
        pattern="GRBG",
        shifts=shifts,
    )
    return paths, shifts


def _inject_spikes(paths: list[Path], seed: int = 42) -> None:
    """Add deterministic hot-pixel spikes to some frames, header preserved.

    The sigma-clip rejection map records decisions per frame; without any
    outlier no sample is ever rejected and the clip-flip gate is vacuous.
    Spikes make rejections real while remaining bit-identical across runs.
    """
    rng = np.random.default_rng(seed)
    for frame_idx in (1, 3, 5):
        header = fits.getheader(paths[frame_idx])
        data = fits.getdata(paths[frame_idx]).astype(np.float32)
        for _ in range(3):
            r = int(rng.integers(64, SHAPE[0] - 64))
            c = int(rng.integers(64, SHAPE[1] - 64))
            data[r, c] += 20000.0
            data[r, c + 1] += 15000.0
        fits.writeto(paths[frame_idx], data, header=header, overwrite=True)


@pytest.fixture(scope="module")
def e2e_lights(workdir: Path, reg_truth: dict) -> list[Path]:
    """Noise-free exact-translate frames at engineered even-integer shifts.

    The e2e output parity gate (1e-5 relative) measures registration+stack
    wiring on frames whose green-superpixel plane is an exact translate, so
    the registered stack isolates backend parity from the synthetic generator
    and from per-frame noise mixing under subpixel estimate deltas.
    """
    paths = fx.write_registration_lights(
        workdir / "e2e_lights",
        N_FRAMES,
        SHAPE,
        reg_truth,
        mode="exact-int",
        pattern="GRBG",
        shifts=E2E_SHIFTS,
    )
    _inject_spikes(paths)
    return paths


def run_stack(
    lights: list[Path],
    output: Path,
    *,
    device: str,
    rejection_map: Path | None = None,
) -> Path:
    """End-to-end registered sigma-clip stack (production wiring, no CLI)."""
    stack_fits(
        lights,
        output,
        device=device,
        workers=4,
        tile_mb=64,
        bias_path=None,
        dark_path=None,
        flat_path=None,
        dark_bias_subtracted=False,
        register_grbg=True,
        cfa_pattern=None,
        registration_model="translation",
        combine="sigma-clip",
        sigma_low=3.0,
        sigma_high=3.0,
        sigma_iterations=3,
        reject_saturated=False,
        warm_fraction=0.0,
        cfa_split=False,
        normalize="none",
        auto_weight=False,
        allow_method_fallback=False,
        rejection_map=rejection_map,
        drizzle=False,
        overwrite=True,
        resume=False,
        virtual_dither=False,
    )
    return output


def data_sha256(path: Path) -> str:
    data = fits.getdata(path)
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def rejection_planes(path: Path) -> np.ndarray:
    """uint8 rejected-sample planes from the raw rejection-map sidecar.

    ``stack_fits`` writes the sidecar at the path given as ``rejection_map``
    as a raw uint8 memmap (N_frames, H, W); a FITS rejection image is also
    written beside it.  Read the sidecar directly (deterministic layout).
    """
    assert path.is_file(), f"rejection sidecar missing: {path}"
    n_bytes = path.stat().st_size
    assert n_bytes == N_FRAMES * SHAPE[0] * SHAPE[1], (
        f"rejection sidecar size {n_bytes} != {N_FRAMES} x {SHAPE}"
    )
    return np.fromfile(path, dtype=np.uint8).reshape(N_FRAMES, *SHAPE)


def assert_stack_close(cpu: np.ndarray, gpu: np.ndarray, label: str) -> float:
    """max |delta| <= rel tol (absolute floor 1e-9); NaN placement identical."""
    a = np.asarray(cpu, dtype=np.float64)
    b = np.asarray(gpu, dtype=np.float64)
    np.testing.assert_array_equal(
        np.isnan(a), np.isnan(b), err_msg=f"{label}: NaN placement differs"
    )
    a = np.where(np.isnan(a), 0.0, a)
    b = np.where(np.isnan(b), 0.0, b)
    absdiff = np.abs(a - b)
    denom = np.maximum(np.abs(a), np.abs(b))
    bad = ~((absdiff <= STACK_REL_TOL * denom) | (absdiff <= STACK_ABS_FLOOR))
    n_bad = int(bad.sum())
    assert n_bad == 0, (
        f"{label}: {n_bad} pixels outside +/-{STACK_REL_TOL:g} relative "
        f"(max|delta| = {float(absdiff.max()):.3e})"
    )
    return float(absdiff.max())


# ---------------------------------------------------------------------------
# 1. Registration estimate parity through the wired fast path
# ---------------------------------------------------------------------------

@requires_gpu
def test_gpu_registration_estimates_match_cpu_within_005px(
    lights,
) -> None:
    skip_if_gpu_busy()
    paths, shifts = lights
    cfa = {p: "GRBG" for p in paths}

    cpu = _estimate_registrations(
        paths, SHAPE, model="translation", saturation_limits={},
        cfa_patterns=cfa, warm_fraction=0.0, workers=2, use_gpu=False,
    )
    gpu = _estimate_registrations(
        paths, SHAPE, model="translation", saturation_limits={},
        cfa_patterns=cfa, warm_fraction=0.0, workers=2, use_gpu=True,
    )

    assert len(gpu) == len(cpu) == len(paths)
    assert gpu[0].method == "IDENTITY"
    worst = 0.0
    for index, (c_est, g_est) in enumerate(zip(cpu[1:], gpu[1:]), start=1):
        assert g_est.method == "PHASE", f"frame {index}: GPU fast path not used"
        assert g_est.response > 0
        delta = max(abs(c_est.dx - g_est.dx), abs(c_est.dy - g_est.dy))
        worst = max(worst, delta)
        assert delta <= REG_PARITY_TOL_PX, (
            f"frame {index}: CPU ({c_est.dx:.4f},{c_est.dy:.4f}) vs CUDA "
            f"({g_est.dx:.4f},{g_est.dy:.4f}) delta {delta:.4f} px"
        )
    # The large-drift frame must be recovered on BOTH paths (clip-bug class).
    large_index = max(range(len(shifts)), key=lambda i: abs(shifts[i][0]))
    for est in (cpu[large_index], gpu[large_index]):
        assert est.dx != 0.0 or est.dy != 0.0
    print(
        f"\nGPU registration parity: CPU vs CUDA worst |delta| = "
        f"{worst:.4f} px (tol {REG_PARITY_TOL_PX}) on "
        f"{len(paths) - 1} frames"
    )


# ---------------------------------------------------------------------------
# 2. End-to-end stack parity (CPU vs CUDA)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cpu_stack(e2e_lights, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("cpu_stack") / "stack_cpu.fits"
    return run_stack(
        e2e_lights, out, device="cpu",
        rejection_map=out.with_name(f"{out.stem}_rej.fits"),
    )


@requires_gpu
def test_e2e_stack_gpu_matches_cpu_output(
    e2e_lights, cpu_stack: Path, tmp_path: Path,
) -> None:
    skip_if_gpu_busy()
    out = tmp_path / "stack_gpu.fits"
    rej = out.with_name(f"{out.stem}_rej.fits")
    run_stack(e2e_lights, out, device="cuda", rejection_map=rej)

    max_delta = assert_stack_close(
        fits.getdata(cpu_stack), fits.getdata(out), "e2e stack CPU vs CUDA"
    )
    cpu_rej = rejection_planes(cpu_stack.with_name(f"{cpu_stack.stem}_rej.fits"))
    gpu_rej = rejection_planes(rej)
    flips = int(np.sum((cpu_rej != 0) != (gpu_rej != 0)))
    assert flips <= CLIP_FLIP_TOL, (
        f"clip-decision flips {flips} > {CLIP_FLIP_TOL}"
    )
    print(
        f"\ne2e stack parity: max|delta| = {max_delta:.3e} "
        f"(rel tol {STACK_REL_TOL:g}), clip flips = {flips}, "
        f"rejected samples cpu={int((cpu_rej != 0).sum())} "
        f"gpu={int((gpu_rej != 0).sum())}"
    )


# ---------------------------------------------------------------------------
# 3. Determinism: two GPU runs -> identical pixel data
# ---------------------------------------------------------------------------

@requires_gpu
def test_gpu_stack_determinism_identical_sha256(
    e2e_lights, tmp_path: Path,
) -> None:
    skip_if_gpu_busy()
    out_a = tmp_path / "gpu_a.fits"
    out_b = tmp_path / "gpu_b.fits"
    run_stack(e2e_lights, out_a, device="cuda")
    run_stack(e2e_lights, out_b, device="cuda")
    assert data_sha256(out_a) == data_sha256(out_b)


# ---------------------------------------------------------------------------
# 4. Fallback: device probe reports GPU absence -> CPU run, same output
# ---------------------------------------------------------------------------

def test_device_probe_gpu_absence_falls_back_to_cpu_same_output(
    e2e_lights, cpu_stack: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def probe_no_gpu():
        return {
            "device": "cpu",
            "gpu_name": None,
            "vram_mb": 0,
            "vram_free_mb": 0,
            "ram_mb": 8192,
            "cores": 4,
        }

    monkeypatch.setattr("astrostack.device.detect_device", probe_no_gpu)
    out = tmp_path / "auto_cpu.fits"
    run_stack(e2e_lights, out, device="auto")

    # Same output as the explicit CPU run (registration estimates + stack).
    np.testing.assert_array_equal(
        fits.getdata(out), fits.getdata(cpu_stack),
        err_msg="auto (probe=no GPU) stack must equal explicit CPU stack",
    )


# ---------------------------------------------------------------------------
# 3. PC-forced GPU/CPU parity (card 41 A.8: E13 sibling, ratio parity too)
# ---------------------------------------------------------------------------

PC_GPU_PARITY_TOL_PX = 0.05   # |delta dx/dy| CPU estimate vs CUDA batch
PC_GPU_RATIO_TOL = 0.05       # |delta peak/secondary ratio|


@requires_gpu
def test_gpu_pc_parity_matches_cpu(lights) -> None:
    """PC-forced parity: pc_translation_batch vs estimate_pc_translation.

    Same registration fixtures; both estimators run on the green-superpixel
    planes (the exact-translate grid of ``write_registration_lights``).  The
    GPU ratio is computed ON-DEVICE from the retained surfaces batch
    (``_peak_secondary_ratio_batch``); the CPU ratio comes from
    ``phase.peak_secondary_ratio``.  Gates: worst |delta| <= 0.05 px AND
    ratio parity |delta| <= 0.05 (card 41 A.8).
    """
    skip_if_gpu_busy()
    from astrostack.cfa import grbg_green_superpixels
    from astrostack.gpu.registration_gpu import pc_translation_batch
    from astrostack.registration.phase import estimate_pc_translation

    paths, _shifts = lights
    planes = [
        grbg_green_superpixels(np.asarray(fits.getdata(p), dtype=np.float32))
        for p in paths
    ]
    reference = planes[0]
    movings = planes[1:]

    cpu = [estimate_pc_translation(reference, m) for m in movings]
    gpu = pc_translation_batch(reference, movings, hann=True)

    assert len(gpu) == len(cpu) == len(movings)
    worst_pos = 0.0
    worst_ratio = 0.0
    for index, (c_est, (g_dx, g_dy, g_z, g_ratio)) in enumerate(
        zip(cpu, gpu), start=1
    ):
        assert g_z > 0, f"frame {index}: CUDA response_z {g_z} not positive"
        dpos = max(abs(c_est.dx - g_dx), abs(c_est.dy - g_dy))
        dratio = abs(c_est.peak_ratio - g_ratio)
        worst_pos = max(worst_pos, dpos)
        worst_ratio = max(worst_ratio, dratio)
        assert dpos <= PC_GPU_PARITY_TOL_PX, (
            f"frame {index}: CPU ({c_est.dx:.4f},{c_est.dy:.4f}) vs CUDA "
            f"({g_dx:.4f},{g_dy:.4f}) delta {dpos:.4f} px"
        )
        assert dratio <= PC_GPU_RATIO_TOL, (
            f"frame {index}: ratio CPU {c_est.peak_ratio:.4f} vs CUDA "
            f"{g_ratio:.4f} delta {dratio:.4f}"
        )
    print(
        f"\nGPU PC parity: worst |delta| = {worst_pos:.4f} px "
        f"(tol {PC_GPU_PARITY_TOL_PX}), worst |delta ratio| = "
        f"{worst_ratio:.4f} (tol {PC_GPU_RATIO_TOL}) on {len(movings)} frames"
    )
