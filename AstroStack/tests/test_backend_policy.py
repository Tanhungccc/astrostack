"""Adaptive backend policy + hierarchical translation registration tests."""

import numpy as np
import pytest

from astrostack import gpu as gpu_module
from astrostack.cfa import (
    estimate_translation,
    estimate_translation_hierarchical,
    _phase_shift,
    _phase_shift_fftw,
)
from astrostack.errors import StackError


# ---------------------------------------------------------------------------
# Adaptive backend policy
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _restore_adaptive_params():
    saved = gpu_module.set_adaptive_params()
    yield
    gpu_module.set_adaptive_params(
        crossover=saved["crossover"], enabled=saved["enabled"]
    )


def _patch_cupy(monkeypatch, available: bool):
    monkeypatch.setattr(gpu_module, "gpu_available", lambda: available)


def test_adaptive_backend_forced_cpu_wins_over_cupy(monkeypatch):
    _patch_cupy(monkeypatch, True)
    assert gpu_module.adaptive_backend((1920, 1080), mode="cpu") == "cpu"


def test_adaptive_backend_forced_cupy_requires_availability(monkeypatch):
    _patch_cupy(monkeypatch, False)
    assert gpu_module.adaptive_backend((1920, 1080), mode="cupy") == "cpu"
    _patch_cupy(monkeypatch, True)
    assert gpu_module.adaptive_backend((1920, 1080), mode="cupy") == "cupy"


def test_adaptive_backend_small_shape_uses_cpu(monkeypatch):
    _patch_cupy(monkeypatch, True)
    # 256x256 = 65536 elements << 4M crossover -> CPU despite GPU availability.
    assert gpu_module.adaptive_backend((256, 256)) == "cpu"


def test_adaptive_backend_large_shape_uses_cupy(monkeypatch):
    _patch_cupy(monkeypatch, True)
    # 1920x1080 = 2.07M < 4M crossover -> CPU at the default crossover.
    assert gpu_module.adaptive_backend((1920, 1080)) == "cpu"
    # 3840x2160 = 8.3M >= 4M -> cupy.
    assert gpu_module.adaptive_backend((3840, 2160)) == "cupy"


def test_adaptive_backend_cupy_unavailable_always_cpu(monkeypatch):
    _patch_cupy(monkeypatch, False)
    assert gpu_module.adaptive_backend((3840, 2160)) == "cpu"
    assert gpu_module.adaptive_backend((3840, 2160), mode="auto") == "cpu"


def test_adaptive_backend_env_override_gpu_disabled(monkeypatch):
    _patch_cupy(monkeypatch, True)
    monkeypatch.setenv("ASTROSTACK_GPU", "0")
    assert gpu_module.adaptive_backend((3840, 2160)) == "cpu"


def test_adaptive_backend_env_override_gpu_required(monkeypatch):
    _patch_cupy(monkeypatch, True)
    monkeypatch.setenv("ASTROSTACK_GPU", "1")
    assert gpu_module.adaptive_backend((10, 10)) == "cupy"


def test_set_adaptive_params_crossover_tunes_boundary(monkeypatch):
    _patch_cupy(monkeypatch, True)
    gpu_module.set_adaptive_params(crossover=1_000_000)
    assert gpu_module.adaptive_backend((1920, 1080)) == "cupy"
    gpu_module.set_adaptive_params(crossover=4_000_000)
    assert gpu_module.adaptive_backend((1920, 1080)) == "cpu"
    with pytest.raises(ValueError):
        gpu_module.set_adaptive_params(crossover=0)


def test_set_adaptive_params_disabled_picks_cupy_when_available(monkeypatch):
    _patch_cupy(monkeypatch, True)
    gpu_module.set_adaptive_params(enabled=False)
    assert gpu_module.adaptive_backend((256, 256)) == "cupy"
    _patch_cupy(monkeypatch, False)
    assert gpu_module.adaptive_backend((256, 256)) == "cpu"


def test_adaptive_backend_invalid_mode_raises(monkeypatch):
    _patch_cupy(monkeypatch, True)
    with pytest.raises(ValueError):
        gpu_module.adaptive_backend((64, 64), mode="quantum")


def test_recommend_threads(monkeypatch):
    assert isinstance(gpu_module.recommend_threads(), int)
    assert gpu_module.recommend_threads() >= 1
    monkeypatch.setenv("ASTROSTACK_THREADS", "3")
    assert gpu_module.recommend_threads() == 3


def test_backend_status_reports_adaptive_policy(monkeypatch):
    _patch_cupy(monkeypatch, True)
    status = gpu_module.backend_status()
    assert status["cupy_available"] is True
    assert "adaptive" in status
    assert status["adaptive"]["enabled"] is True
    assert status["adaptive"]["crossover"] >= 1
    assert isinstance(status["adaptive"]["recommended_threads"], int)


# ---------------------------------------------------------------------------
# Hierarchical vs single-stage translation parity on synthetic data
# ---------------------------------------------------------------------------

def _star_scene(
    width: int, height: int, dx: float, dy: float = 0.0, *, stars: int = 60
) -> np.ndarray:
    """Random Gaussian-star field (dense enough for unambiguous phase peaks)."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.full((height, width), 100.0, dtype=np.float32)
    rng = np.random.default_rng(5)
    for _ in range(stars):
        sx = rng.uniform(5, width - 5)
        sy = rng.uniform(5, height - 5)
        amplitude = rng.uniform(300, 2000)
        image += amplitude * np.exp(
            -(((x - dx - sx) ** 2 + (y - dy - sy) ** 2) / (2 * 1.6**2))
        )
    return image


@pytest.mark.parametrize("shift", [1.0, -1.0, 30.0, -30.0, 60.0, -60.0])
@pytest.mark.parametrize("fft_backend", [None, "numpy"])
def test_hierarchical_matches_single_stage(shift, fft_backend):
    width, height = 256, 192
    reference = _star_scene(width, height, 0.0, 0.0)
    moving = _star_scene(width, height, shift, shift * 0.4)
    single = estimate_translation(reference, moving)
    hierarchical = estimate_translation_hierarchical(
        reference, moving, fft_backend=fft_backend
    )
    assert hierarchical.dx == pytest.approx(single.dx, abs=0.5)
    assert hierarchical.dy == pytest.approx(single.dy, abs=0.5)
    assert hierarchical.dx == pytest.approx(shift, abs=0.75)
    assert hierarchical.dy == pytest.approx(shift * 0.4, abs=0.75)


def test_hierarchical_matches_single_stage_small_shift_window(fft_backend=None):
    # Sub-window drift: coarse prediction lands at the origin, the +-8px
    # window still contains the true peak.
    reference = _star_scene(256, 192, 0.0, 0.0)
    moving = _star_scene(256, 192, 3.5, -2.0)
    single = estimate_translation(reference, moving)
    hierarchical = estimate_translation_hierarchical(reference, moving)
    assert hierarchical.dx == pytest.approx(single.dx, abs=0.5)
    assert hierarchical.dy == pytest.approx(single.dy, abs=0.5)


def test_hierarchical_validation_matches_single_stage():
    reference = _star_scene(256, 192, 0.0, 0.0)
    moving = _star_scene(256, 192, 5.0, 0.0)
    with pytest.raises(StackError):
        estimate_translation_hierarchical(reference, moving[:, :100])
    with pytest.raises(StackError):
        estimate_translation_hierarchical(reference, moving, window=0)
    with pytest.raises(StackError):
        estimate_translation_hierarchical(reference, moving, coarse_scale=1)


# ---------------------------------------------------------------------------
# pyFFTW path (skipped when pyfftw is not importable)
# ---------------------------------------------------------------------------

def _pyfftw_available() -> bool:
    try:
        import pyfftw  # noqa: F401

        return True
    except Exception:
        return False


@pytest.mark.skipif(not _pyfftw_available(), reason="pyfftw not installed")
def test_phase_shift_fftw_matches_default_path():
    reference = _star_scene(256, 192, 0.0, 0.0)
    moving = _star_scene(256, 192, 12.0, -4.0)
    expected = _phase_shift(reference, moving)
    actual = _phase_shift_fftw(reference, moving)
    assert actual[0] == pytest.approx(expected[0], abs=0.5)
    assert actual[1] == pytest.approx(expected[1], abs=0.5)
