"""N7 — filters + quality weights on the fused engine (card S3 §19).

Contracts pinned here:
*   ``--filter-*`` culls frames on the same ``analyze_fits_quality`` core
    the tiled path uses; a read failure KEEPS the frame; culling-all is a
    loud ``StackError``.
*   ``--weight auto`` reuses the tiled auto-weight pre-pass; ``--quality-from``
    loads discovery-order JSON scores through ``outlier_safe_weights``.
*   Weighted accumulators: per-pixel ``Σw·x / Σw`` (mean) and weighted
    kappa-sigma (sigma) — the master lands on the weighted level, not the
    plain mean.
*   Weights splice through the ramp-gate and filter kept-index lists, are
    part of the checkpoint hash, and resume bit-exactly.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.errors import StackError
from astrostack.stacking import fused_gpu as fused_mod
from astrostack.stacking.fused_gpu import QualityFilters, stack_fused_gpu


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"CUDA backend unavailable: {exc}")


def _write(path, data: np.ndarray) -> None:
    header = fits.Header()
    header["BAYERPAT"] = "GRBG"
    header["DATE-OBS"] = "2026-11-12T00:00:00"
    fits.PrimaryHDU(
        data=np.asarray(data, dtype=np.float32), header=header
    ).writeto(path, overwrite=True)


def _weight_frames(
    tmp_path: Path,
    n: int = 6,
    size: int = 96,
    seed: int = 11,
    noisy_offset: float = 0.0,
) -> tuple[list[Path], np.ndarray]:
    """``n`` frames: the first half crisp, the rest noisier (+offset).

    Returns ``(paths, expected_quality)`` where quality is 1.0 for crisp
    frames and 0.2 for noisy ones (a real star-count/SNR ordering, only
    used as a sane ``--quality-from`` payload).
    """
    rng = np.random.default_rng(seed)
    paths = []
    yy, xx = np.mgrid[0:size, 0:size]
    star = (300.0 * np.exp(-((xx - 30) ** 2 + (yy - 30) ** 2) / 8.0)).astype(
        np.float32
    ) + (200.0 * np.exp(-((xx - 70) ** 2 + (yy - 60) ** 2) / 8.0)).astype(
        np.float32
    )
    for i in range(n):
        path = tmp_path / f"f{i:02d}.fits"
        crisp = i < n // 2
        noise_sigma = 2.0 if crisp else 20.0
        data = (
            100.0
            + (0.0 if crisp else noisy_offset)
            + rng.normal(0.0, noise_sigma, (size, size))
            + star
        )
        _write(path, data)
        paths.append(path)
    quality = np.array([1.0 if i < n // 2 else 0.2 for i in range(n)])
    return paths, quality


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def test_filters_keep_all_when_thresholds_loose(tmp_path):
    _cuda_usable_or_skip()
    paths, _ = _weight_frames(tmp_path)
    out = tmp_path / "out.fits"
    loose = QualityFilters(fwhm_min=0.1, fwhm_max=100.0)
    stack_fused_gpu(paths, out, filters=loose, overwrite=True)
    header = fits.getheader(out)
    assert header["NSTACK"] == len(paths)


def test_filters_culling_all_frames_is_loud(tmp_path):
    _cuda_usable_or_skip()
    paths, _ = _weight_frames(tmp_path)
    impossible = QualityFilters(fwhm_min=500.0)
    with pytest.raises(StackError, match="--filter-\\* thresholds"):
        stack_fused_gpu(
            paths, tmp_path / "out.fits", filters=impossible, overwrite=True
        )


# ---------------------------------------------------------------------------
# Quality weights: file source (deterministic scores)
# ---------------------------------------------------------------------------


def test_weighted_mean_lands_on_the_weighted_level(tmp_path):
    """Noisy frames (low score) contribute little: master ≈ crisp level."""
    _cuda_usable_or_skip()
    paths, quality = _weight_frames(tmp_path, n=6, noisy_offset=50.0)
    scores = quality.tolist()  # crisp 1.0, noisy 0.2
    scores_path = tmp_path / "scores.json"
    scores_path.write_text(json.dumps(scores), encoding="utf-8")

    out_w = tmp_path / "weighted.fits"
    stack_fused_gpu(
        paths, out_w, combine="mean",
        weight_source="file", quality_scores_path=scores_path,
        overwrite=True,
    )
    header = fits.getheader(out_w)
    assert header["STACKMTH"] == "WEIGHTED-MEAN"
    assert header["WHTSRC"] == "FILE"
    assert header["WHTFILE"] == scores_path.name

    data = np.asarray(fits.getdata(out_w), dtype=np.float64)
    interior = data[:, 40:56, 40:56]
    # Σw·x/Σw = (3*1*100 + 3*0.2*150) / 3.6 ≈ 108; the plain mean is 125.
    weighted_level = float(
        (3 * 1.0 * 100 + 3 * 0.2 * 150) / (3 * 1.0 + 3 * 0.2)
    )
    plain_level = 125.0
    med = float(np.nanmedian(interior))
    assert med == pytest.approx(weighted_level, abs=6.0)
    assert abs(med - plain_level) > 10.0  # weighting did real work


def test_weighted_sigma_clip_via_quality_from(tmp_path):
    _cuda_usable_or_skip()
    paths, quality = _weight_frames(tmp_path, n=6, seed=17)
    scores = quality.tolist()
    scores_path = tmp_path / "scores.json"
    scores_path.write_text(json.dumps(scores), encoding="utf-8")

    out = tmp_path / "out.fits"
    stack_fused_gpu(
        paths, out, combine="sigma",
        weight_source="file", quality_scores_path=scores_path,
        sigma_low=3.0, sigma_high=3.0,
        overwrite=True,
    )
    header = fits.getheader(out)
    assert header["STACKMTH"] == "WEIGHTED-SIGMA"
    assert header["WHTSRC"] == "FILE"
    data = np.asarray(fits.getdata(out), dtype=np.float64)
    assert np.isfinite(data).all()


def test_weight_source_file_requires_path_is_loud(tmp_path):
    _cuda_usable_or_skip()
    paths, _ = _weight_frames(tmp_path, n=3)
    with pytest.raises(StackError, match="requires quality_scores_path"):
        stack_fused_gpu(
            paths, tmp_path / "out.fits", combine="mean",
            weight_source="file", overwrite=True,
        )


def test_resume_with_weights_bit_exact(tmp_path):
    """Weights are part of the checkpoint hash; resume is bit-exact."""
    _cuda_usable_or_skip()
    paths, quality = _weight_frames(tmp_path, n=6, seed=19)
    scores = [1.0, 0.8, 1.2, 0.9, 1.1, 1.0]
    scores_path = tmp_path / "scores.json"
    scores_path.write_text(json.dumps(scores), encoding="utf-8")

    kwargs = dict(
        combine="mean",
        weight_source="file",
        quality_scores_path=scores_path,
        batch=2,
    )
    reference = stack_fused_gpu(
        paths, tmp_path / "ref.fits", overwrite=True, **kwargs
    )

    out = tmp_path / "interrupted.fits"
    real_warp = fused_mod.CudaBackend.warp_device_batch
    state = {"calls": 0}

    class Crash(Exception):
        pass

    def crashing_warp(self, *args, **kwargs):
        if state["calls"] >= 4:
            raise Crash
        state["calls"] += 1
        return real_warp(self, *args, **kwargs)

    fused_mod.CudaBackend.warp_device_batch = crashing_warp
    saved = fused_mod._FUSED_CHECKPOINT_MIN_INTERVAL_S
    fused_mod._FUSED_CHECKPOINT_MIN_INTERVAL_S = 0.0
    try:
        stack_fused_gpu(paths, out, **kwargs)
    except Crash:
        pass
    else:  # pragma: no cover
        raise AssertionError("the interruption hook did not fire")
    finally:
        fused_mod.CudaBackend.warp_device_batch = real_warp
        fused_mod._FUSED_CHECKPOINT_MIN_INTERVAL_S = saved

    assert fused_mod._fused_work_path(out).is_file()
    resumed = stack_fused_gpu(paths, out, resume=True, **kwargs)
    np.testing.assert_array_equal(
        np.asarray(fits.getdata(resumed)), np.asarray(fits.getdata(reference))
    )
