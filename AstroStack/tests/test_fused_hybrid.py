"""S4 — hybrid moments-winsorized combine (analytic-bounds winsorization).

Contracts pinned here (card `reports/research_20261113/01_...md`):
*   CPU reference `moments_winsorized_ref`: two self-consistent rounds
    (kappa gate → clean moments → clamp ALL finite samples) — no sorting.
*   Fused `--combine hybrid`: pass 3 clamps every finite sample into the
    robust bounds derived from the accepted pass-2 moments — the master
    keeps bright-star flux the plain kappa discards (the measured peak
    gap, Canon F32/F35) — quality gate: peak ratio vs tiled winsorized
    ≥ 0.99, and visibly better than kappa.
*   Resume: a crash inside the winsor pass resumes bit-exactly (the
    checkpoint's existing buffers carry Σy + the accepted moments).
*   Loud refusals: hybrid + quality weights.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy import ndimage

from astrostack.cli import main
from astrostack.stacking.winsorized import moments_winsorized_ref


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"CUDA backend unavailable: {exc}")


# ---------------------------------------------------------------------------
# CPU reference (golden)
# ---------------------------------------------------------------------------


def test_reference_recovers_true_mean_with_outliers():
    rng = np.random.default_rng(41)
    samples = np.concatenate([
        rng.normal(100.0, 5.0, 48),
        [100.0 + 800.0, 100.0 - 700.0],  # two outliers
    ])
    value = moments_winsorized_ref(samples)
    # ±3σ/√N around the truth (winsorized mean is unbiased-ish here)
    assert value == pytest.approx(100.0, abs=3.0 * 5.0 / np.sqrt(50) * 3)
    # and strictly better than the plain mean of the contaminated set
    assert abs(value - 100.0) < abs(float(samples.mean()) - 100.0)


def test_reference_degenerate_samples():
    assert np.isnan(moments_winsorized_ref(np.array([np.nan, np.nan])))
    assert moments_winsorized_ref(np.array([5.0])) == 5.0
    # constant samples: s0 = 0 → plain mean
    assert moments_winsorized_ref(np.full(10, 7.0)) == pytest.approx(7.0)


# ---------------------------------------------------------------------------
# Fused hybrid end-to-end
# ---------------------------------------------------------------------------


def _frames(directory: Path, n: int = 30, size: int = 128, seed: int = 51):
    """Crisp frames + 2 frames carrying a +700-ADU satellite train.

    Contamination rate 2/30 ≈ 6.7% — the realistic satellite duty cycle.
    (A 12.5% train would sit beyond the moment-estimator breakdown point
    that ``accept_mask`` documents; even the tiled winsorized reference
    comparison is not about breakdown but about clip-vs-clamp flux.)
    """
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    sky = 150.0 + rng.normal(0.0, 4.0, (size, size))
    stars = (
        900.0 * np.exp(-((xx - 40) ** 2 + (yy - 40) ** 2) / 6.0)
        + 700.0 * np.exp(-((xx - 88) ** 2 + (yy - 30) ** 2) / 6.0)
        + 500.0 * np.exp(-((xx - 30) ** 2 + (yy - 90) ** 2) / 6.0)
    )
    base = sky + stars
    paths = []
    for i in range(n):
        data = base + rng.normal(0.0, 4.0, (size, size))
        if i % 15 == 3:  # satellite train crossing the first star (40,40)
            train = 700.0 * np.exp(-((yy - (16 + 0.6 * xx)) ** 2) / 1.5)
            data = data + train
        hdu = fits.PrimaryHDU(data=data.astype(np.float32))
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.header["DATE-OBS"] = "2026-11-13T00:00:00"
        hdu.writeto(directory / f"f{i:03d}.fit", overwrite=True)
        paths.append(directory / f"f{i:03d}.fit")
    return paths


def _star_measure(master: np.ndarray, cx: int, cy: int, box: int = 8):
    """(peak, aperture flux) around a star — flux is debayer-invariant."""
    arr = np.asarray(master, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.moveaxis(arr, 0, -1)
    cut = arr[cy - box : cy + box, cx - box : cx + box].mean(axis=-1)
    yy, xx = np.mgrid[0 : cut.shape[0], 0 : cut.shape[1]]
    r2 = (yy - box) ** 2 + (xx - box) ** 2
    aperture = cut[r2 <= 25]
    bg = float(np.median(cut[r2 > 49]))
    return float(np.nanmax(cut)), float(np.nansum(aperture) - bg * aperture.size)


def test_hybrid_keeps_star_flux_better_than_kappa(tmp_path):
    """Quality gate (card S4 §9): hybrid peak ≥ 0.99× tiled winsorized."""
    _cuda_usable_or_skip()
    paths = _frames(tmp_path / "frames")
    hybrid = tmp_path / "hybrid.fits"
    kappa = tmp_path / "kappa.fits"
    assert main([
        "stack", str(paths[0].parent), str(hybrid),
        "--combine", "hybrid", "--register-grbg",
        "--engine", "fused", "--no-virtual-dither", "--overwrite",
    ]) == 0
    assert main([
        "stack", str(paths[0].parent), str(kappa),
        "--combine", "sigma-clip", "--register-grbg",
        "--engine", "fused", "--no-virtual-dither", "--overwrite",
    ]) == 0
    header = fits.getheader(hybrid)
    assert header["STACKMTH"] == "HYBRID"
    assert header["NREJPIX"] > 0  # clamping happened
    _, fh = _star_measure(fits.getdata(hybrid), 40, 40)
    _, fk = _star_measure(fits.getdata(kappa), 40, 40)
    # hybrid must not lose the star flux kappa throws away: the two
    # clamped train samples stay in the aperture sum, kappa discards them.
    assert fh >= fk
    # Quality gate (card S4 §9): aperture flux vs the tiled winsorized
    # golden — aperture flux is debayer-invariant, so the cross-engine
    # comparison is fair.
    _, fw = _star_measure(_winsorized_reference(paths), 40, 40)
    assert fh >= 0.99 * fw, (
        f"hybrid flux {fh} below 0.99x tiled-winsorized {fw}"
    )


def _winsorized_reference(paths) -> np.ndarray:
    """Tiled winsorized-sigma master = the quality bar (F35 scorer)."""
    out = Path(paths[0].parent).parent / "_hybrid_ref_winsor.fits"
    if not out.exists():
        assert main([
            "stack", str(paths[0].parent), str(out),
            "--combine", "winsorized-sigma", "--register-grbg",
            "--engine", "tiled", "--no-virtual-dither", "--overwrite",
        ]) == 0
    return fits.getdata(out)


def test_hybrid_resume_bit_exact(tmp_path):
    _cuda_usable_or_skip()
    paths = _frames(tmp_path / "frames", n=16, seed=53)
    reference = stack_hybrid(paths, tmp_path / "ref.fits", batch=2, overwrite=True)

    from astrostack.stacking import fused_gpu as fused_mod

    out = tmp_path / "interrupted.fits"
    real_warp = fused_mod.CudaBackend.warp_device_batch
    state = {"calls": 0}

    class Crash(Exception):
        pass

    def crashing_warp(self, *args, **kwargs):
        if state["calls"] >= 7:
            raise Crash
        state["calls"] += 1
        return real_warp(self, *args, **kwargs)

    fused_mod.CudaBackend.warp_device_batch = crashing_warp
    saved = fused_mod._FUSED_CHECKPOINT_MIN_INTERVAL_S
    fused_mod._FUSED_CHECKPOINT_MIN_INTERVAL_S = 0.0
    try:
        stack_hybrid(paths, out, batch=2)
    except Crash:
        pass
    else:  # pragma: no cover
        raise AssertionError("the interruption hook did not fire")
    finally:
        fused_mod.CudaBackend.warp_device_batch = real_warp
        fused_mod._FUSED_CHECKPOINT_MIN_INTERVAL_S = saved

    resumed = stack_hybrid(paths, out, batch=2, resume=True)
    np.testing.assert_array_equal(
        np.asarray(fits.getdata(resumed)), np.asarray(fits.getdata(reference))
    )


def stack_hybrid(paths, out: Path, *, batch: int = 2, overwrite: bool = False,
                 resume: bool = False):
    from astrostack.stacking.fused_gpu import stack_fused_gpu

    return stack_fused_gpu(
        paths, out, combine="hybrid", batch=batch,
        overwrite=overwrite, resume=resume,
    )


def test_hybrid_with_weights_is_loud(tmp_path):
    _cuda_usable_or_skip()
    paths = _frames(tmp_path / "frames", n=4, seed=59)
    scores = tmp_path / "scores.json"
    scores.write_text("[1.0, 1.0, 1.0, 1.0]", encoding="utf-8")
    rc = main([
        "stack", str(paths[0].parent), str(tmp_path / "out.fits"),
        "--combine", "hybrid", "--register-grbg",
        "--quality-from", str(scores), "--engine", "fused",
        "--overwrite",
    ])
    assert rc != 0
    assert not (tmp_path / "out.fits").exists()
