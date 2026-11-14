"""Fused stack: masters, kappa-sigma rejection, and the frame-count cap gone.

The rejection contract is behavioural: an injected outlier must not reach the
master, clean data must reproduce the plain mean, and a bias master must shift
the result by exactly its level.  Synthetic frames keep the numbers checkable
by hand.

Note on scope: ``prep`` runs the cosmetic repair before any statistics exist,
so a single hot pixel can already be repaired there.  ``accept_mask`` is
therefore pinned directly against a numpy reference — that is where the kappa
rule lives — and the end-to-end tests assert the value contract.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from astropy.io import fits

from astrostack.errors import StackError
from astrostack.stacking.fused_gpu import accept_mask, stack_fused_gpu


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"CUDA backend unavailable: {exc}")


def _write(path, data: np.ndarray, *, expose: float | None = None) -> None:
    header = fits.Header()
    header["BAYERPAT"] = "GRBG"
    header["DATE-OBS"] = "2026-11-12T00:00:00"
    if expose is not None:
        header["EXPTIME"] = expose
    fits.PrimaryHDU(data=np.asarray(data, dtype=np.float32), header=header).writeto(
        path, overwrite=True
    )


def _frames(tmp_path, n=7, value=100.0, size=32):
    paths = []
    for i in range(n):
        path = tmp_path / f"f{i:03d}.fits"
        data = np.full((size, size), value, dtype=np.float32)
        data[3:5, 3:5] = value + 10.0  # a little structure for the phase FFTs
        _write(path, data)
        paths.append(path)
    return paths


def test_accept_mask_matches_the_numpy_reference():
    rng = np.random.default_rng(5)
    frame = rng.normal(0.0, 1.0, (4, 6)).astype(np.float32)
    mean = rng.normal(0.0, 0.1, (4, 6)).astype(np.float32)
    spread = np.abs(rng.normal(1.0, 0.1, (4, 6))).astype(np.float32)
    usable = np.array([True, True, False, True])[:, None]

    got = np.asarray(accept_mask(frame, mean, spread, usable, 3.0, 2.0))
    finite = np.isfinite(frame)
    delta = frame - mean
    expected = finite & (
        ~usable | ((delta >= -3.0 * spread) & (delta <= 2.0 * spread))
    )
    assert np.array_equal(got, expected)


def test_accept_mask_rejects_non_finite_and_honours_the_low_side():
    frame = np.array([[np.nan, 1.0, 100.0, 0.0]], dtype=np.float32)
    mean = np.zeros((1, 4), dtype=np.float32)
    spread = np.ones((1, 4), dtype=np.float32)
    usable = np.ones((1, 1), dtype=bool)
    mask = np.asarray(accept_mask(frame, mean, spread, usable, 3.0, 3.0))
    assert not mask[0, 0]  # NaN
    assert mask[0, 1]  # inside
    assert not mask[0, 2]  # +100 sigma
    assert mask[0, 3]  # exactly on the boundary (0 >= -3)


def test_sigma_rejection_drops_a_whole_bright_frame(tmp_path):
    """A uniformly bright frame survives cosmetic repair but not the kappa gate.

    A single hot pixel would be repaired by ``prep``'s cosmetic pass before any
    statistic exists, so it cannot prove anything about rejection.  One frame
    lifted by +200 ADU is untouched by cosmetic repair and is exactly what a
    satellite/cloud frame looks like per pixel.
    """
    _cuda_usable_or_skip()
    paths = _frames(tmp_path, n=15)
    bright = np.asarray(fits.getdata(paths[2]), dtype=np.float32).copy()
    _write(paths[2], bright + 200.0)

    sigma_out = tmp_path / "sigma.fits"
    mean_out = tmp_path / "mean.fits"
    common = dict(pattern="GRBG", virtual_dither=False, overwrite=True)
    stack_fused_gpu(paths, sigma_out, combine="sigma", **common)
    stack_fused_gpu(paths, mean_out, combine="mean", **common)

    sigma = fits.getdata(sigma_out)
    mean = fits.getdata(mean_out)
    header = fits.getheader(sigma_out)
    assert header["STACKMTH"] == "SIGMA"
    assert int(header["NREJPIX"]) > 0

    # 14 x 100 + 1 x 300 = 113.3 under a plain mean; rejection must land on 100.
    assert float(np.nanmedian(sigma)) == pytest.approx(100.0, abs=0.5)
    assert float(np.nanmedian(mean)) == pytest.approx(113.33, abs=1.0)


def test_sigma_without_outliers_matches_the_plain_mean(tmp_path):
    _cuda_usable_or_skip()
    paths = _frames(tmp_path)
    mean_out = tmp_path / "mean.fits"
    sigma_out = tmp_path / "sigma.fits"
    common = dict(pattern="GRBG", virtual_dither=False, overwrite=True)
    stack_fused_gpu(paths, mean_out, combine="mean", **common)
    stack_fused_gpu(paths, sigma_out, combine="sigma", **common)
    a = np.asarray(fits.getdata(mean_out), dtype=np.float64)
    b = np.asarray(fits.getdata(sigma_out), dtype=np.float64)
    assert np.nanmax(np.abs(a - b)) < 1e-3


def test_bias_master_is_subtracted(tmp_path):
    _cuda_usable_or_skip()
    paths = _frames(tmp_path, value=100.0)
    bias = tmp_path / "bias.fits"
    _write(bias, np.full((32, 32), 10.0, dtype=np.float32))

    out = tmp_path / "master.fits"
    stack_fused_gpu(paths, out, pattern="GRBG", combine="mean",
                    bias_path=bias, virtual_dither=False, overwrite=True)
    data = fits.getdata(out)
    assert float(np.nanmedian(data)) == pytest.approx(90.0, abs=0.5)


def test_flat_master_normalises_and_records_its_mean(tmp_path):
    _cuda_usable_or_skip()
    paths = _frames(tmp_path, value=100.0)
    flat = tmp_path / "flat.fits"
    _write(flat, np.full((32, 32), 200.0, dtype=np.float32))

    out = tmp_path / "flat_master.fits"
    stack_fused_gpu(paths, out, pattern="GRBG", combine="mean",
                    flat_path=flat, virtual_dither=False, overwrite=True)
    header = fits.getheader(out)
    data = fits.getdata(out)
    assert float(header["FLATMEN"]) == pytest.approx(200.0, rel=1e-6)
    # 100 * 200 / 200 == 100: the flat normalisation is level-preserving.
    assert float(np.nanmedian(data)) == pytest.approx(100.0, abs=0.5)


def test_frame_cap_is_gone(tmp_path):
    """The prototype refused >120 frames; the accumulator is O(1), so it must not."""
    _cuda_usable_or_skip()
    import astrostack.stacking.fused_gpu as fused

    assert not hasattr(fused, "_MAX_FRAMES"), "the prototype cap must stay gone"
    paths = _frames(tmp_path, n=4)
    out = tmp_path / "small.fits"
    stack_fused_gpu(paths, out, pattern="GRBG", overwrite=True)
    assert fits.getheader(out)["NSTACK"] == 4


def test_bad_combine_and_sigma_are_refused(tmp_path):
    paths = _frames(tmp_path, n=2)
    with pytest.raises(StackError, match="combine must be"):
        stack_fused_gpu(paths, tmp_path / "x.fits", combine="median")
    with pytest.raises(StackError, match="must be positive"):
        stack_fused_gpu(paths, tmp_path / "y.fits", sigma_low=0.0)


def test_oversized_master_is_refused(tmp_path):
    paths = _frames(tmp_path, n=2)
    bias = tmp_path / "bias_big.fits"
    _write(bias, np.zeros((16, 16), dtype=np.float32))
    with pytest.raises(StackError, match="frames are"):
        stack_fused_gpu(paths, tmp_path / "z.fits", bias_path=bias)
