"""GPU opt_wmean combiner parity vs host `_OptWMeanTileCombiner`.

Covers the device twin added to ``CudaBackend.opt_wmean_combine``: median /
MAD / winsorized clip / inverse-variance weights must reproduce the host
combiner's output (allclose 1e-4, same robust scale) and the *identical*
per-sample rejection mask + counts, for both the calibrated noise model and
the uniform-weight (gain=read_noise=0) degenerate case.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from astrostack.backends import CudaBackend
from astrostack.fits_stack import (
    BackendError,
    _OptWMeanTileCombiner,
)


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        CudaBackend()
    except BackendError as exc:
        pytest.skip(f"CUDA backend not usable: {exc}")


def _synthetic_tile(seed: int = 7, n: int = 20, h: int = 64, w: int = 128):
    rng = np.random.default_rng(seed)
    base = rng.normal(1200.0, 40.0, size=(h, w)).astype(np.float32)
    frames = (
        base[None, :, :] + rng.normal(0.0, 6.0, size=(n, h, w))
    ).astype(np.float32)
    # hot outlier + couple of missing samples
    frames[3, 10, 20] = 90000.0
    frames[7, 40, 60] = -500.0
    frames[12, 33, 5] = np.nan
    frames[2, 5, 120] = np.nan
    return frames


@pytest.mark.parametrize("gain,bias,rn", [(1.0, 0.0, 0.0), (19.42, 1018.3, 0.0), (0.0, 0.0, 0.0)])
def test_optwmean_gpu_matches_host(gain, bias, rn) -> None:
    _cuda_usable_or_skip()
    frames = _synthetic_tile()
    kappa = 4.0

    host = _OptWMeanTileCombiner(
        gain=gain, bias=bias, read_noise=rn, kappa=kappa
    )
    mask_host = np.empty(frames.shape, dtype=bool)
    out_host = host.run(
        lambda: iter(frames), shape=frames.shape[1:], frame_count=frames.shape[0],
        rejection_mask=mask_host,
    )

    backend = CudaBackend()
    mask_gpu = np.empty(frames.shape, dtype=bool)
    out_gpu, rej_gpu, tot_gpu = backend.opt_wmean_combine(
        frames, kappa=kappa, gain=gain, bias=bias, read_noise=rn,
        rejection_mask=mask_gpu,
    )

    np.testing.assert_array_equal(mask_gpu, mask_host)
    assert rej_gpu == int(mask_host.sum())
    assert tot_gpu == int(np.isfinite(frames).sum())
    np.testing.assert_allclose(out_gpu, out_host, rtol=1e-4, atol=1e-2, equal_nan=True)
