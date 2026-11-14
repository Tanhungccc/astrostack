"""Tests for P1.1 global full-image normalization (--normalize addscale).

Verifies the IKSS-style per-frame estimate + application replace the
per-tile stats, so a sky gradient cannot produce grid seams, and that the
normalization combines safely with rejection stacking (sigma-clip /
weighted_sigma_clip) without cancelling signal.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main
from astrostack.fits_stack import (
    _apply_frame_normalization,
    _estimate_frame_normalization,
    stack_fits,
)

BASE = 100.0


def _write_frames(
    directory,
    *,
    n=3,
    offsets=(0.0, 20.0, 0.0),
    gains=(1.0, 1.0, 1.5),
    seed=0,
):
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        img = BASE + offsets[i] + rng.normal(0, 2.0, (128, 128))
        img = (img * gains[i]).astype(np.float32)
        p = directory / f"f{i}.fits"
        fits.PrimaryHDU(img).writeto(p)
        paths.append(p)
    return paths


def test_estimate_recovers_offsets_and_gains(tmp_path) -> None:
    paths = _write_frames(tmp_path)
    result = _estimate_frame_normalization(paths, (128, 128))
    assert result is not None
    locations, scales = result
    assert locations.shape == (3,)
    assert scales.shape == (3,)
    # offsets (0, 20, 0) with gains (1, 1, 1.5): locations are raw medians
    assert locations[0] == pytest.approx(BASE, abs=3.0)
    assert locations[1] == pytest.approx(BASE + 20.0, abs=3.0)
    assert locations[2] == pytest.approx(BASE * 1.5, abs=3.0)
    assert scales[1] / scales[0] == pytest.approx(1.0, rel=0.15)
    assert scales[2] / scales[0] == pytest.approx(1.5, rel=0.15)


def test_apply_normalization_normalizes_all_frames(tmp_path) -> None:
    paths = _write_frames(tmp_path)
    locations, scales = _estimate_frame_normalization(paths, (128, 128))
    assert locations is not None
    tiles = [np.asarray(fits.getdata(p), dtype=np.float32) for p in paths]
    corrected = list(
        _apply_frame_normalization(tiles, locations, scales, "addscale")
    )
    for arr in corrected:
        assert float(np.nanmedian(arr)) == pytest.approx(BASE, abs=3.0)


def test_apply_normalization_modes(tmp_path) -> None:
    paths = _write_frames(tmp_path)
    locations, scales = _estimate_frame_normalization(paths, (128, 128))
    assert locations is not None
    tiles = [np.asarray(fits.getdata(p), dtype=np.float32) for p in paths]
    # _apply_frame_normalization normalizes in place on each yielded frame
    # (fresh per call); pass independent copies per mode.
    # add: offset-only -> frame 1 median becomes ~BASE
    add = list(_apply_frame_normalization([t.copy() for t in tiles], locations, scales, "add"))
    assert float(np.nanmedian(add[1])) == pytest.approx(BASE, abs=5.0)
    # mulscale: scale-only -> frame 2 median becomes ~BASE
    mul = list(_apply_frame_normalization([t.copy() for t in tiles], locations, scales, "mulscale"))
    assert float(np.nanmedian(mul[2])) == pytest.approx(BASE, abs=5.0)


def test_estimate_none_when_reference_degenerate(tmp_path) -> None:
    rng = np.random.default_rng(1)
    for i in range(3):
        fits.PrimaryHDU(
            np.full((64, 64), np.nan, dtype=np.float32)
        ).writeto(tmp_path / f"g{i}.fits")
    result = _estimate_frame_normalization(
        [tmp_path / f"g{i}.fits" for i in range(3)], (64, 64)
    )
    assert result is None


def test_cli_normalize_addscale_with_sigma_clip(tmp_path) -> None:
    paths = _write_frames(tmp_path, n=5, offsets=(0, 20, 0, 20, 0),
                           gains=(1, 1, 1.5, 1.5, 1))
    out = tmp_path / "stack.fits"
    rc = main(
        [
            "stack",
            str(tmp_path),
            str(out),
            "--device",
            "cpu",
            "--combine",
            "sigma-clip",
            "--normalize",
            "addscale",
            "--tile-rows",
            "8",
        ]
    )
    assert rc == 0
    data = fits.getdata(out)
    assert np.isfinite(data).all()
    # Backgrounds normalized toward BASE; a plain mean without normalize
    # would sit around 127 (avg of 100/120/150/170/100).
    assert float(np.nanmedian(data)) == pytest.approx(BASE, abs=5.0)


def test_cli_normalize_with_wsc_no_cancellation(tmp_path) -> None:
    paths = _write_frames(tmp_path, n=6, offsets=(0, 20, 0, 20, 0, 0),
                           gains=(1, 1, 1.5, 1.5, 1, 1))
    # inject a hot spike in one frame
    with fits.open(paths[5]) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32).copy()
    data[40, 40] = 5000.0
    fits.PrimaryHDU(data).writeto(paths[5], overwrite=True)
    out = tmp_path / "wsc.fits"
    rc = main(
        [
            "stack",
            str(tmp_path),
            str(out),
            "--device",
            "cpu",
            "--combine",
            "weighted_sigma_clip",
            "--normalize",
            "addscale",
            "--weight",
            "auto",
            "--tile-rows",
            "8",
        ]
    )
    assert rc == 0
    data = fits.getdata(out)
    assert np.isfinite(data).all()
    assert float(data[40, 40]) < 200.0  # spike rejected, not cancelled


def _cuda_usable_or_skip() -> None:
    """Skip a CUDA test when the CUDA backend cannot be constructed.

    Mirrors ``tests/test_fits_stack.py::_cuda_usable_or_skip``: CuPy
    availability plus a CudaBackend constructor probe (device count and
    NVRTC kernel compilation). A BackendError there means CUDA is not
    usable on this machine.
    """
    import importlib.util

    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:
        pytest.skip(f"CUDA backend not usable: {exc}")
    except Exception as exc:
        pytest.skip(f"CUDA backend failed to initialise: {exc}")


def _write_grbg(path, data: np.ndarray) -> None:
    hdu = fits.PrimaryHDU(data=data)
    hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(path)


def _grbg_mosaic(shape, red, green, blue) -> np.ndarray:
    mosaic = np.empty(shape, dtype=np.float32)
    mosaic[0::2, 0::2] = green   # G1
    mosaic[0::2, 1::2] = red     # R
    mosaic[1::2, 0::2] = blue    # B
    mosaic[1::2, 1::2] = green   # G2
    return mosaic


def _scaled_offset_grbg_frames(directory, *, n=6, shape=(64, 64)):
    """GRBG mosaics with a per-frame global scale/location difference.

    Frame k is ``base * (1 + 0.05*k) + 8*k`` plus a little read noise, so
    both the scale (MAD) and location (median) of every frame differ from
    the reference frame 0 — ``normalize="addscale"`` must map each frame
    back to frame 0's statistics before the combiner.
    """
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    # Color grids live at half mosaic resolution: each entry fills one
    # 2x2 mosaic cell's colour site.
    yy, xx = np.mgrid[0 : shape[0] // 2, 0 : shape[1] // 2]
    red = 80.0 + 0.4 * xx + 0.2 * yy
    green = 55.0 + 0.25 * xx + 0.35 * yy
    blue = 40.0 + 0.15 * xx + 0.2 * yy
    base = _grbg_mosaic(shape, red, green, blue)
    paths = []
    for k in range(n):
        frame = base * (1.0 + 0.05 * k) + 8.0 * k
        frame = (frame + rng.normal(0.0, 1.5, shape)).astype(np.float32)
        path = directory / f"light_{k}.fit"
        _write_grbg(path, frame)
        paths.append(path)
    return paths


def test_normalize_addscale_cuda_batched_cfa_split_matches_cpu(
    tmp_path, monkeypatch
) -> None:
    """Normalize coefficients must reach the batched CUDA cfa-split path.

    The batched branch (CUDA + cfa_split + workers>1 + identity source
    maps) yields mosaic-split planes straight from the GPU batch; the
    per-frame global normalization must be applied to every yielded frame
    exactly like the generic per-frame path. We force that branch (marker:
    ``_cosmetic_gpu_batch`` is invoked, which only the batched path uses)
    and compare against a CPU stack of the same inputs.
    """
    _cuda_usable_or_skip()
    import astrostack.cosmetic as cosmetic_module

    paths = _scaled_offset_grbg_frames(tmp_path / "frames")

    calls = {"n": 0}
    original_batch = cosmetic_module._cosmetic_gpu_batch

    def counting_batch(values, sigma, warm_fraction):
        calls["n"] += 1
        return original_batch(values, sigma, warm_fraction)

    monkeypatch.setattr(cosmetic_module, "_cosmetic_gpu_batch", counting_batch)

    cpu_out = tmp_path / "cpu-norm.fits"
    stack_fits(
        paths, cpu_out, cfa_split=True, device="cpu", workers=2,
        normalize="addscale", overwrite=True,
    )
    cuda_out = tmp_path / "cuda-norm.fits"
    stack_fits(
        paths, cuda_out, cfa_split=True, device="cuda", workers=2,
        normalize="addscale", overwrite=True,
    )
    cuda_raw_out = tmp_path / "cuda-raw.fits"
    stack_fits(
        paths, cuda_raw_out, cfa_split=True, device="cuda", workers=2,
        normalize="none", overwrite=True,
    )

    # The batched CUDA branch must actually have run.
    assert calls["n"] >= 1
    assert fits.getheader(cuda_out)["STACKDEV"] == "CUDA"

    cpu = fits.getdata(cpu_out)
    cuda = fits.getdata(cuda_out)
    raw = fits.getdata(cuda_raw_out)
    assert cpu.shape == (3, 32, 32) == cuda.shape

    # Discriminator: if the batched path dropped normalization, the CUDA
    # addscale output would sit at the un-normalized levels (scales up to
    # 1.25x, offsets up to 40 ADU) instead of matching the CPU output.
    for channel in range(3):
        assert abs(
            float(np.nanmedian(raw[channel])) - float(np.nanmedian(cuda[channel]))
        ) > 1.0

    # Full-plane per-channel medians agree within 0.5%.
    for channel in range(3):
        assert float(np.nanmedian(cpu[channel])) == pytest.approx(
            float(np.nanmedian(cuda[channel])), rel=5e-3
        )
    # Per-pixel equivalence is judged on the interior: the GPU cosmetic
    # correction zero-pads out-of-bounds neighbours, so at the outermost
    # mosaic-corner cells it can replace a site the CPU leaves untouched —
    # a pre-existing GPU-vs-CPU cosmetic difference that is identical for
    # the generic and the batched CUDA paths (the batched output is
    # bit-exact to the generic one).
    interior = (slice(2, -2), slice(2, -2))
    for channel in range(3):
        corr = np.corrcoef(
            cpu[channel][interior].ravel(), cuda[channel][interior].ravel()
        )[0, 1]
        assert corr > 0.999


def test_estimate_normalization_preflight_streams_frames_below_1gb(
    tmp_path, monkeypatch
) -> None:
    """The 1000-frame pre-flight normalization pass must not accumulate.

    ``_estimate_frame_normalization`` reads one downsampled/borrowed frame
    per worker at a time; the footprint is bounded by the worker pool, not
    by the frame count. With mocked small reads (128x128 float32) the peak
    live frame buffers must stay a handful (~worker count) — far below the
    1 GiB budget — and every buffer must be released afterwards.
    """
    import gc
    import weakref

    import astrostack.fits_stack as fits_stack_module

    n_frames = 1000
    shape = (128, 128)
    paths = [tmp_path / f"frame_{i:04d}.fits" for i in range(n_frames)]
    state = {"live": 0, "peak": 0}
    refs = []

    def fake_read_tile(path, y0, y1, x0=0, x1=None):
        width = shape[1] if x1 is None else x1
        arr = np.zeros((y1 - y0, width - x0), dtype=np.float32)
        state["live"] += 1
        state["peak"] = max(state["peak"], state["live"])
        refs.append(
            weakref.ref(
                arr,
                lambda ref, st=state: st.__setitem__("live", st["live"] - 1),
            )
        )
        return arr

    def fake_read_strided(
        path, *, step=4, y_start=0, y_end=None, x_start=0, x_end=None
    ):
        height = ((shape[0] if y_end is None else y_end) - y_start + step - 1) // step
        width = ((shape[1] if x_end is None else x_end) - x_start + step - 1) // step
        arr = np.zeros((height, width), dtype=np.float32)
        state["live"] += 1
        state["peak"] = max(state["peak"], state["live"])
        refs.append(
            weakref.ref(
                arr,
                lambda ref, st=state: st.__setitem__("live", st["live"] - 1),
            )
        )
        return arr

    monkeypatch.setattr(fits_stack_module, "_read_tile", fake_read_tile)
    monkeypatch.setattr(
        fits_stack_module, "read_tile_strided", fake_read_strided
    )
    result = fits_stack_module._estimate_frame_normalization(paths, shape, workers=4)
    assert result is not None
    locations, scales = result
    assert locations.shape == (n_frames,)
    assert scales.shape == (n_frames,)
    assert np.isfinite(locations).all() and np.isfinite(scales).all()
    gc.collect()
    frame_bytes = int(np.prod(shape)) * np.dtype(np.float32).itemsize
    assert state["peak"] < n_frames  # never holds all 1000 frames at once
    assert state["peak"] <= 6  # bounded by the worker pool, not frame count
    assert state["live"] == 0  # released after the pass
    assert state["peak"] * frame_bytes < 1024**3 // 16  # well below 1 GiB
