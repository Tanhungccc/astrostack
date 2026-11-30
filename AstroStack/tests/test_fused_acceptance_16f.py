"""AP-12 / N-49a: fused_gpu acceptance gate at >= 16 frames.

Verifies on a 16-frame dithered CFA (GRBG) sequence:
1. ``stack_fused_gpu`` (``combine="mean"`` and ``combine="sigma"``,
   ``normalize="addscale"``, ``equalize_cfa=True``) completes with
   ``ENGINE=FUSED``, ``NSTACK=16``, and ``REGGATE`` stamped.
2. Output parity against ``stack_fits(..., device="cuda", register_grbg=True)``
   holds within the card-02 0.1 ADU median envelope and ``corr > 0.9999``.
3. ``measure_master`` reports healthy stellar signal (``n_stars > 0``,
   ``hot_residue == 0``, ``nan_fraction == 0``).
4. Loud refusal (``--engine fused --device cpu``) and ``--engine auto``
   CUDA-unavailable fallback to ``tiled`` behave as specified.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main as cli_main
from astrostack.fits_stack import stack_fits
from astrostack.gpu import gpu_available
from astrostack.qc.beauty_metrics import measure_master
from astrostack.stacking.fused_gpu import stack_fused_gpu
from tests.test_fused_warp_parity import gpu_idle

requires_gpu = pytest.mark.skipif(
    not gpu_available(), reason="CUDA/CuPy unavailable"
)


def _require_idle_gpu() -> None:
    idle, reason = gpu_idle()
    if not idle:
        pytest.skip(f"GPU busy ({reason})")


def _make_16_grbg_frames(folder: Path, *, n_frames: int = 16, h: int = 256, w: int = 256) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261126)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # 18 well-separated Gaussian stars inside a safe interior margin
    star_coords = [
        (45.0 + 40.0 * (i % 4), 45.0 + 40.0 * (i // 4), 800.0 + 150.0 * (i % 5))
        for i in range(16)
    ]
    paths: list[Path] = []
    for idx in range(n_frames):
        dx = float((idx % 4) - 1.5) * 2.2
        dy = float((idx // 4) - 1.5) * 2.0
        img = np.full((h, w), 1000.0, dtype=np.float32)
        for sx, sy, amp in star_coords:
            r2 = (xx - (sx + dx)) ** 2 + (yy - (sy + dy)) ** 2
            img += amp * np.exp(-r2 / (2.0 * 1.6 ** 2))
        img += rng.normal(0.0, 8.0, size=(h, w)).astype(np.float32)
        # Mild Bayer channel offset (GRBG: R at (0,1), B at (1,0)) to exercise equalize_cfa
        img[0::2, 1::2] *= 0.98
        img[1::2, 0::2] *= 1.01
        raw_u16 = np.clip(np.rint(img), 0, 65535).astype(np.uint16)
        p = folder / f"frame_{idx:02d}.fit"
        hdu = fits.PrimaryHDU(data=raw_u16)
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.header["DATE-OBS"] = f"2026-11-26T00:00:{idx:02d}"
        hdu.header["EXPTIME"] = 10.0
        hdu.writeto(p, overwrite=True)
        paths.append(p)
    return paths


@requires_gpu
def test_fused_gpu_16f_parity_and_quality(tmp_path, monkeypatch):
    _require_idle_gpu()
    monkeypatch.setenv("ASTROSTACK_CUDA_BATCH", "4")

    frames = _make_16_grbg_frames(tmp_path / "frames", n_frames=16)
    fused_mean_out = tmp_path / "fused_mean.fits"
    fused_sigma_out = tmp_path / "fused_sigma.fits"
    tiled_mean_out = tmp_path / "tiled_mean.fits"

    stack_fused_gpu(
        frames,
        fused_mean_out,
        combine="mean",
        normalize="addscale",
        equalize_cfa=True,
        overwrite=True,
    )
    stack_fused_gpu(
        frames,
        fused_sigma_out,
        combine="sigma",
        normalize="addscale",
        equalize_cfa=True,
        overwrite=True,
    )
    stack_fits(
        frames,
        tiled_mean_out,
        combine="mean",
        normalize="addscale",
        equalize_cfa=True,
        register_grbg=True,
        device="cuda",
        overwrite=True,
    )

    with fits.open(fused_mean_out) as h1, fits.open(tiled_mean_out) as h2, fits.open(fused_sigma_out) as h3:
        arr_fm = h1[0].data.astype(np.float32)
        hdr_fm = h1[0].header
        arr_tm = h2[0].data.astype(np.float32)
        arr_fs = h3[0].data.astype(np.float32)
        hdr_fs = h3[0].header

    assert hdr_fm["ENGINE"] == "FUSED"
    assert hdr_fm["NSTACK"] == 16
    assert hdr_fm["REGGATE"] in {"PROBE", "PROBE+SUPPORT"}
    assert hdr_fs["ENGINE"] == "FUSED"
    assert hdr_fs["NSTACK"] == 16

    mask = np.isfinite(arr_fm) & np.isfinite(arr_tm)
    assert float(mask.mean()) == 1.0
    diff = np.abs(arr_fm[mask] - arr_tm[mask])
    assert float(np.median(diff)) < 0.1
    corr = float(np.corrcoef(arr_fm[mask].ravel(), arr_tm[mask].ravel())[0, 1])
    assert corr > 0.9999

    for arr in (arr_fm, arr_fs):
        m = measure_master(arr, pattern=None, exposure_s=10.0)
        assert m.n_stars > 0
        assert np.isfinite(m.fwhm_px) and m.fwhm_px > 0
        assert m.hot_residue == 0
        assert m.nan_fraction == 0.0


def test_fused_16f_refusal_and_auto_fallback(tmp_path, monkeypatch, capsys):
    frames_dir = tmp_path / "frames"
    _make_16_grbg_frames(frames_dir, n_frames=16, h=64, w=64)

    # 1. Forced --engine fused with --device cpu must refuse loudly
    rc = cli_main([
        "stack", str(frames_dir), str(tmp_path / "refused.fits"),
        "--engine", "fused", "--device", "cpu", "--register-grbg", "--overwrite",
    ])
    assert rc != 0
    err = capsys.readouterr().err
    assert "fused engine does not support" in err

    # 2. --engine auto when CUDA is unavailable must fall back to tiled with notice
    from astrostack import device as _device

    monkeypatch.setattr(_device, "gpu_available", lambda: False)
    auto_out = tmp_path / "auto_tiled.fits"
    rc_auto = cli_main([
        "stack", str(frames_dir), str(auto_out),
        "--engine", "auto", "--register-grbg", "--overwrite",
    ])
    assert rc_auto == 0
    err_auto = capsys.readouterr().err
    assert "falling back to the tiled" in err_auto
    hdr = fits.getheader(auto_out)
    assert "ENGINE" not in hdr
    assert hdr["NFRAMES"] == 16
