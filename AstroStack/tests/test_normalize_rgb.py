"""R5 — per-channel normalization (``--normalize addscale-rgb``).

Root cause (vault Nợ R5, M33 987-frame master): Seestar AWB drifts the
per-frame color balance across the night (measured R−B from −113 to
+612 ADU) while scalar ``addscale`` normalizes only the total flux — and
with one-sided dither the output edge strips average a small frame
subset whose color differs from the population → the orange left band.

Contract pinned here:
*   ``addscale-rgb`` estimates per-channel (R, G, B) location/scale from
    the raw Bayer sites (G pools both green sites) and applies the SAME
    add/scale formulas per channel; the master becomes color-balanced
    even when individual frames carry big per-channel casts.
*   Scalar ``addscale`` on the same set must NOT fix the cast (contrast
    pin — the defect is real).
*   tiled and fused produce ≈equal masters on the same input (both
    engines consume the same coefficients).
*   A 2-D frame without a Bayer pattern is a LOUD StackError.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main
from astrostack.errors import StackError
from astrostack.fits_stack import _estimate_frame_normalization_cfa


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"CUDA backend unavailable: {exc}")


def _write_cfa(path: Path, data: np.ndarray) -> None:
    header = fits.Header()
    header["BAYERPAT"] = "GRBG"
    header["DATE-OBS"] = "2026-11-13T00:00:00"
    fits.PrimaryHDU(
        data=np.asarray(data, dtype=np.float32), header=header
    ).writeto(path, overwrite=True)


def _cfa_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """Downsample an (H, W, 3) RGB image into a GRBG mosaic (channels lost
    to 2x2 blocks keep their block mean)."""
    h, w, _ = rgb.shape
    r = rgb[0::2, 1::2, 0]
    b = rgb[1::2, 0::2, 2]
    g = rgb[1::2, 1::2, 1]  # one green site per block is enough here
    mosaic = np.empty((h, w), dtype=np.float64)
    mosaic[0::2, 0::2] = g[0::2, 0::2] if False else rgb[0::2, 0::2, 1]
    mosaic[0::2, 1::2] = r
    mosaic[1::2, 0::2] = b
    mosaic[1::2, 1::2] = rgb[1::2, 1::2, 1]
    return mosaic


def _cast_frames(tmp_path: Path, n: int = 4, size: int = 64):
    """Frame 0 (the normalization reference) carries an extreme per-
    channel cast — the measured M33 30s situation (frame 0 R−B = +329
    ADU vs population median +36).  Returns (paths, casts)."""
    rng = np.random.default_rng(23)
    sky = 200.0
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    casts = [(300.0, 0.0, -250.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
    yy, xx = np.mgrid[0:size, 0:size]
    star = (500.0 * np.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / 4.0)).astype(np.float64)
    for i in range(n):
        plane = sky + rng.normal(0.0, 5.0, (size, size)) + star
        rgb = np.stack(
            [plane + casts[i][0], plane + casts[i][1], plane + casts[i][2]],
            axis=-1,
        )
        _write_cfa(frames_dir / f"f{i}.fit", _cfa_from_rgb(rgb))
        paths.append(frames_dir / f"f{i}.fit")
    return paths, casts


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------


def test_cfa_estimator_sees_per_channel_cast(tmp_path):
    """The per-channel estimator must report the cast the mono one hides."""
    paths, casts = _cast_frames(tmp_path, n=4)
    locations, scales = _estimate_frame_normalization_cfa(paths, (64, 64))
    assert locations.shape == (4, 3) and scales.shape == (4, 3)
    # Frame 0 (reference) is the red outlier; the others are balanced.
    assert abs(locations[1, 0] - locations[1, 2]) < 15.0
    assert locations[0, 0] - locations[1, 0] > 200.0
    assert locations[0, 2] - locations[1, 2] < -150.0


def test_cfa_estimator_loud_on_patternless_mono(tmp_path):
    path = tmp_path / "frames" / "mono.fit"
    (tmp_path / "frames").mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=np.full((32, 32), 100.0, dtype=np.float32)).writeto(
        path, overwrite=True
    )
    with pytest.raises(StackError, match="no detectable Bayer pattern"):
        _estimate_frame_normalization_cfa([path], (32, 32))


# ---------------------------------------------------------------------------
# End-to-end: the band is fixed
# ---------------------------------------------------------------------------


def _channel_levels(master: np.ndarray) -> np.ndarray:
    # (H, W, 3) tiled or (3, H, W) fused — normalize to channel medians.
    arr = np.asarray(master, dtype=np.float64)
    if arr.shape[0] == 3 and arr.ndim == 3:
        arr = np.moveaxis(arr, 0, -1)
    return np.median(arr.reshape(-1, 3), axis=0)


def test_tiled_addscale_rgb_balances_cast_frames(tmp_path):
    paths, _ = _cast_frames(tmp_path, n=4)
    out_rgb = tmp_path / "rgb.fits"
    assert main([
        "stack", str(paths[0].parent), str(out_rgb),
        "--normalize", "addscale-rgb", "--register-grbg", "--overwrite",
    ]) == 0
    header = fits.getheader(out_rgb)
    assert header["NORM"] == "addscale-rgb"
    levels = _channel_levels(fits.getdata(out_rgb))
    # After per-channel normalization every channel sits at the reference
    # sky level (200): spread across channels must collapse.
    assert np.ptp(levels) < 25.0
    assert abs(levels.mean() - 200.0) < 25.0


def test_tiled_scalar_addscale_keeps_the_cast_contrast_pin(tmp_path):
    """The defect is real: scalar addscale cannot fix per-channel casts."""
    paths, _ = _cast_frames(tmp_path, n=4)
    out = tmp_path / "scalar.fits"
    assert main([
        "stack", str(paths[0].parent), str(out),
        "--normalize", "addscale", "--register-grbg", "--overwrite",
    ]) == 0
    levels = _channel_levels(fits.getdata(out))
    # The casts inflate the pooled MAD, so the scalar path also shrinks
    # the channels toward each other (scale crush) — but it cannot zero
    # them the way per-channel coefficients do.  The pin is therefore
    # RELATIVE against the rgb mode's own balance on the same set.
    out_rgb = tmp_path / "rgb_contrast.fits"
    assert main([
        "stack", str(paths[0].parent), str(out_rgb),
        "--normalize", "addscale-rgb", "--register-grbg", "--overwrite",
    ]) == 0
    levels_rgb = _channel_levels(fits.getdata(out_rgb))
    assert np.ptp(levels) > np.ptp(levels_rgb) + 5.0


def test_fused_addscale_rgb_matches_tiled(tmp_path):
    _cuda_usable_or_skip()
    paths, _ = _cast_frames(tmp_path, n=4)
    out_tiled = tmp_path / "tiled.fits"
    out_fused = tmp_path / "fused.fits"
    assert main([
        "stack", str(paths[0].parent), str(out_tiled),
        "--normalize", "addscale-rgb", "--register-grbg",
        "--engine", "tiled", "--overwrite",
    ]) == 0
    assert main([
        "stack", str(paths[0].parent), str(out_fused),
        "--normalize", "addscale-rgb", "--register-grbg",
        "--engine", "fused", "--overwrite",
    ]) == 0
    a = np.asarray(fits.getdata(out_tiled), dtype=np.float64)
    b = np.asarray(fits.getdata(out_fused), dtype=np.float64)
    if a.shape[0] == 3 and b.ndim == 3 and b.shape[-1] == 3:
        b = np.moveaxis(b, -1, 0)
    diff = np.abs(a - b)
    interior = diff[:, 8:-8, 8:-8]
    # Compare BACKGROUND levels only: the two engines use different
    # debayer cores (tiled VNG vs fused bilinear), so star-edge pixels
    # differ by design — the normalization contract is about levels.
    bg_mask = a[:, 8:-8, 8:-8] < 225.0
    assert float(np.nanmedian(interior)) < 2.0
    assert float(np.nanpercentile(interior[bg_mask], 99)) < 25.0


def test_fused_addscale_rgb_balances_master(tmp_path):
    _cuda_usable_or_skip()
    paths, _ = _cast_frames(tmp_path, n=4)
    out = tmp_path / "fused.fits"
    assert main([
        "stack", str(paths[0].parent), str(out),
        "--normalize", "addscale-rgb", "--register-grbg",
        "--engine", "fused", "--overwrite",
    ]) == 0
    header = fits.getheader(out)
    assert header["NORM"] == "addscale-rgb"
    assert header["ENGINE"] == "FUSED"
    levels = _channel_levels(fits.getdata(out))
    assert np.ptp(levels) < 25.0


def test_fused_loud_refuses_mixed_exposure(tmp_path):
    """R4 parity: fused refuses a mixed-exposure set like tiled does."""
    frames = tmp_path / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for i, exptime in enumerate(("30.0", "30.0", "10.0")):
        h = fits.Header()
        h["BAYERPAT"] = "GRBG"
        h["DATE-OBS"] = "2026-11-13T00:00:00"
        h["EXPTIME"] = exptime
        fits.PrimaryHDU(
            data=np.full((32, 32), 100.0, dtype=np.float32), header=h
        ).writeto(frames / f"f{i}.fit", overwrite=True)
    rc = main([
        "stack", str(frames), str(tmp_path / "out.fits"),
        "--engine", "fused", "--combine", "sigma-clip",
        "--normalize", "addscale-rgb", "--overwrite",
    ])
    assert rc != 0
    assert not (tmp_path / "out.fits").exists()


def test_analyzer_handles_uint16_bzero_raws(tmp_path):
    """R6 side-fix: analyze_fits_quality must measure real Seestar raws.

    uint16 frames with BZERO/BSCALE cannot be memory-mapped; the analyzer
    used to raise on section access, which the per-frame ``except`` in the
    --filter-* blocks swallowed — silently disabling the filters on real
    data.  The buffered fallback keeps them working.
    """
    from astrostack.quality.analyzer import analyze_fits_quality

    rng = np.random.default_rng(31)
    yy, xx = np.mgrid[0:128, 0:128]
    star = (3000.0 * np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / 9.0)).astype(
        np.float64
    )
    data = (rng.normal(500.0, 10.0, (128, 128)) + 1000.0 + star).astype(
        np.uint16
    )
    header = fits.Header()
    header["BZERO"] = 32768.0
    header["BSCALE"] = 1.0
    fits.PrimaryHDU(data=data, header=header).writeto(
        tmp_path / "raw.fit", overwrite=True
    )
    report = analyze_fits_quality(tmp_path / "raw.fit", sample_size=128)
    assert report.median_fwhm_px is not None
    assert 1.0 <= report.median_fwhm_px <= 20.0
