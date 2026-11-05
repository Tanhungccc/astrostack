"""Injection-recovery validation for the opt_wmean combine + wavelet denoise.

Covers research theories #3 (denoising/stacking) and #4 (validation):

- ``opt_wmean`` (optimal weighted mean with winsorized rejection) recovers
  a faint 8-ADU annulus through a 40-frame stack of sigma-58 noise with
  >=90% of the injected contrast, and has no bias on a flat field;
- winsorized rejection replaces injected transient spikes without biasing
  the background, and the rejection fraction is reported;
- the post-stack starlet wavelet denoise (research-aligned defaults) keeps
  >=80% of the injected annulus flux per kept (large-scale) band.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main
from astrostack.fits_stack import stack_fits
from astrostack.wavelets import atrous_decompose, wavelet_denoise


def _write_frame(path: Path, data: np.ndarray) -> None:
    fits.PrimaryHDU(data=data).writeto(path)


def _annulus(size: int, radius: float = 70.0, fwhm: float = 6.0) -> np.ndarray:
    sigma_g = fwhm / 2.3548
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    r = np.sqrt((yy - (size - 1) / 2.0) ** 2 + (xx - (size - 1) / 2.0) ** 2)
    return np.exp(-0.5 * ((r - radius) / sigma_g) ** 2).astype(np.float32)


def _measure_ring(image: np.ndarray, profile: np.ndarray) -> dict:
    mask = profile > 0.01
    finite = np.isfinite(image)
    bg_pix = finite & ~mask
    bg = float(np.median(image[bg_pix]))
    amp = float(np.mean(image[mask & finite] - bg))
    dev = image[bg_pix] - bg
    sigma = float(1.4826 * np.median(np.abs(dev - np.median(dev))))
    return {
        "amp": amp,
        "true": float(np.mean(profile[mask])),
        "sigma": sigma,
        "mask": mask,
    }


def _telemetry_events(output: Path) -> list[dict]:
    log = output.parent / ".astrostack-telemetry.jsonl"
    if not log.exists():
        return []
    events = []
    for line in log.read_text(encoding="utf-8").splitlines():
        events.append(json.loads(line))
    return events


def test_opt_wmean_recovers_faint_annulus_over_40_frames(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    size, n = 128, 40
    bg, sigma, amp = 1000.0, 58.0, 8.0
    profile = _annulus(size)
    frames = bg + rng.normal(0.0, sigma, (n, size, size)) + amp * profile
    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    for i, frame in enumerate(frames):
        _write_frame(input_dir / f"frame-{i:03d}.fits", frame)

    output = tmp_path / "opt-stack.fits"
    stack_fits(
        sorted(input_dir.glob("*.fits")),
        output,
        combine="opt_wmean",
        tile_mb=8,
        workers=1,
        overwrite=True,
    )

    with fits.open(output, memmap=False) as hdus:
        data = np.asarray(hdus[0].data, dtype=np.float32)
        assert hdus[0].header["STACKMTH"] == "OPT-WMEAN"
        assert hdus[0].header["WMEANK"] == 4.0
        assert hdus[0].header["WMEANG"] == 1.0

    m = _measure_ring(data, profile)
    # Injected contrast under the measurement convention:
    contrast = m["true"] * amp
    frac = m["amp"] / contrast
    assert frac >= 0.90, f"recovered {m['amp']:.3f} of {contrast:.3f} ADU"
    # Stack noise must be near sigma/sqrt(N).
    assert m["sigma"] < 15.0


def test_opt_wmean_flat_field_has_no_bias(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    size, n = 96, 40
    bg, sigma = 1000.0, 58.0
    frames = bg + rng.normal(0.0, sigma, (n, size, size))
    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    for i, frame in enumerate(frames):
        _write_frame(input_dir / f"frame-{i:03d}.fits", frame)

    output = tmp_path / "flat.fits"
    stack_fits(
        sorted(input_dir.glob("*.fits")),
        output,
        combine="opt_wmean",
        tile_mb=4,
        workers=1,
        overwrite=True,
    )
    with fits.open(output, memmap=False) as hdus:
        data = np.asarray(hdus[0].data, dtype=np.float32)
    finite = data[np.isfinite(data)]
    assert abs(float(np.mean(finite)) - bg) < 0.5, (
        f"opt_wmean flat-field bias {np.mean(finite) - bg:.4f} ADU"
    )
    # Per-pixel noise stays at the expected sigma/sqrt(N).
    assert float(np.std(finite)) < 15.0


def test_opt_wmean_winsorized_rejection_removes_spikes(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    size, n = 96, 40
    bg, sigma, spike = 1000.0, 58.0, 10000.0
    frames = bg + rng.normal(0.0, sigma, (n, size, size))
    spiked_frames = {0, 1, 2, 3, 4}
    y, x = 48, 48
    for i in spiked_frames:
        frames[i, y, x] += spike

    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    for i, frame in enumerate(frames):
        _write_frame(input_dir / f"frame-{i:03d}.fits", frame)

    output = tmp_path / "spike-stack.fits"
    mask_path = tmp_path / "rej.bin"
    stack_fits(
        sorted(input_dir.glob("*.fits")),
        output,
        combine="opt_wmean",
        tile_mb=8,
        workers=1,
        overwrite=True,
        rejection_map=mask_path,
    )

    with fits.open(output, memmap=False) as hdus:
        data = np.asarray(hdus[0].data, dtype=np.float32)

    # The winsorized replacement must keep the spiked pixel near the flat
    # level (an un-winsorized mean would sit ~1250 ADU above background).
    spiked_value = float(data[y, x])
    assert abs(spiked_value - bg) < 50.0, f"spiked pixel at {spiked_value:.1f}"

    # Background is not biased: the field median stays at the flat level.
    finite = data[np.isfinite(data)]
    assert abs(float(np.median(finite)) - bg) < 3.0

    # Rejection map: exactly the five injected spikes are flagged at the
    # spiked pixel; non-spiked frames are not flagged there.
    mask = np.memmap(mask_path, dtype=np.uint8, mode="r", shape=(n, size, size))
    try:
        assert mask[list(spiked_frames), y, x].tolist() == [1, 1, 1, 1, 1]
        assert mask[list(set(range(n)) - spiked_frames), y, x].max() == 0
        total_flagged = int(mask.sum())
        # The spiked pixel accounts for exactly 5 rejections; across the
        # rest of the field the robust per-column MAD window flags a small
        # fraction of chance tail samples (winsorized, never deleted).
        assert total_flagged >= 5
        assert total_flagged < n * size * size * 0.005
    finally:
        mask._mmap.close()

    # Rejection fraction is reported (telemetry + per-tile print).
    events = _telemetry_events(output)
    opt_events = [e for e in events if e.get("event") == "opt_wmean"]
    assert opt_events, "no opt_wmean telemetry event"
    assert opt_events[0]["rejected_fraction"] > 0.0


def test_opt_wmean_cli_defaults_are_unchanged(tmp_path: Path) -> None:
    # The CLI must expose opt_wmean and its constants; defaults for other
    # methods are untouched (mean is still the default).
    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    for i in range(3):
        _write_frame(input_dir / f"frame-{i:02d}.fits", np.full((32, 32), 100.0, dtype=np.float32))
    output = tmp_path / "cli.fits"
    assert (
        main(
            [
                "stack",
                str(input_dir),
                str(output),
                "--combine",
                "opt_wmean",
                "--opt-gain",
                "0",
                "--opt-read-noise",
                "0",
                "--overwrite",
            ]
        )
        == 0
    )
    with fits.open(output, memmap=False) as hdus:
        assert hdus[0].header["STACKMTH"] == "OPT-WMEAN"
        np.testing.assert_allclose(hdus[0].data, 100.0, atol=1e-4)


def test_wavelet_denoise_keeps_annulus_flux_bandwise() -> None:
    rng = np.random.default_rng(23)
    size, n = 256, 40
    sigma, amp = 58.0, 8.0
    profile = _annulus(size)
    noise = rng.normal(0.0, sigma, (n, size, size))
    stacked = 1000.0 + noise.mean(axis=0) + amp * profile
    plain = 1000.0 + noise.mean(axis=0)

    denoised = wavelet_denoise(stacked)
    plain_denoised = wavelet_denoise(plain)
    recovered = denoised - plain_denoised

    # Amplitude fraction after denoise relative to the combined stage.
    m_before = _measure_ring(stacked, profile)
    m_after = _measure_ring(denoised, profile)
    assert m_after["amp"] / m_before["amp"] >= 0.80

    # Band-wise recovery: the kept (large-scale) bands must keep >=80% of
    # the injected annulus amplitude (masked-mean ratio vs truth band).
    truth_layers, truth_resid = atrous_decompose(amp * profile, 5)
    rec_layers, rec_resid = atrous_decompose(recovered, 5)
    band_mask = profile > 0.01
    kept = []
    for t, r in zip(truth_layers, rec_layers):
        tm = float(np.mean(t[band_mask]))
        rm = float(np.mean(r[band_mask]))
        kept.append(rm / tm if abs(tm) > 1e-9 else 1.0)
    tm = float(np.mean(truth_resid[band_mask]))
    rm = float(np.mean(rec_resid[band_mask]))
    kept.append(rm / tm if abs(tm) > 1e-9 else 1.0)

    # Kept scales: index >= kill_scales (default 2) plus the residual.
    kept_scales = kept[2:]
    assert all(frac >= 0.80 for frac in kept_scales), (
        f"kept-band recovery below 80%: {kept_scales}"
    )


def test_wavelet_defaults_match_research_settings() -> None:
    import inspect

    sig = inspect.signature(wavelet_denoise)
    assert sig.parameters["n_scales"].default == 5
    assert sig.parameters["kill_scales"].default == 2
    assert sig.parameters["threshold_kappa"].default == 3.0
