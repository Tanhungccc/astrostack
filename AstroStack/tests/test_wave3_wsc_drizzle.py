"""Wave 3: weighted sigma clipping CLI, rejection-map sidecars, drizzle CLI.

Covers:
- ``--combine weighted_sigma_clip``: median+MAD acceptance mask, weighted
  survivor mean, spike suppression, crisp-frame dominance vs plain mean,
  header cards and the ``wsc`` telemetry event.
- ``--rejection-map``: sigma-clip / winsorized-sigma / weighted_sigma_clip
  record the injected spike samples; mean writes an all-false sidecar.
- ``--drizzle``: output resolution scaling, registration-derived dither
  shifts, and the anti-cancellation interaction — a satellite spike that a
  rejection map flags never re-enters the drizzled result, while the same
  run without the map shows it.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main

BASE = 10.0


def _write_frame(path: Path, data: np.ndarray, *, grbg: bool = False) -> None:
    hdu = fits.PrimaryHDU(data=np.asarray(data, dtype=np.float32))
    if grbg:
        hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(path)


def _write_flat_frames(
    directory: Path,
    count: int,
    *,
    base: float = BASE,
    spikes: dict[int, dict[tuple[int, int], float]] | None = None,
    grbg: bool = False,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    spikes = spikes or {}
    for index in range(count):
        data = np.full((64, 64), base, dtype=np.float32)
        for (y, x), value in spikes.get(index, {}).items():
            data[y, x] = value
        _write_frame(directory / f"frame-{index:02d}.fits", data, grbg=grbg)


def _stack(input_dir: Path, output: Path, *extra: str) -> int:
    return main(
        [
            "stack",
            str(input_dir),
            str(output),
            "--device",
            "cpu",
            "--tile-rows",
            "3",
            *extra,
        ]
    )


def _read_output(path: Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path, memmap=False) as hdus:
        return np.asarray(hdus[0].data, dtype=np.float32), hdus[0].header


def _read_rejection_map(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    mm = np.memmap(path, dtype=np.uint8, mode="r", shape=shape)
    return np.asarray(mm)


def _write_quality_scores(path: Path, scores: list[float]) -> None:
    path.write_text(json.dumps(scores), encoding="utf-8")


def _write_starfield_grbg(directory: Path) -> list[Path]:
    """Four 64x64 GRBG mosaics with a 3-star field and subpixel dither.

    The reference is the star field; frames 1-3 are warped by known
    subpixel sensor shifts (natural dither). Frame 2 carries a bright
    satellite STREAK (row 41, columns 36-46) injected after warping — a
    long streak survives the built-in cosmetic hot-pixel repair (its
    interior pixels are never the local same-colour maximum), so it is a
    genuine rejection-map candidate.
    """
    directory.mkdir(parents=True, exist_ok=True)
    height = width = 64
    y, x = np.indices((height, width), dtype=np.float32)
    reference = np.full((height, width), 0.1, dtype=np.float32)
    rng = np.random.default_rng(11)
    for sx, sy, amplitude in ((30, 30, 50.0), (14, 48, 25.0), (50, 12, 18.0)):
        reference += amplitude * np.exp(
            -((x - sx) ** 2 + (y - sy) ** 2) / (2 * 2.0**2)
        )
    reference += rng.normal(0, 0.02, reference.shape).astype(np.float32)

    shifts = [(0.0, 0.0), (1.3, -0.7), (-0.9, 0.6), (0.4, 1.2)]
    paths: list[Path] = []
    for index, (dx, dy) in enumerate(shifts):
        data = reference
        if dx or dy:
            data = cv2.warpAffine(
                reference,
                np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32),
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.1,
            ).astype(np.float32)
        if index == 2:
            data[41, 36:47] = 10000.0  # satellite streak (row 41, cols 36-46)
        path = directory / f"frame-{index:02d}.fits"
        _write_frame(path, data, grbg=True)
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# --combine weighted_sigma_clip
# ---------------------------------------------------------------------------


def test_wsc_suppresses_spikes_and_prefers_crisp_frames(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    # Frame 0 is off-balance (base 20) and carries two spikes; frames 1-3
    # are crisp (base 10). Weights strongly favor the crisp frames.
    input_dir.mkdir(parents=True, exist_ok=True)
    off = np.full((64, 64), 20.0, dtype=np.float32)
    off[5, 5] = 1000.0
    off[9, 9] = -500.0
    _write_frame(input_dir / "frame-00.fits", off)
    for index in range(1, 4):
        _write_frame(
            input_dir / f"frame-{index:02d}.fits",
            np.full((64, 64), BASE, dtype=np.float32),
        )

    quality = tmp_path / "weights.json"
    _write_quality_scores(quality, [0.1, 1.0, 1.0, 1.0])

    wsc_output = tmp_path / "wsc.fits"
    mean_output = tmp_path / "mean.fits"
    assert (
        _stack(
            input_dir,
            wsc_output,
            "--combine",
            "weighted_sigma_clip",
            "--quality-from",
            str(quality),
        )
        == 0
    )
    assert _stack(input_dir, mean_output, "--combine", "mean") == 0

    wsc_data, wsc_header = _read_output(wsc_output)
    mean_data, _ = _read_output(mean_output)

    assert wsc_header["STACKMTH"] == "WEIGHTED-SIGMA-CLIP"
    assert wsc_header["fromSCLIP"] == 1
    assert wsc_header["WHTSRC"] == "FILE"
    assert wsc_header["SIGLOW"] == pytest.approx(3.0)
    assert wsc_header["SIGHIGH"] == pytest.approx(3.0)

    # Spikes are rejected: the survivor mean returns to the crisp base.
    assert wsc_data[5, 5] == pytest.approx(BASE, abs=1e-3)
    assert wsc_data[9, 9] == pytest.approx(BASE, abs=1e-3)
    # The off-balance frame (base 20) is rejected everywhere, so crisp
    # frames dominate: 10, not the plain mean's 12.5.
    assert wsc_data[10, 10] == pytest.approx(BASE, abs=1e-3)
    assert mean_data[10, 10] == pytest.approx(12.5, abs=1e-3)
    assert abs(mean_data[5, 5] - BASE) > 200.0
    assert np.isfinite(wsc_data).all()

    # The wsc telemetry event records the rejected fraction.
    telemetry = tmp_path / ".astrostack-telemetry.jsonl"
    assert telemetry.is_file()
    events = [
        json.loads(line)
        for line in telemetry.read_text(encoding="utf-8").splitlines()
    ]
    wsc_events = [e for e in events if e.get("event") == "wsc"]
    assert wsc_events
    assert 0.0 < wsc_events[-1]["rejected_fraction"] < 1.0


def test_wsc_all_zero_weights_fall_back_to_survivor_mean(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 4, spikes={0: {(5, 5): 1000.0}})
    quality = tmp_path / "weights.json"
    _write_quality_scores(quality, [0.0, 0.0, 0.0, 0.0])

    output = tmp_path / "wsc.fits"
    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "weighted_sigma_clip",
            "--quality-from",
            str(quality),
        )
        == 0
    )
    data, _ = _read_output(output)
    assert np.isfinite(data).all()
    assert data[5, 5] == pytest.approx(BASE, abs=1e-3)


def test_wsc_demotes_below_three_frames(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 2)
    output = tmp_path / "wsc.fits"
    assert (
        _stack(input_dir, output, "--combine", "weighted_sigma_clip") == 0
    )
    _data, header = _read_output(output)
    assert header["STACKMTH"] == "MEDIAN"


# ---------------------------------------------------------------------------
# --rejection-map sidecar
# ---------------------------------------------------------------------------


def test_rejection_map_sigma_clip_marks_spike_samples(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    # 16 frames: 15 clean, frame 0 carries one spike. Mean-based sigma
    # clipping needs enough clean frames for the spike to exceed 3 sigma.
    _write_flat_frames(
        input_dir, 16, spikes={0: {(5, 5): 1000.0}}
    )
    output = tmp_path / "stack.fits"
    rejection_map = tmp_path / "r.map"
    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "sigma-clip",
            "--rejection-map",
            str(rejection_map),
        )
        == 0
    )
    mask = _read_rejection_map(rejection_map, (16, 64, 64))
    assert mask.dtype == np.uint8
    assert mask.shape == (16, 64, 64)
    assert mask[0, 5, 5] == 1
    assert int(mask.sum()) == 1
    data, header = _read_output(output)
    assert header["STACKMTH"] == "SIGMA-CLIP"
    assert data[5, 5] == pytest.approx(BASE, abs=1e-3)


def test_rejection_map_winsorized_marks_spike_samples(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(
        input_dir, 16, spikes={0: {(5, 5): 1000.0}}
    )
    output = tmp_path / "stack.fits"
    rejection_map = tmp_path / "w.map"
    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "winsorized-sigma",
            "--rejection-map",
            str(rejection_map),
        )
        == 0
    )
    mask = _read_rejection_map(rejection_map, (16, 64, 64))
    assert mask[0, 5, 5] == 1
    assert int(mask.sum()) == 1
    data, _ = _read_output(output)
    # Winsorization caps rather than removes; the spike must be gone from
    # the combined value anyway.
    assert data[5, 5] < 100.0


def test_rejection_map_weighted_sigma_clip_marks_spike_samples(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 4, spikes={0: {(5, 5): 1000.0}})
    output = tmp_path / "stack.fits"
    rejection_map = tmp_path / "wsc.map"
    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "weighted_sigma_clip",
            "--rejection-map",
            str(rejection_map),
        )
        == 0
    )
    mask = _read_rejection_map(rejection_map, (4, 64, 64))
    assert mask[0, 5, 5] == 1
    assert int(mask.sum()) == 1


def test_rejection_map_mean_is_all_false(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 4, spikes={0: {(5, 5): 1000.0}})
    output = tmp_path / "stack.fits"
    rejection_map = tmp_path / "m.map"
    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "mean",
            "--rejection-map",
            str(rejection_map),
        )
        == 0
    )
    mask = _read_rejection_map(rejection_map, (4, 64, 64))
    assert int(mask.sum()) == 0


# ---------------------------------------------------------------------------
# --drizzle
# ---------------------------------------------------------------------------


def _drizzle_run(
    input_dir: Path,
    output: Path,
    *,
    rejection_map: Path | None,
    combine: str,
) -> int:
    args = [
        "--register-grbg",
        "--combine",
        combine,
        "--drizzle",
        "--drizzle-scale",
        "2.0",
        "--drizzle-pixfrac",
        "0.9",
    ]
    if rejection_map is not None:
        args += ["--rejection-map", str(rejection_map)]
    return _stack(input_dir, output, *args)


def test_drizzle_scale_shape_and_satellite_suppression(
    tmp_path: Path,
) -> None:
    frames = tmp_path / "frames"
    _write_starfield_grbg(frames)

    with_map = tmp_path / "drizzle-with.fits"
    rejection_map = tmp_path / "drizzle.map"
    assert _drizzle_run(
        frames,
        with_map,
        rejection_map=rejection_map,
        combine="weighted_sigma_clip",
    ) == 0

    without_map = tmp_path / "drizzle-without.fits"
    assert _drizzle_run(
        frames, without_map, rejection_map=None, combine="mean"
    ) == 0

    with_data, with_header = _read_output(with_map)
    without_data, _ = _read_output(without_map)

    # Output grid is supersampled: 64x64 -> 128x128 per channel.
    assert with_data.shape == (3, 128, 128)
    assert without_data.shape == (3, 128, 128)
    assert with_header["DRIZZLE"] is True
    assert with_header["DRIZSC"] == pytest.approx(2.0)
    assert with_header["DRZPFR"] == pytest.approx(0.9)
    assert with_header["STACKMTH"] == "DRIZZLE"

    # The field is recovered (finite in the interior) in both runs.
    assert np.isfinite(with_data).mean() > 0.95
    assert np.isfinite(without_data).mean() > 0.95
    assert np.nanmax(with_data) > 5.0  # the star survives
    assert np.nanmax(without_data) > 5.0

    # The satellite streak must appear WITHOUT the rejection map (the
    # registration resampling + drizzle dilute the thin 10000 line to
    # hundreds of ADU, far above the star field).
    assert np.nanmax(without_data) > 500.0
    # ... and must be absent WITH it (rejected flux never re-enters).
    assert np.nanmax(with_data) < 200.0
    # The map application is the deciding interaction: the largest
    # with-vs-without difference sits at the streak footprint.
    diff = without_data - with_data
    assert np.nanmax(diff) > 400.0


def test_drizzle_consumes_existing_rejection_map_without_rewriting(
    tmp_path: Path,
) -> None:
    frames = tmp_path / "frames"
    _write_starfield_grbg(frames)

    # Produce the rejection-map sidecar with a normal stacking run.
    pre_map = tmp_path / "pre.map"
    pre_stack = tmp_path / "pre.fits"
    assert (
        _stack(
            frames,
            pre_stack,
            "--register-grbg",
            "--combine",
            "weighted_sigma_clip",
            "--rejection-map",
            str(pre_map),
        )
        == 0
    )
    before = pre_map.read_bytes()

    # The drizzle pass consumes the existing map (read-only) — the file is
    # not truncated or rewritten, and the streak is suppressed.
    output = tmp_path / "drizzle.fits"
    assert (
        _drizzle_run(
            frames, output, rejection_map=pre_map, combine="mean"
        )
        == 0
    )
    data, header = _read_output(output)
    assert header["DRIZZLE"] is True
    assert np.nanmax(data) < 200.0
    assert pre_map.read_bytes() == before


def test_drizzle_consumes_fits_rejection_map_without_rewriting(
    tmp_path: Path,
) -> None:
    frames = tmp_path / "frames"
    _write_starfield_grbg(frames)

    # A normal stacking run writes both the uint8 sidecar and the FITS
    # rejection image; the drizzle pass consumes the FITS variant read-only.
    pre_map = tmp_path / "pre.map"
    pre_stack = tmp_path / "pre.fits"
    assert (
        _stack(
            frames,
            pre_stack,
            "--register-grbg",
            "--combine",
            "weighted_sigma_clip",
            "--rejection-map",
            str(pre_map),
        )
        == 0
    )
    pre_fits = tmp_path / "pre_rej.fits"
    assert pre_fits.is_file()
    before_fits = pre_fits.read_bytes()
    before_map = pre_map.read_bytes()

    # The drizzle pass consumes the existing FITS image (read-only): the
    # files are not truncated or rewritten, and the streak is suppressed.
    output = tmp_path / "drizzle-fits.fits"
    assert (
        _drizzle_run(
            frames, output, rejection_map=pre_fits, combine="mean"
        )
        == 0
    )
    data, header = _read_output(output)
    assert header["DRIZZLE"] is True
    assert header["STACKMTH"] == "DRIZZLE"
    assert np.isfinite(data).mean() > 0.95
    assert np.nanmax(data) < 200.0
    assert pre_fits.read_bytes() == before_fits
    assert pre_map.read_bytes() == before_map


def test_drizzle_requires_registration(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 4, grbg=True)
    output = tmp_path / "no-reg.fits"
    assert _stack(input_dir, output, "--drizzle") == 2
    assert not output.exists()


def test_drizzle_without_enough_dither_still_finite(tmp_path: Path) -> None:
    # All frames identical (zero dither): drizzle must still produce a
    # finite, properly scaled image. Registration needs real structure, so
    # reuse the starfield and make every frame identical to the reference.
    frames = tmp_path / "frames"
    paths = _write_starfield_grbg(frames)
    reference_data = fits.getdata(paths[0])
    for index in (1, 2, 3):
        data = reference_data.copy()
        if index == 2:
            data[41, 36:47] = 10000.0
        fits.PrimaryHDU(data=data, header=fits.getheader(paths[0])).writeto(
            paths[index], overwrite=True
        )
    output = tmp_path / "drizzle.fits"
    assert _drizzle_run(frames, output, rejection_map=None, combine="mean") == 0
    data, header = _read_output(output)
    assert data.shape == (3, 128, 128)
    assert header["DRIZZLE"] is True
    assert np.isfinite(data).mean() > 0.95


# ---------------------------------------------------------------------------
# CLI smoke (task 5)
# ---------------------------------------------------------------------------


def test_cli_smoke_wsc_auto_weight_and_rejection_map(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 5, spikes={0: {(5, 5): 1000.0}})
    output = tmp_path / "smoke.fits"
    rejection_map = tmp_path / "smoke.map"
    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "weighted_sigma_clip",
            "--weight",
            "auto",
            "--rejection-map",
            str(rejection_map),
        )
        == 0
    )
    data, header = _read_output(output)
    assert header["STACKMTH"] == "WEIGHTED-SIGMA-CLIP"
    assert header["WHTSRC"] == "AUTO"
    assert np.isfinite(data).all()
    assert data[5, 5] == pytest.approx(BASE, abs=1e-3)
    mask = _read_rejection_map(rejection_map, (5, 64, 64))
    assert mask[0, 5, 5] == 1


def test_cli_smoke_drizzle(tmp_path: Path) -> None:
    frames = tmp_path / "frames"
    _write_starfield_grbg(frames)
    output = tmp_path / "drizzle-smoke.fits"
    assert _drizzle_run(frames, output, rejection_map=None, combine="mean") == 0
    data, header = _read_output(output)
    assert data.shape == (3, 128, 128)
    assert header["DRIZZLE"] is True
