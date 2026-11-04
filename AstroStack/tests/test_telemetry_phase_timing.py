"""Telemetry for the pre-dispatch wall-time phases of ``stack_fits``.

The ``phases`` telemetry event records an honest wall-time breakdown of
the work that runs before the tile-stacking dispatch: input inspection,
frame filtering, the auto-weight / normalization pre-passes,
registration estimation, and backend/adaptive setup. These tests pin
the event schema on tiny synthetic mono stacks (3 frames, 16x16, no
Bayer), where the only phases that must have run are the ones the chosen
CLI flags actually exercise.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrostack.cli import main

_PHASE_KEYS = (
    "phase_inspect_s",
    "phase_filter_s",
    "phase_weights_s",
    "phase_normalize_s",
    "phase_registration_s",
    "phase_setup_s",
)


def _write_frame(path: Path, data: np.ndarray) -> None:
    fits.PrimaryHDU(data=data).writeto(path, overwrite=True)


def _write_tiny_mono_frames(directory: Path, count: int) -> list[Path]:
    """Write ``count`` 16x16 mono frames (no Bayer) with noise + a star blob."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(count):
        rng = np.random.default_rng(1000 + index)
        img = rng.normal(0, 2.0, (16, 16)).astype(np.float32) + 5.0
        # One bright blob near the center (the auto-weight center crop is
        # rows/cols 4..11 of the 16x16 frame).
        img[6:9, 6:9] += 50.0
        path = directory / f"frame-{index:02d}.fits"
        _write_frame(path, img)
        paths.append(path)
    return paths


def _read_telemetry(output_dir: Path) -> list[dict]:
    log_path = output_dir / ".astrostack-telemetry.jsonl"
    assert log_path.is_file(), "telemetry sidecar missing next to output"
    return [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _assert_phases_event(records: list[dict]) -> dict:
    phases = [r for r in records if r.get("event") == "phases"]
    assert len(phases) == 1, f"expected one phases event, got {len(phases)}"
    event = phases[0]
    for key in _PHASE_KEYS:
        assert key in event, f"phases event missing {key!r}"
        value = event[key]
        assert isinstance(value, (int, float)), f"{key} is not numeric: {value!r}"
        assert math.isfinite(value), f"{key} is not finite: {value!r}"
        assert value >= 0.0, f"{key} is negative: {value!r}"
    assert event["n_frames"] == 3
    assert event["n_jobs"] == 3
    assert isinstance(event["method"], str) and event["method"]
    assert isinstance(event["device"], str) and event["device"]
    # The phases event is emitted right before the dispatch event.
    dispatch = [r for r in records if r.get("event") == "dispatch"]
    assert dispatch, "dispatch telemetry event missing"
    assert records.index(phases[0]) < records.index(dispatch[0])
    return event


def test_phases_event_records_all_pre_dispatch_phases(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    paths = _write_tiny_mono_frames(input_dir, 3)
    # Give one frame a deviant pixel so sigma-clip has something to reject.
    data = np.full((16, 16), 5.0, dtype=np.float32)
    data[3, 3] = 500.0
    _write_frame(paths[2], data)

    output = tmp_path / "stack.fits"
    rc = main(
        [
            "stack",
            str(input_dir),
            str(output),
            "--combine",
            "sigma-clip",
            "--sigma-low",
            "3",
            "--sigma-high",
            "3",
            "--sigma-iterations",
            "3",
            "--device",
            "cpu",
            "--tile-rows",
            "4",
        ]
    )
    assert rc == 0

    event = _assert_phases_event(_read_telemetry(tmp_path))
    # No filters / weights / normalization requested: those phases did not
    # run and must report exactly 0.0.
    assert event["phase_filter_s"] == 0.0
    assert event["phase_weights_s"] == 0.0
    assert event["phase_normalize_s"] == 0.0
    # Inspection touches the input files, so it must have measured real work.
    assert event["phase_inspect_s"] > 0.0


def test_phases_event_records_weights_and_normalize_prepasses(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "frames"
    _write_tiny_mono_frames(input_dir, 3)

    output = tmp_path / "weighted-stack.fits"
    rc = main(
        [
            "stack",
            str(input_dir),
            str(output),
            "--combine",
            "weighted",
            "--weight",
            "auto",
            "--normalize",
            "addscale",
            "--device",
            "cpu",
            "--tile-rows",
            "4",
        ]
    )
    assert rc == 0

    event = _assert_phases_event(_read_telemetry(tmp_path))
    # Both pre-passes run (concurrently) and must have measured real work.
    assert event["phase_weights_s"] > 0.0
    assert event["phase_normalize_s"] > 0.0
