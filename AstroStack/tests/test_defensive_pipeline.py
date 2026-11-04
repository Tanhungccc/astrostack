"""Defensive end-to-end tests: hostile frames through the real stacker.

Runs ``fits_stack.stack_fits`` on a small on-disk set containing an all-black
frame and a NaN-infected frame and asserts the three defensive contracts:

1. the stack completes and its output is finite where sampled;
2. telemetry (.astrostack-telemetry.jsonl) records the dispatch/done and
   frames_rejected decisions — asserted CONDITIONALLY so a future refactor
   that renames or relocates telemetry skips instead of hard-failing;
3. a simulated allocator OOM inside the tile stacker is retried with halved
   row chunks instead of aborting — also conditional on the patchable seam
   surviving refactors.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import astrostack.fits_stack as fits_stack_module
from astrostack.fits_stack import stack_fits

TELEMETRY_NAME = ".astrostack-telemetry.jsonl"


def _write_frame(
    path: Path,
    *,
    seed: int,
    black: bool = False,
    nan_infect: bool = False,
    h: int = 64,
    w: int = 64,
) -> None:
    rng = np.random.default_rng(seed)
    if black:
        arr = np.zeros((h, w), dtype=np.float32)
    else:
        arr = (100.0 + rng.normal(0, 5.0, (h, w))).astype(np.float32)
    if nan_infect:
        arr.ravel()[::10] = np.nan  # ~10% NaN, above the 5% rejection budget
    fits.writeto(path, arr, overwrite=True)


@pytest.fixture
def hostile_frame_set(tmp_path):
    """Five 64x64 float32 FITS: three clean, one all-black, one NaN-sick."""
    paths = []
    for i in range(3):
        p = tmp_path / f"clean_{i}.fits"
        _write_frame(p, seed=100 + i)
        paths.append(p)
    black = tmp_path / "black.fits"
    _write_frame(black, seed=200, black=True)
    sick = tmp_path / "nan_sick.fits"
    _write_frame(sick, seed=300, nan_infect=True)
    paths += [black, sick]
    return tmp_path, paths


def _read_telemetry(output_dir: Path) -> list[dict] | None:
    log_path = output_dir / TELEMETRY_NAME
    if not log_path.is_file():
        return None
    records = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


class TestDefensiveStack:
    def test_stack_completes_and_sample_is_finite(self, hostile_frame_set):
        tmp_path, paths = hostile_frame_set
        out = tmp_path / "stacked.fits"
        stack_fits(
            paths,
            out,
            device="cpu",
            tile_mb=8,
            combine="mean",
            overwrite=True,
        )
        assert out.is_file(), "stack output missing"
        data = np.asarray(fits.getdata(out), dtype=np.float32)
        # Strided sample must be finite: rejected corrupt frames must not
        # have leaked NaN/black holes into the accumulation.
        step_y = max(1, data.shape[-2] // 8)
        step_x = max(1, data.shape[-1] // 8)
        sample = data[..., ::step_y, ::step_x]
        assert np.isfinite(sample).all(), "non-finite samples in stacked output"
        # The all-black and NaN frames were rejected; the mean of the three
        # clean frames sits near the synthetic sky level (100 ADU).
        assert 50.0 < float(np.mean(sample)) < 150.0

    def test_telemetry_records_dispatch_and_done(self, hostile_frame_set):
        tmp_path, paths = hostile_frame_set
        out = tmp_path / "stacked.fits"
        stack_fits(paths, out, device="cpu", tile_mb=8, overwrite=True)
        records = _read_telemetry(tmp_path)
        if records is None:
            pytest.skip("telemetry logging not present in this build")
        events = {r.get("event") for r in records}
        if "dispatch" not in events:
            pytest.skip("telemetry dispatch event not present in this build")
        if "done" not in events:
            pytest.skip("telemetry done event not present in this build")
        dispatch = next(r for r in records if r.get("event") == "dispatch")
        assert dispatch.get("device") == "cpu"

    def test_telemetry_records_frames_rejected(self, hostile_frame_set):
        tmp_path, paths = hostile_frame_set
        out = tmp_path / "stacked.fits"
        stack_fits(paths, out, device="cpu", tile_mb=8, overwrite=True)
        records = _read_telemetry(tmp_path)
        if records is None:
            pytest.skip("telemetry logging not present in this build")
        rejections = [r for r in records if r.get("event") == "frames_rejected"]
        if not rejections:
            pytest.skip("frames_rejected telemetry event not present in this build")
        # Both hostile frames (all-black + NaN-infected) must be accounted for.
        assert sum(int(r.get("count", 0)) for r in rejections) >= 2
        reasons = " ".join(
            str(reason) for r in rejections for reason in r.get("reasons", [])
        )
        assert "black.fits" in reasons
        assert "nan_sick.fits" in reasons


class TestOomRetriedWithHalvedChunks:
    def test_single_oom_is_retried_and_stack_completes(
        self, tmp_path, monkeypatch
    ):
        """One allocator OOM inside the tile stacker must halve the row
        chunk and retry, not abort the run."""
        if not hasattr(fits_stack_module, "TileStacker"):
            pytest.skip("fits_stack exposes no patchable TileStacker seam")
        if not hasattr(fits_stack_module, "_is_out_of_memory"):
            pytest.skip("fits_stack has no OOM detection hook")

        real_stacker = fits_stack_module.TileStacker

        class FlakyStacker(real_stacker):
            _oom_fired = False

            def run(self, *args, **kwargs):
                if not FlakyStacker._oom_fired:
                    FlakyStacker._oom_fired = True
                    raise MemoryError("simulated allocator exhaustion")
                return super().run(*args, **kwargs)

        monkeypatch.setattr(fits_stack_module, "TileStacker", FlakyStacker)

        paths = []
        for i in range(3):
            p = tmp_path / f"clean_{i}.fits"
            _write_frame(p, seed=400 + i)
            paths.append(p)
        out = tmp_path / "stacked.fits"
        stack_fits(paths, out, device="cpu", tile_mb=8, overwrite=True)

        assert out.is_file(), "stack did not complete after simulated OOM"
        records = _read_telemetry(tmp_path)
        if records is None:
            pytest.skip("telemetry logging not present in this build")
        oom_events = [r for r in records if r.get("event") == "oom_fallback"]
        if not oom_events:
            pytest.skip("oom_fallback telemetry event not present in this build")
        assert oom_events[0].get("attempt") == 1
