"""--tile-mb auto: dynamic tile sizing to 90% of free memory.

Covers:
- ``device.calculate_optimal_tile_size``: the 90% target, pipeline-stage
  working-set weights, clamping, and the VRAM/RAM probe fallbacks (all
  memory probes are monkeypatched so the tests are deterministic).
- The CLI ``--tile-mb auto`` parse path: the exact auto-tune log line and
  numeric passthrough.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import astrostack.cli as cli_module
from astrostack.cli import _infer_pipeline_stages, _tile_mb_arg, main
from astrostack.device import calculate_optimal_tile_size

AUTO_LINE = (
    "Auto-tuning tile size to 512 MB (Using 90% of 0.56 GB Available VRAM)"
)


def _write_probe_frame(path: Path) -> None:
    """One tiny frame so discovery succeeds; stacking itself is stubbed."""
    fits.PrimaryHDU(data=np.ones((2, 2), dtype=np.float32)).writeto(path)


@pytest.fixture
def fake_probes(monkeypatch: pytest.MonkeyPatch):
    """Pin the memory probes: free_vram_mb/free_ram_mb return 0 by default."""

    def set_probes(vram_mb: float, ram_mb: float = 0.0) -> None:
        monkeypatch.setattr(
            "astrostack.device._free_vram_mb", lambda: float(vram_mb)
        )
        monkeypatch.setattr(
            "astrostack.device._free_ram_mb", lambda info=None: float(ram_mb)
        )

    return set_probes


def test_targets_ninety_percent_of_free_vram(fake_probes) -> None:
    fake_probes(vram_mb=1024.0)
    assert calculate_optimal_tile_size((2000, 1500), []) == 921  # 0.9 * 1024


def test_cpu_only_falls_back_to_free_ram(fake_probes) -> None:
    fake_probes(vram_mb=0.0, ram_mb=2048.0)
    assert calculate_optimal_tile_size((2000, 1500), []) == 1843  # 0.9 * 2048


def test_defaults_to_1024mb_assumption_without_probes(fake_probes) -> None:
    fake_probes(vram_mb=0.0, ram_mb=0.0)
    assert calculate_optimal_tile_size((2000, 1500), []) == 921


def test_drizzle_stage_shrinks_tile_below_plain_budget(fake_probes) -> None:
    fake_probes(vram_mb=1024.0)
    plain = calculate_optimal_tile_size((2000, 1500), [])
    with_drizzle = calculate_optimal_tile_size((2000, 1500), ["drizzle"])
    assert with_drizzle < plain
    # Two float64 output buffers at scale**2: a large fraction of the
    # budget, far more than a rounding change.
    assert with_drizzle <= plain // 4


def test_robust_stage_weight_shrinks_tile(fake_probes) -> None:
    fake_probes(vram_mb=1024.0)
    plain = calculate_optimal_tile_size((2000, 1500), [])
    robust = calculate_optimal_tile_size((2000, 1500), ["wsc", "cfa"])
    assert robust < plain


def test_tile_mb_clamped_to_64_and_2048(fake_probes) -> None:
    fake_probes(vram_mb=8192.0)
    assert calculate_optimal_tile_size((2000, 1500), []) == 2048
    fake_probes(vram_mb=1.0)
    assert calculate_optimal_tile_size((2000, 1500), []) == 64


def test_unknown_and_empty_stages_are_ignored(fake_probes) -> None:
    fake_probes(vram_mb=1024.0)
    baseline = calculate_optimal_tile_size((2000, 1500), [])
    assert calculate_optimal_tile_size((2000, 1500), ["nonsense"]) == baseline
    assert calculate_optimal_tile_size((2000, 1500), None) == baseline


def test_invalid_image_shape_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="image_shape"):
        calculate_optimal_tile_size((0, 100), [])
    with pytest.raises(ValueError, match="image_shape"):
        calculate_optimal_tile_size("not-a-shape", [])


# ---------------------------------------------------------------------------
# CLI parse path
# ---------------------------------------------------------------------------


def test_tile_mb_arg_parser() -> None:
    assert _tile_mb_arg("auto") == "auto"
    assert _tile_mb_arg("AUTO") == "auto"
    assert _tile_mb_arg("128") == 128
    with pytest.raises(argparse.ArgumentTypeError):
        _tile_mb_arg("abc")
    with pytest.raises(argparse.ArgumentTypeError):
        _tile_mb_arg("-4")


def test_infer_pipeline_stages_mirrors_routing() -> None:
    args = argparse.Namespace(
        combine="weighted_sigma_clip",
        register_grbg=False,
        cfa_split=True,
        drizzle=True,
    )
    # cfa-split + drizzle routes to the registered path: no "cfa" stage.
    assert _infer_pipeline_stages(args) == ["wsc", "register", "drizzle"]

    args = argparse.Namespace(
        combine="median",
        register_grbg=False,
        cfa_split=True,
        drizzle=False,
    )
    assert _infer_pipeline_stages(args) == ["wsc", "cfa"]

    args = argparse.Namespace(
        combine="mean",
        register_grbg=True,
        cfa_split=False,
        drizzle=False,
    )
    assert _infer_pipeline_stages(args) == ["register"]

    args = argparse.Namespace(
        combine="sigma-clip",  # streaming, no per-frame buffers
        register_grbg=False,
        cfa_split=False,
        drizzle=False,
    )
    assert _infer_pipeline_stages(args) == []


def test_cli_tile_mb_auto_prints_exact_log_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    _write_probe_frame(input_dir / "frame.fit")
    output = tmp_path / "stack.fits"
    monkeypatch.setattr(
        "astrostack.device.calculate_optimal_tile_size",
        lambda image_shape, pipeline_stages, info=None, **kwargs: 512,
    )
    monkeypatch.setattr(
        "astrostack.fits_stack.stack_fits", lambda *args, **kwargs: None
    )

    exit_code = main(
        [
            "stack", str(input_dir), str(output),
            "--tile-mb", "auto", "--overwrite",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert AUTO_LINE in captured.out


def test_cli_tile_mb_numeric_passthrough(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    _write_probe_frame(input_dir / "frame.fit")
    output = tmp_path / "stack.fits"
    recorded: dict = {}

    def fake_stack_fits(*args, **kwargs) -> None:
        recorded.update(kwargs)

    monkeypatch.setattr("astrostack.fits_stack.stack_fits", fake_stack_fits)

    exit_code = main(
        ["stack", str(input_dir), str(output), "--tile-mb", "128"]
    )

    assert exit_code == 0
    assert recorded["tile_mb"] == 128
    assert "Auto-tuning tile size" not in capsys.readouterr().out


def test_cli_tile_mb_default_stays_adaptive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without --tile-mb the existing adaptive default path is untouched."""
    input_dir = tmp_path / "frames"
    input_dir.mkdir()
    _write_probe_frame(input_dir / "frame.fit")
    output = tmp_path / "stack.fits"
    recorded: dict = {}

    def fake_stack_fits(*args, **kwargs) -> None:
        recorded.update(kwargs)

    monkeypatch.setattr("astrostack.fits_stack.stack_fits", fake_stack_fits)

    assert main(["stack", str(input_dir), str(output)]) == 0
    assert recorded["tile_mb"] is None


def test_buffered_combiner_divides_by_n_frames(fake_probes) -> None:
    """Card 54 / item 25: a buffered combiner (median stage) holds the
    full N×tile cube — the target must be divided by N so the cube fits
    the memory pool (measured: F50 opt_wmean tile 2048 MiB → ~36 GB cube
    → swapping → 6.3× wall)."""
    fake_probes(vram_mb=1024.0)
    plain = calculate_optimal_tile_size((2000, 1500), [])
    legacy_median = calculate_optimal_tile_size((2000, 1500), ["median"])
    buffered_50 = calculate_optimal_tile_size(
        (2000, 1500), ["median"], n_frames=50
    )
    # legacy median only applied the small stage weight / 3
    assert legacy_median < plain
    # now: 921/50 ≈ 18 -> clamped to the 64 MiB floor
    assert buffered_50 == 64 or buffered_50 < legacy_median / 20
