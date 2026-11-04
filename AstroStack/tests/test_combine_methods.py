"""Tests for the newly wired out-of-core combination methods.

Covers --combine median / weighted / linear-fit and the Siril-exact
mad / median-sigma / percentile rejection methods on the streaming CLI
stack path, the guards.precheck_stack_method fallback for tiny stacks,
and the --quality-from per-frame weight file.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.backends import CpuBackend
from astrostack.cli import main
from astrostack.fits_stack import (
    StackError,
    _LinearFitTileCombiner,
    _MedianTileCombiner,
    _SirilRejectionTileCombiner,
    _WeightedTileCombiner,
    _assert_tile_ownership,
    _MinMaxSumTileCombiner,
    _compute_auto_weights,
    _siril_gesd_critical_value,
    _siril_gesd_rejection,
    _siril_mad_sigma_rejection,
    _stack_tile_shape,
    stack_fits,
)

BASE_VALUE = 10.0


def _write_frame(path: Path, data: np.ndarray) -> None:
    fits.PrimaryHDU(data=data).writeto(path)


def _write_flat_frames(
    directory: Path,
    count: int,
    *,
    spikes: dict[int, dict[tuple[int, int], float]] | None = None,
) -> None:
    """Write ``count`` constant 64x64 frames; ``spikes`` maps frame index to
    ``{(y, x): value}`` overrides applied on top of the constant base."""
    directory.mkdir(parents=True, exist_ok=True)
    spikes = spikes or {}
    for index in range(count):
        data = np.full((64, 64), BASE_VALUE, dtype=np.float32)
        for (y, x), value in spikes.get(index, {}).items():
            data[y, x] = value
        _write_frame(directory / f"frame-{index:02d}.fits", data)


def _stack(
    input_dir: Path,
    output: Path,
    *extra: str,
) -> int:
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


def test_median_combine_suppresses_outlier_spikes(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(
        input_dir,
        8,
        spikes={0: {(5, 5): 1000.0, (9, 9): -500.0}},
    )
    median_output = tmp_path / "median.fits"
    mean_output = tmp_path / "mean.fits"

    assert _stack(input_dir, median_output, "--combine", "median") == 0
    assert _stack(input_dir, mean_output, "--combine", "mean") == 0

    median_data, median_header = _read_output(median_output)
    mean_data, _ = _read_output(mean_output)

    assert median_header["STACKMTH"] == "MEDIAN"
    assert np.isfinite(median_data).all()
    # Outlier pixels: exact median suppresses both spikes, the plain mean
    # is dragged far away.
    assert median_data[5, 5] == pytest.approx(BASE_VALUE, abs=1e-4)
    assert median_data[9, 9] == pytest.approx(BASE_VALUE, abs=1e-4)
    assert abs(mean_data[5, 5] - BASE_VALUE) > 100.0
    assert abs(mean_data[9, 9] - BASE_VALUE) > 50.0
    np.testing.assert_allclose(median_data, np.full((64, 64), BASE_VALUE))


def test_median_combine_single_frame(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 1)
    output = tmp_path / "stack.fits"

    assert _stack(input_dir, output, "--combine", "median") == 0

    data, header = _read_output(output)
    assert header["STACKMTH"] == "MEDIAN"
    np.testing.assert_allclose(data, np.full((64, 64), BASE_VALUE))


def test_weighted_combine_suppresses_low_quality_outlier(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(
        input_dir,
        4,
        spikes={3: {(7, 7): 1000.0}},
        # Frame 3 is uniformly elevated AND carries the spike.
    )
    # Raise frame 3's whole field to 30.
    elevated = input_dir / "frame-03.fits"
    with fits.open(elevated, memmap=False) as hdus:
        data = np.asarray(hdus[0].data, dtype=np.float32) + 20.0
        header = hdus[0].header.copy()
    fits.PrimaryHDU(data=data, header=header).writeto(elevated, overwrite=True)

    scores_file = tmp_path / "scores.json"
    scores_file.write_text(
        json.dumps([100.0, 100.0, 100.0, 0.001]), encoding="utf-8"
    )
    weighted_output = tmp_path / "weighted.fits"
    mean_output = tmp_path / "mean.fits"

    assert (
        _stack(
            input_dir,
            weighted_output,
            "--combine",
            "weighted",
            "--quality-from",
            str(scores_file),
        )
        == 0
    )
    assert _stack(input_dir, mean_output, "--combine", "mean") == 0

    weighted_data, weighted_header = _read_output(weighted_output)
    mean_data, _ = _read_output(mean_output)

    assert weighted_header["STACKMTH"] == "WEIGHTED"
    assert weighted_header["WHTSRC"] == "FILE"
    assert np.isfinite(weighted_data).all()
    # The low-quality frame is pulled toward zero weight, so both its
    # elevated field and its hot pixel vanish; the mean keeps them.
    assert weighted_data[20, 20] == pytest.approx(BASE_VALUE, abs=0.05)
    assert weighted_data[7, 7] < BASE_VALUE + 0.1
    assert abs(mean_data[20, 20] - BASE_VALUE) > 4.0
    assert abs(mean_data[7, 7] - BASE_VALUE) > 100.0


def test_weighted_zero_score_drops_frame(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 3, spikes={2: {(4, 4): 1000.0}})
    scores_file = tmp_path / "scores.json"
    scores_file.write_text(json.dumps([1.0, 1.0, 0.0]), encoding="utf-8")
    output = tmp_path / "stack.fits"

    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "weighted",
            "--quality-from",
            str(scores_file),
        )
        == 0
    )

    data, _ = _read_output(output)
    assert np.isfinite(data).all()
    np.testing.assert_allclose(data, np.full((64, 64), BASE_VALUE))


def test_weighted_uniform_weights_match_mean(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 3, spikes={1: {(6, 6): 400.0}})
    weighted_output = tmp_path / "weighted.fits"
    mean_output = tmp_path / "mean.fits"

    assert _stack(input_dir, weighted_output, "--combine", "weighted") == 0
    assert _stack(input_dir, mean_output, "--combine", "mean") == 0

    weighted_data, weighted_header = _read_output(weighted_output)
    mean_data, _ = _read_output(mean_output)

    assert weighted_header["STACKMTH"] == "WEIGHTED"
    assert weighted_header["WHTSRC"] == "UNIFORM"
    # Uniform weights must reproduce the mean exactly.
    np.testing.assert_allclose(weighted_data, mean_data, rtol=1e-6)
    captured = capsys.readouterr()
    assert "uniform weights" in captured.err


def test_quality_from_wrong_count_is_rejected(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 3)
    scores_file = tmp_path / "scores.json"
    scores_file.write_text(json.dumps([50.0, 50.0]), encoding="utf-8")
    output = tmp_path / "stack.fits"

    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "weighted",
            "--quality-from",
            str(scores_file),
        )
        == 2
    )
    assert not output.exists()


def test_quality_from_non_list_is_rejected(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 2)
    scores_file = tmp_path / "scores.json"
    scores_file.write_text(json.dumps({"a": 1.0}), encoding="utf-8")
    output = tmp_path / "stack.fits"

    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "weighted",
            "--quality-from",
            str(scores_file),
        )
        == 2
    )
    assert not output.exists()


def test_quality_from_non_numeric_entry_is_rejected(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 2)
    scores_file = tmp_path / "scores.json"
    scores_file.write_text(
        json.dumps([50.0, "excellent"]), encoding="utf-8"
    )
    output = tmp_path / "stack.fits"

    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "weighted",
            "--quality-from",
            str(scores_file),
        )
        == 2
    )
    assert not output.exists()


def test_quality_from_requires_weighted(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 3)
    scores_file = tmp_path / "scores.json"
    scores_file.write_text(json.dumps([50.0, 50.0, 50.0]), encoding="utf-8")
    output = tmp_path / "stack.fits"

    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "mean",
            "--quality-from",
            str(scores_file),
        )
        == 2
    )
    assert not output.exists()


def test_weighted_all_non_positive_scores_fall_back_to_uniform(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 3)
    scores_file = tmp_path / "scores.json"
    scores_file.write_text(json.dumps([-1.0, 0.0, -5.0]), encoding="utf-8")
    output = tmp_path / "stack.fits"

    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "weighted",
            "--quality-from",
            str(scores_file),
        )
        == 0
    )

    data, header = _read_output(output)
    assert header["WHTSRC"] == "FILE"
    assert np.isfinite(data).all()
    captured = capsys.readouterr()
    assert "non-positive" in captured.err


def test_precheck_fallback_two_frame_sigma_clip_via_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 2)
    # Make the two frames distinguishable: median of 10 and 20 is 15.
    second = input_dir / "frame-01.fits"
    with fits.open(second, memmap=False) as hdus:
        data = np.full((64, 64), 20.0, dtype=np.float32)
        header = hdus[0].header.copy()
    fits.PrimaryHDU(data=data, header=header).writeto(second, overwrite=True)
    output = tmp_path / "stack.fits"

    assert _stack(input_dir, output, "--combine", "sigma-clip") == 0

    data, header = _read_output(output)
    assert header["STACKMTH"] == "MEDIAN"
    np.testing.assert_allclose(data, np.full((64, 64), 15.0))
    captured = capsys.readouterr()
    assert "falling back to 'median'" in captured.err


def test_precheck_fallback_two_frame_winsorized_via_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 2)
    output = tmp_path / "stack.fits"

    assert (
        _stack(input_dir, output, "--combine", "winsorized-sigma") == 0
    )

    data, header = _read_output(output)
    assert header["STACKMTH"] == "MEDIAN"
    assert np.isfinite(data).all()
    captured = capsys.readouterr()
    assert "falling back to 'median'" in captured.err


def test_precheck_fallback_direct_stack_fits(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 2)
    paths = sorted(input_dir.glob("*.fits"))
    fallback_output = tmp_path / "fallback.fits"

    stack_fits(
        paths,
        fallback_output,
        combine="sigma-clip",
        allow_method_fallback=True,
    )
    data, header = _read_output(fallback_output)
    assert header["STACKMTH"] == "MEDIAN"
    assert np.isfinite(data).all()

    # Backward compat: without the flag the library contract still raises.
    with pytest.raises(StackError, match="at least 3 input frames"):
        stack_fits(paths, tmp_path / "strict.fits", combine="sigma-clip")


def test_precheck_fallback_after_corrupt_frame_rejection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 2)
    # Two all-black constant frames are rejected as corrupt, leaving the
    # 2 usable frames below the sigma-family minimum.
    for index in range(2, 4):
        _write_frame(
            input_dir / f"frame-{index:02d}.fits",
            np.zeros((64, 64), dtype=np.float32),
        )
    output = tmp_path / "stack.fits"

    assert _stack(input_dir, output, "--combine", "sigma-clip") == 0

    data, header = _read_output(output)
    assert header["STACKMTH"] == "MEDIAN"
    assert np.isfinite(data).all()
    captured = capsys.readouterr()
    assert "falling back to 'median'" in captured.err

    # Strict library mode keeps raising after rejection.
    strict_output = tmp_path / "strict.fits"
    with pytest.raises(StackError, match="at least 3 usable frames"):
        stack_fits(
            sorted(input_dir.glob("*.fits")),
            strict_output,
            combine="sigma-clip",
        )


def test_linear_fit_rejects_spikes(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(
        input_dir,
        8,
        spikes={0: {(5, 5): 1000.0, (9, 9): -500.0}},
    )
    linfit_output = tmp_path / "linfit.fits"
    mean_output = tmp_path / "mean.fits"

    # A single outlier among 8 samples sits at ~2.65 sigma around the
    # least-squares line, so a symmetric 2-sigma threshold rejects it.
    assert (
        _stack(
            input_dir,
            linfit_output,
            "--combine",
            "linear-fit",
            "--sigma-low",
            "2",
            "--sigma-high",
            "2",
        )
        == 0
    )
    assert _stack(input_dir, mean_output, "--combine", "mean") == 0

    linfit_data, linfit_header = _read_output(linfit_output)
    mean_data, _ = _read_output(mean_output)

    assert linfit_header["STACKMTH"] == "LINFIT"
    assert linfit_header["LINSIG"] == 2
    assert linfit_header["LINITER"] == 3
    assert np.isfinite(linfit_data).all()
    assert linfit_data[5, 5] == pytest.approx(BASE_VALUE, abs=1e-3)
    assert linfit_data[9, 9] == pytest.approx(BASE_VALUE, abs=1e-3)
    assert abs(mean_data[5, 5] - BASE_VALUE) > 100.0
    assert abs(mean_data[9, 9] - BASE_VALUE) > 50.0


def test_linear_fit_asymmetric_sigma_is_rejected(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 4)
    output = tmp_path / "stack.fits"

    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "linear-fit",
            "--sigma-low",
            "2",
            "--sigma-high",
            "3",
        )
        == 2
    )
    assert not output.exists()


def test_tile_sizing_bounds_buffered_methods() -> None:
    # Chaos guard: many frames with a buffered method must shrink tiles
    # instead of blowing up memory.
    tile_height, tile_width = _stack_tile_shape(
        (1024, 1024),
        None,
        64,
        CpuBackend(),
        channels=1,
        frame_count=500,
        robust=True,
    )
    assert tile_height * tile_width <= (64 * 1024 * 1024) // (500 * 64)

    # And a degenerate budget must fail loudly instead of allocating.
    with pytest.raises(StackError, match="buffered-frame working data"):
        _stack_tile_shape(
            (1024, 1024),
            None,
            1,
            CpuBackend(),
            channels=1,
            frame_count=1_000_000,
            robust=True,
        )


def _frame_source(frames: list[np.ndarray]):
    return lambda: list(frames)


def test_median_tile_combiner_handles_nan() -> None:
    combiner = _MedianTileCombiner(CpuBackend())
    frames = [
        np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32),
        np.array([[np.nan, 22.0], [31.0, 41.0]], dtype=np.float32),
        np.array([[12.0, 24.0], [32.0, 42.0]], dtype=np.float32),
    ]
    result = combiner.run(
        _frame_source(frames), shape=(2, 2), frame_count=3
    )
    np.testing.assert_allclose(
        result, np.array([[11.0, 22.0], [31.0, 41.0]], dtype=np.float32)
    )

    all_nan = [
        np.array([[np.nan]], dtype=np.float32),
        np.array([[np.nan]], dtype=np.float32),
        np.array([[np.nan]], dtype=np.float32),
    ]
    result = combiner.run(_frame_source(all_nan), shape=(1, 1), frame_count=3)
    assert np.isnan(result[0, 0])


def test_median_tile_combiner_frame_count_mismatch() -> None:
    combiner = _MedianTileCombiner(CpuBackend())
    frames = [np.zeros((2, 2), dtype=np.float32)]
    with pytest.raises(StackError, match="returned 1 frames"):
        combiner.run(_frame_source(frames), shape=(2, 2), frame_count=3)


def test_weighted_tile_combiner_honours_weights_and_nan() -> None:
    combiner = _WeightedTileCombiner(np.array([1.0, 1.0, 2.0, 1.0]))
    frames = [
        np.array([[10.0, 10.0]], dtype=np.float32),
        np.array([[20.0, 10.0]], dtype=np.float32),
        np.array([[30.0, 10.0]], dtype=np.float32),
        np.array([[np.nan, 10.0]], dtype=np.float32),
    ]
    result = combiner.run(_frame_source(frames), shape=(1, 2), frame_count=4)
    assert result[0, 0] == pytest.approx(22.5)  # (10 + 20 + 30*2) / 4
    assert result[0, 1] == pytest.approx(10.0)  # (10*1 + 10*1 + 10*2 + 10*1) / 5


def test_weighted_tile_combiner_weight_count_mismatch() -> None:
    combiner = _WeightedTileCombiner(np.array([1.0, 1.0]))
    frames = [np.zeros((2, 2), dtype=np.float32) for _ in range(3)]
    with pytest.raises(StackError, match="per-frame weights"):
        combiner.run(_frame_source(frames), shape=(2, 2), frame_count=3)


def test_linear_fit_tile_combiner_matches_in_memory(tmp_path: Path) -> None:
    from astrostack.stacking.linear_fit_rejection import (
        linear_fit_rejection_stack,
    )

    rng = np.random.default_rng(42)
    cube = rng.normal(100.0, 1.0, size=(6, 8, 8)).astype(np.float32)
    cube[1, 3, 3] = 500.0
    combiner = _LinearFitTileCombiner(sigma=2.0, iterations=5)
    tiled = combiner.run(_frame_source(list(cube)), shape=(8, 8), frame_count=6)
    direct = linear_fit_rejection_stack(cube.copy(), sigma=2.0, iterations=5)
    np.testing.assert_allclose(tiled, direct, rtol=1e-5, atol=1e-4)


def test_combiners_support_rgb_tile_shapes() -> None:
    # --register-grbg / --cfa-split yield (rows, cols, 3) tiles.
    frames = [
        np.full((2, 2, 3), 10.0, dtype=np.float32),
        np.full((2, 2, 3), 20.0, dtype=np.float32),
        np.full((2, 2, 3), 30.0, dtype=np.float32),
    ]
    frames[1][0, 0] = np.nan  # one dead sample

    median = _MedianTileCombiner(CpuBackend()).run(
        _frame_source(frames), shape=(2, 2, 3), frame_count=3
    )
    assert median.shape == (2, 2, 3)
    # nanmedian skips the dead sample: median(10, 30) = 20.
    np.testing.assert_allclose(median[0, 0], 20.0)
    np.testing.assert_allclose(median[1, 1], 20.0)

    weighted = _WeightedTileCombiner(np.array([1.0, 1.0, 1.0])).run(
        _frame_source(frames), shape=(2, 2, 3), frame_count=3
    )
    assert weighted.shape == (2, 2, 3)
    # The dead sample drops out of the per-pixel weight sum: (10+30)/2 = 20.
    np.testing.assert_allclose(weighted[0, 0], 20.0)
    np.testing.assert_allclose(weighted[1, 1], 20.0)

    linfit = _LinearFitTileCombiner(sigma=3.0, iterations=2).run(
        _frame_source(frames), shape=(2, 2, 3), frame_count=3
    )
    assert linfit.shape == (2, 2, 3)
    assert np.isfinite(linfit[1, 1]).all()


# ---------------------------------------------------------------------------
# Siril-exact rejection methods (mad / median-sigma / percentile)
# ---------------------------------------------------------------------------


def test_mad_combine_rejects_spikes(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    output = tmp_path / "mad.fits"
    _write_flat_frames(
        input_dir,
        8,
        spikes={3: {(10, 12): 5000.0}},
    )
    assert _stack(input_dir, output, "--combine", "mad") == 0
    data, header = _read_output(output)
    assert header["STACKMTH"] == "MAD"
    # The spike is rejected; the pixel returns to the flat baseline while a
    # plain mean would be pulled to (7 * 10 + 5000) / 8.
    assert data[10, 12] == pytest.approx(BASE_VALUE, abs=1e-3)
    assert data[0, 0] == pytest.approx(BASE_VALUE, abs=1e-3)


def test_mad_small_stack_budget_blocks_rejection(tmp_path: Path) -> None:
    # Siril's N - r > 4 budget: with 2 frames nothing can be rejected, so
    # MAD stacks to the plain mean (documented degenerate behaviour).
    input_dir = tmp_path / "frames"
    output = tmp_path / "mad2.fits"
    _write_flat_frames(input_dir, 2, spikes={1: {(5, 5): 4000.0}})
    assert _stack(input_dir, output, "--combine", "mad") == 0
    data, _ = _read_output(output)
    expected = (BASE_VALUE + 4000.0) / 2.0
    assert data[5, 5] == pytest.approx(expected, rel=1e-5)


def test_median_sigma_combine_replaces_outlier_with_median(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "frames"
    output = tmp_path / "medsig.fits"
    _write_flat_frames(
        input_dir,
        5,
        spikes={2: {(7, 9): 5000.0}},
    )
    # A single outlier among N frames sits at exactly sqrt(N-1) sample
    # sigmas (pure algebra), so k=3 with 5 frames (2.24 sigma) cannot
    # reject it — the CLI default k=3 is tuned for larger stacks. Use
    # k=2, under which the spike (2.24 sigma) fails and the four baseline
    # samples (0.45 sigma) survive.
    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "median-sigma",
            "--sigma-low",
            "2",
            "--sigma-high",
            "2",
        )
        == 0
    )
    data, header = _read_output(output)
    assert header["STACKMTH"] == "MEDSIGMA"
    # SIGMEDIAN replaces the outlier with the running median, so the pixel
    # stays near the baseline instead of the spike-contaminated mean.
    assert data[7, 9] == pytest.approx(BASE_VALUE, abs=1e-3)
    spiked_mean = (4 * BASE_VALUE + 5000.0) / 5.0
    assert abs(data[7, 9] - BASE_VALUE) < abs(spiked_mean - BASE_VALUE)


def test_percentile_combine_rejects_spikes(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    output = tmp_path / "pct.fits"
    _write_flat_frames(
        input_dir,
        8,
        spikes={1: {(3, 4): 5000.0}},
    )
    assert (
        _stack(
            input_dir,
            output,
            "--combine",
            "percentile",
            "--sigma-low",
            "0.2",
            "--sigma-high",
            "0.1",
        )
        == 0
    )
    data, header = _read_output(output)
    assert header["STACKMTH"] == "PCTCLIP"
    assert header["PCTLOW"] == pytest.approx(0.2)
    assert header["PCTHIGH"] == pytest.approx(0.1)
    # Deviation 4990 exceeds high fraction 0.1 * median 10 -> rejected.
    assert data[3, 4] == pytest.approx(BASE_VALUE, abs=1e-3)


def test_percentile_threshold_outside_unit_interval_is_rejected(
    tmp_path: Path,
) -> None:
    # Siril validates percentile fractions into [0, 1] (command.c:11963);
    # the sigma-clip CLI default of 3.0 must not silently become a no-op.
    with pytest.raises(StackError, match=r"\[0, 1\]"):
        _SirilRejectionTileCombiner(
            method="percentile", sigma_low=3.0, sigma_high=3.0
        )
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 4)
    # main() catches StackError and maps it to exit code 2.
    rc = _stack(input_dir, tmp_path / "pct_bad.fits", "--combine", "percentile")
    assert rc == 2
    assert not (tmp_path / "pct_bad.fits").exists()


def test_siril_rejection_combiner_matches_direct_reference() -> None:
    rng = np.random.default_rng(7)
    frames = rng.normal(BASE_VALUE, 0.5, (6, 4, 5)).astype(np.float32)
    frames[2, 1, 1] = 5000.0  # cosmic ray
    combiner = _SirilRejectionTileCombiner(
        method="mad", sigma_low=3.0, sigma_high=3.0
    )
    combined = combiner.run(
        _frame_source(frames), shape=(4, 5), frame_count=6
    )
    reference, _kept = _siril_mad_sigma_rejection(
        frames.reshape(6, -1), 3.0, 3.0
    )
    np.testing.assert_allclose(combined, reference.reshape(4, 5), rtol=0, atol=0)


def test_siril_rejection_single_frame_passthrough() -> None:
    frame = np.full((4, 4), BASE_VALUE, dtype=np.float32)
    frame[2, 2] = 77.0
    combiner = _SirilRejectionTileCombiner(
        method="median-sigma", sigma_low=3.0, sigma_high=3.0
    )
    out = combiner.run(_frame_source([frame]), shape=(4, 4), frame_count=1)
    np.testing.assert_array_equal(out, frame)


# ---------------------------------------------------------------------------
# Auto-weight (Siril parity P1.2: --weight auto)
# ---------------------------------------------------------------------------


# 12-px grid inside the center 50% crop (16..48): the auto-weight pre-pass
# deliberately scores that crop (4x less I/O than a full read), so stars
# placed elsewhere would never be seen by the rule under test.
_CROP_GRID = [(y, x) for y in (20, 32, 44) for x in (20, 32, 44)]


def _write_star_frame(path: Path, n_stars: int, seed: int) -> None:
    """Write a 64x64 frame with ``n_stars`` synthetic stars (max 9)."""
    rng = np.random.default_rng(seed)
    img = rng.normal(0, 2.0, (64, 64)).astype(np.float32) + 5.0
    for y, x in _CROP_GRID[:n_stars]:
        img[y - 1 : y + 2, x - 1 : x + 2] += 80.0
    fits.PrimaryHDU(img).writeto(path)


def test_auto_weight_scores_are_ordered_by_star_count(tmp_path: Path) -> None:
    # The pre-pass must rank a 9-star frame above a 2-star frame.
    paths = [
        tmp_path / f"f{i}.fits" for i in range(4)
    ]
    for i, n in enumerate((9, 6, 3, 2)):
        _write_star_frame(paths[i], n, seed=i)
    weights, raw = _compute_auto_weights(
        paths, (64, 64), clip_percentile=0.0
    )
    assert weights.shape == (4,)
    # Frames are processed in discovery (sorted) order, so weight[0] (10
    # stars) must exceed weight[3] (2 stars).
    assert raw[0] > raw[3]
    assert weights[0] > weights[3]
    # The weakest frame is zero-weighted (MAD clamp keeps it finite).
    assert np.isfinite(weights).all()
    # Median-normalized: the bulk of weights hover around 1.
    assert abs(float(np.median(weights[weights > 0])) - 1.0) < 1.5


def test_auto_weight_percentile_clip_zeroes_weakest(tmp_path: Path) -> None:
    paths = [tmp_path / f"f{i}.fits" for i in range(4)]
    for i, n in enumerate((9, 6, 3, 2)):
        _write_star_frame(paths[i], n, seed=i)
    weights, _ = _compute_auto_weights(paths, (64, 64), clip_percentile=25.0)
    # With 4 frames and a 25% clip, exactly one (the weakest) is zeroed.
    assert int((weights == 0.0).sum()) == 1
    assert weights[3] == 0.0


def test_auto_weight_disabled_clip_keeps_all_positive(tmp_path: Path) -> None:
    paths = [tmp_path / f"f{i}.fits" for i in range(4)]
    for i, n in enumerate((9, 6, 3, 2)):
        _write_star_frame(paths[i], n, seed=i)
    weights, _ = _compute_auto_weights(paths, (64, 64), clip_percentile=0.0)
    # No clip: even the weak frame keeps a positive (MAD-clamped) weight
    # unless it was detected as having zero stars.
    assert weights.dtype == np.float64
    assert (weights >= 0).all()


def test_weight_auto_cli_requires_weighted(tmp_path: Path) -> None:
    _write_flat_frames(tmp_path, 4)
    # --weight auto with the default --combine mean must be rejected.
    rc = _stack(tmp_path, tmp_path / "out.fits", "--weight", "auto")
    assert rc == 2
    assert not (tmp_path / "out.fits").exists()


def test_weight_auto_cli_produces_auto_source(tmp_path: Path) -> None:
    paths = [tmp_path / f"f{i}.fits" for i in range(4)]
    for i, n in enumerate((9, 6, 3, 2)):
        _write_star_frame(paths[i], n, seed=i)
    out = tmp_path / "auto.fits"
    rc = _stack(
        tmp_path, out, "--combine", "weighted", "--weight", "auto"
    )
    assert rc == 0
    data, header = _read_output(out)
    assert header["WHTSRC"] == "AUTO"
    assert "WHTFILE" not in header
    assert header["WHCLIP"] == pytest.approx(5.0)
    # All frames finite.
    assert np.isfinite(data).all()


def test_weight_auto_cli_honours_explicit_clip(tmp_path: Path) -> None:
    paths = [tmp_path / f"f{i}.fits" for i in range(4)]
    for i, n in enumerate((9, 6, 3, 2)):
        _write_star_frame(paths[i], n, seed=i)
    out = tmp_path / "clip.fits"
    rc = _stack(
        tmp_path,
        out,
        "--combine",
        "weighted",
        "--weight",
        "auto",
        "--weight-auto-clip",
        "0",
    )
    assert rc == 0
    data, header = _read_output(out)
    assert header["WHTSRC"] == "AUTO"
    assert header["WHCLIP"] == pytest.approx(0.0)


def test_weight_auto_cli_overrides_quality_from(tmp_path: Path) -> None:
    paths = [tmp_path / f"f{i}.fits" for i in range(4)]
    for i, n in enumerate((9, 6, 3, 2)):
        _write_star_frame(paths[i], n, seed=i)
    scores = tmp_path / "s.json"
    scores.write_text("[1,1,1,1]", encoding="utf-8")
    out = tmp_path / "both.fits"
    rc = _stack(
        tmp_path,
        out,
        "--combine",
        "weighted",
        "--weight",
        "auto",
        "--quality-from",
        str(scores),
    )
    assert rc == 0
    _data, header = _read_output(out)
    # auto wins; the file source is not recorded.
    assert header["WHTSRC"] == "AUTO"
    assert "WHTFILE" not in header


def test_weight_auto_cli_writes_telemetry(tmp_path: Path) -> None:
    paths = [tmp_path / f"f{i}.fits" for i in range(4)]
    for i, n in enumerate((9, 6, 3, 2)):
        _write_star_frame(paths[i], n, seed=i)
    out = tmp_path / "tel.fits"
    rc = _stack(
        tmp_path, out, "--combine", "weighted", "--weight", "auto"
    )
    assert rc == 0
    tel = out.parent / ".astrostack-telemetry.jsonl"
    assert tel.exists()
    events = [json.loads(line) for line in tel.read_text().splitlines() if line]
    auto_events = [e for e in events if e.get("event") == "weights_auto"]
    assert len(auto_events) == 1
    assert auto_events[0]["n_frames"] == 4
    assert "scores" in auto_events[0]
    assert "clip_percentile" in auto_events[0]


# ---------------------------------------------------------------------------
# Tile-ownership assertion
# ---------------------------------------------------------------------------


def test_tile_ownership_accepts_regular_grid() -> None:
    # 100x60 image, 40x30 tiles -> grid 2 cols x 2 rows, 4 tiles
    # (the tile-bounds generator iterates x then y, so tiles go row-major).
    for idx, (y0, y1, x0, x1) in enumerate(
        (
            (0, 30, 0, 40),
            (0, 30, 40, 60),
            (30, 60, 0, 40),
            (30, 60, 40, 60),
        ),
        start=1,
    ):
        _assert_tile_ownership(
            idx, y0, y1, x0, x1, (100, 60), 30, 40
        )


def test_tile_ownership_detects_overlapped_cell() -> None:
    with pytest.raises(StackError, match="ownership violation"):
        # Same tile index 1 but x-range overlapping the next column.
        _assert_tile_ownership(1, 0, 30, 20, 60, (100, 60), 30, 40)


def test_tile_ownership_detects_out_of_bounds() -> None:
    with pytest.raises(StackError, match="ownership violation"):
        _assert_tile_ownership(1, 0, 30, 0, 80, (100, 60), 30, 40)


def test_tile_ownership_detects_mis_sequenced() -> None:
    with pytest.raises(StackError, match="ownership violation"):
        # Grid second cell is (0, 30, 40, 80); index 2 with first cell.
        _assert_tile_ownership(2, 0, 30, 0, 40, (100, 60), 30, 40)


# ---------------------------------------------------------------------------
# GESD (Siril GESDT)
# ---------------------------------------------------------------------------


def test_gesd_critical_value_matches_gsl_formula() -> None:
    # Spot-check against the Siril formula at median_and_mean.c:1437:
    # t = t.ppf(1 - alpha/(2*size), size-2), lambda = (size-1)*t /
    # (sqrt(size)*sqrt(size-2+t^2)).  size=20, alpha=0.05.
    from scipy.stats import t as tdist

    size, alpha = 20, 0.05
    t_val = float(tdist.ppf(1.0 - alpha / (2.0 * size), size - 2))
    expected = (size - 1) * t_val / (
        (size ** 0.5) * (size - 2 + t_val ** 2) ** 0.5
    )
    assert _siril_gesd_critical_value(size, alpha) == pytest.approx(expected)


def test_gesd_rejects_single_spike(tmp_path: Path) -> None:
    # 20 frames: 19 at 10.0, one spike at 5000.  With sigma_low=0.25
    # (max 5 outliers) and alpha=0.05, the spike fails the GESD test and
    # is rejected.
    rng = np.random.default_rng(3)
    frames = rng.normal(10.0, 0.3, (20, 1)).astype(np.float32)
    frames[3, 0] = 5000.0
    combined, kept = _siril_gesd_rejection(frames, 0.25, 0.05)
    assert combined[0] == pytest.approx(10.0, abs=0.2)
    assert kept[0] == 19


def test_gesd_keeps_mean_when_no_outlier(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    frames = rng.normal(10.0, 0.5, (20, 1)).astype(np.float32)
    combined, kept = _siril_gesd_rejection(frames, 0.25, 0.05)
    assert kept[0] == 20
    assert combined[0] == pytest.approx(10.0, abs=0.3)


def test_gesd_equal_values_no_rejection(tmp_path: Path) -> None:
    frames = np.full((20, 1), 10.0, dtype=np.float32)
    combined, kept = _siril_gesd_rejection(frames, 0.25, 0.05)
    assert kept[0] == 20
    assert combined[0] == pytest.approx(10.0)


def test_gesd_small_kept_returns_mean(tmp_path: Path) -> None:
    # removed (zeros/NaN) >= max_outliers -> no rejection, plain mean.
    frames = np.array([[0.0], [10.0], [10.0], [10.0]], dtype=np.float32)
    combined, kept = _siril_gesd_rejection(frames, 0.5, 0.05)
    assert kept[0] == 3
    assert combined[0] == pytest.approx(10.0)


def test_gesd_combiner_matches_direct_reference() -> None:
    rng = np.random.default_rng(5)
    frames = rng.normal(10.0, 0.4, (24, 3, 4)).astype(np.float32)
    frames[2, 1, 1] = 8000.0
    combiner = _SirilRejectionTileCombiner(
        method="gesd", sigma_low=0.2, sigma_high=0.05
    )
    combined = combiner.run(
        _frame_source(frames), shape=(3, 4), frame_count=24
    )
    reference, _kept = _siril_gesd_rejection(
        frames.reshape(24, -1), 0.2, 0.05
    )
    np.testing.assert_allclose(combined, reference.reshape(3, 4), rtol=0, atol=0)


def test_gesd_threshold_outside_unit_interval_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(StackError, match=r"\(0, 1\)"):
        _SirilRejectionTileCombiner(
            method="gesd", sigma_low=3.0, sigma_high=0.05
        )
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 12)
    rc = _stack(input_dir, tmp_path / "gesd_bad.fits", "--combine", "gesd")
    assert rc == 2
    assert not (tmp_path / "gesd_bad.fits").exists()


def test_gesd_cli_stacks_successfully(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    output = tmp_path / "gesd.fits"
    _write_flat_frames(input_dir, 12)
    rc = _stack(
        input_dir,
        output,
        "--combine",
        "gesd",
        "--sigma-low",
        "0.2",
        "--sigma-high",
        "0.05",
    )
    assert rc == 0
    data, header = _read_output(output)
    assert header["STACKMTH"] == "GESD"
    assert np.isfinite(data).all()


# ---------------------------------------------------------------------------
# min / max / sum stacking
# ---------------------------------------------------------------------------


def test_min_max_sum_combiners_match_numpy_reference() -> None:
    frames = [
        np.array([[1.0, 5.0], [3.0, 9.0]], dtype=np.float32),
        np.array([[4.0, 2.0], [0.0, 7.0]], dtype=np.float32),
        np.array([[2.0, 8.0], [6.0, 1.0]], dtype=np.float32),
    ]
    cube = np.stack(frames)
    for mode, ref in (
        ("min", np.nanmin(cube, axis=0)),
        ("max", np.nanmax(cube, axis=0)),
        ("sum", np.nansum(cube, axis=0)),
    ):
        out = _MinMaxSumTileCombiner(mode).run(
            _frame_source(frames), shape=(2, 2), frame_count=3
        )
        np.testing.assert_allclose(out, ref, rtol=0, atol=0)


def test_min_max_sum_skip_non_finite() -> None:
    frames = [
        np.array([[1.0, np.nan], [3.0, 5.0]], dtype=np.float32),
        np.array([[4.0, 2.0], [np.nan, 7.0]], dtype=np.float32),
    ]
    mn = _MinMaxSumTileCombiner("min").run(
        _frame_source(frames), shape=(2, 2), frame_count=2
    )
    assert mn[0, 1] == 2.0  # NaN skipped
    assert mn[1, 0] == 3.0
    mx = _MinMaxSumTileCombiner("max").run(
        _frame_source(frames), shape=(2, 2), frame_count=2
    )
    assert mx[0, 1] == 2.0
    sm = _MinMaxSumTileCombiner("sum").run(
        _frame_source(frames), shape=(2, 2), frame_count=2
    )
    assert sm[0, 1] == 2.0  # NaN treated as 0
    assert sm[1, 0] == 3.0


def test_min_max_sum_cli_stacks_successfully(tmp_path: Path) -> None:
    input_dir = tmp_path / "frames"
    _write_flat_frames(input_dir, 5)
    for mode, card in (("min", "MIN"), ("max", "MAX"), ("sum", "SUM")):
        output = tmp_path / f"{mode}.fits"
        rc = _stack(input_dir, output, "--combine", mode)
        assert rc == 0
        data, header = _read_output(output)
        assert header["STACKMTH"] == card
        assert np.isfinite(data).all()
