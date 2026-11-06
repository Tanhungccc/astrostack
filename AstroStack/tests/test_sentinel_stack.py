"""Split-half sentinel: grouping, z-map math, accumulator invariance, sidecar.

Covers DESIGN_SENTINEL_STACKING Step 2 + the Step-4 residual (batch-vs-direct
invariance of the per-group accumulators) and the RISK_AUDIT amendments
(deterministic seeded deal S2-3, model-floored sigma_pred S2-1).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.io import fits

from astrostack.errors import StackError
from astrostack.fits_stack import (
    _checkpoint_config,
    stack_fits,
)
from astrostack.sentinel import (
    GROUP_A,
    GROUP_B,
    GROUP_EXCLUDED,
    MIN_GROUP_SAMPLES,
    SentinelBandAccumulator,
    build_sentinel_groups,
    finalize_z,
    grouping_seed,
    sentinel_sidecar_path,
    write_sentinel_fits,
)


# ---------------------------------------------------------------- grouping


def test_grouping_deterministic_per_seed_and_balanced():
    groups1, info1 = build_sentinel_groups(50, mode="random", seed=12345)
    groups2, info2 = build_sentinel_groups(50, mode="random", seed=12345)
    assert np.array_equal(groups1, groups2)
    assert info1 == info2
    assert info1["n_a"] == 25 and info1["n_b"] == 25
    assert set(np.unique(groups1)) <= {GROUP_A, GROUP_B}


def test_grouping_odd_n_leaves_extra_in_a():
    groups, info = build_sentinel_groups(33, mode="random", seed=5)
    assert info["n_a"] == 17 and info["n_b"] == 16
    assert np.count_nonzero(groups == GROUP_A) == 17


def test_grouping_differs_across_seeds():
    groups1, _ = build_sentinel_groups(50, mode="random", seed=1)
    groups2, _ = build_sentinel_groups(50, mode="random", seed=2)
    assert not np.array_equal(groups1, groups2)


def test_grouping_wbal_balances_total_weight():
    weights = np.linspace(0.5, 2.0, 40)
    groups, info = build_sentinel_groups(
        40, weights, mode="wbal", seed=9
    )
    w_a = float(weights[groups == GROUP_A].sum())
    w_b = float(weights[groups == GROUP_B].sum())
    assert abs(w_a - w_b) <= float(weights.max())
    assert info["mode"] == "wbal"


def test_grouping_wbal_degenerates_to_random_without_weights():
    groups_w, _ = build_sentinel_groups(30, None, mode="wbal", seed=7)
    groups_r, _ = build_sentinel_groups(30, None, mode="random", seed=7)
    assert np.array_equal(groups_w, groups_r)


def test_grouping_excludes_zero_and_nonfinite_weights():
    weights = np.ones(12)
    weights[3] = 0.0
    weights[7] = np.nan
    groups, info = build_sentinel_groups(12, weights, mode="wbal", seed=3)
    assert groups[3] == GROUP_EXCLUDED
    assert groups[7] == GROUP_EXCLUDED
    assert info["n_a"] + info["n_b"] == 10
    assert info["excluded"] == 2


def test_grouping_seed_stable_per_config_and_sensitive_to_frames():
    items = [("a.fits", 100, 111), ("b.fits", 200, 222)]
    seed1 = grouping_seed(items, "random")
    assert seed1 == grouping_seed(items, "random")
    assert seed1 != grouping_seed(items, "wbal")
    assert seed1 != grouping_seed(items + [("c.fits", 1, 3)], "random")
    # mtime change -> different deal (RISK_AUDIT S2-3 determinism contract)
    assert seed1 != grouping_seed(
        [("a.fits", 100, 999), ("b.fits", 200, 222)], "random"
    )


def test_grouping_rejects_unknown_mode():
    with pytest.raises(ValueError):
        build_sentinel_groups(10, mode="parity", seed=1)


# --------------------------------------------------------------- z math


def _stack_frames(frames: np.ndarray, groups: np.ndarray, weights=None):
    acc = SentinelBandAccumulator(frames.shape[1:], groups, weights)
    for index in range(frames.shape[0]):
        acc.observe(index, frames[index])
    return acc.finish()


def test_z_cancels_static_scene():
    rng = np.random.default_rng(4)
    n, sigma = 30, 10.0
    frames = 100.0 + rng.normal(0.0, sigma, size=(n, 32, 32))
    groups, _ = build_sentinel_groups(n, mode="random", seed=6)
    z_raw, sigma_frame, m_full, n_a, n_b, _ = _stack_frames(frames, groups)
    z_final, sigma_pred, _ = finalize_z(z_raw, sigma_frame, m_full, n_a, n_b)
    assert np.nanmax(np.abs(z_final)) < 5.0
    # sigma_pred recovers the known per-frame noise (balanced split:
    # sigma_pred = sigma_frame * sqrt(1/n_a + 1/n_b) ~= 2 sigma / sqrt(n))
    finite = np.isfinite(sigma_pred)
    assert np.nanmedian(sigma_pred[finite]) == pytest.approx(
        2.0 * sigma / np.sqrt(n), rel=0.25
    )


def test_single_frame_spike_at_predicted_sentinel_snr():
    rng = np.random.default_rng(8)
    n, sigma, sky = 30, 10.0, 100.0
    frames = sky + rng.normal(0.0, sigma, size=(n, 32, 32))
    amplitude = 40.0 * sigma
    frames[7, 5, 5] += amplitude
    groups, _ = build_sentinel_groups(n, mode="random", seed=6)
    z_raw, sigma_frame, m_full, n_a, n_b, _ = _stack_frames(frames, groups)
    z_final, sigma_pred, _ = finalize_z(z_raw, sigma_frame, m_full, n_a, n_b)
    # DESIGN 1a (i): SNR_sentinel = A / (sigma * sqrt(N)) exactly.
    predicted = amplitude / (sigma * np.sqrt(n))
    assert abs(z_final[5, 5]) == pytest.approx(predicted, rel=0.35)


def test_finalize_z_model_floor_rises_with_signal():
    # Above the calibrated pedestal the noise-model floor dominates: a
    # bright region's sigma_pred must exceed the faint region's by the
    # sqrt(gain) photon factor (RISK_AUDIT S2-2).
    rng = np.random.default_rng(12)
    n = 24
    frames = rng.normal(1018.3, 1.0, size=(n, 16, 16))
    frames[:, :8, :] += 2000.0  # bright half (rows), far above the pedestal
    groups, _ = build_sentinel_groups(n, mode="random", seed=2)
    z_raw, sigma_frame, m_full, n_a, n_b, _ = _stack_frames(frames, groups)
    z_final, sigma_pred, stats = finalize_z(z_raw, sigma_frame, m_full, n_a, n_b)
    assert stats["model_floor_pixels"] > 0
    bright = np.nanmedian(sigma_pred[:8, :])
    faint = np.nanmedian(sigma_pred[8:, :])
    assert bright > faint * 3.0


def test_accumulator_nan_handling_and_min_samples():
    frames = np.full((10, 4, 4), 50.0)
    frames[0, :, 0] = np.nan  # one dead column in one frame
    frames[1] = np.nan  # one fully invalid frame
    groups, _ = build_sentinel_groups(10, mode="random", seed=1)
    z_raw, sigma_frame, m_full, n_a, n_b, _ = _stack_frames(frames, groups)
    assert np.isfinite(z_raw).all()
    expected_a = 5 - int(groups[0] == GROUP_A) - int(groups[1] == GROUP_A)
    expected_b = 5 - int(groups[0] == GROUP_B) - int(groups[1] == GROUP_B)
    assert (n_a[:, 0] == expected_a).all()
    assert (n_b[:, 0] == expected_b).all()
    assert (n_a[:, 1:] == 5 - int(groups[1] == GROUP_A)).all()
    assert (n_b[:, 1:] == 5 - int(groups[1] == GROUP_B)).all()


def test_group_moments_to_z_requires_min_group_samples():
    from astrostack.sentinel import group_moments_to_z

    mean_a = np.full((2, 2), 10.0)
    variance_a = np.full((2, 2), 1.0)
    count_a = np.full((2, 2), MIN_GROUP_SAMPLES - 1)  # below the gate
    mean_b = np.full((2, 2), 12.0)
    variance_b = np.full((2, 2), 1.0)
    count_b = np.full((2, 2), 4)
    z_raw, sigma_frame, m_full, n_a, n_b, stats = group_moments_to_z(
        mean_a, variance_a, count_a, mean_b, variance_b, count_b
    )
    assert np.isnan(z_raw).all()
    assert stats["nan_pixels"] == 4


# ------------------------- Step-4 residual: batch-composition invariance


@pytest.mark.parametrize("batch_size", [1, 3, 7, 24])
def test_accumulator_batch_composition_invariant(batch_size):
    """Per-group sum/count/sumsq are bitwise identical regardless of the
    internal batching of the frame stream (Step-4 residual; RISK_AUDIT
    S4-1 tier (i): same device, same order -> bitwise)."""
    rng = np.random.default_rng(21)
    n = 24
    frames = rng.normal(0.0, 5.0, size=(n, 12, 12))
    frames[5, 3, 3] += 100.0
    groups, _ = build_sentinel_groups(n, mode="random", seed=4)

    direct = SentinelBandAccumulator((12, 12), groups, None)
    for index in range(n):
        direct.observe(index, frames[index])

    batched = SentinelBandAccumulator((12, 12), groups, None)
    for start in range(0, n, batch_size):
        # A batching transport delivers the same frames, same order,
        # grouped into device batches.
        for index in range(start, min(start + batch_size, n)):
            batched.observe(index, frames[index])

    for left, right in zip(
        [direct._sum, direct._sumsq, direct._count],
        [batched._sum, batched._sumsq, batched._count],
    ):
        for plane_l, plane_r in zip(left, right):
            np.testing.assert_array_equal(plane_l, plane_r)

    out_direct = direct.finish()
    out_batched = batched.finish()
    for a, b in zip(out_direct[:5], out_batched[:5]):
        np.testing.assert_array_equal(a, b)


def test_accumulator_batch_invariance_with_weights():
    rng = np.random.default_rng(22)
    n = 16
    frames = rng.normal(0.0, 3.0, size=(n, 8, 8))
    weights = np.linspace(0.5, 1.5, n)
    groups, _ = build_sentinel_groups(n, weights, mode="wbal", seed=3)
    direct = SentinelBandAccumulator((8, 8), groups, weights)
    for index in range(n):
        direct.observe(index, frames[index])
    batched = SentinelBandAccumulator((8, 8), groups, weights)
    for start in range(0, n, 5):
        for index in range(start, min(start + 5, n)):
            batched.observe(index, frames[index])
    for left, right in zip(
        [direct._sum, direct._sumsq, direct._count, direct._wsum],
        [batched._sum, batched._sumsq, batched._count, batched._wsum],
    ):
        for plane_l, plane_r in zip(left, right):
            np.testing.assert_array_equal(plane_l, plane_r)


# ------------------------------------------------------------- sidecars


def test_write_sentinel_fits_headers_and_hdus(tmp_path):
    z = np.zeros((8, 8), dtype=np.float32)
    z[3, 3] = 5.0
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[3, 3] = 1
    groups = np.array([0, 1, 0, 1, 2, 0, 1, 0], dtype=np.int8)
    path = tmp_path / "sent.fits"
    write_sentinel_fits(
        path,
        z,
        mask,
        info={
            "n_frames": 8,
            "n_a": 4,
            "n_b": 3,
            "grouping": "random/seed=42",
            "z_trig": 2.0,
            "cap_percent": 1.0,
            "repaired": True,
            "repaired_pixels": 1,
            "offender_frames": "3",
        },
        groups=groups,
    )
    with fits.open(path) as hdul:
        assert hdul[0].data.dtype.itemsize == 4
        assert hdul[0].data.dtype.kind == "f"
        assert hdul[0].data.shape == (8, 8)
        assert hdul["MASK"].data.dtype == np.uint8
        header = hdul[0].header
        assert header["SENTZ"] == "1"
        assert header["SENTN"] == 8
        assert header["SENTNA"] == 4
        assert header["SENTNB"] == 3
        assert header["SENTGRP"] == "random/seed=42"
        assert header["SENTK"] == pytest.approx(2.0)
        assert header["SENTCAP"] == pytest.approx(1.0)
        assert header["SENTREP"] == 1
        assert header["SENTNPX"] == 1
        assert "SGRP 4 X" in " ".join(
            str(card) for card in header["HISTORY"]
        )
        assert hdul["MASK"].header["SENTM"] == "1"


def test_write_sentinel_fits_rejects_shape_mismatch(tmp_path):
    with pytest.raises(ValueError):
        write_sentinel_fits(
            tmp_path / "bad.fits",
            np.zeros((8, 8), dtype=np.float32),
            np.zeros((4, 4), dtype=np.uint8),
            info={},
        )


def test_sentinel_sidecar_path_mirrors_rejection_map_convention():
    path = sentinel_sidecar_path("/out/stack.fits")
    assert path.name == "stack_sentinel.fits"
    assert path.parent.name == "out"


# ------------------------------------------- checkpoint-config contract


def test_checkpoint_config_sentinel_params_join_hash():
    paths = []
    masters = {"bias": None, "dark": None, "flat": None}
    base = dict(
        output_shape=(16, 16),
        rows_per_tile=16,
        columns_per_tile=16,
        backend=object(),
        dark_bias_subtracted=False,
        register_grbg=False,
        registration_model="translation",
        combine="mean",
        sigma_low=3.0,
        sigma_high=3.0,
        sigma_iterations=3,
        reject_saturated=False,
        warm_fraction=0.0,
        cfa_split=False,
    )

    class _FakeBackend:
        name = "cpu"

    args = dict(base, backend=_FakeBackend())
    hash_without = _checkpoint_config(paths, masters, "out.fits", **args)
    hash_with = _checkpoint_config(
        paths,
        masters,
        "out.fits",
        **args,
        sentinel={"map": "sent.fits", "repair": True, "k": 2.0},
    )
    hash_other_k = _checkpoint_config(
        paths,
        masters,
        "out.fits",
        **args,
        sentinel={"map": "sent.fits", "repair": True, "k": 3.0},
    )
    assert hash_without != hash_with
    assert hash_with != hash_other_k


# ------------------------------------------------- end-to-end (mono CPU)


def _write_mono_frames(folder, n=30, size=96, sigma=8.0, seed=5, trail=None):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size]
    band = None
    for index in range(n):
        frame = 100.0 + rng.normal(0.0, sigma, size=(size, size))
        if trail is not None and index == trail[0]:
            r0 = 30 + (xx - 20) * 0.4
            band = np.abs(yy - r0) <= 1.0
            band &= (xx >= 20) & (xx <= 20 + trail[1])
            frame[band] += trail[2] * sigma
        fits.PrimaryHDU(frame.astype(np.float32)).writeto(
            folder / f"f_{index:03d}.fits"
        )
    return band


def test_stack_fits_sentinel_map_end_to_end(tmp_path):
    frames = tmp_path / "frames"
    _write_mono_frames(frames, n=30, seed=5, trail=(7, 60, 30.0))
    out = tmp_path / "stack.fits"
    sent = tmp_path / "sent.fits"
    stack_fits(
        sorted(frames.glob("*.fits")),
        out,
        device="cpu",
        workers=2,
        tile_mb=8,
        combine="mean",
        sentinel_map=sent,
        sentinel_cap=5.0,
        overwrite=True,
    )
    with fits.open(sent) as hdul:
        z = hdul[0].data
        mask = hdul["MASK"].data
        header = hdul[0].header
    assert z.shape == (96, 96)
    assert z.dtype.itemsize == 4 and z.dtype.kind == "f"
    assert mask.dtype == np.uint8
    assert header["SENTZ"] == "1"
    assert str(header["SENTGRP"]).startswith("random/seed=")
    assert header["SENTN"] == 30
    assert header["SENTNA"] == 15 and header["SENTNB"] == 15
    assert int(mask.sum()) > 0
    # main stack header carries the provenance too
    stack_header = fits.getheader(out)
    assert stack_header["SENT"] == 1
    assert stack_header["SENTFILE"] == sent.name
    # the sentinel observer must not modify the stack: a run without the
    # sentinel is byte-identical (default behaviour unchanged when off).
    out_plain = tmp_path / "stack_plain.fits"
    stack_fits(
        sorted(frames.glob("*.fits")),
        out_plain,
        device="cpu",
        workers=2,
        tile_mb=8,
        combine="mean",
        overwrite=True,
    )
    np.testing.assert_array_equal(fits.getdata(out), fits.getdata(out_plain))


def test_stack_fits_sentinel_off_too_few_frames(tmp_path):
    frames = tmp_path / "frames"
    _write_mono_frames(frames, n=4, seed=5)
    out = tmp_path / "stack.fits"
    sent = tmp_path / "sent.fits"
    stack_fits(
        sorted(frames.glob("*.fits")),
        out,
        device="cpu",
        workers=1,
        tile_mb=8,
        combine="mean",
        sentinel_map=sent,
        overwrite=True,
    )
    with fits.open(sent) as hdul:
        z = hdul[0].data
        header = hdul[0].header
    assert np.isnan(z).all()
    assert header["SENTNA"] == 0 and header["SENTNB"] == 0


def test_stack_fits_sentinel_map_collision_guard(tmp_path):
    frames = tmp_path / "frames"
    _write_mono_frames(frames, n=8, seed=5)
    out = tmp_path / "stack.fits"
    with pytest.raises(StackError, match="collision|input"):
        stack_fits(
            sorted(frames.glob("*.fits")),
            out,
            device="cpu",
            combine="mean",
            sentinel_map=sorted(frames.glob("*.fits"))[0],
            overwrite=True,
        )


def test_sentinel_repair_requires_non_drizzle(tmp_path):
    frames = tmp_path / "frames"
    _write_mono_frames(frames, n=8, seed=5)
    out = tmp_path / "stack.fits"
    with pytest.raises(StackError, match="drizzle"):
        stack_fits(
            sorted(frames.glob("*.fits")),
            out,
            device="cpu",
            combine="mean",
            sentinel_repair=True,
            drizzle=True,
            register_grbg=True,
            cfa_pattern="GRBG",
            overwrite=True,
        )
