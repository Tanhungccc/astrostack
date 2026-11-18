"""Siril ``calibrate -equalize_cfa`` parity and the registration quality guard.

Covers ``astrostack.fits_stack._equalize_cfa_gains`` (per-frame CFA
colour-class gain equalization to the green reference, Siril parity), its
wiring through ``stack_fits`` (``--cfa-split`` planes, registered debayer
path, ``EQCFA`` header card) and the similarity-registration quality guard
that falls back to the robust translation path below a mean-quality
threshold.
"""

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest
from astropy.io import fits

from astrostack.cfa import RegistrationEstimate
from astrostack.cli import _build_parser, main
from astrostack.fits_stack import (
    StackError,
    _equalize_cfa_gains,
    _estimate_registrations,
    stack_fits,
)


def _write_grbg(path, data: np.ndarray) -> None:
    hdu = fits.PrimaryHDU(data=data)
    hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(path)


def _grbg_mosaic(shape, red: float, green: float, blue: float) -> np.ndarray:
    # GRBG parity per astrostack.cfa.split_cfa_planes:
    # G1=(0,0), R=(0,1), B=(1,0), G2=(1,1).
    mosaic = np.empty(shape, dtype=np.float32)
    mosaic[0::2, 0::2] = green
    mosaic[0::2, 1::2] = red
    mosaic[1::2, 0::2] = blue
    mosaic[1::2, 1::2] = green
    return mosaic


def _class_medians(mosaic: np.ndarray) -> dict[str, float]:
    return {
        "G1": float(np.median(mosaic[0::2, 0::2])),
        "R": float(np.median(mosaic[0::2, 1::2])),
        "B": float(np.median(mosaic[1::2, 0::2])),
        "G2": float(np.median(mosaic[1::2, 1::2])),
    }


# ---------------------------------------------------------------------------
# (a) Unit tests for _equalize_cfa_gains
# ---------------------------------------------------------------------------


def test_equalize_restores_inflated_red_to_green_reference() -> None:
    mosaic = _grbg_mosaic((16, 16), red=100.0, green=200.0, blue=50.0)
    mosaic[0::2, 1::2] *= 1.5  # H-alpha style R-class drift -> 150

    equalized = _equalize_cfa_gains(mosaic, "GRBG")

    medians = _class_medians(equalized)
    for name, level in medians.items():
        assert level == pytest.approx(200.0, rel=0.01), name
    # The input mosaic is never modified.
    assert _class_medians(mosaic)["R"] == pytest.approx(150.0)


def test_equalize_matches_split_cfa_planes_parity_for_rggb() -> None:
    from astrostack.cfa import split_cfa_planes

    mosaic = np.empty((16, 16), dtype=np.float32)
    mosaic[0::2, 0::2] = 100.0  # R
    mosaic[0::2, 1::2] = 200.0  # G1
    mosaic[1::2, 0::2] = 200.0  # G2
    mosaic[1::2, 1::2] = 60.0   # B
    mosaic[0::2, 0::2] *= 1.5   # drifted R -> 150

    equalized = _equalize_cfa_gains(mosaic, "RGGB")

    planes = split_cfa_planes(equalized, "RGGB")
    for name, plane in planes.items():
        assert float(np.median(plane)) == pytest.approx(200.0, rel=0.01), name


def test_equalize_nan_class_gets_unit_gain_and_does_not_crash() -> None:
    mosaic = _grbg_mosaic((16, 16), red=100.0, green=200.0, blue=50.0)
    mosaic[0::2, 1::2] *= 1.5       # drifted R
    mosaic[1::2, 0::2] = np.nan     # whole B class unreadable

    equalized = _equalize_cfa_gains(mosaic, "GRBG")

    # NaN class -> gain 1: its sites stay NaN, nothing else is polluted.
    assert np.isnan(equalized[1::2, 0::2]).all()
    assert _class_medians(equalized)["R"] == pytest.approx(200.0, rel=0.01)
    assert _class_medians(equalized)["G1"] == pytest.approx(200.0, rel=0.01)


def test_equalize_zero_class_gets_unit_gain() -> None:
    mosaic = _grbg_mosaic((16, 16), red=0.0, green=200.0, blue=50.0)
    mosaic[1::2, 0::2] *= 4.0  # B inflated -> 200

    equalized = _equalize_cfa_gains(mosaic, "GRBG")

    # Zero class median -> gain 1: R stays at zero, B is pulled to green.
    assert _class_medians(equalized)["R"] == pytest.approx(0.0, abs=1e-6)
    assert _class_medians(equalized)["B"] == pytest.approx(200.0, rel=0.01)


def test_equalize_unusable_reference_leaves_frame_unchanged() -> None:
    # All-green-NaN reference: no usable target level, gains all 1.
    mosaic = _grbg_mosaic((16, 16), red=100.0, green=200.0, blue=50.0)
    mosaic[0::2, 0::2] = np.nan
    mosaic[1::2, 1::2] = np.nan
    equalized = _equalize_cfa_gains(mosaic, "GRBG")
    np.testing.assert_array_equal(equalized, mosaic)

    # All-zero reference (black frame): division-by-zero guard, unchanged.
    black = np.zeros((8, 8), dtype=np.float32)
    np.testing.assert_array_equal(_equalize_cfa_gains(black, "GRBG"), black)


def test_equalize_is_deterministic() -> None:
    mosaic = _grbg_mosaic((16, 16), red=100.0, green=200.0, blue=50.0)
    mosaic[0::2, 1::2] *= 1.5
    snapshot = mosaic.copy()

    first = _equalize_cfa_gains(mosaic, "GRBG")
    second = _equalize_cfa_gains(mosaic, "GRBG")

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(mosaic, snapshot)
    assert first.dtype == np.float32


def test_equalize_rejects_unknown_pattern() -> None:
    with pytest.raises(StackError, match="Unknown Bayer pattern"):
        _equalize_cfa_gains(np.zeros((8, 8), dtype=np.float32), "CMYG")


# ---------------------------------------------------------------------------
# (b) End-to-end: --cfa-split --equalize-cfa removes a per-frame R drift
# ---------------------------------------------------------------------------


def test_cfa_split_equalize_cfa_removes_drifting_red_level(tmp_path) -> None:
    frames_dir = tmp_path / "lights"
    frames_dir.mkdir()
    for index in range(6):
        mosaic = _grbg_mosaic(
            (8, 8), red=100.0 + 10.0 * index, green=200.0, blue=50.0
        )
        _write_grbg(frames_dir / f"frame_{index:02d}.fit", mosaic)

    equalized = tmp_path / "equalized.fits"
    assert main(
        [
            "stack", str(frames_dir), str(equalized),
            "--device", "cpu",
            "--cfa-split", "--equalize-cfa", "--overwrite",
        ]
    ) == 0
    with fits.open(equalized) as hdus:
        data = hdus[0].data
        header = hdus[0].header
    assert header["EQCFA"] is True
    assert data.shape == (3, 4, 4)
    assert np.isfinite(data).all()
    r_median = float(np.median(data[0]))
    g_median = float(np.median(data[1]))
    # Every frame's R class was pulled to the green level before stacking.
    assert r_median == pytest.approx(g_median, abs=0.01 * g_median)

    control = tmp_path / "control.fits"
    assert main(
        [
            "stack", str(frames_dir), str(control),
            "--device", "cpu",
            "--cfa-split", "--overwrite",
        ]
    ) == 0
    with fits.open(control) as hdus:
        control_data = hdus[0].data
    control_r = float(np.median(control_data[0]))
    control_g = float(np.median(control_data[1]))
    # Without equalization the drifting R levels stack to their mean (125):
    # the R background trend survives into the master.
    assert control_r == pytest.approx(125.0, abs=2.0)
    # Discriminator: equalized stacking keeps R/G far closer than the drift.
    assert abs(r_median - g_median) < abs(control_r - control_g)


def test_registered_stack_equalize_cfa_rebalances_drifted_red(tmp_path) -> None:
    # The Siril-parity workflow from the A/B mission: --register-grbg with a
    # frame whose R class drifted; equalization must run per frame on the
    # raw tile BEFORE cosmetic correction and debayer.
    rng = np.random.default_rng(7)
    height = width = 64
    reference = _grbg_mosaic((height, width), red=100.0, green=200.0, blue=50.0)
    reference += rng.normal(0.0, 2.0, (height, width)).astype(np.float32)
    yy, xx = np.mgrid[0:height, 0:width]
    reference += (
        80.0 * np.exp(-(((xx - 32) ** 2 + (yy - 32) ** 2) / 18.0))
    ).astype(np.float32)
    moving = cv2.warpAffine(
        reference,
        np.array([[1, 0, -4], [0, 1, 0]], dtype=np.float32),
        (width, height),
        flags=cv2.INTER_LINEAR,
    )
    moving[0::2, 1::2] *= 1.5  # drifted R class on the moving frame

    reference_path = tmp_path / "ref.fit"
    moving_path = tmp_path / "mov.fit"
    _write_grbg(reference_path, reference)
    _write_grbg(moving_path, moving)

    equalized = tmp_path / "eq.fits"
    stack_fits(
        [reference_path, moving_path],
        equalized,
        register_grbg=True,
        registration_model="translation",
        equalize_cfa=True,
        overwrite=True,
        virtual_dither=False,
    )
    plain = tmp_path / "plain.fits"
    stack_fits(
        [reference_path, moving_path],
        plain,
        register_grbg=True,
        registration_model="translation",
        overwrite=True,
        virtual_dither=False,
    )

    with fits.open(equalized) as hdus:
        eq_data = hdus[0].data
    with fits.open(plain) as hdus:
        plain_data = hdus[0].data
    assert np.isfinite(eq_data[:, 8:-8, 8:-8]).all()
    eq_gap = abs(
        float(np.median(eq_data[0])) - float(np.median(eq_data[1]))
    )
    plain_gap = abs(
        float(np.median(plain_data[0])) - float(np.median(plain_data[1]))
    )
    # Equalized: both frames' R classes sit at the green level -> channels
    # match; plain: the drifted R stacks ~25% low.
    assert eq_gap < plain_gap
    assert eq_gap < 0.1 * plain_gap


def test_cuda_cfa_split_batch_path_applies_equalize_cfa(tmp_path) -> None:
    """The batched CUDA identity path must apply the same per-frame gains."""
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:
        pytest.skip(f"CUDA backend not usable: {exc}")
    except Exception as exc:
        pytest.skip(f"CUDA backend failed to initialise: {exc}")

    frames_dir = tmp_path / "lights"
    frames_dir.mkdir()
    for index in range(3):
        mosaic = _grbg_mosaic(
            (8, 8), red=100.0 + 10.0 * index, green=200.0, blue=50.0
        )
        _write_grbg(frames_dir / f"frame_{index:02d}.fit", mosaic)

    output = tmp_path / "gpu_eq.fits"
    assert main(
        [
            "stack", str(frames_dir), str(output),
            "--device", "cuda",
            "--cfa-split", "--equalize-cfa", "--overwrite",
        ]
    ) == 0
    with fits.open(output) as hdus:
        data = hdus[0].data
        header = hdus[0].header
    assert header["EQCFA"] is True
    assert np.isfinite(data).all()
    assert float(np.median(data[0])) == pytest.approx(
        float(np.median(data[1])), rel=0.01
    )


# ---------------------------------------------------------------------------
# Registration quality guard (v11 finding: ECC quality ~0.134 = noise match)
# ---------------------------------------------------------------------------


def _low_quality_similarity(response: float):
    def fake_similarity(
        reference, moving, *, reference_valid=None, moving_valid=None
    ):
        return RegistrationEstimate(
            source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            response=response,
            method="ECC",
            dx=0.0,
            dy=0.0,
        )

    return fake_similarity


def _healthy_translation():
    def fake_translation(reference, moving):
        return RegistrationEstimate(
            source_map=((1.0, 0.0, 1.5), (0.0, 1.0, -0.5)),
            response=0.9,
            method="PHASE_HIER",
            dx=1.5,
            dy=-0.5,
        )

    return fake_translation


def _two_noise_frames(tmp_path: Path) -> list[Path]:
    paths = []
    for index in range(2):
        rng = np.random.default_rng(index)
        path = tmp_path / f"light_{index}.fit"
        _write_grbg(path, rng.normal(100.0, 5.0, (64, 64)).astype(np.float32))
        paths.append(path)
    return paths


def test_similarity_registration_falls_back_to_translation_on_low_quality(
    tmp_path, capsys, monkeypatch
) -> None:
    import astrostack.fits_stack as fits_stack_module

    paths = _two_noise_frames(tmp_path)
    monkeypatch.setattr(
        fits_stack_module, "estimate_similarity", _low_quality_similarity(0.134)
    )
    monkeypatch.setattr(
        fits_stack_module, "estimate_translation", _healthy_translation()
    )

    estimates = _estimate_registrations(
        paths,
        (64, 64),
        model="similarity",
        saturation_limits={},
        cfa_patterns={path: "GRBG" for path in paths},
    )

    assert [estimate.method for estimate in estimates] == ["IDENTITY", "PHASE_HIER"]
    captured = capsys.readouterr()
    assert (
        "registration quality 0.134 below 0.25; falling back to translation"
        in captured.err
    )


def test_similarity_registration_keeps_ecc_above_threshold(
    tmp_path, capsys, monkeypatch
) -> None:
    import astrostack.fits_stack as fits_stack_module

    paths = _two_noise_frames(tmp_path)
    monkeypatch.setattr(
        fits_stack_module, "estimate_similarity", _low_quality_similarity(0.9)
    )
    monkeypatch.setattr(
        fits_stack_module, "estimate_translation", _healthy_translation()
    )

    estimates = _estimate_registrations(
        paths,
        (64, 64),
        model="similarity",
        saturation_limits={},
        cfa_patterns={path: "GRBG" for path in paths},
        min_quality=0.25,
    )

    assert [estimate.method for estimate in estimates] == ["IDENTITY", "ECC"]
    assert "falling back to translation" not in capsys.readouterr().err


def test_similarity_registration_guard_disabled_by_zero_threshold(
    tmp_path, capsys, monkeypatch
) -> None:
    import astrostack.fits_stack as fits_stack_module

    paths = _two_noise_frames(tmp_path)
    monkeypatch.setattr(
        fits_stack_module, "estimate_similarity", _low_quality_similarity(0.1)
    )
    monkeypatch.setattr(
        fits_stack_module, "estimate_translation", _healthy_translation()
    )

    estimates = _estimate_registrations(
        paths,
        (64, 64),
        model="similarity",
        saturation_limits={},
        cfa_patterns={path: "GRBG" for path in paths},
        min_quality=0.0,
    )

    assert [estimate.method for estimate in estimates] == ["IDENTITY", "ECC"]
    assert "falling back to translation" not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# (c) CLI flag parsing and validation
# ---------------------------------------------------------------------------


def test_cli_parses_equalize_cfa_and_min_quality_flags() -> None:
    args = _build_parser().parse_args(
        [
            "stack", "in", "out",
            "--equalize-cfa",
            "--registration-min-quality", "0.4",
        ]
    )
    assert args.equalize_cfa is True
    assert args.registration_min_quality == pytest.approx(0.4)

    # Card 61 §21 (2026-11-18): the default is the tri-state AUTO (None), resolved by
    # cli._resolve_equalize_cfa to ON for the --register-grbg path (the sensor carries a
    # real ~1 % R/G cast; Siril equalises too) and OFF elsewhere.
    defaults = _build_parser().parse_args(["stack", "in", "out"])
    assert defaults.equalize_cfa is None
    assert defaults.registration_min_quality == pytest.approx(0.25)


def test_equalize_cfa_requires_registered_or_split_path(tmp_path) -> None:
    path = tmp_path / "mono.fit"
    fits.PrimaryHDU(data=np.zeros((8, 8), dtype=np.float32)).writeto(path)
    with pytest.raises(StackError, match="--equalize-cfa"):
        stack_fits(
            [path], tmp_path / "out.fits", equalize_cfa=True, overwrite=True
        )


# ---------------------------------------------------------------------------
# R50 (research 47 A3 / §2.3) — equalize_cfa gains must be WHOLE-FRAME
# per-frame statistics, never per-tile statistics.
#
# RED-FIRST (2026-11-08): on pre-fix code every execution path (per-frame
# tile prep, cfa-split planes, fused GPU batch, CUDA identity batch) passed
# the TILE being read to ``_equalize_cfa_gains``, so the class medians — and
# therefore the gains — changed from tile to tile: a tile covering a bright
# H-alpha corner measured a high R median (small R gain) while a sky tile
# measured a low R median (large R gain), producing tile-grid colour steps
# and destroying real spatial R structure.  The digest-prescribed fix
# estimates the gains ONCE per frame on a full read at 1/4 downsample (the
# CFA analogue of the IKSS ``data[::4, ::4]`` sampling in
# ``_estimate_frame_normalization``) and applies the same per-frame gains to
# every tile by site parity.  The test below failed on pre-fix code (the
# per-tile gains flattened the R step to the local green level in every
# tile) and pins the whole-frame contract post-fix.
# ---------------------------------------------------------------------------


def _grbg_mosaic_with_r_step(
    shape: tuple[int, int],
    *,
    red: float,
    green: float,
    blue: float,
    red_top: float,
    split_row: int,
) -> np.ndarray:
    """GRBG mosaic whose R class carries a real spatial step at ``split_row``.

    Base classes are constant (red/green/blue); the R sites of rows
    ``[0, split_row)`` sit at ``red_top`` instead of ``red`` — the synthetic
    analogue of an H-alpha region confined to part of the field.
    """
    mosaic = _grbg_mosaic(shape, red=red, green=green, blue=blue)
    mosaic[0:split_row:2, 1::2] = red_top
    return mosaic


def test_estimate_frame_cfa_gains_match_whole_frame_formula(tmp_path) -> None:
    """Unit pin: the per-frame estimator samples every 4th site of each
    parity class over the FULL frame and derives gains with the exact Siril
    formula of ``_equalize_cfa_gains``."""
    from astrostack.fits_stack import _estimate_frame_cfa_gains

    height, width = 64, 64
    mosaic = _grbg_mosaic_with_r_step(
        (height, width),
        red=100.0, green=200.0, blue=50.0,
        red_top=400.0, split_row=height // 2,
    )
    path = tmp_path / "frame.fit"
    _write_grbg(path, mosaic)

    gains = _estimate_frame_cfa_gains(path, "GRBG", (height, width))

    assert gains is not None
    # Whole-frame class medians: R = median(400*half, 100*half) = 250,
    # G1 = G2 = 200 -> reference 200; B = 50.
    assert gains["R"] == pytest.approx(200.0 / 250.0, rel=1e-6)
    assert gains["G1"] == pytest.approx(1.0, abs=1e-6)
    assert gains["G2"] == pytest.approx(1.0, abs=1e-6)
    assert gains["B"] == pytest.approx(200.0 / 50.0, rel=1e-6)


def test_estimate_frame_cfa_gains_unusable_reference_returns_none(
    tmp_path,
) -> None:
    """Guard rail parity: an all-NaN green reference (unreadable frame)
    yields ``None`` — the caller leaves the frame unchanged, exactly like
    ``_equalize_cfa_gains`` does."""
    from astrostack.fits_stack import _estimate_frame_cfa_gains

    mosaic = _grbg_mosaic((16, 16), red=100.0, green=200.0, blue=50.0)
    mosaic[0::2, 0::2] = np.nan
    mosaic[1::2, 1::2] = np.nan
    path = tmp_path / "dead.fit"
    _write_grbg(path, mosaic)

    assert _estimate_frame_cfa_gains(path, "GRBG", (16, 16)) is None


def test_apply_cfa_gains_leaves_mosaic_input_unmodified() -> None:
    from astrostack.fits_stack import _apply_cfa_gains

    mosaic = _grbg_mosaic((16, 16), red=100.0, green=200.0, blue=50.0)
    snapshot = mosaic.copy()
    out = _apply_cfa_gains(mosaic, "GRBG", {"R": 1.5, "G1": 1.0, "G2": 1.0, "B": 2.0})
    np.testing.assert_array_equal(mosaic, snapshot)
    assert _class_medians(out)["R"] == pytest.approx(150.0)
    assert _class_medians(out)["B"] == pytest.approx(100.0)
    # None gains (unusable reference) -> unchanged copy.
    np.testing.assert_array_equal(
        _apply_cfa_gains(mosaic, "GRBG", None), mosaic
    )


def test_cfa_split_equalize_cfa_gain_is_whole_frame_not_per_tile(
    tmp_path,
) -> None:
    """R50 end-to-end discriminator: an R-class step confined to the top
    half of the frame must survive whole-frame equalization (one uniform
    R gain) and must NOT be flattened tile-by-tile to the local green.

    Pre-fix (per-tile medians): every tile pulled its own R class to the
    local green level, so the stacked R plane was flat (~200 everywhere)
    and the spatial R structure was silently destroyed.  Post-fix: the
    whole-frame R median (250) drives one gain (0.8) everywhere, so the
    top half lands at 320 and the bottom at 80 — the structure survives.
    """
    height, width = 256, 256
    mosaic = _grbg_mosaic_with_r_step(
        (height, width),
        red=100.0, green=200.0, blue=50.0,
        red_top=400.0, split_row=height // 2,
    )
    frames_dir = tmp_path / "lights"
    frames_dir.mkdir()
    paths = []
    for index in range(2):
        path = frames_dir / f"step_{index:02d}.fit"
        _write_grbg(path, mosaic)
        paths.append(path)

    equalized = tmp_path / "eq.fits"
    # tile_mb=1 forces several output tiles (plane rows = 128, ~21-row
    # tiles): pre-fix each tile re-measured its own class medians.
    stack_fits(
        paths,
        equalized,
        device="cpu",
        cfa_split=True,
        equalize_cfa=True,
        combine="mean",
        tile_mb=1,
        workers=1,
        overwrite=True,
    )
    with fits.open(equalized) as hdus:
        data = hdus[0].data
    assert data.shape[0] == 3
    assert np.isfinite(data).all()
    plane_h = data.shape[1]
    top_r = float(np.median(data[0, : plane_h // 4]))
    bottom_r = float(np.median(data[0, 3 * plane_h // 4 :]))
    top_g = float(np.median(data[1, : plane_h // 4]))
    bottom_g = float(np.median(data[1, 3 * plane_h // 4 :]))

    # Whole-frame gains preserve the R step (400*0.8=320 vs 100*0.8=80)
    # while the green level stays flat at 200.
    assert top_r == pytest.approx(320.0, abs=1.0)
    assert bottom_r == pytest.approx(80.0, abs=1.0)
    assert top_g == pytest.approx(200.0, abs=1.0)
    assert bottom_g == pytest.approx(200.0, abs=1.0)
    step = top_r - bottom_r
    assert step > 200.0, (
        "R spatial step was flattened: equalize_cfa used per-tile gains "
        f"(top {top_r}, bottom {bottom_r})"
    )


def test_cuda_cfa_split_multi_tile_equalize_uses_whole_frame_gains(
    tmp_path,
) -> None:
    """R50: the batched CUDA identity path must apply the SAME per-frame
    whole-frame gains when its source bands do not each cover the full
    frame (pre-fix each band re-measured its own class medians)."""
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:
        pytest.skip(f"CUDA backend not usable: {exc}")
    except Exception as exc:
        pytest.skip(f"CUDA backend failed to initialise: {exc}")

    height, width = 256, 256
    mosaic = _grbg_mosaic_with_r_step(
        (height, width),
        red=100.0, green=200.0, blue=50.0,
        red_top=400.0, split_row=height // 2,
    )
    frames_dir = tmp_path / "lights"
    frames_dir.mkdir()
    paths = []
    for index in range(2):
        path = frames_dir / f"gpu_step_{index:02d}.fit"
        _write_grbg(path, mosaic)
        paths.append(path)

    output = tmp_path / "gpu_eq.fits"
    assert main(
        [
            "stack", str(frames_dir), str(output),
            "--device", "cuda",
            "--cfa-split", "--equalize-cfa", "--tile-mb", "1",
            "--overwrite",
        ]
    ) == 0
    with fits.open(output) as hdus:
        data = hdus[0].data
    assert np.isfinite(data).all()
    plane_h = data.shape[1]
    top_r = float(np.median(data[0, : plane_h // 4]))
    bottom_r = float(np.median(data[0, 3 * plane_h // 4 :]))
    assert top_r == pytest.approx(320.0, abs=1.0)
    assert bottom_r == pytest.approx(80.0, abs=1.0)
