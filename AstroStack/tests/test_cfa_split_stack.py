"""End-to-end tests for narrowband super-pixel stacking and warm repair."""

import cv2
import numpy as np
import pytest
from astropy.io import fits

from astrostack.fits_stack import StackError, stack_fits


def _write_grbg(path, data: np.ndarray) -> None:
    hdu = fits.PrimaryHDU(data=data)
    hdu.header["BAYERPAT"] = "GRBG"
    hdu.writeto(path)


def _grbg_mosaic(shape, red: float, green: float, blue: float) -> np.ndarray:
    mosaic = np.empty(shape, dtype=np.float32)
    mosaic[0::2, 0::2] = green   # G1
    mosaic[0::2, 1::2] = red     # R
    mosaic[1::2, 0::2] = blue    # B
    mosaic[1::2, 1::2] = green   # G2
    return mosaic


def test_cfa_split_stacks_independent_planes(tmp_path) -> None:
    mosaic = _grbg_mosaic((16, 16), red=100.0, green=200.0, blue=50.0)
    paths = []
    for index in range(3):
        path = tmp_path / f"light_{index}.fit"
        _write_grbg(path, mosaic)
        paths.append(path)

    output = tmp_path / "stack.fits"
    stack_fits(paths, output, cfa_split=True, overwrite=True)

    with fits.open(output) as hdus:
        data = hdus[0].data
    assert data.shape == (3, 8, 8)
    # Each plane is the exact per-site mean: no cross-colour mixing.
    np.testing.assert_allclose(data[0], 100.0)
    np.testing.assert_allclose(data[1], 200.0)
    np.testing.assert_allclose(data[2], 50.0)


def test_cfa_split_hot_pixel_pollutes_only_its_own_plane(tmp_path) -> None:
    mosaic = _grbg_mosaic((16, 16), red=100.0, green=200.0, blue=50.0)
    paths = []
    for index in range(3):
        frame = mosaic.copy()
        if index == 0:
            frame[0, 1] = 5000.0  # hot RED site (row 0, col 1)
        path = tmp_path / f"light_{index}.fit"
        _write_grbg(path, frame)
        paths.append(path)

    output = tmp_path / "stack.fits"
    stack_fits(paths, output, cfa_split=True, overwrite=True)

    with fits.open(output) as hdus:
        data = hdus[0].data
    # Cosmetic correction replaces the spike with the same-colour median;
    # either way the green and blue planes must stay exactly clean, which
    # debayer interpolation could never guarantee.
    np.testing.assert_allclose(data[1], 200.0)
    np.testing.assert_allclose(data[2], 50.0)
    assert data[0].mean() < 100.0 + 10.0


def test_cfa_split_warm_fraction_repairs_warm_pixel(tmp_path) -> None:
    # With 8 ADU read noise the hot gate sits at ~8*8 = 64 ADU and the 0.4
    # warm gate at ~26 ADU, so a +40 bump on one green site is safely BELOW
    # the hot gate and ABOVE the warm gate — only the warm detector can
    # catch it.  This is the discriminating case for warm_fraction reaching
    # the split-stack tile path.
    paths = []
    for index in range(3):
        rng = np.random.default_rng(index)
        mosaic = _grbg_mosaic(
            (32, 32), red=100.0, green=200.0, blue=50.0
        ) + rng.normal(0.0, 8.0, (32, 32)).astype(np.float32)
        if index == 0:
            mosaic[6, 4] += 40.0  # single warm GREEN site
        path = tmp_path / f"light_{index}.fit"
        _write_grbg(path, mosaic)
        paths.append(path)

    cleaned = tmp_path / "cleaned.fits"
    stack_fits(
        paths, cleaned, cfa_split=True, warm_fraction=0.4, overwrite=True
    )
    with fits.open(cleaned) as hdus:
        cleaned_data = hdus[0].data
    # The warm pixel's cell: G is the mean of the two green sites in the
    # 2x2 block; after repair the stacked G must sit back at the frame level.
    assert abs(cleaned_data[1][3, 2] - 200.0) < 6.0

    uncleaned = tmp_path / "uncleaned.fits"
    stack_fits(paths, uncleaned, cfa_split=True, overwrite=True)
    with fits.open(uncleaned) as hdus:
        raw_data = hdus[0].data
    # Without warm_fraction the +40 outlier survives stacking (below the hot
    # gate): one warm sample of two green sites over three frames shifts the
    # cell by 40 / 2 / 3 ~= 6.7 ADU above the repaired level.
    assert raw_data[1][3, 2] > cleaned_data[1][3, 2] + 3.0


def test_cfa_split_with_registration_aligns_shifted_frame(tmp_path) -> None:
    rng = np.random.default_rng(42)
    reference = rng.normal(100.0, 2.0, (64, 64)).astype(np.float32)
    yy, xx = np.mgrid[0:64, 0:64]
    blob = (80.0 * np.exp(-(((xx - 32) ** 2 + (yy - 32) ** 2) / 18.0))).astype(
        np.float32
    )
    reference += blob
    # Sensor shift of +4 mosaic px in x == +2 output plane px in x.
    moving = cv2.warpAffine(
        reference,
        np.array([[1, 0, -4], [0, 1, 0]], dtype=np.float32),
        (64, 64),
        flags=cv2.INTER_LINEAR,
    )

    reference_path = tmp_path / "ref.fit"
    moving_path = tmp_path / "mov.fit"
    _write_grbg(reference_path, reference)
    _write_grbg(moving_path, moving)

    output = tmp_path / "stack.fits"
    stack_fits(
        [reference_path, moving_path],
        output,
        register_grbg=True,
        registration_model="translation",
        cfa_split=True,
        overwrite=True,
    )

    with fits.open(output) as hdus:
        data = hdus[0].data
    assert data.shape == (3, 32, 32)
    # The blob must land back at plane (16, 16), i.e. mosaic (32, 32).
    weighted = np.clip(data[1] - data[1].min(), 0, None)
    ys, xs = np.mgrid[0:32, 0:32]
    centroid_x = float((weighted * xs).sum() / weighted.sum())
    centroid_y = float((weighted * ys).sum() / weighted.sum())
    assert centroid_x == pytest.approx(16.0, abs=1.0)
    assert centroid_y == pytest.approx(16.0, abs=1.0)


def test_cfa_split_requires_cfa_metadata(tmp_path) -> None:
    path = tmp_path / "mono.fit"
    fits.PrimaryHDU(data=np.zeros((8, 8), dtype=np.float32)).writeto(path)
    with pytest.raises(StackError, match="cfa-split requires CFA"):
        stack_fits([path], tmp_path / "out.fits", cfa_split=True)


def test_cfa_split_rejects_odd_dimensions(tmp_path) -> None:
    path = tmp_path / "odd.fit"
    _write_grbg(path, np.zeros((9, 8), dtype=np.float32))
    with pytest.raises(StackError, match="even image width and height"):
        stack_fits(
            [path],
            tmp_path / "out.fits",
            cfa_split=True,
            cfa_pattern="GRBG",
        )


def test_warm_fraction_validation(tmp_path) -> None:
    path = tmp_path / "light.fit"
    _write_grbg(path, np.zeros((8, 8), dtype=np.float32))
    with pytest.raises(StackError, match="warm_fraction"):
        stack_fits(
            [path],
            tmp_path / "out.fits",
            warm_fraction=1.5,
            cfa_split=True,
            cfa_pattern="GRBG",
        )


def test_split_stack_header_records_mode(tmp_path) -> None:
    mosaic = _grbg_mosaic((8, 8), red=100.0, green=200.0, blue=50.0)
    path = tmp_path / "light.fit"
    _write_grbg(path, mosaic)
    output = tmp_path / "stack.fits"
    stack_fits(
        [path], output, cfa_split=True, warm_fraction=0.4, overwrite=True
    )
    with fits.open(output) as hdus:
        header = hdus[0].header
    assert header["CFASPLIT"] is True
    assert header["DEBAYER"] == "CFA-SPLIT"
    assert header["COSMWARM"] == pytest.approx(0.4)
    assert "BAYERPAT" not in header


def test_cfa_identity_remap_shortcut_matches_full_remap(tmp_path) -> None:
    from types import SimpleNamespace

    """Unregistered CFA tiles must not resample (identity shortcut) and must
    produce the same planes as the full remap path."""
    from astrostack.backends import CpuBackend
    from astrostack.fits_stack import _prepare_aligned_planes

    rng = np.random.default_rng(11)
    mosaic = (100.0 + rng.normal(0, 5, (64, 64))).astype(np.float32)
    path = tmp_path / "light.fit"
    _write_grbg(path, mosaic)
    masters = {"bias": None, "dark": None, "flat": None}
    kwargs = dict(
        masters=masters,
        dark_bias_subtracted=False,
        flat_mean=None,
        saturation_limit=None,
        saturation_counts=None,
        cfa_pattern="GRBG",
        warm_fraction=0.0,
        dark_scale=1.0,
        backend=CpuBackend(),
    )
    identity = _prepare_aligned_planes(
        path, SimpleNamespace(source_map=np.eye(3)), 2, 30, 4, 40, (64, 64), **kwargs
    )
    shifted = _prepare_aligned_planes(
        path,
        SimpleNamespace(
            source_map=np.array([[1.0, 0.0, 1e-6], [0.0, 1.0, -1e-6], [0.0, 0.0, 1.0]])
        ),
        2, 30, 4, 40, (64, 64), **kwargs,
    )
    np.testing.assert_allclose(identity, shifted, atol=1e-2, equal_nan=True)
    # region sanity: R plane of a constant-mosaic block carries the block value
    rng2 = np.random.default_rng(5)
    block = np.full((32, 32), 77.0, dtype=np.float32)
    m2 = np.full((64, 64), 10.0, dtype=np.float32)
    m2[16:48, 16:48] = block
    p2 = tmp_path / "light2.fit"
    _write_grbg(p2, m2)
    out = _prepare_aligned_planes(
        p2, SimpleNamespace(source_map=np.eye(3)), 0, 64, 0, 64, (64, 64), **kwargs
    )
    # plane cell p covers mosaic rows/cols (2p, 2p+1): block rows 16-47 -> out rows 8-23
    np.testing.assert_allclose(out[8:24, 8:24, 0], 77.0, atol=1e-4)
    np.testing.assert_allclose(out[:8, :8, 0], 10.0, atol=1e-4)
