"""Band I/O reference driver: raw FITS -> core -> FITS with DRZUNIT."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cfa import RegistrationEstimate
from astrostack.errors import StackError
from astrostack.stacking.drizzle_core import DrizzleParams
from astrostack.stacking.drizzle_io import drizzle_fits_reference


def _identity():
    return RegistrationEstimate(
        source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        response=1.0,
        method="IDENTITY",
        dx=0.0,
        dy=0.0,
    )


def test_reference_driver_writes_counts_header_and_values(tmp_path):
    paths = []
    for i in range(2):
        p = tmp_path / f"f{i}.fit"
        fits.writeto(p, np.full((16, 16), 1000.0, dtype=np.float32), overwrite=True)
        paths.append(p)
    out = tmp_path / "drz.fits"
    params = DrizzleParams(scale=1.0, units="counts", cfa="GRBG")
    stats = drizzle_fits_reference(
        paths, [_identity(), _identity()], out, (16, 16), params, band_rows=5
    )
    data = fits.getdata(out)
    header = fits.getheader(out)
    assert data.shape == (3, 16, 16)
    assert header["DRZUNIT"] == "counts"
    assert header["DRZSC"] == pytest.approx(1.0)
    assert header["NSTACK"] == 2
    assert stats["n_frames"] == 2
    # Two identical frames -> weighted mean is still 1000 counts.
    finite = np.isfinite(data)
    assert np.all(data[finite] == pytest.approx(1000.0, rel=1e-6))
    # CFA routing: each output pixel belongs to exactly one channel.
    assert np.all(np.isfinite(data).sum(axis=0) == 1)


def test_reference_driver_scale_two_divides_by_s2(tmp_path):
    p = tmp_path / "f.fit"
    fits.writeto(p, np.full((16, 16), 1000.0, dtype=np.float32), overwrite=True)
    out = tmp_path / "drz2.fits"
    params = DrizzleParams(scale=2.0, units="counts", cfa="GRBG")
    drizzle_fits_reference([p], [_identity()], out, (16, 16), params)
    data = fits.getdata(out)
    assert data.shape == (3, 32, 32)
    finite = np.isfinite(data)
    assert np.all(data[finite] == pytest.approx(250.0, rel=1e-6))


def test_cuda_band_matches_core_band(tmp_path):
    from astrostack.stacking.drizzle_core_gpu import gpu_drizzle_available

    if not gpu_drizzle_available():
        pytest.skip("CuPy/CUDA device not usable")
    rng = np.random.default_rng(5)
    paths = []
    estimates = []
    for i, (tx, ty) in enumerate(((0.0, 0.0), (0.6, -0.4), (1.2, 0.8))):
        p = tmp_path / f"c{i}.fit"
        data = (1000.0 + rng.normal(0.0, 5.0, (24, 24))).astype(np.float32)
        fits.writeto(p, data, overwrite=True)
        paths.append(p)
        estimates.append(
            RegistrationEstimate(
                source_map=((1.0, 0.0, tx), (0.0, 1.0, ty)),
                response=1.0,
                method="PHASE",
                dx=tx,
                dy=ty,
            )
        )
    params = DrizzleParams(scale=1.0, pixfrac=0.9, units="counts", cfa="GRBG")
    core_out = tmp_path / "core_band.fits"
    gpu_out = tmp_path / "gpu_band.fits"
    drizzle_fits_reference(
        paths, estimates, core_out, (24, 24), params, band_rows=5, backend="core"
    )
    drizzle_fits_reference(
        paths, estimates, gpu_out, (24, 24), params, band_rows=5, backend="cuda"
    )
    a = np.asarray(fits.getdata(core_out), dtype=np.float64)
    b = np.asarray(fits.getdata(gpu_out), dtype=np.float64)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True)
    assert fits.getheader(core_out)["DRZBACK"] == "core-band"
    assert fits.getheader(gpu_out)["DRZBACK"] == "cuda-band"


def test_homography_band_matches_full_core(tmp_path):
    from astrostack.stacking.drizzle_core import drizzle_stack

    rng = np.random.default_rng(8)
    arrays = [
        (1000.0 + rng.normal(0.0, 5.0, (24, 24))).astype(np.float32)
        for _ in range(3)
    ]
    matrix = np.array(
        [[1.0, 0.02, 1.5], [0.0, 1.0, 0.5], [1e-5, 0.0, 1.0]],
        dtype=np.float64,
    )
    paths = []
    estimates = []
    for i, data in enumerate(arrays):
        path = tmp_path / f"h{i}.fit"
        fits.writeto(path, data, overwrite=True)
        paths.append(path)
        estimates.append(
            RegistrationEstimate(
                source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                response=0.9,
                method="HOMOGRAPHY",
                dx=0.0,
                dy=0.0,
                homography=matrix,
            )
        )
    params = DrizzleParams(
        scale=1.0, pixfrac=1.0, units="counts", cfa="GRBG",
        model="homography",
    )
    out = tmp_path / "hband.fits"
    drizzle_fits_reference(
        paths, estimates, out, (24, 24), params, band_rows=5, backend="core"
    )
    expected = drizzle_stack(arrays, [matrix] * 3, params, (24, 24)).image
    actual = np.asarray(fits.getdata(out), dtype=np.float64)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6, equal_nan=True)
    header = fits.getheader(out)
    assert header["DRZMODEL"] == "homography"
    assert header["DRZBACK"] == "core-band"


def test_band_crop_preserves_cfa_parity(tmp_path):
    from astrostack.stacking.drizzle_core import drizzle_stack

    rng = np.random.default_rng(12)
    arrays = [
        (1000.0 + rng.normal(0.0, 5.0, (24, 24))).astype(np.float32)
        for _ in range(2)
    ]
    affine = np.array([[1.0, 0.0, 1.5], [0.0, 1.0, 0.5]])
    paths = []
    estimates = []
    for i, data in enumerate(arrays):
        path = tmp_path / f"p{i}.fit"
        fits.writeto(path, data, overwrite=True)
        paths.append(path)
        estimates.append(
            RegistrationEstimate(
                source_map=((1.0, 0.0, -1.5), (0.0, 1.0, -0.5)),
                response=1.0, method="PHASE", dx=0.0, dy=0.0,
            )
        )
    params = DrizzleParams(scale=1.0, pixfrac=1.0, units="counts", cfa="GRBG")
    out = tmp_path / "parity.fits"
    drizzle_fits_reference(
        paths, estimates, out, (24, 24), params, band_rows=5, backend="core"
    )
    forward = np.array(
        [[1.0, 0.0, 1.5], [0.0, 1.0, 0.5]], dtype=np.float64
    )
    expected = drizzle_stack(arrays, [forward] * 2, params, (24, 24)).image
    actual = np.asarray(fits.getdata(out), dtype=np.float64)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6, equal_nan=True)


def test_reference_driver_refuses_existing_output(tmp_path):
    p = tmp_path / "f.fit"
    fits.writeto(p, np.full((8, 8), 1.0, dtype=np.float32), overwrite=True)
    out = tmp_path / "exists.fits"
    out.write_bytes(b"x")
    with pytest.raises(StackError, match="output exists"):
        drizzle_fits_reference(
            [p], [_identity()], out, (8, 8), DrizzleParams(scale=1.0)
        )

def test_reference_driver_applies_bias_and_normalization(tmp_path):
    paths = []
    for i, value in enumerate((1000.0, 1200.0)):
        p = tmp_path / f"n{i}.fit"
        fits.writeto(p, np.full((16, 16), value, dtype=np.float32), overwrite=True)
        paths.append(p)
    out = tmp_path / "drz_norm.fits"
    params = DrizzleParams(scale=1.0, units="counts", cfa="GRBG")
    drizzle_fits_reference(
        paths,
        [_identity(), _identity()],
        out,
        (16, 16),
        params,
        bias=np.full((16, 16), 100.0, dtype=np.float32),
        norm_locations=np.array([900.0, 1100.0]),
        norm_scales=np.array([1.0, 1.0]),
        normalize_mode="add",
        overwrite=True,
    )
    data = fits.getdata(out)
    finite = np.isfinite(data)
    assert np.all(data[finite] == pytest.approx(900.0, rel=1e-6))


def test_reference_driver_rejection_and_saturation(tmp_path):
    paths = []
    for i, value in enumerate((2000.0, 1000.0)):
        p = tmp_path / f"r{i}.fit"
        fits.writeto(p, np.full((16, 16), value, dtype=np.float32), overwrite=True)
        paths.append(p)
    rejection = np.zeros((2, 16, 16), dtype=bool)
    rejection[0, 3, 3] = True  # reject the bright frame at one pixel
    out = tmp_path / "drz_rej.fits"
    drizzle_fits_reference(
        paths,
        [_identity(), _identity()],
        out,
        (16, 16),
        DrizzleParams(scale=1.0, units="counts", cfa="GRBG"),
        rejection_maps=rejection,
        overwrite=True,
    )
    data = fits.getdata(out)
    assert np.nanmedian(data[1, 3, 3]) == pytest.approx(1000.0, rel=1e-6)
    assert not np.isfinite(data[0, 3, 3])

    sat_path = tmp_path / "sat.fit"
    frame = np.full((16, 16), 1000.0, dtype=np.float32)
    frame[5, 5] = 70000.0
    fits.writeto(sat_path, frame, overwrite=True)
    out2 = tmp_path / "drz_sat.fits"
    drizzle_fits_reference(
        [sat_path],
        [_identity()],
        out2,
        (16, 16),
        DrizzleParams(scale=1.0, units="counts", cfa="GRBG"),
        saturation_limits={sat_path: 60000.0},
        overwrite=True,
    )
    data2 = fits.getdata(out2)
    assert np.isnan(data2[:, 5, 5]).all()

def test_reference_driver_numba_backend_matches_core(tmp_path):
    paths = []
    for i in range(2):
        p = tmp_path / f"n{i}.fit"
        fits.writeto(p, np.full((16, 16), 1000.0, dtype=np.float32), overwrite=True)
        paths.append(p)
    params = DrizzleParams(scale=1.0, units="counts", cfa="GRBG")
    a = tmp_path / "core.fits"
    b = tmp_path / "numba.fits"
    drizzle_fits_reference(
        paths, [_identity(), _identity()], a, (16, 16), params, overwrite=True
    )
    drizzle_fits_reference(
        paths, [_identity(), _identity()], b, (16, 16), params,
        backend="numba", overwrite=True,
    )
    da = np.asarray(fits.getdata(a), dtype=np.float32)
    db = np.asarray(fits.getdata(b), dtype=np.float32)
    np.testing.assert_allclose(da, db, rtol=0, atol=2e-4, equal_nan=True)
