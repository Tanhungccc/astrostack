"""Smoke test for the experimental `--drizzle-engine v2` bridge."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from astropy.io import fits

from astrostack.cfa import RegistrationEstimate
from astrostack.stacking.drizzle_core import forward_affine_from_source_map
from astrostack.stacking.drizzle_v2_stack import stack_drizzle_v2


def _star_frame(path, shift=(0.0, 0.0)):
    h = w = 64
    y, x = np.mgrid[0:h, 0:w]
    data = np.full((h, w), 1000.0, dtype=np.float32)
    cy, cx = 32 + shift[1], 32 + shift[0]
    data += 8000.0 * np.exp(-(((y - cy) ** 2 + (x - cx) ** 2) / (2 * 2.0 ** 2)))
    header = fits.Header()
    header["BAYERPAT"] = "GRBG"
    header["DATE-OBS"] = "2026-08-11T21:26:43"
    header["OBJECT"] = "M 45"
    fits.writeto(path, data.astype(np.float32), header, overwrite=True)


def test_v2_bridge_writes_counts_header_and_image(tmp_path):
    p1 = tmp_path / "a.fit"
    p2 = tmp_path / "b.fit"
    _star_frame(p1, (0.0, 0.0))
    _star_frame(p2, (0.4, -0.3))
    out = tmp_path / "v2.fits"
    stack_drizzle_v2(
        [p1, p2], out, scale=1.0, pixfrac=1.0, normalize="none",
        device="cpu", overwrite=True,
    )
    data = fits.getdata(out)
    header = fits.getheader(out)
    assert data.shape == (3, 64, 64)
    assert header["DRZUNIT"] == "counts"
    assert header["DRZBACK"] == "numba-gather"
    assert header["NSTACK"] == 2
    assert header["DATE-OBS"] == "2026-08-11T21:26:43"
    assert header["OBJECT"] == "M 45"
    assert np.isfinite(data).any()
    assert float(np.nanmax(data)) > 1000.0


def test_forward_affine_rotation_roundtrip():
    theta = math.radians(3.0)
    linear = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    offset = np.array([5.0, -2.0])
    source_map = np.column_stack((linear, offset))
    scale = 2.0

    affine = forward_affine_from_source_map(source_map, scale)
    point = np.array([10.0, 20.0])
    expected = scale * (np.linalg.inv(linear) @ (point - offset))
    got = affine[:, :2] @ point + affine[:, 2]
    np.testing.assert_allclose(got, expected, atol=1e-12)

    with pytest.raises(Exception, match="source_map must be 2x3"):
        forward_affine_from_source_map(np.eye(2), 1.0)


def test_v2_similarity_passes_rotation_affine_to_drizzle(tmp_path, monkeypatch):
    import astrostack.stacking.drizzle_v2_stack as mod

    theta = math.radians(2.5)
    linear = [[math.cos(theta), -math.sin(theta)],
              [math.sin(theta), math.cos(theta)]]

    def fake_similarity(*args, **kwargs):
        return RegistrationEstimate(
            source_map=(
                (linear[0][0], linear[0][1], 3.0),
                (linear[1][0], linear[1][1], -2.0),
            ),
            response=0.9,
            method="ECC",
            dx=0.0,
            dy=0.0,
        )

    captured = {}

    def fake_drizzle(frames, affines, params, shape):
        captured["affines"] = affines

        class _Result:
            pass

        result = _Result()
        result.image = np.zeros((3, *shape), dtype=np.float32)
        return result

    monkeypatch.setattr(mod, "estimate_similarity", fake_similarity)
    monkeypatch.setattr(mod, "drizzle_stack_numba", fake_drizzle)

    p1 = tmp_path / "a.fit"
    p2 = tmp_path / "b.fit"
    _star_frame(p1)
    _star_frame(p2, (0.3, 0.2))
    out = tmp_path / "sim.fits"

    stack_drizzle_v2(
        [p1, p2], out, scale=1.0, pixfrac=1.0, normalize="none",
        registration_model="similarity", device="cpu", overwrite=True,
    )

    expected = forward_affine_from_source_map(
        np.array([[linear[0][0], linear[0][1], 3.0],
                  [linear[1][0], linear[1][1], -2.0]]),
        1.0,
    )
    np.testing.assert_allclose(captured["affines"][1], expected, atol=1e-12)
    assert not np.allclose(captured["affines"][1][:, :2], np.eye(2))
    assert fits.getheader(out)["REGMODEL"] == "similarity"


def test_v2_similarity_quality_guard_falls_back_loudly(
    tmp_path, monkeypatch, capsys
):
    import astrostack.stacking.drizzle_v2_stack as mod

    def fake_similarity(*args, **kwargs):
        return RegistrationEstimate(
            source_map=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            response=0.05,
            method="ECC",
            dx=0.0,
            dy=0.0,
        )

    def fake_translation(*args, **kwargs):
        return RegistrationEstimate(
            source_map=((1.0, 0.0, 0.5), (0.0, 1.0, -0.5)),
            response=0.9,
            method="PHASE",
            dx=0.25,
            dy=-0.25,
        )

    monkeypatch.setattr(mod, "estimate_similarity", fake_similarity)
    monkeypatch.setattr(mod, "estimate_translation", fake_translation)

    p1 = tmp_path / "a.fit"
    p2 = tmp_path / "b.fit"
    _star_frame(p1)
    _star_frame(p2, (0.3, 0.2))
    out = tmp_path / "fallback.fits"

    stack_drizzle_v2(
        [p1, p2], out, scale=1.0, pixfrac=1.0, normalize="none",
        registration_model="similarity", overwrite=True,
    )

    err = capsys.readouterr().err
    assert "falling back to translation registration" in err
    header = fits.getheader(out)
    assert header["REGMODEL"] == "translation"
    assert header["REGFALL"] is True
    assert "REGQUAL" not in header


def test_v2_similarity_end_to_end_on_rotated_frame(tmp_path):
    n = 128
    rng = np.random.default_rng(11)
    y, x = np.mgrid[0:n, 0:n]
    scene = np.full((n, n), 1000.0, dtype=np.float32)
    stars = [(40.0, 44.0, 9000.0)]
    for _ in range(24):
        stars.append(
            (float(rng.uniform(10, n - 10)), float(rng.uniform(10, n - 10)),
             float(rng.uniform(2000, 8000)))
        )
    for cy, cx, amp in stars:
        scene += amp * np.exp(-(((y - cy) ** 2 + (x - cx) ** 2) / (2 * 1.5 ** 2)))
    scene += rng.normal(0.0, 3.0, (n, n)).astype(np.float32)

    def write(path, angle_deg):
        data = scene
        if angle_deg:
            matrix = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), angle_deg, 1.0)
            data = cv2.warpAffine(
                data, matrix, (n, n), flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
            ).astype(np.float32)
        header = fits.Header()
        header["BAYERPAT"] = "GRBG"
        fits.writeto(path, np.ascontiguousarray(data), header, overwrite=True)

    p1 = tmp_path / "a.fit"
    p2 = tmp_path / "b.fit"
    write(p1, 0.0)
    write(p2, 3.0)
    out = tmp_path / "rot.fits"

    stack_drizzle_v2(
        [p1, p2], out, scale=1.0, pixfrac=1.0, normalize="none",
        registration_model="similarity", overwrite=True,
    )

    header = fits.getheader(out)
    assert header["REGMODEL"] == "similarity"
    data = np.nanmax(np.asarray(fits.getdata(out), dtype=np.float32), axis=0)
    window = data[36:45, 40:49]
    wy, wx = np.mgrid[36:45, 40:49]
    weights = np.clip(window - np.nanmedian(window), 0.0, None)
    cy = float((weights * wy).sum() / weights.sum())
    cx = float((weights * wx).sum() / weights.sum())
    assert abs(cy - 40.0) < 2.0 and abs(cx - 44.0) < 2.0


def test_v2_uses_cuda_backend_when_available(tmp_path):
    from astrostack.stacking.drizzle_core_gpu import gpu_drizzle_available

    if not gpu_drizzle_available():
        pytest.skip("CuPy/CUDA device not usable")
    p1 = tmp_path / "a.fit"
    p2 = tmp_path / "b.fit"
    _star_frame(p1)
    _star_frame(p2, (0.3, 0.2))
    out = tmp_path / "gpu.fits"
    stack_drizzle_v2(
        [p1, p2], out, scale=1.0, pixfrac=1.0, normalize="none",
        device="auto", overwrite=True,
    )
    assert fits.getheader(out)["DRZBACK"] == "cuda-scatter"


def test_v2_homography_wiring_scales_superpixel_matrix(tmp_path, monkeypatch):
    import astrostack.registration.homography as hom
    import astrostack.stacking.drizzle_v2_stack as mod

    matrix = np.array(
        [[1.0, 0.01, 1.0], [0.0, 1.0, 0.5], [1e-5, 0.0, 1.0]],
        dtype=np.float64,
    )
    monkeypatch.setattr(
        hom,
        "estimate_homography_from_images",
        lambda *args, **kwargs: (matrix, 0.5, {}),
    )
    captured = {}

    def fake_numba(frames, affines, params, shape):
        captured["affines"] = affines
        captured["model"] = params.model

        class _Result:
            pass

        result = _Result()
        result.image = np.zeros((3, *shape), dtype=np.float32)
        return result

    monkeypatch.setattr(mod, "drizzle_stack_numba", fake_numba)
    p1 = tmp_path / "a.fit"
    p2 = tmp_path / "b.fit"
    _star_frame(p1)
    _star_frame(p2, (0.3, 0.2))
    out = tmp_path / "h.fits"

    stack_drizzle_v2(
        [p1, p2], out, scale=1.0, pixfrac=1.0, normalize="none",
        registration_model="homography", device="cpu", overwrite=True,
    )

    scale_matrix = np.diag([2.0, 2.0, 1.0])
    expected = scale_matrix @ matrix @ np.diag([0.5, 0.5, 1.0])
    np.testing.assert_allclose(captured["affines"][1], expected, atol=1e-12)
    assert captured["model"] == "homography"
    header = fits.getheader(out)
    assert header["REGMODEL"] == "homography"
    assert header["REGQUAL"] == 0.5


def test_v2_homography_band_backend_writes_header(tmp_path, monkeypatch):
    import astrostack.registration.homography as hom
    import astrostack.stacking.drizzle_v2_stack as mod

    monkeypatch.setattr(mod, "_MAX_FRAMES", 1)
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, 2] = (0.5, 0.25)
    monkeypatch.setattr(
        hom,
        "estimate_homography_from_images",
        lambda *args, **kwargs: (matrix, 0.9, {}),
    )
    p1 = tmp_path / "a.fit"
    p2 = tmp_path / "b.fit"
    _star_frame(p1)
    _star_frame(p2, (0.3, 0.2))
    out = tmp_path / "h_band.fits"
    stack_drizzle_v2(
        [p1, p2], out, scale=1.0, pixfrac=1.0, normalize="none",
        registration_model="homography", device="cpu", overwrite=True,
    )
    header = fits.getheader(out)
    assert header["DRZBACK"] == "numba-band"
    assert header["DRZMODEL"] == "homography"
    assert header["REGMODEL"] == "homography"
    assert np.isfinite(fits.getdata(out)).any()


def test_v2_bridge_refuses_existing_output(tmp_path):
    p = tmp_path / "a.fit"
    _star_frame(p)
    out = tmp_path / "exists.fits"
    out.write_bytes(b"x")
    with pytest.raises(Exception, match="output exists"):
        stack_drizzle_v2([p], out, scale=1.0, overwrite=False)

def test_v2_bridge_rgb_16bit_output(tmp_path):
    p1 = tmp_path / "a.fit"
    p2 = tmp_path / "b.fit"
    _star_frame(p1)
    _star_frame(p2, (0.3, 0.2))
    out = tmp_path / "v2_rgb16.fits"
    stack_drizzle_v2(
        [p1, p2], out, scale=1.0, pixfrac=1.0, normalize="none",
        output_mode="rgb", bitpix=16, overwrite=True,
    )
    data = fits.getdata(out)
    header = fits.getheader(out)
    assert data.shape == (3, 64, 64)
    assert data.dtype == np.uint16
    assert header["DRZRGB"] is True
    assert header["DRZUNIT"] == "counts"

def test_v2_uses_band_backend_when_frame_cap_exceeded(tmp_path, monkeypatch):
    import astrostack.stacking.drizzle_v2_stack as mod

    monkeypatch.setattr(mod, "_MAX_FRAMES", 1)
    p1 = tmp_path / "a.fit"
    p2 = tmp_path / "b.fit"
    _star_frame(p1)
    _star_frame(p2, (0.2, 0.1))
    out = tmp_path / "band.fits"
    stack_drizzle_v2(
        [p1, p2], out, scale=1.0, pixfrac=1.0, normalize="none",
        output_mode="rgb", bitpix=16, overwrite=True,
    )
    data = fits.getdata(out)
    header = fits.getheader(out)
    assert data.shape == (3, 64, 64)
    assert data.dtype == np.uint16
    assert header["DATE-OBS"] == "2026-08-11T21:26:43"
    assert header["DRZRGB"] is True
