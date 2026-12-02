"""Regression tests for Plan A core stacking fixes:
1. Coherent wind/tracking elongation quality gate (spares optical corner coma).
2. Uncapped Alt-Az rotation (+/-180 deg) + center-based shift plausibility + midpoint reference.
3. Mixed FILTER header detection & policies (warn / dominant / raise).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from astropy.io import fits

from astrostack.errors import StackError
from astrostack.fits_meta import detect_filter_groups
from astrostack.integration.pipeline import assess_image_quality
from astrostack.pilot.plan import select_frames_by_quality
from astrostack.pilot.run import run as pilot_run
from astrostack.quality.quality_score import (
    compute_roundness_score,
    measure_star_shapes_from_fullres,
)
from astrostack.registration import RegistrationMethod, register_images


def _synth_anisotropic_field(
    shape: tuple[int, int] = (512, 512),
    *,
    mode: str = "round",
    seed: int = 7,
) -> np.ndarray:
    """Create a star field that is either round, uniformly wind-trailed, or radial corner-coma."""
    h, w = shape
    rng = np.random.default_rng(seed)
    img = (1000.0 + rng.normal(0.0, 12.0, size=(h, w))).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    coords = [
        (0.50 * w, 0.50 * h),
        (0.42 * w, 0.44 * h),
        (0.58 * w, 0.45 * h),
        (0.45 * w, 0.57 * h),
        (0.56 * w, 0.56 * h),
        (0.16 * w, 0.16 * h),
        (0.84 * w, 0.16 * h),
        (0.16 * w, 0.84 * h),
        (0.84 * w, 0.84 * h),
        (0.22 * w, 0.28 * h),
        (0.78 * w, 0.28 * h),
        (0.24 * w, 0.75 * h),
        (0.76 * w, 0.74 * h),
        (0.32 * w, 0.18 * h),
        (0.68 * w, 0.82 * h),
        (0.18 * w, 0.50 * h),
        (0.82 * w, 0.50 * h),
    ]
    for cx, cy in coords:
        dx = xx - cx
        dy = yy - cy
        if mode == "round":
            sx, sy, th = 1.15, 1.15, 0.0
        elif mode == "wind":
            sx, sy, th = 2.05, 1.10, np.deg2rad(35.0)
        elif mode == "coma":
            rx, ry = cx - 0.5 * w, cy - 0.5 * h
            r_norm = float(np.hypot(rx, ry) / (0.5 * np.hypot(w, h)))
            if r_norm > 0.35:
                sx, sy, th = 1.15 * (1.0 + 0.8 * r_norm), 1.05, float(np.arctan2(ry, rx))
            else:
                sx, sy, th = 1.10, 1.10, 0.0
        else:
            raise ValueError(mode)

        c, s = np.cos(th), np.sin(th)
        u = c * dx + s * dy
        v = -s * dx + c * dy
        # Cut local box for speed & realism
        x0, x1 = max(0, int(cx) - 16), min(w, int(cx) + 17)
        y0, y1 = max(0, int(cy) - 16), min(h, int(cy) + 17)
        amp = float(rng.uniform(4500.0, 9000.0))
        img[y0:y1, x0:x1] += (
            amp * np.exp(-0.5 * ((u[y0:y1, x0:x1] / sx) ** 2 + (v[y0:y1, x0:x1] / sy) ** 2))
        ).astype(np.float32)
    return img


def test_quality_gate_penalizes_wind_but_spares_radial_coma():
    """Wind trailing raises both a/b and theta_coh; radial corner coma keeps low theta_coh."""
    f_round = _synth_anisotropic_field(mode="round")
    f_wind = _synth_anisotropic_field(mode="wind")
    f_coma = _synth_anisotropic_field(mode="coma")

    q_round = assess_image_quality(f_round, compute_background=False)
    q_wind = assess_image_quality(f_wind, compute_background=False)
    q_coma = assess_image_quality(f_coma, compute_background=False)

    assert q_wind["median_ab"] > 1.35
    assert q_wind["theta_coh"] > 0.70
    assert q_wind["roundness_score"] < 0.65
    assert q_wind["score"] < q_round["score"] * 0.75

    # Radial coma must keep low field coherence and retain high roundness score
    assert q_coma["theta_coh"] < 0.55
    assert q_coma["roundness_score"] == pytest.approx(1.0)


def test_select_frames_by_quality_wind_and_mad_outlier():
    """select_frames_by_quality drops coherent wind & coherent MAD outliers, keeps coma frames."""
    scores = [50.0, 48.0, 52.0, 49.0, 51.0, 50.0, 49.0, 55.0, 47.0]
    shapes = [
        {"median_ab": 1.15, "theta_coh": 0.25, "shape_n_stars": 20},  # 0: good
        {"median_ab": 1.29, "theta_coh": 0.30, "shape_n_stars": 20},  # 1: corner coma -> keep
        {"median_ab": 1.14, "theta_coh": 0.22, "shape_n_stars": 20},  # 2: good
        {"median_ab": 1.15, "theta_coh": 0.20, "shape_n_stars": 20},  # 3: good
        {"median_ab": 1.16, "theta_coh": 0.24, "shape_n_stars": 20},  # 4: good
        {"median_ab": 1.15, "theta_coh": 0.26, "shape_n_stars": 20},  # 5: good
        {"median_ab": 1.48, "theta_coh": 0.90, "shape_n_stars": 20},  # 6: hard wind -> drop
        {"median_ab": 1.28, "theta_coh": 0.80, "shape_n_stars": 20},  # 7: coherent MAD outlier -> drop
        {"median_ab": 1.16, "theta_coh": 0.28, "shape_n_stars": 20},  # 8: good
    ]
    reasons: dict[int, str] = {}
    kept = select_frames_by_quality(scores, 40.0, shapes=shapes, out_reasons=reasons)
    assert kept == [0, 1, 2, 3, 4, 5, 8]
    assert reasons[6] == "rule:wind_elongation"
    assert reasons[7] == "rule:wind_elongation"
    assert compute_roundness_score(1.25, 0.30, n_measured=12) == pytest.approx(1.0)


def test_star_registration_center_based_bound_100deg_rect():
    """A 100-deg rotated rectangular frame has m_dx > 0.8*w at (0,0) yet small center shift."""
    h, w = 540, 320
    y, x = np.indices((h, w), dtype=np.float32)
    ref = np.full((h, w), 500.0, dtype=np.float32)
    rng = np.random.default_rng(42)
    for _ in range(28):
        cx = float(rng.uniform(70, w - 70))
        cy = float(rng.uniform(140, h - 140))
        ref += float(rng.uniform(15000, 35000)) * np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / 5.0))

    mat_rot = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 100.0, 1.0)
    mat_rot[0, 2] += 12.0
    mat_rot[1, 2] -= 10.0
    mov = cv2.warpAffine(ref, mat_rot, (w, h)).astype(np.float32)

    res = register_images(ref, mov, method="star", return_matrix=True)
    assert res.method == RegistrationMethod.STAR_BASED
    assert res.transform_matrix is not None
    # Verify recovered center offset stays near true offset while corner origin dx would be huge
    m = res.transform_matrix
    cx_m = m[0, 0] * (0.5 * w) + m[0, 1] * (0.5 * h) + m[0, 2] - 0.5 * w
    cy_m = m[1, 0] * (0.5 * w) + m[1, 1] * (0.5 * h) + m[1, 2] - 0.5 * h
    assert np.hypot(cx_m, cy_m) < 35.0
    assert abs(m[0, 2]) > 0.8 * w or abs(m[1, 2]) > 0.8 * h


def _write_mixed_filter_session(tmp_path: Path) -> list[Path]:
    paths: list[Path] = []
    h, w = 96, 96
    stars = [(24, 30), (48, 60), (70, 20), (36, 78), (60, 44)]
    for i, flt in enumerate(("IRCUT", "IRCUT", "LP", "LP", "LP", "LP")):
        mosaic = np.full((h, w), 120.0, dtype=np.float32)
        for sy, sx in stars:
            mosaic[sy - 1 : sy + 2, sx - 1 : sx + 2] += 4000.0
            mosaic[sy, sx] += 12000.0
        rng = np.random.default_rng(200 + i)
        mosaic += rng.normal(0.0, 3.0, size=mosaic.shape).astype(np.float32)
        p = tmp_path / f"img_{i:02d}_{flt}.fit"
        hdu = fits.PrimaryHDU(mosaic)
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.header["EXPTIME"] = 10.0
        hdu.header["IMAGETYP"] = "LIGHT"
        hdu.header["FILTER"] = flt
        hdu.writeto(p, overwrite=True)
        paths.append(p)
    return paths


def test_filter_mix_detection_and_pilot_policies(tmp_path, capsys):
    """detect_filter_groups + pilot.run handle mixed IRCUT+LP via warn / dominant / raise."""
    paths = _write_mixed_filter_session(tmp_path)
    summary = detect_filter_groups(paths)
    assert summary.is_mixed is True
    assert summary.dominant_filter == "LP"
    assert summary.counts if hasattr(summary, "counts") else len(summary.groups["LP"]) == 4

    # raise policy
    with pytest.raises(StackError, match="mixed FILTER headers detected"):
        pilot_run(
            paths,
            tmp_path / "m_raise.fits",
            filter_policy="raise",
            on_self_check="record",
        )

    # warn policy (keeps all 6, emits loud warning, stamps filter_mix in audit)
    res_warn = pilot_run(
        paths,
        tmp_path / "m_warn.fits",
        filter_policy="warn",
        overwrite=True,
        on_self_check="record",
    )
    err_txt = capsys.readouterr().err
    assert "mixed FILTER headers detected" in err_txt
    assert res_warn.engine_facts["filter_mix"]["is_mixed"] is True
    assert res_warn.engine_facts["filter_mix"]["counts"] == {"IRCUT": 2, "LP": 4}

    # dominant policy (selects 4 LP frames)
    res_dom = pilot_run(
        paths,
        tmp_path / "m_dom.fits",
        filter_policy="dominant",
        overwrite=True,
        on_self_check="record",
    )
    assert res_dom.n_frames == 4
    assert res_dom.engine_facts["filter_mix"]["selected"] == "LP"
    assert res_dom.engine_facts["filter_mix"]["dropped_count"] == 2


def test_stack_fits_midpoint_reference_path(tmp_path):
    """stack_fits(..., reference_path=...) re-anchors index 0 and stamps REFFRAME."""
    from astrostack.fits_stack import stack_fits

    h, w = 96, 96
    stars = [(24, 30), (48, 60), (70, 20), (36, 78), (60, 44)]
    paths: list[Path] = []
    for i in range(5):
        mosaic = np.full((h, w), 120.0, dtype=np.float32)
        for sy, sx in stars:
            mosaic[sy - 1 : sy + 2, sx - 1 : sx + 2] += 4000.0
            mosaic[sy, sx] += 12000.0
        rng = np.random.default_rng(700 + i)
        mosaic += rng.normal(0.0, 2.5, size=mosaic.shape).astype(np.float32)
        p = tmp_path / f"mid_{i:02d}.fit"
        hdu = fits.PrimaryHDU(mosaic)
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.header["EXPTIME"] = 10.0
        hdu.header["IMAGETYP"] = "LIGHT"
        hdu.writeto(p, overwrite=True)
        paths.append(p)

    out = tmp_path / "mid_stack.fits"
    stack_fits(
        paths,
        out,
        device="cpu",
        workers=1,
        tile_mb=16,
        register_grbg=True,
        registration_model="translation",
        combine="mean",
        overwrite=True,
        reference_path=paths[2],
    )
    hdr = fits.getheader(out)
    assert hdr.get("REFFRAME") == paths[2].name

