"""AP-37 / Rank 1: Parity & regression tests for Rust quality (star shapes + FWHM)
and registration (triangle matching + stack RANSAC affine) vs Python reference (`ASTROSTACK_DISABLE_RUST=1`).
"""
from __future__ import annotations

import glob
from pathlib import Path

from astropy.io import fits
import numpy as np
import pytest

from astrostack.cfa import convert_pattern_to_grbg, grbg_green_superpixels
from astrostack.quality.quality_score import (
    compute_quality_score,
    measure_star_shapes_from_fullres,
    median_fwhm_from_positions,
)
from astrostack.registration.pipeline import register_images
from astrostack.registration.star_alignment import (
    StarCandidate,
    match_triangles_ransac_stars,
)


def _require_rust_extensions():
    import astrostack_core_rs  # type: ignore

    q = getattr(astrostack_core_rs, "quality", None)
    r = getattr(astrostack_core_rs, "registration", None)
    assert q is not None and hasattr(q, "measure_star_shapes_and_fwhm")
    assert q is not None and hasattr(q, "median_fwhm_from_positions")
    assert r is not None and hasattr(r, "match_triangles_ransac")
    return q, r


def _synth_bayer_starfield(
    h: int = 512,
    w: int = 512,
    *,
    sx: float = 1.6,
    sy: float = 1.6,
    theta_deg: float = 0.0,
    seed: int = 37,
) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    rng = np.random.default_rng(seed)
    img = rng.normal(1000.0, 6.0, size=(h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    th = np.radians(theta_deg)
    c, s = float(np.cos(th)), float(np.sin(th))
    positions: list[tuple[float, float, float]] = []
    for r_i in range(4):
        for c_i in range(4):
            cx = 64.0 + c_i * 120.0 + float(rng.uniform(-8.0, 8.0))
            cy = 64.0 + r_i * 120.0 + float(rng.uniform(-8.0, 8.0))
            amp = float(rng.uniform(2500.0, 8000.0))
            x0, x1 = max(0, int(cx) - 16), min(w, int(cx) + 17)
            y0, y1 = max(0, int(cy) - 16), min(h, int(cy) + 17)
            dx = xx[y0:y1, x0:x1] - cx
            dy = yy[y0:y1, x0:x1] - cy
            xr = c * dx + s * dy
            yr = -s * dx + c * dy
            img[y0:y1, x0:x1] += (
                amp * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))
            ).astype(np.float32)
            # In superpixel (half-res) coords for full-res Bayer tests
            positions.append((cx * 0.5, cy * 0.5, 0.4))
    return img, positions


@pytest.mark.parametrize("pattern", ["GRBG", "RGGB", "BGGR", "GBRG", None])
@pytest.mark.parametrize("trailed", [False, True])
def test_rust_star_shapes_and_fwhm_parity_all_bayer_and_mono(
    monkeypatch, pattern: str | None, trailed: bool
) -> None:
    _require_rust_extensions()
    img, sp_positions = _synth_bayer_starfield(
        sx=3.0 if trailed else 1.7,
        sy=1.5 if trailed else 1.7,
        theta_deg=28.0 if trailed else 0.0,
        seed=101 if trailed else 37,
    )
    small_shape = (img.shape[0] // 2, img.shape[1] // 2) if pattern is not None else img.shape
    pos_used = sp_positions if pattern is not None else [(x * 2.0, y * 2.0, b) for x, y, b in sp_positions]

    # Normalized downscaled plane for FWHM parity check
    lo, hi = float(np.min(img)), float(np.max(img))
    img_norm = ((img.astype(np.float64) - lo) / max(hi - lo, 1e-6))

    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    rs_shape = measure_star_shapes_from_fullres(img, pos_used, small_shape, cfa_pattern=pattern)
    rs_fwhm = median_fwhm_from_positions(img_norm, [(x * (1.0 if pattern is None else 2.0), y * (1.0 if pattern is None else 2.0), b) for x, y, b in pos_used])
    rs_q = compute_quality_score(
        img[::2, ::2] if pattern is not None else img,
        fullres_image=img,
        cfa_pattern=pattern,
    )

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    py_shape = measure_star_shapes_from_fullres(img, pos_used, small_shape, cfa_pattern=pattern)
    py_fwhm = median_fwhm_from_positions(img_norm, [(x * (1.0 if pattern is None else 2.0), y * (1.0 if pattern is None else 2.0), b) for x, y, b in pos_used])
    py_q = compute_quality_score(
        img[::2, ::2] if pattern is not None else img,
        fullres_image=img,
        cfa_pattern=pattern,
    )

    assert rs_shape.n_measured == py_shape.n_measured
    assert abs(rs_shape.median_ab - py_shape.median_ab) <= 1e-5
    assert abs(rs_shape.median_ellipticity - py_shape.median_ellipticity) <= 1e-5
    assert abs(rs_shape.theta_coh - py_shape.theta_coh) <= 1e-5
    assert abs(rs_shape.central_ab - py_shape.central_ab) <= 1e-5
    assert abs(rs_shape.roundness_score - py_shape.roundness_score) <= 1e-5
    assert abs(rs_fwhm - py_fwhm) <= 1e-5

    assert abs(rs_q.metrics.fwhm_pixels - py_q.metrics.fwhm_pixels) <= 1e-5
    assert abs(rs_q.metrics.median_ab - py_q.metrics.median_ab) <= 1e-5
    assert abs(rs_q.metrics.median_ellipticity - py_q.metrics.median_ellipticity) <= 1e-5
    assert abs(rs_q.metrics.theta_coh - py_q.metrics.theta_coh) <= 1e-5
    assert abs(rs_q.metrics.central_ab - py_q.metrics.central_ab) <= 1e-5
    assert abs(rs_q.metrics.roundness_score - py_q.metrics.roundness_score) <= 1e-5
    assert abs(rs_q.score - py_q.score) <= 1e-4


@pytest.mark.parametrize("angle_deg", [0.0, 37.5, 90.0, 145.0, -172.0, 180.0])
def test_rust_triangle_ransac_parity_rotations(monkeypatch, angle_deg: float) -> None:
    _require_rust_extensions()
    coords = [
        (113.4, 147.2, 5000.0),
        (462.8, 173.1, 4800.0),
        (841.3, 219.7, 4600.0),
        (211.9, 417.5, 4400.0),
        (637.2, 463.9, 4200.0),
        (933.6, 541.3, 4000.0),
        (164.5, 742.1, 3800.0),
        (508.1, 809.4, 3600.0),
        (879.7, 813.8, 3400.0),
        (349.3, 291.6, 3200.0),
        (723.9, 619.2, 3000.0),
        (394.7, 918.5, 2800.0),
    ]
    mov_stars = [StarCandidate(x, y, inten) for x, y, inten in coords]
    th = np.radians(angle_deg)
    c, s = float(np.cos(th)), float(np.sin(th))
    cx, cy, tx, ty = 500.0, 500.0, 24.5, -18.25
    ref_stars = [
        StarCandidate(
            c * (x - cx) - s * (y - cy) + cx + tx,
            s * (x - cx) + c * (y - cy) + cy + ty,
            inten,
        )
        for x, y, inten in coords
    ]

    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    m_rs, conf_rs, _ = match_triangles_ransac_stars(ref_stars, mov_stars, min_inliers=6)
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    m_py, conf_py, _ = match_triangles_ransac_stars(ref_stars, mov_stars, min_inliers=6)

    assert m_rs is not None and m_py is not None
    assert np.max(np.abs(m_rs - m_py)) <= 1e-6
    assert abs(conf_rs - conf_py) <= 1e-6


def test_rust_parity_on_real_frames50_and_c34(monkeypatch) -> None:
    _require_rust_extensions()
    # Real frames50 quality check
    f50_dir = Path(r"D:/Users/LENOVO/Downloads/NGC7293/NGC7293")
    if not f50_dir.is_dir():
        f50_candidates = sorted(glob.glob(r"D:/Users/LENOVO/Downloads/**/Light_*.fit", recursive=True))
    else:
        f50_candidates = sorted(str(p) for p in f50_dir.glob("*.fit"))[:4]
    c34_dir = Path(r"D:/Users/LENOVO/Downloads/C34_sub/C34_sub")
    if not f50_candidates and not c34_dir.is_dir():
        pytest.skip("Real benchmark FITS datasets unavailable on this machine")

    if f50_candidates:
        sample_p = Path(f50_candidates[0])
        raw = np.asarray(fits.getdata(sample_p), dtype=np.float32)
        pat = str(fits.getheader(sample_p).get("BAYERPAT", "GRBG")).strip() or "GRBG"
        small = grbg_green_superpixels(convert_pattern_to_grbg(raw, pat))

        monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
        q_rs = compute_quality_score(small, fullres_image=raw, cfa_pattern=pat)
        monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
        q_py = compute_quality_score(small, fullres_image=raw, cfa_pattern=pat)

        for field in ("fwhm_pixels", "median_ab", "median_ellipticity", "theta_coh", "central_ab", "roundness_score"):
            assert abs(getattr(q_rs.metrics, field) - getattr(q_py.metrics, field)) <= 1e-5, field

    if c34_dir.is_dir():
        ref_p = c34_dir / "Light_C 34_10.0s_LP_20260627-022908.fit"
        mov_names = [
            "Light_C 34_10.0s_LP_20260627-033243.fit",
            "Light_C 34_10.0s_LP_20260627-033403.fit",
            "Light_C 34_10.0s_LP_20260627-033506.fit",
            "Light_C 34_10.0s_LP_20260627-033551.fit",
            "Light_C 34_10.0s_LP_20260627-034327.fit",
        ]
        if ref_p.is_file() and all((c34_dir / n).is_file() for n in mov_names):
            ref_g = grbg_green_superpixels(np.asarray(fits.getdata(ref_p), dtype=np.float32))
            for n in mov_names:
                mov_g = grbg_green_superpixels(np.asarray(fits.getdata(c34_dir / n), dtype=np.float32))
                monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
                r_rs = register_images(ref_g, mov_g, method="star", return_matrix=True, downscale_for_estimation=1)
                monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
                r_py = register_images(ref_g, mov_g, method="star", return_matrix=True, downscale_for_estimation=1)

                assert r_rs.transform_matrix is not None and r_py.transform_matrix is not None
                rot_rs = float(np.degrees(np.arctan2(r_rs.transform_matrix[1, 0], r_rs.transform_matrix[0, 0])))
                rot_py = float(np.degrees(np.arctan2(r_py.transform_matrix[1, 0], r_py.transform_matrix[0, 0])))
                assert abs(rot_rs - rot_py) < 0.05, f"{n}: rot rs={rot_rs} vs py={rot_py}"
                assert abs(r_rs.transform_matrix[0, 2] - r_py.transform_matrix[0, 2]) < 0.5
                assert abs(r_rs.transform_matrix[1, 2] - r_py.transform_matrix[1, 2]) < 0.5


def test_register_images_warp_false_matches_transform_exactly(monkeypatch) -> None:
    """Rank 1b: warp=False skips _apply_affine while yielding identical transform & metadata."""
    import astrostack.registration.pipeline as reg_pl

    img, _ = _synth_bayer_starfield(h=256, w=256, seed=91)
    ref = img[::2, ::2]
    # Rotate + translate moving frame
    import cv2

    h, w = ref.shape
    M_true = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 15.0, 1.0)
    M_true[0, 2] += 4.5
    M_true[1, 2] -= 3.2
    mov = cv2.warpAffine(ref, M_true, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    r_warp = reg_pl.register_images(ref, mov, method="star", return_matrix=True, downscale_for_estimation=1, warp=True)

    def forbid_warp(*args, **kwargs):
        raise AssertionError("_apply_affine must not be called when warp=False")

    monkeypatch.setattr(reg_pl, "_apply_affine", forbid_warp)
    r_nowarp = reg_pl.register_images(ref, mov, method="star", return_matrix=True, downscale_for_estimation=1, warp=False)

    assert r_warp.registered_image is not None
    assert r_nowarp.registered_image is None
    assert r_warp.transform_matrix is not None and r_nowarp.transform_matrix is not None
    assert float(np.max(np.abs(r_warp.transform_matrix - r_nowarp.transform_matrix))) == 0.0
    assert r_warp.confidence == r_nowarp.confidence
    assert r_warp.translation == r_nowarp.translation
    assert r_warp.metadata["n_inliers"] == r_nowarp.metadata["n_inliers"]


def test_rust_detect_and_refine_stars_parity_synthetic_and_real(monkeypatch) -> None:
    """Rank 1b: detect_and_refine_stars Rust vs ASTROSTACK_DISABLE_RUST=1 parity <= 1e-4 px."""
    from astrostack.quality.star_detection import detect_and_refine_stars

    q, _ = _require_rust_extensions()
    assert hasattr(q, "detect_and_refine_stars")
    assert hasattr(q, "detect_and_refine_stars_f64")

    img, _ = _synth_bayer_starfield(h=256, w=256, seed=77)
    img_norm = (img.astype(np.float64) - float(img.min())) / max(float(img.max() - img.min()), 1e-6)

    for arr in (img_norm, img.astype(np.float32)):
        cnt_rs, cands_rs = [], []
        monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
        stars_rs = detect_and_refine_stars(
            arr, sigma=2.0, threshold=3.0, min_separation=10, max_stars=50,
            refine=True, count_out=cnt_rs, candidates_out=cands_rs,
        )

        cnt_py, cands_py = [], []
        monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
        stars_py = detect_and_refine_stars(
            arr, sigma=2.0, threshold=3.0, min_separation=10, max_stars=50,
            refine=True, count_out=cnt_py, candidates_out=cands_py,
        )

        assert cnt_rs == cnt_py
        assert len(stars_rs) == len(stars_py) >= 12
        assert len(cands_rs) == len(cands_py)
        for s_r, s_p in zip(stars_rs, stars_py):
            assert abs(s_r.x - s_p.x) <= 1e-4
            assert abs(s_r.y - s_p.y) <= 1e-4
            assert abs(s_r.brightness - s_p.brightness) <= 1e-4
            assert abs(s_r.background - s_p.background) <= 1e-4
            assert abs((s_r.snr or 0.0) - (s_p.snr or 0.0)) <= 1e-3

    # Real frame check (frames50 / NGC7293 or C34_sub)
    real_paths = sorted(glob.glob(r"D:/Users/LENOVO/Downloads/**/Light_*.fit", recursive=True))[:2]
    if real_paths:
        raw = np.asarray(fits.getdata(real_paths[0]), dtype=np.float32)
        pat = str(fits.getheader(real_paths[0]).get("BAYERPAT", "GRBG")).strip() or "GRBG"
        small = grbg_green_superpixels(convert_pattern_to_grbg(raw, pat))

        monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
        q_rs = compute_quality_score(small, fullres_image=raw, cfa_pattern=pat)
        monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
        q_py = compute_quality_score(small, fullres_image=raw, cfa_pattern=pat)

        assert abs(q_rs.score - q_py.score) <= 1e-3
        # Threshold-marginal 3-sigma noise pixels can flip by <= 0.2% (~1 of 4035)
        # under f64 summation/zoom rounding while top-50 stars & all metrics stay exact.
        assert abs(q_rs.metrics.num_stars - q_py.metrics.num_stars) <= max(
            2, int(0.002 * q_py.metrics.num_stars)
        )
        for field in ("fwhm_pixels", "snr", "median_ab", "theta_coh", "central_ab", "roundness_score"):
            assert abs(getattr(q_rs.metrics, field) - getattr(q_py.metrics, field)) <= 1e-4, field

        from astrostack.quality.quality_score import image_normalized

        norm_small = image_normalized(small)
        monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
        s_top_rs = detect_and_refine_stars(norm_small, sigma=2.0, threshold=3.0, min_separation=10, max_stars=50, refine=True)
        monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
        s_top_py = detect_and_refine_stars(norm_small, sigma=2.0, threshold=3.0, min_separation=10, max_stars=50, refine=True)
        assert len(s_top_rs) == len(s_top_py)
        for sr, sp in zip(s_top_rs, s_top_py):
            assert abs(sr.x - sp.x) <= 1e-4 and abs(sr.y - sp.y) <= 1e-4
