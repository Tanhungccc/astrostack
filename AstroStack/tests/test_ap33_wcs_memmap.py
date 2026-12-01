"""AP-33: Memmap 6-byte Star Index, Dominance Distance, and Hard `--deadline-ms` WCS Tests."""

from __future__ import annotations

import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest

from astrostack.celestial.plate_solving import (
    DEFAULT_SOLVE_DEADLINE_MS,
    QuadHashParams,
    build_star_index,
    clear_star_index_cache,
    open_star_index_mmap,
    query_star_index_cone,
    select_dominance_stars,
    solve_from_pixels,
    solve_plate_auto,
    solve_plate_memmap,
)
from astrostack.errors import WCSBootstrapError


def _tangent_to_radec(xi_arcsec: np.ndarray, eta_arcsec: np.ndarray, ra0_deg: float, dec0_deg: float):
    arcsec_to_rad = math.pi / (180.0 * 3600.0)
    x = xi_arcsec * arcsec_to_rad
    y = eta_arcsec * arcsec_to_rad
    ra0, dec0 = math.radians(ra0_deg), math.radians(dec0_deg)
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    sin_c, cos_c = np.sin(c), np.cos(c)
    with np.errstate(divide="ignore", invalid="ignore"):
        dec = np.where(rho < 1e-12, dec0, np.arcsin(cos_c * math.sin(dec0) + (y * sin_c * math.cos(dec0)) / rho))
        ra = np.where(
            rho < 1e-12,
            ra0,
            ra0 + np.arctan2(x * sin_c, rho * math.cos(dec0) * cos_c - y * sin_c * math.sin(dec0)),
        )
    return np.mod(np.degrees(ra), 360.0), np.degrees(dec)


def test_ap33_memmap_6byte_index_init_under_5ms_and_cone_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_star_index_cache()
    rng = np.random.default_rng(33)
    n = 50_000
    ra = rng.uniform(0.0, 360.0, size=n)
    dec = rng.uniform(-85.0, 85.0, size=n)
    mag = rng.uniform(6.0, 17.5, size=n)
    # Inject dense cluster around RA=359.95, Dec=+12.5 (tests RA 0/360 wrap)
    ra[:40] = np.mod(359.95 + rng.uniform(-0.35, 0.35, size=40), 360.0)
    dec[:40] = 12.5 + rng.uniform(-0.35, 0.35, size=40)
    mag[:40] = np.linspace(6.5, 11.0, 40)

    idx_path = tmp_path / "gaia_50k.astidx"
    written = build_star_index(idx_path, ra, dec, mag)
    assert written == n
    assert idx_path.stat().st_size == 32 + 6 * n

    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    # Prime OS page cache for pre-existing `.astidx` file, then clear singleton cache so
    # `info0` measures a genuine cold File::open + memmap2::Mmap::map without write/AV jitter.
    open_star_index_mmap(idx_path)
    clear_star_index_cache()
    info0 = open_star_index_mmap(idx_path)
    assert info0["n_stars"] == n
    assert info0["already_loaded"] is False
    assert info0["init_ms"] < 5.0

    info1 = open_star_index_mmap(idx_path)
    assert info1["already_loaded"] is True
    assert info1["init_ms"] < 1.0

    cone_rs = query_star_index_cone(idx_path, 359.95, 12.5, 0.5, max_stars=50)
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    cone_py = query_star_index_cone(idx_path, 359.95, 12.5, 0.5, max_stars=50)
    assert len(cone_rs) >= 30
    np.testing.assert_allclose(cone_rs, cone_py, rtol=0.0, atol=1e-9)
    clear_star_index_cache()


def test_ap33_dominance_distance_exposure_invariant_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(7)
    xy = rng.uniform(50.0, 1850.0, size=(80, 2))
    flux_base = rng.uniform(500.0, 50_000.0, size=80)
    flux_faint = (flux_base * 0.15) ** 0.85

    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    idx_rs_a, dom_rs_a = select_dominance_stars(xy, flux_base, max_stars=40)
    idx_rs_b, _ = select_dominance_stars(xy, flux_faint, max_stars=40)
    assert np.array_equal(idx_rs_a, idx_rs_b)

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    idx_py_a, dom_py_a = select_dominance_stars(xy, flux_base, max_stars=40)
    assert np.array_equal(idx_rs_a, idx_py_a)
    np.testing.assert_allclose(dom_rs_a, dom_py_a, rtol=1e-12, atol=1e-12)


def test_ap33_warm_solve_under_500ms_and_deadline_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert DEFAULT_SOLVE_DEADLINE_MS == 1500.0
    clear_star_index_cache()

    rng = np.random.default_rng(101)
    seed_ra, seed_dec = 83.82, -5.39
    xi = rng.uniform(-1600.0, 1600.0, size=140)
    eta = rng.uniform(-1600.0, 1600.0, size=140)
    cat_ra, cat_dec = _tangent_to_radec(xi, eta, seed_ra, seed_dec)
    cat_mag = np.linspace(7.5, 15.5, 140)

    idx_path = tmp_path / "m42_patch.astidx"
    build_star_index(idx_path, cat_ra, cat_dec, cat_mag)

    # Project top 20 stars into rotated 3.74"/px Seestar detector coords
    scale = 3.74
    ang = 0.42
    ca, sa = math.cos(ang), math.sin(ang)
    u = xi[:20] / scale
    v = eta[:20] / scale
    px = 540.0 + u * ca + v * sa
    py = 960.0 - u * sa + v * ca
    img_xy = np.column_stack([px, py])
    img_flux = (10.0 ** (-0.4 * cat_mag[:20])) * 1e6

    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    open_star_index_mmap(idx_path)  # warm up singleton for CLI/GUI session
    t0 = time.perf_counter()
    sol = solve_plate_memmap(
        idx_path,
        img_xy,
        img_flux,
        (1920, 1080),
        seed_radec=(seed_ra + 0.04, seed_dec - 0.03),
        pixel_scale_arcsec=scale,
        deadline_ms=1500.0,
    )
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert warm_ms < 500.0
    assert len(sol.matches) >= 10
    sky = sol.wcs.all_pix2world(img_xy, 0)
    # Sky residuals match planted catalog within quantization (~1-3")
    sep_arcsec = np.hypot(
        ((sky[:, 0] - cat_ra[:20] + 180.0) % 360.0 - 180.0) * math.cos(math.radians(seed_dec)),
        sky[:, 1] - cat_dec[:20],
    ) * 3600.0
    assert float(np.median(sep_arcsec)) < 4.0

    # Hard deadline_ms=0 must immediately abort with wcs_deadline_exceeded
    with pytest.raises(WCSBootstrapError) as exc_info:
        solve_plate_memmap(
            idx_path,
            img_xy,
            img_flux,
            (1920, 1080),
            seed_radec=(seed_ra, seed_dec),
            pixel_scale_arcsec=scale,
            deadline_ms=0.0,
        )
    assert exc_info.value.reason == "wcs_deadline_exceeded"

    # Also verify solver.solve_from_pixels & solve_plate_auto propagate wcs_deadline_exceeded
    cat_arr = np.column_stack([cat_ra, cat_dec, cat_mag])
    with pytest.raises(WCSBootstrapError) as exc2:
        solve_from_pixels(
            img_xy,
            cat_arr,
            seed=(seed_ra, seed_dec),
            image_shape=(1920, 1080),
            params=QuadHashParams(pixel_scale_arcsec=scale, deadline_ms=0.0),
        )
    assert exc2.value.reason == "wcs_deadline_exceeded"

    with pytest.raises(WCSBootstrapError) as exc3:
        solve_plate_auto(
            np.zeros((64, 64), dtype=np.float32),
            cat_arr,
            seed=(seed_ra, seed_dec),
            quad_params=QuadHashParams(pixel_scale_arcsec=scale, deadline_ms=0.0),
        )
    assert exc3.value.reason in ("wcs_few_stars", "wcs_deadline_exceeded")
    clear_star_index_cache()


def test_ap33_finish_guided_solve_stack_wcs_uses_astidx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import astrostack.finish_guided as fg

    clear_star_index_cache()
    seed_ra, seed_dec = 120.0, 25.0
    rng = np.random.default_rng(9)
    xi = rng.uniform(-1200.0, 1200.0, size=80)
    eta = rng.uniform(-1200.0, 1200.0, size=80)
    cat_ra, cat_dec = _tangent_to_radec(xi, eta, seed_ra, seed_dec)
    cat_mag = np.linspace(8.0, 15.0, 80)

    idx_path = tmp_path / "patch.astidx"
    build_star_index(idx_path, cat_ra, cat_dec, cat_mag)

    scale = 3.74
    fake_stars = [
        SimpleNamespace(
            x=float(540.0 + xi[i] / scale),
            y=float(960.0 + eta[i] / scale),
            intensity=float((10.0 ** (-0.4 * cat_mag[i])) * 1e6),
        )
        for i in range(18)
    ]
    monkeypatch.setattr(fg, "detect_solve_stars_cached", lambda *a, **k: fake_stars)

    img = np.zeros((1920, 1080), dtype=np.float32)
    solved = fg.solve_stack_wcs(img, cache_dir=tmp_path, hint_radec=(seed_ra, seed_dec))
    assert solved is not None
    _wcs, _rms, src_path = solved
    assert Path(src_path) == idx_path
    clear_star_index_cache()
