"""AP-38: ASTIDX02 8-byte color memmap index & all-sky GAIA-BPRP calibration tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from astropy.wcs import WCS

from astrostack.celestial.calib.gaia_bprp import (
    _IRCUT_CBG,
    _IRCUT_CRG,
    _LP_CBG,
    _LP_CRG,
    _TEFF_KNOTS_K,
    GaiaBprpParams,
    compute_gaia_bprp_calibration,
    resolve_object_radec_hint,
)
from astrostack.celestial.calib.synphot import (
    XP_GRID_NM,
    load_curve_json,
    load_sensor_profile,
    white_reference_ratios,
    white_reference_spectrum,
)
from astrostack.celestial.plate_solving import (
    build_star_index,
    build_star_index_from_csv,
    clear_star_index_cache,
    open_star_index_mmap,
    query_star_index_cone_color,
    solve_plate_memmap,
)
from astrostack.finish_guided import project_catalog


def _tangent_wcs(
    ra0: float = 210.0, dec0: float = 30.0, scale_arcsec: float = 3.74, crpix: tuple[float, float] = (256.0, 256.0)
) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra0, dec0]
    w.wcs.crpix = [crpix[0], crpix[1]]
    deg_px = scale_arcsec / 3600.0
    w.wcs.cd = np.array([[deg_px, 0.0], [0.0, deg_px]], dtype=np.float64)
    return w


def test_astidx02_bprp_and_teff_rust_python_parity_plus_v1_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_star_index_cache()
    rng = np.random.default_rng(38)
    n = 400
    ra = np.mod(359.9 + rng.uniform(-0.4, 0.4, size=n), 360.0)
    dec = 12.0 + rng.uniform(-0.4, 0.4, size=n)
    mag = rng.uniform(7.5, 14.5, size=n)
    bp_rp = rng.uniform(-0.2, 2.2, size=n)
    bp_rp[0] = np.nan
    teff = rng.uniform(3800.0, 9000.0, size=n)
    teff[0] = 0.0

    p_v1 = tmp_path / "v1.astidx"
    p_bp = tmp_path / "v2_bprp.astidx"
    p_tf = tmp_path / "v2_teff.astidx"

    assert build_star_index(p_v1, ra, dec, mag) == n
    assert p_v1.stat().st_size == 32 + 6 * n

    assert build_star_index(p_bp, ra, dec, mag, bp_rp=bp_rp) == n
    assert p_bp.stat().st_size == 32 + 8 * n

    assert build_star_index(p_tf, ra, dec, mag, teff_k=teff) == n
    assert p_tf.stat().st_size == 32 + 8 * n

    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    info_bp = open_star_index_mmap(p_bp)
    assert info_bp["version"] == 2
    assert info_bp["color_mode"] == "bp_rp"
    info_warm = open_star_index_mmap(p_bp)
    assert info_warm["already_loaded"] is True
    assert info_warm["init_ms"] < 1.0

    rs_bp = query_star_index_cone_color(p_bp, 359.9, 12.0, 0.6, max_stars=500)
    rs_tf = query_star_index_cone_color(p_tf, 359.9, 12.0, 0.6, max_stars=500)
    rs_v1 = query_star_index_cone_color(p_v1, 359.9, 12.0, 0.6, max_stars=500)
    assert rs_v1.shape[1] == 5 and np.all(np.isnan(rs_v1[:, 3:]))

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    py_bp = query_star_index_cone_color(p_bp, 359.9, 12.0, 0.6, max_stars=500)
    py_tf = query_star_index_cone_color(p_tf, 359.9, 12.0, 0.6, max_stars=500)
    np.testing.assert_allclose(rs_bp, py_bp, rtol=0.0, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(rs_tf, py_tf, rtol=0.0, atol=1e-6, equal_nan=True)
    clear_star_index_cache()


def test_build_from_csv_preserves_bprp_and_project_catalog_reads_astidx(tmp_path: Path) -> None:
    clear_star_index_cache()
    w = _tangent_wcs(crpix=(540.0, 960.0))
    rng = np.random.default_rng(77)
    n_cat = 120
    xs = rng.uniform(120.0, 960.0, size=n_cat)
    ys = rng.uniform(200.0, 1720.0, size=n_cat)
    sky = w.all_pix2world(np.column_stack([xs, ys]), 0)
    mags = np.linspace(7.5, 14.5, n_cat)
    csv_p = tmp_path / "field.csv"
    with open(csv_p, "w", encoding="utf-8") as fh:
        fh.write("ra,dec,phot_g_mean_mag,bp_rp\n")
        for i in range(n_cat):
            fh.write(f"{sky[i, 0]:.6f},{sky[i, 1]:.6f},{mags[i]:.3f},{0.55 + i * 0.01:.3f}\n")

    idx_p = build_star_index_from_csv(csv_p)
    assert idx_p.stat().st_size == 32 + 8 * n_cat
    px, py, pm, pbp = project_catalog(w, (1920, 1080), idx_p, mag_limit=15.0)
    assert len(px) == n_cat
    assert np.all(np.isfinite(pbp))
    assert np.allclose(pbp.min(), 0.55, atol=0.01)

    sol = solve_plate_memmap(
        idx_p,
        np.column_stack([xs[:20], ys[:20]]),
        10.0 ** (-0.4 * mags[:20]) * 1e6,
        (1920, 1080),
        seed_radec=(210.02, 29.98),
        pixel_scale_arcsec=3.74,
        deadline_ms=1500.0,
    )
    assert len(sol.matches) >= 10
    clear_star_index_cache()


@pytest.mark.parametrize("mode", ["ircut", "lp"])
def test_gaia_bprp_synthetic_gain_recovery(mode: str) -> None:
    calib_dir = Path(__file__).resolve().parents[1] / "data" / "calib" / "spcc_response_bench"
    sensor_path = calib_dir / "seestar.json"
    lp_curves = load_curve_json(calib_dir / "seestar_lp.json") if mode == "lp" else None

    sensor, _ = load_sensor_profile(str(sensor_path))
    resp = {ch: c.on(XP_GRID_NM).copy() for ch, c in sensor.items()}
    if lp_curves:
        for fc in lp_curves:
            mult = fc.on(XP_GRID_NM)
            for ch in resp:
                resp[ch] *= mult
    wspec = white_reference_spectrum("teff:6500", XP_GRID_NM)
    wrg, wbg = white_reference_ratios(wspec, resp, XP_GRID_NM)

    rng = np.random.default_rng(101 if mode == "ircut" else 202)
    h, w_img = 512, 512
    img = rng.normal(0.0, 0.5, size=(h, w_img, 3)).astype(np.float32)
    wcs = _tangent_wcs()

    n_stars = 36
    gx = rng.uniform(50.0, w_img - 50.0, size=n_stars)
    gy = rng.uniform(50.0, h - 50.0, size=n_stars)
    # Keep minimum separation > 14 px so cutouts do not overlap
    pts: list[tuple[float, float]] = []
    for x, y in zip(gx, gy):
        if all(math.hypot(x - px0, y - py0) > 16.0 for px0, py0 in pts):
            pts.append((float(x), float(y)))
    pts_arr = np.array(pts)
    n_ok = len(pts_arr)
    assert n_ok >= 22
    teffs = rng.uniform(4600.0, 6800.0, size=n_ok)
    crg = np.interp(teffs, _TEFF_KNOTS_K, _LP_CRG if mode == "lp" else _IRCUT_CRG)
    cbg = np.interp(teffs, _TEFF_KNOTS_K, _LP_CBG if mode == "lp" else _IRCUT_CBG)

    # Plant camera tint matching gains=(0.82, 1.00, 0.88) (so image has inverted factor)
    true_gains = np.array([0.82, 1.00, 0.88], dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w_img]
    sigma = 1.6
    for i, (cx, cy) in enumerate(pts_arr):
        g_amp = 400.0
        r_amp = g_amp * (crg[i] / wrg) / true_gains[0]
        b_amp = g_amp * (cbg[i] / wbg) / true_gains[2]
        psf = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
        img[..., 0] += r_amp * psf
        img[..., 1] += g_amp * psf
        img[..., 2] += b_amp * psf

    sky = wcs.all_pix2world(pts_arr, 0)
    res = compute_gaia_bprp_calibration(
        img,
        wcs,
        catalog_ra=sky[:, 0],
        catalog_dec=sky[:, 1],
        catalog_mag=np.full(n_ok, 11.0),
        catalog_teff=teffs,
        sensor_profile=str(sensor_path),
        filter_curves=lp_curves,
        params=GaiaBprpParams(min_stars=15),
    )
    assert res.n_good >= 18
    np.testing.assert_allclose(res.gains, true_gains, rtol=0.015, atol=0.015)


def test_resolve_object_radec_hint_fallback() -> None:
    assert resolve_object_radec_hint({"RA": 10.0, "DEC": 20.0}) == (10.0, 20.0)
    assert resolve_object_radec_hint({"OBJECT": "M 33"}) == pytest.approx((23.4621, 30.6602))
    assert resolve_object_radec_hint({"OBJECT": "Unknown_Thing"}) is None


def test_ensure_allsky_siril_astidx_autobuilds_once_and_reuses(tmp_path: Path) -> None:
    from astrostack.celestial.catalogs.siril_pack import SirilCatalogHeader, write_siril_catalog
    from astrostack.celestial.plate_solving import ensure_allsky_siril_astidx

    clear_star_index_cache()
    astro_p = tmp_path / "siril_cat_healpix8_astro.dat"
    hdr = SirilCatalogHeader(
        title="TestAstro", gaia_version=3, healpix_level=1,
        catalog_type=1, chunked=0, chunk_healpix_level=0,
        chunk_pixel=0, first_pixel=0, last_pixel=47,
    )
    ra = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    dec = np.array([-5.0, 0.0, 5.0], dtype=np.float64)
    mag = np.array([10.0, 11.5, 16.0], dtype=np.float64)
    teff = np.array([5800.0, 0.0, 4500.0], dtype=np.float64)
    write_siril_catalog(astro_p, header=hdr, ra_deg=ra, dec_deg=dec, g_mag=mag, teff_k=teff)

    cache_dir = tmp_path / "gaia_cache"
    built = ensure_allsky_siril_astidx(cache_dir, astro_p, mag_limit=14.5)
    assert built is not None and built.is_file()
    info = open_star_index_mmap(built)
    assert info["version"] == 2
    assert info["color_mode"] == "teff_k"
    assert info["n_stars"] == 2  # mag=16.0 excluded by mag_limit=14.5
    # Calling again reuses existing index immediately without rebuilding
    reused = ensure_allsky_siril_astidx(cache_dir, tmp_path / "missing.dat", mag_limit=14.5)
    assert reused == built
    clear_star_index_cache()


def test_photometric_color_calibration_bprp_applies_gains_and_records_provenance() -> None:
    from astrostack.celestial.calib.gaia_bprp import photometric_color_calibration_bprp

    calib_dir = Path(__file__).resolve().parents[1] / "data" / "calib" / "spcc_response_bench"
    sensor_path = calib_dir / "seestar.json"
    sensor, _ = load_sensor_profile(str(sensor_path))
    resp = {ch: c.on(XP_GRID_NM).copy() for ch, c in sensor.items()}
    wspec = white_reference_spectrum("teff:6500", XP_GRID_NM)
    wrg, wbg = white_reference_ratios(wspec, resp, XP_GRID_NM)

    rng = np.random.default_rng(303)
    h, w_img = 400, 400
    img = rng.normal(0.0, 0.4, size=(h, w_img, 3)).astype(np.float32)
    wcs = _tangent_wcs(crpix=(200.0, 200.0))
    pts = []
    for _ in range(80):
        x, y = float(rng.uniform(45.0, w_img - 45.0)), float(rng.uniform(45.0, h - 45.0))
        if all(math.hypot(x - px0, y - py0) > 16.0 for px0, py0 in pts):
            pts.append((x, y))
    pts_arr = np.array(pts)
    n_ok = len(pts_arr)
    assert n_ok >= 20
    teffs = rng.uniform(4700.0, 6700.0, size=n_ok)
    crg = np.interp(teffs, _TEFF_KNOTS_K, _IRCUT_CRG)
    cbg = np.interp(teffs, _TEFF_KNOTS_K, _IRCUT_CBG)
    true_gains = np.array([0.85, 1.00, 0.90], dtype=np.float64)
    yy, xx = np.mgrid[0:h, 0:w_img]
    for i, (cx, cy) in enumerate(pts_arr):
        psf = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 1.6 * 1.6)).astype(np.float32)
        img[..., 0] += (350.0 * (crg[i] / wrg) / true_gains[0]) * psf
        img[..., 1] += 350.0 * psf
        img[..., 2] += (350.0 * (cbg[i] / wbg) / true_gains[2]) * psf
    sky = wcs.all_pix2world(pts_arr, 0)
    res = photometric_color_calibration_bprp(
        img,
        wcs,
        catalog_ra=sky[:, 0],
        catalog_dec=sky[:, 1],
        catalog_mag=np.full(n_ok, 11.0),
        catalog_teff=teffs,
        sensor_profile=str(sensor_path),
        catalog_source="astidx02:unit",
        params=GaiaBprpParams(min_stars=15),
    )
    assert res.method == "photometric_gaia_bprp"
    assert res.provenance.engine == "gaia_bprp"
    assert res.provenance.catalog_source == "astidx02:unit"
    np.testing.assert_allclose(res.gains, true_gains, rtol=0.02, atol=0.02)

