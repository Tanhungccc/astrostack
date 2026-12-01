"""AP-32: 8-Direction Decoy-Poisson WCS Gate + FOCALLEN consistency tests
(including Card 101 dense wrong-field rejection vectors)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.wcs import WCS

from astrostack.celestial.calib.auto_pcc import auto_pcc
from astrostack.celestial.wcs_check import (
    check_focal_length_consistency,
    compute_effective_focal_length_mm,
    decoy_poisson_wcs_check,
)


def _tan_wcs(ra_deg: float, dec_deg: float, *, scale_arcsec: float = 3.74, nx: int = 1080, ny: int = 1920) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra_deg, dec_deg]
    w.wcs.crpix = [nx / 2.0, ny / 2.0]
    deg_per_px = scale_arcsec / 3600.0
    w.wcs.cdelt = [-deg_per_px, deg_per_px]
    w.wcs.pc = np.eye(2)
    return w


def test_decoy_poisson_accepts_true_field_and_blocks_card101_dense_wrong_field() -> None:
    rng = np.random.default_rng(101)
    # Dense wrong Milky Way field around RA=185, Dec=-60 (Card 101 failure signature):
    # lots of random background catalog stars within ~0.5 deg so 4-8 stars fall
    # inside 3" purely by chance across shifted orientations.
    n_cat = 800
    cat_ra = 185.0 + rng.uniform(-0.8, 0.8, size=n_cat)
    cat_dec = -60.0 + rng.uniform(-0.8, 0.8, size=n_cat)

    # Wrong-field detections (uncorrelated with catalog) + inject 3 lucky alignments
    det_ra_wrong = 185.0 + rng.uniform(-0.6, 0.6, size=60)
    det_dec_wrong = -60.0 + rng.uniform(-0.6, 0.6, size=60)
    bad = decoy_poisson_wcs_check(det_ra_wrong, det_dec_wrong, cat_ra, cat_dec)
    assert bad["verdict"] == "bad", f"dense false field must be rejected: {bad}"
    assert bad["p"] > 0.01 or bad["matched"] < 2.0 * bad["chance"]

    # True solution on the same dense field (with realistic <0.4" astrometric jitter)
    idx = rng.choice(n_cat, size=50, replace=False)
    det_ra_good = cat_ra[idx] + rng.normal(0.0, 0.3 / 3600.0, size=50)
    det_dec_good = cat_dec[idx] + rng.normal(0.0, 0.3 / 3600.0, size=50)
    good = decoy_poisson_wcs_check(det_ra_good, det_dec_good, cat_ra, cat_dec)
    assert good["verdict"] == "good", f"true solution must pass: {good}"
    assert good["matched"] >= 45
    assert good["p"] < 1e-6


def test_decoy_poisson_handles_ra_0_360_wraparound() -> None:
    rng = np.random.default_rng(360)
    # Footprint straddling RA=0 / 360
    offsets_ra = rng.uniform(-0.4, 0.4, size=120)
    cat_ra = np.mod(offsets_ra, 360.0)
    cat_dec = rng.uniform(-10.4, -9.6, size=120)
    det_ra = cat_ra[:25]
    det_dec = cat_dec[:25]
    res = decoy_poisson_wcs_check(det_ra, det_dec, cat_ra, cat_dec)
    assert res["verdict"] == "good"
    assert res["n_cat"] >= 15


def test_effective_focal_length_and_flmismatch_gate() -> None:
    # Seestar-like optics: XPIXSZ = 2.9 um, FOCALLEN = 160 mm -> scale ~ 3.739"/px
    f_eff = compute_effective_focal_length_mm(3.739, 2.9)
    assert f_eff == pytest.approx(159.98, abs=0.2)

    wcs_ok = _tan_wcs(337.4, -20.8, scale_arcsec=3.74)
    ok_res = check_focal_length_consistency(wcs_ok, {"FOCALLEN": 160.0, "XPIXSZ": 2.9})
    assert ok_res["ok"] is True
    assert ok_res["flag"] is None

    # Wrong plate scale (off by > 15%, e.g. wrong WCS/binning) triggers FLMISMATCH
    wcs_bad = _tan_wcs(337.4, -20.8, scale_arcsec=5.5)
    bad_res = check_focal_length_consistency(wcs_bad, {"FOCALLEN": 160.0, "XPIXSZ": 2.9})
    assert bad_res["ok"] is False
    assert bad_res["flag"] == "FLMISMATCH"
    assert bad_res["rel_diff"] > 0.15


def test_auto_pcc_rejects_wcs_failing_decoy_and_flags_flmismatch(monkeypatch) -> None:
    rng = np.random.default_rng(42)
    rgb = (1000.0 + rng.normal(0.0, 5.0, (96, 96, 3))).astype(np.float32)
    yy, xx = np.indices((96, 96), dtype=np.float32)
    for cy, cx in ((24.0, 24.0), (48.0, 48.0), (72.0, 72.0), (30.0, 70.0)):
        rgb += 2500.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 6.0)[..., None]

    wcs = _tan_wcs(185.0, -60.0, scale_arcsec=5.5)
    cat_ra = 185.0 + rng.uniform(-0.7, 0.7, size=500)
    cat_dec = -60.0 + rng.uniform(-0.7, 0.7, size=500)
    det_ra = 185.0 + rng.uniform(-0.5, 0.5, size=40)
    det_dec = -60.0 + rng.uniform(-0.5, 0.5, size=40)

    import astrostack.celestial.calib.auto_pcc as ap
    import astrostack.photometric_calib as pc

    monkeypatch.setattr(
        ap, "_field_readiness", lambda *a, **k: ("ok", "stubbed ready")
    )
    called_fallback = []

    def _stub_fallback(arr, method, reason=None):
        called_fallback.append(reason)
        return SimpleNamespace(
            rgb=arr,
            gains=(1.0, 1.0, 1.0),
            method="star_wb",
            fallback_reason=reason,
            n_matches=0,
            provenance=SimpleNamespace(fallback_reason=reason, white_ref="teff:6500"),
        )

    monkeypatch.setattr(pc, "_fallback_calibration", _stub_fallback)
    # Re-bind inside auto_pcc's local import target
    monkeypatch.setattr("astrostack.photometric_calib._fallback_calibration", _stub_fallback)

    res = auto_pcc(
        rgb,
        wcs,
        header={"FOCALLEN": 160.0, "XPIXSZ": 2.9},
        detected_radec=(det_ra, det_dec),
        catalog_radec=(cat_ra, cat_dec),
    )
    assert called_fallback, "bad decoy WCS must force fallback before SPCC v2"
    assert "wcs_decoy_rejected" in str(res.fallback_reason)
    assert "FLMISMATCH" in str(res.fallback_reason)


def test_solve_stack_wcs_rejects_card101_decoy_bad_candidate(tmp_path, monkeypatch) -> None:
    """Card 101 regression: if solve_plate returns >= SOLVE_MIN_INLIERS matches on a
    dense wrong field, solve_stack_wcs must reject it when Decoy-Poisson says 'bad'."""
    from types import SimpleNamespace

    import astrostack.celestial.plate_solving as ps
    import astrostack.finish_guided as fg

    cache_csv = tmp_path / "gaia_185.0_-60.0_1.0.csv"
    rng = np.random.default_rng(77)
    rows = ["ra,dec,phot_g_mean_mag,bp_rp"]
    for _ in range(180):
        rows.append(
            f"{185.0 + rng.uniform(-0.22, 0.22):.6f},"
            f"{-60.0 + rng.uniform(-0.22, 0.22):.6f},"
            f"{rng.uniform(10.0, 16.0):.2f},0.8"
        )
    cache_csv.write_text("\n".join(rows), encoding="utf-8")

    # 20 image detections scattered randomly in pixel space
    img = np.zeros((256, 256), dtype=np.float32)
    fake_stars = [
        SimpleNamespace(
            x=float(rng.uniform(20, 236)),
            y=float(rng.uniform(20, 236)),
            intensity=1000.0 - i,
        )
        for i in range(20)
    ]
    monkeypatch.setattr(fg, "detect_solve_stars_cached", lambda *a, **k: fake_stars)
    monkeypatch.setattr(fg, "_field_screen_score", lambda *a, **k: 6)

    wrong_wcs = _tan_wcs(185.0, -60.0, scale_arcsec=3.74, nx=256, ny=256)
    monkeypatch.setattr(
        ps,
        "solve_plate",
        lambda *a, **k: SimpleNamespace(
            wcs=wrong_wcs,
            matches=[SimpleNamespace()] * 12,  # clears SOLVE_MIN_INLIERS=10!
            rms_arcsec=0.09,
        ),
    )

    assert fg.solve_stack_wcs(img, cache_dir=tmp_path) is None


def test_ap32_rust_vs_python_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rust PyO3 (`astrostack_core_rs.wcs`) and Python fallback must match within 1e-9."""
    from astrostack.celestial.wcs_check import _rust_wcs

    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    rs_mod = _rust_wcs()
    assert rs_mod is not None, "astrostack_core_rs.wcs extension must be built and importable"

    rng = np.random.default_rng(1234)
    # 1. Good field + RA 0/360 wrap
    cat_ra = np.mod(359.85 + rng.uniform(0.0, 0.3, size=80), 360.0)
    cat_dec = rng.uniform(-10.0, 10.0, size=80)
    det_ra = np.mod(cat_ra[:25] + rng.normal(0.0, 0.25 / 3600.0, size=25), 360.0)
    det_dec = cat_dec[:25] + rng.normal(0.0, 0.25 / 3600.0, size=25)

    # 2. Dense wrong-field (Card 101)
    dense_cat_ra = rng.uniform(100.0, 100.3, size=240)
    dense_cat_dec = rng.uniform(5.0, 5.3, size=240)
    bad_det_ra = rng.uniform(100.0, 100.3, size=40)
    bad_det_dec = rng.uniform(5.0, 5.3, size=40)

    # 3. Unknown (<10 detections)
    cases = [
        (det_ra, det_dec, cat_ra, cat_dec),
        (bad_det_ra, bad_det_dec, dense_cat_ra, dense_cat_dec),
        (det_ra[:5], det_dec[:5], cat_ra, cat_dec),
    ]

    for dra, ddec, cra, cdec in cases:
        monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
        res_rs = decoy_poisson_wcs_check(dra, ddec, cra, cdec)
        res_direct = rs_mod.decoy_poisson_wcs_check_rs(
            dra.tolist(), ddec.tolist(), cra.tolist(), cdec.tolist(),
            3.0, 60.0, 0.01, 15, 10,
        )
        verdict_d, matched_d, chance_d, p_d, n_det_d, n_cat_d = res_direct
        assert (
            res_rs["verdict"],
            res_rs["matched"],
            res_rs["chance"],
            res_rs["p"],
            res_rs["n_det"],
            res_rs["n_cat"],
        ) == (verdict_d, matched_d, chance_d, p_d, n_det_d, n_cat_d)

        monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
        assert _rust_wcs() is None
        res_py = decoy_poisson_wcs_check(dra, ddec, cra, cdec)

        assert res_rs["verdict"] == res_py["verdict"]
        assert res_rs["matched"] == res_py["matched"]
        assert res_rs["n_det"] == res_py["n_det"]
        assert res_rs["n_cat"] == res_py["n_cat"]
        assert res_rs["chance"] == pytest.approx(res_py["chance"], rel=1e-12, abs=1e-12)
        assert res_rs["p"] == pytest.approx(res_py["p"], rel=1e-9, abs=1e-12)

    # Focal length parity (Python wrapper + Rust submodule export)
    monkeypatch.delenv("ASTROSTACK_DISABLE_RUST", raising=False)
    fl_rs = compute_effective_focal_length_mm(1.27, 2.9)
    fl_direct = rs_mod.effective_focal_length_mm_rs(1.27, 2.9)
    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
    fl_py = compute_effective_focal_length_mm(1.27, 2.9)
    assert fl_rs == pytest.approx(fl_py, rel=1e-12, abs=1e-12)
    assert fl_direct == pytest.approx(fl_py, rel=1e-12, abs=1e-12)
