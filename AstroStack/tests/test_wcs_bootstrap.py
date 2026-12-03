"""Card 34 acceptance tests: quad-hash WCS bootstrap (task items T1-T5).

T1  synthetic field from a known TAN WCS -> solve recovers CRVAL/CRPIX
    (rms < 1" per card 34 §9.1, CRVAL < 0.1", solve < 0.25 s/frame budget
    class per card §10).
T2  header seed wrong by 0.5 deg -> still solves (restricted search radius;
    the anchor scan is translation-invariant, so the recovered WCS is the
    same within the linear-tangent curvature floor).
T3  too-few stars -> typed WCSBootstrapError, the stack continues WITHOUT
    WCS (logged, non-fatal at the ladder; documented reject at the list
    level) — zero silent skip.
T4  SIP off by default (card 34 §12.3 deferral): no A/B keys unless the
    gate (order param + rms_px + match count) passes; header emission
    pinned when it does.
T5  ladder ordering preserved: star success -> NO plate-solve call; star
    fail -> typed plate-solve attempt -> PC fallback intact; a frame the
    star rung finds implausible (60 deg rotation) is registered by the WCS
    rung and the composed affine warps it back onto the reference
    (end-to-end pin, pattern of test_pc_wrap_sign_end_to_end).

Supporting: Givens/lstsq parity (card §9.2), catalog contract (builtin
synthetic catalog + the offline parquet cache path), WCS header contract,
relative-WCS composition.

All offline — no Gaia download anywhere (task constraint); the catalog is
the injectable builtin synthetic field.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from astrostack.errors import PCRegistrationError, WCSBootstrapError
from astrostack.celestial.catalogs.gaia_patch import (
    StarCatalog,
    builtin_test_catalog,
    catalog_cache_path,
    load_cached_patch,
)
from astrostack.celestial.plate_solving import (
    QuadHashParams,
    solve_from_pixels,
    solve_plate,
    solve_plate_quadhash,
)
from astrostack.celestial.plate_solving.quads import lsq_fit
from astrostack.registration import register_image_list, register_images
from astrostack.registration.wcs_bootstrap import (
    WCSBootstrapper,
    relative_wcs,
    telemetry_event,
    wcs_to_header,
)

# ---------------------------------------------------------------------------
# Synthetic scene: a TRUE TAN WCS + a physical catalog (continuous magnitudes,
# the image detects the bright end) — Seestar geometry (3.74"/px, card 34 §1).
# ---------------------------------------------------------------------------

SCALE_ARCSEC = 3.74
SHAPE = (400, 400)
CENTER_RADec = (57.15, 24.11)


def _true_wcs() -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [200.0, 200.0]
    wcs.wcs.crval = list(CENTER_RADec)
    wcs.wcs.cd = np.array([[-SCALE_ARCSEC / 3600.0, 0.0], [0.0, SCALE_ARCSEC / 3600.0]])
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def _make_field(seed: int = 5, g_limit: float = 12.0):
    """Render the reference frame + return (image, catalog, true_wcs)."""
    true = _true_wcs()
    rng = np.random.default_rng(seed)
    n_cat = 500
    ex_x = rng.uniform(-150, SHAPE[1] + 150, n_cat)
    ex_y = rng.uniform(-150, SHAPE[0] + 150, n_cat)
    cra, cdec = true.all_pix2world(ex_x, ex_y, 0)
    cg = rng.uniform(8.0, 14.5, n_cat)
    catalog = np.column_stack([cra, cdec, cg])
    sel = cg <= g_limit
    sra, sdec, sg = cra[sel], cdec[sel], cg[sel]
    order = np.argsort(sg)
    sra, sdec, sg = sra[order], sdec[order], np.sort(sg)
    pos = np.column_stack(true.all_world2pix(sra, sdec, 0))
    inside = (pos[:, 0] > 12) & (pos[:, 0] < SHAPE[1] - 12) & (
        pos[:, 1] > 12
    ) & (pos[:, 1] < SHAPE[0] - 12)
    pos, sg = pos[inside], sg[inside]
    fluxes = 10 ** ((13.5 - sg) * 0.4) * 3000.0
    yv, xv = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    img = np.full(SHAPE, 800.0)
    sigma = 1.2
    for (x, y), f in zip(pos, fluxes):
        img += f * np.exp(-0.5 * ((xv - x) ** 2 + (yv - y) ** 2) / sigma**2) / (
            2.0 * math.pi * sigma * sigma
        )
    img = img + rng.normal(0.0, 12.0, SHAPE)
    return img.astype(np.float32), catalog, true


def _detect(img: np.ndarray) -> np.ndarray:
    from astrostack.registration.star_alignment import detect_stars

    det = detect_stars(img, threshold_factor=3.0, max_stars=500)
    return np.array([(s.x, s.y) for s in det], dtype=float)


def _crval_error_arcsec(wcs: WCS, true: WCS) -> float:
    truth = true.all_pix2world(
        [[(SHAPE[1] - 1) / 2.0, (SHAPE[0] - 1) / 2.0]], 0
    )[0]
    got = wcs.wcs.crval
    return math.hypot(
        (got[0] - truth[0]) * math.cos(math.radians(truth[1])),
        got[1] - truth[1],
    ) * 3600.0


@pytest.fixture(scope="module")
def scene():
    img, catalog, true = _make_field(seed=5)
    return img, catalog, true


@pytest.fixture(scope="module")
def pixels(scene):
    return _detect(scene[0])


# ---------------------------------------------------------------------------
# Supporting units: Givens parity (card §9.2) + catalog contract
# ---------------------------------------------------------------------------


def test_givens_lsq_parity_vs_lstsq() -> None:
    """Card 34 §9.2: the Givens port matches numpy.lstsq to < 1e-9."""
    rng = np.random.default_rng(34)
    for n in (3, 7, 40, 200):
        design = rng.normal(size=(n, 3))
        design[:, 2] = 1.0
        target = rng.normal(size=n)
        got = lsq_fit(design, target)
        ref, *_ = np.linalg.lstsq(design, target, rcond=None)
        assert float(np.max(np.abs(got - ref))) < 1e-9, f"n={n}: {got} vs {ref}"


def test_givens_lsq_exact_on_consistent_system() -> None:
    design = np.array([[1.0, 2.0, 1.0], [3.0, 4.0, 1.0], [5.0, 1.0, 1.0]])
    truth = np.array([0.3, -0.7, 2.0])
    assert float(np.max(np.abs(lsq_fit(design, design @ truth) - truth))) < 1e-9


def test_builtin_catalog_is_deterministic_and_injectable() -> None:
    a = builtin_test_catalog()
    b = builtin_test_catalog()
    assert a.catalog_id == "builtin-synthetic"
    np.testing.assert_array_equal(a.stars, b.stars)
    assert a.stars.shape[1] >= 3 and len(a.stars) >= 500
    cone = a.cone(CENTER_RADec[0], CENTER_RADec[1], 1.0, max_stars=50)
    assert 0 < len(cone) <= 50
    # injectable dataclass: a raw (M, >=2) array is accepted by the solver path
    raw = StarCatalog(stars=a.stars[:, :2], catalog_id="raw")
    assert raw.cone(CENTER_RADec[0], CENTER_RADec[1], 0.5).shape[1] == 2


def test_catalog_cache_path_contract(tmp_path) -> None:
    """Card 34 §3.2: data/catalogs/gaia_dr3/v1/{ra:06.2f}_{dec:+06.2f}.parquet.

    The default cache root already ends at the ``v1`` version directory, so
    an explicit root is used verbatim.
    """
    path = catalog_cache_path(57.15, 24.11, cache_root=tmp_path)
    assert path == tmp_path / "057.15_+24.11.parquet"
    with pytest.raises(WCSBootstrapError) as excinfo:
        load_cached_patch(57.15, 24.11, cache_root=tmp_path)
    assert excinfo.value.reason == "wcs_no_catalog"
    assert "run gaia_patch.build" in str(excinfo.value)


# ---------------------------------------------------------------------------
# T1: synthetic field from a known WCS -> CRVAL/CRPIX recovered
# ---------------------------------------------------------------------------


def test_t1_solve_recovers_crval_crpix(scene, pixels) -> None:
    img, catalog, true = scene
    assert len(pixels) >= 30
    params = QuadHashParams(
        pixel_scale_arcsec=SCALE_ARCSEC, search_radius_deg=3.0
    )
    started = time.perf_counter()
    solution = solve_from_pixels(
        pixels,
        catalog,
        seed=CENTER_RADec,
        image_shape=SHAPE,
        params=params,
        catalog_id="synthetic",
    )
    wall = time.perf_counter() - started
    # Card §9.1 gates: rms < 1", centre < 0.1"; card §10 budget class < 0.25 s.
    assert solution.rms_arcsec < 1.0, f"rms {solution.rms_arcsec:.3f}\""
    assert solution.quads_matched >= 3
    assert len(solution.matches) >= 10
    assert solution.method == "quadhash"
    assert _crval_error_arcsec(solution.wcs, true) < 0.1, (
        f"CRVAL error {_crval_error_arcsec(solution.wcs, true):.4f}\""
    )
    # CRPIX sits on the exact frame centre (FITS 1-based: +0.5 on (W-1)/2).
    np.testing.assert_allclose(
        solution.wcs.wcs.crpix, [200.5, 200.5], atol=1e-9
    )
    assert wall < 0.25, f"solve took {wall * 1000:.0f} ms (budget 250 ms)"
    # The CD matrix is the affine polar decomposition — square pixels, no shear.
    cd = np.asarray(solution.wcs.wcs.cd)
    scale = math.sqrt(abs(cd[0, 0] * cd[1, 1] - cd[0, 1] * cd[1, 0])) * 3600.0
    assert abs(scale - SCALE_ARCSEC) < 0.05 * SCALE_ARCSEC


def test_t1_solve_via_image_interface(scene) -> None:
    """The card §6 orchestration entry (detect inside) agrees with the core."""
    img, catalog, true = scene
    solution = solve_plate_quadhash(
        img, catalog, seed=CENTER_RADec, params=QuadHashParams(pixel_scale_arcsec=SCALE_ARCSEC)
    )
    assert solution.rms_arcsec < 1.0
    assert _crval_error_arcsec(solution.wcs, true) < 0.1


# ---------------------------------------------------------------------------
# T2: header seed wrong by 0.5 deg -> still solves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seed_offset", [(0.5, 0.5), (-0.5, -0.5), (0.5, -0.5)],
    ids=["plus-plus", "minus-minus", "plus-minus"],
)
def test_t2_seed_wrong_half_degree_still_solves(scene, pixels, seed_offset) -> None:
    _img, catalog, true = scene
    seed = (CENTER_RADec[0] + seed_offset[0], CENTER_RADec[1] + seed_offset[1])
    params = QuadHashParams(pixel_scale_arcsec=SCALE_ARCSEC, search_radius_deg=3.0)
    solution = solve_from_pixels(
        pixels, catalog, seed=seed, image_shape=SHAPE, params=params
    )
    assert solution.rms_arcsec < 1.0
    assert solution.quads_matched >= 3
    assert _crval_error_arcsec(solution.wcs, true) < 0.1


def test_t2_seed_scale_gate_rejects_wrong_scale(scene, pixels) -> None:
    """The ±20 % scale restriction is enforced with a typed reason.

    The gate runs on the SOLVED scale against the seed scale; a tolerance
    far below the solve's ~0.01 % accuracy forces the typed rejection on an
    otherwise-successful solve (the default ±20 % passes it, T1/T2).
    """
    _img, catalog, _true = scene
    with pytest.raises(WCSBootstrapError) as excinfo:
        solve_from_pixels(
            pixels,
            catalog,
            seed=CENTER_RADec,
            image_shape=SHAPE,
            params=QuadHashParams(
                pixel_scale_arcsec=SCALE_ARCSEC, scale_tolerance=1e-6
            ),
        )
    assert excinfo.value.reason == "wcs_scale_out_of_range"


# ---------------------------------------------------------------------------
# T3: too-few stars -> typed error, stack continues WITHOUT WCS
# ---------------------------------------------------------------------------


def test_t3_few_stars_typed_error_and_memoized_failure(scene) -> None:
    _img, catalog, _true = scene
    pixels = np.array([[50.0, 60.0], [120.0, 90.0]])  # 2 stars: no quad possible
    params = QuadHashParams(pixel_scale_arcsec=SCALE_ARCSEC)
    with pytest.raises(WCSBootstrapError) as excinfo:
        solve_from_pixels(
            pixels, catalog, seed=CENTER_RADec, image_shape=SHAPE, params=params
        )
    assert excinfo.value.reason == "wcs_few_stars"

    events: list[dict] = []
    boot = WCSBootstrapper(
        seed=CENTER_RADec,
        catalog=StarCatalog(stars=catalog, catalog_id="synthetic"),
        params=params,
        telemetry_sink=events.append,
    )
    with pytest.raises(WCSBootstrapError) as excinfo:
        boot.bootstrap_reference(np.full(SHAPE, 500.0, dtype=np.float32))
    assert excinfo.value.reason == "wcs_few_stars"
    assert boot.failure_reason == "wcs_few_stars"
    assert boot.reference_wcs is None
    # The failure is memoized (deterministic solver): re-raised, not re-solved.
    with pytest.raises(WCSBootstrapError) as excinfo:
        boot.bootstrap_reference(np.full(SHAPE, 500.0, dtype=np.float32))
    assert excinfo.value.reason == "wcs_few_stars"
    # Telemetry-loud: one wcs_bootstrap failure event per attempt (task item 3).
    assert events and events[0]["event"] == "wcs_bootstrap"
    assert events[0]["status"] == "failed"
    assert events[0]["reason"] == "wcs_few_stars"


def test_t3_missing_seed_is_typed(scene) -> None:
    _img, catalog, _true = scene
    boot = WCSBootstrapper(seed=None, catalog=catalog)
    with pytest.raises(WCSBootstrapError) as excinfo:
        boot.bootstrap_reference(_img)
    assert excinfo.value.reason == "wcs_seed_missing"


def test_t3_stack_continues_without_wcs(scene) -> None:
    """A frame failing every rung is a documented reject — never a crash.

    Both frames are 2-star fields: the reference bootstrap fails typed
    (wcs_few_stars), the WCS rung is skipped loud, and the PC last resort
    registers the pair (existing two-star pattern,
    test_ladder_star_fail_falls_to_pc_with_reason).
    """
    _img, catalog, _true = scene
    yv, xv = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]

    def two_star(offset: tuple[int, int]) -> np.ndarray:
        img = np.full(SHAPE, 500.0, dtype=np.float32)
        for cx, cy, f in ((45.0, 40.0, 30000.0), (110.0, 60.0, 25000.0)):
            img += (f * np.exp(-(((xv - cx) ** 2 + (yv - cy) ** 2) / 6.0))).astype(
                np.float32
            )
        return np.roll(img, shift=offset, axis=(0, 1))

    boot = WCSBootstrapper(
        seed=CENTER_RADec,
        catalog=StarCatalog(stars=catalog, catalog_id="synthetic"),
        params=QuadHashParams(pixel_scale_arcsec=SCALE_ARCSEC),
    )
    frames = [two_star((0, 0)), two_star((4, -3)), two_star((-2, 5))]
    registered, translations = register_image_list(
        frames, method="auto", wcs_bootstrapper=boot
    )
    # All three frames registered through PC (the WCS rung failed typed).
    assert len(registered) == 3
    assert all(t is not None for t in translations)
    assert boot.failure_reason == "wcs_few_stars"
    assert boot.reference_wcs is None


# ---------------------------------------------------------------------------
# T4: SIP off by default (card 34 §12.3)
# ---------------------------------------------------------------------------


def _step_field(scene, step_px: float) -> np.ndarray:
    """Rigid local-shift distortion: +x step across the frame middle.

    Quads fully inside either half keep their signature (rigid shift), so
    they still match at the frozen 0.007 tolerance while carrying a >1 px
    position residual — the card §12.3 SIP-gate precondition (position
    error WITHOUT strain; high-strain regions simply drop out).
    """
    img, _catalog, _true = scene
    rng = np.random.default_rng(5)
    n_cat = 500
    true = _true_wcs()
    ex_x = rng.uniform(-150, SHAPE[1] + 150, n_cat)
    ex_y = rng.uniform(-150, SHAPE[0] + 150, n_cat)
    cra, cdec = true.all_pix2world(ex_x, ex_y, 0)
    cg = rng.uniform(8.0, 14.5, n_cat)
    sel = cg <= 12.0
    sra, sdec, sg = cra[sel], cdec[sel], cg[sel]
    order = np.argsort(sg)
    sra, sdec, sg = sra[order], sdec[order], np.sort(sg)
    pos = np.column_stack(true.all_world2pix(sra, sdec, 0))
    inside = (pos[:, 0] > 12) & (pos[:, 0] < SHAPE[1] - 12) & (
        pos[:, 1] > 12
    ) & (pos[:, 1] < SHAPE[0] - 12)
    pos, sg = pos[inside], sg[inside]
    fluxes = 10 ** ((13.5 - sg) * 0.4) * 3000.0
    yv, xv = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    out = np.full(SHAPE, 800.0)
    sigma = 1.2
    for (x, y), f in zip(pos, fluxes):
        dx = step_px / (1.0 + math.exp(-(x - 200.0) / 12.0))
        out += f * np.exp(-0.5 * ((xv - (x + dx)) ** 2 + (yv - y) ** 2) / sigma**2) / (
            2.0 * math.pi * sigma * sigma
        )
    return (out + rng.normal(0.0, 12.0, SHAPE)).astype(np.float32)


def test_t4_sip_off_by_default(scene) -> None:
    from astrostack.registration.wcs_bootstrap import WCSBootstrapResult

    img_d = _step_field(scene, step_px=10.0)
    pixels_d = _detect(img_d)
    params = QuadHashParams(pixel_scale_arcsec=SCALE_ARCSEC)
    solution = solve_from_pixels(
        pixels_d, scene[1], seed=CENTER_RADec, image_shape=SHAPE, params=params
    )
    assert solution.wcs.sip is None  # card §12.3: deferred, OFF by default
    result = WCSBootstrapResult(wcs=solution.wcs, solution=solution, stats={})
    header = wcs_to_header(result)
    assert not [k for k in header if k.startswith(("A_", "B_"))]
    assert "A_ORDER" not in header and "B_ORDER" not in header
    # The standard WCS keys are present (task item 2 header contract).
    for key in ("WCSBOOT", "WCSAXES", "CTYPE1", "CTYPE2", "CRPIX1", "CRPIX2",
                "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2",
                "WCSMETH", "WCSQUADS", "WCSRMS", "WCSCAT"):
        assert key in header, f"missing {key}"
    assert header["WCSBOOT"] == (True, "WCS bootstrapped by restricted quad-hash solve")
    # The keys land on a real FITS header unchanged.
    hdr = fits.Header()
    hdr.update(header)
    assert hdr["WCSAXES"] == 2 and hdr["WCSBOOT"] is True


def test_t4_sip_gate_and_header_emission(scene) -> None:
    """With the gate satisfied, SIP order 3 is fitted and emitted.

    The production gate (rms_px > 1 AND >= 40 matches) stays frozen in
    ``QuadHashParams``; this test relaxes the COUNT floor to reach the gate
    with the 10 px step field (few surviving quads) — the fitting + header
    machinery is what is under test, the default stays OFF (previous test).
    """
    from astrostack.registration.wcs_bootstrap import WCSBootstrapResult

    img_d = _step_field(scene, step_px=10.0)
    pixels_d = _detect(img_d)
    params = QuadHashParams(
        pixel_scale_arcsec=SCALE_ARCSEC,
        sip_order=3,
        sip_min_matches=5,
        sip_min_rms_px=0.6,
    )
    solution = solve_from_pixels(
        pixels_d, scene[1], seed=CENTER_RADec, image_shape=SHAPE, params=params
    )
    assert solution.wcs.sip is not None
    assert solution.wcs.sip.a_order == 3
    assert solution.wcs.sip.b_order == 3
    # Degree-0/1 SIP terms are never emitted (folded into CRPIX/CD).
    result = WCSBootstrapResult(wcs=solution.wcs, solution=solution, stats={})
    header = wcs_to_header(result)
    sip_keys = [k for k in header if k.startswith(("A_", "B_"))]
    assert "A_ORDER" in header and "B_ORDER" in header
    for key in sip_keys:
        parts = key.split("_")
        if len(parts) == 3:
            assert int(parts[1]) + int(parts[2]) >= 2


# ---------------------------------------------------------------------------
# T5: ladder ordering preserved (patterns of test_firststep_registration.py)
# ---------------------------------------------------------------------------


def _two_star_frame(offset: tuple[int, int] = (0, 0)) -> np.ndarray:
    yv, xv = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    img = np.full(SHAPE, 500.0, dtype=np.float32)
    for cx, cy, f in ((45.0, 40.0, 30000.0), (110.0, 60.0, 25000.0)):
        img += (f * np.exp(-(((xv - cx) ** 2 + (yv - cy) ** 2) / 6.0))).astype(
            np.float32
        )
    return np.roll(img, shift=offset, axis=(0, 1))


def test_t5_star_success_never_calls_plate_solve(scene) -> None:
    img, catalog, _true = scene
    boot = WCSBootstrapper(
        seed=CENTER_RADec,
        catalog=StarCatalog(stars=catalog, catalog_id="synthetic"),
        params=QuadHashParams(pixel_scale_arcsec=SCALE_ARCSEC),
    )
    mov = np.roll(img, shift=(4, -6), axis=(0, 1))
    result = register_images(img, mov, method="auto", wcs_bootstrapper=boot)
    assert getattr(result.method, "value", str(result.method)) == "star"
    assert "wcs" not in result.metadata  # no WCS rung metadata on success
    # The ordering contract (task T5): a star-match success triggers NO
    # plate-solve call — the bootstrapper is untouched.
    assert boot._ref_result is None and boot._ref_error is None
    assert boot.reference_wcs is None


def test_t5_star_fail_plate_solve_attempted_then_pc_intact(scene) -> None:
    _img, catalog, _true = scene
    boot = WCSBootstrapper(
        seed=CENTER_RADec,
        catalog=StarCatalog(stars=catalog, catalog_id="synthetic"),
        params=QuadHashParams(pixel_scale_arcsec=SCALE_ARCSEC),
    )
    # Both frames 2-star: the reference solve fails typed, the rung falls
    # through loud, and the PC last resort still registers the pair.
    result = register_images(
        _two_star_frame((0, 0)),
        _two_star_frame((4, -3)),
        method="auto",
        wcs_bootstrapper=boot,
    )
    assert getattr(result.method, "value", str(result.method)) == "dft"
    assert result.metadata.get("pc") is True
    assert result.metadata.get("reason") == "star_match_failed"
    assert boot.failure_reason == "wcs_few_stars"  # typed, logged, non-fatal


def test_t5_star_fail_pc_gate_raises_typed(scene, caplog) -> None:
    """Rich reference + 2-star moving frame: the rung-2 attempt solves the
    REFERENCE (task item 2 flow) then fails typed on the mov, logs loud and
    falls through to PC whose own gate raises the typed PC reason."""
    import logging

    img, catalog, _true = scene
    boot = WCSBootstrapper(
        seed=CENTER_RADec,
        catalog=StarCatalog(stars=catalog, catalog_id="synthetic"),
        params=QuadHashParams(pixel_scale_arcsec=SCALE_ARCSEC),
    )
    with caplog.at_level(logging.WARNING, logger="astrostack.registration.pipeline"):
        with pytest.raises(PCRegistrationError) as excinfo:
            register_images(img, _two_star_frame((4, -3)), method="auto",
                            wcs_bootstrapper=boot)
    assert excinfo.value.reason in ("pc_ratio_below_gate", "pc_no_peak")
    # The reference plate-solve DID happen (the rung-2 attempt bootstraps it).
    assert boot.reference_wcs is not None
    # The mov failure was logged loud with its typed reason, non-fatal.
    assert any("wcs_few_stars" in rec.message for rec in caplog.records)


def test_t5_wcs_rung_registers_rotated_frame_end_to_end(scene, monkeypatch) -> None:
    """A 60-deg-rotated sparse frame: the star rung natively handles +/-180 deg
    Alt-Az rotation since card 026a091; when the star plausibility guard vetoes
    a frame, the WCS rung (rotation-invariant) takes over and the composed
    affine warps it back onto the reference."""
    import cv2

    from astrostack.registration import pipeline as reg_pipeline
    from astrostack.registration.pipeline import _ImplausibleStarTransform, _apply_affine
    from astrostack.registration.phase import phase_correlate_surface

    img, catalog, true = scene
    boot = WCSBootstrapper(
        seed=CENTER_RADec,
        catalog=StarCatalog(stars=catalog, catalog_id="synthetic"),
        params=QuadHashParams(pixel_scale_arcsec=SCALE_ARCSEC),
    )
    # 12 brightest in-frame stars, rotated 60 deg + shifted (6, -4) px.
    bright = np.argsort(catalog[:, 2])[:200]
    inside = []
    for i in bright:
        x, y = true.all_world2pix(catalog[i, 0], catalog[i, 1], 0)
        if 30 < x < SHAPE[1] - 30 and 30 < y < SHAPE[0] - 30:
            inside.append((float(x), float(y)))
        if len(inside) == 12:
            break
    assert len(inside) == 12
    yv, xv = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    img3 = np.full(SHAPE, 800.0)
    for (x, y) in inside:
        img3 += 25000.0 * np.exp(
            -0.5 * ((xv - x) ** 2 + (yv - y) ** 2) / 1.2**2
        ) / (2.0 * math.pi * 1.2**2)
    img3 = (img3 + np.random.default_rng(3).normal(0.0, 8.0, SHAPE)).astype(
        np.float32
    )
    rot = cv2.getRotationMatrix2D((200.0, 200.0), 60.0, 1.0)
    rot[0, 2] += 6.0
    rot[1, 2] += -4.0
    mov = cv2.warpAffine(img3, rot, (SHAPE[1], SHAPE[0])).astype(np.float32)

    # First confirm the star rung solves 60 deg rotation cleanly (Alt-Az unlock).
    star_result = register_images(img, mov, method="auto")
    assert getattr(star_result.method, "value", str(star_result.method)) == "star"

    # Now exercise the plausibility_failed -> WCS rung fallback end-to-end.
    def _veto_star(*_a, **_kw):
        raise _ImplausibleStarTransform("Plausibility guard veto for WCS rung test.", 60.0)

    monkeypatch.setattr(reg_pipeline, "_register_stars", _veto_star)
    result = register_images(img, mov, method="auto", wcs_bootstrapper=boot)
    assert getattr(result.method, "value", str(result.method)) == "wcs"
    assert result.metadata.get("wcs") is True
    assert result.metadata.get("wcs_reason") == "plausibility_failed"
    assert result.metadata.get("quads_matched", 0) >= 3
    assert result.metadata.get("relative_wcs") is not None
    # End-to-end pin: the warp lands mov back on ref (residual ~ 0).
    warped = _apply_affine(mov, np.asarray(result.transform_matrix))
    surf = phase_correlate_surface(img, np.asarray(warped, dtype=np.float32))
    py, px = np.unravel_index(np.argmax(surf), surf.shape)
    residual_x = px if px < 200 else px - SHAPE[1]
    residual_y = py if py < 200 else py - SHAPE[0]
    assert abs(residual_x) <= 1 and abs(residual_y) <= 1, (
        f"warp-back residual ({residual_x}, {residual_y}) px"
    )


# ---------------------------------------------------------------------------
# Relative WCS composition (task item 2: per-frame WCS via existing affines)
# ---------------------------------------------------------------------------


def test_relative_wcs_composes_affine(scene) -> None:
    _img, _catalog, _true = scene
    from astrostack.registration.wcs_bootstrap import affine_from_wcs_pair

    img, _catalog2, true = _make_field(seed=5)
    mov = np.roll(img, shift=(5, -7), axis=(0, 1))
    params = QuadHashParams(pixel_scale_arcsec=SCALE_ARCSEC)
    sol_ref = solve_plate_quadhash(img, _catalog2, seed=CENTER_RADec, params=params)
    sol_mov = solve_plate_quadhash(mov, _catalog2, seed=CENTER_RADec, params=params)
    affine = affine_from_wcs_pair(sol_ref.wcs, sol_mov.wcs, SHAPE)
    rel = relative_wcs(sol_ref.wcs, affine)
    assert list(rel.wcs.ctype) == ["RA---TAN", "DEC--TAN"]
    # Through-composition: a mov pixel maps to the same world coordinate as
    # ref_wcs(affine(p)) — to first order over the frame.
    rng = np.random.default_rng(2)
    probe = rng.uniform(30.0, 370.0, size=(12, 2))
    world_direct = np.column_stack(
        sol_mov.wcs.all_pix2world(probe[:, 0], probe[:, 1], 0)
    )
    ref_pix = np.column_stack(
        [
            affine[0, 0] * probe[:, 0] + affine[0, 1] * probe[:, 1] + affine[0, 2],
            affine[1, 0] * probe[:, 0] + affine[1, 1] * probe[:, 1] + affine[1, 2],
        ]
    )
    world_via_ref = np.column_stack(
        sol_ref.wcs.all_pix2world(ref_pix[:, 0], ref_pix[:, 1], 0)
    )
    sep = np.hypot(
        (world_direct[:, 0] - world_via_ref[:, 0])
        * np.cos(np.radians(world_direct[:, 1])),
        world_direct[:, 1] - world_via_ref[:, 1],
    ) * 3600.0
    assert float(np.max(sep)) < 0.5, f"relative WCS composition off by {sep}"


def test_relative_wcs_requires_solved_reference(scene) -> None:
    _img, catalog, _true = scene
    boot = WCSBootstrapper(
        seed=CENTER_RADec,
        catalog=StarCatalog(stars=catalog, catalog_id="synthetic"),
        params=QuadHashParams(pixel_scale_arcsec=SCALE_ARCSEC),
    )
    assert boot.relative_wcs_for_frame(np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])) is None


# ---------------------------------------------------------------------------
# Telemetry event contract (task item 3)
# ---------------------------------------------------------------------------


def test_telemetry_event_contract() -> None:
    solved = telemetry_event(
        status="solved",
        stats={"quads_matched": 29, "rms_arcsec": 0.2, "catalog_id": "x"},
    )
    assert solved["event"] == "wcs_bootstrap"
    assert solved["status"] == "solved"
    assert solved["quads_matched"] == 29
    failed = telemetry_event(status="failed", reason="wcs_few_quads")
    assert failed == {
        "event": "wcs_bootstrap",
        "status": "failed",
        "reason": "wcs_few_quads",
    }


# ---------------------------------------------------------------------------
# Dispatch back-compat (card 34 §5: solve_plate(method=...))
# ---------------------------------------------------------------------------


def test_solve_plate_dispatch_triangle_and_quadhash(scene) -> None:
    img, catalog, _true = scene
    legacy = solve_plate(img, catalog[:, :2], max_stars=40)
    assert legacy.method == "triangle-ransac"
    with pytest.raises(ValueError, match="Unknown plate-solving method"):
        solve_plate(img, catalog[:, :2], method="nonsense")
