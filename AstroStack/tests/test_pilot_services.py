"""AP-4 M3b (card 57): file-level post-stack services and the pilot door.

The services must be pixel-identical to the RAM path's application of the
same libraries (they ARE the same libraries — the parity here pins the
layout conversion and the shared guards), the doors must compose
plan → gated engine → services, and anything unmoved must be refused loudly
(the refusal pins live in tests/test_adv_stack_method_loud.py).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from astropy.io import fits

from astrostack.errors import StackError
from astrostack.integration import services as svc
from astrostack.integration.services import ServiceOptions, apply_services


# ── fixtures ────────────────────────────────────────────────────────────────


def _star_frame(rng, size=128):
    yy, xx = np.mgrid[0:size, 0:size]
    sky = 1200.0 + 40.0 * (yy / size) + 25.0 * (xx / size)
    arr = (sky + rng.normal(0, 30, (size, size))).clip(0, 65535)
    for cy, cx in ((30, 30), (85, 95), (60, 25)):
        arr = (arr + 3000 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0)))
    return arr.clip(0, 65535).astype(np.uint16)


def _session(tmp_path, n=4, size=128):
    rng = np.random.default_rng(7)
    session = tmp_path / "in"
    session.mkdir()
    frames = []
    for i in range(n):
        p = session / f"f{i}.fit"
        hdu = fits.PrimaryHDU(data=_star_frame(rng, size))
        hdu.header["BAYERPAT"] = "GRBG"  # the pilot route stacks Bayer mosaics
        hdu.writeto(p, overwrite=True)
        frames.append(p)
    return session, frames


def _write_master(tmp_path, data, name="master.fits"):
    p = tmp_path / name
    fits.PrimaryHDU(data=np.asarray(data, dtype=np.float32)).writeto(
        p, overwrite=True
    )
    return p


def _rgb(seed=3, size=48):
    rng = np.random.default_rng(seed)
    return (1000 + 200 * rng.random((size, size, 3))).astype(np.float32)


def _sky_master(seed=3, size=256):
    """A sky-like RGB cube: smooth background + noise + a few stars.

    ``process_background_and_noise`` refuses a field with too few valid
    (background-dominated) regions, so the auto-finish smoke needs a
    realistic field, not uniform noise.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    sky = 800.0 + 60.0 * (yy / size) + 40.0 * (xx / size)
    planes = []
    for c in range(3):
        plane = sky + rng.normal(0, 15, (size, size))
        for cy, cx in ((60, 60), (180, 120), (120, 200)):
            plane += 3000 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 18.0))
        planes.append(plane)
    return np.stack(planes).astype(np.float32)


# ── service parity: the file path must equal the direct library call ────────


def test_palette_service_matches_the_direct_call(tmp_path):
    hwc = _rgb()
    master = _write_master(tmp_path, np.moveaxis(hwc, -1, 0))
    res = apply_services(master, ServiceOptions(palette="HOO"))
    assert res.palette == "HOO"
    got = np.moveaxis(
        np.asarray(fits.getdata(master), dtype=np.float32), 0, -1
    )
    from astrostack.narrowband import map_planes

    np.testing.assert_array_equal(got, map_planes(hwc, "HOO"))
    assert fits.getheader(master)["PALETTE"] == "HOO"


def test_rl_service_matches_the_direct_call(tmp_path):
    from astrostack.integration.pipeline import improved_rl_deconvolution

    hwc = _rgb(seed=5)
    expected, used = improved_rl_deconvolution(hwc, iterations=2, psf_size=5)
    master = _write_master(tmp_path, np.moveaxis(hwc, -1, 0))
    res = apply_services(master, ServiceOptions(rl_iters=2, rl_psf_size=5))
    assert res.rl == {"requested": 2, "iterations_used": int(used), "psf_size": 5}
    got = np.moveaxis(
        np.asarray(fits.getdata(master), dtype=np.float32), 0, -1
    )
    np.testing.assert_array_equal(got, expected)
    hdr = fits.getheader(master)
    assert hdr["RLITER"] == 2 and hdr["RLPSF"] == 5


def test_rl_guard_keeps_the_original_on_nonfinite(monkeypatch):
    import astrostack.integration.pipeline as pipe

    def bad(im, iterations, psf_size):
        return np.full_like(im, np.nan), iterations

    monkeypatch.setattr(pipe, "improved_rl_deconvolution", bad)
    arr = _rgb(seed=9)
    out, info, warning = svc.apply_rl(arr, 3, 5)
    assert info is None and warning and "non-finite" in warning
    np.testing.assert_array_equal(out, arr)


def test_color_guard_reject_path_never_invents_signal(monkeypatch):
    class FakeCal:
        rgb = np.ones((8, 8, 3), dtype=np.float32)
        white_balance_gains = (0.1, 1.0, 9.0)  # out of range -> reject
        background_per_channel = (1.0, 1.0, 1.0)
        n_stars_used = 3

    import astrostack.color_calib as cc

    monkeypatch.setattr(cc, "color_calibrate", lambda im: FakeCal())
    arr = _rgb(seed=11, size=8)
    out, info = svc.guarded_color_calibrate(arr)
    assert info["applied"] is False and "neutralised" in info["fallback"]
    from astrostack.color_calib import neutralize_background

    want, _ = neutralize_background(arr)
    np.testing.assert_array_equal(out, want)


def test_deblend_writes_sources_and_keeps_the_master(tmp_path):
    rng = np.random.default_rng(2)
    size = 64
    yy, xx = np.mgrid[0:size, 0:size]
    lum = (1200 + rng.normal(0, 20, (size, size))).astype(np.float32)
    for cy, cx in ((20, 20), (44, 44)):
        lum += 5000 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0))
    master = _write_master(tmp_path, lum)
    before = np.asarray(fits.getdata(master), dtype=np.float32).copy()
    res = apply_services(master, ServiceOptions(deblend=True))
    assert res.deblend is not None and res.deblend["sources"] >= 1
    sources = tmp_path / "master_sources.fits"
    assert sources.is_file()
    assert fits.getheader(sources)["DEBLND"] == 1
    np.testing.assert_array_equal(
        np.asarray(fits.getdata(master), dtype=np.float32), before,
        err_msg="deblend must not edit the master's pixels",
    )
    assert fits.getheader(master)["DEBLND"] == 1, (
        "deblend is metadata-only, but its provenance card must land "
        "(the RAM path stamped DEBLND in _save_result)"
    )


def test_auto_finish_smoke_master_untouched(tmp_path):
    master = _write_master(tmp_path, _sky_master(), name="stack.fits")
    before = hashlib.sha256(master.read_bytes()).hexdigest()
    out = svc.run_auto_finish(master, (3, 256, 256))
    assert out.name == "stack_finish.fits" and out.is_file()
    hdr = fits.getheader(out)
    assert hdr["AUTOFIN"] and "FINCHAIN" in hdr
    assert hashlib.sha256(master.read_bytes()).hexdigest() == before, (
        "auto-finish must never modify the main linear FITS"
    )


# ── the chain, atomic write-back, and the honesty invariants ───────────────


def test_chain_writeback_is_atomic_and_stamped(tmp_path):
    hwc = _rgb(seed=13)
    master = _write_master(tmp_path, np.moveaxis(hwc, -1, 0))
    res = apply_services(
        master, ServiceOptions(palette="HOO", export_format="jpg")
    )
    hdr = fits.getheader(master)
    assert hdr["SERVICES"] == "palette" and hdr["PALETTE"] == "HOO"
    assert res.export_paths == (master.with_suffix(".jpg"),)
    assert not list(tmp_path.glob("*.services-tmp")), "tmp file leaked"


def test_service_requests_on_mono_master_warn_and_skip(tmp_path):
    master = _write_master(tmp_path, np.zeros((32, 32), np.float32))
    res = apply_services(
        master, ServiceOptions(palette="SHO", color_calibrate=True)
    )
    assert res.palette is None and res.color_cal is None
    assert len(res.warnings) == 2


def test_missing_master_raises_loudly(tmp_path):
    with pytest.raises(StackError, match="master not found"):
        apply_services(tmp_path / "nope.fits", ServiceOptions(palette="HOO"))


# ── the doors ───────────────────────────────────────────────────────────────


def test_pilot_run_services_record_and_shrink_not_applied(tmp_path):
    from astrostack.pilot.run import run as pilot_run

    session, frames = _session(tmp_path)
    out = tmp_path / "master.fits"
    res = pilot_run(
        frames, out,
        recommendation=_rec(),
        services=ServiceOptions(export_format="jpg"),
        overwrite=True,
        on_self_check="record",  # AP-8 pin: contract = service bookkeeping
    )
    assert res.services is not None
    assert res.services.export_paths == (out.with_suffix(".jpg"),)
    # export alone covers no decision label; colour/finish stay honest
    assert "colour" in res.not_applied and "finish" in res.not_applied
    audit = json.loads(res.audit.read_text(encoding="utf-8"))
    assert audit["services"]["export_paths"] == [str(out.with_suffix(".jpg"))]

    # a finish run removes `finish` from the not-applied set
    res2 = pilot_run(
        frames, tmp_path / "m2.fits",
        recommendation=_rec(),
        services=ServiceOptions(auto_finish=True),
        overwrite=True,
        on_self_check="record",  # AP-8 pin: contract = service bookkeeping
    )
    assert res2.services.finish_path is not None
    assert "finish" not in res2.not_applied


def test_pilot_run_rejects_a_wrong_services_type(tmp_path):
    from astrostack.pilot.run import run as pilot_run

    session, frames = _session(tmp_path, n=2)
    with pytest.raises(StackError, match="ServiceOptions"):
        pilot_run(frames, tmp_path / "m.fits", recommendation=_rec(),
                  services={"palette": "HOO"}, overwrite=True)


def _rec():
    from astrostack.ai.agent import recommend_config

    return recommend_config({"n_lights": 4, "mean_star_count": 30,
                             "median_snr": 5.0, "mean_quality": 50.0,
                             "quality_scores": [50.0] * 4, "shape": [64, 64],
                             "files": []})


def test_cmd_stack_pilot_door_end_to_end(tmp_path, monkeypatch):
    from astrostack.cli_advanced import main

    # AP-8 pin: this test's contract is the DOOR (routing + bookkeeping),
    # not image quality -- the micro-fixture's finish chain legitimately
    # degrades stars (BE on a 128x128 field), so the self-check evidence
    # is stubbed healthy here.
    import astrostack.qc.self_check as sc

    monkeypatch.setattr(
        sc, "measure_master_evidence",
        lambda *a, **k: sc.SelfCheckEvidence(
            nan_fraction=0.0, peak_sky_ratio=10.0, sky_level=100.0,
            n_stars=10, sat_fraction=0.0, fwhm_px=3.0,
            session_fwhm_px=None, delta_e_sky=0.1))

    session, frames = _session(tmp_path)
    out = tmp_path / "out.fits"
    rc = main([
        "stack", str(session), "-o", str(out),
        "--stack-method", "winsorized",   # the flipped contract: routed now
        "--export", "jpg", "--quiet",
    ])
    assert rc == 0
    assert out.is_file()
    with fits.open(out) as hdus:
        from astrostack.fits_stack import COMBINE_HEADER_CODES

        assert int(hdus[0].header.get("NFRAMES", 0)) == 4
        assert hdus[0].header.get("STACKMTH") == COMBINE_HEADER_CODES["winsorized-sigma"]
    audit = json.loads((tmp_path / "out.plan.json").read_text(encoding="utf-8"))
    assert audit["services"] is not None
    assert audit["services"]["export_paths"] == [str(out.with_suffix(".jpg"))]
    # auto-finish is ON by default on this door: either it ran or it said why not
    assert audit["services"]["finish_path"] or audit["services"]["warnings"]
    # winsorized reached the engine kwargs — the plan must say applied
    assert audit["engine_kwargs"]["combine"] == "winsorized-sigma"
    assert audit["plan"]["combine"]["applied"] is True


def test_agent_summary_honest_about_services(tmp_path):
    """Environment-independent honesty invariant (card 57 §5.5): `finish` is
    not-applied iff the finish chain did not write its file."""
    from astrostack.ai.agent import AstroStackAgent

    session, frames = _session(tmp_path)
    summary = AstroStackAgent().auto_process(
        session, tmp_path / "out",
        on_self_check="record")  # AP-8 pin: contract = honesty invariant
    assert summary["status"] == "ok", summary.get("error")
    s = summary.get("services")
    assert s is not None, "the agent door must run the service chain"
    finish_ran = bool(s.get("finish_path"))
    assert ("finish" in summary["not_applied"]) != finish_ran
    assert ("colour" in summary["not_applied"]) != bool(
        s.get("palette") or s.get("color_cal") is not None
    )


# ---------------------------------------------------------------- card 80
# The model-identity gate must run BEFORE onnxruntime session init
# (measured 75.7 s per finish run, spent on a session the "auto" policy
# then rejected).

def _fake_model_with_sidecar(tmp_path, source):
    model = tmp_path / "n2v.onnx"
    model.write_bytes(b"fake-onnx")
    side = tmp_path / "n2v.json"
    side.write_text(json.dumps({"source": source}), encoding="utf-8")
    return model


def test_mismatched_model_is_skipped_before_session_init(tmp_path, monkeypatch):
    import astrostack.ai.onnx_denoise as od

    master = _write_master(tmp_path, _sky_master(), name="stack.fits")
    model = _fake_model_with_sidecar(tmp_path, "some_other_stack.fits")
    monkeypatch.setenv("ASTROSTACK_DENOISE_MODEL", str(model))
    calls = []

    def counting_create(*a, **k):
        calls.append(1)
        raise AssertionError("session init must not run for a mismatched model")

    monkeypatch.setattr(od, "try_create_denoiser", counting_create)
    out = svc.run_auto_finish(master, (3, 256, 256))
    assert out.is_file()
    hdr = fits.getheader(out)
    assert calls == [], "the identity gate must skip session init"
    assert "NLmeans" in str(hdr.get("FINCHAIN", "")), hdr.get("FINCHAIN")


def test_matching_model_still_attempts_session_init(tmp_path, monkeypatch):
    import astrostack.ai.onnx_denoise as od

    master = _write_master(tmp_path, _sky_master(), name="stack.fits")
    model = _fake_model_with_sidecar(
        tmp_path, str((tmp_path / "stack.fits").resolve()))
    monkeypatch.setenv("ASTROSTACK_DENOISE_MODEL", str(model))
    calls = []

    def failing_create(*a, **k):
        calls.append(1)
        raise RuntimeError("synthetic load failure (card 80 test)")

    monkeypatch.setattr(od, "try_create_denoiser", failing_create)
    out = svc.run_auto_finish(master, (3, 256, 256))
    assert out.is_file()
    assert calls, "a model trained on THIS stack must be attempted"


def test_explicit_onnx_forces_the_model_despite_the_identity_gate(
        tmp_path, monkeypatch):
    import astrostack.ai.onnx_denoise as od

    master = _write_master(tmp_path, _sky_master(), name="stack.fits")
    model = _fake_model_with_sidecar(tmp_path, "some_other_stack.fits")
    monkeypatch.setenv("ASTROSTACK_DENOISE_MODEL", str(model))
    calls = []

    def failing_create(*a, **k):
        calls.append(1)
        raise RuntimeError("synthetic load failure (card 80 test)")

    monkeypatch.setattr(od, "try_create_denoiser", failing_create)
    try:
        svc.run_auto_finish(master, (3, 256, 256), finish_denoiser="onnx")
    except RuntimeError:
        pass  # explicit "onnx" fails loud - that is the documented contract
    assert calls, "'onnx' must force the model regardless of the sidecar"


# ---------------------------------------------------------------- card 81
# The double-denoise gate: a master already denoised by the local_bayes
# service (SERVICES stamp) must NOT be denoised again by the finish chain
# in "auto" mode (measured: the second NLM pass buys -1% fwhm / -1% stars
# for ~30 s of wall).

def _stamped_master(tmp_path, stamp=True):
    master = _write_master(tmp_path, _sky_master(), name="stack_lb.fits")
    if stamp:
        from astropy.io import fits as _f
        with _f.open(master, mode="update") as hd:
            hd[0].header["SERVICES"] = "local_bayes"
    return master


def test_local_bayes_stamp_skips_the_finish_denoise(tmp_path, monkeypatch):
    import astrostack.postprocess as _pp

    master = _stamped_master(tmp_path, stamp=True)
    calls = []
    monkeypatch.setattr(
        _pp, "nlmeans_denoise",
        lambda image, **k: calls.append(1) or np.asarray(image, np.float32))
    out = svc.run_auto_finish(master, (3, 256, 256))
    assert out.is_file()
    hdr = fits.getheader(out)
    assert calls == [], "the chain must not denoise an already-denoised master"
    assert "DENOISE-SKIPPED(local_bayes)" in str(hdr.get("FINCHAIN", "")), (
        hdr.get("FINCHAIN"))


def test_unstamped_master_still_denoises(tmp_path, monkeypatch):
    import astrostack.postprocess as _pp

    master = _stamped_master(tmp_path, stamp=False)
    calls = []
    monkeypatch.setattr(
        _pp, "nlmeans_denoise",
        lambda image, **k: calls.append(1) or np.asarray(image, np.float32))
    out = svc.run_auto_finish(master, (3, 256, 256))
    assert out.is_file()
    assert calls, "without the local_bayes stamp the denoise step must run"
    assert "+NLmeans" in str(fits.getheader(out).get("FINCHAIN", ""))


def test_explicit_denoiser_bypasses_the_skip_gate(tmp_path, monkeypatch):
    import astrostack.ai.onnx_denoise as od

    master = _stamped_master(tmp_path, stamp=True)
    model = _fake_model_with_sidecar(tmp_path, "some_other_stack.fits")
    monkeypatch.setenv("ASTROSTACK_DENOISE_MODEL", str(model))
    calls = []

    def counting_create(*a, **k):
        calls.append(1)
        raise RuntimeError("synthetic load failure (card 81 test)")

    monkeypatch.setattr(od, "try_create_denoiser", counting_create)
    try:
        svc.run_auto_finish(master, (3, 256, 256), finish_denoiser="onnx")
    except RuntimeError:
        pass  # explicit "onnx" fails loud - documented contract
    assert calls, "explicit 'onnx' must bypass the local_bayes skip gate"


def test_apply_services_exports_finished_preview_not_raw_ampglow(tmp_path):
    """When auto_finish produces stacked_finish.fits, master.with_suffix('.jpg')
    must be exported from the finished image rather than raw linear amp-glow."""
    from PIL import Image

    hwc = _sky_master(size=128)
    # Paint massive un-finished purple border ramp onto raw linear master
    hwc[:16, :, 0] += 80.0
    hwc[:16, :, 2] += 80.0
    master = _write_master(tmp_path, hwc)
    res = apply_services(
        master, ServiceOptions(auto_finish=True, export_format="jpg"),
    )
    assert res.finish_path is not None and res.finish_path.is_file()
    assert res.export_paths == (master.with_suffix(".jpg"),)
    jpg_arr = np.asarray(Image.open(res.export_paths[0]), dtype=np.float32)
    # Finished background extraction removes the purple border ramp cleanly
    assert abs(float(jpg_arr[:, :, 0].mean()) - float(jpg_arr[:, :, 1].mean())) < 30.0


def test_apply_services_starless_export_off_and_formats(tmp_path, monkeypatch):
    """AP-14: export_starless=False writes no companion and leaves main image invariant;
    export_starless=True writes _starless in 16-bit PNG/TIFF and 32-bit FITS with WCS."""
    import cv2
    from types import SimpleNamespace
    import astrostack.ai.nafnet_starless as ns_mod

    hwc = _sky_master(size=64)
    # Write master with WCS header cards to verify header preservation in _starless.fits
    hdr = fits.Header()
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRVAL1"] = 83.8221
    hdr["CRVAL2"] = -5.3911
    master = tmp_path / "m42_master.fits"
    fits.PrimaryHDU(hwc.astype(np.float32), header=hdr).writeto(
        master, overwrite=True
    )

    h, w, _ = hwc.shape
    recomposed = np.linspace(0.05, 0.90, h * w * 3, dtype=np.float32).reshape(h, w, 3)
    starless_01 = np.linspace(0.02, 0.65, h * w * 3, dtype=np.float32).reshape(h, w, 3)
    starless_lin = np.linspace(10.0, 420.0, h * w * 3, dtype=np.float32).reshape(h, w, 3)
    starless_lin[0, 0, 0] = np.nan  # verify FITS export sanitizes non-finite pixels

    calls = []

    class FakeSeparator:
        def __init__(self, use_gpu: bool = True, use_tf32: int = 0):
            calls.append(("init", use_gpu, use_tf32))

        def separate_dual_range(self, lin_rgb, **kwargs):
            calls.append(("run", kwargs))
            return SimpleNamespace(
                starless_lin=starless_lin.copy(),
                stars_lin=np.zeros_like(starless_lin),
                starless_01=starless_01.copy(),
                recomposed_01=recomposed.copy(),
                deep_result=None,
                repass_count=0,
                used=True,
                device="cpu",
                timings_s={"total_s": 0.01},
                repaired_stars=0,
            )

    monkeypatch.setattr(ns_mod, "NAFNetStarlessSeparator", FakeSeparator)

    # 1) Default / nafnet_starless=False keeps NAFNet inactive even if export_starless=True
    res_no_naf = apply_services(
        master,
        ServiceOptions(auto_finish=False, nafnet_starless=False, export_starless=True, export_format="png"),
    )
    assert calls == []
    assert res_no_naf.starless_export_paths == ()
    assert not master.with_name(f"{master.stem}_starless.png").exists()

    # 2) NAFNet ON + export_starless=False -> only main PNG, no companion
    res_off = apply_services(
        master,
        ServiceOptions(auto_finish=False, nafnet_starless=True, export_starless=False, export_format="png"),
    )
    assert len(calls) == 2
    assert res_off.starless_export_paths == ()
    assert res_off.export_paths == (master.with_suffix(".png"),)
    assert not master.with_name(f"{master.stem}_starless.png").exists()
    main_off_arr = cv2.imread(str(res_off.export_paths[0]), cv2.IMREAD_UNCHANGED)
    assert main_off_arr is not None

    # 3) NAFNet ON + export_starless=True across PNG (16-bit), TIFF (16-bit), FITS (32-bit + WCS)
    res_png = apply_services(
        master,
        ServiceOptions(auto_finish=False, nafnet_starless=True, export_starless=True, export_format="png"),
    )
    sl_png = master.with_name(f"{master.stem}_starless.png")
    assert res_png.starless_export_paths == (sl_png,)
    assert sl_png.is_file()
    # Main image must be bit-identical whether export_starless is False or True
    assert np.array_equal(main_off_arr, cv2.imread(str(master.with_suffix(".png")), cv2.IMREAD_UNCHANGED))
    sl_png_arr = cv2.imread(str(sl_png), cv2.IMREAD_UNCHANGED)
    assert sl_png_arr.dtype == np.uint16
    assert sl_png_arr.shape == (h, w, 3)

    res_tiff = apply_services(
        master,
        ServiceOptions(auto_finish=False, nafnet_starless=True, export_starless=True, export_format="tiff"),
    )
    sl_tiff = master.with_name(f"{master.stem}_starless.tiff")
    assert res_tiff.starless_export_paths == (sl_tiff,)
    assert sl_tiff.is_file()
    sl_tiff_arr = cv2.imread(str(sl_tiff), cv2.IMREAD_UNCHANGED)
    assert sl_tiff_arr.dtype == np.uint16
    assert sl_tiff_arr.shape == (h, w, 3)

    res_fits = apply_services(
        master,
        ServiceOptions(auto_finish=False, nafnet_starless=True, export_starless=True, export_format="fits"),
    )
    sl_fits = master.with_name(f"{master.stem}_starless.fits")
    assert res_fits.starless_export_paths == (sl_fits,)
    assert sl_fits.is_file()
    with fits.open(sl_fits) as hdul:
        data = hdul[0].data
        assert hdul[0].header.get("BITPIX") == -32
        assert data.dtype.kind == "f" and data.dtype.itemsize == 4
        assert data.shape == (3, h, w)
        assert np.all(np.isfinite(data))
        assert hdul[0].header.get("CTYPE1") == "RA---TAN"
        assert pytest.approx(float(hdul[0].header.get("CRVAL1")), abs=1e-4) == 83.8221

    # 4) export_format="both" writes BOTH _starless.jpg and _starless.png
    res_both = apply_services(
        master,
        ServiceOptions(auto_finish=False, nafnet_starless=True, export_starless=True, export_format="both"),
    )
    sl_jpg = master.with_name(f"{master.stem}_starless.jpg")
    sl_png_both = master.with_name(f"{master.stem}_starless.png")
    assert res_both.starless_export_paths == (sl_jpg, sl_png_both)
    assert sl_jpg.is_file() and sl_png_both.is_file()
    assert master.with_suffix(".jpg").is_file() and master.with_suffix(".png").is_file()
    sl_jpg_arr = cv2.imread(str(sl_jpg), cv2.IMREAD_UNCHANGED)
    assert sl_jpg_arr is not None and sl_jpg_arr.shape == (h, w, 3) and sl_jpg_arr.dtype == np.uint8

