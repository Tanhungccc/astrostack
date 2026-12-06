"""AP-40: Tests for < 5 ms AI Scene/Regime Classifier, Chronos D4, OOD safety, and Rust parity.

Covers Acceptance Gates G1, G2, G3, and G5 (Research Card 167):
  - G1: 4K CPU latency <= 3.5 ms median / <= 5.0 ms P95 with Rust enabled and 0 extra disk reads.
  - G2: Scene class routing & user-pin respect + decoupled Wavelet HDR on COMPACT_GALAXY_STARFIELD.
  - G3: 100% OOD/uncertain fallback to UNCERTAIN with bit-identical pixel output vs default.
  - G5: Exact Rust vs Python fallback parity (max |Delta| <= 1e-6) + FITS AP40* & plan.json provenance.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from astropy.io import fits
import cv2
import numpy as np
import pytest

from astrostack.pilot.scene_classifier import (
    CLASSES,
    UNCERTAIN_CLASS,
    _routing_for_class,
    classify_scene,
)


def _synth_scene(
    h: int = 384,
    w: int = 512,
    *,
    seed: int = 42,
    with_core: bool = False,
    with_nan_border: bool = False,
    blue_nebula: bool = False,
    channels_first: bool = False,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky = 1200.0 + 15.0 * (yy / h - 0.5) - 10.0 * (xx / w - 0.5)
    img = np.stack(
        [
            sky + rng.normal(0.0, 5.0, (h, w)),
            sky + rng.normal(0.0, 4.5, (h, w)),
            sky + rng.normal(0.0, 5.2, (h, w)),
        ],
        axis=-1,
    ).astype(np.float32)
    # Field stars
    step_y = max(32, h // 10)
    step_x = max(36, w // 12)
    for sy in range(step_y, h - step_y // 2, step_y):
        for sx in range(step_x, w - step_x // 2, step_x):
            amp = 2500.0 + float(rng.uniform(0.0, 6000.0))
            psf = np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 2.0**2))
            img[..., 0] += amp * 0.95 * psf
            img[..., 1] += amp * psf
            img[..., 2] += amp * 1.05 * psf
    if blue_nebula:
        neb = np.exp(-(((yy - h * 0.5) / (h * 0.18)) ** 2 + ((xx - w * 0.5) / (w * 0.18)) ** 2))
        img[..., 0] += 120.0 * neb
        img[..., 1] += 220.0 * neb
        img[..., 2] += 480.0 * neb
    if with_core:
        core = np.exp(-(((yy - h * 0.5) / (h * 0.08)) ** 2 + ((xx - w * 0.5) / (w * 0.08)) ** 2))
        img[..., 0] += 48000.0 * core
        img[..., 1] += 52000.0 * core
        img[..., 2] += 49000.0 * core
    if with_nan_border:
        img[:4, :6, :] = np.nan
    return np.moveaxis(img, -1, 0) if channels_first else img


def test_g5_rust_python_parity_and_layout_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    import astrostack_core_rs as rs_mod

    if getattr(rs_mod, "finish", None) is None or not hasattr(
        rs_mod.finish, "ap40_extract_and_infer_rs"
    ):
        pytest.skip("ap40_extract_and_infer_rs not built in astrostack_core_rs.finish")

    cases = [
        (_synth_scene(384, 512, seed=1, blue_nebula=True), "IRCUT"),
        (_synth_scene(384, 512, seed=2, with_core=True, with_nan_border=True), "LP"),
        (_synth_scene(384, 512, seed=3, channels_first=True), "LP"),
        (np.full((128, 160, 3), 100.0, dtype=np.float32), "IRCUT"),
    ]
    for arr, flt in cases:
        monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
        r_rs = classify_scene(arr, filt=flt)
        assert r_rs.backend == "rust"

        monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "1")
        r_py = classify_scene(arr, filt=flt)
        assert r_py.backend == "python"

        max_feat_diff = float(np.max(np.abs(np.array(r_rs.features) - np.array(r_py.features))))
        max_prob_diff = max(abs(r_rs.probs[k] - r_py.probs[k]) for k in CLASSES)
        assert max_feat_diff <= 1e-6, f"Feature mismatch Rust vs Python: {max_feat_diff}"
        assert max_prob_diff <= 1e-6, f"Prob mismatch Rust vs Python: {max_prob_diff}"
        assert abs(r_rs.d_ood - r_py.d_ood) <= 1e-6
        assert r_rs.integrity_ok == r_py.integrity_ok
        assert r_rs.scene_class == r_py.scene_class


def test_g1_4k_cpu_latency_and_chronos_d4_zero_disk_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    import astrostack.fits_io as fits_io
    import astrostack_core_rs as rs_mod

    if getattr(rs_mod, "finish", None) is None or not hasattr(
        rs_mod.finish, "ap40_extract_and_infer_rs"
    ):
        pytest.skip("ap40_extract_and_infer_rs not built")

    monkeypatch.setenv("ASTROSTACK_DISABLE_RUST", "0")
    arr4k = _synth_scene(2160, 3840, seed=11, with_core=True, channels_first=True)
    for _ in range(3):
        _ = classify_scene(arr4k, filt="LP")

    io_before = fits_io.io_read_stats()
    times_ms = [classify_scene(arr4k, filt="LP").elapsed_ms for _ in range(20)]
    io_after = fits_io.io_read_stats()

    assert io_after["calls"] == io_before["calls"]
    assert io_after["bytes"] == io_before["bytes"]
    med_ms = float(np.median(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))
    assert med_ms <= 3.5, f"4K CPU median latency {med_ms:.3f} ms > 3.5 ms"
    assert p95_ms <= 5.0, f"4K CPU P95 latency {p95_ms:.3f} ms > 5.0 ms"


def test_g3_ood_and_uncertain_cases_fall_back_conservatively() -> None:
    # 1. Mono 2-D
    res_2d = classify_scene(np.random.default_rng(1).normal(1000, 10, (256, 256)).astype(np.float32), filt="LP")
    assert res_2d.scene_class == UNCERTAIN_CLASS
    assert not res_2d.integrity_ok
    assert res_2d.enable_nafnet_starless is False

    # 2. All-zero flat
    res_zero = classify_scene(np.zeros((256, 256, 3), dtype=np.float32), filt="IRCUT")
    assert res_zero.scene_class == UNCERTAIN_CLASS
    assert not res_zero.integrity_ok

    # 3. >50% NaN
    nan_arr = _synth_scene(256, 256, seed=5)
    nan_arr[:200, :, :] = np.nan
    res_nan = classify_scene(nan_arr, filt="LP")
    assert res_nan.scene_class == UNCERTAIN_CLASS
    assert not res_nan.integrity_ok

    # 4. Explicit band="unknown" and band="mixed" on otherwise valid field
    valid_arr = _synth_scene(384, 512, seed=6, with_core=True)
    res_unk = classify_scene(valid_arr, band="unknown")
    assert res_unk.scene_class == UNCERTAIN_CLASS
    assert "band=unknown" in res_unk.uncertain_reasons
    assert res_unk.decided_by == "ap40:uncertain-fallback"

    res_mix = classify_scene(valid_arr, regime={"band": "mixed", "filters": ["LP", "IRCUT"]})
    assert res_mix.scene_class == UNCERTAIN_CLASS
    assert "band=mixed" in res_mix.uncertain_reasons


def test_g3_uncertain_pixel_output_is_bit_identical_to_default(tmp_path: Path) -> None:
    from astrostack.integration.services import ServiceOptions, apply_services

    arr_ood = np.full((128, 160, 3), 500.0, dtype=np.float32)
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 2.0, (128, 160)).astype(np.float32)
    # Mono-identical noise -> fails ch_diff integrity check -> UNCERTAIN
    for c in range(3):
        arr_ood[..., c] += noise

    p_default = tmp_path / "m_default.fits"
    p_ap40 = tmp_path / "m_ap40.fits"
    chw = np.moveaxis(arr_ood, -1, 0)
    fits.PrimaryHDU(data=chw).writeto(p_default, overwrite=True)
    fits.PrimaryHDU(data=chw).writeto(p_ap40, overwrite=True)

    res_def = apply_services(
        p_default,
        ServiceOptions(auto_finish=False, scene_regime_auto=False, export_format="png"),
    )
    res_ap40 = apply_services(
        p_ap40,
        ServiceOptions(auto_finish=False, scene_regime_auto=True, export_format="png"),
    )
    assert res_ap40.scene_classification is not None
    assert res_ap40.scene_classification["scene_class"] == UNCERTAIN_CLASS
    assert res_ap40.nafnet_applied is False

    img_def = cv2.imread(str(res_def.export_paths[0]), cv2.IMREAD_UNCHANGED)
    img_ap40 = cv2.imread(str(res_ap40.export_paths[0]), cv2.IMREAD_UNCHANGED)
    assert img_def is not None and img_ap40 is not None
    assert np.array_equal(img_def, img_ap40), "UNCERTAIN export pixels must be bit-identical"


def test_g2_routing_table_pin_respect_and_decoupled_hdr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify exact policy mapping contract
    assert _routing_for_class("HDR_CORE") == (True, "auto", 2.5)
    assert _routing_for_class("REFLECTION_CLUSTER") == (True, "off", 1.5)
    assert _routing_for_class("FAINT_EMISSION_LP") == (True, "off", 3.5)
    assert _routing_for_class("COMPACT_GALAXY_STARFIELD") == (False, "auto", 0.0)
    assert _routing_for_class("UNCERTAIN") == (False, "auto", 2.5)

    import astrostack.ai.nafnet_starless as ns_mod
    import astrostack.hdr_wavelet as hdr_mod
    import astrostack.pilot.scene_classifier as sc_mod
    from astrostack.integration.services import ServiceOptions, apply_services

    arr = _synth_scene(192, 256, seed=9, with_core=True)
    master = tmp_path / "m_galaxy.fits"
    hdu = fits.PrimaryHDU(data=np.moveaxis(arr, -1, 0))
    hdu.header["FILTER"] = "IRCUT"
    hdu.writeto(master, overwrite=True)

    # Stub classify_scene -> COMPACT_GALAXY_STARFIELD (e.g. M31 bright galaxy core)
    def _fake_galaxy(*_a, **_kw):
        return sc_mod.SceneClassification(
            scene_class="COMPACT_GALAXY_STARFIELD",
            raw_class="COMPACT_GALAXY_STARFIELD",
            probs={c: (0.85 if c == "COMPACT_GALAXY_STARFIELD" else 0.05) for c in CLASSES},
            confidence=0.85,
            d_ood=0.5,
            integrity_ok=True,
            uncertain_reasons=(),
            backend="rust",
            elapsed_ms=1.2,
            features=tuple([0.0] * 26),
            enable_nafnet_starless=False,
            wavelet_hdr_mode="auto",
            deep_stretch_delta_d_max=0.0,
            decided_by="ap40:COMPACT_GALAXY_STARFIELD@conf=0.85",
            model_version="ap40_mlp16_v1",
        )

    naf_calls = []
    hdr_calls = []

    class _TrapSep:
        def __init__(self, *a, **kw):
            naf_calls.append(kw)

        def separate_dual_range(self, arr_in, **kw):
            naf_calls.append(("sep", kw))
            z = np.clip(arr_in / max(float(np.max(arr_in)), 1.0), 0.0, 1.0).astype(np.float32)
            return SimpleNamespace(starless_lin=arr_in, starless_01=z, recomposed_01=z)

    def _fake_hdr(img, *, auto_only=True, **_kw):
        hdr_calls.append(auto_only)
        return SimpleNamespace(image=np.clip(img * 0.9, 0.0, 1.0).astype(np.float32), engaged=True)

    monkeypatch.setattr(sc_mod, "classify_scene", _fake_galaxy)
    monkeypatch.setattr(ns_mod, "NAFNetStarlessSeparator", _TrapSep)
    monkeypatch.setattr(hdr_mod, "gamut_ceiling_wavelet_hdr", _fake_hdr)

    # 1) Unpinned COMPACT_GALAXY_STARFIELD -> NAFNet stays OFF, Wavelet HDR runs independently!
    res_auto = apply_services(
        master,
        ServiceOptions(auto_finish=False, scene_regime_auto=True, nafnet_starless_pinned=False, export_format="jpg"),
    )
    assert naf_calls == []
    assert hdr_calls == [True]
    assert res_auto.nafnet_applied is False
    assert res_auto.scene_classification["wavelet_hdr_engaged"] is True
    assert res_auto.scene_classification["nafnet_decided_by"] == "ap40:COMPACT_GALAXY_STARFIELD@conf=0.85"

    # 2) User-pinned nafnet_starless=True overrides COMPACT_GALAXY_STARFIELD -> NAFNet runs and provenance="user pin"
    res_pin = apply_services(
        master,
        ServiceOptions(
            auto_finish=False,
            scene_regime_auto=True,
            nafnet_starless=True,
            nafnet_starless_pinned=True,
            export_format="jpg",
        ),
    )
    assert len(naf_calls) >= 2
    assert res_pin.nafnet_applied is True
    assert res_pin.scene_classification["nafnet_decided_by"] == "user pin"


def test_g5_auto_finish_stamps_ap40_header_and_pilot_run_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import astrostack.pilot.run as run_mod
    from astrostack.integration.services import ServiceOptions
    from astrostack.pilot.plan import RECOMMENDATION_KEYS

    rng = np.random.default_rng(77)
    yy, xx = np.mgrid[0:96, 0:96].astype(np.float32)
    frames = []
    for i in range(2):
        p = tmp_path / f"f{i}.fit"
        data = 1200.0 + rng.normal(0.0, 20.0, (96, 96)).astype(np.float32)
        for cy, cx in ((24, 28), (48, 60), (70, 22), (32, 72)):
            data += 2800.0 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 5.0)).astype(np.float32)
        hdu = fits.PrimaryHDU(data=np.clip(data, 0, 65535).astype(np.uint16))
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.header["FILTER"] = "LP"
        hdu.writeto(p, overwrite=True)
        frames.append(p)

    rec = {k: "auto" for k in RECOMMENDATION_KEYS}
    rec.update({
        "stacking": "mean", "registration": "translation",
        "quality_threshold": 0.0, "equalize_cfa": False,
        "drizzle": False, "cfa_split": False,
        "mean_star_count": 20, "median_fwhm": 3.0,
        "warm_fraction": 0.0, "tile_mb": 64, "device": "cpu",
        "mode": "lights", "palette": "auto", "reasons": [],
        "quality_mask": False, "catalog_assisted_registration": False,
    })

    # Force synthetic tiny 64x64 stack to be classified as HDR_CORE in one test so left_out_by/header are exercised
    import astrostack.pilot.scene_classifier as sc_mod

    monkeypatch.setattr(
        sc_mod,
        "classify_scene",
        lambda *_a, **_kw: sc_mod.SceneClassification(
            scene_class="HDR_CORE",
            raw_class="HDR_CORE",
            probs={c: (0.91 if c == "HDR_CORE" else 0.03) for c in CLASSES},
            confidence=0.91,
            d_ood=0.6,
            integrity_ok=True,
            uncertain_reasons=(),
            backend="rust",
            elapsed_ms=1.0,
            features=tuple([0.0] * 26),
            enable_nafnet_starless=True,
            wavelet_hdr_mode="auto",
            deep_stretch_delta_d_max=2.5,
            decided_by="ap40:HDR_CORE@conf=0.91",
            model_version="ap40_mlp16_v1",
        ),
    )

    import astrostack.ai.nafnet_starless as ns_mod

    class _DummySep:
        def __init__(self, *a, **kw):
            pass

        def separate_dual_range(self, arr_in, **kw):
            z = np.clip(arr_in / 65535.0, 0.0, 1.0).astype(np.float32)
            return SimpleNamespace(starless_lin=arr_in, starless_01=z, recomposed_01=z)

    monkeypatch.setattr(ns_mod, "NAFNetStarlessSeparator", _DummySep)

    out_master = tmp_path / "out_master.fits"
    res = run_mod.run(
        frames,
        out_master,
        recommendation=rec,
        services=ServiceOptions(auto_finish=False, scene_regime_auto=True, export_format="jpg"),
        overwrite=True,
        on_self_check="record",
    )
    hdr = fits.getheader(out_master)
    assert hdr["AP40CLS"] == "HDR_CORE"
    assert abs(float(hdr["AP40CONF"]) - 0.91) < 1e-4
    assert hdr["AP40MOD"] == "ap40_mlp16_v1"
    sr = res.as_dict()["plan"]["scene_regime"]
    assert sr["value"] == "HDR_CORE"
    assert sr["decided_by"] == "ap40:HDR_CORE@conf=0.91"
    assert sr["applied"] is True
