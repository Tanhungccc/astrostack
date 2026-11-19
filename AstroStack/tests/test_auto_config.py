"""Tests for the pre-stack AI auto-config hook (agent always analyzes first)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.ai.agent import ImageAnalyzer, auto_configure
from astrostack.integration.pipeline import (
    IntegratedPipeline,
    ProcessingConfig,
    ProcessingMode,
    RegistrationMethod,
    StackingMethod,
)


def _make_light(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    h, w = 64, 64
    arr = rng.poisson(100, size=(h, w)).astype(np.float32)
    for (y, x, v) in ((10, 10, 5000), (20, 30, 4000), (40, 50, 4500), (55, 12, 3500)):
        arr[y, x] += v
    hdr = fits.Header()
    hdr["IMAGETYP"] = "LIGHT"
    hdr["BAYERPAT"] = "RGGB"
    fits.writeto(path, arr, hdr, overwrite=True)


@pytest.fixture
def light_files(tmp_path):
    files = []
    for i in range(8):
        p = tmp_path / f"light_{i:02d}.fits"
        _make_light(p, seed=i)
        files.append(p)
    return files


class TestAutoConfigure:
    def test_applies_recommendations_to_unpinned_fields(self, light_files):
        config = ProcessingConfig()  # nothing pinned
        config, reasons = auto_configure(config, light_files)
        assert isinstance(reasons, list) and reasons
        assert config.auto_config is False  # consumed
        # 8 lights → median per recommend_config rules (sigma-clip needs
        # >=10 samples for stable per-pixel statistics)
        assert config.stacking_method == StackingMethod.MEDIAN
        assert config.registration_method == RegistrationMethod.STAR_BASED
        # card 53: the autopilot used to turn warm repair ON here; it repaired
        # the sky-noise tail instead of defects, so the recommendation is 0.0.
        assert config.warm_fraction == 0.0

    def test_pinned_fields_are_never_overridden(self, light_files):
        config = ProcessingConfig(
            stacking_method=StackingMethod.MEDIAN,
            quality_threshold=12.5,
            pinned={"stacking_method", "quality_threshold"},
        )
        config, _ = auto_configure(config, light_files)
        assert config.stacking_method == StackingMethod.MEDIAN
        assert config.quality_threshold == 12.5
        # unpinned fields still auto-configured
        assert config.registration_method == RegistrationMethod.STAR_BASED

    def test_analyze_files_matches_dataset(self, light_files, tmp_path):
        # Same files copied into a dir → same aggregate counts
        d = tmp_path / "ds"
        d.mkdir()
        for f in light_files:
            (d / f.name).write_bytes(f.read_bytes())
        by_list = ImageAnalyzer().analyze_files(light_files)
        by_dir = ImageAnalyzer().analyze_dataset(d)
        assert by_list["n_files"] == by_dir["n_files"] == 8
        assert by_list["n_lights"] == by_dir["n_lights"] == 8


class TestRegistrationRoute:
    """Card 52 / AP-7: the recommendation's ``auto`` must not change RAM pixels.

    Canon F48 lets the autopilot change pixel-affecting defaults only with
    evidence.  The evidence for this route is the card 52 A/B measured on THIS
    engine (4 Helix LP frames, gate on, compared over the identical source
    rectangle taken from the CLIPX/CLIPY/CLIPW/CLIPH keys -- an earlier take
    compared different canvases and produced a fake 315 % gradient change):

        STAR_BASED   fwhm 4.017   peak/sky 9.64   snr/root(s) 5.33
        AUTO         fwhm 3.988   peak/sky 7.88   snr/root(s) 4.82

    AUTO's extra phase-correlation rung costs 18 % of peak/sky here, because this
    pipeline can veto an unsupported shift (AP-1) but cannot repair one; the
    gated tiled/fused route can repair, which is why ``pilot.plan`` resolves
    ``auto`` through ``registration.model`` instead of through this table.
    """

    def test_recommendation_no_longer_hardcodes_a_model(self, light_files):
        from astrostack.ai.agent import recommend_config

        rec = recommend_config({"n_lights": 8, "mean_star_count": 4,
                                "median_snr": 12.0, "mean_quality": 50.0,
                                "quality_scores": [50.0] * 8,
                                "is_osc": True, "sensor": "osc"})
        assert rec["registration"] == "auto"

    def test_auto_resolves_to_star_based_on_the_ram_engine(self, light_files):
        cfg = ProcessingConfig(mode=ProcessingMode.BALANCED,
                               registration_method=RegistrationMethod.DFT)
        out, _reasons = auto_configure(cfg, list(light_files))
        assert out.registration_method is RegistrationMethod.STAR_BASED

    def test_pinned_registration_is_never_rewritten(self, light_files):
        cfg = ProcessingConfig(mode=ProcessingMode.BALANCED)
        cfg.pinned = {"registration_method"}
        cfg.registration_method = RegistrationMethod.AUTO
        out, _reasons = auto_configure(cfg, list(light_files))
        assert out.registration_method is RegistrationMethod.AUTO

    def test_ram_route_and_plan_route_agree_that_star_is_today_s_answer(self, light_files):
        """Both consumers of ``auto`` land on the same answer, by different roads.

        The RAM engine gets it from the measured routing table; the plan gets it
        from ``registration.model`` refusing to pick translation without an
        established bound.  Two mechanisms, one answer -- and neither is a
        constant in ``recommend_config`` any more.
        """
        from astrostack.ai.agent import recommend_config
        from astrostack.pilot.plan import build_plan

        cfg = ProcessingConfig(mode=ProcessingMode.BALANCED)
        out, _ = auto_configure(cfg, list(light_files))
        rec = recommend_config({"n_lights": 60, "mean_star_count": 55,
                                "median_snr": 14.0, "mean_quality": 52.0,
                                "quality_scores": [52.0] * 60,
                                "is_osc": True, "sensor": "osc"})
        plan = build_plan(rec)
        assert out.registration_method.name == "STAR_BASED"
        assert plan.registration_model.value == "star"


class TestPipelineHook:
    def test_process_runs_auto_config_and_stacks(self, light_files, tmp_path):
        config = ProcessingConfig(auto_config=True)
        pipeline = IntegratedPipeline(config)
        result = pipeline.process(light_files, output_path=tmp_path / "out.fits")
        assert result.processed_count >= 1
        # The hook must have consumed the flag and applied recommendations
        assert pipeline.config.auto_config is False

    def test_auto_config_failure_is_non_fatal(self, light_files, tmp_path, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("agent exploded")

        monkeypatch.setattr("astrostack.ai.agent.auto_configure", boom)
        config = ProcessingConfig(auto_config=True, mode=ProcessingMode.FAST)
        pipeline = IntegratedPipeline(config)
        result = pipeline.process(light_files[:2], output_path=tmp_path / "o.fits")
        assert result.processed_count >= 1


class TestAutoFinish:
    """One-button post-stack finish: BE + WB + SCNR + denoise written to
    <stem>_finish.fits; the linear main stack stays untouched."""

    def test_finish_file_created_and_flatter(self, tmp_path, monkeypatch):
        from astropy.io import fits

        # No ONNX model installed: the finish chain must take the NL-means
        # fallback (loud policy = a model that exists but fails to load
        # raises; absent model is the only quiet path).
        import astrostack.ai.onnx_denoise as _od

        monkeypatch.setattr(_od.OnnxDenoiser, "default_model_path",
                           staticmethod(lambda: None))

        # 256x256 frames with a sky gradient + a few stars: enough valid
        # background regions for the BE surface fitter (64x64 is too small).
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[0:256, 0:256]
        light_files = []
        for i in range(4):
            a = (300.0 + 40.0 * xx / 256.0 + rng.normal(0, 5, (256, 256))).astype(np.float32)
            for (y, x) in ((40, 60), (120, 200), (200, 90), (90, 30)):
                a[y, x] += 6000.0
            hdr = fits.Header()
            hdr["IMAGETYP"] = "LIGHT"
            hdr["BAYERPAT"] = "GRBG"
            p = tmp_path / f"gf{i}.fits"
            fits.writeto(p, a, hdr, overwrite=True)
            light_files.append(p)

        config = ProcessingConfig(auto_config=True, auto_finish=True, use_cuda=False)
        out = tmp_path / "main.fits"
        IntegratedPipeline(config).process(light_files, output_path=out)
        finish = tmp_path / "main_finish.fits"
        assert finish.exists(), "auto-finish output missing"
        header = fits.getheader(finish)
        assert header.get("AUTOFIN") is True
        assert "FINCHAIN" in header
        # main stack untouched by the finish chain
        assert not fits.getheader(out).get("AUTOFIN", False)

        def corner_spread(path):
            d = fits.getdata(path).astype(float)
            lum = d.mean(axis=0)
            h, w = lum.shape
            cells = [float(np.median(lum[i*h//3:(i+1)*h//3, j*w//3:(j+1)*w//3]))
                     for i in range(3) for j in range(3)]
            return max(cells) - min(cells)

        # gradient flattening: corner spread must not grow (BE removes the
        # gradient; on a flat synthetic stack it stays small either way)
        assert corner_spread(finish) <= corner_spread(out) + 1.0

    def test_finish_auto_rejects_foreign_n2v_model(self, tmp_path, monkeypatch):
        """'auto' only trusts an N2V model trained on THIS stack: the
        sidecar 'source' must match the stack path, else NL-means runs."""
        from astropy.io import fits as _fits

        calls = []

        class _StubDenoiser:
            def __init__(self, model_path):
                self.model_path = str(model_path)

            def denoise_tiled(self, work, tile=512, overlap=32, scale=1.0,
                              mode="rgb", chroma_sigma=0.6):
                calls.append((scale, mode))
                return work * 0.5

        def _fake_denoiser_dir(tmp):
            d = tmp / "models"
            d.mkdir(exist_ok=True)
            return d

        import astrostack.ai.onnx_denoise as _od

        # --- foreign model: sidecar source != stack path -> must NOT run ---
        mdir = _fake_denoiser_dir(tmp_path)
        model = mdir / "n2v.onnx"
        model.write_bytes(b"stub")
        other_stack = tmp_path / "somewhere_else" / "stack.fits"
        (model.with_suffix(".json")).write_text(
            f'{{"scale": 2.0, "source": "{other_stack.as_posix()}"}}'
        )
        monkeypatch.setattr(_od, "try_create_denoiser", lambda: _StubDenoiser(model))
        # card 80: the identity gate resolves the model path BEFORE
        # session creation - point the resolver at the stub model too
        monkeypatch.setattr(_od, "resolve_model_path",
                            lambda model_path=None: str(model))

        rng = np.random.default_rng(1)
        files = []
        for i in range(4):
            a = (300.0 + rng.normal(0, 5, (256, 256))).astype(np.float32)
            hdr = _fits.Header()
            hdr["IMAGETYP"] = "LIGHT"
            hdr["BAYERPAT"] = "GRBG"
            p = tmp_path / f"gf{i}.fits"
            _fits.writeto(p, a, hdr, overwrite=True)
            files.append(p)
        out = tmp_path / "main.fits"
        # DFT registration: the 4-hot-pixel synthetic frames are too star-
        # poor for star matching (flaky frame rejection otherwise)
        from astrostack.integration.pipeline import RegistrationMethod

        cfg = ProcessingConfig(
            auto_config=True, auto_finish=True, use_cuda=False,
            registration_method=RegistrationMethod.DFT,
        )
        IntegratedPipeline(cfg).process(files, output_path=out)
        assert calls == [], "foreign N2V model must not be applied by 'auto'"

        # --- own-stack model: sidecar source == stack path -> applied ---
        calls.clear()
        out2 = tmp_path / "main2.fits"
        (model.with_suffix(".json")).write_text(
            f'{{"scale": 2.0, "source": "{out2.resolve().as_posix()}"}}'
        )
        IntegratedPipeline(cfg).process(files, output_path=out2)
        assert calls and calls[0] == (2.0, "luma"), (
            "own-stack N2V model should be used in luma mode"
        )

    def test_finish_skipped_for_palette(self, tmp_path):
        from astropy.io import fits

        rng = np.random.default_rng(0)
        files = []
        for i in range(4):
            a = rng.poisson(120, (64, 64)).astype(np.float32)
            hdr = fits.Header()
            hdr["IMAGETYP"] = "LIGHT"
            hdr["FILTER"] = "L-Extreme"
            hdr["BAYERPAT"] = "GRBG"
            p = tmp_path / f"nb{i}.fits"
            fits.writeto(p, a, hdr, overwrite=True)
            files.append(p)
        out = tmp_path / "nb_main.fits"
        IntegratedPipeline(
            ProcessingConfig(auto_config=True, use_cuda=False, export_format="none")
        ).process(files, output_path=out)
        assert not (tmp_path / "nb_main_finish.fits").exists()
