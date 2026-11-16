"""Status-bar device summary tests (pytest-qt)."""
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")


def _make_window(qtbot):
    from astrostack.gui.main_window import AstroStackMainWindow

    w = AstroStackMainWindow()
    qtbot.addWidget(w)
    return w


def test_status_bar_shows_device_summary(qtbot):
    w = _make_window(qtbot)

    sb = w.statusBar()
    assert sb is not None
    # Permanent widget carries the device line; the status bar itself holds
    # the transient "Ready" message.
    text = w._gpu_label.text()
    assert ("GPU" in text) or ("CPU" in text)


def test_status_bar_survives_probe_failure(qtbot, monkeypatch):
    import astrostack.gpu as gpu_mod
    from astrostack.gui import main_window

    def boom() -> str:
        raise RuntimeError("probe exploded")

    monkeypatch.setattr(gpu_mod, "device_summary", boom)
    w = main_window.AstroStackMainWindow()
    qtbot.addWidget(w)

    assert w.statusBar() is not None
    assert w._gpu_label.text() == "device: unknown"


def test_status_bar_composes_adaptive_info(qtbot, monkeypatch):
    """Deterministic format check with stubbed probes (no hardware needed)."""
    import astrostack.device as device_mod
    import astrostack.gpu as gpu_mod
    from astrostack.gui import main_window

    monkeypatch.setattr(
        gpu_mod, "device_summary",
        lambda: "GPU: Fake Device (123 MB, CC 9.0, CuPy 0.0)")
    monkeypatch.setattr(
        device_mod, "adaptive_config",
        lambda info=None: {"device": "cuda", "tile_mb": 1024, "threads": 31})

    w = main_window.AstroStackMainWindow()
    qtbot.addWidget(w)

    assert w._gpu_label.text() == (
        "GPU: Fake Device (123 MB, CC 9.0, CuPy 0.0) · tile 1024 MB · workers 31")


def test_status_bar_composes_cpu_info(qtbot, monkeypatch):
    import astrostack.device as device_mod
    import astrostack.gpu as gpu_mod
    from astrostack.gui import main_window

    monkeypatch.setattr(gpu_mod, "device_summary", lambda: "CPU only (CUDA unavailable)")
    monkeypatch.setattr(
        device_mod, "adaptive_config",
        lambda info=None: {"device": "cpu", "tile_mb": 512, "threads": 16})

    w = main_window.AstroStackMainWindow()
    qtbot.addWidget(w)

    assert w._gpu_label.text() == "CPU only (CUDA unavailable) · 16 threads · tile 512 MB"


def test_ai_enhance_button_present_and_noop_without_result(qtbot, monkeypatch):
    """Workflow includes the AI Auto-Enhance step; without a stacked result
    it must show an info dialog without crashing or starting a worker."""
    from astrostack.gui import main_window

    w = _make_window(qtbot)
    assert "ai" in w.workflow.buttons

    calls = []
    monkeypatch.setattr(
        main_window.QMessageBox, "information",
        lambda *a, **k: calls.append(a),
    )
    w._start_ai_enhance()  # no _output_path yet
    assert len(calls) == 1
    assert not hasattr(w, "_ai_worker")


# ---------------------------------------------------------------------------
# AI Auto-Enhance Manual Tweaks
# ---------------------------------------------------------------------------

def test_manual_tweaks_button_present(qtbot):
    """The workflow includes the Manual Tweaks action next to the AI step."""
    w = _make_window(qtbot)
    assert "ai_tweaks" in w.workflow.buttons
    assert "ai" in w.workflow.buttons


def test_ai_tweaks_dialog_defaults_match_auto_optimize(qtbot):
    """Dialog spins pre-fill from auto_optimize's keyword defaults."""
    import inspect

    from astrostack.auto_optimize import auto_optimize
    from astrostack.gui.ai_tweaks import AiTweaksDialog

    defaults = {
        name: p.default
        for name, p in inspect.signature(auto_optimize).parameters.items()
        if p.default is not inspect.Parameter.empty
    }
    dlg = AiTweaksDialog()
    qtbot.addWidget(dlg)

    for name in (
        "crop_margin", "sigma", "stretch_factor", "midtones",
        "star_percentile", "deconv_iterations",
    ):
        assert dlg.spins[name].value() == defaults[name], name

    assert dlg.values()["enable_deconv"] is (
        defaults["deconv_iterations"] > 0
    )
    # 0 iterations disables deconvolution.
    dlg.spins["deconv_iterations"].setValue(0)
    assert dlg.values()["deconv_iterations"] == 0
    assert dlg.values()["enable_deconv"] is False


def test_ai_tweaks_dialog_prefills_last_used_values(qtbot):
    from astrostack.gui.ai_tweaks import AiTweaksDialog

    dlg = AiTweaksDialog(
        {"stretch_factor": 12.5, "deconv_iterations": 0, "enable_deconv": False}
    )
    qtbot.addWidget(dlg)

    assert dlg.spins["stretch_factor"].value() == 12.5
    assert dlg.spins["deconv_iterations"].value() == 0
    # Untouched params still fall back to auto_optimize defaults.
    assert dlg.spins["crop_margin"].value() == 8

    # "Reset to last AI defaults" restores the opened values.
    dlg.spins["stretch_factor"].setValue(3.0)
    dlg.reset_to_defaults()
    assert dlg.spins["stretch_factor"].value() == 12.5


def test_start_ai_enhance_with_tweaks_uses_kwargs(qtbot, monkeypatch, tmp_path):
    """_start_ai_enhance(tweaks=...) spawns a worker carrying those kwargs."""
    import numpy as np
    from astropy.io import fits

    from astrostack.gui import main_window

    w = _make_window(qtbot)

    master = tmp_path / "stacked.fits"
    fits.PrimaryHDU(
        data=np.zeros((3, 16, 16), dtype=np.float32)
    ).writeto(master, overwrite=True)
    w._output_path = master

    class RecordingSignal:
        def connect(self, slot):
            self.slot = slot

    class RecordingWorker:
        instances = []

        def __init__(self, input_path, params=None, parent=None):
            self.input_path = input_path
            self.params = params
            self.finished_ok = RecordingSignal()
            self.failed = RecordingSignal()
            RecordingWorker.instances.append(self)

        def start(self):
            pass

    monkeypatch.setattr(main_window, "AIEnhanceWorker", RecordingWorker)

    tweaks = {
        "crop_margin": 12,
        "sigma": 3.0,
        "stretch_factor": 8.5,
        "midtones": 0.25,
        "star_percentile": 99.9,
        "deconv_iterations": 0,
        "enable_deconv": False,
    }
    w._start_ai_enhance(tweaks=tweaks)

    assert len(RecordingWorker.instances) == 1
    worker = RecordingWorker.instances[0]
    assert worker.input_path == master
    assert worker.params == tweaks
    assert w._ai_worker is worker


def test_ai_tweaks_button_noop_without_result(qtbot, monkeypatch):
    """Manual Tweaks without a stacked result shows info and starts nothing."""
    import astrostack.gui.ai_tweaks as ai_tweaks_mod
    from astrostack.gui import main_window

    w = _make_window(qtbot)

    calls = []
    monkeypatch.setattr(
        main_window.QMessageBox, "information",
        lambda *a, **k: calls.append(a),
    )
    started = []
    monkeypatch.setattr(
        w, "_start_ai_enhance",
        lambda *a, **k: started.append(a),
    )
    monkeypatch.setattr(
        ai_tweaks_mod.AiTweaksDialog, "__init__",
        lambda self, *a, **k: pytest.fail("dialog should not open without a result"),
    )
    w._show_ai_tweaks()  # no _output_path yet
    assert len(calls) == 1
    assert started == []
    assert not hasattr(w, "_ai_worker")


# ---------------------------------------------------------------------------
# Registration method choices (DFT removed) and workflow button wiring
# ---------------------------------------------------------------------------

def test_registration_combo_excludes_dft(qtbot):
    """F1: the removed DFT registration method must not be selectable."""
    w = _make_window(qtbot)

    items = [
        w.processing.reg_combo.itemText(i)
        for i in range(w.processing.reg_combo.count())
    ]
    assert "dft" not in items
    assert {"auto", "star"} <= set(items)


def test_workflow_buttons_all_wired_or_disabled(qtbot, monkeypatch):
    """Every enabled workflow button must have a connected handler; buttons
    for unimplemented steps are disabled with an explanatory tooltip.

    PySide6 keeps no public API to list a signal's Python connections
    (``QObject.receivers`` counts C++ receivers only and returns 0 here), so
    the enabled set is asserted against the known wired wiring, and the two
    newly wired steps are additionally exercised end-to-end via click()."""
    import astrostack.gui.main_window as main_window

    w = _make_window(qtbot)

    # Disabled: no backend feature in this version (never an enabled button
    # that does nothing).  Everything else must be wired.
    for key, btn in w.workflow.buttons.items():
        if key in ("debayer", "align", "deconv"):
            assert not btn.isEnabled(), key
            assert btn.toolTip(), key
        else:
            assert btn.isEnabled(), key

    expected_wired = {
        "open", "stack", "solve", "tilt", "star_size", "aberration",
        "gaia", "ai", "ai_tweaks", "color", "denoise",
    }
    for key, btn in w.workflow.buttons.items():
        if btn.isEnabled():
            assert key in expected_wired, f"enabled button without handler: {key}"

    # The two newly wired steps must dispatch to their handlers (guarded by
    # an info dialog when no stacked result is loaded).
    info_calls = []
    monkeypatch.setattr(
        main_window.QMessageBox, "information",
        lambda *a, **k: info_calls.append(a),
    )
    w.workflow.buttons["color"].click()
    assert len(info_calls) == 1, "color button must dispatch to its handler"
    w.workflow.buttons["denoise"].click()
    assert len(info_calls) == 2, "denoise button must dispatch to its handler"


def test_pipeline_raises_on_unknown_registration_method():
    """F1: unimplemented/unknown registration methods must fail loudly, never
    silently return a (0, 0) shift."""
    import numpy as np

    from astrostack.integration.pipeline import (
        IntegratedPipeline,
        ProcessingConfig,
    )

    pipe = IntegratedPipeline(ProcessingConfig(registration_method="bogus"))
    ref = np.zeros((64, 64), dtype=np.float32)
    with pytest.raises(ValueError, match="(?i)bogus"):
        pipe._estimate_shift(ref, ref.copy(), False)


def test_pipeline_dft_routes_to_ladder_not_rewritten(monkeypatch):
    """V1 (card 41): DFT is the PC last-resort rung again — the configured
    method must reach ``register_images`` unchanged (no silent rewrite to
    star-based, no config mutation), and a DFT result must be accepted."""
    import numpy as np
    from types import SimpleNamespace

    from astrostack import registration as registration_mod
    from astrostack.integration.pipeline import (
        IntegratedPipeline,
        ProcessingConfig,
        RegistrationMethod,
    )

    calls = []

    def fake_register_images(ref, mov, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            translation=(1.5, -0.5),
            confidence=0.49,
            transform_matrix=None,
            method="dft",
            correlation_peak=2.0,
            metadata={"pc": True, "reason": "forced"},
        )

    monkeypatch.setattr(registration_mod, "register_images", fake_register_images)

    config = ProcessingConfig(registration_method=RegistrationMethod.DFT)
    pipe = IntegratedPipeline(config)
    ref = np.zeros((64, 64), dtype=np.float32)
    shift, matrix, _verdict = pipe._estimate_shift(ref, ref.copy(), False)

    assert calls, "DFT config must reach the registration backend"
    assert calls[0]["method"] == "dft"
    assert shift == (1.5, -0.5)
    assert matrix is None
    # No silent rewrite: config unchanged, no "DFT disabled" note; the PC
    # rung's last-resort telemetry is logged instead.
    assert config.registration_method == RegistrationMethod.DFT
    assert all("DFT" not in r for r in pipe._fallback_reasons)
    assert any("phase correlation" in r for r in pipe._fallback_reasons)
