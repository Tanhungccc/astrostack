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
