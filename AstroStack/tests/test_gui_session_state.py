"""AP-14 Step 1 tests: pure SessionDocument + ProcessWorker RunResult wiring."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from astrostack.gui.session_state import DEFAULT_PANEL_CHOICES, SessionDocument


def test_session_document_is_pure_python_without_qt():
    """Importing session_state must not require or import PySide6."""
    import astrostack.gui.session_state as mod

    assert mod.SessionDocument is SessionDocument
    # Ensure no Qt widget types appear in SessionDocument defaults
    doc = SessionDocument()
    assert doc.view_mode == "easy"
    assert doc.choices["warm_fraction"] == 0.0
    assert doc.choices["registration"] == "auto"
    assert doc.pinned == set()


def test_session_document_preserves_pins_across_easy_expert_switch():
    doc = SessionDocument()
    doc.set_view_mode("expert")
    doc.set_choice("stacking", "average", pin=True)
    doc.set_choice("quality_threshold", 25.0, pin=True)

    # Switching back to Easy must keep user choices & pins intact
    doc.set_view_mode("easy")
    assert doc.view_mode == "easy"
    assert doc.choices["stacking"] == "average"
    assert doc.choices["quality_threshold"] == 25.0
    assert doc.pinned == {"stacking", "quality_threshold"}

    # Switching back to Expert still sees the same document
    doc.set_view_mode("expert")
    assert doc.choices["stacking"] == "average"
    assert doc.pinned == {"stacking", "quality_threshold"}

    doc.unpin("stacking", reset_default=True)
    assert "stacking" not in doc.pinned
    assert doc.choices["stacking"] == DEFAULT_PANEL_CHOICES["stacking"]


def test_session_document_rules_flow_marks_not_reached_and_not_applied():
    doc = SessionDocument()
    initial = doc.build_rules_flow()
    assert all(node["status"] == "not_reached" for node in initial)

    fake_plan = SimpleNamespace(not_applied=lambda: ("engine",))
    fake_result = SimpleNamespace(
        plan=fake_plan,
        plan_audit=fake_plan,
        n_frames=12,
        seconds=3.4,
        route="stack_fits",
        regime={"primary": "broadband_lp"},
        quality_gate={"threshold": 0.0, "dropped": []},
        services=None,
        outcome={"retry_history": None},
        self_check={"ok": True, "reasons": []},
    )
    doc.set_choice("drizzle", True, pin=True)
    doc.record_run(fake_result)
    flow = {node["stage"]: node for node in doc.build_rules_flow()}

    assert flow["Analyze & Regime"]["status"] == "applied"
    assert "broadband_lp" in flow["Analyze & Regime"]["detail"]
    assert "NOT_APPLIED=['engine']" in flow["Plan & Pins"]["detail"]
    assert "drizzle" in flow["Plan & Pins"]["detail"]
    assert flow["Post-process / Services"]["status"] == "not_reached"
    assert flow["Retry"]["status"] == "not_reached"
    assert flow["Self-check"]["status"] == "applied"


def test_process_worker_emits_run_result_and_plan_path(tmp_path, qtbot):
    """ProcessWorker.finished_ok carries RunResult + plan_path while keeping
    backward-compatible fields (processed_count, rejected_count, processing_time)."""
    pytest.importorskip("PySide6")
    from tests.test_gui_worker_pilot import _session, _worker

    _, frames = _session(tmp_path)
    out = tmp_path / "out.fits"
    worker = _worker(frames, out)
    ok, failed = [], []
    worker.finished_ok.connect(ok.append)
    worker.failed.connect(failed.append)
    worker.run()

    assert not failed, failed
    assert ok
    res = ok[0]
    assert res.processed_count == 4
    assert res.rejected_count == 0
    assert res.processing_time > 0
    assert res.run_result is not None
    assert Path(res.plan_path) == tmp_path / "out.plan.json"
    assert Path(res.plan_path).is_file()
    assert isinstance(res.summary, str) and len(res.summary) > 0


def test_processing_panel_easy_default_and_expert_pin_roundtrip(qtbot):
    """AP-14 Step 2: ProcessingPanel opens in Easy mode (advanced hidden,
    warm_fraction=0.0, registration=auto) and preserves pins across Easy<->Expert."""
    pytest.importorskip("PySide6")
    from astrostack.gui.main_window import ProcessingPanel

    doc = SessionDocument()
    panel = ProcessingPanel(session_doc=doc)
    qtbot.addWidget(panel)

    assert doc.view_mode == "easy"
    assert panel.advanced_box.isHidden()
    assert panel.warm_spin.value() == 0.0
    assert panel.reg_combo.currentText() == "auto"

    # Switch to Expert, edit controls -> pinned in SessionDocument
    panel.expert_toggle_btn.setChecked(True)
    assert doc.view_mode == "expert"
    assert not panel.advanced_box.isHidden()

    panel.stack_combo.setCurrentText("average")
    panel.qthresh_spin.setValue(30.0)
    assert "stacking" in doc.pinned
    assert "quality_threshold" in doc.pinned
    assert doc.choices["stacking"] == "average"
    assert doc.choices["quality_threshold"] == 30.0

    # Switch back to Easy -> advanced hidden, pins preserved
    panel.expert_toggle_btn.setChecked(False)
    assert doc.view_mode == "easy"
    assert panel.advanced_box.isHidden()
    assert doc.pinned == {"stacking", "quality_threshold"}

    emitted = []
    panel.process_requested.connect(emitted.append)
    panel._emit_run()
    assert emitted
    assert set(emitted[0]["pinned"]) == {"stacking", "quality_threshold"}


def test_rules_panel_displays_not_reached_decided_by_and_not_applied(qtbot):
    """AP-14 Step 3: RulesPanel starts with Not reached stages and updates
    with decided_by (rule, regime:..., user pin) + NOT_APPLIED on run."""
    pytest.importorskip("PySide6")
    from astrostack.gui.rules_panel import RulesPanel

    doc = SessionDocument()
    panel = RulesPanel(session_doc=doc)
    qtbot.addWidget(panel)

    # Before any run: every stage is Not reached
    statuses_before = [
        panel.flow_table.item(r, 1).text()
        for r in range(panel.flow_table.rowCount())
    ]
    assert statuses_before
    assert all(s == "Not reached" for s in statuses_before)
    assert panel.decisions_table.rowCount() == 0
    assert not panel.not_applied_label.isVisible()

    # Record a RunResult with user pin, regime:broadband_lp, rule, and NOT_APPLIED engine
    fake_plan = SimpleNamespace(
        combine=SimpleNamespace(value="sigma-clip", source="user pin", reason="pinned by user", evidence="panel"),
        normalize=SimpleNamespace(value="addscale", source="regime:broadband_lp", reason="LP sky offset", evidence="AP-20"),
        engine=SimpleNamespace(value="fused", source="rule", reason="ADR 33", evidence="card 51"),
        not_applied=lambda: ("engine",),
    )
    fake_result = SimpleNamespace(
        plan=fake_plan,
        plan_audit=fake_plan,
        n_frames=16,
        seconds=4.2,
        route="stack_fits",
        regime={"primary": "broadband_lp"},
        quality_gate={"threshold": 0.0, "dropped": []},
        services=None,
        outcome={"retry_history": None},
        self_check={"ok": True, "reasons": []},
    )
    doc.set_choice("stacking", "sigma_clip", pin=True)
    doc.record_run(fake_result)
    panel.refresh()

    flow_map = {
        panel.flow_table.item(r, 0).text(): (
            panel.flow_table.item(r, 1).text(),
            panel.flow_table.item(r, 2).text(),
        )
        for r in range(panel.flow_table.rowCount())
    }
    assert flow_map["Analyze & Regime"][0] == "APPLIED"
    assert flow_map["Retry"][0] == "Not reached"
    assert flow_map["Post-process / Services"][0] == "Not reached"
    assert "NOT_APPLIED" in flow_map["Engine"][1]

    dec_map = {
        panel.decisions_table.item(r, 0).text(): (
            panel.decisions_table.item(r, 2).text(),
            panel.decisions_table.item(r, 3).text(),
        )
        for r in range(panel.decisions_table.rowCount())
    }
    assert dec_map["combine"] == ("user pin", "YES")
    assert dec_map["normalize"] == ("regime:broadband_lp", "YES")
    assert dec_map["engine"] == ("rule", "NOT_APPLIED")
    assert "engine" in panel.not_applied_label.text()


def test_main_window_ap14_e2e_easy_expert_pins_and_rules_panel(tmp_path, qtbot):
    """AP-14 Step 4 headless E2E: MainWindow opens in Easy mode (advanced hidden,
    RulesPanel all Not reached), preserves user pins across Expert -> Easy toggle,
    runs ProcessWorker through the pilot, and updates RulesPanel with real
    decided_by (including 'user pin'), Not reached, and NOT_APPLIED."""
    pytest.importorskip("PySide6")
    from astrostack.gui.main_window import AstroStackMainWindow
    from tests.test_gui_worker_pilot import _session, _worker

    win = AstroStackMainWindow()
    qtbot.addWidget(win)
    win._output_path = tmp_path / "e2e_master.fits"

    # 1. Default Easy view & initial Rules state
    assert win.session_doc.view_mode == "easy"
    assert win.processing.advanced_box.isHidden()
    assert win.processing.warm_spin.value() == 0.0
    assert win.processing.reg_combo.currentText() == "auto"
    assert all(
        win.rules_panel.flow_table.item(r, 1).text() == "Not reached"
        for r in range(win.rules_panel.flow_table.rowCount())
    )

    # 2. Switch to Expert, pin stacking='average', switch back to Easy
    win.processing.expert_toggle_btn.setChecked(True)
    assert win.session_doc.view_mode == "expert"
    assert not win.processing.advanced_box.isHidden()
    win.processing.stack_combo.setCurrentText("average")
    win.processing.expert_toggle_btn.setChecked(False)
    assert win.session_doc.view_mode == "easy"
    assert win.processing.advanced_box.isHidden()
    assert "stacking" in win.session_doc.pinned

    # 3. Run ProcessWorker through pilot with the pinned choice and feed _on_process_done
    _, frames = _session(tmp_path, n=4)
    worker = _worker(
        frames,
        win._output_path,
        stacking_method=win.session_doc.choices["stacking"],
        pinned=set(win.session_doc.pinned),
    )
    ok, failed = [], []
    worker.finished_ok.connect(ok.append)
    worker.failed.connect(failed.append)
    worker.run()
    assert not failed, failed
    assert ok
    win._on_process_done(ok[0])

    # 4. MainWindow recorded RunResult and refreshed RulesPanel
    assert win.session_doc.last_run_result is ok[0].run_result
    flow_map = {
        win.rules_panel.flow_table.item(r, 0).text(): win.rules_panel.flow_table.item(r, 1).text()
        for r in range(win.rules_panel.flow_table.rowCount())
    }
    assert flow_map["Analyze & Regime"] == "APPLIED"
    assert flow_map["Plan & Pins"] == "APPLIED"
    assert flow_map["Engine"] == "APPLIED"
    assert flow_map["Retry"] == "Not reached"

    dec_map = {
        win.rules_panel.decisions_table.item(r, 0).text(): (
            win.rules_panel.decisions_table.item(r, 1).text(),
            win.rules_panel.decisions_table.item(r, 2).text(),
            win.rules_panel.decisions_table.item(r, 3).text(),
        )
        for r in range(win.rules_panel.decisions_table.rowCount())
    }
    assert dec_map["combine"][:2] == ("mean", "user pin")
    assert dec_map["engine"][2] == "NOT_APPLIED"
    assert not win.rules_panel.not_applied_label.isHidden()
    assert "engine" in win.rules_panel.not_applied_label.text()


def test_apply_ai_config_does_not_pin_and_done_prefers_finish_preview(tmp_path, qtbot):
    """AI-suggested panel values must never become bogus 'user pin's on run, and
    _on_process_done must preview stacked_finish.fits instead of raw linear FITS."""
    pytest.importorskip("PySide6")
    from astropy.io import fits
    import numpy as np
    from astrostack.gui.main_window import AstroStackMainWindow

    win = AstroStackMainWindow()
    qtbot.addWidget(win)

    # Simulate AI Auto-config populating quality_threshold=6.3 and stacking='median'
    win._apply_ai_config({
        "mode": "balanced",
        "stacking": "median",
        "registration": "auto",
        "quality_threshold": 6.3,
        "warm_fraction": 0.0,
        "cfa_split": False,
        "palette": "RGB",
        "drizzle": False,
        "reasons": ["test"],
        "analysis": {"n_files": 10},
    })
    assert win.session_doc.pinned == set()
    emitted = []
    win.processing.process_requested.connect(emitted.append)
    win.processing._emit_run()
    assert emitted[0]["pinned"] == []

    # Create distinct raw master vs finished FITS to verify preview selects finish_path
    raw_path = tmp_path / "stacked.fits"
    fin_path = tmp_path / "stacked_finish.fits"
    fits.PrimaryHDU(np.full((3, 16, 16), 1200.0, np.float32)).writeto(raw_path, overwrite=True)
    fits.PrimaryHDU(np.full((3, 16, 16), 60.0, np.float32)).writeto(fin_path, overwrite=True)
    win._output_path = raw_path
    shown = []
    win.preview.show_fits = lambda p: shown.append(Path(p))
    win.preview.get_linear_array = lambda: None
    win._on_process_done(SimpleNamespace(
        processed_count=4, rejected_count=0, processing_time=1.0,
        run_result=SimpleNamespace(
            plan=None, plan_audit={}, n_frames=4, seconds=1.0, route="stack_fits",
            regime={}, quality_gate=None, outcome=None, self_check=None,
            services=SimpleNamespace(finish_path=str(fin_path)),
        ),
    ))
    assert shown == [fin_path]




