"""AP-31 end-to-end provenance & pre-run GUI/CLI estimate tests."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits


def test_plan_dict_includes_decided_by_for_all_decision_fields():
    from astrostack.pilot.plan import DECISION_FIELDS, RECOMMENDATION_KEYS, build_plan, choose_drizzle_engine
    from astrostack.pilot.run import _plan_dict

    rec = {k: "auto" for k in RECOMMENDATION_KEYS}
    rec.update({
        "stacking": "sigma_clip",
        "registration": "auto",
        "quality_threshold": 6.0,
        "equalize_cfa": True,
        "drizzle": False,
        "cfa_split": False,
        "mean_star_count": 100,
        "median_fwhm": 3.0,
        "warm_fraction": 0.0,
        "tile_mb": 64,
        "device": "cuda",
        "mode": "lights",
        "palette": "auto",
        "reasons": [],
        "quality_mask": False,
        "catalog_assisted_registration": False,
    })
    plan = build_plan(rec, pinned=frozenset({"combine"}))
    d = _plan_dict(plan)
    for label in DECISION_FIELDS:
        assert "decided_by" in d[label], label
        assert d[label]["decided_by"] in {"user pin", "rule", "engine default"}, label
    assert d["combine"]["decided_by"] == "user pin"
    assert choose_drizzle_engine({}).source == "engine default"
    assert d["drizzle_engine"]["decided_by"] == "engine default"


def test_collect_left_out_by_merges_quality_gate_and_header_exclusions(tmp_path: Path):
    from astrostack.pilot.run import _collect_left_out_by

    f1 = tmp_path / "f1.fits"
    f2 = tmp_path / "f2.fits"
    f3 = tmp_path / "f3.fits"
    master = tmp_path / "master.fits"
    hdr = fits.Header()
    hdr["EXCLPOL"] = "ramp-v1"
    hdr.add_history("REGFILE 0000 f1.fits")
    hdr.add_history("EXCLUDED: f2.fits")
    hdr.add_history("AstroStack done")
    fits.PrimaryHDU(np.zeros((3, 8, 8), dtype=np.float32), header=hdr).writeto(master)

    qgate = {"dropped": [{"name": "f0.fits", "score": 3.2, "dropper": "rule:quality_threshold"}]}
    rows = _collect_left_out_by(qgate, [f1, f2, f3], master)
    by_name = {r["frame"]: r for r in rows}
    assert by_name["f0.fits"]["by"] == "gate"
    assert by_name["f2.fits"]["by"] == "rule"
    assert "auto_exclusion" in by_name["f2.fits"]["reason"]
    assert by_name["f3.fits"]["by"] == "integration"


def test_estimate_for_files_and_gui_pre_run_and_rules_panel(tmp_path: Path, qtbot):
    pytest.importorskip("PySide6")
    from astrostack.gui.main_window import AstroStackMainWindow
    from astrostack.pilot.run import estimate_for_files

    d = tmp_path / "lights"
    d.mkdir()
    files = []
    for i in range(4):
        p = d / f"light_{i:02d}.fits"
        fits.PrimaryHDU(np.full((32, 32), 100.0, dtype=np.uint16)).writeto(p)
        files.append(p)

    est, est_dict = estimate_for_files(files, with_services=True)
    assert est is not None and "wall_s" in est_dict
    assert "4 frames" in est.status_line()

    win = AstroStackMainWindow()
    qtbot.addWidget(win)
    win._on_files_loaded(files)

    assert win.session_doc.pre_run_estimate is not None
    assert "4 frames" in win.processing.estimate_label.text()
    assert "4 frames" in win.rules_panel.estimate_label.text()

    # Simulate post-run RunResult with left_out_by populated
    win.session_doc.record_run(SimpleNamespace(
        plan=None,
        plan_audit={
            "combine": {
                "value": "sigma-clip",
                "decided_by": "rule",
                "applied": True,
                "reason": "default sigma clip",
            },
        },
        n_frames=4,
        seconds=12.0,
        route="stack_fits",
        regime={},
        quality_gate={"threshold": 5.0, "dropped": [{"name": "light_03.fits", "score": 2.0, "dropper": "user pin"}]},
        outcome=None,
        self_check={"ok": True, "reasons": []},
        services=None,
        estimate=est_dict,
        actuals={"run_total_s": 14.0, "wall_s": 12.0, "peak_ram_mb": 512.0},
        left_out_by=[{"frame": "light_03.fits", "by": "user", "reason": "user pin (score=2.0)"}],
    ))
    win.rules_panel.refresh()
    assert "Actual:" in win.rules_panel.estimate_label.text()
    assert win.rules_panel.left_out_table.rowCount() == 1
    assert win.rules_panel.left_out_table.item(0, 0).text() == "light_03.fits"
    assert win.rules_panel.left_out_table.item(0, 1).text() == "user"


def test_gui_worker_unpinned_best_mode_preserves_calibrated_threshold(tmp_path: Path, monkeypatch, qtbot):
    """Real GUI catch: AI Auto-config suggesting mode='best' (unpinned) must NOT
    let _MODE_DEFAULTS['best'] overwrite recommend_config's dataset quality_threshold
    with legacy 70.0."""
    pytest.importorskip("PySide6")
    from astrostack.gui.main_window import ProcessWorker

    captured = {}

    def fake_pilot_analyze(files):
        return {
            "files": [{"path": str(f), "quality": 8.0, "type": "light"} for f in files],
            "mean_quality": 8.0, "quality_std": 1.0, "n_lights": len(files),
            "n_files": len(files), "high_noise": False, "median_snr": 4.0,
            "median_fwhm": 3.2, "mean_star_count": 200, "has_bias": False,
            "has_dark": False, "has_flat": False, "dithered": True,
        }

    def fake_recommend(an):
        return {
            "mode": "best", "stacking": "sigma_clip", "registration": "auto",
            "quality_threshold": 6.3, "warm_fraction": 0.0, "equalize_cfa": True,
            "cfa_split": False, "drizzle": False, "tile_mb": 64, "device": "cuda",
            "palette": "auto", "mean_star_count": 200, "median_fwhm": 3.2,
            "quality_mask": False, "catalog_assisted_registration": False,
            "reasons": ["test"],
        }

    def fake_run(files, output, *, recommendation=None, pinned=(), **kw):
        captured["recommendation"] = dict(recommendation)
        captured["pinned"] = set(pinned)
        raise RuntimeError("stop-before-stack")

    monkeypatch.setattr("astrostack.pilot.run.analyze", fake_pilot_analyze)
    monkeypatch.setattr("astrostack.ai.agent.recommend_config", fake_recommend)
    monkeypatch.setattr("astrostack.pilot.run.run", fake_run)

    f = tmp_path / "l0.fit"
    fits.PrimaryHDU(np.zeros((8, 8), dtype=np.uint16)).writeto(f)
    w = ProcessWorker(
        files=[f], output=tmp_path / "out.fits",
        mode="best", quality_threshold=6.3, stacking_method="sigma_clip",
        registration_method="auto", cfa_pattern=None, export_format="jpg",
        use_drizzle=False, use_gpu=False, warm_fraction=0.0, cfa_split=False,
        narrowband_palette=None, catalog_assisted_registration=False,
        auto_finish=True, finish_denoiser="auto", pinned=set(),
    )
    w.run()
    assert captured["recommendation"]["quality_threshold"] == pytest.approx(6.3)
    assert "quality_threshold" not in captured["pinned"]

