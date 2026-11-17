"""AP-4 M3c (card 60): the GUI worker drives the pilot, not the RAM pipeline.

The M3c acceptance is the offscreen smoke: the worker must write a master
through ``pilot.run`` with no silent fallback to ``IntegratedPipeline``.
Panel controls the pilot cannot express must be refused loudly (card 51's
rule), and discovered calibration frame lists become median masters routed
into the engine's ``calib`` kwargs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

pytest.importorskip("PySide6")


def _star_frame(rng, size=128):
    yy, xx = np.mgrid[0:size, 0:size]
    sky = 1200.0 + 40.0 * (yy / size) + 25.0 * (xx / size)
    arr = (sky + rng.normal(0, 30, (size, size))).clip(0, 65535)
    for cy, cx in ((30, 30), (85, 95), (60, 25)):
        arr = (arr + 3000 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 8.0)))
    return arr.clip(0, 65535).astype(np.uint16)


def _session(tmp_path, n=4):
    rng = np.random.default_rng(7)
    session = tmp_path / "in"
    session.mkdir()
    frames = []
    for i in range(n):
        p = session / f"f{i}.fit"
        hdu = fits.PrimaryHDU(data=_star_frame(rng))
        hdu.header["BAYERPAT"] = "GRBG"  # the pilot door stacks Bayer mosaics
        hdu.writeto(p, overwrite=True)
        frames.append(p)
    return session, frames


def _worker(frames, out, **over):
    from astrostack.gui.main_window import ProcessWorker

    kwargs = dict(
        files=[Path(p) for p in frames],
        output=Path(out),
        mode="balanced",
        quality_threshold=0.0,
        stacking_method="sigma_clip",
        registration_method="auto",
        cfa_pattern=None,
        export_format="jpg",
        use_drizzle=False,
        use_gpu=False,
        warm_fraction=0.0,
        cfa_split=False,
        narrowband_palette=None,
        catalog_assisted_registration=False,
        auto_finish=False,
        finish_denoiser="auto",
        pinned=set(),
    )
    kwargs.update(over)
    return ProcessWorker(**kwargs)


def test_gui_worker_smoke_writes_master_through_the_pilot(tmp_path, qtbot):
    """The M3c acceptance: the GUI smoke test writes a master, no fallback."""
    session, frames = _session(tmp_path)
    out = tmp_path / "out.fits"
    worker = _worker(frames, out)
    ok, failed = [], []
    worker.finished_ok.connect(ok.append)
    worker.failed.connect(failed.append)
    worker.run()  # synchronous: the offscreen smoke, no thread flakiness

    assert not failed, failed
    assert ok, "the worker must report success"
    assert out.is_file(), "the smoke test must write a master"
    with fits.open(out) as hdus:
        assert int(hdus[0].header.get("NFRAMES", 0)) == 4
    res = ok[0]
    assert res.processed_count == 4
    assert res.rejected_count == 0
    assert res.processing_time > 0
    audit = json.loads((tmp_path / "out.plan.json").read_text(encoding="utf-8"))
    assert audit["services"] is not None


def test_gui_worker_refuses_unmoved_controls_loudly(tmp_path, qtbot):
    """Card 51's rule at the GUI door: unmoved features fail with a reason
    and write nothing — never silently served by the RAM path."""
    session, frames = _session(tmp_path, n=2)
    for over in (
        {"cfa_pattern": "RGGB"},
        {"catalog_assisted_registration": True},
    ):
        out = tmp_path / f"out_{sorted(over)[0]}.fits"
        worker = _worker(frames, out, **over)
        ok, failed = [], []
        worker.finished_ok.connect(ok.append)
        worker.failed.connect(failed.append)
        worker.run()
        assert not ok and failed, over
        assert ("card 60" in failed[0]) or ("pilot" in failed[0]), failed[0]
        assert not out.exists(), "a refused run must not write a master"


def test_gui_worker_routes_calibration_lists_to_median_masters(tmp_path, qtbot):
    """Discovered bias frames become a median master (cmd_calibrate's rule)
    and reach the engine through pilot.run(calib=...)."""
    session, frames = _session(tmp_path, n=3)
    bias_dir = session / "bias"
    bias_dir.mkdir()
    rng = np.random.default_rng(3)
    for i in range(2):
        p = bias_dir / f"b{i}.fit"
        hdu = fits.PrimaryHDU(
            data=(300 + rng.normal(0, 2, (128, 128))).astype(np.uint16)
        )
        hdu.header["BAYERPAT"] = "GRBG"
        hdu.writeto(p, overwrite=True)

    out = tmp_path / "out.fits"
    worker = _worker(frames, out)
    ok, failed = [], []
    worker.finished_ok.connect(ok.append)
    worker.failed.connect(failed.append)
    worker.run()
    assert not failed, failed
    assert ok
    master_bias = tmp_path / "master_bias.fits"
    assert master_bias.is_file(), "the calibration master must be auditable"
    assert fits.getheader(master_bias)["FRAMTYPE"] == "BIAS"
    audit = json.loads((tmp_path / "out.plan.json").read_text(encoding="utf-8"))
    assert audit["engine_kwargs"]["bias_path"].endswith("master_bias.fits")
