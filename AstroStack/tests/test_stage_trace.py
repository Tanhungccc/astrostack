"""Card 136 — the per-stage image trace (the user's 2026-11-23 request:
test từng giai đoạn để biết ảnh đi qua bước nào bị lỗi).

The trace is a diagnostic VIEW: the same measurement formulas as the
self-check's state path (F52's spirit — no new metric definitions), a
per-stage record with the wall seconds the caller reports, optional
JPEG snapshots under the PREVIEW contract (F53), and a human table with
the per-stage deltas that names the step that changed the image.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from astrostack.qc.stage_trace import StageRecord, StageTrace, image_state_metrics


def _img(seed: int = 3, sky: float = 100.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.normal(sky, 2.0, size=(32, 32, 3)).astype(np.float32)
    img[..., 1] *= 1.05          # a colour tilt the ratios must show
    return img


def test_image_state_metrics_shapes_and_formulas():
    img = _img()
    img[2, 2] = np.nan
    m = image_state_metrics(img, ceiling=4000.0)
    assert set(m) >= {"sky_level", "sky_sigma", "nan_fraction",
                      "sat_fraction", "content_range", "r_over_g", "b_over_g"}
    # the same formulas as self_check's state path
    plane = img.mean(axis=2)
    finite = plane[np.isfinite(plane)]
    assert abs(m["nan_fraction"] - (1.0 - finite.size / plane.size)) < 1e-6
    assert abs(m["content_range"] - float(
        np.percentile(finite, 99.9) - np.percentile(finite, 0.1))) < 1e-4
    assert m["sat_fraction"] == 0.0
    assert m["r_over_g"] < 1.0 < 1.0 / 0.9   # the tilt shows


def test_image_state_metrics_layouts_agree():
    hwc = _img()
    chw = np.transpose(hwc, (2, 0, 1))
    grey = hwc.mean(axis=2)
    a = image_state_metrics(hwc)
    b = image_state_metrics(chw)
    assert abs(a["sky_level"] - b["sky_level"]) < 1e-3
    g = image_state_metrics(grey)
    assert np.isfinite(g["sky_level"])


def test_stage_trace_writes_jsonl_md_and_snapshots(tmp_path: Path):
    base = tmp_path / "run" / "out.fits"
    base.parent.mkdir(parents=True)
    trace = StageTrace(base, snapshots=True)
    trace.stage("master", _img(sky=100.0), seconds=12.5, note="SIGMA-CLIP")
    trace.stage("denoise", _img(sky=101.0))
    trace.stage("finish", _img(sky=98.0), note="BAYESK")
    summary = trace.finish()

    assert summary["stages"] == ["master", "denoise", "finish"]
    jsonl = Path(summary["jsonl"])
    md = Path(summary["md"])
    assert jsonl.is_file() and md.is_file()
    rows = [json.loads(line) for line in jsonl.read_text().splitlines()]
    assert [r["stage"] for r in rows] == ["master", "denoise", "finish"]
    assert rows[0]["seconds"] == 12.5
    assert rows[0]["note"] == "SIGMA-CLIP"
    assert rows[0]["snapshot"] and Path(rows[0]["snapshot"]).is_file()
    text = md.read_text()
    assert "| master |" in text and "| finish |" in text
    assert "Δcontent" in text     # the delta view is the point


def test_stage_trace_never_fails_the_run(tmp_path: Path, monkeypatch):
    base = tmp_path / "out.fits"
    trace = StageTrace(base, snapshots=True)

    def boom(*a, **k):
        raise RuntimeError("no jpeg here")

    monkeypatch.setattr("astrostack.export.save_jpg_preview", boom)
    rec = trace.stage("master", _img())
    assert rec.snapshot is None          # a dead snapshot is not fatal
    summary = trace.finish()             # and the trace still writes
    assert Path(summary["md"]).is_file()


def test_stage_trace_snapshots_off(tmp_path: Path):
    base = tmp_path / "out.fits"
    trace = StageTrace(base, snapshots=False)
    rec = trace.stage("master", _img())
    assert rec.snapshot is None
    assert not (tmp_path / "out.stages").exists()


def test_run_auto_finish_records_the_chain_stages(tmp_path: Path):
    """The wiring: the finish chain records one stage per step."""
    from astropy.io import fits

    from astrostack.integration.services import run_auto_finish

    rng = np.random.default_rng(9)
    data = np.transpose(
        rng.normal(1200.0, 20.0, size=(3, 256, 256)).astype(np.float32),
        (1, 2, 0))
    master = tmp_path / "m.fits"
    fits.PrimaryHDU(np.transpose(data, (2, 0, 1))).writeto(master)

    trace = StageTrace(master, snapshots=False)
    run_auto_finish(master, data.shape, stage_trace=trace)
    names = [r.stage for r in trace.records]
    assert "background_extract" in names
    assert "finish" in names
    assert names == sorted(names, key=names.index)   # recorded in order
    summary = trace.finish()
    assert Path(summary["md"]).is_file()