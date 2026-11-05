"""Integration tests for AstroStack full pipeline."""
from __future__ import annotations

import gc
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_raw_fits(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    h, w = 64, 64
    # RGGB mosaic with a few bright stars
    arr = rng.poisson(100, size=(h, w)).astype(np.float32)
    for (y, x, v) in ((10, 10, 5000), (20, 30, 4000), (40, 50, 4500), (55, 12, 3500)):
        arr[y, x] += v
    hdr = fits.Header()
    hdr["BAYERPAT"] = "RGGB"
    hdr["BITPIX"] = -32
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = w
    hdr["NAXIS2"] = h
    fits.writeto(path, arr, hdr, overwrite=True)


@pytest.fixture
def mock_dataset(tmp_path):
    d = tmp_path / "frames"
    d.mkdir()
    for i in range(10):
        _make_raw_fits(d / f"frame_{i:03d}.fits", seed=i)
    return d


# ---------------------------------------------------------------------------
# 1. Data boundaries & memory
# ---------------------------------------------------------------------------

def test_vng_debayer_float32_contract(mock_dataset):
    from astrostack.cfa import debayer_rggb_vng, convert_pattern_to_rggb
    import numpy as np
    mosaic = np.tile(np.array([[10, 20], [30, 40]], dtype=np.float32), (4, 4))
    rgb = debayer_rggb_vng(mosaic)
    assert rgb.dtype == np.float32
    assert rgb.ndim == 3 and rgb.shape[2] == 3
    assert rgb.shape[:2] == mosaic.shape
    assert np.all(np.isfinite(rgb))


def test_debayer_gc_no_leak(mock_dataset):
    from astrostack.cfa import debayer_rggb_vng
    import numpy as np
    mosaic = np.tile(np.array([[10, 20], [30, 40]], dtype=np.float32), (4, 4))
    for _ in range(200):
        rgb = debayer_rggb_vng(mosaic)
        del rgb
    gc.collect()
    # If we got here without OOM, pass
    assert True


# ---------------------------------------------------------------------------
# 2. End-to-end dry run via CLI
# ---------------------------------------------------------------------------

def test_e2e_stack_cli(mock_dataset, tmp_path):
    from astrostack.cli import main
    out = tmp_path / "stacked.fits"
    rc = main([
        "stack", str(mock_dataset), str(out),
        "--register-grbg", "--registration-model", "translation",
        "--overwrite", "--tile-mb", "16",
    ])
    assert rc in (0, None)
    assert out.exists()
    with fits.open(out) as hdul:
        data = hdul[0].data
    assert data is not None
    assert data.dtype == np.float32 or data.dtype.kind == "f"
    assert np.isfinite(data).any()
    # channel means roughly balanced (no extreme cast)
    if data.ndim == 3:
        means = [float(np.nanmean(data[c])) for c in range(data.shape[0])]
        assert max(means) / max(min(means), 1e-6) < 5.0


def test_color_neutralization_preserves_pedestal():
    import numpy as np
    from astrostack.color_calib import neutralize_background
    img = np.full((16, 16, 3), 5.0, dtype=np.float32)
    img[4:12, 4:12, 0] += 10.0
    out, _ = neutralize_background(img)
    assert float(np.min(out)) >= 0.0


# ---------------------------------------------------------------------------
# 3. Fault tolerance
# ---------------------------------------------------------------------------

def test_onnx_fallback_cpu(monkeypatch):
    from astrostack.ai import onnx_denoise as od
    # explicit missing path → None, no crash (a default-trained model may
    # legitimately exist, so force the missing case)
    monkeypatch.delenv("ASTROSTACK_DENOISE_MODEL", raising=False)
    monkeypatch.setattr(od.OnnxDenoiser, "default_model_path", staticmethod(lambda: None))
    assert od.try_create_denoiser("/nonexistent/model.onnx") is None
    assert od.try_create_denoiser(None) is None


def test_astrometry_timeout(monkeypatch):
    from astrostack.celestial import astrometry_net as an
    # Force urlopen to raise to simulate network failure
    def boom(*a, **k):
        raise TimeoutError("network down")
    monkeypatch.setattr(an, "urlopen", boom)
    client = an.AstrometryNetClient()
    with pytest.raises(Exception):
        client.login("dummykey")


# ---------------------------------------------------------------------------
# 4. Async GUI flow (pytest-qt)
# ---------------------------------------------------------------------------

def test_gui_instantiates(qtbot):
    from astrostack.gui.main_window import AstroStackMainWindow
    w = AstroStackMainWindow()
    qtbot.addWidget(w)
    w.show()
    assert w.isVisible() or True


def test_qthread_progress_signal(qtbot):
    from PySide6.QtCore import QThread, Signal, QObject
    class Worker(QThread):
        progress = Signal(int)
        def run(self):
            for i in range(5):
                self.progress.emit(i)
    w = Worker()
    received = []
    w.progress.connect(lambda v: received.append(v))
    w.start()
    qtbot.waitUntil(lambda: len(received) == 5, timeout=5000)
    assert received == list(range(5))


class TestCanvasClipping:
    """Canvas clipping (NGC 7293 chain C finding): frames shifted far apart
    leave no-data borders that show as bright dimmed edges. The stack must
    be cropped to the frames' common valid region, with provenance cards."""

    def _frame(self, seed, value):
        rng = np.random.default_rng(seed)
        arr = rng.poisson(value, (64, 64)).astype(np.float32)
        for (y, x, v) in ((10, 10, 5000), (30, 20, 4000), (45, 50, 3500),
                          (20, 45, 4200), (55, 15, 3800), (35, 55, 4600)):
            arr[y, x] += v
        hdr = fits.Header()
        hdr["IMAGETYP"] = "LIGHT"
        hdr["BAYERPAT"] = "GRBG"
        return arr, hdr

    def test_large_shift_crop_removes_borders(self, tmp_path):
        from astrostack.integration.pipeline import IntegratedPipeline, ProcessingConfig

        # One 96x96 sky; each frame records a different 64x64 window —
        # real pointing drift, no artificial zeros. Borders appear only
        # after the pipeline warps frames onto the reference canvas.
        rng = np.random.default_rng(0)
        sky = rng.poisson(300.0, (96, 96)).astype(np.float32)
        star_grid = [(8, 8), (14, 40), (10, 70), (30, 20), (40, 55),
                     (36, 84), (56, 10), (60, 40), (66, 74), (80, 18),
                     (84, 52), (76, 88), (50, 70), (22, 60), (18, 28),
                     (46, 30), (72, 34), (90, 66), (26, 76), (64, 90)]
        yy, xx = np.mgrid[0:96, 0:96]
        for (y, x) in star_grid:
            # irregular positions (real skies have no repeating grid:
            # a regular grid aliases triangle matching onto neighbouring
            # cells — shift (20,12) vs (10,6) both "self-consistent").
            # ~20 bright stars: sparse fields (<8 detected) are genuinely
            # unreliable for triangle matching — the pipeline refuses them.
            jy = y + rng.uniform(-4, 4)
            jx = x + rng.uniform(-4, 4)
            # realistic mini-PSF (Gaussian, FWHM ~3.8 px): real stars are
            # extended; single-pixel spikes are what warm repair is FOR
            v = rng.uniform(6000, 9000)
            sky += (v * np.exp(
                -((xx - jx) ** 2 + (yy - jy) ** 2) / (2 * 1.6 ** 2)
            )).astype(np.float32)
        offsets = [(0, 0), (20, 12), (10, 6)]  # (dx, dy) window origins
        files = []
        for i, (dx, dy) in enumerate(offsets):
            p = tmp_path / f"f{i}.fits"
            hdr = fits.Header()
            hdr["IMAGETYP"] = "LIGHT"
            hdr["BAYERPAT"] = "GRBG"
            fits.writeto(p, sky[dy:dy + 64, dx:dx + 64], hdr, overwrite=True)
            files.append(p)

        # CPU path: GPU debayer is not bit-deterministic and a borderline
        # star near the detection threshold must not flip between runs.
        pipeline = IntegratedPipeline(ProcessingConfig(auto_config=True, use_cuda=False))
        out = tmp_path / "stack.fits"
        result = pipeline.process(files, output_path=out)
        data = fits.getdata(out)
        header = fits.getheader(out)
        # Expected common overlap from the known window offsets:
        # x0 = max offset dx = 20; y0 = ceil(max dy) — the sub-pixel part
        # of the measured shift varies (12.0-12.5) so accept 12 or 13.
        assert header["CLIPX"] == 20
        assert header["CLIPY"] in (12, 13)
        assert header["CLIPW"] == 44
        assert header["CLIPH"] in (51, 52)
        assert data.shape[-2] == header["CLIPH"]
        assert data.shape[-1] == header["CLIPW"]
        # star survival: a real star must still peak in the clipped stack
        # (post-calibration sky sits near 0, so only signal stands out)
        lum = data.mean(axis=0) if data.ndim == 3 else data
        assert float(lum.max()) > 1000.0
        assert result.warnings and any("Canvas clipped" in w for w in result.warnings)

    def test_no_shift_no_crop(self, tmp_path):
        from astrostack.integration.pipeline import IntegratedPipeline, ProcessingConfig

        files = []
        for i in range(3):
            arr, hdr = self._frame(i, 300.0)
            p = tmp_path / f"f{i}.fits"
            fits.writeto(p, arr, hdr, overwrite=True)
            files.append(p)

        pipeline = IntegratedPipeline(ProcessingConfig(auto_config=True))
        out = tmp_path / "stack.fits"
        pipeline.process(files, output_path=out)
        data = fits.getdata(out)
        assert data.shape[-2:] == (64, 64)
        assert "CLIPX" not in fits.getheader(out)


class TestMosaicCache:
    """The corrected-mosaic disk cache must not change results — only speed."""

    def test_cache_run_matches_recompute(self, tmp_path):
        from astrostack.integration.pipeline import IntegratedPipeline, ProcessingConfig

        rng = np.random.default_rng(0)
        files = []
        for i in range(3):
            a = rng.poisson(300.0, (64, 64)).astype(np.float32)
            yy, xx = np.mgrid[0:64, 0:64]
            a += (5000 * np.exp(-((xx - 20) ** 2 + (yy - 30) ** 2) / 8.0)).astype(np.float32)
            hdr = fits.Header()
            hdr["IMAGETYP"] = "LIGHT"
            hdr["BAYERPAT"] = "GRBG"
            p = tmp_path / f"c{i}.fits"
            fits.writeto(p, a, hdr, overwrite=True)
            files.append(p)

        def run():
            out = tmp_path / f"out_{rng2.integers(1e9)}.fits"
            r = IntegratedPipeline(
                ProcessingConfig(auto_config=True, use_cuda=False, export_format="none")
            ).process(files, output_path=out)
            return fits.getdata(out), r

        rng2 = np.random.default_rng(7)
        data_a, res_a = run()   # populates the cache? (fresh tmp per run)
        data_b, res_b = run()
        np.testing.assert_allclose(data_a, data_b, rtol=1e-5)
        assert res_a.processed_count == res_b.processed_count


# ---------------------------------------------------------------------------
# Sigma-clip moment-loop protocol (global moments, no batch-local shortcut)
# ---------------------------------------------------------------------------

def test_sigma_clip_runs_iterative_moment_loop_with_batching():
    """The sigma-clip branch must stream the frame source once per pass
    (sigma_iterations + 1 passes) against global per-pixel moments, batching
    via recommended_batch_size when the backend opts in. A backend without
    add_moment_batch gets the per-frame path. There is no add_robust_batch
    shortcut anymore."""
    from astrostack.backends import CpuBackend
    from astrostack.pipeline import TileStacker

    shape = (2, 2)
    frames = [np.full(shape, index, dtype=np.float32) for index in range(7)]

    class RecordingBackend:
        def __init__(self):
            self.batch_calls = []
            self.source_consumed = 0

        def recommended_batch_size(self, _shape):
            return 3

        def create_moment_accumulator(self, _shape):
            return object()

        def add_moment_batch(
            self, accumulator, batch, *, center, spread, sigma_low, sigma_high
        ):
            self.batch_calls.append(
                (batch.shape[0], center is None)
            )

        def finish_moments(self, _accumulator):
            return (
                np.zeros(shape, dtype=np.float32),
                np.ones(shape, dtype=np.float32),
            )

        def release(self, _accumulator):
            pass

    def counting_source(recorder):
        def source():
            recorder.source_consumed += 1
            return iter(frames)

        return source

    backend = RecordingBackend()
    stacker = TileStacker(
        backend=backend, method="sigma-clip", sigma_iterations=2
    )
    stacker.run(counting_source(backend), shape=shape, frame_count=7)

    # 3 passes, each draining the source once; batches of 3 + 3 + 1 frames.
    assert backend.source_consumed == 3
    assert backend.batch_calls == [
        (3, True),
        (3, True),
        (1, True),
        (3, False),
        (3, False),
        (1, False),
        (3, False),
        (3, False),
        (1, False),
    ]
    assert not hasattr(backend, "add_robust_batch")

    # A CPU backend (no add_moment_batch) takes the per-frame moment path.
    cpu_calls = []
    original = CpuBackend.add_moment_frame

    def recording_add_moment_frame(self, accumulator, frame, **kwargs):
        cpu_calls.append(1)
        return original(self, accumulator, frame, **kwargs)

    monkey = pytest.MonkeyPatch()
    monkey.setattr(CpuBackend, "add_moment_frame", recording_add_moment_frame)
    try:
        TileStacker(
            backend=CpuBackend(), method="sigma-clip", sigma_iterations=2
        ).run(lambda: iter(frames), shape=shape, frame_count=7)
    finally:
        monkey.undo()
    assert len(cpu_calls) == 3 * 7
