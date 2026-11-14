"""P5: device-side phase batch and the overlapping batch reader.

Two contracts pinned here:

1. ``phase_translation_batch_device`` must return exactly what the host entry
   point returns for the same moving batch — it is the same arithmetic with
   the D2H/H2D round trip removed, so any difference is a bug.
2. ``_prefetched_batches`` must yield every batch once, in order, with the
   right slice of paths — the reader thread must never reorder or drop work.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from astrostack.stacking.fused_gpu import _prefetched_batches


def _cuda_usable_or_skip() -> None:
    if importlib.util.find_spec("cupy") is None:
        pytest.skip("CuPy is not installed.")
    try:
        from astrostack.backends import BackendError, CudaBackend

        CudaBackend()
    except BackendError as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"CUDA backend unavailable: {exc}")


def test_prefetched_batches_yields_every_path_in_order(monkeypatch, tmp_path):
    import astrostack.stacking.fused_gpu as fused

    monkeypatch.setattr(
        fused,
        "_read_batch",
        lambda batch: [np.zeros((2, 2), dtype=np.float32) for _ in batch],
    )
    paths = [tmp_path / f"f{i:03d}.fits" for i in range(7)]
    seen: list[tuple[int, int]] = []
    for start, chunk, raw in _prefetched_batches(paths, 3):
        seen.append((start, len(chunk)))
        assert chunk == paths[start:start + 3]
        assert len(raw) == len(chunk)
    assert seen == [(0, 3), (3, 3), (6, 1)]


def test_prefetched_batches_reads_through_the_given_reader(monkeypatch, tmp_path):
    import astrostack.stacking.fused_gpu as fused

    calls: list[list] = []

    def fake_read(batch):
        calls.append(list(batch))
        return [np.zeros((2, 2), dtype=np.float32) for _ in batch]

    monkeypatch.setattr(fused, "_read_batch", fake_read)
    paths = [tmp_path / f"f{i}.fits" for i in range(5)]
    batches = [(start, raw) for start, _chunk, raw in fused._prefetched_batches(paths, 2)]
    assert [start for start, _ in batches] == [0, 2, 4]
    assert len(calls) == 3
    assert sum(len(raw) for _start, raw in batches) == 5


def test_device_phase_matches_host_phase():
    _cuda_usable_or_skip()
    import cupy as cp

    from astrostack.gpu.registration_gpu import (
        phase_translation_batch,
        phase_translation_batch_device,
        prepare_phase_reference,
    )

    rng = np.random.default_rng(20261111)
    reference = rng.normal(0.0, 1.0, (96, 96)).astype(np.float32)
    star = np.zeros((96, 96), dtype=np.float32)
    star[40:44, 40:44] = 50.0
    moving = [
        np.roll(star, (dy, dx), axis=(0, 1)).astype(np.float32)
        for dx, dy in ((1, 0), (0, 2), (-3, 1))
    ]
    prepared = prepare_phase_reference(cp, reference)

    host = phase_translation_batch(
        reference, moving, prepared_reference=prepared
    )
    device = phase_translation_batch_device(
        cp.asarray(np.stack(moving, axis=0)), prepared_reference=prepared
    )

    assert len(device) == len(host)
    for (hdx, hdy, hresp), (ddx, ddy, dresp) in zip(host, device):
        assert float(ddx) == pytest.approx(float(hdx), abs=1e-6)
        assert float(ddy) == pytest.approx(float(hdy), abs=1e-6)
        assert float(dresp) == pytest.approx(float(hresp), rel=1e-6)
