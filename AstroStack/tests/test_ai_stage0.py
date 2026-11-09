"""Stage-0 AI health gates: loud failures instead of silent degradations.

Covers card 55 §10 + research wave 2 (silent-bug harness must-have):
- ``try_create_denoiser`` must RAISE when a model exists but cannot load
  (it used to swallow every exception and return None -> the pipeline
  silently fell back to NL-means / the GUI reported "model not found").
- CUDA provider is enforced: no silent GPU->CPU fallback.
- ``train_n2v`` rejects mono/2D stacks loudly (was a broadcast crash) and
  records non-finite replacement in the sidecar.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from astrostack.ai import onnx_denoise as od
from astrostack.ai.n2v import train_n2v
from astrostack.errors import StackError


def _write_fits(path: Path, data: np.ndarray) -> Path:
    fits.PrimaryHDU(data=data).writeto(path, overwrite=True)
    return path


class _FakeSession:
    """Minimal ORT session stub: providers only (no inference in tests)."""

    def __init__(self, providers):
        self._providers = providers

    def get_providers(self):
        return list(self._providers)

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def get_outputs(self):
        return [SimpleNamespace(name="output")]


def test_try_create_denoiser_no_model_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(od.OnnxDenoiser, "default_model_path",
                       staticmethod(lambda: None))
    assert od.try_create_denoiser(str(tmp_path / "missing.onnx")) is None


def test_try_create_denoiser_model_without_ort_raises(tmp_path, monkeypatch):
    model = _write_fits(tmp_path / "m.onnx", np.zeros((4, 4), dtype=np.uint8))
    monkeypatch.setattr(od, "_ORT_AVAILABLE", False)
    with pytest.raises(StackError, match="onnxruntime"):
        od.try_create_denoiser(str(model))


def test_try_create_denoiser_load_failure_raises_loud(tmp_path, monkeypatch):
    model = _write_fits(tmp_path / "bad.onnx", np.zeros((4, 4), dtype=np.uint8))

    def _boom(*a, **k):  # pragma: no cover - only the raise path matters
        raise RuntimeError("simulated session failure")

    monkeypatch.setattr(od.OnnxDenoiser, "__init__", _boom)
    with pytest.raises(StackError, match="Failed to load"):
        od.try_create_denoiser(str(model))


def test_cuda_provider_enforced_no_silent_cpu(tmp_path, monkeypatch):
    model = _write_fits(tmp_path / "m.onnx", np.zeros((4, 4), dtype=np.uint8))
    monkeypatch.setattr(od, "_ORT_AVAILABLE", True)
    monkeypatch.setattr(
        od.ort, "InferenceSession",
        lambda *a, **k: _FakeSession(["CPUExecutionProvider"]),
    )
    with pytest.raises(StackError, match="CUDAExecutionProvider"):
        od.OnnxDenoiser(str(model), use_gpu=True)


def test_train_n2v_rejects_mono_stack(tmp_path):
    mono = _write_fits(tmp_path / "mono.fits", np.zeros((32, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="RGB"):
        train_n2v(mono, out_path=tmp_path / "out.onnx", iterations=2,
                  batch=2, crop=16, seed=0)


def test_train_n2v_sidecar_records_scale_and_nonfinite(tmp_path):
    rgb = np.full((3, 32, 32), 1000.0, dtype=np.float32)
    rgb[0, 5, 5] = np.nan
    rgb[1, 6, 6] = np.inf
    stack = _write_fits(tmp_path / "rgb.fits", rgb)
    out = tmp_path / "model.onnx"
    train_n2v(stack, out_path=out, iterations=2, batch=2, crop=16, seed=0)
    assert out.exists()
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["non_finite_replaced"] == 2
    assert meta["scale"] > 0
    assert meta["source"] == str(stack)
    assert meta["opset"] == 17
