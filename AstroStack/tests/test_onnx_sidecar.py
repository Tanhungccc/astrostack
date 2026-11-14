"""S8 — denoise normalisation must come from a readable sidecar, never a guess."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import astrostack.ai.onnx_denoise as onnx_denoise
from astrostack.ai.onnx_denoise import normalisation_from_sidecar
from astrostack.errors import StackError


def _model(tmp_path: Path) -> Path:
    model = tmp_path / "alcyone.onnx"
    model.write_bytes(b"not a real model")
    return model


def test_missing_sidecar_raises(tmp_path) -> None:
    with pytest.raises(StackError, match="sidecar missing"):
        normalisation_from_sidecar(_model(tmp_path))


def test_corrupt_sidecar_raises(tmp_path) -> None:
    model = _model(tmp_path)
    model.with_suffix(".json").write_text("{not json", encoding="utf-8")
    with pytest.raises(StackError, match="unreadable"):
        normalisation_from_sidecar(model)


def test_sigma_contract_is_read(tmp_path) -> None:
    model = _model(tmp_path)
    model.with_suffix(".json").write_text(json.dumps({"sigma_ref": 4.0}), encoding="utf-8")
    assert normalisation_from_sidecar(model) == ("sigma", 4.0)


def test_legacy_scale_contract_is_read(tmp_path) -> None:
    model = _model(tmp_path)
    model.with_suffix(".json").write_text(json.dumps({"scale": 65535.0}), encoding="utf-8")
    assert normalisation_from_sidecar(model) == ("scale", 65535.0)


def test_declared_sigma_without_value_raises(tmp_path) -> None:
    model = _model(tmp_path)
    model.with_suffix(".json").write_text(
        json.dumps({"normalisation": "sigma"}), encoding="utf-8"
    )
    with pytest.raises(StackError, match="non-numeric"):
        normalisation_from_sidecar(model)


def test_zero_normalisation_raises(tmp_path) -> None:
    model = _model(tmp_path)
    model.with_suffix(".json").write_text(json.dumps({"sigma_ref": 0.0}), encoding="utf-8")
    with pytest.raises(StackError, match="must be > 0"):
        normalisation_from_sidecar(model)


def test_path_is_imported_in_onnx_module() -> None:
    # The DLL-dir block used Path without importing it; the NameError was
    # swallowed by `except Exception: pass` (S8 audit).
    assert "Path" in vars(onnx_denoise)
