"""Loud-fallback contracts (S9, S10, S12).

* S9 — ``_OptWMeanTileCombiner`` must never swap the CUDA kernel for the
  host winsorized path without a stderr line + telemetry event.
* S10 — ``_telemetry`` must keep its "never fail the run" contract but the
  first write failure has to be visible (and counted).
* S12 — a degenerate registration affine must raise instead of silently
  dropping rotation/scale, and resampling fallbacks log once.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from astrostack.errors import StackError
from astrostack.fits_stack import BackendError, _OptWMeanTileCombiner


class _FailingOptWMeanBackend:
    """Backend whose device kernel fails (OOM / driver reset)."""

    def __init__(self) -> None:
        self.calls = 0

    def opt_wmean_combine(self, flat, **kwargs):
        self.calls += 1
        raise BackendError("simulated device loss")


def _frames(seed: int = 3, n: int = 5, h: int = 16, w: int = 24) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(1000.0, 20.0, size=(h, w)).astype(np.float32)
    return (base[None] + rng.normal(0.0, 4.0, size=(n, h, w))).astype(np.float32)


def _run(combiner: _OptWMeanTileCombiner, frames: np.ndarray) -> np.ndarray:
    return combiner.run(
        lambda: iter(frames), shape=frames.shape[1:], frame_count=len(frames)
    )


def test_optwmean_gpu_failure_is_loud_and_result_matches_host(
    tmp_path, capsys
) -> None:
    frames = _frames()
    backend = _FailingOptWMeanBackend()
    combiner = _OptWMeanTileCombiner(
        gain=1.0,
        bias=0.0,
        read_noise=0.0,
        kappa=4.0,
        backend=backend,
        telemetry_path=tmp_path / "out.fits",
    )

    out = _run(combiner, frames)
    reference = _run(
        _OptWMeanTileCombiner(gain=1.0, bias=0.0, read_noise=0.0, kappa=4.0),
        frames,
    )

    np.testing.assert_allclose(out, reference, rtol=0, atol=0)
    assert backend.calls == 1
    err = capsys.readouterr().err
    assert "opt_wmean GPU combine failed" in err

    records = [
        json.loads(line)
        for line in (tmp_path / ".astrostack-telemetry.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    events = [r for r in records if r.get("event") == "opt_wmean_cpu_fallback"]
    assert len(events) == 1
    assert "simulated device loss" in events[0]["reason"]


def test_optwmean_fallback_warns_once_for_reused_combiner(tmp_path, capsys) -> None:
    frames = _frames()
    combiner = _OptWMeanTileCombiner(
        gain=1.0,
        bias=0.0,
        read_noise=0.0,
        kappa=4.0,
        backend=_FailingOptWMeanBackend(),
        telemetry_path=tmp_path / "out.fits",
    )
    _run(combiner, frames)
    _run(combiner, frames)

    err = capsys.readouterr().err
    assert err.count("opt_wmean GPU combine failed") == 1


def test_fits_stack_telemetry_write_failure_warns_once(
    tmp_path, capsys, monkeypatch
) -> None:
    import astrostack.fits_stack as module

    monkeypatch.setattr(module, "_TELEMETRY_WARNING_EMITTED", False)
    monkeypatch.setattr(module, "_TELEMETRY_WRITE_FAILURES", 0)
    unreachable = tmp_path / "no-such-dir" / "out.fits"

    module._telemetry({"event": "first"}, unreachable)
    module._telemetry({"event": "second"}, unreachable)

    err = capsys.readouterr().err
    assert err.count("telemetry disabled") == 1
    assert module._TELEMETRY_WRITE_FAILURES == 2


def test_postprocess_telemetry_write_failure_warns_once(
    tmp_path, capsys, monkeypatch
) -> None:
    import astrostack.postprocess as module

    monkeypatch.setattr(module, "_TELEMETRY_WARNING_EMITTED", False)
    monkeypatch.setattr(module, "_TELEMETRY_WRITE_FAILURES", 0)
    unreachable = tmp_path / "no-such-dir" / "out.fits"

    module._telemetry({"event": "first"}, unreachable)
    module._telemetry({"event": "second"}, unreachable)

    err = capsys.readouterr().err
    assert err.count("telemetry disabled") == 1
    assert module._TELEMETRY_WRITE_FAILURES == 2


def test_unlink_best_effort_reports_stale_sidecar(tmp_path, capsys) -> None:
    from astrostack.fits_stack import _unlink_best_effort

    _unlink_best_effort(tmp_path / "missing.fits", label="checkpoint state")
    assert capsys.readouterr().err == ""

    locked = tmp_path / "locked"
    locked.mkdir()
    _unlink_best_effort(locked, label="checkpoint state")
    err = capsys.readouterr().err
    assert "could not remove checkpoint state" in err
    assert "later --resume run may read this stale file" in err


def test_protected_mask_rejects_channels_last_stack() -> None:
    from astrostack.sentinel import build_protected_mask

    channels_first = np.ones((3, 32, 32), dtype=np.float32)
    assert build_protected_mask(channels_first).shape == (32, 32)

    with pytest.raises(StackError, match="channels-first"):
        build_protected_mask(np.ones((32, 32, 3), dtype=np.float32))


def test_frame_normalization_handles_both_rgb_layouts() -> None:
    from astrostack.fits_stack import _apply_frame_normalization

    locations = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], np.float32)
    scales = np.ones((2, 3), np.float32)
    expected = np.array([-1.0, -2.0, -3.0], np.float32)

    channels_last = np.zeros((4, 4, 3), np.float32)
    out_last = list(
        _apply_frame_normalization(
            iter([channels_last, channels_last]), locations, scales, "add"
        )
    )[1]
    np.testing.assert_allclose(out_last[0, 0], expected)
    assert out_last.shape == channels_last.shape

    channels_first = np.zeros((3, 4, 4), np.float32)
    out_first = list(
        _apply_frame_normalization(
            iter([channels_first, channels_first]), locations, scales, "add"
        )
    )[1]
    np.testing.assert_allclose(out_first[:, 0, 0], expected)


def test_disk_errors_are_not_backend_failures() -> None:
    from astrostack.fits_stack import _is_programming_error

    assert _is_programming_error(OSError("disk full"))
    assert not _is_programming_error(RuntimeError("device lost"))


def test_degenerate_affine_raises_instead_of_translation_only() -> None:
    from astrostack.registration.pipeline import _apply_affine

    image = np.zeros((16, 16), dtype=np.float32)
    matrix = np.array(
        [[0.2, 0.0, 3.0], [0.0, 0.2, -2.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    with pytest.raises(StackError, match="Degenerate registration affine"):
        _apply_affine(image, matrix)


def test_fast_translate_failure_logs_once_and_still_warps(
    monkeypatch, caplog
) -> None:
    import astrostack.gpu.registration_gpu as fast_module
    import astrostack.registration.pipeline as reg

    monkeypatch.setattr(reg, "_WARNED_KEYS", set())

    def _boom(img, dx, dy):  # noqa: ANN001 - test double
        raise RuntimeError("kernel died")

    monkeypatch.setattr(fast_module, "translate_image", _boom)

    image = np.zeros((32, 32), dtype=np.float32)
    image[10, 12] = 5000.0

    with caplog.at_level(logging.WARNING, logger=reg.__name__):
        first = reg._translate_image(image, 1.5, -0.5)
        second = reg._translate_image(image, 1.5, -0.5)

    assert np.isfinite(first).all()
    np.testing.assert_allclose(first, second)
    # Content moved by +(dx, dy): the bright pixel is near (9.5, 13.5).
    peak = np.unravel_index(np.argmax(first), first.shape)
    assert abs(peak[0] - 9.5) <= 1 and abs(peak[1] - 13.5) <= 1
    messages = [r.getMessage() for r in caplog.records if "Fast translate failed" in r.getMessage()]
    assert len(messages) == 1
