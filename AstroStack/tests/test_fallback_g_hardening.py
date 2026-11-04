"""Hardening tests for the three fallback gaps audited in acceptance_825.

G1 — drizzle tile OOM runs outside the halve-retry / CPU-fallback machinery
      (`fits_stack.py` band loop): force a `CudaOutOfMemoryError` from the
      drizzle tile path and assert the run completes via halving (and, on
      persistent failure, via the mid-run CPU fallback).
G2 — the registration GPU phase batch (`phase_translation_batch`) has no
      fallback: force a GPU failure there and assert registration falls back
      to the CPU translation path and the final stack matches a CPU-only run.
G3 — non-OOM GPU errors inside a band re-raise instead of falling back to
      CPU: force a plain `RuntimeError` from `add_frame` mid-band and assert
      the run completes on the CPU backend (`STACKDEV=CPU`) with output
      identical to a CPU-only run; programming errors still propagate.

The tests never need a real GPU: `create_backend` and the `CudaBackend`
type name inside `fits_stack` are monkeypatched to a CPU-backed stand-in, so
the fallback machinery is exercised hermetically.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.backends import CpuBackend, CudaOutOfMemoryError
import astrostack.fits_stack as fits_stack_module
from astrostack.fits_stack import stack_fits


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def _write_frame(path: Path, data: np.ndarray, bayer: str | None = "GRBG") -> None:
    # uint16 keeps `--reject-saturated` (integer-only) usable and covers the
    # synthetic scene range comfortably.
    hdu = fits.PrimaryHDU(
        data=np.clip(np.asarray(data), 0, 65535).astype(np.uint16)
    )
    if bayer is not None:
        hdu.header["BAYERPAT"] = bayer
    hdu.writeto(path)


def _make_scene(shape: tuple[int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    scene = 500.0 + 0.05 * xx + 0.03 * yy
    for fx, fy, amp in (
        (0.30, 0.35, 400.0),
        (0.65, 0.55, 300.0),
        (0.45, 0.80, 500.0),
    ):
        scene += amp * np.exp(
            -(
                (xx - fx * shape[1]) ** 2 + (yy - fy * shape[0]) ** 2
            )
            / (2.0 * 12.0**2)
        )
    scene += rng.normal(0.0, 5.0, size=shape)
    return scene.astype(np.float32)


def _make_grbg_mosaic(
    shape: tuple[int, int], seed: int, dx: float = 0.0, dy: float = 0.0
) -> np.ndarray:
    """Shift a float scene into a GRBG Bayer mosaic (scene-space offsets)."""
    import cv2

    sy, sx = shape
    padded = _make_scene((sy + 16, sx + 16), seed)
    m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    shifted = cv2.warpAffine(
        padded, m, (sx + 16, sy + 16), flags=cv2.INTER_LINEAR
    )
    mosaic = np.empty((sy, sx), dtype=np.float32)
    mosaic[0::2, 0::2] = shifted[8 : sy + 8 : 2, 8 : sx + 8 : 2]
    mosaic[0::2, 1::2] = shifted[8 : sy + 8 : 2, 9 : sx + 8 : 2]
    mosaic[1::2, 0::2] = shifted[9 : sy + 8 : 2, 8 : sx + 8 : 2]
    mosaic[1::2, 1::2] = shifted[9 : sy + 8 : 2, 9 : sx + 8 : 2]
    return mosaic


def _write_grbg_frames(tmp_path: Path, count: int, shape: tuple[int, int]) -> list[Path]:
    paths = []
    for i in range(count):
        dx = 1.5 * i if i else 0.0
        dy = -1.0 * i if i else 0.0
        p = tmp_path / f"frame_{i}.fits"
        _write_frame(p, _make_grbg_mosaic(shape, 1000 + i, dx=dx, dy=dy))
        paths.append(p)
    return paths


def _read_telemetry(tmp_path: Path) -> list[dict] | None:
    log = tmp_path / ".astrostack-telemetry.jsonl"
    if not log.is_file():
        return None
    records = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# CPU-backed stand-in for CudaBackend (no CuPy required)
# ---------------------------------------------------------------------------

class _FakeCudaBackend(CpuBackend):
    """A CpuBackend that also satisfies `isinstance(backend, CudaBackend)`.

    `fits_stack` only needs the backend's CPU-method surface for the paths
    these tests exercise; the fake type identity is enough to drive the GPU
    branches (`use_gpu`, fused-path gating, OOM fallback bookkeeping).
    """

    def __init__(self) -> None:
        CpuBackend.__init__(self)

    def available_memory(self) -> int:
        return 8 * 1024 * 1024 * 1024

    def recommended_batch_size(self, _shape: tuple[int, ...]) -> int:
        return 1

    def remap_rgb(self, rgb, map_x, map_y, *, valid=None):
        import cv2

        aligned = np.empty_like(rgb)
        for channel in range(3):
            aligned[..., channel] = cv2.remap(
                rgb[..., channel],
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        return aligned.astype(np.float32)


def _patch_fake_cuda_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_create_backend(name: str):
        if name == "cuda":
            return _FakeCudaBackend()
        return CpuBackend()

    monkeypatch.setattr(fits_stack_module, "create_backend", fake_create_backend)
    monkeypatch.setattr(fits_stack_module, "CudaBackend", _FakeCudaBackend)


# ---------------------------------------------------------------------------
# G1 — drizzle tile OOM
# ---------------------------------------------------------------------------

class TestDrizzleTileOomFallback:
    def _patch_drizzle_oom(
        self, monkeypatch: pytest.MonkeyPatch, fail_first_n: int
    ) -> dict:
        real_drizzle_tile = fits_stack_module._drizzle_tile
        state = {"calls": 0}

        def flaky_drizzle_tile(**kwargs):
            state["calls"] += 1
            if state["calls"] <= fail_first_n:
                raise CudaOutOfMemoryError("simulated drizzle tile OOM")
            return real_drizzle_tile(**kwargs)

        monkeypatch.setattr(
            fits_stack_module, "_drizzle_tile", flaky_drizzle_tile
        )
        return state

    def _run_drizzle_stack(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_first_n: int
    ) -> Path:
        paths = _write_grbg_frames(tmp_path, 3, (128, 128))
        out = tmp_path / "drizzle_stacked.fits"
        self._patch_drizzle_oom(monkeypatch, fail_first_n)
        _patch_fake_cuda_backend(monkeypatch)
        stack_fits(
            paths,
            out,
            device="cuda",
            register_grbg=True,
            drizzle=True,
            drizzle_scale=2.0,
            reject_saturated=True,
            tile_mb=8,
            overwrite=True,
        )
        return out

    def test_single_drizzle_oom_is_halved_and_retried(
        self, tmp_path, monkeypatch
    ):
        """One drizzle OOM must halve the row chunk and retry, not abort."""
        state = self._patch_drizzle_oom(monkeypatch, fail_first_n=1)
        _patch_fake_cuda_backend(monkeypatch)

        paths = _write_grbg_frames(tmp_path, 3, (128, 128))
        out = tmp_path / "drizzle_stacked.fits"
        stack_fits(
            paths,
            out,
            device="cuda",
            register_grbg=True,
            drizzle=True,
            reject_saturated=True,
            tile_mb=8,
            overwrite=True,
        )

        assert out.is_file(), "drizzle stack did not complete after one OOM"
        assert state["calls"] >= 2, "drizzle tile was not retried"
        data = fits.getdata(out)
        assert np.isfinite(data).mean() > 0.5, "drizzle output mostly non-finite"
        records = _read_telemetry(tmp_path)
        if records is not None:
            oom = [r for r in records if r.get("event") == "oom_fallback"]
            if oom:
                assert oom[0].get("attempt") == 1

    def test_persistent_drizzle_oom_falls_back_to_cpu(
        self, tmp_path, monkeypatch
    ):
        """Persistent drizzle OOM (past max halvings) degrades to CPU."""
        out = self._run_drizzle_stack(tmp_path, monkeypatch, fail_first_n=5)
        header = fits.getheader(out)
        assert header.get("STACKDEV") == "CPU", "STACKDEV should be CPU"
        data = fits.getdata(out)
        assert np.isfinite(data).mean() > 0.5, "drizzle output mostly non-finite"


# ---------------------------------------------------------------------------
# G2 — registration GPU phase batch failure
# ---------------------------------------------------------------------------

class TestRegistrationGpuFallback:
    def test_gpu_phase_registration_failure_falls_back_to_cpu(
        self, tmp_path, monkeypatch, capsys
    ):
        shape = (1440, 1440)  # >= 2_000_000 px so the GPU batch path engages
        paths = _write_grbg_frames(tmp_path, 3, shape)

        def fail_phase_batch(*_args, **_kwargs):
            raise RuntimeError("simulated cuFFT phase batch failure")

        monkeypatch.setattr(
            "astrostack.gpu.registration_gpu.phase_translation_batch",
            fail_phase_batch,
        )

        out_gpu = tmp_path / "gpu_fallback.fits"
        _patch_fake_cuda_backend(monkeypatch)
        stack_fits(
            paths,
            out_gpu,
            device="cuda",
            register_grbg=True,
            reject_saturated=True,
            tile_mb=64,
            overwrite=True,
        )

        out_cpu = tmp_path / "cpu_baseline.fits"
        stack_fits(
            paths,
            out_cpu,
            device="cpu",
            register_grbg=True,
            reject_saturated=True,
            tile_mb=64,
            overwrite=True,
        )

        err = capsys.readouterr().err
        assert "falling back to CPU registration" in err, err
        np.testing.assert_allclose(
            fits.getdata(out_gpu), fits.getdata(out_cpu), atol=1e-3, rtol=0
        )


# ---------------------------------------------------------------------------
# G3 — non-OOM GPU backend error inside a band
# ---------------------------------------------------------------------------

class TestNonOomGpuErrorFallback:
    def _grbg_paths(self, tmp_path: Path) -> list[Path]:
        return _write_grbg_frames(tmp_path, 4, (128, 128))

    def test_runtime_error_in_add_frame_falls_back_to_cpu(
        self, tmp_path, monkeypatch, capsys
    ):
        paths = self._grbg_paths(tmp_path)

        class FlakyBackend(_FakeCudaBackend):
            _raised = False

            def add_frame(self, accumulator, frame):
                if not FlakyBackend._raised:
                    FlakyBackend._raised = True
                    raise RuntimeError("simulated non-OOM CUDA kernel failure")
                return super().add_frame(accumulator, frame)

        def fake_create_backend(name: str):
            if name == "cuda":
                return FlakyBackend()
            return CpuBackend()

        monkeypatch.setattr(fits_stack_module, "create_backend", fake_create_backend)
        monkeypatch.setattr(fits_stack_module, "CudaBackend", FlakyBackend)

        out_gpu = tmp_path / "gpu_non_oom_fallback.fits"
        stack_fits(
            paths,
            out_gpu,
            device="cuda",
            register_grbg=True,
            tile_mb=8,
            overwrite=True,
        )

        out_cpu = tmp_path / "cpu_baseline.fits"
        stack_fits(
            paths,
            out_cpu,
            device="cpu",
            register_grbg=True,
            tile_mb=8,
            overwrite=True,
        )

        header = fits.getheader(out_gpu)
        assert header.get("STACKDEV") == "CPU", "STACKDEV should be CPU"
        err = capsys.readouterr().err
        assert "falling back to the CPU backend" in err, err
        np.testing.assert_allclose(
            fits.getdata(out_gpu), fits.getdata(out_cpu), atol=1e-3, rtol=0
        )
        records = _read_telemetry(tmp_path)
        if records is not None:
            events = [r for r in records if r.get("event") == "gpu_fallback"]
            assert events, "gpu_fallback telemetry event missing"

    def test_programming_error_still_propagates(
        self, tmp_path, monkeypatch
    ):
        paths = self._grbg_paths(tmp_path)

        class BadInputBackend(_FakeCudaBackend):
            def add_frame(self, accumulator, frame):
                raise ValueError("simulated invalid user input")

        def fake_create_backend(name: str):
            if name == "cuda":
                return BadInputBackend()
            return CpuBackend()

        monkeypatch.setattr(fits_stack_module, "create_backend", fake_create_backend)
        monkeypatch.setattr(fits_stack_module, "CudaBackend", BadInputBackend)

        out = tmp_path / "programming_error.fits"
        with pytest.raises(ValueError, match="simulated invalid user input"):
            stack_fits(
                paths,
                out,
                device="cuda",
                register_grbg=True,
                tile_mb=8,
                overwrite=True,
            )
        assert not out.is_file()
