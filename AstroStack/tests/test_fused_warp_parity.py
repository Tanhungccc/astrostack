"""PR1 fused warp parity gates (card 39 §4.1).

Freezes the master warp contract ``keys-cubic-a=-0.75`` (== cv2.INTER_CUBIC,
cv2 5.0.0-measured) across the stacking pipeline:

- the NVRTC ``RawModule`` warp kernel vs the host ``cv2.remap`` two-remap
  reference chain (values rel <= 1e-5; NaN/out-of-bounds map bit-identical;
  ``den > 0`` mask identical; integer shifts exact; run-twice bitwise),
- the device accumulation twins (``add_frame_batch_device`` /
  ``add_moment_batch_device`` / ``opt_wmean_combine_device``) bitwise vs
  their host-fed twins on identical data,
- a 5-frame >= 2 MP mini-stack through the wired semi-fused device band vs
  the CPU ``cv2.remap`` stack,
- the loud fallback: a forced NVRTC failure must surface
  ``reason="nvrtc_compile_failed"`` telemetry and still stack via the host
  path.

GPU discipline: every GPU test self-skips when nvidia-smi reports a busy GPU
(compute processes or utilization >= 5%) so concurrent agents never contend;
without CuPy the GPU tests skip (the CPU contract test still runs).
``ASTROSTACK_CUDA_BATCH`` is pinned in-process (R07) so the accumulate
groupings are deterministic.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.backends import CudaBackend
from astrostack.fits_stack import _OptWMeanTileCombiner, stack_fits
from astrostack.gpu import gpu_available
from astrostack.gpu.warp_kernels import KEYS_GOLDEN_TAPS, _keys_cubic_taps
from tests.synth import frames as fx

requires_gpu = pytest.mark.skipif(
    not gpu_available(), reason="CUDA/CuPy unavailable"
)


def gpu_idle() -> tuple[bool, str]:
    """(idle, reason): no foreign compute apps and utilization < 5% (R16)."""
    own_pid = os.getpid()
    try:
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        compute = [
            line.strip() for line in apps.stdout.splitlines()
            if line.strip() and line.strip().split(",")[0].strip() != str(own_pid)
        ]
        if compute:
            return False, f"GPU compute processes active: {compute}"
        util = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
        text = util.stdout.strip().splitlines()
        if not text:
            return False, "nvidia-smi utilization query returned no data"
        if int(text[0].strip().rstrip("%")) >= 5:
            return False, f"GPU utilization {text[0]} >= 5%"
        return True, ""
    except Exception as exc:
        return False, f"nvidia-smi unavailable ({exc})"


def skip_if_gpu_busy() -> None:
    idle, reason = gpu_idle()
    if not idle:
        pytest.skip(f"GPU busy ({reason}) — GPU section UNTESTED")


@pytest.fixture(autouse=True)
def _pin_cuda_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASTROSTACK_CUDA_BATCH", "8")  # R07 pin


@pytest.fixture(scope="module")
def cuda_backend():
    skip_if_gpu_busy()
    return CudaBackend()


@pytest.fixture(scope="module")
def warp_source() -> np.ndarray:
    """96x64x3 gradient + Gaussian stars + a calibration-style NaN block."""
    hs, ws = 96, 64
    y, x = np.mgrid[0:hs, 0:ws]
    src = (
        500.0
        + 3.0 * x[None, :, :] * np.ones((3, hs, ws))
        + 2.0 * y[None, :, :] * np.ones((3, hs, ws))
        + 1000.0 * np.exp(-0.5 * ((x - 30.0) ** 2 + (y - 25.0) ** 2) / 9.0)
        + 800.0 * np.exp(-0.5 * ((x - 48.0) ** 2 + (y - 70.0) ** 2) / 4.0)
    )
    src = src.transpose(1, 2, 0).astype(np.float32)
    src[40:52, 20:32] = np.nan  # rectangular NaN block (all channels)
    return np.ascontiguousarray(src)


def _host_cv2_reference(
    frame: np.ndarray,
    acoeffs_row: np.ndarray,
    *,
    x_start: int,
    y_start: int,
    off_x: int,
    off_y: int,
    out_shape: tuple[int, int],
) -> np.ndarray:
    """The C3 reference chain: host maps + cv2 two-remap + valid mask."""
    import cv2

    ho, wo = out_shape
    output_x, output_y = np.meshgrid(
        np.arange(x_start, x_start + wo, dtype=np.float32),
        np.arange(y_start, y_start + ho, dtype=np.float32),
    )
    map_x = (
        acoeffs_row[0] * output_x + acoeffs_row[1] * output_y
        + acoeffs_row[2] - np.float32(off_x)
    )
    map_y = (
        acoeffs_row[3] * output_x + acoeffs_row[4] * output_y
        + acoeffs_row[5] - np.float32(off_y)
    )
    finite = np.isfinite(frame)
    ref = np.empty((ho, wo, 3), dtype=np.float32)
    for channel in range(3):
        values = np.where(finite[:, :, channel], frame[:, :, channel], 0.0)
        numerator = cv2.remap(
            values, map_x, map_y, interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        weights = cv2.remap(
            finite[:, :, channel].astype(np.float32), map_x, map_y,
            interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        ref[:, :, channel] = np.where(
            weights > 0, numerator / np.where(weights > 0, weights, 1), np.nan
        )
    valid = (
        (map_x >= 0) & (map_x <= frame.shape[1] - 1)
        & (map_y >= 0) & (map_y <= frame.shape[0] - 1)
    )
    ref[~valid] = np.nan
    return ref


def _warp_rows(shifts: list[tuple[float, float]]) -> np.ndarray:
    """(F, 8) acoeffs rows: u = x + dx, v = y + dy, no dither."""
    rows = np.zeros((len(shifts), 8), dtype=np.float32)
    for index, (dx, dy) in enumerate(shifts):
        rows[index, 0] = 1.0
        rows[index, 2] = np.float32(dx)
        rows[index, 4] = 1.0
        rows[index, 5] = np.float32(dy)
    return rows


# ---------------------------------------------------------------------------
# 1. Contract freeze (CPU)
# ---------------------------------------------------------------------------

def test_warp_contract_keys_golden_taps() -> None:
    """Frozen Keys a=-0.75 taps: golden values, sum 1.0, t=0 identity (§1.1)."""
    for t, expected in KEYS_GOLDEN_TAPS.items():
        taps = _keys_cubic_taps(t)
        np.testing.assert_allclose(taps, expected, atol=1e-9, rtol=0)
        assert sum(taps) == pytest.approx(1.0, abs=1e-12)
    assert _keys_cubic_taps(0.0) == (0.0, 1.0, 0.0, 0.0)  # exact identity
    # cv2-version guard (§1.2): live unit-delta probe must still agree with
    # the formula at every probed t including non-dyadic 0.37 (older cv2
    # 4.x generic paths quantize t to 1/32 and will fail here loudly).
    import cv2

    img = np.zeros((48, 48), dtype=np.float32)
    centre = 24
    img[centre, centre] = 1.0
    for t in (0.25, 0.50, 0.75, 0.37):
        # Card 39 §1.2 probe: map_x[y, x] = x - t; the impulse at source
        # column `centre` appears in the output row at columns
        # centre..centre+3 with weights (W(t+1), W(t), W(1-t), W(2-t)).
        map_x = np.tile(
            (np.arange(48, dtype=np.float32) - np.float32(t))[None, :],
            (48, 1),
        )
        map_y = np.tile(
            np.arange(48, dtype=np.float32)[:, None], (1, 48)
        )
        row = cv2.remap(
            img, map_x, map_y, interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )[centre, centre - 1: centre + 3]
        np.testing.assert_allclose(
            row, _keys_cubic_taps(t), atol=2e-6, rtol=0,
            err_msg=(
                f"cv2 {cv2.__version__} INTER_CUBIC taps diverge from Keys "
                f"a=-0.75 at t={t} — re-run the card 39 §1.2 probe"
            ),
        )


# ---------------------------------------------------------------------------
# 2-5. Kernel vs cv2 (GPU)
# ---------------------------------------------------------------------------

@requires_gpu
def test_warp_kernel_matches_cv2_subpixel_grid(cuda_backend, warp_source):
    """Per-frame values rel <= 1e-5 and NaN/oob map bit-identical (§4.1)."""
    import cupy as cp

    shifts = [(dx, dy) for dx in (0.25, 0.5, 0.75, 0.37) for dy in (0.0, 0.5)]
    src_dev = cp.asarray(
        np.repeat(warp_source[None], len(shifts), axis=0)
    )
    out_dev = cuda_backend.warp_device_batch(
        src_dev, _warp_rows(shifts), out_shape=(64, 48),
        x_start=16, y_start=16, off_x=0, off_y=0,
    )
    out = cp.asnumpy(out_dev)
    for index, (dx, dy) in enumerate(shifts):
        ref = _host_cv2_reference(
            warp_source,
            _warp_rows([shifts[index]])[0, :6],
            x_start=16, y_start=16, off_x=0, off_y=0, out_shape=(64, 48),
        )
        got = out[index]
        np.testing.assert_array_equal(
            np.isnan(got), np.isnan(ref),
            err_msg=f"NaN/oob map differs at shift {(dx, dy)}",
        )
        both = np.isfinite(got) & np.isfinite(ref)
        rel = np.abs(got[both] - ref[both]) / np.maximum(np.abs(ref[both]), 1e-9)
        assert float(rel.max()) <= 1e-5, f"shift {(dx, dy)}: rel={rel.max()}"


@requires_gpu
def test_warp_kernel_nan_block_and_border_parity(cuda_backend, warp_source):
    """Finite-mask num/den parity + per-tap border + den>0 rule (§1.2/§5.5)."""
    import cupy as cp

    rows = _warp_rows([(0.5, 0.5)])
    out = cp.asnumpy(
        cuda_backend.warp_device_batch(
            cp.asarray(warp_source[None]), rows, out_shape=(64, 48),
            x_start=16, y_start=16, off_x=0, off_y=0,
        )
    )[0]
    ref = _host_cv2_reference(
        warp_source, rows[0, :6], x_start=16, y_start=16, off_x=0, off_y=0,
        out_shape=(64, 48),
    )
    np.testing.assert_array_equal(np.isnan(out), np.isnan(ref))
    both = np.isfinite(out) & np.isfinite(ref)
    rel = np.abs(out[both] - ref[both]) / np.maximum(np.abs(ref[both]), 1e-9)
    assert float(rel.max()) <= 1e-5

    # Border semantics (per-tap BORDER_CONSTANT): ramp source, u = x + 0.5
    # with one tap out-of-image.  The raw numerator is the measured
    # 1.09375 = W(1.5) + W(0.5) + W(0.5); the two-remap chain (and the
    # kernel) report num/den, i.e. the weighted column mean
    # (0*W(0.5) + 1*W(0.5) + 2*W(1.5)) / 1.09375.
    ramp = np.tile(
        np.arange(16, dtype=np.float32)[None, :, None], (16, 1, 3)
    )
    ramp_rows = _warp_rows([(0.0, 0.0)])
    ramp_rows[0, 2] = 0.5  # u = x + 0.5
    out_ramp = cp.asnumpy(
        cuda_backend.warp_device_batch(
            cp.asarray(ramp[None]), ramp_rows, out_shape=(8, 8),
            x_start=0, y_start=0, off_x=0, off_y=0,
        )
    )[0]
    w15, w05 = _keys_cubic_taps(0.5)[0], _keys_cubic_taps(0.5)[1]
    expected_edge = (1.0 * w05 + 2.0 * w15) / (2.0 * w05 + w15)
    np.testing.assert_allclose(
        out_ramp[0, 0], np.float32(expected_edge), rtol=1e-6, atol=1e-6
    )
    # Interior u (all four taps in image): flux-conserving exact copy.
    np.testing.assert_allclose(out_ramp[0, 4], np.float32(4.5), rtol=1e-6)
    # Centre out-of-bounds (u = -0.5) -> NaN from the pipeline valid rule.
    ramp_rows[0, 2] = -0.5
    out_oob = cp.asnumpy(
        cuda_backend.warp_device_batch(
            cp.asarray(ramp[None]), ramp_rows, out_shape=(8, 8),
            x_start=0, y_start=0, off_x=0, off_y=0,
        )
    )[0]
    assert bool(np.isnan(out_oob[:, 0]).all())

    # Degenerate isolated-valid pixels: mask {1,0,0,1} at t=0.5 gives
    # den = -0.1875 <= 0 -> NaN (den > 0 test, not != 0).
    mask_src = np.full((8, 8, 3), np.nan, dtype=np.float32)
    mask_src[4, 0] = 10.0
    mask_src[4, 3] = 20.0
    deg_rows = _warp_rows([(0.0, 0.0)])
    deg_rows[0, 2] = 1.5  # taps at cols 0..3; middle two NaN
    out_deg = cp.asnumpy(
        cuda_backend.warp_device_batch(
            cp.asarray(mask_src[None]), deg_rows, out_shape=(8, 8),
            x_start=0, y_start=0, off_x=0, off_y=0,
        )
    )[0]
    # out x=0 -> u=1.5, taps at source cols 0..3 (middle two NaN):
    # den = W(1.5) + W(1.5) = -0.1875 <= 0 -> NaN on all channels.
    assert bool(np.isnan(out_deg[0, 0]).all()), "den<=0 must stay NaN"


@requires_gpu
def test_warp_kernel_run_twice_bitwise_pinned_batch(cuda_backend, warp_source):
    """Two identical launches are bitwise-identical (same device, R07 pin)."""
    import cupy as cp

    rows = _warp_rows([(0.37, -0.25), (0.5, 0.75)])
    src_dev = cp.asarray(np.repeat(warp_source[None], 2, axis=0))
    first = cp.asnumpy(
        cuda_backend.warp_device_batch(
            src_dev, rows, out_shape=(64, 48),
            x_start=8, y_start=8, off_x=2, off_y=2,
        )
    )
    second = cp.asnumpy(
        cuda_backend.warp_device_batch(
            src_dev, rows, out_shape=(64, 48),
            x_start=8, y_start=8, off_x=2, off_y=2,
        )
    )
    assert first.tobytes() == second.tobytes()


@requires_gpu
def test_warp_kernel_identity_integer_shift(cuda_backend, warp_source):
    """t=0 taps {0,1,0,0}: integer shifts copy the source exactly (§5.4)."""
    import cupy as cp

    rows = _warp_rows([(0.0, 0.0), (3.0, -5.0)])
    src_dev = cp.asarray(np.repeat(warp_source[None], 2, axis=0))
    out = cp.asnumpy(
        cuda_backend.warp_device_batch(
            src_dev, rows, out_shape=(64, 48),
            x_start=10, y_start=12, off_x=4, off_y=4,
        )
    )
    # out[y, x] = src[y + y_start + dy - off_y, x + x_start + dx - off_x]
    np.testing.assert_array_equal(out[0], warp_source[8:72, 6:54])
    np.testing.assert_array_equal(out[1], warp_source[3:67, 9:57])


# ---------------------------------------------------------------------------
# 6-7. Device accumulate twins (GPU)
# ---------------------------------------------------------------------------

@requires_gpu
def test_streaming_moment_batch_device_parity(cuda_backend):
    """Device batch accumulation is bitwise vs the host-fed twin (§4.1)."""
    import cupy as cp

    rng = np.random.default_rng(11)
    frames = rng.normal(800.0, 20.0, (6, 32, 48, 3)).astype(np.float32)
    frames[2, 7, 9] = np.nan
    center = rng.normal(800.0, 1.0, (32, 48, 3)).astype(np.float32)
    spread = np.full((32, 48, 3), 25.0, dtype=np.float32)
    frames_dev = cp.asarray(frames)

    for kwargs in (
        {"center": None, "spread": None, "sigma_low": 3.0, "sigma_high": 3.0},
        {"center": center, "spread": spread, "sigma_low": 3.0, "sigma_high": 3.0},
    ):
        host_acc = cuda_backend.create_moment_accumulator((32, 48, 3))
        cuda_backend.add_moment_batch(host_acc, frames, **kwargs)
        dev_acc = cuda_backend.create_moment_accumulator((32, 48, 3))
        cuda_backend.add_moment_batch_device(dev_acc, frames_dev, **kwargs)
        for host_arr, dev_arr in zip(host_acc, dev_acc):
            np.testing.assert_array_equal(
                cp.asnumpy(dev_arr), cp.asnumpy(host_arr)
            )

    mean_acc = cuda_backend.create_accumulator((32, 48, 3))
    cuda_backend.add_frame_batch(mean_acc, frames)
    mean_dev = cuda_backend.create_accumulator((32, 48, 3))
    cuda_backend.add_frame_batch_device(mean_dev, frames_dev)
    for host_arr, dev_arr in zip(mean_acc, mean_dev):
        np.testing.assert_array_equal(cp.asnumpy(dev_arr), cp.asnumpy(host_arr))


@requires_gpu
def test_opt_wmean_device_combine_parity(cuda_backend):
    """Device N-buffer combine == host combiner; counts equal; stable (§4.1)."""
    import cupy as cp

    rng = np.random.default_rng(5)
    n, h, w = 20, 32, 48
    base = rng.normal(1200.0, 40.0, (h, w)).astype(np.float32)
    frames = (base[None] + rng.normal(0.0, 6.0, (n, h, w))).astype(np.float32)
    frames[3, 10, 20] = 90000.0
    frames[7, 30, 40] = -500.0
    frames[12, 20, 5] = np.nan
    frames3 = np.repeat(frames[..., None], 3, axis=-1)
    buffer_dev = cp.asarray(frames3)

    host = _OptWMeanTileCombiner(
        gain=19.42, bias=1018.3, read_noise=0.0, kappa=4.0
    )
    out_host = host.run(
        lambda: iter(frames3), shape=(h, w, 3), frame_count=n
    )
    combined_dev, rejected, finite_total = cuda_backend.opt_wmean_combine_device(
        buffer_dev, kappa=4.0, gain=19.42, bias=1018.3, read_noise=0.0
    )
    combined = cp.asnumpy(combined_dev)
    assert rejected == host.rejected_samples
    assert finite_total == host.total_samples
    rel = np.abs(combined - out_host) / np.maximum(np.abs(out_host), 1e-9)
    finite = np.isfinite(combined) & np.isfinite(out_host)
    assert float(rel[finite].max()) <= 1e-5
    np.testing.assert_array_equal(np.isnan(combined), np.isnan(out_host))
    # Run-twice stability on the same device buffer.
    again = cp.asnumpy(
        cuda_backend.opt_wmean_combine_device(
            buffer_dev, kappa=4.0, gain=19.42, bias=1018.3, read_noise=0.0
        )[0]
    )
    assert combined.tobytes() == again.tobytes()


# ---------------------------------------------------------------------------
# 8. End-to-end fused band vs CPU path (GPU, >= 2 MP frames)
# ---------------------------------------------------------------------------

E2E_SHAPE = (2048, 1024)  # 2_097_152 px — passes the fused-branch 2 MP gate
E2E_SHIFTS = [(0, 0), (2, 0), (-4, 2), (6, -4), (-8, 6)]


def _stack_e2e(workdir: Path, device: str, combine: str) -> Path:
    paths = fx.write_registration_lights(
        workdir / f"lights_{device}_{combine}", 5, E2E_SHAPE,
        fx.registration_truth(), mode="exact-int", shifts=E2E_SHIFTS,
    )
    out = workdir / f"stack_{device}_{combine}.fits"
    stack_fits(
        paths, out, device=device, combine=combine,
        register_grbg=True, registration_model="translation",
        overwrite=True, tile_mb=64,
        virtual_dither=False,  # CPU path is documented dither-free
    )
    return out


def _load_stack(path: Path) -> np.ndarray:
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if getattr(hdu, "data", None) is not None:
                return np.asarray(hdu.data, dtype=np.float32)
    raise ValueError(f"no data in {path}")


@requires_gpu
def test_fused_tile_end_to_end_parity_vs_cpu_path(tmp_path, cuda_backend):
    """5-frame mini-stack: device band vs CPU cv2 stack, rel <= 1e-5 (§4.1)."""
    for combine in ("mean", "sigma-clip"):
        cpu = _load_stack(_stack_e2e(tmp_path, "cpu", combine))
        gpu = _load_stack(_stack_e2e(tmp_path, "cuda", combine))
        assert cpu.shape == gpu.shape
        both = np.isfinite(cpu) & np.isfinite(gpu)
        assert both.mean() > 0.99
        denom = np.maximum(np.abs(cpu[both]), 1e-9)
        rel = float(np.max(np.abs(cpu[both] - gpu[both]) / denom))
        assert rel <= 1e-5, f"{combine}: max rel {rel}"
        np.testing.assert_array_equal(np.isnan(cpu), np.isnan(gpu))


# ---------------------------------------------------------------------------
# 9. Loud fallback (GPU)
# ---------------------------------------------------------------------------

@requires_gpu
def test_warp_fallback_is_loud(tmp_path, monkeypatch):
    """Forced NVRTC failure -> host path + nvrtc_compile_failed telemetry."""
    import astrostack.gpu.warp_kernels as wk

    monkeypatch.setattr(
        wk, "get_warp_module", lambda cp: None, raising=True
    )
    out = _stack_e2e(tmp_path, "cuda", "mean")
    stack = _load_stack(out)
    assert np.isfinite(stack).mean() > 0.99  # the host path still stacks
    log = tmp_path / ".astrostack-telemetry.jsonl"
    events = [
        json.loads(line)
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    warp_events = [e for e in events if e.get("event") == "gpu_warp_kernel"]
    assert warp_events, "gpu_warp_kernel telemetry missing"
    fallback = [
        e for e in warp_events
        if e.get("mode") == "cpu_cv2_fallback"
        and e.get("reason") == "nvrtc_compile_failed"
    ]
    assert fallback, f"no loud nvrtc failure event in {warp_events}"
    for event in fallback:
        assert event["warp_contract"] == "keys-cubic-a=-0.75"
