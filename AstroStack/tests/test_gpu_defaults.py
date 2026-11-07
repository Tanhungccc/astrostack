"""GPU-default posture gates (TASK B, ADR 32 + build order item 6).

Freezes the post-PR4+5 default posture end to end on the >= 2 MP registered
stack (the shape where every GPU segment engages):

- **T1 no flags** (``--device`` left at ``auto`` with a usable GPU): the
  semi-fused device band engages — telemetry carries a
  ``gpu_warp_kernel`` event with ``mode="rawmodule"``, the run-level
  ``warp_contract_unified`` provenance event reports
  ``device_warp_active=True``, and the output header stamps
  ``WARPCON=keys-cubic-a=-0.75`` — the single master warp contract of the
  PR4+5 unification (card 39 §1).  **Deliberate contract change** (digest
  34 four-contract finding): the former per-frame ``remap_rgb`` and
  ``fused_grbg_batch`` B-spline routes (contract C4) were retired in
  PR4+5; every registration resample now runs Keys a=-0.75 (== the kernel
  ``cv2.INTER_CUBIC`` evaluates), so GPU and CPU outputs are samples of
  ONE contract instead of two.
- **T2 ``--backend cpu``** (the hidden alias for ``--device cpu``): host
  path end to end — zero ``gpu_warp_kernel`` events, ``STACKDEV=CPU``,
  the unified-contract event still fires with ``device_warp_active=False``
  (it documents the binary's route inventory, not the device).
- **T3 ``ASTROSTACK_GPU=0``**: the auto posture resolves to the CPU
  backend loudly (stderr notice + ``STACKDEV=CPU``, zero GPU telemetry).
- **T4 ``ASTROSTACK_WARP_DEVICE=0``**: the device warp is disabled but the
  rest of the GPU stack stays on — ``STACKDEV=CUDA``, the fused fallback
  branch still preps on the device, zero ``gpu_warp_kernel`` events (the
  kill switch is a posture, not a failure), zero rawmodule launches.
- **T5 blocked band** (``--combine median``, which the streaming device
  band cannot serve): the fused fallback branch — converted in PR4+5 from
  the retired B-spline ``fused_grbg_batch`` wrapper (digest 34 contract
  C4) — still warps on the device through the same Keys kernel and
  reports ``rawmodule`` warp events; the only ``cpu_cv2_fallback`` event
  is the gate's own known ``combiner_unsupported`` notice.

GPU discipline: every GPU test self-skips when nvidia-smi reports a busy
GPU (compute processes or utilization >= 5%) so concurrent agents never
contend; without CuPy the GPU tests skip (the T2/T3 CPU-posture gates
still run).  ``ASTROSTACK_CUDA_BATCH`` is pinned in-process (R07).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.cli import main as cli_main
from astrostack.fits_stack import stack_fits
from astrostack.gpu import gpu_available
from astrostack.gpu.warp_kernels import WARP_CONTRACT
from tests.synth import frames as fx

requires_gpu = pytest.mark.skipif(
    not gpu_available(), reason="CUDA/CuPy unavailable"
)

E2E_SHAPE = (2048, 1024)  # 2_097_152 px — passes the fused-branch 2 MP gate
E2E_SHIFTS = [(0, 0), (2, 0), (-4, 2), (6, -4), (-8, 6)]


@pytest.fixture(autouse=True)
def _pin_cuda_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASTROSTACK_CUDA_BATCH", "8")  # R07 pin


def _gpu_idle_or_skip() -> None:
    """Suite R16 discipline with a short settle poll: our own preceding GPU
    test can leave utilization >= 5% for a couple of seconds; poll briefly
    before skipping so sequential in-module runs are not flaky.  A foreign
    long-lived compute process still skips (the poll cannot out-wait it)."""
    import time

    from tests.test_fused_warp_parity import gpu_idle

    for attempt in range(5):
        idle, reason = gpu_idle()
        if idle:
            return
        time.sleep(2.0)
    pytest.skip(f"GPU busy ({reason}) — GPU section UNTESTED")


def _write_lights(workdir: Path) -> list[Path]:
    return fx.write_registration_lights(
        workdir / "lights", 5, E2E_SHAPE,
        fx.registration_truth(), mode="exact-int", shifts=E2E_SHIFTS,
    )


def _read_events(out: Path) -> list[dict]:
    log = out.parent / ".astrostack-telemetry.jsonl"
    if not log.is_file():
        return []
    return [
        json.loads(line)
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _stack_data(path: Path):
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if getattr(hdu, "data", None) is not None:
                return hdu.data, hdu.header
    raise ValueError(f"no data in {path}")


def _unified_event(events: list[dict]) -> dict:
    matches = [e for e in events if e.get("event") == "warp_contract_unified"]
    assert matches, "warp_contract_unified telemetry event missing"
    return matches[0]


def _assert_keys_contract(event: dict) -> None:
    assert event.get("contract") == WARP_CONTRACT
    assert "fused_fallback_batch" in event.get("routes_converted", [])
    assert "per_frame_tile" in event.get("routes_converted", [])


def _run_stack(workdir: Path, combine: str = "mean", **kwargs) -> Path:
    paths = _write_lights(workdir)
    out = workdir / "stack.fits"
    stack_fits(
        paths, out, combine=combine, register_grbg=True,
        registration_model="translation", overwrite=True, tile_mb=64,
        virtual_dither=False,  # CPU route is documented dither-free
        **kwargs,
    )
    return out


# ---------------------------------------------------------------------------
# T1 — no flags: GPU default posture engages the device warp
# ---------------------------------------------------------------------------

@requires_gpu
def test_t1_no_flags_device_warp_engages(tmp_path):
    """No flags + GPU: device band engages; WARPCON stamped; zero fallbacks."""
    _gpu_idle_or_skip()

    out = _run_stack(tmp_path, device="auto")
    data, header = _stack_data(out)
    assert header.get("STACKDEV") == "CUDA"
    assert header.get("WARPCON") == WARP_CONTRACT

    events = _read_events(out)
    _assert_keys_contract(_unified_event(events))
    unified = _unified_event(events)
    assert unified.get("device_warp_active") is True

    warp_events = [e for e in events if e.get("event") == "gpu_warp_kernel"]
    assert warp_events, "no gpu_warp_kernel telemetry — device warp silent?"
    rawmodule = [e for e in warp_events if e.get("mode") == "rawmodule"]
    assert rawmodule, f"device warp never engaged: {warp_events}"
    for event in rawmodule:
        assert event.get("warp_contract") == WARP_CONTRACT
        assert (event.get("launches") or 0) > 0
    fallbacks = [
        e for e in warp_events if e.get("mode") == "cpu_cv2_fallback"
    ]
    assert not fallbacks, f"unexpected warp fallbacks: {fallbacks}"
    # The stacked master itself is finite where the frames have data.
    assert float(np.isfinite(data).mean()) > 0.99


# ---------------------------------------------------------------------------
# T2 — --backend cpu: host path, no warp events
# ---------------------------------------------------------------------------

def test_t2_backend_cpu_alias_host_path(tmp_path):
    """--backend cpu (hidden --device alias): host path, zero warp events."""
    paths = _write_lights(tmp_path)
    out = tmp_path / "stack.fits"
    rc = cli_main([
        "stack", str(paths[0].parent), str(out),
        "--register-grbg", "--backend", "cpu",
        "--tile-mb", "64", "--overwrite",
    ])
    assert rc == 0
    data, header = _stack_data(out)
    assert header.get("STACKDEV") == "CPU"
    assert header.get("WARPCON") == WARP_CONTRACT

    events = _read_events(out)
    unified = _unified_event(events)
    _assert_keys_contract(unified)
    assert unified.get("device_warp_active") is False
    warp_events = [e for e in events if e.get("event") == "gpu_warp_kernel"]
    assert not warp_events, f"CPU run emitted warp events: {warp_events}"


# ---------------------------------------------------------------------------
# T3 — ASTROSTACK_GPU=0: CPU path, loud
# ---------------------------------------------------------------------------

def test_t3_astrostack_gpu_zero_loud_cpu(tmp_path):
    """ASTROSTACK_GPU=0 resolves auto to CPU loudly (stderr + STACKDEV).

    Fresh subprocess on purpose: the gpu module caches its first CuPy
    import per process, so an env var set after that import cannot flip the
    posture in-process — the escape contract is defined at process start.
    """
    import os
    import subprocess
    import sys

    paths = _write_lights(tmp_path)
    out = tmp_path / "stack.fits"
    repo_src = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_src)
    env["ASTROSTACK_GPU"] = "0"
    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [
            sys.executable, "-m", "astrostack.cli",
            "stack", str(paths[0].parent), str(out),
            "--register-grbg", "--tile-mb", "64", "--overwrite",
        ],
        capture_output=True, text=True, env=env, timeout=900,
    )
    assert proc.returncode == 0, (proc.stdout or "")[-1500:]
    assert "ASTROSTACK_GPU=0" in (proc.stderr or ""), (
        f"loud CPU notice missing in stderr: {(proc.stderr or '')[-800:]}"
    )
    data, header = _stack_data(out)
    assert header.get("STACKDEV") == "CPU"
    assert header.get("WARPCON") == WARP_CONTRACT

    events = _read_events(out)
    unified = _unified_event(events)
    _assert_keys_contract(unified)
    assert unified.get("device_warp_active") is False
    gpu_events = [
        e for e in events
        if e.get("event") in ("gpu_warp_kernel", "gpu_pool", "gpu_prep_cosmetic")
    ]
    assert not gpu_events, f"GPU telemetry under ASTROSTACK_GPU=0: {gpu_events}"


# ---------------------------------------------------------------------------
# T4 — ASTROSTACK_WARP_DEVICE=0: warp off, rest of the GPU stack on
# ---------------------------------------------------------------------------

@requires_gpu
def test_t4_warp_device_zero_keeps_gpu_stack(tmp_path, monkeypatch):
    """Kill switch: no device warp events; GPU prep/combiners still run."""
    _gpu_idle_or_skip()

    monkeypatch.setenv("ASTROSTACK_WARP_DEVICE", "0")
    out = _run_stack(tmp_path, device="cuda")
    data, header = _stack_data(out)
    assert header.get("STACKDEV") == "CUDA", (
        "kill switch must disable the warp only — the GPU stack stays on"
    )
    assert header.get("WARPCON") == WARP_CONTRACT
    assert float(np.isfinite(data).mean()) > 0.99

    events = _read_events(out)
    unified = _unified_event(events)
    _assert_keys_contract(unified)
    assert unified.get("device_warp_active") is False
    warp_events = [e for e in events if e.get("event") == "gpu_warp_kernel"]
    assert not warp_events, (
        f"kill-switch run emitted warp events (posture, not failure): "
        f"{warp_events}"
    )
    # The rest of the GPU stack demonstrably ran: device cosmetic telemetry
    # from the fused prep (PR1b) is present.
    prep = [e for e in events if e.get("event") == "gpu_prep_cosmetic"]
    assert prep, "fused device prep did not run under the kill switch"


# ---------------------------------------------------------------------------
# T5 — blocked band (combiner the device band cannot stream): the fused
# fallback branch still warps on the device through the Keys kernel.
# ---------------------------------------------------------------------------

@requires_gpu
def test_t5_blocked_band_fallback_branch_warps_on_device(tmp_path):
    """median combine blocks the device band; the fused fallback branch
    (converted in PR4+5 from the B-spline fused_grbg_batch wrapper) warps
    on the device via the Keys kernel and reports rawmodule events."""
    _gpu_idle_or_skip()

    out = _run_stack(tmp_path, device="cuda", combine="median")
    data, header = _stack_data(out)
    assert header.get("STACKDEV") == "CUDA"
    assert header.get("WARPCON") == WARP_CONTRACT
    assert float(np.isfinite(data).mean()) > 0.99

    events = _read_events(out)
    _assert_keys_contract(_unified_event(events))
    warp_events = [e for e in events if e.get("event") == "gpu_warp_kernel"]
    # The gate reports the known structural block once...
    blocks = [
        e for e in warp_events
        if e.get("mode") == "cpu_cv2_fallback"
        and e.get("reason") == "combiner_unsupported"
    ]
    assert blocks, "expected the combiner_unsupported gate event"
    # ...and the fallback branch warps on the device anyway.
    rawmodule = [e for e in warp_events if e.get("mode") == "rawmodule"]
    assert rawmodule, f"fallback branch never warped on device: {warp_events}"
    for event in rawmodule:
        assert (event.get("launches") or 0) > 0
        assert event.get("warp_contract") == WARP_CONTRACT
    unexpected = [
        e for e in warp_events
        if e.get("mode") == "cpu_cv2_fallback"
        and e.get("reason") != "combiner_unsupported"
    ]
    assert not unexpected, f"unexpected warp fallbacks: {unexpected}"
    prep = [e for e in events if e.get("event") == "gpu_prep_cosmetic"]
    assert prep, "fused device prep telemetry missing"
