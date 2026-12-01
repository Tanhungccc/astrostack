"""AP-37: Two-Tier GPU Kernel Verification Harness (AsmEvo arXiv:2608.20711 style).

Provides:
  1. Tier-1 OOB Guard Canaries: wraps CuPy RawKernel / RawModule output buffers
     with head/tail ``0xA5`` canary bytes to catch +-1-byte out-of-bounds writes.
  2. Tier-2 Differential Replay Oracle: bit-exact comparison for integer/bool masks
     and finite + ULP/atol/rtol validation for floating-point outputs.
  3. NVRTC -> ``ptxas -v`` Register & Local-Memory Spill Gate: parses ``registers``,
     ``stack frame``, ``spill stores``, ``spill loads``, and ``lmem`` on target
     GPU architecture (``sm_120`` RTX 5060) and fails loudly if ``lmem spill > 0``.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
import shutil
import subprocess
import tempfile
from typing import Any, Sequence

import numpy as np

DEFAULT_CANARY_BYTES = 64
DEFAULT_CANARY_PATTERN = 0xA5


@dataclass(frozen=True)
class KernelPtxasStats:
    """Parsed register & memory-spill statistics from ``ptxas -v``."""

    entry: str
    arch: str
    registers: int
    stack_frame_bytes: int
    spill_stores_bytes: int
    spill_loads_bytes: int
    lmem_bytes: int
    smem_bytes: int
    barriers: int
    raw_log: str

    @property
    def has_spill(self) -> bool:
        return (
            self.lmem_bytes > 0
            or self.stack_frame_bytes > 0
            or self.spill_stores_bytes > 0
            or self.spill_loads_bytes > 0
        )


def alloc_guarded_buffer(
    cp: Any,
    shape: tuple[int, ...],
    dtype: Any,
    *,
    canary_bytes: int = DEFAULT_CANARY_BYTES,
    pattern: int = DEFAULT_CANARY_PATTERN,
):
    """Allocate a GPU output array flanked by head/tail guard canary bytes.

    Returns ``(payload_view, verify_fn)`` where ``verify_fn()`` raises
    ``RuntimeError`` if any byte in either canary was overwritten.
    """
    dt = np.dtype(dtype)
    n_elems = int(np.prod(shape))
    payload_bytes = n_elems * dt.itemsize
    c_bytes = max(16, int(canary_bytes))
    raw = cp.empty(2 * c_bytes + payload_bytes, dtype=cp.uint8)
    raw[:c_bytes] = pattern
    raw[c_bytes + payload_bytes :] = pattern
    payload = raw[c_bytes : c_bytes + payload_bytes].view(dt).reshape(shape)

    def _verify() -> None:
        head_ok = bool(cp.all(raw[:c_bytes] == pattern).item())
        tail_ok = bool(cp.all(raw[c_bytes + payload_bytes :] == pattern).item())
        if not (head_ok and tail_ok):
            raise RuntimeError(
                f"AP-37 OOB canary corruption detected (head_ok={head_ok}, tail_ok={tail_ok}, "
                f"shape={shape}, dtype={dt})"
            )

    return payload, _verify


def assert_kernel_parity(
    actual: Any,
    expected: Any,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    max_ulp: int | None = None,
) -> None:
    """Differential replay oracle: bit-exact for integer/bool, finite+tol(+ULP) for floats."""
    if hasattr(actual, "get"):
        actual_np = actual.get()
    else:
        actual_np = np.asarray(actual)
    expected_np = np.asarray(expected)
    assert actual_np.shape == expected_np.shape, (
        f"shape mismatch: {actual_np.shape} vs {expected_np.shape}"
    )

    if np.issubdtype(expected_np.dtype, np.bool_) or np.issubdtype(
        expected_np.dtype, np.integer
    ):
        assert np.array_equal(actual_np, expected_np), (
            f"bit-exact mismatch for {expected_np.dtype}: "
            f"{int(np.sum(actual_np != expected_np))} differing elements"
        )
        return

    a_f = actual_np.astype(np.float64, copy=False)
    e_f = expected_np.astype(np.float64, copy=False)
    fin_a = np.isfinite(a_f)
    fin_e = np.isfinite(e_f)
    assert np.array_equal(fin_a, fin_e), "NaN/Inf mask mismatch between GPU and CPU reference"
    if np.any(fin_e):
        np.testing.assert_allclose(a_f[fin_e], e_f[fin_e], rtol=rtol, atol=atol)
        if max_ulp is not None and actual_np.dtype == np.float32 and expected_np.dtype == np.float32:
            a32 = actual_np[fin_e].view(np.int32)
            e32 = expected_np[fin_e].view(np.int32)
            # Only apply raw ULP bound where magnitude >= 1e-4 to ignore sub-normal near-zero noise
            big = np.abs(expected_np[fin_e]) >= 1e-4
            if np.any(big):
                ulp = np.abs(a32[big].astype(np.int64) - e32[big].astype(np.int64))
                assert int(np.max(ulp)) <= int(max_ulp), (
                    f"max ULP {int(np.max(ulp))} exceeds {max_ulp}"
                )


def _parse_ptxas_verbose(log_text: str, arch: str) -> list[KernelPtxasStats]:
    """Parse ``ptxas -v`` output blocks per entry function."""
    blocks = re.split(r"(?=ptxas info\s*:\s*Compiling entry function\s+')", log_text)
    out: list[KernelPtxasStats] = []
    for blk in blocks:
        m_entry = re.search(r"Compiling entry function\s+'([^']+)'\s+for\s+'([^']+)'", blk)
        if not m_entry:
            continue
        entry = m_entry.group(1)
        blk_arch = m_entry.group(2)

        def _int(pattern: str, default: int = 0) -> int:
            m = re.search(pattern, blk)
            return int(m.group(1)) if m else default

        out.append(
            KernelPtxasStats(
                entry=entry,
                arch=blk_arch or f"sm_{arch}",
                registers=_int(r"Used\s+(\d+)\s+registers"),
                stack_frame_bytes=_int(r"(\d+)\s+bytes\s+stack\s+frame"),
                spill_stores_bytes=_int(r"(\d+)\s+bytes\s+spill\s+stores"),
                spill_loads_bytes=_int(r"(\d+)\s+bytes\s+spill\s+loads"),
                lmem_bytes=_int(r"(\d+)\s+bytes\s+lmem"),
                smem_bytes=_int(r"(\d+)\s+bytes\s+smem"),
                barriers=_int(r"used\s+(\d+)\s+barriers"),
                raw_log=blk.strip(),
            )
        )
    return out


def inspect_nvrtc_ptxas_stats(
    cuda_source: str,
    *,
    arch: str | None = None,
    extra_nvrtc_options: Sequence[str] = (),
) -> list[KernelPtxasStats]:
    """Compile CUDA C++ via NVRTC to PTX and inspect ``ptxas -v`` register/spill stats."""
    import cupy as cp
    from cupy_backends.cuda.libs import nvrtc

    ptxas_bin = shutil.which("ptxas")
    if ptxas_bin is None:
        raise RuntimeError("ptxas executable not found on PATH")

    target_arch = str(arch or cp.cuda.Device(0).compute_capability)
    opts = [
        f"--gpu-architecture=compute_{target_arch}",
        "-std=c++17",
        *extra_nvrtc_options,
    ]
    prog = nvrtc.createProgram(cuda_source, "ap37_probe.cu", (), ())
    try:
        nvrtc.compileProgram(prog, opts)
        ptx = nvrtc.getPTX(prog)
    finally:
        nvrtc.destroyProgram(prog)

    ptx_bytes = ptx.encode("utf-8") if isinstance(ptx, str) else ptx
    with tempfile.TemporaryDirectory() as tmpd:
        ptx_path = os.path.join(tmpd, "probe.ptx")
        cubin_path = os.path.join(tmpd, "probe.cubin")
        with open(ptx_path, "wb") as f:
            f.write(ptx_bytes)
        res = subprocess.run(
            [ptxas_bin, "-v", f"-arch=sm_{target_arch}", ptx_path, "-o", cubin_path],
            capture_output=True,
            text=True,
            check=False,
        )
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        if res.returncode != 0:
            raise RuntimeError(f"ptxas failed (rc={res.returncode}): {combined}")
    return _parse_ptxas_verbose(combined, target_arch)


def assert_zero_lmem_spill(stats: Sequence[KernelPtxasStats]) -> None:
    """Fail loudly if any compiled kernel spills to local memory / stack frame."""
    spilled = [s for s in stats if s.has_spill]
    if spilled:
        details = "; ".join(
            f"{s.entry}(lmem={s.lmem_bytes}B, stack={s.stack_frame_bytes}B, "
            f"spill_st={s.spill_stores_bytes}B, spill_ld={s.spill_loads_bytes}B)"
            for s in spilled
        )
        raise AssertionError(f"AP-37 NVRTC lmem spill detected: {details}")
