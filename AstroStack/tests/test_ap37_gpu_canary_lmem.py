"""AP-37: Two-Tier Canary Differential Oracle & NVRTC `ptxas -v` `lmem == 0` Gate (RTX 5060)."""

from __future__ import annotations

import numpy as np
import pytest

from astrostack.gpu.kernel_verify import (
    alloc_guarded_buffer,
    assert_kernel_parity,
    assert_zero_lmem_spill,
    inspect_nvrtc_ptxas_stats,
)

cp = pytest.importorskip("cupy")


def test_ap37_canary_catches_1byte_oob_write() -> None:
    payload, verify = alloc_guarded_buffer(cp, (16,), np.float32, canary_bytes=64)
    k = cp.RawKernel(
        r"""
        extern "C" __global__ void oob_write(float* out, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i <= n) {  // intentional +1 OOB bug!
                out[i] = 1.0f;
            }
        }
        """,
        "oob_write",
    )
    k((1,), (32,), (payload, np.int32(16)))
    cp.cuda.runtime.deviceSynchronize()
    with pytest.raises(RuntimeError, match="OOB canary corruption"):
        verify()


def test_ap37_production_kernels_canary_and_differential_replay() -> None:
    from astrostack.cosmetic import _cosmetic_cpu_reference
    from astrostack.gpu.cosmetic_kernels import get_cosmetic_module
    from astrostack.gpu.select_kernels import _get_module as get_select_module
    from astrostack.gpu.warp_kernels import get_warp_module

    # 1. Cosmetic kernel (`cosmetic_mosaic_fused`) with guarded output canary + CPU differential replay
    rng = np.random.default_rng(37)
    mosaic_np = rng.normal(1000.0, 12.0, size=(64, 64)).astype(np.float32)
    mosaic_np[20, 21] = 2500.0  # isolated single-pixel hot spike
    mosaic_np[40, 41] = 200.0   # isolated cold pixel
    floors_np = np.array([[12.0, 12.0, 12.0, 12.0]], dtype=np.float32)

    mod_cos = get_cosmetic_module(cp)
    fn_cos = mod_cos.get_function("cosmetic_mosaic_fused")
    src_d = cp.asarray(mosaic_np[None, ...])
    floors_d = cp.asarray(floors_np)
    out_d, verify_cos = alloc_guarded_buffer(cp, (1, 64, 64), np.float32)
    grid = ((64 + 31) // 32, (64 + 7) // 8, 1)
    fn_cos(
        grid,
        (32, 8, 1),
        (src_d, out_d, floors_d, cp.int32(64), cp.int32(64), cp.float32(0.0)),
    )
    cp.cuda.runtime.deviceSynchronize()
    verify_cos()

    cpu_ref, _cpu_mask = _cosmetic_cpu_reference(
        mosaic_np,
        sigma=5.0,
        warm_fraction=0.0,
        class_mads=floors_np[0].reshape(2, 2),
    )
    assert_kernel_parity(out_d[0], cpu_ref, atol=1e-4, rtol=1e-4)

    # 2. Select kernel (`sum_rows_k`) with guarded canary + CPU parity
    mod_sel = get_select_module(cp)
    fn_sum = mod_sel.get_function("sum_rows_k")
    mat_np = rng.uniform(10.0, 100.0, size=(32, 16)).astype(np.float32)
    mat_d = cp.asarray(mat_np)
    vsum_d, verify_vsum = alloc_guarded_buffer(cp, (32,), np.float64)
    vsum_d.fill(0)
    fn_sum((1, 32), (256,), (mat_d, np.int64(16), vsum_d))
    cp.cuda.runtime.deviceSynchronize()
    verify_vsum()
    assert_kernel_parity(vsum_d, np.sum(mat_np.astype(np.float64), axis=1), atol=1e-6, rtol=1e-6)

    # 3. Fused warp kernel (`fused_warp_rgb`) with guarded canary
    mod_warp = get_warp_module(cp)
    assert mod_warp is not None
    fn_warp = mod_warp.get_function("fused_warp_rgb")
    rgb_in_np = rng.uniform(0.0, 1.0, size=(1, 48, 48, 3)).astype(np.float32)
    rgb_in = cp.asarray(rgb_in_np)
    acoeffs = cp.asarray(np.array([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    rgb_out, verify_warp = alloc_guarded_buffer(cp, (1, 48, 48, 3), np.float32)
    fn_warp(
        ((48 + 31) // 32, (48 + 7) // 8),
        (32, 8),
        (
            rgb_in,
            acoeffs,
            rgb_out,
            np.int32(1),
            np.int32(48),
            np.int32(48),
            np.int32(48),
            np.int32(48),
            np.int32(0),
            np.int32(0),
            np.float32(0.0),
            np.float32(0.0),
            np.float32(0.0),
            np.float32(0.0),
            np.float32(0.0),
            np.float32(0.0),
        ),
    )
    cp.cuda.runtime.deviceSynchronize()
    verify_warp()
    assert_kernel_parity(rgb_out, rgb_in_np, atol=1e-5, rtol=1e-5)


def test_ap37_nvrtc_ptxas_zero_lmem_spill_on_rtx5060() -> None:
    from astrostack.gpu.cosmetic_kernels import _COSMETIC_CUDA, _guard_defines
    from astrostack.gpu.select_kernels import _SELECT_CUDA
    from astrostack.gpu.warp_kernels import _FUSED_WARP_CUDA

    sources = {
        "cosmetic_kernels": _guard_defines() + _COSMETIC_CUDA,
        "select_kernels": _SELECT_CUDA,
        "warp_kernels": _FUSED_WARP_CUDA,
    }
    all_stats = []
    for name, src in sources.items():
        stats = inspect_nvrtc_ptxas_stats(src)
        assert len(stats) >= 1, f"No entry stats parsed for {name}"
        assert_zero_lmem_spill(stats)
        all_stats.extend(stats)
    assert any(s.entry == "cosmetic_mosaic_fused" for s in all_stats)
    assert any(s.entry == "fused_warp_rgb" for s in all_stats)
