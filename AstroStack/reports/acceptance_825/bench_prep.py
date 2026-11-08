"""Micro-benchmark of one tile's data flow (cfa-split path, like drill v5).

Measures: per-frame read, per-frame prepare (_prepare_aligned_planes), the
host cube assembly, the H2D bulk transfer, and the GPU median — for N frames
of one tile, on the real NGC 7293 inputs.
"""
import sys, time, types
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, "src")
from astrostack.fits_stack import _prepare_aligned_planes
from astrostack.backends import CudaBackend, CpuBackend

IN = Path(r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007\NGC 7293_sub")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
Y0, Y1, X0, X1 = 0, 180, 0, 960   # one 1/6 tile region (half-res output ~90x480? see below)
SHAPE = (1080, 1920)

paths = sorted(IN.glob("*.fit"))[:N]
job = types.SimpleNamespace(source_map=np.eye(3, dtype=np.float64))
masters = {"bias": None, "dark": None, "flat": None}

# ---- 1) raw read only ----
t0 = time.perf_counter()
def read_only(p):
    from astrostack.fits_stack import _read_tile
    return _read_tile(p, Y0, Y1, X0, X1)
with ThreadPoolExecutor(max_workers=31) as ex:
    raws = list(ex.map(read_only, paths))
t_read = time.perf_counter() - t0
print(f"read   : {t_read:6.2f}s  ({N} frames, {raws[0].shape}, {raws[0].nbytes/1e6:.0f}MB each)")

# ---- 2) full prepare (the exact per-tile path) — CPU vs CUDA backend ----
for label, backend in (("cpu", CpuBackend()), ("cuda", CudaBackend())):
    t0 = time.perf_counter()
    def prepare(p, backend=backend):
        return _prepare_aligned_planes(
            p, job, Y0, Y1, X0, X1, SHAPE,
            backend=backend, masters=masters, dark_bias_subtracted=False,
            flat_mean=None, saturation_limit=None, saturation_counts=None,
            cfa_pattern="GRBG", warm_fraction=0.0, dark_scale=1.0,
        )
    with ThreadPoolExecutor(max_workers=31) as ex:
        prepped = list(ex.map(prepare, paths))
    t_prep = time.perf_counter() - t0
    print(f"prepare[{label}]: {t_prep:6.2f}s  (out {prepped[0].shape})")

# ---- 3) assemble host cube (as the combiner does) ----
t0 = time.perf_counter()
cube = np.empty((N, *prepped[0].shape), dtype=np.float32)
for i, fr in enumerate(prepped):
    cube[i] = fr
t_assemble = time.perf_counter() - t0
print(f"assemble: {t_assemble:6.2f}s  (cube {cube.nbytes/1e9:.2f}GB)")

# ---- 4) H2D bulk transfer ----
import cupy as cp
t0 = time.perf_counter()
g = cp.asarray(cube)
cp.cuda.Device().synchronize()
t_h2d = time.perf_counter() - t0
print(f"H2D    : {t_h2d:6.2f}s  ({g.nbytes/1e9:.2f}GB)")

# ---- 5) GPU nanmedian ----
t0 = time.perf_counter()
med = cp.nanmedian(g, axis=0)
cp.cuda.Device().synchronize()
t_med = time.perf_counter() - t0
out = cp.asnumpy(med)
print(f"GPU-med : {t_med:6.2f}s  (out {out.shape})")
print(f"TOTAL pipeline ≈ {t_read + t_prep + t_assemble + t_h2d + t_med:6.2f}s")
