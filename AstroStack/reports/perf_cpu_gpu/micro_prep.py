"""Micro-benchmark of the GPU registration prep stages (real 4K mosaics).

Times the staged pieces of ``prepare_registration_luminance`` for a single
chunk of k frames (k=1 vs k=4) using cuPy events, to isolate where the
~0.14 s/frame prep cost lives.

Usage: py -3.13 reports/perf_cpu_gpu/micro_prep.py [k]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from astrostack.fits_stack import _read_image  # noqa: E402
from astrostack.gpu import get_cupy, gpu_available  # noqa: E402
from astrostack.gpu.registration_gpu import (  # noqa: E402
    _cosmetic_mosaic_batch_device,
    _green_superpixels_batch,
    _to_grbg_batch,
    _raise_pool_cap_if_small,
)

NGC_DIR = Path(
    r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007"
    r"\NGC 7293_sub"
)


def main() -> int:
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    if not gpu_available():
        print("GPU NOT AVAILABLE")
        return 2
    cp = get_cupy()
    _raise_pool_cap_if_small(cp, 3840 * 2160 * 4, k)

    fits_files = sorted(NGC_DIR.glob("*.fit"))[:k]
    with fits.open(fits_files[0]) as hdul:
        shape = hdul[0].data.shape
    mosaics = [_read_image(p, shape) for p in fits_files]

    def timed(name, fn):
        t0 = time.perf_counter()
        out = fn()
        cp.cuda.Device().synchronize()
        dt = time.perf_counter() - t0
        print(f"{name:28s} {dt*1000:9.1f} ms  ({dt/k*1000:8.1f} ms/frame)")
        return out

    batch = timed("upload (k mosaics)", lambda: cp.asarray(np.stack(mosaics, axis=0), dtype=cp.float32))
    grbg = timed("to_grbg", lambda: _to_grbg_batch(cp, batch, "GRBG"))
    green = timed("cosmetic batch", lambda: _cosmetic_mosaic_batch_device(cp, grbg, 0.0))
    limits = np.full(k, np.inf, dtype=np.float32)
    lum = timed("superpixel avg", lambda: _green_superpixels_batch(cp, green, limits))
    host = timed("D2H luminance", lambda: cp.asnumpy(lum))
    return 0


if __name__ == "__main__":
    sys.exit(main())
