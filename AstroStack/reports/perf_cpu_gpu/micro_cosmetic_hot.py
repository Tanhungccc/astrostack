"""Isolate the hot kernels inside the batched cosmetic (real 4K mosaics)."""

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
    _SORT4,
    _SORT8,
    _network_nanmedian,
    _raise_pool_cap_if_small,
)
from astrostack.cosmetic import _gpu_nanmedian_lastaxis  # noqa: E402

NGC_DIR = Path(
    r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007"
    r"\NGC 7293_sub"
)
K = 4


def timed(name, fn):
    t0 = time.perf_counter()
    out = fn()
    cp.cuda.Device().synchronize()
    dt = time.perf_counter() - t0
    print(f"{name:34s} {dt*1000:9.1f} ms  ({dt/K*1000:8.1f} ms/frame)")
    return out


def main() -> int:
    if not gpu_available():
        print("GPU NOT AVAILABLE")
        return 2
    global cp
    cp = get_cupy()
    _raise_pool_cap_if_small(cp, 3840 * 2160 * 4, K)

    fits_files = sorted(NGC_DIR.glob("*.fit"))[:K]
    with fits.open(fits_files[0]) as hdul:
        shape = hdul[0].data.shape
    mosaics = [_read_image(p, shape) for p in fits_files]
    batch = cp.asarray(np.stack(mosaics, axis=0), dtype=cp.float32)

    finite = cp.isfinite(batch)
    centre = cp.where(finite, batch, cp.nan)
    padded = cp.pad(centre, ((0, 0), (2, 2), (2, 2)), mode="constant", constant_values=cp.nan)
    neighbours = [
        padded[:, 2+dy:2+dy+shape[0], 2+dx:2+dx+shape[1]]
        for dy, dx in ((-2,-2),(-2,0),(-2,2),(0,-2),(0,2),(2,-2),(2,0),(2,2))
    ]

    med_net = timed(
        "median network (SORT8, 19 comparators)",
        lambda: _network_nanmedian(cp, neighbours, _SORT8),
    )
    mad_net = timed(
        "MAD network (abs + SORT8)",
        lambda: _network_nanmedian(cp, [cp.abs(n - med_net) for n in neighbours], _SORT8),
    )
    cross_net = timed(
        "cross median (SORT4)",
        lambda: _network_nanmedian(cp, neighbours[2:6], _SORT4),
    )
    classes = cp.stack(
        [centre[:,0::2,0::2], centre[:,0::2,1::2],
         centre[:,1::2,0::2], centre[:,1::2,1::2]]
    ).reshape(4*K, -1)
    timed("class median (nanmedian lastaxis)", lambda: _gpu_nanmedian_lastaxis(classes))
    cm = _gpu_nanmedian_lastaxis(classes)
    timed("class MAD (abs + nanmedian lastaxis)", lambda: _gpu_nanmedian_lastaxis(cp.abs(classes - cm[:, None])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
