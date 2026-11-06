"""Stage profiler for the GPU registration fast path (real F50 subset).

Times the two production phases on N real NGC 7293 frames precisely as
``_estimate_registrations`` wires them:

  A. ``prepare_registration_luminance`` — upload + pattern conversion +
     cosmetic + green-superpixel luminance (D2H at the end).
  B. ``phase_translation_batch`` — re-upload + gaussian highpass prep +
     hierarchical correlation (coarse + fine cuFFT + DFT refinement).

Usage: py -3.13 reports/perf_cpu_gpu/profile_gpu_registration.py [N]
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

from astrostack.fits_io import detect_cfa_pattern  # noqa: E402
from astrostack.fits_stack import _read_image  # noqa: E402
from astrostack.gpu import get_cupy, gpu_available  # noqa: E402
from astrostack.gpu.registration_gpu import (  # noqa: E402
    phase_translation_batch,
    prepare_registration_luminance,
)

NGC_DIR = Path(
    r"D:\Users\LENOVO\Downloads\NGC 7293_sub-20261029T203715Z-1-007"
    r"\NGC 7293_sub"
)


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    if not gpu_available():
        print("GPU NOT AVAILABLE — abort")
        return 2
    cp = get_cupy()
    # A default 512 MiB pool cap (not the CudaBackend re-tune) starves the
    # multi-frame batch; lift it for the profile run only.
    try:
        cp.get_default_memory_pool().set_limit(size=3 * 1024**3)
    except Exception:
        pass

    fits_files = sorted(NGC_DIR.glob("*.fit"))[:n]
    shape = None
    patterns = {}
    for path in fits_files:
        with fits.open(path) as hdul:
            if shape is None:
                shape = hdul[0].data.shape
            patterns[path] = detect_cfa_pattern(hdul[0].header)
    print(f"frames: {n}  shape: {shape}")

    # --- phase A: luminance prep (production call path) ---
    t0 = time.perf_counter()
    mosaics = [_read_image(path, shape) for path in fits_files]
    t_read = time.perf_counter() - t0

    t0 = time.perf_counter()
    lum = prepare_registration_luminance(
        mosaics,
        patterns=[patterns[p] for p in fits_files],
        saturation_limits=[None] * n,
        warm_fraction=0.0,
    )
    cp.cuda.Device().synchronize()
    t_prep = time.perf_counter() - t0

    # --- phase B: batch correlation (production call path) ---
    t0 = time.perf_counter()
    ref = lum[0]
    mov = list(lum[1:])
    results = phase_translation_batch(ref, mov)
    cp.cuda.Device().synchronize()
    t_corr = time.perf_counter() - t0

    print(f"read        {t_read:7.2f}s  ({t_read/n:.3f}s/frame)")
    print(f"prep A     {t_prep:7.2f}s  ({t_prep/n:.3f}s/frame)")
    print(f"corr B     {t_corr:7.2f}s  ({t_corr/(n-1):.3f}s/frame)")
    print(f"A+B        {(t_prep+t_corr):7.2f}s  "
          f"({(t_prep+t_corr)/n:.3f}s/frame)")
    print(f"estimates: {len(results)} (first 3: {results[:3]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
