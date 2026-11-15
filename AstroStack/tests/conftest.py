"""Pytest bootstrap: pin threading environment before any numpy import.

OpenBLAS reads ``OPENBLAS_NUM_THREADS`` once at library load.  CLI and GUI
entry points set it before numpy loads; the test suite must see the same
pinned value so measured behaviour matches production (registration and
stacking are memory-bandwidth-bound on AstroStack's target hardware).
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# Cap Numba's prange thread pool like the CLI/GUI entry points (4
# registration workers x N-thread prange regions otherwise oversubscribe 4x).
os.environ.setdefault(
    "NUMBA_NUM_THREADS", str(min(8, max(1, (os.cpu_count() or 2) - 1)))
)

# Hermeticity: the real Siril astrometric pack (card 42 L1) may be installed
# on this machine and would otherwise hijack catalog precedence in unit
# tests that exercise vendored/CSV-cache behaviour.  Tests that verify pack
# behaviour pass an explicit pack path, which overrides this kill-switch.
os.environ["ASTROSTACK_SIRIL_PACK"] = ""
# Same hermeticity for the xp_sampled chunk directory (L1x colour source):
# real chunks installed on this machine would otherwise serve unit tests.
os.environ["ASTROSTACK_SIRIL_XP_DIR"] = ""
