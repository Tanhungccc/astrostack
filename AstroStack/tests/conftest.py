"""Pytest bootstrap: pin threading environment before any numpy import.

OpenBLAS reads ``OPENBLAS_NUM_THREADS`` once at library load.  CLI and GUI
entry points set it before numpy loads; the test suite must see the same
pinned value so measured behaviour matches production (registration and
stacking are memory-bandwidth-bound on AstroStack's target hardware).
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
