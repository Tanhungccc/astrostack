"""Quality-control measurements (card 50): numbers that describe a linear master.

``beauty_metrics`` is the pure metric core used by the head-to-head harness
against Siril. Nothing here reads files or runs subprocesses, so every number is
reproducible in a unit test.
"""

from astrostack.qc.beauty_metrics import (
    BeautyMetrics,
    as_planes,
    green_luminance,
    measure_master,
    robust_sky,
)

__all__ = ["BeautyMetrics", "as_planes", "green_luminance", "measure_master",
           "robust_sky"]
