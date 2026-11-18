"""ZEPHYR — standalone reconstruction engine built to beat Siril's Lanczos-4.

Research card: ``reports/research_20261113/04_research_card_zephyr_engine.md``.

This package is deliberately **isolated**: it imports nothing from
``astrostack`` so it can be developed, benchmarked and gated while the main
application build is unfinished.  Nothing here is wired into the production
pipeline yet and no production module imports it.

Stages
------
* :mod:`zephyr.weno` — stage 1 ``FV-WENO6-SYM`` single-frame remapping.
* :mod:`zephyr.steering` — stage 2C closed-form Steering Kernel Regression.
* :mod:`zephyr.blot` — stage 2A derivative-aware Blot winsorization gate.
* :mod:`zephyr.drizzle` — stage 2B adaptive-drop, tile-invariant co-addition.
* :mod:`zephyr.post` — stage 3 SuShi de-ringing and SNR-gated VTV / HSTV.
* :mod:`zephyr.psf_qa` — pixel-free Moffat PSF QA and ringing metrics.
* :mod:`zephyr.competitors` — faithful Siril Lanczos-4 / square-drizzle rivals.
"""

from __future__ import annotations

from zephyr.types import (
    CFA_CODE,
    CFA_FILL,
    CFA_LAYOUT,
    MoffatPSF,
    PostConfig,
    ReconReport,
    SkyStats,
    SteeringConfig,
    WarpConfig,
    ZephyrConfig,
    ZephyrError,
    ZephyrResult,
    channel_of,
    fill_factors,
    forward_matrix_from_source_map,
    robust_sky_stats,
    validate_cfa,
)

__version__ = "0.1.0-dev"

__all__ = [
    "CFA_CODE",
    "CFA_FILL",
    "CFA_LAYOUT",
    "MoffatPSF",
    "PostConfig",
    "ReconReport",
    "SkyStats",
    "SteeringConfig",
    "WarpConfig",
    "ZephyrConfig",
    "ZephyrError",
    "ZephyrResult",
    "__version__",
    "channel_of",
    "fill_factors",
    "forward_matrix_from_source_map",
    "robust_sky_stats",
    "validate_cfa",
]
