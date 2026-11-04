"""
AstroStack Celestial Database Module

Provides plate solving, photometric color calibration, and object annotation
using star catalogs (NOMAD, Gaia, Tycho-2) and deep sky object databases
(Messier, NGC, IC).

Modules:
    catalogs: Star and DSO catalog management
    plate_solving: WCS solution from star patterns
    photometry: Photometric calibration and magnitude measurement
    annotation: Object identification and label drawing
"""

__version__ = "0.1.0"

from .catalogs.loader import CatalogLoader
from .catalogs.query import CatalogQuery
from .plate_solving import PlateMatch, PlateSolution, solve_plate
from .pcc import PCCResult, photometric_color_calibrate
from . import storage

__all__ = [
    "CatalogLoader",
    "CatalogQuery",
    "PlateMatch",
    "PlateSolution",
    "solve_plate",
]
