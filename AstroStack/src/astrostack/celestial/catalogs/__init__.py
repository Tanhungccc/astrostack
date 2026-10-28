"""
Celestial Catalogs Subpackage

Manages loading, indexing, and querying astronomical catalogs for plate solving
and photometric calibration.
"""

from .loader import CatalogLoader, StarRecord, DSORecord
from .query import CatalogQuery, QueryResult

__all__ = [
    "CatalogLoader",
    "StarRecord",
    "DSORecord",
    "CatalogQuery",
    "QueryResult",
]
