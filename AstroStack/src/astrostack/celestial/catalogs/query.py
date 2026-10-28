"""
Spatial Catalog Query using k-d Tree

Provides fast nearest-neighbor and cone search queries on celestial catalogs
using scipy's k-d tree for 3D unit sphere indexing.

Key features:
    - Sub-millisecond cone searches (vs linear O(N) scan)
    - Proper spherical geometry handling
    - Batch query support for multiple positions
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy.spatial import cKDTree
from dataclasses import dataclass


@dataclass
class QueryResult:
    """Single catalog match result"""
    index: int  # Index in original catalog
    ra: float  # Right Ascension (degrees)
    dec: float  # Declination (degrees)
    mag: float  # Magnitude
    separation: float  # Angular distance (arcsec)


class CatalogQuery:
    """
    Fast spatial queries on celestial catalogs using k-d tree.

    Uses 3D Cartesian coordinates on unit sphere for efficient nearest-neighbor
    searches. Automatically handles spherical geometry and RA wrap-around.
    """

    def __init__(self, coords_3d: np.ndarray, metadata: np.ndarray):
        """
        Initialize query engine from catalog data.

        Args:
            coords_3d: N×3 array of unit sphere coordinates (x, y, z)
            metadata: N×M array of [ra, dec, mag, ...]
        """
        if coords_3d.shape[0] != metadata.shape[0]:
            raise ValueError("coords_3d and metadata must have same number of rows")

        if coords_3d.shape[1] != 3:
            raise ValueError("coords_3d must be N×3 (x, y, z on unit sphere)")

        self.coords_3d = coords_3d
        self.metadata = metadata  # [ra, dec, mag, ...]

        # Build k-d tree (takes ~1ms for 1000 stars)
        self.kdtree = cKDTree(coords_3d)

    @staticmethod
    def radec_to_xyz(ra_deg: float, dec_deg: float) -> np.ndarray:
        """
        Convert RA/Dec to Cartesian coordinates on unit sphere.

        Args:
            ra_deg: Right Ascension (degrees)
            dec_deg: Declination (degrees)

        Returns:
            [x, y, z] unit vector
        """
        ra_rad = np.deg2rad(ra_deg)
        dec_rad = np.deg2rad(dec_deg)

        x = np.cos(dec_rad) * np.cos(ra_rad)
        y = np.cos(dec_rad) * np.sin(ra_rad)
        z = np.sin(dec_rad)

        return np.array([x, y, z])

    @staticmethod
    def xyz_to_radec(xyz: np.ndarray) -> Tuple[float, float]:
        """
        Convert unit sphere Cartesian to RA/Dec.

        Args:
            xyz: [x, y, z] unit vector

        Returns:
            (ra_deg, dec_deg)
        """
        x, y, z = xyz
        ra_rad = np.arctan2(y, x)
        dec_rad = np.arcsin(z)

        ra_deg = np.rad2deg(ra_rad)
        dec_deg = np.rad2deg(dec_rad)

        # Normalize RA to [0, 360)
        if ra_deg < 0:
            ra_deg += 360

        return ra_deg, dec_deg

    @staticmethod
    def angular_separation_arcsec(
        ra1: float, dec1: float,
        ra2: float, dec2: float
    ) -> float:
        """
        Compute angular separation between two sky positions.

        Uses haversine formula for accuracy at small separations.

        Args:
            ra1, dec1: First position (degrees)
            ra2, dec2: Second position (degrees)

        Returns:
            Angular separation (arcsec)
        """
        ra1_rad = np.deg2rad(ra1)
        dec1_rad = np.deg2rad(dec1)
        ra2_rad = np.deg2rad(ra2)
        dec2_rad = np.deg2rad(dec2)

        # Haversine formula
        d_ra = ra2_rad - ra1_rad
        d_dec = dec2_rad - dec1_rad

        a = (np.sin(d_dec / 2) ** 2 +
             np.cos(dec1_rad) * np.cos(dec2_rad) * np.sin(d_ra / 2) ** 2)
        c = 2 * np.arcsin(np.sqrt(a))

        # Convert to arcsec
        return np.rad2deg(c) * 3600

    def cone_search(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_arcsec: float,
        mag_limit: Optional[float] = None
    ) -> List[QueryResult]:
        """
        Find all catalog entries within cone around position.

        Args:
            ra_deg: Center RA (degrees)
            dec_deg: Center Dec (degrees)
            radius_arcsec: Search radius (arcsec)
            mag_limit: Optional magnitude cutoff (brighter than)

        Returns:
            List of QueryResult, sorted by separation
        """
        # Convert query position to 3D
        query_xyz = self.radec_to_xyz(ra_deg, dec_deg)

        # Convert radius to chord distance on unit sphere
        # For small angles: chord ≈ 2 * sin(angle / 2)
        radius_rad = np.deg2rad(radius_arcsec / 3600)
        chord_dist = 2 * np.sin(radius_rad / 2)

        # Query k-d tree
        indices = self.kdtree.query_ball_point(query_xyz, r=chord_dist)

        if len(indices) == 0:
            return []

        # Build results
        results = []
        for idx in indices:
            cat_ra, cat_dec, cat_mag = self.metadata[idx][:3]

            # Compute exact angular separation
            sep_arcsec = self.angular_separation_arcsec(
                ra_deg, dec_deg, cat_ra, cat_dec
            )

            # Apply magnitude filter
            if mag_limit is not None and cat_mag > mag_limit:
                continue

            # Verify within radius (k-d tree can have false positives at boundaries)
            if sep_arcsec <= radius_arcsec:
                results.append(QueryResult(
                    index=idx,
                    ra=cat_ra,
                    dec=cat_dec,
                    mag=cat_mag,
                    separation=sep_arcsec
                ))

        # Sort by separation
        results.sort(key=lambda r: r.separation)

        return results

    def nearest_neighbor(
        self,
        ra_deg: float,
        dec_deg: float,
        k: int = 1
    ) -> List[QueryResult]:
        """
        Find k nearest catalog entries to position.

        Args:
            ra_deg: Query RA (degrees)
            dec_deg: Query Dec (degrees)
            k: Number of neighbors

        Returns:
            List of k nearest QueryResult, sorted by separation
        """
        query_xyz = self.radec_to_xyz(ra_deg, dec_deg)

        # Query k-d tree for k nearest
        distances, indices = self.kdtree.query(query_xyz, k=k)

        # Handle single result vs multiple
        if k == 1:
            distances = [distances]
            indices = [indices]

        results = []
        for dist, idx in zip(distances, indices):
            cat_ra, cat_dec, cat_mag = self.metadata[idx][:3]

            # Compute exact separation (dist is chord, not angle)
            sep_arcsec = self.angular_separation_arcsec(
                ra_deg, dec_deg, cat_ra, cat_dec
            )

            results.append(QueryResult(
                index=idx,
                ra=cat_ra,
                dec=cat_dec,
                mag=cat_mag,
                separation=sep_arcsec
            ))

        return results

    def batch_cone_search(
        self,
        positions: np.ndarray,
        radius_arcsec: float,
        mag_limit: Optional[float] = None
    ) -> List[List[QueryResult]]:
        """
        Perform cone search for multiple positions at once.

        Args:
            positions: N×2 array of [ra, dec] in degrees
            radius_arcsec: Search radius (arcsec)
            mag_limit: Optional magnitude cutoff

        Returns:
            List of N result lists (one per input position)
        """
        return [
            self.cone_search(ra, dec, radius_arcsec, mag_limit)
            for ra, dec in positions
        ]

    def count_in_region(
        self,
        ra_center: float,
        dec_center: float,
        fov_degrees: float,
        mag_limit: Optional[float] = None
    ) -> int:
        """
        Count catalog entries in rectangular field of view.

        Args:
            ra_center, dec_center: Field center (degrees)
            fov_degrees: Field of view (degrees, square)
            mag_limit: Optional magnitude cutoff

        Returns:
            Number of entries in region
        """
        # Convert FOV to radius for circular approximation
        # (conservative: inscribes square in circle)
        radius_arcsec = fov_degrees * 3600 * np.sqrt(2) / 2

        matches = self.cone_search(ra_center, dec_center, radius_arcsec, mag_limit)

        # Exact rectangular filter
        half_fov = fov_degrees / 2
        ra_min = ra_center - half_fov
        ra_max = ra_center + half_fov
        dec_min = dec_center - half_fov
        dec_max = dec_center + half_fov

        count = 0
        for match in matches:
            if (ra_min <= match.ra <= ra_max and
                dec_min <= match.dec <= dec_max):
                count += 1

        return count


if __name__ == "__main__":
    # Test query engine
    from .loader import CatalogLoader

    # Load catalog
    loader = CatalogLoader()
    coords, meta = loader.export_for_kdtree('stars', mag_limit=10.0)

    # Build query engine
    query = CatalogQuery(coords, meta)

    print("=== Cone Search Test ===")
    # Search around Polaris (RA=37.95°, Dec=89.26°)
    results = query.cone_search(37.95, 89.26, radius_arcsec=1800)  # 30 arcmin
    print(f"Found {len(results)} stars within 30' of Polaris")
    for i, r in enumerate(results[:5]):
        print(f"  {i+1}. RA={r.ra:.2f}° Dec={r.dec:.2f}° mag={r.mag:.1f} sep={r.separation:.1f}\"")

    print("\n=== Nearest Neighbor Test ===")
    # Find 5 nearest stars to arbitrary position
    neighbors = query.nearest_neighbor(180.0, 0.0, k=5)
    print(f"5 nearest stars to RA=180° Dec=0°:")
    for i, n in enumerate(neighbors):
        print(f"  {i+1}. RA={n.ra:.2f}° Dec={n.dec:.2f}° mag={n.mag:.1f} sep={n.separation:.1f}\"")

    print("\n=== Field Count Test ===")
    # Count stars in 1° field
    count = query.count_in_region(180.0, 0.0, fov_degrees=1.0, mag_limit=8.0)
    print(f"Stars (mag <= 8.0) in 1° field centered at RA=180° Dec=0°: {count}")
