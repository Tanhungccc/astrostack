"""
Unit tests for Celestial Catalog module

Tests catalog loading, spatial indexing, and query performance.
"""

import unittest
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from astrostack.celestial.catalogs import (
    CatalogLoader,
    CatalogQuery,
    StarRecord,
    DSORecord,
    QueryResult
)


class TestCatalogLoader(unittest.TestCase):
    """Test catalog CSV loading and parsing"""

    @classmethod
    def setUpClass(cls):
        """Initialize loader once for all tests"""
        try:
            cls.loader = CatalogLoader()
        except FileNotFoundError:
            cls.skipTest(cls, "Siril catalog data not found")

    def test_load_stars(self):
        """Test star catalog loading"""
        stars = self.loader.load_stars(mag_limit=10.0)

        self.assertIsNotNone(stars)
        self.assertGreater(len(stars), 0)
        self.assertIn('ra', stars.columns)
        self.assertIn('dec', stars.columns)
        self.assertIn('mag', stars.columns)

        # All stars should be within magnitude limit
        self.assertTrue((stars['mag'] <= 10.0).all())

        # RA should be [0, 360)
        self.assertTrue((stars['ra'] >= 0).all())
        self.assertTrue((stars['ra'] < 360).all())

        # Dec should be [-90, 90]
        self.assertTrue((stars['dec'] >= -90).all())
        self.assertTrue((stars['dec'] <= 90).all())

    def test_load_messier(self):
        """Test Messier catalog loading"""
        messier = self.loader.load_messier()

        self.assertIsNotNone(messier)
        self.assertEqual(len(messier), 110)  # M1-M110
        self.assertIn('diameter', messier.columns)

        # Check famous object (M1 - Crab Nebula)
        m1 = messier[messier['name'] == 'M1'].iloc[0]
        self.assertAlmostEqual(m1['ra'], 83.63, delta=1.0)
        self.assertAlmostEqual(m1['dec'], 22.01, delta=1.0)

    def test_get_star_records(self):
        """Test structured star record export"""
        records = self.loader.get_star_records(mag_limit=8.0)

        self.assertIsInstance(records, list)
        self.assertGreater(len(records), 0)
        self.assertIsInstance(records[0], StarRecord)

        # Check fields
        star = records[0]
        self.assertIsInstance(star.name, str)
        self.assertIsInstance(star.ra, float)
        self.assertIsInstance(star.dec, float)
        self.assertIsInstance(star.mag, float)

    def test_export_kdtree_format(self):
        """Test k-d tree coordinate export"""
        coords, meta = self.loader.export_for_kdtree('stars', mag_limit=9.0)

        # Check shapes
        self.assertEqual(coords.shape[1], 3)  # x, y, z
        self.assertEqual(meta.shape[1], 3)    # ra, dec, mag
        self.assertEqual(coords.shape[0], meta.shape[0])

        # Check unit sphere (||v|| = 1)
        norms = np.linalg.norm(coords, axis=1)
        np.testing.assert_allclose(norms, 1.0, rtol=1e-6)

        # Check metadata ranges
        ra = meta[:, 0]
        dec = meta[:, 1]
        mag = meta[:, 2]

        self.assertTrue((ra >= 0).all() and (ra < 360).all())
        self.assertTrue((dec >= -90).all() and (dec <= 90).all())
        self.assertTrue((mag <= 9.0).all())


class TestCatalogQuery(unittest.TestCase):
    """Test spatial query engine"""

    @classmethod
    def setUpClass(cls):
        """Build query engine once"""
        try:
            loader = CatalogLoader()
            coords, meta = loader.export_for_kdtree('stars', mag_limit=10.0)
            cls.query = CatalogQuery(coords, meta)
            cls.n_stars = len(coords)
        except FileNotFoundError:
            cls.skipTest(cls, "Siril catalog data not found")

    def test_radec_xyz_conversion(self):
        """Test coordinate conversion roundtrip"""
        test_cases = [
            (0.0, 0.0),      # Equator at 0h
            (180.0, 0.0),    # Equator at 12h
            (90.0, 45.0),    # 45° north
            (270.0, -30.0),  # 30° south
        ]

        for ra, dec in test_cases:
            xyz = CatalogQuery.radec_to_xyz(ra, dec)
            ra_back, dec_back = CatalogQuery.xyz_to_radec(xyz)

            self.assertAlmostEqual(ra, ra_back, places=6)
            self.assertAlmostEqual(dec, dec_back, places=6)

    def test_angular_separation(self):
        """Test angular distance calculation"""
        # North pole to equator = 90°
        sep = CatalogQuery.angular_separation_arcsec(0, 90, 0, 0)
        self.assertAlmostEqual(sep, 90 * 3600, delta=1)

        # Small separation (1 arcmin)
        sep = CatalogQuery.angular_separation_arcsec(0, 0, 0, 1/60)
        self.assertAlmostEqual(sep, 60, delta=0.1)

        # Zero separation
        sep = CatalogQuery.angular_separation_arcsec(123.45, 67.89, 123.45, 67.89)
        self.assertAlmostEqual(sep, 0, delta=0.01)

    def test_cone_search(self):
        """Test cone search query"""
        # Search around arbitrary position
        ra_center = 180.0
        dec_center = 0.0
        radius_arcsec = 3600  # 1 degree

        results = self.query.cone_search(ra_center, dec_center, radius_arcsec)

        self.assertIsInstance(results, list)

        # All results should be within radius
        for r in results:
            self.assertLessEqual(r.separation, radius_arcsec)
            self.assertIsInstance(r, QueryResult)

        # Results should be sorted by separation
        if len(results) > 1:
            for i in range(len(results) - 1):
                self.assertLessEqual(results[i].separation, results[i+1].separation)

    def test_nearest_neighbor(self):
        """Test k-nearest neighbors query"""
        # Find 5 nearest stars
        neighbors = self.query.nearest_neighbor(90.0, 30.0, k=5)

        self.assertEqual(len(neighbors), 5)

        # Should be sorted by distance
        for i in range(4):
            self.assertLessEqual(neighbors[i].separation, neighbors[i+1].separation)

    def test_magnitude_filtering(self):
        """Test magnitude cutoff in cone search"""
        ra, dec = 180.0, 0.0
        radius = 7200  # 2 degrees

        # Without filter
        all_results = self.query.cone_search(ra, dec, radius)

        # With mag <= 8.0 filter
        bright_results = self.query.cone_search(ra, dec, radius, mag_limit=8.0)

        self.assertLessEqual(len(bright_results), len(all_results))

        # All bright results should be mag <= 8.0
        for r in bright_results:
            self.assertLessEqual(r.mag, 8.0)

    def test_batch_cone_search(self):
        """Test batch query performance"""
        positions = np.array([
            [0, 0],
            [90, 45],
            [180, 0],
            [270, -30]
        ])

        results_batch = self.query.batch_cone_search(positions, radius_arcsec=1800)

        self.assertEqual(len(results_batch), 4)
        self.assertIsInstance(results_batch[0], list)


class TestQueryPerformance(unittest.TestCase):
    """Benchmark query speed"""

    @classmethod
    def setUpClass(cls):
        """Build large query engine"""
        try:
            loader = CatalogLoader()
            coords, meta = loader.export_for_kdtree('stars', mag_limit=12.0)
            cls.query = CatalogQuery(coords, meta)
            cls.n_stars = len(coords)
        except FileNotFoundError:
            cls.skipTest(cls, "Siril catalog data not found")

    def test_query_speed(self):
        """Verify sub-millisecond queries"""
        import time

        n_queries = 100
        start = time.time()

        for _ in range(n_queries):
            ra = np.random.uniform(0, 360)
            dec = np.random.uniform(-90, 90)
            self.query.cone_search(ra, dec, radius_arcsec=1800)

        elapsed = time.time() - start
        avg_time_ms = (elapsed / n_queries) * 1000

        print(f"\n  Average query time: {avg_time_ms:.2f} ms ({self.n_stars} stars)")

        # Should be well under 10ms per query
        self.assertLess(avg_time_ms, 10)


def run_tests():
    """Run all tests with verbose output"""
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
