"""
Celestial Catalog Loader

Parses CSV catalogs (stars, Messier, NGC, IC) from Siril format and loads them
into memory with spatial indexing for fast queries.

Supported formats:
    - stars.csv: Bright star catalog (name, ra, dec, mag, pmra, pmdec)
    - messier.csv: Messier objects (M1-M110)
    - ngc.csv: New General Catalogue
    - ic.csv: Index Catalogue
    - constellations.csv: Star patterns for overlays

Reference: siril-master/data/*.csv
"""

import os
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class StarRecord:
    """Single star entry from catalog"""
    name: str
    ra: float  # Right Ascension (degrees, J2000)
    dec: float  # Declination (degrees, J2000)
    mag: float  # Visual magnitude
    pmra: float = 0.0  # Proper motion RA (mas/year)
    pmdec: float = 0.0  # Proper motion Dec (mas/year)
    alias: str = ""  # Alternative names


@dataclass
class DSORecord:
    """Deep Sky Object entry (Messier/NGC/IC)"""
    name: str
    ra: float  # Right Ascension (degrees)
    dec: float  # Declination (degrees)
    diameter: float  # Angular size (arcmin)
    mag: float  # Integrated magnitude
    alias: str = ""  # Cross-references (e.g., "NGC1952")


class CatalogLoader:
    """
    Load and manage astronomical catalogs from CSV files.

    Handles Siril-format catalogs with coordinate parsing, proper motion,
    and spatial indexing preparation.
    """

    def __init__(self, data_dir: Optional[str] = None):
        """
        Initialize catalog loader.

        Args:
            data_dir: Path to catalog directory. If None, uses siril-master/data/
        """
        if data_dir is None:
            # Default to siril-master/data/ if available
            project_root = Path(__file__).parent.parent.parent.parent.parent
            data_dir = project_root / "siril-master" / "data"

        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Catalog directory not found: {self.data_dir}")

        # Cached catalogs
        self._stars: Optional[pd.DataFrame] = None
        self._messier: Optional[pd.DataFrame] = None
        self._ngc: Optional[pd.DataFrame] = None
        self._ic: Optional[pd.DataFrame] = None
        self._openngc: Optional[pd.DataFrame] = None
        self._constellations: Optional[pd.DataFrame] = None

    def load_stars(self, mag_limit: float = 12.0) -> pd.DataFrame:
        """
        Load star catalog with magnitude filtering.

        Args:
            mag_limit: Only include stars brighter than this (lower = brighter)

        Returns:
            DataFrame with columns: name, ra, dec, mag, pmra, pmdec, alias
        """
        if self._stars is None:
            csv_path = self.data_dir / "stars.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"Star catalog not found: {csv_path}")

            df = pd.read_csv(csv_path)

            # Fill missing values
            df['pmra'] = df['pmra'].fillna(0.0)
            df['pmdec'] = df['pmdec'].fillna(0.0)
            df['alias'] = df['alias'].fillna('')

            # Validate coordinates
            df = df[(df['ra'] >= 0) & (df['ra'] < 360)]
            df = df[(df['dec'] >= -90) & (df['dec'] <= 90)]

            self._stars = df

        # Apply magnitude filter
        return self._stars[self._stars['mag'] <= mag_limit].copy()

    def load_messier(self) -> pd.DataFrame:
        """
        Load Messier catalog (M1-M110).

        Returns:
            DataFrame with columns: name, ra, dec, diameter, mag, alias
        """
        if self._messier is None:
            csv_path = self.data_dir / "messier.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"Messier catalog not found: {csv_path}")

            df = pd.read_csv(csv_path)
            df['alias'] = df['alias'].fillna('')
            self._messier = df

        return self._messier.copy()

    def load_ngc(self, mag_limit: float = 15.0) -> pd.DataFrame:
        """
        Load NGC catalog with magnitude filtering.

        Args:
            mag_limit: Only include objects brighter than this

        Returns:
            DataFrame with columns: name, ra, dec, diameter, mag, alias
        """
        if self._ngc is None:
            csv_path = self.data_dir / "ngc.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"NGC catalog not found: {csv_path}")

            df = pd.read_csv(csv_path)
            df['alias'] = df['alias'].fillna('')
            self._ngc = df

        return self._ngc[self._ngc['mag'] <= mag_limit].copy()

    def load_ic(self, mag_limit: float = 15.0) -> pd.DataFrame:
        """
        Load IC catalog with magnitude filtering.

        Args:
            mag_limit: Only include objects brighter than this

        Returns:
            DataFrame with columns: name, ra, dec, diameter, mag, alias
        """
        if self._ic is None:
            csv_path = self.data_dir / "ic.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"IC catalog not found: {csv_path}")

            df = pd.read_csv(csv_path)
            df['alias'] = df['alias'].fillna('')
            self._ic = df

        return self._ic[self._ic['mag'] <= mag_limit].copy()

    def load_openngc(self, mag_limit: float = 99.0) -> pd.DataFrame:
        """Load OpenNGC-imported catalog (openngc.csv)."""
        if self._openngc is None:
            csv_path = self.data_dir / "openngc.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"OpenNGC catalog not found: {csv_path}")
            df = pd.read_csv(csv_path)
            df['alias'] = df['alias'].fillna('')
            self._openngc = df
        return self._openngc[self._openngc['mag'] <= mag_limit].copy()

    def get_star_records(self, mag_limit: float = 12.0) -> List[StarRecord]:
        """
        Get star catalog as structured records.

        Args:
            mag_limit: Magnitude cutoff

        Returns:
            List of StarRecord objects
        """
        df = self.load_stars(mag_limit)
        return [
            StarRecord(
                name=row['name'],
                ra=row['ra'],
                dec=row['dec'],
                mag=row['mag'],
                pmra=row['pmra'],
                pmdec=row['pmdec'],
                alias=row['alias']
            )
            for _, row in df.iterrows()
        ]

    def get_dso_records(
        self,
        catalogs: List[str] = ['messier', 'ngc', 'ic'],
        mag_limit: float = 15.0
    ) -> List[DSORecord]:
        """
        Get deep sky objects from selected catalogs.

        Args:
            catalogs: List of catalog names to load
            mag_limit: Magnitude cutoff

        Returns:
            Combined list of DSORecord objects
        """
        records = []

        if 'messier' in catalogs:
            df = self.load_messier()
            records.extend([
                DSORecord(
                    name=row['name'],
                    ra=row['ra'],
                    dec=row['dec'],
                    diameter=row['diameter'],
                    mag=row['mag'],
                    alias=row['alias']
                )
                for _, row in df.iterrows()
            ])

        if 'ngc' in catalogs:
            df = self.load_ngc(mag_limit)
            records.extend([
                DSORecord(
                    name=row['name'],
                    ra=row['ra'],
                    dec=row['dec'],
                    diameter=row['diameter'],
                    mag=row['mag'],
                    alias=row['alias']
                )
                for _, row in df.iterrows()
            ])

        if 'openngc' in catalogs:
            try:
                df = self.load_openngc(mag_limit)
                records.extend([
                    DSORecord(
                        name=row['name'],
                        ra=row['ra'],
                        dec=row['dec'],
                        diameter=row['diameter'],
                        mag=row['mag'],
                        alias=row['alias']
                    )
                    for _, row in df.iterrows()
                ])
            except FileNotFoundError:
                pass

        if 'ic' in catalogs:
            df = self.load_ic(mag_limit)
            records.extend([
                DSORecord(
                    name=row['name'],
                    ra=row['ra'],
                    dec=row['dec'],
                    diameter=row['diameter'],
                    mag=row['mag'],
                    alias=row['alias']
                )
                for _, row in df.iterrows()
            ])

        return records

    def export_for_kdtree(
        self,
        catalog_type: str = 'stars',
        mag_limit: float = 12.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Export catalog coordinates for scipy k-d tree construction.

        Args:
            catalog_type: 'stars', 'messier', 'ngc', or 'ic'
            mag_limit: Magnitude cutoff

        Returns:
            (coords_3d, metadata) where:
                coords_3d: N×3 array of unit sphere (x, y, z)
                metadata: N×M array of [ra, dec, mag, ...]
        """
        if catalog_type == 'stars':
            df = self.load_stars(mag_limit)
        elif catalog_type == 'messier':
            df = self.load_messier()
        elif catalog_type == 'ngc':
            df = self.load_ngc(mag_limit)
        elif catalog_type == 'openngc':
            df = self.load_openngc(mag_limit)
        elif catalog_type == 'ic':
            df = self.load_ic(mag_limit)
        else:
            raise ValueError(f"Unknown catalog type: {catalog_type}")

        # Convert RA/Dec to Cartesian coordinates on unit sphere
        ra_rad = np.deg2rad(df['ra'].values)
        dec_rad = np.deg2rad(df['dec'].values)

        x = np.cos(dec_rad) * np.cos(ra_rad)
        y = np.cos(dec_rad) * np.sin(ra_rad)
        z = np.sin(dec_rad)

        coords_3d = np.column_stack([x, y, z])

        # Metadata: [ra, dec, mag]
        metadata = df[['ra', 'dec', 'mag']].values

        return coords_3d, metadata


if __name__ == "__main__":
    # Test loader
    loader = CatalogLoader()

    print("=== Star Catalog ===")
    stars = loader.load_stars(mag_limit=8.0)
    print(f"Loaded {len(stars)} stars (mag <= 8.0)")
    print(stars.head())

    print("\n=== Messier Catalog ===")
    messier = loader.load_messier()
    print(f"Loaded {len(messier)} Messier objects")
    print(messier.head())

    print("\n=== k-d Tree Export ===")
    coords, meta = loader.export_for_kdtree('stars', mag_limit=10.0)
    print(f"Exported {len(coords)} stars as 3D coords")
    print(f"Coords shape: {coords.shape}, Metadata shape: {meta.shape}")
