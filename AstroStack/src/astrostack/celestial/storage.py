"""Celestial catalog storage helpers (HEALPix-ish binning + Parquet/CSV)."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd


def radec_to_healpix(ra: np.ndarray, dec: np.ndarray, nside: int = 64) -> np.ndarray:
    """Simple equal-area-ish binning: returns pixel index 0..nside*nside-1.

    Not a real HEALPix; provides a deterministic spatial bucket for storage.
    """
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    # map dec [-90,90] -> row 0..nside-1
    row = np.clip(((dec + 90.0) / 180.0 * nside).astype(int), 0, nside - 1)
    col = np.clip((ra / 360.0 * nside).astype(int), 0, nside - 1)
    return row * nside + col


def save_catalog(df: pd.DataFrame, path: str) -> str:
    """Save catalog; prefer parquet if pyarrow available, else CSV."""
    try:
        import pyarrow  # noqa: F401
        if path.endswith(".csv"):
            path = path.replace(".csv", ".parquet")
        df.to_parquet(path, index=False)
        return path
    except Exception:
        if not path.endswith(".csv"):
            path = path + ".csv"
        df.to_csv(path, index=False)
        return path


def load_catalog(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        try:
            return pd.read_parquet(path)
        except Exception:
            pass
    return pd.read_csv(path)


__all__ = ["radec_to_healpix", "save_catalog", "load_catalog"]
