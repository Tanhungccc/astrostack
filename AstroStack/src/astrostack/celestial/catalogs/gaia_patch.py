"""Offline Gaia DR3 patch catalog: injectable source + cache contract.

Card 34 §3 (design) + task item 1: the plate solver takes its catalog as an
INJECTABLE dataclass — nothing here touches the network.  For real use the
per-field Gaia DR3 patch cache is:

    data/catalogs/gaia_dr3/v1/
      {patch_key}.parquet      # patch_key = f"{ra:06.2f}_{dec:+06.2f}" (deg)
      index.json               # build date, epoch, license, density metadata

with columns ``ra``/``dec`` (deg), ``gmag`` (float32, ascending at build
time), optional ``pmra``/``pmdec`` (mas/yr, proper-motion corrected to the
build epoch at build time — card §3.2).  :func:`load_cached_patch` reads
that contract (parquet via pandas); :func:`build` (Gaia TAP download,
reusing ``query_gaia_field``'s retry + hexagon chunking) is deliberately NOT
implemented here — offline mandate, wired in a later item.

Also ships :func:`builtin_test_catalog` — a tiny deterministic SYNTHETIC
catalog (fixed seed, not real Gaia data) so tests and smoke runs can solve
offline without any cache present.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from astrostack.errors import WCSBootstrapError

__all__ = [
    "StarCatalog",
    "builtin_test_catalog",
    "catalog_cache_root",
    "catalog_cache_path",
    "load_cached_patch",
]

# Card 34 §3.2 cache layout, relative to the repository root.
CACHE_RELATIVE_PATH = Path("data") / "catalogs" / "gaia_dr3" / "v1"


def _project_root() -> Path:
    # .../src/astrostack/celestial/catalogs/gaia_patch.py -> repo root
    return Path(__file__).resolve().parents[4]


def catalog_cache_root(cache_root: str | Path | None = None) -> Path:
    """Root directory of the per-field patch cache (card 34 §3.2)."""
    return Path(cache_root) if cache_root is not None else _project_root() / CACHE_RELATIVE_PATH


def catalog_cache_path(ra: float, dec: float, cache_root: str | Path | None = None) -> Path:
    """Parquet path of the patch covering ``(ra, dec)`` — the cache contract.

    ``patch_key = f"{ra:06.2f}_{dec:+06.2f}"`` (degrees, card §3.2).
    """
    patch_key = f"{float(ra):06.2f}_{float(dec):+06.2f}"
    return catalog_cache_root(cache_root) / f"{patch_key}.parquet"


@dataclass(frozen=True)
class StarCatalog:
    """Injectable catalog source for the plate solver (task item 1).

    ``stars``: (M, >=2) array — column 0/1 ra/dec degrees; an optional
    column 2 carries the magnitude (ascending = brightest first).  ``cone``
    returns the stars within ``radius_deg`` of ``(ra, dec)`` (haversine,
    RA-wrap safe), magnitude-sorted and capped at ``max_stars`` when a
    magnitude column exists.
    """

    stars: np.ndarray
    catalog_id: str = "builtin"

    def cone(
        self, ra: float, dec: float, radius_deg: float, *, max_stars: int | None = None
    ) -> np.ndarray:
        stars = np.asarray(self.stars, dtype=np.float64)
        if stars.ndim != 2 or stars.shape[1] < 2 or len(stars) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        ra_s = np.radians(stars[:, 0])
        dec_s = np.radians(stars[:, 1])
        ra0r, dec0r = math.radians(ra), math.radians(dec)
        sin_ddec = np.sin((dec_s - dec0r) / 2.0)
        sin_dra = np.sin((ra_s - ra0r) / 2.0)
        a = sin_ddec**2 + math.cos(dec0r) * np.cos(dec_s) * sin_dra**2
        sep = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
        idx = np.nonzero(sep <= math.radians(radius_deg))[0]
        if stars.shape[1] >= 3:
            idx = idx[np.argsort(stars[idx, 2])]  # brightest first
            if max_stars is not None:
                idx = idx[: int(max_stars)]
        return stars[idx]


def load_cached_patch(
    ra: float,
    dec: float,
    *,
    cache_root: str | Path | None = None,
    catalog_id: str | None = None,
) -> StarCatalog:
    """Load the cached Gaia patch covering ``(ra, dec)`` (card 34 §3.2/§11).

    Raises ``WCSBootstrapError("wcs_no_catalog")`` when the patch file is
    absent (message names the build step, card §11 wording) or unreadable —
    never a silent empty catalog.
    """
    path = catalog_cache_path(ra, dec, cache_root)
    if not path.exists():
        raise WCSBootstrapError(
            "wcs_no_catalog",
            f"quadhash: no catalog patch for ({ra:.4f},{dec:.4f}) — "
            f"run gaia_patch.build (expected cache file {path})",
        )
    try:
        import pandas as pd

        frame = pd.read_parquet(path)
    except Exception as exc:  # loud: unreadable cache is a typed failure
        raise WCSBootstrapError(
            "wcs_no_catalog",
            f"quadhash: catalog patch {path} is unreadable ({exc}) — "
            "rebuild the gaia_patch cache (pyarrow engine required)",
        ) from exc
    columns = [c for c in ("ra", "dec", "gmag") if c in frame.columns]
    if "ra" not in frame.columns or "dec" not in frame.columns:
        raise WCSBootstrapError(
            "wcs_no_catalog",
            f"quadhash: catalog patch {path} lacks ra/dec columns",
        )
    stars = frame[columns].to_numpy(dtype=np.float64)
    return StarCatalog(stars=stars, catalog_id=catalog_id or path.stem)


def builtin_test_catalog(
    *,
    center: tuple[float, float] = (57.15, 24.11),
    span_deg: float = 2.6,
    n_stars: int = 900,
    seed: int = 34,
) -> StarCatalog:
    """Tiny deterministic SYNTHETIC catalog (NOT real Gaia data).

    Task item 1: ships a small built-in catalog so solver tests and smoke
    runs work fully offline.  A uniform random field (fixed seed) around
    ``center`` wide enough to cover the restricted cone for a 0.5 deg seed
    error (task T2) plus the Seestar half-diagonal FOV.  Magnitudes are
    synthetic ascending-sorted ranks so the brightest-N skim path is
    exercised.
    """
    rng = np.random.default_rng(seed)
    ra = center[0] + rng.uniform(-span_deg / 2.0, span_deg / 2.0, n_stars) / math.cos(
        math.radians(center[1])
    )
    dec = np.clip(
        center[1] + rng.uniform(-span_deg / 2.0, span_deg / 2.0, n_stars), -89.9, 89.9
    )
    gmag = np.sort(rng.uniform(6.0, 16.0, n_stars))
    rng.shuffle(gmag)  # positions are random anyway; keep mag uncorrelated
    return StarCatalog(
        stars=np.column_stack((ra, dec, gmag)), catalog_id="builtin-synthetic"
    )
