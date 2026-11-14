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
that contract (parquet via pandas).  :func:`build_patch` (added 2026-11-09)
downloads a patch through an INJECTABLE ``fetch`` callable (default =
``photometric_calib.query_gaia_field``, which already retries and chunks
hexagonally for wide/faint queries) and writes parquet + ``index.json``
provenance.  Nothing in the solver path touches the network: loading stays
offline, and tests inject a fake fetch.

Also ships :func:`builtin_test_catalog` — a tiny deterministic SYNTHETIC
catalog (fixed seed, not real Gaia data) so tests and smoke runs can solve
offline without any cache present.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from astrostack.errors import WCSBootstrapError

__all__ = [
    "StarCatalog",
    "build_patch",
    "builtin_test_catalog",
    "catalog_cache_root",
    "catalog_cache_path",
    "load_patch_index",
    "find_covering_patches",
    "merge_patch_catalogs",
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




def load_patch_index(cache_root: str | Path | None = None) -> dict:
    """Load ``index.json`` from a Gaia patch cache root (empty dict if missing)."""
    index_path = catalog_cache_root(cache_root) / "index.json"
    if not index_path.exists():
        return {}
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise WCSBootstrapError(
            "wcs_no_catalog",
            f"gaia_patch: index.json unreadable at {index_path} ({exc})",
        ) from exc
    return data if isinstance(data, dict) else {}


def _patch_angular_sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """True angular separation in degrees (RA-wrap/cos(dec) aware)."""
    dra = ((float(ra1) - float(ra2) + 180.0) % 360.0) - 180.0
    ddec = float(dec1) - float(dec2)
    mean_dec = math.radians((float(dec1) + float(dec2)) * 0.5)
    x = dra * math.cos(mean_dec)
    return math.degrees(math.hypot(math.radians(x), math.radians(ddec)))


def find_covering_patches(
    ra: float,
    dec: float,
    radius_deg: float,
    *,
    mag_limit: float | None = None,
    cache_root: str | Path | None = None,
) -> list[dict]:
    """Return index entries for vendored patches covering a query cone."""
    ra = float(ra) % 360.0
    dec = float(dec)
    radius_deg = float(radius_deg)
    index = load_patch_index(cache_root)
    matches: list[dict] = []
    eps = 1e-6
    for key, meta in index.items():
        if not isinstance(meta, dict):
            continue
        try:
            pra = float(meta.get("ra", float("nan")))
            pdec = float(meta.get("dec", float("nan")))
            pradius = float(meta.get("radius_deg", 0.0))
            pmag = meta.get("mag_limit", None)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(pra) and math.isfinite(pdec) and pradius > 0):
            continue
        if mag_limit is not None and pmag is not None and float(pmag) + eps < float(mag_limit):
            continue
        sep = _patch_angular_sep_deg(ra, dec, pra, pdec)
        if sep + radius_deg <= pradius + eps:
            entry = dict(meta)
            entry.setdefault("patch_key", key)
            entry.setdefault("path", f"{key}.parquet")
            entry["_sep_deg"] = sep
            matches.append(entry)
    matches.sort(key=lambda m: (-int(m.get("n_stars", 0)), -float(m.get("radius_deg", 0.0)), m.get("_sep_deg", 0.0)))
    for m in matches:
        m.pop("_sep_deg", None)
    return matches


def merge_patch_catalogs(catalogs: list[StarCatalog]) -> StarCatalog:
    """Concatenate :class:`StarCatalog` patches, deduping by rounded coords."""
    if not catalogs:
        return StarCatalog(stars=np.empty((0, 3), dtype=np.float64), catalog_id="merged-empty")
    rows = []
    seen: set[tuple[int, int, int]] = set()
    catalog_ids = []
    for cat in catalogs:
        cid = getattr(cat, "catalog_id", None)
        if cid:
            catalog_ids.append(str(cid))
        stars = np.asarray(getattr(cat, "stars", np.empty((0, 3))), dtype=np.float64)
        if stars.size == 0 or stars.ndim != 2:
            continue
        for row in stars:
            ra_s = float(row[0]) if row.shape[0] > 0 else float("nan")
            dec_s = float(row[1]) if row.shape[0] > 1 else float("nan")
            gmag = float(row[2]) if row.shape[0] > 2 else float("nan")
            dkey = (int(round(ra_s * 1e6)), int(round(dec_s * 1e6)), int(round(gmag * 1e4)))
            if dkey in seen:
                continue
            seen.add(dkey)
            rows.append(np.asarray(row, dtype=np.float64))
    if not rows:
        return StarCatalog(stars=np.empty((0, 3), dtype=np.float64), catalog_id="+".join(catalog_ids) or "merged-empty")
    return StarCatalog(stars=np.vstack(rows), catalog_id="+".join(catalog_ids) if catalog_ids else "merged")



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


# ---------------------------------------------------------------------------
# Patch builder (network only through the injected ``fetch``; loader stays offline)
# ---------------------------------------------------------------------------

GAIA_LICENSE = "Gaia DR3 (ESA/Gaia/DPAC) - CC BY-NC 3.0 IGO; internal validation only"
GAIA_TAP_SOURCE = "gaiadr3.gaia_source via photometric_calib.query_gaia_field"


# Cone radius per TAP call.  Wide+faint single queries are what makes the
# Gaia archive return HTTP 500 (measured 2026-11-09: r=2.6 deg, G<16 →
# 500s after retries; r=0.9 deg → 2.336 stars in 29 s).  The field is
# therefore tiled; tiles are spaced tile*sqrt(2) so their circumcircles
# cover the lattice cells.
GAIA_TILE_DEG = 0.9


def tile_centers(ra: float, dec: float, radius_deg: float,
                 tile_deg: float = GAIA_TILE_DEG) -> list[tuple[float, float]]:
    """Square-lattice tile centres covering a cone (deduped, RA-wrap safe)."""
    step = tile_deg * math.sqrt(2.0)
    reach = radius_deg + tile_deg
    n = int(math.ceil(reach / step)) + 1
    centres: list[tuple[float, float]] = []
    cos_dec = max(math.cos(math.radians(dec)), 1e-3)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            d_dec = j * step
            d_ra = (i * step) / cos_dec
            if math.hypot(i * step, d_dec) > reach:
                continue
            centres.append(((ra + d_ra) % 360.0, max(-89.9, min(89.9, dec + d_dec))))
    return centres


def _default_fetch(ra: float, dec: float, radius: float, mag_limit: float,
                   *, tile_deg: float = GAIA_TILE_DEG, tile_fetch=None):
    """Tiled TAP fetch, deduped by ``source_id`` (loud on any tile failure).

    A partial catalog would silently bias plate solving, so a failing tile
    is retried once and then re-raised — never dropped.
    """
    from astrostack.photometric_calib import query_gaia_field

    fetch_one = tile_fetch or (lambda c_ra, c_dec, r: query_gaia_field(
        c_ra, c_dec, r, mag_limit=mag_limit, min_bp_rp=-1.0, max_bp_rp=4.0))
    if radius <= tile_deg:
        return fetch_one(ra, dec, radius)

    seen: dict[int, object] = {}
    for index, (c_ra, c_dec) in enumerate(
            tile_centers(ra, dec, radius, tile_deg)):
        try:
            rows = fetch_one(c_ra, c_dec, tile_deg)
        except Exception as first:  # one retry, then loud
            try:
                rows = fetch_one(c_ra, c_dec, tile_deg)
            except Exception as second:
                raise WCSBootstrapError(
                    "wcs_no_catalog",
                    f"gaia_patch: tile {index} ({c_ra:.2f},{c_dec:.2f}) failed "
                    f"twice ({second}) — refusing a partial catalog",
                ) from first
        for star in rows:
            seen[int(getattr(star, "source_id", len(seen)))] = star
    return list(seen.values())


def build_patch(
    ra_center: float,
    dec_center: float,
    *,
    radius_deg: float = 2.6,
    mag_limit: float = 14.0,
    cache_root: str | Path | None = None,
    fetch=None,
    min_stars: int = 100,
    force: bool = False,
) -> Path:
    """Download one Gaia DR3 patch into the cache contract (card 34 §3.2).

    Columns: ``ra``/``dec`` (deg, float64), ``gmag`` (float32, ascending =
    brightest first), plus ``bp_rp``/``parallax`` when the source provides
    them (used by SPCC/colour work).

    Proper motion: NOT applied (``pm_applied=false`` in ``index.json``).
    Rationale: the source query has no pm columns, and at the S30 Pro's
    3.74″/px the accumulated shift for even a 300 mas/yr star over the
    ~10 yr Gaia-epoch difference is 3″ ≈ 0.8 px — below the solver's
    matching radius (1″ floor was already raised in card 34 because the
    centroid error is larger).  Revisit if patches are used for sub-pixel
    astrometry rather than plate solving.

    Default ``mag_limit=14``: measured 2026-11-09 the Gaia archive returns
    HTTP 500 for r=2.6 deg at G<16 (row/serialisation limit) but answers
    G<14 in ~17 s with 5.463 stars in the M45 field — far more than the
    solver/verification/SPCC need (S30 Pro detects to ≈14).  Wider+fainter
    requests go through :func:`tile_centers` (tiles of ``GAIA_TILE_DEG``),
    which never drops a failing tile silently.

    Loud failures: fewer than ``min_stars`` rows, empty source, unwritable
    cache.  Idempotent unless ``force``.
    """
    import json
    from datetime import datetime, timezone

    root = catalog_cache_root(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    path = catalog_cache_path(ra_center, dec_center, cache_root)
    if path.exists() and not force:
        return path

    fetch_fn = fetch or _default_fetch
    stars = list(fetch_fn(ra_center, dec_center, radius_deg, mag_limit))
    if not stars:
        raise WCSBootstrapError(
            "wcs_no_catalog",
            f"gaia_patch.build: source returned 0 stars for "
            f"({ra_center:.3f},{dec_center:.3f}) r={radius_deg}deg "
            f"G<{mag_limit} — refusing to write an empty patch",
        )
    if len(stars) < min_stars:
        raise WCSBootstrapError(
            "wcs_no_catalog",
            f"gaia_patch.build: only {len(stars)} stars (< min_stars="
            f"{min_stars}) for ({ra_center:.3f},{dec_center:.3f}) — check "
            "the field center/radius before trusting the patch",
        )

    import numpy as np
    import pandas as pd

    ra = np.array([float(s.ra) for s in stars], dtype=np.float64)
    dec = np.array([float(s.dec) for s in stars], dtype=np.float64)
    gmag = np.array([float(s.phot_g_mean_mag) for s in stars], dtype=np.float64)
    order = np.argsort(gmag)
    columns = {
        "ra": ra[order],
        "dec": dec[order],
        "gmag": gmag[order].astype(np.float32),
    }
    bp_rp = np.array([getattr(s, "bp_rp", np.nan) for s in stars], dtype=np.float64)[order]
    if np.isfinite(bp_rp).any():
        columns["bp_rp"] = bp_rp.astype(np.float32)
    parallax = np.array([getattr(s, "parallax", np.nan) for s in stars],
                        dtype=np.float64)[order]
    if np.isfinite(parallax).any():
        columns["parallax"] = parallax.astype(np.float32)

    frame = pd.DataFrame(columns)
    frame.to_parquet(path, index=False)

    index_path = root / "index.json"
    index = {}
    if index_path.exists():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            index = {}
    index[path.stem] = {
        "path": path.name,
        "ra": float(ra_center),
        "dec": float(dec_center),
        "radius_deg": float(radius_deg),
        "mag_limit": float(mag_limit),
        "n_stars": int(len(stars)),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "epoch": "J2016.0",
        "pm_applied": False,
        "source": GAIA_TAP_SOURCE,
        "license": GAIA_LICENSE,
        "columns": sorted(frame.columns),
    }
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True),
                          encoding="utf-8")
    return path
