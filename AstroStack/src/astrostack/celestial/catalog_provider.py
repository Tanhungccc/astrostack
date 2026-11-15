"""Offline-first catalog access abstraction for Gaia-backed consumers.

Unifies catalog queries for PCC (``photometric_calib``) and plate-solve
bootstrap behind one typed interface with explicit source precedence and
fail-loud offline behavior.

Precedence (P1 plan):
  1. Vendored Gaia DR3 patch store ``data/catalogs/gaia_dr3/v1`` (parquet +
     ``index.json``) via ``gaia_patch.find_covering_patches``.
  2. Local CSV cache ``~/.astrostack/gaia_cache`` (``query_gaia_field`` cache
     format ``gaia_{ra:.4f}_{dec:.4f}_{radius:.3f}_{mag:.1f}.csv``).
  3. Network (Gaia TAP via ``astroquery``) only when ``allow_network=True``
     and not in offline mode.

Offline mode: ``ASTROSTACK_GAIA_OFFLINE`` truthy (``1/true/yes/on``) or
``offline=True`` => network is never contacted.  If no local source satisfies
the requested cone, :class:`CatalogCoverageError` is raised (no silent empty
success) unless the caller explicitly requests ``allow_empty=True``.
"""

# CAP-EXCEED(file>400): the precedence ladder (vendored/Siril-pack/CSV/
# network) plus coverage/preflight are one contract per plan card 42 §3 —
# splitting sources into separate modules would fork the precedence logic.

from __future__ import annotations

import csv as _csv
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from astrostack.errors import StackError

logger = logging.getLogger(__name__)

_TRUTHY = {"1", "true", "yes", "on"}


def is_gaia_offline(env: dict[str, str] | None = None) -> bool:
    """Return True when Gaia network access must be disabled."""
    src = os.environ if env is None else env
    return str(src.get("ASTROSTACK_GAIA_OFFLINE", "")).strip().lower() in _TRUTHY


class CatalogCoverageError(StackError):
    """No local catalog source covers the requested field in offline/strict mode."""

    def __init__(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        mag_limit: float | None,
        detail: str,
        *,
        remediation: str | None = None,
    ) -> None:
        self.ra_deg = float(ra_deg)
        self.dec_deg = float(dec_deg)
        self.radius_deg = float(radius_deg)
        self.mag_limit = mag_limit
        self.remediation = remediation or (
            "Provide a Gaia DR3 patch under data/catalogs/gaia_dr3/v1 "
            "(parquet+index.json) or a covering CSV in ~/.astrostack/gaia_cache, "
            "or enable network explicitly."
        )
        msg = (
            f"catalog coverage unavailable for field "
            f"RA={self.ra_deg:.6f} Dec={self.dec_deg:.6f} "
            f"radius={self.radius_deg:.4f} deg"
        )
        if mag_limit is not None:
            msg += f" mag_limit<={float(mag_limit):.2f}"
        msg += f": {detail}. Remediation: {self.remediation}"
        super().__init__(msg)


@dataclass(frozen=True)
class CatalogRecord:
    """Typed catalog star record (Gaia-oriented, schema-tolerant)."""

    ra: float
    dec: float
    phot_g_mean_mag: float | None = None
    bp_rp: float | None = None
    source_id: int | None = None
    phot_bp_mean_mag: float | None = None
    phot_rp_mean_mag: float | None = None
    parallax: float | None = None
    pmra: float | None = None
    pmdec: float | None = None

    @property
    def gmag(self) -> float | None:
        return self.phot_g_mean_mag


@dataclass(frozen=True)
class CatalogProvenance:
    """Provenance for a catalog query result."""

    source: str  # local_patch | local_csv_cache | network | local_none
    patch_keys: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()
    epoch: str | None = None
    pm_applied: bool | None = None
    row_count: int = 0
    query: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CoverageInfo:
    """Coverage assessment for a requested cone against local sources."""

    covered: bool
    source: str | None
    detail: str
    patch_keys: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()

    @property
    def patch_key(self) -> str | None:
        return self.patch_keys[0] if self.patch_keys else None

@dataclass
class CatalogQueryResult:
    """Result of a cone query: typed records + provenance."""

    records: list[CatalogRecord]
    provenance: CatalogProvenance
    coverage: CoverageInfo | None = None

    def __iter__(self):
        return iter(self.records)

    def __len__(self) -> int:
        return len(self.records)

    def to_gaia_stars(self) -> list[Any]:
        """Convert records to ``photometric_calib.GaiaStar`` instances."""
        from astrostack.photometric_calib import GaiaStar

        out: list[GaiaStar] = []
        for r in self.records:
            g = r.phot_g_mean_mag
            if g is None or not math.isfinite(float(g)):
                continue
            bp = r.phot_bp_mean_mag
            rp = r.phot_rp_mean_mag
            bp_rp = r.bp_rp
            if bp_rp is None and bp is not None and rp is not None:
                try:
                    bp_rp = float(bp) - float(rp)
                except Exception:
                    bp_rp = None
            sid = r.source_id if r.source_id is not None else -1
            out.append(
                GaiaStar(
                    source_id=int(sid),
                    ra=float(r.ra),
                    dec=float(r.dec),
                    phot_g_mean_mag=float(g),
                    phot_bp_mean_mag=float(bp) if bp is not None else float("nan"),
                    phot_rp_mean_mag=float(rp) if rp is not None else float("nan"),
                    bp_rp=float(bp_rp) if bp_rp is not None else float("nan"),
                    parallax=float(r.parallax) if r.parallax is not None else float("nan"),
                )
            )
        return out

    def to_star_catalog(self, catalog_id: str | None = None) -> Any:
        """Convert records to ``gaia_patch.StarCatalog`` (ra, dec, gmag)."""
        from astrostack.celestial.catalogs.gaia_patch import StarCatalog

        rows = []
        for r in self.records:
            g = r.phot_g_mean_mag
            if g is None or not math.isfinite(float(g)):
                continue
            rows.append((float(r.ra), float(r.dec), float(g)))
        arr = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 3), dtype=np.float64)
        cid = catalog_id or (self.provenance.patch_keys[0] if self.provenance.patch_keys else self.provenance.source)
        return StarCatalog(stars=arr, catalog_id=str(cid))


def _angular_sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """True angular separation in degrees (RA wrap, cos(dec) aware)."""
    dra = ((float(ra1) - float(ra2) + 180.0) % 360.0) - 180.0
    ddec = float(dec1) - float(dec2)
    mean_dec = math.radians((float(dec1) + float(dec2)) * 0.5)
    x = dra * math.cos(mean_dec)
    return math.degrees(math.hypot(math.radians(x), math.radians(ddec)))


def _in_cone(ra: float, dec: float, cra: float, cdec: float, radius_deg: float) -> bool:
    return _angular_sep_deg(ra, dec, cra, cdec) <= float(radius_deg) + 1e-9


def _safe_float(v: Any) -> float | None:
    try:
        if v is None:
            return None
        fv = float(v)
        return fv if math.isfinite(fv) else None
    except Exception:
        return None


def _safe_int(v: Any) -> int | None:
    try:
        if v is None:
            return None
        if isinstance(v, float) and math.isnan(v):
            return None
        return int(v)
    except Exception:
        return None


def _default_siril_pack_path() -> Path | None:
    """Default Siril astrometric pack location (env > repo data > user dir)."""
    import os

    env = os.environ.get("ASTROSTACK_SIRIL_PACK")
    if env is not None:
        # Empty string explicitly disables the pack (hermetic tests /
        # opt-out); a non-empty value pins an explicit pack location.
        return Path(env) if env.strip() else None
    candidates = [
        Path(__file__).resolve().parents[3] / "data" / "catalogs" / "siril" / "siril_cat_healpix8_astro.dat",
        Path.home() / ".astrostack" / "siril_packs" / "siril_cat_healpix8_astro.dat",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _default_siril_xp_dir() -> Path:
    """Default directory holding installed Siril xp_sampled chunks (L1x)."""
    import os

    env = os.environ.get("ASTROSTACK_SIRIL_XP_DIR")
    if env is not None:
        # Empty string disables the xp pack (hermetic tests / opt-out).
        return Path(env) if env.strip() else Path("/nonexistent")
    candidates = [
        Path(__file__).resolve().parents[3] / "data" / "catalogs" / "siril",
        Path.home() / ".astrostack" / "siril_packs",
    ]
    for c in candidates:
        if c.is_dir() and any(c.glob("siril_cat*_healpix*_xpsamp_*.dat")):
            return c
    return Path("/nonexistent")


class GaiaCatalogProvider:
    """Offline-first Gaia catalog provider with explicit precedence."""

    def __init__(
        self,
        *,
        vendored_root: str | Path | None = None,
        csv_cache_dir: str | Path | None = None,
        offline: bool | None = None,
        allow_network: bool = False,
        siril_pack_path: str | Path | None = None,
        siril_xp_dir: str | Path | None = None,
    ) -> None:
        self.vendored_root = Path(vendored_root) if vendored_root is not None else None
        self.csv_cache_dir = (
            Path(csv_cache_dir) if csv_cache_dir is not None else (Path.home() / ".astrostack" / "gaia_cache")
        )
        self.siril_pack_path = (
            Path(siril_pack_path)
            if siril_pack_path is not None
            else _default_siril_pack_path()
        )
        self.siril_xp_dir = (
            Path(siril_xp_dir) if siril_xp_dir is not None else _default_siril_xp_dir()
        )
        self._offline = offline
        self.allow_network = bool(allow_network)

    @property
    def offline(self) -> bool:
        return bool(self._offline) if self._offline is not None else is_gaia_offline()

    def _siril_xp_collection(self):
        from astrostack.celestial.catalogs.siril_pack import SirilXpPackCollection

        if getattr(self, "_siril_xp_cache", None) is None:
            self._siril_xp_cache = SirilXpPackCollection(self.siril_xp_dir)
        return self._siril_xp_cache

    def _query_siril_xp(
        self, ra_deg: float, dec_deg: float, radius_deg: float, mag_limit: float | None
    ) -> CatalogQueryResult | None:
        """L1x source: Siril xp_sampled chunks — positions + BP-RP colour."""
        if self.siril_xp_dir is None:
            return None
        try:
            col = self._siril_xp_collection()
            if not col:
                return None
            decoded = col.cone_search_decoded(
                ra_deg, dec_deg, radius_deg, mag_limit=mag_limit
            )
        except Exception as exc:
            logger.warning("Siril xp pack unreadable %s: %s", self.siril_xp_dir, exc)
            return None
        if decoded is None or decoded["ra"].size == 0:
            return None
        from astrostack.celestial.catalogs.siril_pack import xp_sampled_to_bp_rp

        g = np.asarray(decoded["g_mag"], dtype=np.float64)
        xp_flux = decoded.get("xp_flux")
        if xp_flux is not None and xp_flux.size:
            bp_rp = xp_sampled_to_bp_rp(
                xp_flux, np.asarray(decoded["xp_wavelengths_nm"], dtype=np.float64)
            )
        else:
            bp_rp = np.full(decoded["ra"].size, np.nan)
        records = [
            CatalogRecord(
                ra=float(r),
                dec=float(d),
                phot_g_mean_mag=float(g[i]) if math.isfinite(g[i]) else None,
                pmra=float(pm_r) if math.isfinite(pm_r) else None,
                pmdec=float(pm_d) if math.isfinite(pm_d) else None,
                bp_rp=float(bprp) if math.isfinite(bprp) else None,
            )
            for i, (r, d, pm_r, pm_d, bprp) in enumerate(
                zip(
                    decoded["ra"], decoded["dec"],
                    decoded["pm_ra_mas_yr"], decoded["pm_dec_mas_yr"], bp_rp,
                )
            )
        ]
        col2 = self._siril_xp_collection()
        chunks = [str(col2._files[c]) for c in col2._touching_chunks(
            ra_deg, dec_deg, radius_deg
        )]
        prov = CatalogProvenance(
            source="siril_pack",
            patch_keys=tuple(Path(c).name for c in chunks),
            paths=tuple(chunks),
            epoch="J2016.0",
            pm_applied=False,
            row_count=len(records),
            query=self._query_params(ra_deg, dec_deg, radius_deg, mag_limit, None),
        )
        logger.info(
            "Siril xp pack: %d stars (BP-RP decoded) from %d chunks",
            len(records), len(chunks),
        )
        return CatalogQueryResult(records=records, provenance=prov)

    def _query_siril_pack(
        self, ra_deg: float, dec_deg: float, radius_deg: float, mag_limit: float | None
    ) -> CatalogQueryResult | None:
        """L1 source: Siril HEALpixel catalog packs (card 42 §3 ladder).

        Two pack flavours (both user-installed, spec arXiv 2501.12466):
        the xp_sampled chunks carry spectra decoded to BP-RP (serves PCC
        colour AND solve), the astrometric extract has positions only
        (16-byte records, mag <= 20 — serves solve/coverage).  The xp pack
        is queried first when its installed chunks cover the cone; the
        astro pack is the fallback for the denser bright limit.
        """
        xp_res = self._query_siril_xp(ra_deg, dec_deg, radius_deg, mag_limit)
        if xp_res is not None:
            return xp_res
        if self.siril_pack_path is None or not Path(self.siril_pack_path).exists():
            return None
        try:
            from astrostack.celestial.catalogs.siril_pack import SirilCatalogFile

            cat = SirilCatalogFile(self.siril_pack_path)
            recs = cat.cone_search(ra_deg, dec_deg, radius_deg, mag_limit=mag_limit)
        except Exception as exc:
            logger.warning("Siril pack unreadable %s: %s", self.siril_pack_path, exc)
            return None
        decoded = cat.cone_search_decoded(ra_deg, dec_deg, radius_deg, mag_limit=mag_limit)
        records = [
            CatalogRecord(
                ra=float(r),
                dec=float(d),
                phot_g_mean_mag=float(g) if math.isfinite(g) else None,
                pmra=float(pm_r) if math.isfinite(pm_r) else None,
                pmdec=float(pm_d) if math.isfinite(pm_d) else None,
            )
            for r, d, g, pm_r, pm_d in zip(
                decoded["ra"], decoded["dec"], decoded["g_mag"],
                decoded["pm_ra_mas_yr"], decoded["pm_dec_mas_yr"],
            )
        ]
        prov = CatalogProvenance(
            source="siril_pack",
            patch_keys=(Path(self.siril_pack_path).name,),
            paths=(str(self.siril_pack_path),),
            epoch="J2016.0" if cat.header.gaia_version == 3 else None,
            pm_applied=False,
            row_count=len(records),
            query=self._query_params(ra_deg, dec_deg, radius_deg, mag_limit, None),
        )
        return CatalogQueryResult(records=records, provenance=prov)

    def _query_params(self, ra_deg, dec_deg, radius_deg, mag_limit, fields) -> dict[str, Any]:
        return {
            "ra_deg": float(ra_deg) % 360.0,
            "dec_deg": float(dec_deg),
            "radius_deg": float(radius_deg),
            "mag_limit": mag_limit,
            "fields": list(fields) if fields is not None else None,
        }

    def _query_vendored(
        self, ra_deg: float, dec_deg: float, radius_deg: float, mag_limit: float | None
    ) -> CatalogQueryResult | None:
        from astrostack.celestial.catalogs.gaia_patch import catalog_cache_root, find_covering_patches

        root = Path(self.vendored_root) if self.vendored_root is not None else catalog_cache_root(None)
        if not (root / "index.json").exists():
            return None
        covering = find_covering_patches(ra_deg, dec_deg, radius_deg, mag_limit=mag_limit, cache_root=root)
        if not covering:
            return None
        records: list[CatalogRecord] = []
        seen: set[tuple[int, int, int, int]] = set()
        patch_keys: list[str] = []
        paths: list[str] = []
        epoch = None
        pm_applied = None
        for meta in covering:
            key = str(meta.get("patch_key") or Path(str(meta.get("path", ""))).stem)
            p = root / str(meta.get("path", f"{key}.parquet"))
            if not p.exists():
                continue
            try:
                import pandas as pd

                df = pd.read_parquet(p)
            except Exception as exc:
                logger.warning("vendored patch unreadable %s: %s", p, exc)
                continue
            patch_keys.append(key)
            paths.append(str(p))
            if epoch is None:
                epoch = meta.get("epoch")
            if pm_applied is None:
                pm_applied = meta.get("pm_applied")
            cols = set(getattr(df, "columns", []))
            for _, row in df.iterrows():
                try:
                    rra = float(row.get("ra", float("nan")))
                    rdec = float(row.get("dec", float("nan")))
                except Exception:
                    continue
                if not (math.isfinite(rra) and math.isfinite(rdec)):
                    continue
                if not _in_cone(rra, rdec, ra_deg, dec_deg, radius_deg):
                    continue
                graw = row.get("gmag") if "gmag" in cols else row.get("phot_g_mean_mag")
                gval = _safe_float(graw)
                if mag_limit is not None and gval is not None and gval >= float(mag_limit):
                    continue
                sid_i = _safe_int(row.get("source_id"))
                dedupe = (
                    sid_i if sid_i is not None else -1,
                    int(round(rra * 1e7)),
                    int(round(rdec * 1e7)),
                    int(round(gval * 1e4)) if gval is not None else 0,
                )
                if dedupe in seen:
                    continue
                seen.add(dedupe)
                records.append(
                    CatalogRecord(
                        ra=rra,
                        dec=rdec,
                        phot_g_mean_mag=gval,
                        bp_rp=_safe_float(row.get("bp_rp")),
                        source_id=sid_i,
                        phot_bp_mean_mag=_safe_float(row.get("phot_bp_mean_mag")),
                        phot_rp_mean_mag=_safe_float(row.get("phot_rp_mean_mag")),
                        parallax=_safe_float(row.get("parallax")),
                        pmra=_safe_float(row.get("pmra")),
                        pmdec=_safe_float(row.get("pmdec")),
                    )
                )
        prov = CatalogProvenance(
            source="local_patch",
            patch_keys=tuple(patch_keys),
            paths=tuple(paths),
            epoch=str(epoch) if epoch is not None else None,
            pm_applied=bool(pm_applied) if pm_applied is not None else None,
            row_count=len(records),
            query=self._query_params(ra_deg, dec_deg, radius_deg, mag_limit, None),
        )
        return CatalogQueryResult(records=records, provenance=prov)

    def _query_csv_cache(
        self, ra_deg: float, dec_deg: float, radius_deg: float, mag_limit: float | None
    ) -> CatalogQueryResult | None:
        cache_dir = Path(self.csv_cache_dir)
        if not cache_dir.exists():
            return None
        candidates = sorted(cache_dir.glob("gaia_*.csv"))
        if not candidates:
            return None
        chosen: Path | None = None
        best_score: tuple | None = None
        for p in candidates:
            try:
                parts = p.stem.split("_")
                if len(parts) != 5 or parts[0] != "gaia":
                    continue
                cra, cdec, cradius, cmag = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            except Exception:
                continue
            if mag_limit is not None and cmag + 1e-6 < float(mag_limit):
                continue
            if _angular_sep_deg(ra_deg, dec_deg, cra, cdec) + float(radius_deg) > cradius + 1e-6:
                continue
            score = (cmag, cradius)
            if best_score is None or score > best_score:
                best_score = score
                chosen = p
        if chosen is None:
            return None
        records: list[CatalogRecord] = []
        try:
            with open(chosen, newline="", encoding="utf-8") as f:
                for row in _csv.DictReader(f):
                    rra = _safe_float(row.get("ra"))
                    rdec = _safe_float(row.get("dec"))
                    if rra is None or rdec is None:
                        continue
                    if not _in_cone(rra, rdec, ra_deg, dec_deg, radius_deg):
                        continue
                    gval = _safe_float(row.get("phot_g_mean_mag"))
                    if mag_limit is not None and gval is not None and gval >= float(mag_limit):
                        continue
                    records.append(
                        CatalogRecord(
                            ra=rra,
                            dec=rdec,
                            phot_g_mean_mag=gval,
                            bp_rp=_safe_float(row.get("bp_rp")),
                            source_id=_safe_int(row.get("source_id")),
                            phot_bp_mean_mag=_safe_float(row.get("phot_bp_mean_mag")),
                            phot_rp_mean_mag=_safe_float(row.get("phot_rp_mean_mag")),
                            parallax=_safe_float(row.get("parallax")),
                        )
                    )
        except Exception as exc:
            logger.warning("CSV catalog cache unreadable %s: %s", chosen, exc)
            return None
        prov = CatalogProvenance(
            source="local_csv_cache",
            patch_keys=(chosen.stem,),
            paths=(str(chosen),),
            row_count=len(records),
            query=self._query_params(ra_deg, dec_deg, radius_deg, mag_limit, None),
        )
        return CatalogQueryResult(records=records, provenance=prov)

    def _query_network(
        self, ra_deg: float, dec_deg: float, radius_deg: float, mag_limit: float | None
    ) -> CatalogQueryResult | None:
        if self.offline or not self.allow_network:
            return None
        try:
            from astrostack.photometric_calib import _fetch_gaia_field_network
        except Exception:
            return None
        ml = float(mag_limit) if mag_limit is not None else 18.0
        cache_dir = self.csv_cache_dir or (Path.home() / ".astrostack" / "gaia_cache")
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = f"gaia_{float(ra_deg):.4f}_{float(dec_deg):.4f}_{float(radius_deg):.3f}_{ml:.1f}"
        cache_file = cache_dir / f"{cache_key}.csv"
        fields = "source_id, ra, dec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp, parallax"
        try:
            stars = _fetch_gaia_field_network(
                float(ra_deg), float(dec_deg), float(radius_deg), ml,
                -0.5, 3.5, cache_dir, cache_file, fields,
            )
        except Exception:
            return None
        records = [
            CatalogRecord(
                source_id=_safe_int(getattr(s, "source_id", None)) or 0,
                ra=_safe_float(getattr(s, "ra", None)) or float("nan"),
                dec=_safe_float(getattr(s, "dec", None)) or float("nan"),
                phot_g_mean_mag=_safe_float(getattr(s, "phot_g_mean_mag", None)),
                phot_bp_mean_mag=_safe_float(getattr(s, "phot_bp_mean_mag", None)),
                phot_rp_mean_mag=_safe_float(getattr(s, "phot_rp_mean_mag", None)),
                bp_rp=_safe_float(getattr(s, "bp_rp", None)),
                parallax=_safe_float(getattr(s, "parallax", None)),
            )
            for s in (stars or [])
        ]
        prov = CatalogProvenance(
            source="network",
            patch_keys=(),
            paths=(str(cache_file),),
            row_count=len(records),
            query=self._query_params(ra_deg, dec_deg, radius_deg, mag_limit, None),
        )
        return CatalogQueryResult(
            records=records,
            provenance=prov,
            coverage=CoverageInfo(
                covered=True,
                source="network",
                detail=f"fetched from Gaia TAP network (cache {cache_file.name})",
                patch_keys=(),
                paths=(str(cache_file),),
            ),
        )

    def describe_coverage(self, *args, **kwargs):
        return self.coverage(*args, **kwargs)

    def coverage(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        mag_limit: float | None = None,
    ) -> CoverageInfo:
        """Report local coverage for a cone (vendored patch or CSV cache)."""
        ra_deg = float(ra_deg)
        dec_deg = float(dec_deg)
        radius_deg = float(radius_deg)

        # Vendored patches (highest local precedence)
        try:
            from astrostack.celestial.catalogs.gaia_patch import catalog_cache_root, find_covering_patches
            root = catalog_cache_root(self.vendored_root) if self.vendored_root is not None else catalog_cache_root(None)
            covering = find_covering_patches(ra_deg, dec_deg, radius_deg, mag_limit=mag_limit, cache_root=root) or []
        except Exception:
            covering = []
        if covering:
            meta = covering[0] if isinstance(covering[0], dict) else {}
            patch_key = None
            if isinstance(meta, dict):
                patch_key = meta.get("patch_key") or meta.get("key") or meta.get("id") or meta.get("name")
            if patch_key is None:
                path = meta.get("path") or meta.get("file") if isinstance(meta, dict) else None
                if path:
                    patch_key = Path(str(path)).stem
            if patch_key is None:
                patch_key = "local_patch"
            patch_keys = tuple(str((m.get("patch_key") or m.get("key") or m.get("id") or patch_key)) for m in covering if isinstance(m, dict)) or (str(patch_key),)
            paths = tuple(str(m.get("path") or m.get("file") or "") for m in covering if isinstance(m, dict) and (m.get("path") or m.get("file")))
            return CoverageInfo(
                covered=True,
                source="local_patch",
                detail=f"vendored Gaia patch coverage ({len(covering)} patch(es))",
                patch_keys=patch_keys,
                paths=paths,
            )

        # Siril HEALpixel pack (L1, card 42): covers the whole sky by design
        # (<=127 brightest per level-8 pixel, mag <= 20).
        if self.siril_pack_path is not None and Path(self.siril_pack_path).exists():
            return CoverageInfo(
                covered=True,
                source="siril_pack",
                detail=f"Siril Gaia DR3 astrometric pack ({Path(self.siril_pack_path).name})",
                patch_keys=(Path(self.siril_pack_path).name,),
                paths=(str(self.siril_pack_path),),
            )

        # Local CSV cache
        cache_dir = Path(self.csv_cache_dir) if self.csv_cache_dir is not None else (Path.home() / ".astrostack" / "gaia_cache")
        chosen: Path | None = None
        best_score = None
        if cache_dir.exists():
            for cf in cache_dir.glob("gaia_*.csv"):
                try:
                    parts = cf.stem.split("_")
                    # gaia_RA_DEC_RAD_MAG
                    cra, cdec = float(parts[1]), float(parts[2])
                    crad, cmag = float(parts[3]), float(parts[4])
                except Exception:
                    continue
                dra = (cra - ra_deg + 180.0) % 360.0 - 180.0
                cosr = float(math.cos(math.radians(max(abs(dec_deg), 1e-6))))
                offset = float(math.hypot(dra * cosr, cdec - dec_deg))
                if offset + radius_deg <= crad and (mag_limit is None or cmag >= float(mag_limit)):
                    score = (cmag, crad)
                    if best_score is None or score > best_score:
                        best_score = score
                        chosen = cf
        if chosen is not None:
            return CoverageInfo(
                covered=True,
                source="csv_cache",
                detail=f"local Gaia CSV cache covers request ({chosen.name})",
                patch_keys=(),
                paths=(str(chosen),),
            )

        return CoverageInfo(
            covered=False,
            source=None,
            detail="no local Gaia coverage",
            patch_keys=(),
            paths=(),
        )

    def query_cone(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        *,
        mag_limit: float | None = None,
        fields: Sequence[str] | None = None,
        allow_empty: bool = False,
    ) -> CatalogQueryResult:
        """Query catalog stars in a cone with offline-first precedence."""
        q = self._query_params(ra_deg, dec_deg, radius_deg, mag_limit, fields)
        vend = self._query_vendored(ra_deg, dec_deg, radius_deg, mag_limit)
        if vend is not None:
            logger.info("catalog query served from vendored patches: %d stars", len(vend.records))
            return vend
        pack_res = self._query_siril_pack(ra_deg, dec_deg, radius_deg, mag_limit)
        if pack_res is not None:
            logger.info("catalog query served from Siril pack: %d stars", len(pack_res.records))
            return pack_res
        csv_res = self._query_csv_cache(ra_deg, dec_deg, radius_deg, mag_limit)
        if csv_res is not None:
            logger.info("catalog query served from local CSV cache: %d stars", len(csv_res.records))
            return csv_res
        net = self._query_network(ra_deg, dec_deg, radius_deg, mag_limit)
        if net is not None:
            logger.info("catalog query served from network: %d stars", len(net.records))
            return net
        if allow_empty and (self.offline or not self.allow_network):
            return CatalogQueryResult(records=[], provenance=CatalogProvenance(source="local_none", row_count=0, query=q))
        detail = "offline mode forbids network access" if self.offline else "no local coverage and network not enabled"
        raise CatalogCoverageError(ra_deg, dec_deg, radius_deg, mag_limit, detail)


@dataclass(frozen=True)
class CatalogPreflight:
    """Preflight readiness for a cone (plan R-CAT-2).

    Answers "are there enough usable local stars before solve/PCC?" without
    touching the network. ``readiness`` is one of ``ok`` / ``insufficient_stars``
    / ``uncovered``; ``guidance`` carries remediation text when not ``ok``.
    """

    readiness: str
    covered: bool
    source: str | None
    n_stars: int
    detail: str
    guidance: str

    @property
    def ok(self) -> bool:
        return self.readiness == "ok"


def assess_catalog_readiness(
    provider: GaiaCatalogProvider,
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    mag_limit: float | None = None,
    *,
    min_stars: int = 20,
) -> CatalogPreflight:
    """Assess local catalog readiness for a cone (offline, never networked).

    ``min_stars`` default 20 follows the ``query_gaia_field`` CSV-cache
    density threshold (a cache with >= 20 covering stars is considered
    dense enough). Uses only local sources (vendored patches / CSV cache),
    so it is cheap and deterministic; consumers (PCC, plate-solve bootstrap,
    GUI) call this before committing to a solve that would otherwise fail
    quietly on star-poor coverage.
    """
    ra_deg = float(ra_deg)
    dec_deg = float(dec_deg)
    radius_deg = float(radius_deg)
    cov = provider.coverage(ra_deg, dec_deg, radius_deg, mag_limit=mag_limit)
    if not cov.covered:
        return CatalogPreflight(
            readiness="uncovered",
            covered=False,
            source=None,
            n_stars=0,
            detail=cov.detail,
            guidance=(
                "No local Gaia coverage for this field: fetch a vendored patch "
                "(gaia_patch.build / GUI catalog download) or enable network "
                "access; offline PCC/plate-solve cannot proceed without it."
            ),
        )
    # Local-only count (never networked; preflight must stay cheap/offline).
    result = provider._query_vendored(ra_deg, dec_deg, radius_deg, mag_limit)
    if result is None:
        result = provider._query_siril_pack(ra_deg, dec_deg, radius_deg, mag_limit)
    if result is None:
        result = provider._query_csv_cache(ra_deg, dec_deg, radius_deg, mag_limit)
    if result is None:
        # coverage() said covered but local query found nothing: treat as
        # uncovered rather than pretending readiness.
        return CatalogPreflight(
            readiness="uncovered",
            covered=False,
            source=cov.source,
            n_stars=0,
            detail=f"coverage() reported {cov.source} but local query returned nothing",
            guidance=(
                "Local coverage metadata is stale or unreadable: rebuild the "
                "patch/cache for this field."
            ),
        )
    n = len(result.records)
    if n < int(min_stars):
        return CatalogPreflight(
            readiness="insufficient_stars",
            covered=True,
            source=result.provenance.source,
            n_stars=n,
            detail=f"{n} stars within cone (mag_limit={mag_limit}) < required {min_stars}",
            guidance=(
                "Local coverage is too sparse for reliable matching: request a "
                "deeper patch (higher mag_limit) or larger radius, or enable "
                "network re-query."
            ),
        )
    return CatalogPreflight(
        readiness="ok",
        covered=True,
        source=result.provenance.source,
        n_stars=n,
        detail=f"{n} stars within cone (mag_limit={mag_limit})",
        guidance="",
    )


__all__ = [
    "CatalogCoverageError",
    "CatalogPreflight",
    "CatalogProvenance",
    "CatalogQueryResult",
    "CatalogRecord",
    "CoverageInfo",
    "GaiaCatalogProvider",
    "assess_catalog_readiness",
    "is_gaia_offline",
]
