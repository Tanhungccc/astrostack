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


@dataclass
class CatalogQueryResult:
    """Result of a cone query: typed records + provenance."""

    records: list[CatalogRecord]
    provenance: CatalogProvenance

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


class GaiaCatalogProvider:
    """Offline-first Gaia catalog provider with explicit precedence."""

    def __init__(
        self,
        *,
        vendored_root: str | Path | None = None,
        csv_cache_dir: str | Path | None = None,
        offline: bool | None = None,
        allow_network: bool = False,
    ) -> None:
        self.vendored_root = Path(vendored_root) if vendored_root is not None else None
        self.csv_cache_dir = (
            Path(csv_cache_dir) if csv_cache_dir is not None else (Path.home() / ".astrostack" / "gaia_cache")
        )
        self._offline = offline
        self.allow_network = bool(allow_network)

    @property
    def offline(self) -> bool:
        return bool(self._offline) if self._offline is not None else is_gaia_offline()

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
                if mag_limit is not None and gval is not None and gval > float(mag_limit):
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
                    if mag_limit is not None and gval is not None and gval > float(mag_limit):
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
            from astrostack.photometric_calib import query_gaia_field
        except Exception:
            return None
        ml = float(mag_limit) if mag_limit is not None else 18.0
        # Temporarily ensure offline env not blocking inside query_gaia_field when
        # caller explicitly allowed network (query_gaia_field has its own checks).
        prev = os.environ.get("ASTROSTACK_GAIA_OFFLINE")
        try:
            if prev is not None and not self.offline:
                os.environ.pop("ASTROSTACK_GAIA_OFFLINE", None)
            stars = query_gaia_field(ra_deg, dec_deg, radius_deg, mag_limit=ml, cache_dir=self.csv_cache_dir)
        except Exception as exc:
            logger.warning("network catalog query failed: %s", exc)
            return None
        finally:
            if prev is not None:
                os.environ["ASTROSTACK_GAIA_OFFLINE"] = prev
            elif not self.offline:
                os.environ.pop("ASTROSTACK_GAIA_OFFLINE", None)
        records = [
            CatalogRecord(
                ra=float(getattr(s, "ra", float("nan"))),
                dec=float(getattr(s, "dec", float("nan"))),
                phot_g_mean_mag=_safe_float(getattr(s, "phot_g_mean_mag", None)),
                bp_rp=_safe_float(getattr(s, "bp_rp", None)),
                source_id=_safe_int(getattr(s, "source_id", None)),
                phot_bp_mean_mag=_safe_float(getattr(s, "phot_bp_mean_mag", None)),
                phot_rp_mean_mag=_safe_float(getattr(s, "phot_rp_mean_mag", None)),
                parallax=_safe_float(getattr(s, "parallax", None)),
            )
            for s in (stars or [])
        ]
        prov = CatalogProvenance(
            source="network",
            row_count=len(records),
            query=self._query_params(ra_deg, dec_deg, radius_deg, mag_limit, None),
        )
        return CatalogQueryResult(records=records, provenance=prov)

    def coverage(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        *,
        mag_limit: float | None = None,
    ) -> CoverageInfo:
        """Report whether local sources cover the requested cone."""
        try:
            from astrostack.celestial.catalogs.gaia_patch import catalog_cache_root, find_covering_patches

            root = Path(self.vendored_root) if self.vendored_root is not None else catalog_cache_root(None)
            if (root / "index.json").exists():
                covering = find_covering_patches(ra_deg, dec_deg, radius_deg, mag_limit=mag_limit, cache_root=root)
                if covering:
                    keys = tuple(str(m.get("patch_key") or Path(str(m.get("path", ""))).stem) for m in covering)
                    paths = tuple(str(root / str(m.get("path", f"{k}.parquet"))) for m, k in zip(covering, keys))
                    return CoverageInfo(True, "local_patch", "covered by vendored Gaia patch(es)", keys, paths)
        except Exception:
            pass
        res = self._query_csv_cache(ra_deg, dec_deg, radius_deg, mag_limit)
        if res is not None:
            return CoverageInfo(True, "local_csv_cache", "covered by local CSV Gaia cache", res.provenance.patch_keys, res.provenance.paths)
        return CoverageInfo(False, None, "no local catalog coverage for requested cone")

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


__all__ = [
    "CatalogCoverageError",
    "CatalogProvenance",
    "CatalogQueryResult",
    "CatalogRecord",
    "CoverageInfo",
    "GaiaCatalogProvider",
    "is_gaia_offline",
]
