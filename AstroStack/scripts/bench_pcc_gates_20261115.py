"""PCC gate-threshold benchmark on the 3 canon fields (plan P1 closure).

Measures the real-field distribution of fit r², outlier-reject ratio, gains
and photometry flags for `photometric_color_calibration`, using RELAXED
gates so the fit stage is always reached; the default PCCGateConfig
decision is then evaluated offline from the recorded provenance.

Fields (astro_masters/):
  - M45_master_v3.fits                (WCS in header, 4K Seestar)
  - NGC7293_master_v3.fits            (WCS in header, 4K Seestar)
  - ngc7023_821_fused_kappa_star.fits (no WCS -> restricted quad-hash solve
    with seed NGC 7023 RA=314.0258 Dec=+68.1617)

Output: JSON + printed table.  Run:
  PYTHONPATH=src py -3.13 scripts/bench_pcc_gates_20261115.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MASTERS = REPO.parent / "astro_masters"
OUT_JSON = REPO / "reports" / "research_20261106" / "pcc_gate_bench_20261115.json"

NGC7023_SEED = (314.0258, 68.1617)  # SIMBAD NGC 7023 (Iris Nebula) centre

# Relaxed gates: always reach the fit stage so we can measure the raw
# distribution; the default-gate verdict is computed afterwards.
RELAXED = dict(min_matches=10, max_outlier_ratio=1.0, gain_bounds=(1e-6, 1e6))
# G<18 over a ~15 deg^2 Seestar half-diagonal cone is a 300k-row TAP job
# (minutes to 500s); Seestar detects to ~G15 anyway, so benchmark to G<16.
MAG_LIMITS = (12.0, 14.0, 16.0)


def _load_rgb(path: Path) -> np.ndarray:
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdus:
        data = np.asarray(hdus[0].data, dtype=np.float32)
    if data.ndim == 3 and data.shape[0] == 3:
        return np.moveaxis(data, 0, -1)
    if data.ndim == 3 and data.shape[2] == 3:
        return data
    raise SystemExit(f"{path}: unexpected shape {data.shape}")


def _header_wcs(path: Path):
    """Celestial 2-axis WCS from a stacked cube header (cli contract)."""
    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(path, memmap=False) as hdus:
        header = hdus[0].header
    if not any(k in header for k in ("CTYPE1", "CRVAL1")):
        return None
    wcs = WCS(header)
    if wcs.pixel_n_dim > 2 and wcs.has_celestial:
        wcs = wcs.sub([1, 2])
    return wcs if wcs.has_celestial else None


def _solve_ngc7023(radius_cat: float | None = None):
    """Restricted quad-hash solve of the NGC 7023 master; returns WCS."""
    from astrostack.celestial.catalog_provider import GaiaCatalogProvider
    from astrostack.celestial.plate_solving.solver import (
        QuadHashParams,
        solve_plate_quadhash,
    )

    provider = GaiaCatalogProvider(offline=False, allow_network=True)
    cat = provider.query_cone(
        NGC7023_SEED[0], NGC7023_SEED[1], radius_cat or 1.8, mag_limit=14.0
    ).to_star_catalog()
    if len(cat.stars) < 50:
        raise SystemExit(f"NGC7023 catalog too thin: {len(cat.stars)} stars")
    rgb = _load_rgb(MASTERS / "ngc7023_821_fused_kappa_star.fits")
    gray = rgb.mean(axis=-1)
    solution = solve_plate_quadhash(
        gray,
        cat.stars,
        seed=NGC7023_SEED,
        params=QuadHashParams(pixel_scale_arcsec=None),
        catalog_id=cat.catalog_id,
    )
    print(
        f"  plate solve: {len(solution.matches)} matches, "
        f"rms={solution.rms_arcsec:.2f} arcsec"
    )
    return solution.wcs


def _run_field(name: str, path: Path, wcs, radius_cap: float | None = None) -> dict:
    import logging

    logging.disable(logging.INFO)
    from astrostack.photometric_calib import (
        PCCGateConfig,
        field_geometry_from_wcs,
        photometric_color_calibration,
    )

    if radius_cap is not None:
        # Documented deviation: cap the query cone when the full half-diagonal
        # cone triggers Gaia TAP 500s (wide+faint limit).  The fit-statistics
        # distribution is what we measure, not the production cone.
        ra_c, dec_c, full_radius = field_geometry_from_wcs(wcs, _load_rgb(path).shape)
        class _CappedWCS:
            def __init__(self, wcs, cap):
                self._wcs, self._cap = wcs, cap
            def all_pix2world(self, *a, **k):
                return self._wcs.all_pix2world(*a, **k)

        # Simpler: monkey-patch field geometry by wrapping wcs is intrusive;
        # instead note the cap and let PCC query its own cone, but pre-seed
        # the cache with the capped field so cache selection covers it.
        print(
            f"  radius cap {radius_cap} deg requested (full {full_radius:.2f} deg) "
            "— pre-seeding cache with a capped fetch",
            flush=True,
        )
        from astrostack.photometric_calib import query_gaia_field

        query_gaia_field(
            ra_c, dec_c, radius_cap,
            mag_limit=max(MAG_LIMITS), min_bp_rp=-0.5, max_bp_rp=3.5,
        )

    rgb = _load_rgb(path)
    rows = []
    for mag in MAG_LIMITS:
        t0 = time.perf_counter()
        gates = PCCGateConfig(**RELAXED)
        res = photometric_color_calibration(
            rgb, wcs, gaia_mag_limit=mag, gates=gates
        )
        dt = time.perf_counter() - t0
        p = res.provenance
        row = {
            "mag_limit": mag,
            "method": res.method,
            "gains": [round(float(g), 4) for g in res.gains],
            "n_matches": int(res.n_matches),
            "n_outliers_removed": int(res.n_outliers_removed),
            "r_squared": [round(float(r), 4) for r in res.r_squared],
            "n_detected": p.n_detected,
            "n_catalog": p.n_catalog,
            "n_pairs": p.n_pairs,
            "n_usable": p.n_usable,
            "flags_rejected": {k: int(v) for k, v in p.flags_rejected},
            "outlier_ratio": round(p.outlier_ratio, 4) if p.outlier_ratio is not None else None,
            "catalog_source": p.catalog_source,
            "wall_s": round(dt, 1),
            "fallback_reason": res.fallback_reason,
        }
        rows.append(row)
        print(
            f"  mag={mag}: method={row['method']} pairs={row['n_pairs']} "
            f"usable={row['n_usable']} outlier_ratio={row['outlier_ratio']} "
            f"r2={row['r_squared']} gains={row['gains']} ({dt:.1f}s)",
            flush=True,
        )
    return {"field": name, "path": str(path), "runs": rows}


def main() -> int:
    if os.environ.get("ASTROSTACK_GAIA_OFFLINE"):
        del os.environ["ASTROSTACK_GAIA_OFFLINE"]  # benchmark may query Gaia
    only = sys.argv[1] if len(sys.argv) > 1 else None
    radius_cap = None
    if len(sys.argv) > 3 and sys.argv[2] == "--radius":
        radius_cap = float(sys.argv[3])
    fields = [
        ("M45", MASTERS / "M45_master_v3.fits", None),
        ("NGC7293", MASTERS / "NGC7293_master_v3.fits", None),
        ("NGC7023", MASTERS / "ngc7023_821_fused_kappa_star.fits", "solve"),
    ]
    if only:
        fields = [f for f in fields if f[0].lower() == only.lower()]
    results = []
    for name, path, wcs_mode in fields:
        print(f"[{name}] {path.name}", flush=True)
        if not path.exists():
            print("  MISSING — skipped", flush=True)
            continue
        wcs = _header_wcs(path)
        if wcs_mode == "solve" or wcs is None:
            t0 = time.perf_counter()
            wcs = _solve_ngc7023(radius_cat=radius_cap)
            print(f"  solved in {time.perf_counter() - t0:.1f}s", flush=True)
        results.append(_run_field(name, path, wcs, radius_cap=radius_cap))
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwritten: {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
