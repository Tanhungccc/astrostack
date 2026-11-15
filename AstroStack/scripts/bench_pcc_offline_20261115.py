"""Bench: PCC end-to-end OFFLINE on the canon fields (card 43 §9 item 1).

Pipeline per field: (solve if no WCS) -> PCC via the offline catalog ladder
(L0 vendored -> L1 Siril packs -> L2 CSV) — zero network.  Records solve
method/time, catalog source, pair counts, gates outcome and gains.

Run: PYTHONPATH=src PYTHONUTF8=1 py -3.13 scripts/bench_pcc_offline_20261115.py
"""
from __future__ import annotations

import json
import logging
import os
import time
import warnings
from pathlib import Path

import numpy as np

os.environ.setdefault("ASTROSTACK_GAIA_OFFLINE", "1")
logging.disable(logging.INFO)
warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
MASTERS = Path("D:/tapcode/astro_masters")
OUT_JSON = REPO / "reports" / "research_20261106" / "bench_pcc_offline_20261115.json"


def _rgb(path: Path) -> tuple[np.ndarray, object | None]:
    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(path, memmap=False) as h:
        data = np.asarray(h[0].data, dtype=np.float32)
        header = h[0].header.copy()
    rgb = np.moveaxis(data, 0, -1) if data.shape[0] == 3 else data
    wcs = None
    if "CRVAL1" in header:
        w = WCS(header)
        wcs = w.sub([1, 2]) if w.pixel_n_dim > 2 else w
    return rgb, wcs


def _solve_offline(
    gray: np.ndarray, seed: tuple[float, float], *, route: str
) -> tuple[object, dict]:
    """Offline solve for a no-WCS master (per-field known-good routes).

    Measured 2026-11-15 (card 43 §8/§9): quad-hash answers big-frame
    masters (M33, 500 detections) in ~0.3 s but takes ~656 s on the
    small-frame/dense-cone class without a seed scale; the raw-pool
    triangle matcher answers that class in ~29 s with 60 detections
    (more detections inflate the cross-check population with a noisy
    faint tail).  The bench therefore picks the route per field; the
    product-level auto dispatcher with a scale-aware budget is P2.
    """
    from astrostack.celestial.catalog_provider import GaiaCatalogProvider
    from astrostack.celestial.plate_solving import solve_from_pixels
    from astrostack.celestial.plate_solving.triangle_match import (
        TriangleMatchParams, solve_from_pixels_triangle,
    )
    from astrostack.registration.star_alignment import detect_stars

    prov = GaiaCatalogProvider(offline=True).query_cone(
        seed[0], seed[1], 1.3, mag_limit=14.0
    )
    arr = prov.to_star_catalog().stars
    t0 = time.perf_counter()
    if route == "quadhash":
        det = detect_stars(gray, threshold_factor=3.0, max_stars=500)
        pixels = np.array([(s.x, s.y) for s in det], dtype=float)
        sol = solve_from_pixels(
            pixels, arr, seed=seed, image_shape=gray.shape,
            catalog_id=prov.provenance.source,
        )
        method = "quadhash"
    else:  # raw-pool triangle
        det = detect_stars(gray, threshold_factor=3.0, max_stars=60)
        pixels = np.array([(s.x, s.y) for s in det], dtype=float)
        sol = solve_from_pixels_triangle(
            pixels, arr, seed=seed,
            params=TriangleMatchParams(n_bright=200, pool_order="raw"),
            image_shape=gray.shape,
            catalog_id=prov.provenance.source,
            pixel_scale_arcsec=None,
        )
        method = "triangle-bounded(raw-pool)"
    dt = time.perf_counter() - t0
    stats = {
        "solve_method": method,
        "solve_matches": len(sol.matches),
        "solve_rms_arcsec": round(float(sol.rms_arcsec), 2),
        "solve_crval": [round(float(v), 4) for v in sol.wcs.wcs.crval],
        "solve_seconds": round(dt, 1),
    }
    return sol.wcs, stats


def _pcc(rgb: np.ndarray, wcs) -> dict:
    from astrostack.photometric_calib import photometric_color_calibration

    t0 = time.perf_counter()
    result = photometric_color_calibration(rgb, wcs)
    dt = time.perf_counter() - t0
    p = result.provenance
    return {
        "pcc_method": result.method,
        "pcc_seconds": round(dt, 1),
        "catalog_source": p.catalog_source if p else None,
        "n_detected": p.n_detected if p else None,
        "n_catalog": p.n_catalog if p else None,
        "n_pairs": p.n_pairs if p else None,
        "n_usable": p.n_usable if p else None,
        "outlier_ratio": round(float(p.outlier_ratio), 3)
        if p is not None and p.outlier_ratio is not None else None,
        "r_squared": [round(float(v), 3) for v in p.r_squared]
        if p is not None else None,
        "gains": [round(float(g), 4) for g in result.gains]
        if result.gains is not None else None,
        "fallback_reason": result.fallback_reason,
        "gates_pass": result.method == "photometric_gaia",
    }


def main() -> int:
    fields = {
        "M45": ("M45_master_v3.fits", None, None),
        "NGC7293": ("NGC7293_master_v3.fits", None, None),
        "NGC7023": ("ngc7023_821_fused_kappa_star.fits",
                    (314.0258, 68.1617), "triangle"),
        "M33": ("m33_987_fused_kappa_star.fits",
                (23.4621, 30.6602), "quadhash"),
    }
    out: dict[str, dict] = {}
    for name, (fname, seed, route) in fields.items():
        path = MASTERS / fname
        rgb, wcs = _rgb(path)
        stats: dict = {"master": fname, "shape": list(rgb.shape)}
        if wcs is None:
            if seed is None:
                out[name] = {**stats, "error": "no WCS and no seed"}
                continue
            wcs, solve_stats = _solve_offline(
                rgb.mean(axis=2), seed, route=route or "quadhash"
            )
            stats.update(solve_stats)
        try:
            stats.update(_pcc(rgb, wcs))
        except Exception as exc:  # bench: record, never swallow
            stats.update({"error": f"{type(exc).__name__}: {exc}"[:160]})
        out[name] = stats
        print(name, json.dumps(stats, ensure_ascii=False), flush=True)
    OUT_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", OUT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
