"""Fine-grained M45 Gaia cache download: radius/3 hex grid (19 cells,
1.27 deg each) — the 1.9-deg chunks still 500 on the overloaded TAP server.
Falls back through magnitudes; writes the merged cache file directly.
"""
import csv
import logging
import sys
import time
from pathlib import Path

import numpy as np
from astroquery.gaia import Gaia

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("m45")

RA, DEC, RAD = 57.15, 24.19, 3.8
CACHE = Path.home() / ".astrostack" / "gaia_cache"
COLS = ("source_id, ra, dec, phot_g_mean_mag, phot_bp_mean_mag, "
        "phot_rp_mean_mag, bp_rp, parallax")


def cells(radius: float, div: int):
    """Hex-cover of a circle: centre ring at radius/2 for div=2."""
    step = radius / div
    cosd = max(float(np.cos(np.deg2rad(DEC))), 0.2)
    out = [(RA, DEC)]
    rings = [(step, 6)] if div == 2 else [(step, 6), (2 * step, 12)]
    for rr, n in rings:
        for k in range(n):
            ang = 2 * np.pi * k / n
            out.append((RA + rr * float(np.cos(ang)) / cosd,
                        DEC + rr * float(np.sin(ang))))
    return out, step


def run(mag: float, div: int, attempts: int = 2):
    cs, step = cells(RAD, div)
    seen, rows = set(), []
    for i, (cra, cdec) in enumerate(cs):
        sql = f"""SELECT {COLS} FROM gaiadr3.gaia_source
WHERE CONTAINS(POINT('ICRS', ra, dec),
  CIRCLE('ICRS', {cra}, {cdec}, {step + 0.01})) = 1
AND phot_g_mean_mag < {mag} AND bp_rp BETWEEN -0.5 AND 3.5
AND phot_bp_mean_mag IS NOT NULL AND phot_rp_mean_mag IS NOT NULL"""
        tbl = None
        for a in range(attempts):
            try:
                tbl = Gaia.launch_job_async(sql).get_results()
                break
            except Exception as exc:
                log.warning("cell %d/%d attempt %d: %s", i + 1, len(cs), a + 1,
                            str(exc)[:80])
                time.sleep(15)
        if tbl is None:
            raise RuntimeError(f"cell {i} failed")
        for row in tbl:
            sid = int(row["source_id"])
            if sid in seen:
                continue
            seen.add(sid)
            rows.append({k: ("" if row[k] is np.ma.masked else row[k])
                         for k in COLS.split(", ")})
        log.info("cell %d/%d ok, total %d", i + 1, len(cs), len(rows))
    return rows


for mag, div in ((18.0, 3), (17.5, 3), (17.0, 2)):
    try:
        t0 = time.time()
        rows = run(mag, div)
        CACHE.mkdir(parents=True, exist_ok=True)
        out = CACHE / f"gaia_{RA:.4f}_{DEC:.4f}_{RAD:.3f}_{mag:.1f}.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLS.split(", "))
            w.writeheader()
            w.writerows(rows)
        log.info("M45 mag %s cached: %d rows in %.0fs -> %s",
                 mag, len(rows), time.time() - t0, out.name)
        break
    except Exception as exc:
        log.warning("mag %s div %d failed: %s", mag, div, str(exc)[:120])
        time.sleep(60)
