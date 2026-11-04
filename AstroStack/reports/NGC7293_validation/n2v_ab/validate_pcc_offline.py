"""Validate offline PCC with the denser Gaia cache.

For each field:
1. Plate-solve the stack offline (vendored bright-star catalog) -> WCS.
2. Detect stars on the green channel (same detector PCC uses).
3. For each cache depth (old thin / new dense), pull catalog stars from the
   LOCAL cache only (network mocked out) and match.

Expectation: the dense mag-18 cache matches noticeably more stars than the
thin mag-16 one — more matches = more robust photometric colour calibration.
"""
from __future__ import annotations

import sys
import unittest.mock
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from astropy.io import fits  # noqa: E402

from astrostack import color_calib  # noqa: E402
from astrostack.photometric_calib import (  # noqa: E402
    match_stars_to_catalog, query_gaia_field,
)

STACKS = {
    "NGC7293": ROOT / "reports" / "NGC7293_validation" / "chain_all_v3" / "stack.fits",
    "M45": ROOT / "test5_out.fits",
}


def load_hwc(path: Path) -> np.ndarray:
    d = np.asarray(fits.getdata(path), dtype=np.float32)
    if d.ndim == 3 and d.shape[0] == 3:
        d = np.moveaxis(d, 0, -1)
    return np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)


def solve_wcs(arr: np.ndarray):
    """Same chain as the GUI: vendored bright stars first, then the dense
    Gaia cache (G<12) for star-poor fields."""
    import pandas as pd
    from astrostack.celestial.plate_solving import solve_plate

    img = np.nan_to_num(arr.mean(axis=-1) if arr.ndim == 3 else arr)
    cat = ROOT / "siril-master" / "data" / "stars.csv"
    try:
        df = pd.read_csv(cat).sort_values("mag").head(150)
        sol = solve_plate(img, df[["ra", "dec"]].to_numpy(), max_stars=60)
        return sol.wcs, float(sol.rms_arcsec), "bright-catalog"
    except Exception:
        pass
    cache_dir = Path.home() / ".astrostack" / "gaia_cache"
    for cf in sorted(cache_dir.glob("gaia_*.csv")):
        try:
            df = pd.read_csv(cf)
            df = df[df["phot_g_mean_mag"] < 12.0]
            if len(df) < 10:
                continue
            sol = solve_plate(img, df[["ra", "dec"]].to_numpy(), max_stars=60)
            return sol.wcs, float(sol.rms_arcsec), cf.name
        except Exception:
            continue
    raise ValueError("no offline catalog could solve this field")


def main() -> None:
    results = {}
    for name, path in STACKS.items():
        arr = load_hwc(path)
        try:
            wcs, rms, solver = solve_wcs(arr)
        except Exception as exc:
            print(f"{name}: plate solve FAILED: {exc}")
            continue
        lum = arr[..., 1]
        dets = color_calib._detect_bright_stars(lum, n_stars=200, bg_sigma=4.0)
        h, w = arr.shape[:2]
        ra_c, dec_c = wcs.all_pix2world(w / 2, h / 2, 0)
        ra_k, dec_k = wcs.all_pix2world(w, h, 0)
        import astropy.units as u
        from astropy.coordinates import SkyCoord

        radius = SkyCoord(ra_c * u.deg, dec_c * u.deg).separation(
            SkyCoord(ra_k * u.deg, dec_k * u.deg)).deg
        row = {"wcs_rms_arcsec": rms, "detected": len(dets), "solver": solver,
               "center": (round(float(ra_c), 4), round(float(dec_c), 4)),
               "radius_deg": round(float(radius), 3)}
        for mag in (16.0, 18.0):
            # network mocked out: proves the cache alone satisfies the query
            with unittest.mock.patch("astroquery.gaia.Gaia.launch_job_async",
                                     side_effect=RuntimeError("offline")):
                stars = query_gaia_field(float(ra_c), float(dec_c),
                                         float(radius), mag_limit=mag)
            matches = match_stars_to_catalog(dets, stars, wcs,
                                             match_radius_arcsec=max(3.0, 3 * rms))
            row[f"cat_mag{mag:.0f}"] = len(stars)
            row[f"matches_mag{mag:.0f}"] = len(matches)
        results[name] = row
        print(f"\n=== {name} ===")
        print(f"  WCS rms: {rms:.2f}\" via {solver}  detected: {len(dets)}  "
              f"center {row['center']}  radius {row['radius_deg']} deg")
        print(f"  catalog mag16: {row['cat_mag16']:6d} stars -> "
              f"{row['matches_mag16']:3d} matches")
        print(f"  catalog mag18: {row['cat_mag18']:6d} stars -> "
              f"{row['matches_mag18']:3d} matches")

    import json
    out = Path(__file__).resolve().parent / "pcc_offline_results.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
