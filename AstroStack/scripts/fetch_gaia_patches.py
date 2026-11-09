#!/usr/bin/env python
"""Fetch Gaia DR3 patches for the training/holdout fields (card 34 §3.2).

Writes ``data/catalogs/gaia_dr3/v1/{ra:06.2f}_{dec:+06.2f}.parquet`` +
``index.json`` (provenance: build time, radius, mag limit, license,
``pm_applied=false`` and why).  The solver loader stays fully offline —
this script is the only network touch point.

Usage::

    # from stacked masters (RA/DEC read from the FITS header)
    PYTHONPATH=src py -3.13 scripts/fetch_gaia_patches.py \
        --master D:/tapcode/astro_masters/M45_master_v2.fits \
                 D:/tapcode/astro_masters/M87_master_v2.fits

    # explicit field
    PYTHONPATH=src py -3.13 scripts/fetch_gaia_patches.py \
        --field M45,57.15,24.19 --radius 2.6 --mag-limit 16

Exit codes: 0 ok, 2 = at least one field failed (loud, no silent skip).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from astropy.io import fits

from astrostack.celestial.catalogs.gaia_patch import build_patch


def _fields_from_masters(paths: list[Path]) -> list[tuple[str, float, float]]:
    fields = []
    for path in paths:
        header = fits.getheader(path)
        ra, dec = header.get("RA"), header.get("DEC")
        if ra is None or dec is None:
            raise SystemExit(f"{path}: header lacks RA/DEC — cannot build a patch")
        fields.append((path.stem, float(ra), float(dec)))
    return fields


def _fields_from_args(specs: list[str]) -> list[tuple[str, float, float]]:
    fields = []
    for spec in specs:
        name, ra, dec = spec.split(",")
        fields.append((name.strip(), float(ra), float(dec)))
    return fields


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--master", type=Path, nargs="+", default=None,
                    help="stacked masters; RA/DEC taken from the header")
    ap.add_argument("--field", nargs="+", default=None,
                    help="NAME,RA_DEG,DEC_DEG")
    ap.add_argument("--radius", type=float, default=2.6,
                    help="cone radius in deg (S30 Pro half-diagonal ≈2.28)")
    ap.add_argument("--mag-limit", type=float, default=14.0,
                    help="G limit; 14 is enough for solve/verify/SPCC "
                         "(2.6 deg at G<16 hits the Gaia archive 500 limit)")
    ap.add_argument("--min-stars", type=int, default=100)
    ap.add_argument("--cache-root", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    if not args.master and not args.field:
        ap.error("need --master and/or --field")
    fields = []
    if args.master:
        fields += _fields_from_masters(args.master)
    if args.field:
        fields += _fields_from_args(args.field)

    failures = 0
    for name, ra, dec in fields:
        try:
            path = build_patch(ra, dec, radius_deg=args.radius,
                               mag_limit=args.mag_limit,
                               cache_root=args.cache_root,
                               min_stars=args.min_stars, force=args.force)
        except Exception as exc:  # loud per field, keep going for the rest
            print(f"FAIL {name}: {exc}", file=sys.stderr)
            failures += 1
            continue
        print(f"OK   {name:<12} {path.name}  ({path.stat().st_size / 1e6:.2f} MB)")
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
