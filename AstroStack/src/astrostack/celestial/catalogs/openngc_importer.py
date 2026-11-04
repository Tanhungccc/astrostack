"""Import OpenNGC-format (semicolon) catalogs into AstroStack standard CSV.

Converts HH:MM:SS RA / DD:MM:SS Dec to decimal degrees and writes the
standard columns: name, ra, dec, diameter, mag, alias.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable


def _hms_to_deg(value: str) -> float:
    value = value.strip()
    if not value:
        return float("nan")
    # handle sign
    sign = -1 if value.startswith("-") else 1
    value = value.lstrip("+-")
    parts = value.split(":")
    h = float(parts[0]) if len(parts) > 0 and parts[0] != "" else 0.0
    m = float(parts[1]) if len(parts) > 1 and parts[1] != "" else 0.0
    s = float(parts[2]) if len(parts) > 2 and parts[2] != "" else 0.0
    deg = h + m / 60.0 + s / 3600.0
    return sign * deg * 15.0 if ":" in value and len(parts) == 3 and h < 24 else sign * (h + m/60.0 + s/3600.0)


def _dms_to_deg(value: str) -> float:
    value = value.strip()
    if not value:
        return float("nan")
    sign = -1 if value.startswith("-") else 1
    value = value.lstrip("+-")
    parts = value.split(":")
    d = float(parts[0]) if len(parts) > 0 and parts[0] != "" else 0.0
    m = float(parts[1]) if len(parts) > 1 and parts[1] != "" else 0.0
    s = float(parts[2]) if len(parts) > 2 and parts[2] != "" else 0.0
    return sign * (d + m / 60.0 + s / 3600.0)


def convert_openngc_csv(src: Path, dst: Path) -> int:
    rows = []
    with open(src, newline="", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=";")
        header = next(reader)
        idx = {name: i for i, name in enumerate(header)}
        for row in reader:
            if not row:
                continue
            name = row[idx["Name"]].strip()
            ra_raw = row[idx["RA"]].strip()
            dec_raw = row[idx["Dec"]].strip()
            try:
                ra = _hms_to_deg(ra_raw)
                dec = _dms_to_deg(dec_raw)
            except ValueError:
                continue
            if not math.isfinite(ra) or not math.isfinite(dec):
                continue
            # diameter from MajAx (arcmin)
            maj = row[idx["MajAx"]].strip() if "MajAx" in idx else ""
            try:
                diameter = float(maj) if maj else 0.0
            except ValueError:
                diameter = 0.0
            # magnitude: prefer B-Mag then V-Mag
            bm = row[idx["B-Mag"]].strip() if "B-Mag" in idx else ""
            vm = row[idx["V-Mag"]].strip() if "V-Mag" in idx else ""
            mag = None
            for cand in (bm, vm):
                if cand:
                    try:
                        mag = float(cand)
                        break
                    except ValueError:
                        pass
            if mag is None:
                mag = 99.0
            # alias
            ident = row[idx["Identifiers"]].strip() if "Identifiers" in idx else ""
            common = row[idx["Common names"]].strip() if "Common names" in idx else ""
            alias_parts = [p for p in (ident, common) if p]
            alias = "; ".join(alias_parts)
            rows.append({
                "name": name,
                "ra": round(ra, 6),
                "dec": round(dec, 6),
                "diameter": round(diameter, 3),
                "mag": round(mag, 3),
                "alias": alias,
            })
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "ra", "dec", "diameter", "mag", "alias"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()
    n = convert_openngc_csv(Path(args.src), Path(args.dst))
    print(f"Wrote {n} rows to {args.dst}")
''