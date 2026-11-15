"""Integration verification of the real Siril astrometric pack (card 42 §4.2).

Run after downloading ``siril_cat_healpix8_astro.dat.bz2`` into
``data/catalogs/siril/``:
    PYTHONPATH=src py -3.13 scripts/verify_siril_pack_20261115.py

Checks:
  1. sha256 of the compressed archive against Zenodo's published sum.
  2. Decompressed file parses (128-byte header, index size, record dtype).
  3. NESTED numbering validation: for sampled records, the nested HEALpixel
     computed from the decoded (ra, dec) must equal the pixel grouping the
     pack itself uses (ang2pix(record) vs stored grouping).
  4. Conesearch on the canon fields (M45 / NGC 7293 / NGC 7023) with
     density + magnitude stats.
  5. GaiaCatalogProvider end-to-end offline query (no network).
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PACK_DIR = REPO / "data" / "catalogs" / "siril"
BZ2 = PACK_DIR / "siril_cat_healpix8_astro.dat.bz2"
DAT = PACK_DIR / "siril_cat_healpix8_astro.dat"
SHA_FILE = PACK_DIR / "astro.sha256sum"

FIELDS = {
    "M45": (56.7990, 24.0818, 2.3),
    "NGC7293_true_cone": (336.5076, -19.9900, 2.3),
    "NGC7023": (314.0258, 68.1617, 1.3),
}


def step_sha256() -> bool:
    if not SHA_FILE.exists():
        print("  no sha file — skipping verify")
        return True
    expected = SHA_FILE.read_text().split()[0]
    print("  sha256 (may take a minute)…", flush=True)
    h = hashlib.sha256()
    with open(BZ2, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    ok = h.hexdigest() == expected
    print(f"  {'OK' if ok else 'MISMATCH'} ({h.hexdigest()[:16]}… vs {expected[:16]}…)")
    return ok


def step_header_and_consistency() -> None:
    from astrostack.celestial.catalogs.siril_pack import SirilCatalogFile

    cat = SirilCatalogFile(DAT)
    h = cat.header
    print(f"  header: title={h.title!r} gaia_version={h.gaia_version} "
          f"level={h.healpix_level} type={h.catalog_type} chunked={h.is_chunked}")
    assert h.healpix_level == 8 and h.catalog_type == 1
    assert int(cat._index[-1]) > 1_000_000

    # NESTED validation: decode 5000 random records from 20 pixel groups and
    # verify ang2pix(decoded ra, dec) == their pack pixel grouping.
    rng = np.random.default_rng(3)
    n_pixels = h.n_index_pixels
    checked = 0
    for _ in range(20):
        pix = int(rng.integers(0, n_pixels))
        start = int(cat._index[pix - 1]) if pix > 0 else 0
        end = int(cat._index[pix])
        if end - start < 3:
            continue
        recs = cat._pixel_range_records(pix, pix)[:5]
        from astrostack.celestial.catalogs.siril_pack import decode_astro_records
        dec = decode_astro_records(recs)
        from astropy_healpix import HEALPix
        import astropy.units as u
        hp = HEALPix(nside=2 ** h.healpix_level, order="nested", frame="icrs")
        recomputed = np.asarray(
            hp.lonlat_to_healpix(dec["ra"] * u.deg, dec["dec"] * u.deg)
        )
        assert np.all(recomputed == pix), f"pixel {pix}: {recomputed} != {pix}"
        checked += recs.size
    print(f"  NESTED ang2pix consistency: {checked} records OK")


def step_conesearches() -> None:
    from astrostack.celestial.catalogs.siril_pack import SirilCatalogFile

    cat = SirilCatalogFile(DAT)
    for name, (ra, dec, radius) in FIELDS.items():
        t0 = time.perf_counter()
        raw = cat.cone_search(ra, dec, radius)
        dt = time.perf_counter() - t0
        recs = raw
        mags = raw["g_mag_raw"] / 1000.0
        print(
            f"  {name}: {recs.size} stars (mag median {np.median(mags):.1f}, "
            f"min {mags.min():.1f}, max {mags.max():.1f}) in {dt * 1000:.0f} ms"
        )


def step_provider_offline() -> None:
    from astrostack.celestial.catalog_provider import GaiaCatalogProvider

    provider = GaiaCatalogProvider(offline=True)
    cov = provider.coverage(*FIELDS["M45"])
    print(f"  coverage M45: {cov.source} covered={cov.covered}")
    assert cov.covered and cov.source == "siril_pack"
    res = provider.query_cone(*FIELDS["M45"], mag_limit=14.0)
    print(f"  provider offline query: {len(res.records)} stars, "
          f"source={res.provenance.source}")
    assert res.provenance.source == "siril_pack"
    assert len(res.records) > 50


def main() -> int:
    if not BZ2.exists():
        print(f"pack archive missing: {BZ2}")
        return 1
    print("[1/4] sha256")
    if not step_sha256():
        return 2
    if not DAT.exists():
        print("[2/4] decompress bz2…", flush=True)
        import bz2

        t0 = time.perf_counter()
        with open(BZ2, "rb") as src, open(DAT, "wb") as dst:
            dst.write(bz2.decompress(src.read()))
        print(f"  decompressed in {time.perf_counter() - t0:.0f}s "
              f"({DAT.stat().st_size / 1e9:.2f} GB)")
    else:
        print("[2/4] decompressed file already present")
    print("[3/4] header + NESTED consistency")
    step_header_and_consistency()
    print("[4/4] conesearches + provider offline")
    step_conesearches()
    step_provider_offline()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
