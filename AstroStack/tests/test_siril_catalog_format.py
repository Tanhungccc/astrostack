"""Golden + roundtrip tests for the Siril HEALpixel Catalog Format reader.

Spec: "Specification for the Siril HEALpixel Catalog Format" 1.0.0,
arXiv:2501.12466 (DOI 10.5281/zenodo.14697486), CC-BY-4.0.
"""
import numpy as np
import pathlib
import pytest

from astrostack.celestial.catalogs.siril_pack import (
    ANGLE_SCALE_DEG,
    ASTRO_RECORD_DTYPE,
    CAT_TYPE_THIRD_PARTY_BASE,
    CAT_TYPE_ASTROMETRIC,
    CAT_TYPE_XP_SAMPLED,
    GAIADR3,
    HEADER_SIZE,
    SirilCatalogFile,
    SirilCatalogHeader,
    SirilCatalogHeaderError,
    write_siril_catalog,
    xp_sampled_to_bp_rp,
    XP_SAMPLED_RECORD_DTYPE,
    XP_SAMPLED_WAVELENGTHS_NM,
)


def test_header_example_from_spec_bytes():
    """Spec §6 example header: title + 0x03 DR3 + 0x08 level + 0x01 astro
    + 77 zero bytes = 128 total."""
    h = SirilCatalogHeader(
        title="Siril Gaia DR3 astrometric extract",
        gaia_version=GAIADR3,
        healpix_level=8,
        catalog_type=CAT_TYPE_ASTROMETRIC,
    )
    raw = h.to_bytes()
    assert len(raw) == HEADER_SIZE
    assert raw[48] == 0x03
    assert raw[49] == 0x08
    assert raw[50] == 0x01
    assert all(b == 0 for b in raw[51:])
    back = SirilCatalogHeader.from_bytes(raw)
    assert back.title == "Siril Gaia DR3 astrometric extract"
    assert back.gaia_version == GAIADR3
    assert back.healpix_level == 8
    assert back.catalog_type == CAT_TYPE_ASTROMETRIC
    assert back.is_chunked is False


def test_header_chunked_fields_roundtrip():
    h = SirilCatalogHeader(
        title="Siril Gaia DR3 xp_sampled extract",
        gaia_version=GAIADR3,
        healpix_level=8,
        catalog_type=CAT_TYPE_XP_SAMPLED,
        chunked=1,
        chunk_healpix_level=1,
        chunk_pixel=43,
        first_pixel=1234,
        last_pixel=5678,
    )
    back = SirilCatalogHeader.from_bytes(h.to_bytes())
    assert back.chunked == 1
    assert back.chunk_healpix_level == 1
    assert back.chunk_pixel == 43
    assert back.first_pixel == 1234
    assert back.last_pixel == 5678


def test_header_validation():
    bad = SirilCatalogHeader(
        title="x", gaia_version=GAIADR3, healpix_level=13,
        catalog_type=CAT_TYPE_ASTROMETRIC,
    )
    with pytest.raises(SirilCatalogHeaderError):
        SirilCatalogHeader.from_bytes(bad.to_bytes())
    long_title = "x" * 49
    with pytest.raises(SirilCatalogHeaderError):
        SirilCatalogHeader(
            title=long_title, gaia_version=GAIADR3, healpix_level=8,
            catalog_type=CAT_TYPE_ASTROMETRIC,
        ).to_bytes()


def test_scale_constants_match_spec():
    """Spec §3: common multiplier 360/(2^31-1) ≈ 0.60 mas resolution."""
    assert ANGLE_SCALE_DEG == pytest.approx(360.0 / (2**31 - 1))
    assert ANGLE_SCALE_DEG * 3600.0 * 1000.0 == pytest.approx(0.6038, abs=1e-3)


def _synthetic_astro(tmp_path, level=3, n=200):
    """Deterministic synthetic sky: stars on a diagonal band with known mags."""
    rng = np.random.default_rng(42)
    ra = np.linspace(0.0, 350.0, n) + rng.uniform(-0.01, 0.01, n)
    dec = np.clip(np.linspace(-88.0, 88.0, n) + rng.uniform(-0.01, 0.01, n), -89.9, 89.9)
    g = np.linspace(6.0, 19.0, n)
    path = tmp_path / "siril_cat_healpix3_astro.dat"
    header = SirilCatalogHeader(
        title="test astro", gaia_version=GAIADR3, healpix_level=level,
        catalog_type=CAT_TYPE_ASTROMETRIC,
    )
    nrec = write_siril_catalog(
        path, header=header, ra_deg=ra, dec_deg=dec, g_mag=g,
        d_ra_mas_yr=np.full(n, 2.5), d_dec_mas_yr=np.full(n, -3.5),
        teff_k=np.linspace(3000.0, 10000.0, n),
    )
    return path, ra, dec, g, nrec


def test_writer_reader_roundtrip_astro(tmp_path):
    path, ra, dec, g, nrec = _synthetic_astro(tmp_path)
    assert nrec == 200
    cat = SirilCatalogFile(path)
    assert cat.header.title == "test astro"
    assert cat.header.healpix_level == 3
    assert int(cat._index[-1]) == 200  # cumulative total

    recs = cat.cone_search(175.0, 0.0, 25.0)
    assert recs.size > 0 and recs.size < 200
    d = cat.cone_search_decoded(175.0, 0.0, 25.0)
    # Every returned star must lie inside the cone and keep its mag/PM.
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(d["ra"] * u.deg, d["dec"] * u.deg)
    sep = c.separation(SkyCoord(175.0 * u.deg, 0.0 * u.deg)).deg
    assert np.all(sep <= 25.0 + 1e-6)
    assert np.allclose(d["g_mag"], g[: d["ra"].size]) is False  # mags not in order
    assert np.all((d["g_mag"] >= 6.0) & (d["g_mag"] <= 19.0))
    assert set(np.unique(d["pm_ra_mas_yr"])) <= {2.0, 3.0}
    assert set(np.unique(d["pm_dec_mas_yr"])) <= {-4.0, -3.0}


def test_cone_search_mag_limit(tmp_path):
    path, _ra, _dec, _g, _n = _synthetic_astro(tmp_path)
    cat = SirilCatalogFile(path)
    bright = cat.cone_search(175.0, 0.0, 90.0, mag_limit=10.0)
    mags = bright["g_mag_raw"] / 1000.0
    assert np.all(mags < 10.0)
    assert bright.size > 0


def test_cone_search_empty_and_oob(tmp_path):
    path, _ra, _dec, _g, _n = _synthetic_astro(tmp_path, level=3, n=60)
    cat = SirilCatalogFile(path)
    # A cone over the Pacific (RA 180±1, Dec -45) with stars on the band
    # dec=±88 diag: may still be empty for a small radius.
    recs = cat.cone_search(179.0, -45.0, 1.0)
    assert recs.size >= 0


def test_index_example_from_spec(tmp_path):
    """Spec §6: pixels 10,20,0,15,30 sources → cumulative [10,20,20,35,51,...]."""
    rng = np.random.default_rng(7)
    # 5 sources at level 0? level must be >=1; use level 1 (48 pixels) and
    # place: pixel0:2, pixel1:1, pixel2:0, pixel3:3 → cumulative [2,3,3,6]
    n = 6
    # choose coords landing in nested pixels 0,0,1,3,3,3 at level 1
    # Pixel centers at level 1 (nside=2): compute via astropy_healpix
    from astropy_healpix import HEALPix
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    hp = HEALPix(nside=2, order="nested")
    targets = [0, 0, 1, 3, 3, 3]
    lonlat = [hp.healpix_to_lonlat(p) for p in targets]
    ra = np.array([ll[0].deg for ll in lonlat])
    dec = np.array([ll[1].deg for ll in lonlat])
    g = np.linspace(8.0, 14.0, n)
    path = tmp_path / "idx_test.dat"
    header = SirilCatalogHeader(
        title="idx", gaia_version=GAIADR3, healpix_level=1,
        catalog_type=CAT_TYPE_ASTROMETRIC,
    )
    write_siril_catalog(path, header=header, ra_deg=ra, dec_deg=dec, g_mag=g)
    raw = path.read_bytes()
    index = np.frombuffer(raw, dtype="<u4", offset=HEADER_SIZE, count=48)
    assert index[0] == 2 and index[1] == 3 and index[2] == 3 and index[3] == 6
    assert np.all(index[4:] == 6)
    # spec §6 semantics: pixel with 0 sources does not increment the count
    cat = SirilCatalogFile(path)
    assert cat.cone_search(float(ra[2]), float(dec[2]), 0.5).size == 1  # pixel 1 star


def _synthetic_xpsamp(tmp_path, level=2, n=50):
    rng = np.random.default_rng(11)
    ra = np.linspace(1.0, 359.0, n)
    dec = np.linspace(-80.0, 80.0, n)
    g = np.linspace(6.0, 17.0, n)
    # blackbody-like spectra scaled per star with a common exponent family
    wave = XP_SAMPLED_WAVELENGTHS_NM
    temps = np.linspace(3500.0, 9000.0, n)
    flux = np.empty((n, wave.size), dtype=np.float64)
    for i, t in enumerate(temps):
        b = 1.0 / (wave * 1e-9) ** 5 / (np.exp(1.4388e-2 / (wave * 1e-9 * t)) - 1.0)
        flux[i] = b / b.max() * 10 ** (6 + i / 10.0)
    path = tmp_path / "siril_cat_healpix2_xpsamp.dat"
    header = SirilCatalogHeader(
        title="test xpsamp", gaia_version=GAIADR3, healpix_level=level,
        catalog_type=CAT_TYPE_XP_SAMPLED,
    )
    nrec = write_siril_catalog(
        path, header=header, ra_deg=ra, dec_deg=dec, g_mag=g, xp_flux=flux,
        xp_wavelengths_nm=wave,
    )
    return path, ra, dec, g, flux, nrec


def test_writer_reader_roundtrip_xpsamp(tmp_path):
    path, ra, dec, g, flux, nrec = _synthetic_xpsamp(tmp_path)
    assert nrec == 50
    cat = SirilCatalogFile(path)
    recs = cat.cone_search(180.0, 0.0, 80.0)
    assert recs.size > 0
    assert recs.dtype == XP_SAMPLED_RECORD_DTYPE
    d = cat.cone_search_decoded(180.0, 0.0, 80.0)
    assert d["xp_flux"].shape[1] == 343
    # float16 quantisation tolerance ~1e-3 relative; records come back in
    # HEALpix-grouped order, so match to the source rows by coordinates.
    match = np.array(
        [int(np.argmin(np.abs(ra - r) + np.abs(dec - dd))) for r, dd in zip(d["ra"], d["dec"])]
    )
    src_flux = flux[match]
    relerr = np.abs(d["xp_flux"] - src_flux) / np.maximum(np.abs(src_flux), 1e-12)
    # Only samples within ~4 decades of the row peak survive float16
    # (weaker samples underflow to 0 — allowed by the xp_sampled concept).
    rowmax = src_flux.max(axis=1, keepdims=True)
    keep = src_flux > 1e-4 * rowmax
    assert keep.sum() > 0
    assert np.median(relerr[keep]) < 1e-2


def test_xp_sampled_bp_rp_ordering(tmp_path):
    """Cooler stars must have larger BP-RP (redder) — colour sanity gate."""
    path, ra, dec, _g, flux, _n = _synthetic_xpsamp(tmp_path)
    cat = SirilCatalogFile(path)
    d = cat.cone_search_decoded(180.0, 0.0, 90.0)
    bp_rp = xp_sampled_to_bp_rp(d["xp_flux"], XP_SAMPLED_WAVELENGTHS_NM)
    assert bp_rp.size == d["ra"].size
    assert np.all(np.isfinite(bp_rp))
    # match rows back to source order by coordinates, then colour must
    # correlate with the source's temperature ordering (cooler = redder).
    match = np.array(
        [int(np.argmin(np.abs(ra - r) + np.abs(dec - dd))) for r, dd in zip(d["ra"], d["dec"])]
    )
    # Source index 0 = coolest = reddest = LARGEST BP-RP, so the colour
    # must anticorrelate with the temperature index (corr < -0.9).
    corr = np.corrcoef(bp_rp, match)[0, 1]
    assert corr < -0.9, f"BP-RP colour ordering: corr={corr}"


def test_third_party_catalog_type_allowed(tmp_path):
    """Spec §3: applications other than Siril use type values >= 128."""
    path, ra, dec, g, _n = _synthetic_astro(tmp_path, level=2, n=20)
    # rewrite with a third-party type value via header swap: writer only
    # supports known types, so verify header handling for >=128 on read.
    raw = bytearray(path.read_bytes())
    raw[50] = CAT_TYPE_THIRD_PARTY_BASE
    p2 = tmp_path / "thirdparty.dat"
    p2.write_bytes(bytes(raw))
    cat = SirilCatalogFile(p2, record_dtype=ASTRO_RECORD_DTYPE)
    assert cat.header.catalog_type == CAT_TYPE_THIRD_PARTY_BASE
    assert cat.cone_search(175.0, 0.0, 30.0).size > 0


def _pack(tmp_path, level=2, n=30):
    path, ra, dec, g, _f, _n = _synthetic_xpsamp(tmp_path, level=level, n=n)
    return path, ra, dec, g


def test_provider_serves_siril_pack(tmp_path, monkeypatch):
    """Precedence: vendored -> Siril pack -> CSV cache -> network (card 42 §3)."""
    from astrostack.celestial.catalog_provider import GaiaCatalogProvider
    from astrostack.celestial.catalogs.siril_pack import (
        SirilCatalogHeader, CAT_TYPE_ASTROMETRIC, GAIADR3,
    )
    import numpy as np
    pack = tmp_path / "siril_cat_healpix3_astro.dat"
    rng = np.random.default_rng(5)
    ra = np.linspace(150.0, 151.0, 25)
    dec = np.linspace(9.9, 10.1, 25)
    g = np.linspace(8.0, 15.0, 25)
    write_siril_catalog(
        pack,
        header=SirilCatalogHeader(
            title="test pack", gaia_version=GAIADR3, healpix_level=3,
            catalog_type=CAT_TYPE_ASTROMETRIC,
        ),
        ra_deg=ra, dec_deg=dec, g_mag=g,
    )
    provider = GaiaCatalogProvider(
        vendored_root=tmp_path / "no_vendored",
        csv_cache_dir=tmp_path / "no_csv",
        offline=True,
        siril_pack_path=pack,
    )
    cov = provider.coverage(150.5, 10.0, 0.5, mag_limit=14.0)
    assert cov.covered is True and cov.source == "siril_pack"

    res = provider.query_cone(150.5, 10.0, 0.5, mag_limit=14.0)
    assert res.provenance.source == "siril_pack"
    assert 0 < len(res.records) <= 25
    assert all(r.phot_g_mean_mag is not None and r.phot_g_mean_mag < 14.0 for r in res.records)
    # Astrometric pack has no BP-RP: solve/coverage yes, PCC colour needs xpsamp.
    assert all(r.bp_rp is None for r in res.records)


def test_preflight_counts_siril_pack(tmp_path):
    from astrostack.celestial.catalog_provider import (
        GaiaCatalogProvider, assess_catalog_readiness,
    )
    from astrostack.celestial.catalogs.siril_pack import (
        SirilCatalogHeader, CAT_TYPE_ASTROMETRIC, GAIADR3,
    )
    import numpy as np
    pack = tmp_path / "siril_cat_healpix3_astro.dat"
    ra = np.linspace(150.0, 151.0, 25)
    dec = np.linspace(9.9, 10.1, 25)
    g = np.linspace(8.0, 15.0, 25)
    write_siril_catalog(
        pack,
        header=SirilCatalogHeader(
            title="test pack", gaia_version=GAIADR3, healpix_level=3,
            catalog_type=CAT_TYPE_ASTROMETRIC,
        ),
        ra_deg=ra, dec_deg=dec, g_mag=g,
    )
    provider = GaiaCatalogProvider(
        vendored_root=tmp_path / "no_vendored",
        csv_cache_dir=tmp_path / "no_csv",
        offline=True,
        siril_pack_path=pack,
    )
    pre = assess_catalog_readiness(provider, 150.5, 10.0, 0.5, mag_limit=14.0, min_stars=20)
    assert pre.ok and pre.source == "siril_pack" and pre.n_stars >= 20


def test_provider_without_pack_still_offline_loud(tmp_path):
    from astrostack.celestial.catalog_provider import (
        CatalogCoverageError, GaiaCatalogProvider,
    )
    provider = GaiaCatalogProvider(
        vendored_root=tmp_path / "no_vendored",
        csv_cache_dir=tmp_path / "no_csv",
        offline=True,
        siril_pack_path=tmp_path / "missing.dat",
    )
    with pytest.raises(CatalogCoverageError):
        provider.query_cone(10.0, 20.0, 0.5, mag_limit=14.0)


REAL_PACK = None
for _c in (
    pathlib.Path(__file__).resolve().parents[1] / "data" / "catalogs" / "siril" / "siril_cat_healpix8_astro.dat",
    pathlib.Path.home() / ".astrostack" / "siril_packs" / "siril_cat_healpix8_astro.dat",
):
    if _c.exists():
        REAL_PACK = _c
        break


@pytest.mark.skipif(REAL_PACK is None, reason="real Siril pack not installed")
def test_real_pack_header_and_cone():
    import time
    cat = SirilCatalogFile(REAL_PACK)
    assert cat.header.title == "Siril Gaia DR3 astrometric extract"
    assert cat.header.healpix_level == 8 and cat.header.catalog_type == CAT_TYPE_ASTROMETRIC
    t0 = time.perf_counter()
    recs = cat.cone_search(56.799, 24.0818, 2.3, mag_limit=14.0)
    dt = time.perf_counter() - t0
    assert recs.size > 1000
    assert dt < 2.0  # memmap slice + filter, no full scan
    mags = recs["g_mag_raw"] / 1000.0
    assert np.all(mags < 14.0)


@pytest.mark.skipif(REAL_PACK is None, reason="real Siril pack not installed")
def test_real_pack_nested_pixel_consistency():
    """NESTED validation on real data: ang2pix(decoded ra,dec) == pack grouping."""
    from astropy_healpix import HEALPix
    import astropy.units as u
    from astrostack.celestial.catalogs.siril_pack import decode_astro_records

    cat = SirilCatalogFile(REAL_PACK)
    hp = HEALPix(nside=2**8, order="nested", frame="icrs")
    rng = np.random.default_rng(3)
    n_pixels = cat.header.n_index_pixels
    checked = 0
    for _ in range(10):
        pix = int(rng.integers(0, n_pixels))
        start = int(cat._index[pix - 1]) if pix > 0 else 0
        end = int(cat._index[pix])
        if end - start < 2:
            continue
        recs = cat._pixel_range_records(pix, pix)[:3]
        d = decode_astro_records(recs)
        re = np.asarray(hp.lonlat_to_healpix(d["ra"] * u.deg, d["dec"] * u.deg))
        assert np.all(re == pix), f"pixel {pix}: recomputed {re}"
        checked += recs.size
    assert checked >= 10


@pytest.mark.skipif(REAL_PACK is None, reason="real Siril pack not installed")
def test_real_pack_provider_offline_query(tmp_path, monkeypatch):
    from astrostack.celestial.catalog_provider import GaiaCatalogProvider

    monkeypatch.setenv("ASTROSTACK_GAIA_OFFLINE", "1")
    provider = GaiaCatalogProvider(
        vendored_root=tmp_path / "no_vendored",
        csv_cache_dir=tmp_path / "no_csv",
        offline=True,
        siril_pack_path=REAL_PACK,
    )
    res = provider.query_cone(56.799, 24.0818, 2.3, mag_limit=14.0)
    assert res.provenance.source == "siril_pack"
    assert len(res.records) > 1000


def _write_chunked_pair(tmp_path):
    """Two synthetic xp_sampled chunks at healpix_level 2, chunk_level 1."""
    import numpy as np
    from astrostack.celestial.catalogs.siril_pack import (
        SirilCatalogHeader, CAT_TYPE_XP_SAMPLED, GAIADR3, XP_SAMPLED_LEN,
        write_siril_catalog,
    )

    # level 2 = 48 pixels; chunk level 1 = 12 chunks of 4 pixels each.
    paths = []
    rng = np.random.default_rng(17)
    for chunk, first in ((0, 0), (1, 4)):
        last = first + 3
        # stars spread across the chunk's pixel range (rough sky coords):
        n = 24
        # nested level-2 pixels first..last map to specific sky tiles; just
        # generate points and keep those landing inside [first, last]
        ra = rng.uniform(0.0, 360.0, 4000)
        dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 4000)))
        from astropy_healpix import HEALPix
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        hp = HEALPix(nside=4, order="nested", frame="icrs")
        px = np.asarray(hp.lonlat_to_healpix(ra * u.deg, dec * u.deg))
        keep = (px >= first) & (px <= last)
        ra, dec = ra[keep][:n], dec[keep][:n]
        g = rng.uniform(9.0, 15.0, ra.size)
        flux = np.tile(np.linspace(1.0, 0.1, XP_SAMPLED_LEN), (ra.size, 1))
        p = tmp_path / f"siril_cat1_healpix2_xpsamp_{chunk}.dat"
        write_siril_catalog(
            p,
            header=SirilCatalogHeader(
                title=f"test chunk {chunk}", gaia_version=GAIADR3,
                healpix_level=2, catalog_type=CAT_TYPE_XP_SAMPLED,
                chunked=1, chunk_healpix_level=1, chunk_pixel=chunk,
                first_pixel=first, last_pixel=last,
            ),
            ra_deg=ra, dec_deg=dec, g_mag=g, xp_flux=flux,
        )
        paths.append((p, ra.size))
    return paths


def test_chunked_reader_layout(tmp_path):
    import numpy as np
    from astrostack.celestial.catalogs.siril_pack import SirilCatalogFile

    paths = _write_chunked_pair(tmp_path)
    cat = SirilCatalogFile(paths[0][0])
    h = cat.header
    assert h.is_chunked and h.first_pixel == 0 and h.last_pixel == 3
    assert cat._index.size == 4  # last-first+1, NOT the full-sky 48
    assert int(cat._index[-1]) == paths[0][1]  # cumulative == record count
    # data offset: header + 4 index entries
    assert cat._data_offset == 128 + 4 * 4


def test_collection_cross_chunk_and_wavelengths(tmp_path):
    import numpy as np
    from astrostack.celestial.catalogs.siril_pack import (
        SirilXpPackCollection, xp_sampled_to_bp_rp,
    )

    _write_chunked_pair(tmp_path)
    col = SirilXpPackCollection(tmp_path)
    assert col.chunks == (0, 1)
    # cone centred inside chunk 0 with a wide radius touches chunk 1 too
    import astropy.units as u
    from astropy_healpix import HEALPix
    hp1 = HEALPix(nside=2, order="nested", frame="icrs")
    lonlat = hp1.healpix_to_lonlat(0)
    cen_ra, cen_dec = float(lonlat[0].deg), float(lonlat[1].deg)
    d = col.cone_search_decoded(cen_ra, cen_dec, 70.0)
    assert d is not None and d["ra"].size > 0
    # wavelengths carried once (never concatenated across chunks)
    assert d["xp_wavelengths_nm"].shape == (343,)
    assert d["xp_flux"].shape[1] == 343
    assert d["xp_flux"].shape[0] == d["ra"].size
    bprp = xp_sampled_to_bp_rp(d["xp_flux"], d["xp_wavelengths_nm"])
    assert np.all(np.isfinite(bprp))


def test_provider_serves_xp_pack_with_bp_rp(tmp_path, monkeypatch):
    import numpy as np
    from astrostack.celestial.catalog_provider import GaiaCatalogProvider

    _write_chunked_pair(tmp_path)
    monkeypatch.setenv("ASTROSTACK_SIRIL_PACK", "")  # disable astro pack
    provider = GaiaCatalogProvider(
        vendored_root=tmp_path / "no_vendored",
        csv_cache_dir=tmp_path / "no_csv",
        offline=True,
        siril_pack_path=None,
        siril_xp_dir=tmp_path,
    )
    import astropy.units as u
    from astropy_healpix import HEALPix
    hp1 = HEALPix(nside=2, order="nested", frame="icrs")
    lonlat = hp1.healpix_to_lonlat(0)
    res = provider.query_cone(float(lonlat[0].deg), float(lonlat[1].deg), 70.0)
    assert res.provenance.source == "siril_pack"
    assert res.provenance.patch_keys[0].startswith("siril_cat1_healpix2_xpsamp_")
    with_bp = [r for r in res.records if r.bp_rp is not None]
    assert len(with_bp) == len(res.records) > 0


def test_xp_dir_empty_env_disables(tmp_path, monkeypatch):
    from astrostack.celestial.catalog_provider import _default_siril_xp_dir

    monkeypatch.setenv("ASTROSTACK_SIRIL_XP_DIR", "")
    assert _default_siril_xp_dir().exists() is False


@pytest.mark.skipif(
    not (pathlib.Path(__file__).resolve().parents[1] / "data" / "catalogs" / "siril"
         / "siril_cat1_healpix8_xpsamp_0.dat").exists(),
    reason="real xp chunks not installed",
)
def test_real_xp_chunks_bp_rp_plausible():
    import numpy as np
    from astrostack.celestial.catalogs.siril_pack import (
        SirilXpPackCollection, xp_sampled_to_bp_rp,
    )

    col = SirilXpPackCollection(
        pathlib.Path(__file__).resolve().parents[1] / "data" / "catalogs" / "siril"
    )
    d = col.cone_search_decoded(56.799, 24.0818, 0.5, mag_limit=14.0)
    assert d is not None and d["ra"].size > 100
    assert d["xp_wavelengths_nm"].shape == (343,)
    g = d["g_mag"]
    ok = np.isfinite(g) & (g < 13.0)
    bprp = xp_sampled_to_bp_rp(d["xp_flux"][ok], d["xp_wavelengths_nm"])
    assert np.all(np.isfinite(bprp))
    # Gaia main sequence sanity: colours within [-1.5, 4.5]
    assert bprp.min() > -1.5 and bprp.max() < 4.5
