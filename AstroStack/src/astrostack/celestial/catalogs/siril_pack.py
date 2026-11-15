"""Reader/writer for the Siril HEALpixel Catalog Format (card 42, L1 packs).

Implements the published open specification:
    "Specification for the Siril HEALpixel Catalog Format" 1.0.0,
    arXiv:2501.12466 (Zenodo DOI 10.5281/zenodo.14697486), CC-BY-4.0.
The spec explicitly invites third-party catalogs (catalog-type values
>= 128).  Data itself is Gaia DR3 (ESA/Gaia/DPAC, CC BY-SA 4.0) — credit
required on redistribution; per-user local copies are not redistribution.

File layout (all little-endian):
    HEADER   128 bytes (title 48B + version/level/type/chunk bytes + fields)
    INDEX    12*4**level uint32 cumulative per-pixel source counts
    DATA     fixed-size packed records, grouped by HEALpixel in pixel order

Record types (spec §3):
    ASTROMETRIC (16 B):  int32 RA_scaled, int32 Dec_scaled (scale
        360/(2**31-1) for BOTH axes), int16 dRA/dDec (mas/yr), uint16 Teff
        (K, 0 = unknown), int16 G_mean_mag (scale 1e-3).
    XP_SAMPLED (701 B):  int32 RA_scaled, int32 Dec_scaled, int16 dRA,
        int16 dDec, int16 G_mean_mag, int8 fexpo, uint16[343] flux as
        IEEE-754 float16 bits; value = half_to_float(raw) / 10**fexpo at
        wavelengths 336..1020 nm step 2 nm.

HEALpix numbering: NESTED (spec §7 relies on nearby-sky pixels having
nearby numbers, which holds for nested order).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "HEADER_SIZE",
    "GAIADR3",
    "CAT_TYPE_ASTROMETRIC",
    "CAT_TYPE_XP_SAMPLED",
    "CAT_TYPE_THIRD_PARTY_BASE",
    "ASTRO_RECORD_DTYPE",
    "XP_SAMPLED_RECORD_DTYPE",
    "XP_SAMPLED_WAVELENGTHS_NM",
    "SirilCatalogHeaderError",
    "SirilCatalogHeader",
    "SirilCatalogFile",
    "write_siril_catalog",
    "decode_astro_records",
    "decode_xp_sampled_records",
    "xp_sampled_to_bp_rp",
    "SirilXpPackCollection",
]

HEADER_SIZE = 128
TITLE_SIZE = 48
GAIADR3 = 3  # header gaia-version enum (spec §3)
CAT_TYPE_ASTROMETRIC = 1
CAT_TYPE_XP_SAMPLED = 2
CAT_TYPE_THIRD_PARTY_BASE = 128  # spec §3: non-Siril catalogs use >= 128

ANGLE_SCALE_DEG = 360.0 / (2**31 - 1)  # ≈ 0.6038 mas; used for RA AND Dec (spec §3)
G_MAG_SCALE = 1000.0  # G_mean_mag is scaled by 1e-3
XP_SAMPLED_WAVELENGTHS_NM = np.arange(336.0, 1021.0, 2.0)  # 343 samples (spec §3)
XP_SAMPLED_LEN = int(XP_SAMPLED_WAVELENGTHS_NM.size)
assert XP_SAMPLED_LEN == 343

ASTRO_RECORD_DTYPE = np.dtype(
    [
        ("ra_scaled", "<i4"),
        ("dec_scaled", "<i4"),
        ("d_ra_mas_yr", "<i2"),
        ("d_dec_mas_yr", "<i2"),
        ("teff_k", "<u2"),
        ("g_mag_raw", "<i2"),
    ]
)
assert ASTRO_RECORD_DTYPE.itemsize == 16

XP_SAMPLED_RECORD_DTYPE = np.dtype(
    [
        ("ra_scaled", "<i4"),
        ("dec_scaled", "<i4"),
        ("d_ra_mas_yr", "<i2"),
        ("d_dec_mas_yr", "<i2"),
        ("g_mag_raw", "<i2"),
        ("fexpo", "<i1"),
        ("flux_raw", "<u2", (XP_SAMPLED_LEN,)),
    ]
)
assert XP_SAMPLED_RECORD_DTYPE.itemsize == 701

_HEADER_DTYPE = np.dtype(
    [
        ("title", "S48"),
        ("gaia_version", "u1"),
        ("healpix_level", "u1"),
        ("catalog_type", "u1"),
        ("chunked", "u1"),
        ("chunk_healpix_level", "u1"),
        ("chunk_pixel", "<u4"),
        ("first_pixel", "<u4"),
        ("last_pixel", "<u4"),
        ("reserved", "S63"),
    ]
)
assert _HEADER_DTYPE.itemsize == HEADER_SIZE


class SirilCatalogHeaderError(ValueError):
    """Raised when a file does not conform to the 1.0.0 header spec."""


@dataclass(frozen=True)
class SirilCatalogHeader:
    """Parsed 128-byte header (spec §3)."""

    title: str
    gaia_version: int
    healpix_level: int
    catalog_type: int
    chunked: int = 0
    chunk_healpix_level: int = 0
    chunk_pixel: int = 0
    first_pixel: int = 0
    last_pixel: int = 0

    @property
    def is_chunked(self) -> bool:
        return self.chunked != 0

    @property
    def n_index_pixels(self) -> int:
        return 12 * 4 ** int(self.healpix_level)

    def to_bytes(self) -> bytes:
        h = np.zeros(1, dtype=_HEADER_DTYPE)
        title = self.title.encode("ascii")
        if len(title) > TITLE_SIZE:
            raise SirilCatalogHeaderError(
                f"title exceeds {TITLE_SIZE} bytes: {len(title)}"
            )
        h[0] = (
            title,
            self.gaia_version,
            self.healpix_level,
            self.catalog_type,
            self.chunked,
            self.chunk_healpix_level,
            self.chunk_pixel,
            self.first_pixel,
            self.last_pixel,
            b"\x00" * 63,
        )
        return h.tobytes()

    @classmethod
    def from_bytes(cls, raw: bytes) -> "SirilCatalogHeader":
        if len(raw) != HEADER_SIZE:
            raise SirilCatalogHeaderError(
                f"header must be {HEADER_SIZE} bytes, got {len(raw)}"
            )
        h = np.frombuffer(raw, dtype=_HEADER_DTYPE, count=1)[0]
        title = h["title"].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        if h["healpix_level"] < 1 or h["healpix_level"] > 12:
            raise SirilCatalogHeaderError(
                f"healpix level {h['healpix_level']} outside spec range 1..12"
            )
        return cls(
            title=title,
            gaia_version=int(h["gaia_version"]),
            healpix_level=int(h["healpix_level"]),
            catalog_type=int(h["catalog_type"]),
            chunked=int(h["chunked"]),
            chunk_healpix_level=int(h["chunk_healpix_level"]),
            chunk_pixel=int(h["chunk_pixel"]),
            first_pixel=int(h["first_pixel"]),
            last_pixel=int(h["last_pixel"]),
        )


def _record_dtype_for(catalog_type: int) -> np.dtype:
    if catalog_type == CAT_TYPE_ASTROMETRIC:
        return ASTRO_RECORD_DTYPE
    if catalog_type == CAT_TYPE_XP_SAMPLED:
        return XP_SAMPLED_RECORD_DTYPE
    raise SirilCatalogHeaderError(
        f"unsupported catalog type {catalog_type} (known: 1=astro, 2=xpsamp; "
        "third-party types >=128 need their own record spec)"
    )


def decode_astro_records(records: np.ndarray) -> dict[str, np.ndarray]:
    """Decode astrometric records into physical units (spec §3)."""
    ra = np.asarray(records["ra_scaled"], dtype=np.float64) * ANGLE_SCALE_DEG
    dec = np.asarray(records["dec_scaled"], dtype=np.float64) * ANGLE_SCALE_DEG
    out = {
        "ra": ra % 360.0,
        "dec": dec,
        "pm_ra_mas_yr": records["d_ra_mas_yr"].astype(np.float64),
        "pm_dec_mas_yr": records["d_dec_mas_yr"].astype(np.float64),
        "g_mag": np.asarray(records["g_mag_raw"], dtype=np.float64) / G_MAG_SCALE,
    }
    if "teff_k" in records.dtype.names:
        out["teff_k"] = records["teff_k"].astype(np.float64)
    return out


def decode_xp_sampled_records(records: np.ndarray) -> dict[str, np.ndarray]:
    """Decode xp_sampled records into physical units (spec §3)."""
    out = decode_astro_records(records)
    # float16 bits stored as uint16: reinterpret, then apply the common exponent.
    flux = np.ascontiguousarray(np.asarray(records["flux_raw"], dtype=np.uint16))
    values = (
        np.frombuffer(flux, dtype=np.float16).reshape(flux.shape)
    ).astype(np.float64)
    out["xp_flux"] = values / np.float_power(10.0, records["fexpo"][:, None])
    out["xp_wavelengths_nm"] = XP_SAMPLED_WAVELENGTHS_NM.copy()
    return out


def xp_sampled_to_bp_rp(xp_flux: np.ndarray, wavelengths_nm: np.ndarray) -> np.ndarray:
    """Approximate BP-RP from an xp_sampled spectrum.

    Integrates the sampled spectrum over the Gaia BP and RP passbands and
    converts to magnitudes: BP-RP = -2.5 log10(F_BP / F_RP).  Passband curves
    are triangle prototypes over [330, 680] nm (BP) and [630, 1060] nm (RP)
    peaking at 505 nm / 845 nm — a first-order approximation valid for
    colour-index use pending calibration against real Gaia data (card 42 §7).
    """
    x = np.asarray(wavelengths_nm, dtype=np.float64)
    bp_resp = np.clip(1.0 - np.abs(x - 505.0) / 175.0, 0.0, None)  # [330, 680]
    rp_resp = np.clip(1.0 - np.abs(x - 845.0) / 215.0, 0.0, None)  # [630, 1060]
    flux = np.clip(np.asarray(xp_flux, dtype=np.float64), 0.0, None)
    f_bp = np.trapezoid(flux * bp_resp[None, :], x, axis=-1)
    f_rp = np.trapezoid(flux * rp_resp[None, :], x, axis=-1)
    ratio = np.clip(f_bp, 1e-30, None) / np.clip(f_rp, 1e-30, None)
    return -2.5 * np.log10(np.clip(ratio, 1e-30, None))


def _angular_sep_deg(ra1, dec1, ra2, dec2):
    """Haversine angular separation (degrees), RA-wrap safe."""
    r1 = np.radians(np.asarray(ra1, dtype=np.float64))
    d1 = np.radians(np.asarray(dec1, dtype=np.float64))
    r2 = math.radians(float(ra2))
    d2 = math.radians(float(dec2))
    sd = np.sin((d1 - d2) / 2.0)
    sr = np.sin((r1 - r2) / 2.0)
    a = sd * sd + math.cos(d2) * np.cos(d1) * sr * sr
    return np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


class SirilCatalogFile:
    """Random-access reader over a Siril catalog ``.dat`` file (spec §7)."""

    def __init__(self, path: str | Path, record_dtype: np.dtype | None = None):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            head = f.read(HEADER_SIZE)
        self.header = SirilCatalogHeader.from_bytes(head)
        if record_dtype is not None:
            # Spec §8: third-party catalog types define records externally.
            self._dtype = np.dtype(record_dtype)
        else:
            self._dtype = _record_dtype_for(self.header.catalog_type)
        if self.header.is_chunked:
            # Chunked files store the index ONLY for their own pixel range
            # (first_pixel..last_pixel), cumulative within the file:
            # count(first) = index[0] (verified on real chunk 0: idx[16383]
            # == 212649 == record count — the spec's full-sky index size
            # describes monolithic files; card 42 §7).
            if self.header.last_pixel < self.header.first_pixel:
                raise SirilCatalogHeaderError(
                    f"chunked file {self.path.name}: last_pixel "
                    f"{self.header.last_pixel} < first_pixel {self.header.first_pixel}"
                )
            n_entries = int(self.header.last_pixel) - int(self.header.first_pixel) + 1
            self._index_base = int(self.header.first_pixel)
        else:
            n_entries = self.header.n_index_pixels
            self._index_base = 0
        self._index = np.memmap(
            self.path, dtype="<u4", mode="r",
            offset=HEADER_SIZE, shape=(n_entries,),
        )
        self._data_offset = HEADER_SIZE + n_entries * 4

    def _pixel_range_records(self, first: int, last: int) -> np.ndarray:
        # File-local cumulative index (chunked) or full-sky (monolithic).
        j_first = first - self._index_base
        j_last = last - self._index_base
        start = int(self._index[j_first - 1]) if j_first > 0 else 0
        end = int(self._index[j_last])
        n = end - start
        if n <= 0:
            return np.empty(0, dtype=self._dtype)
        return np.memmap(
            self.path, dtype=self._dtype, mode="r",
            offset=self._data_offset + start * self._dtype.itemsize,
            shape=(n,),
        )

    def cone_search(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        *,
        mag_limit: float | None = None,
    ) -> np.ndarray:
        """Cone search (spec §7): pixels touching the cone → ranges → records."""
        from astropy import units as u
        from astropy.coordinates import SkyCoord
        from astropy_healpix import HEALPix

        hp = HEALPix(nside=2 ** self.header.healpix_level, order="nested", frame="icrs")
        center = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg, frame="icrs")
        touching = np.asarray(
            hp.cone_search_skycoord(center, radius=float(radius_deg) * u.deg)
        )
        if touching.size == 0:
            return np.empty(0, dtype=self._dtype)
        if self.header.is_chunked:
            # A chunk file only holds its own pixel range — clamp the touching
            # set to [first_pixel, last_pixel] (card 42 §7).
            lo_px = int(self.header.first_pixel)
            hi_px = int(self.header.last_pixel)
            touching = touching[(touching >= lo_px) & (touching <= hi_px)]
            if touching.size == 0:
                return np.empty(0, dtype=self._dtype)
        # Reduce the pixel list to consecutive ranges (spec §7).
        out = []
        lo = prev = int(touching[0])
        for pix in touching[1:]:
            p = int(pix)
            if p == prev + 1:
                prev = p
                continue
            out.append(self._pixel_range_records(lo, prev))
            lo = prev = p
        out.append(self._pixel_range_records(lo, prev))
        nonempty = [r for r in out if r.size]
        records = np.concatenate(nonempty) if nonempty else np.empty(
            0, dtype=self._dtype
        )
        # Spec §7 post-read filter: pixels touching the cone may contain
        # sources outside it — keep only sources within the angular radius.
        if records.size:
            rr = np.asarray(records["ra_scaled"], dtype=np.float64) * ANGLE_SCALE_DEG
            dd = np.asarray(records["dec_scaled"], dtype=np.float64) * ANGLE_SCALE_DEG
            sep = _angular_sep_deg(
                rr % 360.0, dd, float(ra_deg), float(dec_deg)
            )
            records = records[sep <= float(radius_deg) + 1e-9]
        if mag_limit is None or records.size == 0:
            return np.asarray(records)
        mags = np.asarray(records["g_mag_raw"], dtype=np.float64) / G_MAG_SCALE
        return np.asarray(records[mags < float(mag_limit)])

    def cone_search_decoded(
        self, ra_deg: float, dec_deg: float, radius_deg: float,
        *, mag_limit: float | None = None,
    ) -> dict[str, np.ndarray]:
        records = self.cone_search(ra_deg, dec_deg, radius_deg, mag_limit=mag_limit)
        if self.header.catalog_type == CAT_TYPE_XP_SAMPLED:
            return decode_xp_sampled_records(records)
        return decode_astro_records(records)


def write_siril_catalog(
    path: str | Path,
    *,
    header: SirilCatalogHeader,
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    g_mag: np.ndarray,
    d_ra_mas_yr: np.ndarray | None = None,
    d_dec_mas_yr: np.ndarray | None = None,
    teff_k: np.ndarray | None = None,
    xp_flux: np.ndarray | None = None,
    xp_wavelengths_nm: np.ndarray | None = None,
    xp_fexpo: np.ndarray | None = None,
) -> int:
    """Write a monolithic catalog file (spec §3/§6); returns record count.

    Records are grouped by nested HEALpix at the header's level, in pixel
    order, with a cumulative index.  For ``CAT_TYPE_XP_SAMPLED`` pass
    ``xp_flux`` in physical units; the writer picks a common ``fexpo`` per
    record (spec §3) and encodes values as float16 raw bits.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy_healpix import HEALPix

    ra_deg = np.asarray(ra_deg, dtype=np.float64) % 360.0
    dec_deg = np.asarray(dec_deg, dtype=np.float64)
    g_mag = np.asarray(g_mag, dtype=np.float64)
    hp = HEALPix(nside=2 ** header.healpix_level, order="nested", frame="icrs")
    pixels = np.asarray(hp.lonlat_to_healpix(ra_deg * u.deg, dec_deg * u.deg))
    if header.is_chunked:
        # Chunked files hold only their own pixel range (verified on real
        # Siril chunk 0: index entries = last-first+1, cumulative within
        # file, records exact fit — card 42 §7).
        first_px = int(header.first_pixel)
        last_px = int(header.last_pixel)
        keep = (pixels >= first_px) & (pixels <= last_px)
        if not np.all(keep):
            ra_deg, dec_deg, g_mag = (
                ra_deg[keep], dec_deg[keep], g_mag[keep]
            )
            if xp_flux is not None:
                xp_flux = np.asarray(xp_flux)[keep]
            pixels = pixels[keep]
            if ra_deg.size == 0:
                index = np.zeros(last_px - first_px + 1, dtype="<u4")
                with open(path, "wb") as f:
                    f.write(header.to_bytes())
                    f.write(index.tobytes())
                return 0
        n_pixels = int(last_px) - int(first_px) + 1
        local = pixels - first_px
    else:
        n_pixels = header.n_index_pixels
        local = pixels
    order = np.argsort(local, kind="stable")
    local_sorted = local[order]
    counts = np.bincount(local_sorted, minlength=n_pixels).astype(np.int64)
    index = np.cumsum(counts).astype("<u4")
    if header.catalog_type == CAT_TYPE_XP_SAMPLED:
        if xp_flux is None:
            raise ValueError("xp_flux required for CAT_TYPE_XP_SAMPLED")
        wave = (
            XP_SAMPLED_WAVELENGTHS_NM
            if xp_wavelengths_nm is None
            else np.asarray(xp_wavelengths_nm)
        )
        if wave.size != XP_SAMPLED_LEN:
            raise ValueError(f"xp spectrum must have {XP_SAMPLED_LEN} samples")
        rec = np.empty(ra_deg.size, dtype=XP_SAMPLED_RECORD_DTYPE)
        _fill_common_fields(rec, order, ra_deg, dec_deg, g_mag, d_ra_mas_yr, d_dec_mas_yr)
        for i, src in enumerate(order):
            # Siril decode contract (io/remote_catalogues.c):
            #   value = half_to_float(raw) / 10**fexpo
            # so the encoder stores raw = value * 10**fexpo with fexpo
            # chosen (usually negative) to fit float16's ~1e-5..65504 range.
            vals = np.asarray(xp_flux[src], dtype=np.float64)
            finite = vals[np.isfinite(vals) & (vals != 0.0)]
            if finite.size:
                expo = int(3.0 - np.floor(np.log10(float(np.max(np.abs(finite))))))
            else:
                expo = 0
            expo = int(np.clip(expo, -127, 127))
            raw16 = (vals * np.float_power(10.0, expo)).astype(np.float16)
            rec[i] = (
                rec[i]["ra_scaled"], rec[i]["dec_scaled"], rec[i]["d_ra_mas_yr"],
                rec[i]["d_dec_mas_yr"], rec[i]["g_mag_raw"],
                np.int8(expo), raw16.view(np.uint16),
            )
    elif header.catalog_type == CAT_TYPE_ASTROMETRIC:
        rec = np.empty(ra_deg.size, dtype=ASTRO_RECORD_DTYPE)
        _fill_common_fields(rec, order, ra_deg, dec_deg, g_mag, d_ra_mas_yr, d_dec_mas_yr)
        teff = (
            np.zeros(ra_deg.size)
            if teff_k is None
            else np.asarray(teff_k, dtype=np.float64)[order]
        )
        rec["teff_k"] = np.clip(teff, 0, 65535).astype("<u2")
    else:
        raise SirilCatalogHeaderError(f"cannot write catalog type {header.catalog_type}")

    with open(path, "wb") as f:
        f.write(header.to_bytes())
        f.write(index.tobytes())
        f.write(np.ascontiguousarray(rec).tobytes())
    return int(ra_deg.size)


def _fill_common_fields(
    rec: np.ndarray,
    order: np.ndarray,
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    g_mag: np.ndarray,
    d_ra_mas_yr: np.ndarray | None,
    d_dec_mas_yr: np.ndarray | None,
) -> None:
    raw_ra = np.rint(ra_deg[order] / ANGLE_SCALE_DEG).astype("<i4")
    raw_dec = np.rint(dec_deg[order] / ANGLE_SCALE_DEG).astype("<i4")
    rec["ra_scaled"] = raw_ra
    rec["dec_scaled"] = raw_dec
    rec["g_mag_raw"] = np.rint(g_mag[order] * G_MAG_SCALE).astype("<i2")
    dra = np.zeros(ra_deg.size) if d_ra_mas_yr is None else np.asarray(d_ra_mas_yr)[order]
    ddec = np.zeros(ra_deg.size) if d_dec_mas_yr is None else np.asarray(d_dec_mas_yr)[order]
    rec["d_ra_mas_yr"] = np.rint(dra).astype("<i2")
    rec["d_dec_mas_yr"] = np.rint(ddec).astype("<i2")

class SirilXpPackCollection:
    """Multi-chunk xp_sampled pack reader (card 42 §3 L1x, spec §7 chunked).

    The Siril SPCC catalog ships as 48 bz2-compressed chunk files, one per
    level-1 HEALpixel (``siril_cat1_healpix8_xpsamp_<chunk>.dat`` after
    decompression).  A conesearch opens ONLY the chunks whose level-1 pixel
    touches the cone, so per-user installs of a few chunks still serve their
    fields offline.  Records decode through
    :func:`decode_xp_sampled_records`; :func:`xp_sampled_to_bp_rp` turns the
    sampled spectra into the BP-RP colour PCC needs.
    """

    def __init__(self, directory: str | Path = "data/catalogs/siril") -> None:
        import re

        self.directory = Path(directory)
        self._files: dict[int, Path] = {}
        if self.directory.is_dir():
            pat = re.compile(r"siril_cat\d+_healpix\d+_xpsamp_(\d+)\.dat$")
            for f in sorted(self.directory.glob("siril_cat*_healpix*_xpsamp_*.dat")):
                m = pat.match(f.name)
                if m:
                    self._files[int(m.group(1))] = f

    def __bool__(self) -> bool:
        return bool(self._files)

    @property
    def chunks(self) -> tuple[int, ...]:
        return tuple(sorted(self._files))

    def _touching_chunks(self, ra_deg: float, dec_deg: float, radius_deg: float) -> list[int]:
        """Level-1 pixels touching the cone, restricted to installed chunks."""
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        from astropy_healpix import HEALPix

        if not self._files:
            return []
        # Chunk level comes from the files themselves; all installed chunks
        # share one level (verified 1 for the Siril SPCC catalog).
        sample = SirilCatalogFile(next(iter(self._files.values())))
        level = int(sample.header.chunk_healpix_level) or 1
        hp = HEALPix(nside=2 ** level, order="nested", frame="icrs")
        center = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg, frame="icrs")
        touching = {int(p) for p in hp.cone_search_skycoord(center, radius=float(radius_deg) * u.deg)}
        return sorted(touching & set(self._files))

    def cone_search_decoded(
        self, ra_deg: float, dec_deg: float, radius_deg: float,
        *, mag_limit: float | None = None,
    ) -> dict[str, np.ndarray] | None:
        """Conesearch across installed chunks; None when nothing covers it."""
        chunks = self._touching_chunks(ra_deg, dec_deg, radius_deg)
        parts: list[dict[str, np.ndarray]] = []
        for chunk in chunks:
            cat = SirilCatalogFile(self._files[chunk])
            decoded = cat.cone_search_decoded(
                ra_deg, dec_deg, radius_deg, mag_limit=mag_limit
            )
            if decoded is not None and decoded["ra"].size:
                if cat.header.catalog_type == CAT_TYPE_XP_SAMPLED:
                    recs = cat.cone_search(ra_deg, dec_deg, radius_deg, mag_limit=mag_limit)
                    if recs.size:
                        xp = decode_xp_sampled_records(recs)
                        decoded["xp_flux"] = xp["xp_flux"]
                        decoded["xp_wavelengths_nm"] = xp["xp_wavelengths_nm"]
                parts.append(decoded)
        if not parts:
            return None
        keys = [k for k in parts[0].keys() if k != "xp_wavelengths_nm"]
        out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
        # The wavelength grid is identical for every record — carry one copy,
        # never concatenate it (it would double with each chunk, card 42 §7).
        if "xp_wavelengths_nm" in parts[0]:
            out["xp_wavelengths_nm"] = parts[0]["xp_wavelengths_nm"]
        return out
