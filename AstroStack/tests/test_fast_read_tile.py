"""Card 82 — the GIL-free raw window reader for `read_tile`.

The engine's per-tile window reads went through astropy's `.section`
machinery — Python-heavy and GIL-bound: wall-level sampling (py-spy,
40 s engine capture) showed read_tile at ~10 s aggregate with 31 workers
barely overlapping (workers=4..31 changed the wall by only 6 %), i.e.
the reader blocked the whole producer pipeline.

The fast path reads the raw window bytes and converts them exactly as
astropy would (verified elementwise below — the astropy path stays as
the live oracle AND as the fallback for unsupported headers).  Anything
outside the supported subset (BLANK masking, BSCALE != 1, NAXIS != 2)
falls back to astropy, which is a correctness branch, not a failure.
"""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from astrostack.fits_io import read_tile, _raw_window_meta


def _write(tmp_path, name, data, **cards):
    hdu = fits.PrimaryHDU(data)
    for k, v in cards.items():
        hdu.header[k] = v
    p = tmp_path / name
    hdu.writeto(p, overwrite=True)
    return p


def _compare(path, shape, rng):
    import numpy as _np
    from astrostack.fits_io import open_fits

    for _ in range(4):
        y0 = int(rng.integers(0, shape[0] - 4))
        y1 = y0 + int(rng.integers(1, 6))
        x0 = int(rng.integers(0, shape[1] - 4))
        x1 = x0 + int(rng.integers(1, 6))
        got = read_tile(path, y0, y1, x0, x1)
        with open_fits(path, memmap=False) as hdus:
            want = _np.asarray(hdus[0].section[y0:y1, x0:x1], dtype=_np.float32)
        assert np.array_equal(got, want, equal_nan=True), (
            f"fast read != astropy at [{y0}:{y1}, {x0}:{x1}] of {path.name}")


def test_supported_variants_are_bit_exact_against_astropy(tmp_path):
    rng = np.random.default_rng(5)
    shape = (24, 30)

    i16 = (rng.integers(0, 4000, shape)).astype(np.int16)   # BZERO 0
    _compare(_write(tmp_path, "i16.fits", i16, BITPIX=16), shape, rng)

    u16raw = rng.integers(0, 65535, shape).astype(np.int16)  # pseudo-uint16
    _compare(_write(tmp_path, "u16.fits", u16raw, BITPIX=16, BZERO=32768),
             shape, rng)

    f32 = (1000.0 + rng.normal(0, 5, shape)).astype(np.float32)
    _compare(_write(tmp_path, "f32.fits", f32), shape, rng)

    f64 = (1000.0 + rng.normal(0, 5, shape)).astype(np.float64)
    _compare(_write(tmp_path, "f64.fits", f64), shape, rng)

    u8raw = rng.integers(0, 255, shape).astype(np.int8)      # pseudo-uint8
    _compare(_write(tmp_path, "u8.fits", u8raw, BITPIX=8, BZERO=128),
             shape, rng)

    i32raw = rng.integers(-(2**31), 2**31 - 1, shape).astype(np.int32)
    _compare(_write(tmp_path, "u32.fits", i32raw, BITPIX=32, BZERO=2**31),
             shape, rng)


def test_nan_in_floats_is_preserved(tmp_path):
    rng = np.random.default_rng(9)
    f32 = (1000.0 + rng.normal(0, 5, (24, 30))).astype(np.float32)
    f32[3, 4] = np.nan
    f32[7, 8] = np.inf
    path = _write(tmp_path, "nan.fits", f32)
    _compare(path, (24, 30), rng)


def test_unsupported_headers_fall_back_to_astropy(tmp_path):
    rng = np.random.default_rng(11)
    shape = (24, 30)
    i16 = rng.integers(0, 4000, shape).astype(np.int16)

    blanked = _write(tmp_path, "blank.fits", i16, BITPIX=16, BLANK=0)
    assert _raw_window_meta(blanked) is None, "BLANK masking must fall back"
    _compare(blanked, shape, rng)

    scaled = _write(tmp_path, "scaled.fits", i16, BITPIX=16, BSCALE=2.0)
    assert _raw_window_meta(scaled) is None, "BSCALE != 1 must fall back"
    _compare(scaled, shape, rng)

    cube = _write(tmp_path, "cube.fits", np.zeros((3, 24, 30), np.float32))
    assert _raw_window_meta(cube) is None, "NAXIS != 2 must fall back"
    # (section reads of the 2-D slice still work through the astropy path)
    with fits.open(cube, memmap=False) as hd:
        want = np.asarray(hd[0].section[1, 2:7, 3:9], dtype=np.float32)
    assert want.shape == (5, 6)


def test_supported_files_use_the_fast_path(tmp_path):
    f32 = np.zeros((24, 30), dtype=np.float32)
    path = _write(tmp_path, "fast.fits", f32)
    meta = _raw_window_meta(path)
    assert meta is not None and meta["width"] == 30 and meta["height"] == 24
