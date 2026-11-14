"""Mosaic-cache integrity (S11).

The calibrated mosaic cache is derived data, but a truncated ``.npy`` used
to be able to poison the next run: reads that failed were silently
"recomputed" and then written straight back over the same entry, and
``np.save`` was non-atomic.  These tests pin the contract:

* a corrupt entry is recomputed and NOT overwritten by the failed read;
* every cache write is all-or-nothing (temp sibling + ``os.replace``);
* a failed write leaves no ``.tmp`` debris behind.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrostack.integration.pipeline import IntegratedPipeline, _atomic_save_npy


def _write_rggb(path: Path, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.poisson(150, size=(32, 32)).astype(np.float32)
    arr[8, 14] += 4000.0
    header = fits.Header()
    header["BAYERPAT"] = "RGGB"
    fits.writeto(path, arr, header, overwrite=True)


def test_corrupt_cache_is_recomputed_not_overwritten(tmp_path: Path) -> None:
    source = tmp_path / "frame.fits"
    _write_rggb(source)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    pipeline = IntegratedPipeline()
    pipeline._cache_dir = cache_dir
    entry = cache_dir / f"{pipeline._cache_key(source, {})}.npy"
    entry.write_bytes(b"not a numpy array")

    corrected, pattern = pipeline._corrected_mosaic(source, {})

    assert pattern == "RGGB"
    assert corrected.shape == (32, 32)
    assert np.isfinite(corrected).all()
    # The failed read must not be papered over by a rewrite of the same entry.
    assert entry.read_bytes() == b"not a numpy array"

    # A clean cache miss writes the entry atomically and it loads back equal.
    entry.unlink()
    corrected_again, _ = pipeline._corrected_mosaic(source, {})
    np.testing.assert_array_equal(corrected_again, corrected)
    np.testing.assert_array_equal(np.load(entry), corrected)
    assert (cache_dir / f"{entry.name}.tmp").exists() is False


def test_atomic_save_failure_leaves_no_temp_file(tmp_path: Path) -> None:
    target = tmp_path / "cache_dir"
    target.mkdir()

    with pytest.raises(OSError):
        _atomic_save_npy(target, np.zeros(4, dtype=np.float32))

    assert not (tmp_path / "cache_dir.tmp").exists()


def test_atomic_save_replaces_existing_entry(tmp_path: Path) -> None:
    target = tmp_path / "entry.npy"
    target.write_bytes(b"stale")

    _atomic_save_npy(target, np.arange(3, dtype=np.float32))

    np.testing.assert_array_equal(np.load(target), np.arange(3, dtype=np.float32))
    assert not (tmp_path / "entry.npy.tmp").exists()
