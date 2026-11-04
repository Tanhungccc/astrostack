"""Tests for the shared FITS-open guard (fits_io.open_fits)."""

from __future__ import annotations

import threading

import numpy as np
import pytest
from astropy.io import fits

from astrostack.fits_io import OPEN_FITS_LIMIT, OpenFitsLimiter, open_fits


def _write_frame(path) -> None:
    fits.PrimaryHDU(np.arange(16, dtype=np.float32).reshape(4, 4)).writeto(path)


def test_open_fits_reads_and_closes_the_hdul(tmp_path) -> None:
    path = tmp_path / "frame.fits"
    _write_frame(path)
    with open_fits(path, memmap=False) as hdus:
        assert hdus[0].data.shape == (4, 4)
    # astropy keeps the _File wrapper but closes it: the OS handle is released.
    assert hdus._file.closed is True
    assert hdus._file._file is not None and hdus._file._file.closed is True


def test_limiter_blocks_beyond_capacity() -> None:
    limiter = OpenFitsLimiter(1)
    entered = threading.Event()
    finished = threading.Event()

    def worker() -> None:
        with limiter:
            entered.set()
        finished.set()

    with limiter:
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        # The second acquisition must wait while the first is held.
        assert not entered.wait(0.2)
    thread.join(2.0)
    assert entered.is_set()
    assert finished.is_set()


def test_invalid_capacity_env_falls_back(monkeypatch) -> None:
    monkeypatch.setenv("ASTROSTACK_MAX_OPEN", "not-a-number")
    assert OpenFitsLimiter().capacity == 96


def test_process_limiter_is_shared() -> None:
    # fits_stack re-exports the same object, so the budget is not doubled.
    from astrostack import fits_stack

    assert fits_stack._OPEN_FITS_LIMIT is OPEN_FITS_LIMIT


def test_advanced_cli_rejects_removed_dft_method(tmp_path) -> None:
    from astrostack.cli_advanced import main

    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "stack",
                str(tmp_path),
                "-o",
                str(tmp_path / "out.fits"),
                "--reg-method",
                "dft",
            ]
        )
    assert excinfo.value.code == 2
