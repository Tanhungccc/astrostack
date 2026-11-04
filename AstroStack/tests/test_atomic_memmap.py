"""Tests for the atomic memmap helper (crash-safe FITS output writes)."""

from __future__ import annotations

import numpy as np
import pytest

from astrostack.atomic_memmap import AtomicMemmap, atomic_memmap


def test_memmap_writes_and_flushes(tmp_path) -> None:
    path = tmp_path / "work.bin"
    with AtomicMemmap(
        path, dtype=np.float32, shape=(4, 4), mode="w+"
    ) as mm:
        mm[:] = 1.0
        mm[0, 0] = 9.0
    assert path.exists()
    data = np.fromfile(path, dtype=np.float32).reshape(4, 4)
    assert data[0, 0] == 9.0
    assert (data[1:] == 1.0).all()


def test_publish_moves_file_into_destination(tmp_path) -> None:
    path = tmp_path / "work.bin"
    dest = tmp_path / "final.bin"
    mm = AtomicMemmap(path, dtype=np.float32, shape=(2,), mode="w+")
    mm.__enter__()
    mm.array[:] = [3.0, 4.0]
    mm.publish(dest)
    assert dest.exists()
    assert not path.exists()
    assert np.fromfile(dest, dtype=np.float32).tolist() == [3.0, 4.0]
    with pytest.raises(RuntimeError):
        _ = mm.array  # noqa: SLF001


def test_exception_inside_context_unlinks_when_cleanup(tmp_path) -> None:
    path = tmp_path / "work.bin"
    with pytest.raises(RuntimeError, match="boom"):
        with AtomicMemmap(
            path, dtype=np.float32, shape=(2,), mode="w+"
        ) as mm:
            mm[0] = 1.0
            raise RuntimeError("boom")
    assert not path.exists()


def test_exception_inside_context_keeps_file_when_no_cleanup(
    tmp_path,
) -> None:
    path = tmp_path / "work.bin"
    with pytest.raises(RuntimeError, match="boom"):
        with AtomicMemmap(
            path,
            dtype=np.float32,
            shape=(2,),
            mode="w+",
            cleanup_on_error=False,
        ) as mm:
            mm[0] = 42.0
            raise RuntimeError("boom")
    assert path.exists()
    assert np.fromfile(path, dtype=np.float32)[0] == 42.0


def test_atomic_memmap_contextmanager_alias(tmp_path) -> None:
    path = tmp_path / "alias.bin"
    with atomic_memmap(
        path, dtype=np.float32, shape=(3,), mode="w+"
    ) as mm:
        mm[:] = 5.0
    assert np.fromfile(path, dtype=np.float32).tolist() == [5.0] * 3


def test_array_property_raises_before_open(tmp_path) -> None:
    mm = AtomicMemmap(
        tmp_path / "nope.bin", dtype=np.float32, shape=(1,), mode="w+"
    )
    with pytest.raises(RuntimeError, match="not been opened"):
        _ = mm.array
