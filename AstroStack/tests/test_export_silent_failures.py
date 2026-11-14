"""Silent-failure guards: NaN export, PNG write failure, memmap flush."""

from __future__ import annotations

import numpy as np
import pytest

from astrostack.atomic_memmap import AtomicMemmap
from astrostack.errors import StackError
from astrostack.export import save_png_preview, stretch_to_8bit as export_u8
from astrostack.stretch import stretch_to_8bit as stretch_u8


def test_export_all_nan_raises_instead_of_black_image() -> None:
    image = np.full((8, 8, 3), np.nan, dtype=np.float32)
    with pytest.raises(StackError, match="non-finite"):
        export_u8(image)


def test_stretch_module_all_nan_raises() -> None:
    image = np.full((8, 8), np.nan, dtype=np.float32)
    with pytest.raises(StackError, match="non-finite"):
        stretch_u8(image)


def test_partial_nan_is_counted_warned_and_zeroed() -> None:
    image = np.linspace(0.0, 1.0, 8 * 8 * 3, dtype=np.float32).reshape(8, 8, 3)
    image[0, 0] = np.nan
    with pytest.warns(RuntimeWarning, match="non-finite"):
        out = export_u8(image, method="linear")
    assert out.shape == (8, 8, 3)
    assert out[0, 0].tolist() == [0, 0, 0]
    assert out[4, 4].max() > 0


def test_png_write_failure_raises_even_if_old_file_exists(tmp_path, monkeypatch) -> None:
    out_path = tmp_path / "preview.png"
    out_path.write_bytes(b"old image")
    image = np.full((8, 8, 3), 0.2, dtype=np.float32)
    monkeypatch.setattr("astrostack.export.cv2.imwrite", lambda *a, **k: False)
    with pytest.raises(StackError, match="Failed to write PNG"):
        save_png_preview(image, out_path)
    assert out_path.read_bytes() == b"old image"


class _FlushFails:
    def __init__(self) -> None:
        self._mmap = self

    def flush(self) -> None:
        raise OSError("disk full")

    def close(self) -> None:
        pass


def test_publish_refuses_when_flush_fails(tmp_path) -> None:
    path = tmp_path / "work.bin"
    dest = tmp_path / "final.bin"
    mm = AtomicMemmap(path, dtype=np.float32, shape=(2,), mode="w+")
    mm._memmap = _FlushFails()  # noqa: SLF001 - inject a failing device
    with pytest.raises(StackError, match="flush failed"):
        mm.publish(dest)
    assert not dest.exists()


def test_exit_refuses_when_flush_fails(tmp_path) -> None:
    path = tmp_path / "work.bin"
    mm = AtomicMemmap(path, dtype=np.float32, shape=(2,), mode="w+")
    mm._memmap = _FlushFails()  # noqa: SLF001 - inject a failing device
    with pytest.raises(StackError, match="flush failed"):
        mm.__exit__(None, None, None)
