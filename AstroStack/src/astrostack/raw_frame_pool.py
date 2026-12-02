"""Bounded uint16 full-frame pool with optional disk memmap spill (Chronos D1+D4).

Every FITS frame is read at most once from its scattered source file inside a
stacking run (`get_full` / `read_region`), honoring strict host RAM ceilings:

- Tier 1 (in-memory RAM): caches up to `ram_budget_bytes` (capped by free RAM)
  of immutable `uint16` frames. Small/medium stacks (e.g. <= ~90 4K frames on
  a 16 GB host) stay 100% in RAM with zero temp-file traffic.
- Tier 2 (contiguous `uint16` spill): when kept frames exceed the RAM budget AND
  `spill_dir` (`tempfile.gettempdir()`, typically `D:/tmp`) has at least
  `need + disk_reserve_bytes` free, overflow frames spill once into one
  contiguous `(M, H, W)` `uint16` file:
  - If `need <= mmap_budget_bytes` (auto-sized from free RAM so 250–300 frames
    stay blazingly fast), slices read via zero-copy `np.memmap`.
  - If `need > mmap_budget_bytes` (e.g. 1,000 frames 4K = ~16 GB on a 16 GB host),
    auto-downgrades to `readinto` contiguous binary reads (`peak_RSS` bounded!).
- Tier 3 (direct streaming fallback): when disk headroom is insufficient (or for
  non-uint16 / 3-D RGB frames beyond the RAM budget), overflow frames delegate
  directly to `reader(...)` — safe for 1,000+ 4K frames with zero RAM OOM.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Callable, Sequence

import numpy as np


_DEFAULT_MIN_RAM_BYTES = 256 * 1024 * 1024
_DEFAULT_MAX_RAM_BYTES = 1536 * 1024 * 1024
_DEFAULT_RAM_SHARE = 0.28
_DEFAULT_DISK_RESERVE_BYTES = 4 * 1024**3


def available_ram_bytes() -> int:
    """Return best-effort currently available physical host RAM in bytes."""
    try:
        import psutil  # type: ignore

        avail = int(psutil.virtual_memory().available)
        if avail > 0:
            return avail
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                if stat.ullAvailPhys > 0:
                    return int(stat.ullAvailPhys)
        except Exception:
            pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except Exception:
        pass
    return 2 * 1024**3


def resolve_ram_budget_bytes(explicit_bytes: int | None = None) -> int:
    """Compute strict RAM ceiling for raw frame caching."""
    if explicit_bytes is not None:
        return max(0, int(explicit_bytes))
    env_mb = os.environ.get("ASTROSTACK_RAW_POOL_MB", "").strip()
    if env_mb:
        try:
            return max(0, int(float(env_mb) * 1024 * 1024))
        except ValueError:
            pass
    avail = available_ram_bytes()
    return max(
        _DEFAULT_MIN_RAM_BYTES,
        min(_DEFAULT_MAX_RAM_BYTES, int(avail * _DEFAULT_RAM_SHARE)),
    )


def pool_enabled() -> bool:
    """Global kill-switch for benchmarking/testing (`ASTROSTACK_RAW_POOL=0`)."""
    val = os.environ.get("ASTROSTACK_RAW_POOL", "").strip().lower()
    return val not in {"0", "off", "false", "no"}


class RawFramePool:
    """Thread-safe, RAM-bounded uint16 frame cache with optional disk spill."""

    def __init__(
        self,
        paths: Sequence[Path],
        shape: tuple[int, int],
        reader: Callable[..., np.ndarray],
        *,
        rgb_input: bool = False,
        enabled: bool | None = None,
        ram_budget_bytes: int | None = None,
        mmap_budget_bytes: int | None = None,
        spill_dir: Path | None = None,
        disk_reserve_bytes: int = _DEFAULT_DISK_RESERVE_BYTES,
    ) -> None:
        self.paths: tuple[Path, ...] = tuple(Path(p) for p in paths)
        self.shape: tuple[int, int] = (int(shape[0]), int(shape[1]))
        self._reader = reader
        self._rgb_input = bool(rgb_input)
        self._enabled = pool_enabled() if enabled is None else bool(enabled)
        self._ram_budget_bytes = (
            resolve_ram_budget_bytes(ram_budget_bytes) if self._enabled else 0
        )
        self._mmap_budget_bytes = (
            max(0, int(mmap_budget_bytes))
            if mmap_budget_bytes is not None
            else max(512 * 1024 * 1024, int(available_ram_bytes() * 0.75))
        )
        self._spill_dir = Path(spill_dir) if spill_dir is not None else Path(tempfile.gettempdir())
        self._disk_reserve_bytes = max(0, int(disk_reserve_bytes))

        self._lock = threading.Lock()
        self._path_locks: dict[Path, threading.Lock] = {
            p: threading.Lock() for p in self.paths
        }
        self._ram_frames: dict[Path, np.ndarray] = {}
        self._ram_bytes_used = 0
        self._uncacheable: set[Path] = set()

        self._index_by_path: dict[Path, int] = {
            p: idx for idx, p in enumerate(self.paths)
        }
        frame_u16_bytes = max(1, self.shape[0] * self.shape[1] * 2)
        self._ram_slot_limit = (
            self._ram_budget_bytes // frame_u16_bytes if self._enabled else 0
        )
        self._overflow_slots: dict[Path, int] = {
            p: idx - self._ram_slot_limit
            for idx, p in enumerate(self.paths)
            if idx >= self._ram_slot_limit
        }
        self._overflow_ready: set[Path] = set()
        self._spill_path: Path | None = None
        self._mmap: np.memmap | None = None
        self._spill_mode: str = "none"
        self._spill_disabled = self._rgb_input or not self._enabled or not self._overflow_slots
        self._hits = 0
        self._misses = 0

    def _ensure_spill_storage(self) -> tuple[str, Path | None]:
        """Lazily allocate contiguous overflow storage (memmap or binary file)."""
        if self._spill_mode != "none":
            return self._spill_mode, self._spill_path
        if self._spill_disabled:
            return "none", None
        need_bytes = len(self._overflow_slots) * self.shape[0] * self.shape[1] * 2
        try:
            self._spill_dir.mkdir(parents=True, exist_ok=True)
            free_bytes = int(shutil.disk_usage(self._spill_dir).free)
        except Exception:
            self._spill_disabled = True
            return "none", None
        if free_bytes < need_bytes + self._disk_reserve_bytes:
            self._spill_disabled = True
            return "none", None
        use_mmap = need_bytes <= self._mmap_budget_bytes
        tmp_path: Path | None = None
        try:
            fd, name = tempfile.mkstemp(
                prefix="astrostack-rawpool-",
                suffix=".dat",
                dir=str(self._spill_dir),
            )
            os.close(fd)
            tmp_path = Path(name)
            if use_mmap:
                self._mmap = np.memmap(
                    tmp_path,
                    dtype=np.uint16,
                    mode="r+",
                    shape=(len(self._overflow_slots), self.shape[0], self.shape[1]),
                    order="C",
                )
                self._spill_mode = "mmap"
            else:
                with open(tmp_path, "wb") as fh:
                    fh.truncate(need_bytes)
                self._spill_mode = "readinto"
            self._spill_path = tmp_path
            return self._spill_mode, self._spill_path
        except Exception:
            self._spill_disabled = True
            self._mmap = None
            self._spill_mode = "none"
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
            return "none", None

    def _read_spill_slice(
        self,
        fh,
        slot: int,
        y_start: int,
        y_end: int,
        x_start: int,
        x_end: int,
        *,
        preserve_uint16: bool,
    ) -> np.ndarray:
        """Read `[y_start:y_end, x_start:x_end]` from either memmap or binary stream."""
        h, w = self.shape
        rows = max(0, int(y_end) - int(y_start))
        cols = max(0, int(x_end) - int(x_start))
        if rows == 0 or cols == 0:
            dtype = np.uint16 if preserve_uint16 else np.float32
            return np.empty((rows, cols), dtype=dtype)
        mm = self._mmap
        if mm is not None:
            sub = mm[slot, int(y_start):int(y_end), int(x_start):int(x_end)]
            if preserve_uint16:
                return np.array(sub, copy=True)
            return np.asarray(sub, dtype=np.float32)
        if fh is None:
            raise OSError("missing spill stream")
        offset_bytes = (slot * h * w + int(y_start) * w) * 2
        fh.seek(offset_bytes)
        band = np.empty((rows, w), dtype=np.uint16)
        nread = fh.readinto(memoryview(band))
        if nread != band.nbytes:
            raise OSError(f"short spill read: {nread} of {band.nbytes} bytes")
        if int(x_start) == 0 and int(x_end) == w:
            return band if preserve_uint16 else band.astype(np.float32)
        sub = band[:, int(x_start):int(x_end)]
        if preserve_uint16:
            return np.array(sub, copy=True)
        return np.asarray(sub, dtype=np.float32)

    def _try_store(self, path: Path, arr: np.ndarray) -> bool:
        """Store an already-read full `(H, W)` frame in RAM or spill storage if eligible."""
        if not self._enabled or self._rgb_input:
            return False
        if arr.ndim != 2 or tuple(arr.shape) != self.shape:
            with self._lock:
                self._uncacheable.add(path)
            return False
        idx = self._index_by_path.get(path)
        if idx is None:
            return False
        if idx < self._ram_slot_limit:
            with self._lock:
                if path in self._ram_frames:
                    return True
                if self._ram_bytes_used + arr.nbytes <= self._ram_budget_bytes:
                    ro = arr if (arr.flags.c_contiguous and arr.flags.owndata) else np.array(arr, copy=True)
                    if ro.flags.writeable:
                        ro.setflags(write=False)
                    self._ram_frames[path] = ro
                    self._ram_bytes_used += ro.nbytes
                    return True
        if arr.dtype == np.uint16 and path in self._overflow_slots:
            with self._lock:
                if path in self._overflow_ready:
                    return True
                mode, sp = self._ensure_spill_storage()
                slot = self._overflow_slots[path]
                mm = self._mmap
                if mode == "mmap" and mm is not None:
                    mm[slot, :, :] = arr
                    self._overflow_ready.add(path)
                    return True
                if mode == "readinto" and sp is not None:
                    frame_bytes = self.shape[0] * self.shape[1] * 2
                    contig = np.ascontiguousarray(arr, dtype=np.uint16)
                    with open(sp, "r+b") as fh:
                        fh.seek(slot * frame_bytes)
                        fh.write(memoryview(contig))
                    self._overflow_ready.add(path)
                    return True
        with self._lock:
            self._uncacheable.add(path)
        return False

    def seed_full(self, path: Path, arr: np.ndarray) -> None:
        """Populate pool from an existing full-frame read without re-reading."""
        if not self._enabled or self._rgb_input:
            return
        p = Path(path)
        if p in self._ram_frames or p in self._overflow_ready or p in self._uncacheable:
            return
        self._try_store(p, arr)

    def _lookup(self, path: Path) -> tuple[np.ndarray | None, int | None, bool]:
        with self._lock:
            ram_arr = self._ram_frames.get(path)
            if ram_arr is not None:
                self._hits += 1
                return ram_arr, None, True
            if path in self._overflow_ready and self._spill_path is not None:
                self._hits += 1
                return None, self._overflow_slots[path], True
            if path in self._uncacheable or not self._enabled or self._rgb_input:
                return None, None, False
            return None, None, True

    def is_cached(self, path: Path) -> bool:
        """True when `path` can be served from RAM or spill storage with zero FITS I/O."""
        p = Path(path)
        with self._lock:
            return p in self._ram_frames or (
                p in self._overflow_ready and self._spill_path is not None
            )

    def all_cached(self, paths: Sequence[Path]) -> bool:
        """True when every path in `paths` is already cached in the pool."""
        if not self._enabled or self._rgb_input:
            return False
        with self._lock:
            has_sp = self._spill_path is not None
            return all(
                (Path(p) in self._ram_frames)
                or (has_sp and Path(p) in self._overflow_ready)
                for p in paths
            )

    def _populate(self, path: Path) -> tuple[np.ndarray | None, int | None]:
        """Read full frame once under its per-path lock and cache if possible."""
        plock = self._path_locks.setdefault(path, threading.Lock())
        with plock:
            ram_arr, slot, can_cache = self._lookup(path)
            if ram_arr is not None or slot is not None:
                return ram_arr, slot
            if not can_cache:
                return None, None
            h, w = self.shape
            full = self._reader(path, 0, h, 0, w, preserve_uint16=True)
            with self._lock:
                self._misses += 1
            if self._try_store(path, full):
                with self._lock:
                    if path in self._ram_frames:
                        return self._ram_frames[path], None
                    if path in self._overflow_ready and self._spill_path is not None:
                        return None, self._overflow_slots[path]
            return full, None

    def get_full(self, path: Path, *, preserve_uint16: bool = False) -> np.ndarray:
        """Return full `(H, W)` image, reading from FITS at most once."""
        p = Path(path)
        ram_arr, slot, can_cache = self._lookup(p)
        if ram_arr is not None:
            return (
                ram_arr
                if (preserve_uint16 or ram_arr.dtype == np.float32)
                else ram_arr.astype(np.float32)
            )
        if slot is not None and self._mmap is not None:
            return self._read_spill_slice(
                None, slot, 0, self.shape[0], 0, self.shape[1],
                preserve_uint16=preserve_uint16,
            )
        if slot is not None and self._spill_path is not None:
            with open(self._spill_path, "rb") as fh:
                return self._read_spill_slice(
                    fh, slot, 0, self.shape[0], 0, self.shape[1],
                    preserve_uint16=preserve_uint16,
                )
        if not can_cache:
            h, w = self.shape
            return self._reader(p, 0, h, 0, w, preserve_uint16=preserve_uint16)

        arr, slot = self._populate(p)
        if arr is not None:
            return (
                arr
                if (preserve_uint16 or arr.dtype == np.float32)
                else arr.astype(np.float32)
            )
        if slot is not None and self._mmap is not None:
            return self._read_spill_slice(
                None, slot, 0, self.shape[0], 0, self.shape[1],
                preserve_uint16=preserve_uint16,
            )
        if slot is not None and self._spill_path is not None:
            with open(self._spill_path, "rb") as fh:
                return self._read_spill_slice(
                    fh, slot, 0, self.shape[0], 0, self.shape[1],
                    preserve_uint16=preserve_uint16,
                )
        h, w = self.shape
        return self._reader(p, 0, h, 0, w, preserve_uint16=preserve_uint16)

    def read_region(
        self,
        path: Path,
        y_start: int,
        y_end: int,
        x_start: int = 0,
        x_end: int | None = None,
        *,
        preserve_uint16: bool = False,
    ) -> np.ndarray:
        """Return region `[y_start:y_end, x_start:x_end]`, reading full frame once on miss."""
        p = Path(path)
        xs = 0 if x_start is None else int(x_start)
        xe = self.shape[1] if x_end is None else int(x_end)
        ram_arr, slot, can_cache = self._lookup(p)
        if ram_arr is not None:
            sub = ram_arr[y_start:y_end, xs:xe]
            if preserve_uint16 or sub.dtype == np.float32:
                return np.array(sub, copy=True)
            return sub.astype(np.float32, copy=True)
        if slot is not None and self._mmap is not None:
            return self._read_spill_slice(
                None, slot, y_start, y_end, xs, xe,
                preserve_uint16=preserve_uint16,
            )
        if slot is not None and self._spill_path is not None:
            with open(self._spill_path, "rb") as fh:
                return self._read_spill_slice(
                    fh, slot, y_start, y_end, xs, xe,
                    preserve_uint16=preserve_uint16,
                )
        if not can_cache:
            return self._reader(
                p, y_start, y_end, xs, xe, preserve_uint16=preserve_uint16
            )

        plock = self._path_locks.setdefault(p, threading.Lock())
        with plock:
            ram_arr, slot, can_cache = self._lookup(p)
            if ram_arr is None and slot is None and can_cache:
                h, w = self.shape
                full = self._reader(p, 0, h, 0, w, preserve_uint16=True)
                with self._lock:
                    self._misses += 1
                self._try_store(p, full)
                sub = full[y_start:y_end, xs:xe]
                if preserve_uint16 or sub.dtype == np.float32:
                    return np.array(sub, copy=True)
                return sub.astype(np.float32, copy=True)
        if ram_arr is not None:
            sub = ram_arr[y_start:y_end, xs:xe]
            if preserve_uint16 or sub.dtype == np.float32:
                return np.array(sub, copy=True)
            return sub.astype(np.float32, copy=True)
        if slot is not None and self._mmap is not None:
            return self._read_spill_slice(
                None, slot, y_start, y_end, xs, xe,
                preserve_uint16=preserve_uint16,
            )
        if slot is not None and self._spill_path is not None:
            with open(self._spill_path, "rb") as fh:
                return self._read_spill_slice(
                    fh, slot, y_start, y_end, xs, xe,
                    preserve_uint16=preserve_uint16,
                )
        return self._reader(p, y_start, y_end, xs, xe, preserve_uint16=preserve_uint16)

    def read_regions_batch(
        self,
        paths: Sequence[Path],
        y_start: int,
        y_end: int,
        x_start: int = 0,
        x_end: int | None = None,
        *,
        preserve_uint16: bool = False,
    ) -> list[np.ndarray]:
        """Read the same `[y_start:y_end, x_start:x_end]` window for a batch cleanly."""
        xs = 0 if x_start is None else int(x_start)
        xe = self.shape[1] if x_end is None else int(x_end)
        spill = self._spill_path
        fh = (
            open(spill, "rb")
            if (spill is not None and self._mmap is None)
            else None
        )
        try:
            out: list[np.ndarray] = []
            for p in paths:
                pp = Path(p)
                ram_arr, slot, _can = self._lookup(pp)
                if ram_arr is not None:
                    sub = ram_arr[y_start:y_end, xs:xe]
                    if preserve_uint16 or sub.dtype == np.float32:
                        out.append(np.array(sub, copy=True))
                    else:
                        out.append(sub.astype(np.float32, copy=True))
                elif slot is not None and (self._mmap is not None or fh is not None):
                    out.append(
                        self._read_spill_slice(
                            fh, slot, y_start, y_end, xs, xe,
                            preserve_uint16=preserve_uint16,
                        )
                    )
                else:
                    out.append(
                        self.read_region(
                            pp, y_start, y_end, xs, xe, preserve_uint16=preserve_uint16
                        )
                    )
            return out
        finally:
            if fh is not None:
                fh.close()

    def stats(self) -> dict[str, int | bool | str]:
        with self._lock:
            return {
                "enabled": self._enabled,
                "ram_frames": len(self._ram_frames),
                "ram_mb": self._ram_bytes_used // (1024 * 1024),
                "spill_frames": len(self._overflow_ready),
                "spill_mode": self._spill_mode,
                "uncacheable": len(self._uncacheable),
                "hits": self._hits,
                "misses": self._misses,
            }

    def close(self) -> None:
        """Close memmap/RAM buffers and unlink any spill file (idempotent, Windows-safe)."""
        with self._lock:
            mm = self._mmap
            self._mmap = None
            spill = self._spill_path
            self._spill_path = None
            self._spill_mode = "none"
            self._overflow_ready.clear()
            self._ram_frames.clear()
            self._ram_bytes_used = 0
        if mm is not None:
            try:
                mm._mmap.close()
            except Exception:
                pass
            del mm
        if spill is not None:
            try:
                spill.unlink(missing_ok=True)
            except Exception:
                pass
