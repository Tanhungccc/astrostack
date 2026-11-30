"""AP-31(a) / card 140 — estimate the run BEFORE it starts, honest about
how much this machine has taught us.

The DSPX pattern (card 95 §6.1) is a status line shown before Start: frame
count + bytes, **wall time with a confidence %**, the RAM the run will want
(their rule: beyond ¾ of free memory the job streams), and the disk it will
write.  The confidence is *learned locally*: seed 10 % (the seed timing comes
from another machine), every completed run teaches this machine how fast it
really is (a rescale), 100 % after 10 counted runs with the last 5 within
10 %, runs that were cancelled / failed / under 5 s never count, and the last
200 runs live in one small local file that is never sent anywhere.

Model (every constant carries its source — doctrine #9; history rescales it)::

    wall_s  = (FIXED_S + n_frames * FRAME_S + out_mpx * MPX_S) * scale
    need_B  = frame_px * FULLFRAME_BYTES_PER_PX + out_px * MASTER_BYTES_PER_PX
    disk_B  = out_px * MASTER_BYTES_PER_PX * (2 if with_services else 1) + pad

* ``FIXED_S = 6.6`` — measured fixed overhead of the CLI wall
  (``docs/21_ADR_ENGINE_DEFAULT.md:92``).
* ``FRAME_S = 1.25`` / ``MPX_S = 1.218`` — solved from the card-134 phase map
  of the 20-frame Helix LP ``process`` run (41.7 s = 6.6 fixed + 20×1.25
  per-frame work + 8.29 mpx × 1.218 output-scaled work: local_bayes 4.5 s +
  export 3.6 s + guided/BE/protect 2.0 s).
* ``FULLFRAME_BYTES_PER_PX = 28 * 4`` — card 132 measured ONE full-frame
  service call at 28× the frame's float32 size (the largest allocation class
  in a single call).  ``CHAIN_INFLIGHT = 5`` — the whole finish chain holds
  several such buffers at once: measured peak 4767.6 MB on the 8.29-Mpx
  session = 5.1× the single-call footprint (card 154; the old model guessed
  ONE call and underestimated the peak 4.6× — the planner then said
  ``streamed: false`` while the run was already over the machine's free
  RAM).
* ``MASTER_BYTES_PER_PX = 12
CHAIN_INFLIGHT = 5        # card 154: measured chain-wide buffer multiplier`` — the master is a float32 ``(3, H, W)``.

The estimator is deliberately simple and *measured*: its job is to say "about
this long, and here is how sure I am", not to be exact.  ``scale`` (median of
actual/predicted over counted runs) is what makes it learn the machine; the
seed constants only have to be right within ~2× on day one.

``estimate``/``actuals`` are recorded in ``<master>.plan.json`` (card 139's
provenance extended to the run itself); the run never fails because of the
history file (doctrine: the report must never kill the run — a history write
failure is a named ``HISTORY-SKIP`` notice, nothing more).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

__all__ = [
    "Estimate", "RunSample", "RunHistory",
    "estimate_run", "model_wall_s", "need_ram_bytes", "disk_bytes",
    "check_disk_space",
    "load_history", "save_history", "history_path", "peak_ram_mb",
]

# --- seed constants (sources above; history rescales them) -----------------
SEED_FIXED_S = 6.6
SEED_FRAME_S = 1.25
SEED_MPX_S = 1.218
FULLFRAME_BYTES_PER_PX = 28 * 4
MASTER_BYTES_PER_PX = 12
CHAIN_INFLIGHT = 5        # card 154: measured chain-wide buffer multiplier

# --- history rules (card 95 §6.1) -----------------------------------------
SEED_CONFIDENCE = 0.10          # "seed 10 % (timing from another machine)"
CONFIDENCE_PER_RUN = 0.10       # "+10 % per completed run"
FULL_CONFIDENCE_MIN_RUNS = 10   # "100 % sau 10 run" -- held at 0.90 before
MIN_COUNTED_WALL_S = 5.0        # "run cancel/fail/<5 s không tính"
HISTORY_LIMIT = 200             # "giữ 200 run cuối trong 1 file nhỏ cục bộ"
WITHIN_TOLERANCE = 0.10         # "5 run cuối lệch ≤10 %" for the 100 % level
SCALE_CLAMP = (0.25, 4.0)       # a machine 4x off the seed is a new seed, not scale
FREE_RAM_SHARE = 0.75           # "quy tắc ¾ free memory → streamed"
DISK_PAD_BYTES = 4 << 20        # plan.json + previews overhead, rounded up


def model_wall_s(n_frames: int, out_px: int) -> float:
    """Seed wall model (no history): see the module docstring for sources."""
    if n_frames <= 0:
        return 0.0
    return (SEED_FIXED_S + n_frames * SEED_FRAME_S
            + (out_px / 1e6) * SEED_MPX_S)


def need_ram_bytes(frame_px: int, out_px: int) -> int:
    """What the run will want in RAM: one full-frame service call + the master.

    The engine streams frames (Chronos Đ1), so this does NOT grow with the
    frame count — it grows with the biggest allocation class (a full-frame
    call, card 132) times how many of them the chain holds at once (card
    154), plus the float32 master that stays resident.

    This number drives the ``streamed`` flag (``need > 3/4 free RAM``): an
    underestimate here is operational, not cosmetic — it leaves the planner
    claiming "no streaming needed" while the run is already past the
    machine's free RAM (measured: need 1028 MB vs peak 4767 MB on free RAM
    3908 MB).
    """
    return int(frame_px * FULLFRAME_BYTES_PER_PX * CHAIN_INFLIGHT
               + out_px * MASTER_BYTES_PER_PX)


def disk_bytes(out_px: int, *, with_services: bool) -> int:
    """Bytes to write: the master alone, or master + the finish chain copy."""
    copies = 2 if with_services else 1
    return int(out_px * MASTER_BYTES_PER_PX * copies) + DISK_PAD_BYTES


def _existing_anchor(path: Path) -> Path:
    cur = path.resolve()
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def check_disk_space(
    out_path: Path,
    n_frames: int,
    out_px: int,
    *,
    with_services: bool,
    temp_dir: Path | None = None,
    margin_bytes: int = 128 << 20,
) -> dict[str, Any]:
    """AP-30 pre-flight disk check on output and TEMP volumes.

    Raises :class:`astrostack.exceptions.StackError` before any heavy I/O when
    free space is below the estimated master + cache + temp requirement.
    """
    import shutil
    import tempfile

    from astrostack.errors import StackError

    cache_bytes = max(0, int(n_frames)) * 512
    out_need = disk_bytes(out_px, with_services=with_services) + cache_bytes + margin_bytes
    temp_need = (
        (disk_bytes(out_px, with_services=True) + margin_bytes)
        if with_services
        else margin_bytes
    )

    out_anchor = _existing_anchor(out_path.parent)
    temp_anchor = _existing_anchor(temp_dir or Path(tempfile.gettempdir()))
    out_free = shutil.disk_usage(out_anchor).free
    temp_free = shutil.disk_usage(temp_anchor).free

    if out_free < out_need:
        raise StackError(
            f"Insufficient disk space at {out_anchor}: need "
            f"{out_need / (1024**2):.1f} MB (master/cache + safety margin), "
            f"available {out_free / (1024**2):.1f} MB."
        )
    if temp_free < temp_need:
        raise StackError(
            f"Insufficient TEMP disk space at {temp_anchor}: need "
            f"{temp_need / (1024**2):.1f} MB, available "
            f"{temp_free / (1024**2):.1f} MB."
        )
    return {
        "out_anchor": str(out_anchor),
        "out_free_mb": round(out_free / (1024**2), 1),
        "out_need_mb": round(out_need / (1024**2), 1),
        "temp_anchor": str(temp_anchor),
        "temp_free_mb": round(temp_free / (1024**2), 1),
        "temp_need_mb": round(temp_need / (1024**2), 1),
    }


@dataclass(frozen=True)
class RunSample:
    """One completed run as history knows it (card 95 §6.1's counted sample)."""

    n_frames: int
    frame_px: int
    out_px: int
    predicted_wall_s: float
    actual_wall_s: float
    ok: bool = True
    actual_ram_mb: float | None = None
    actual_disk_mb: float | None = None

    def counts(self) -> bool:
        """Cancelled / failed / tiny runs never teach the machine anything."""
        return bool(self.ok) and self.actual_wall_s >= MIN_COUNTED_WALL_S

    def within_tolerance(self) -> bool:
        """Was the SHOWN prediction within 10 % of what the user waited for?"""
        if self.actual_wall_s <= 0:
            return False
        return (abs(self.predicted_wall_s - self.actual_wall_s)
                <= WITHIN_TOLERANCE * self.actual_wall_s)

    def as_dict(self) -> dict:
        return {
            "n_frames": self.n_frames, "frame_px": self.frame_px,
            "out_px": self.out_px,
            "predicted_wall_s": round(self.predicted_wall_s, 3),
            "actual_wall_s": round(self.actual_wall_s, 3),
            "ok": self.ok,
            "actual_ram_mb": self.actual_ram_mb,
            "actual_disk_mb": self.actual_disk_mb,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RunSample":
        return cls(
            n_frames=int(d.get("n_frames", 0)),
            frame_px=int(d.get("frame_px", 0)),
            out_px=int(d.get("out_px", 0)),
            predicted_wall_s=float(d.get("predicted_wall_s", 0.0)),
            actual_wall_s=float(d.get("actual_wall_s", 0.0)),
            ok=bool(d.get("ok", True)),
            actual_ram_mb=d.get("actual_ram_mb"),
            actual_disk_mb=d.get("actual_disk_mb"),
        )


@dataclass(frozen=True)
class RunHistory:
    """The last ``HISTORY_LIMIT`` runs of THIS machine, in memory."""

    samples: tuple[RunSample, ...] = ()

    def record(self, sample: RunSample) -> "RunHistory":
        """Append and keep the newest ``HISTORY_LIMIT`` (card 95 §6.1)."""
        kept = (self.samples + (sample,))[-HISTORY_LIMIT:]
        return replace(self, samples=kept)

    def counted(self) -> list[RunSample]:
        return [s for s in self.samples if s.counts()]

    def scale(self) -> float:
        """``median(actual/predicted)`` over counted runs — what teaches us
        how fast THIS machine is (\"mỗi run hoàn thành dạy máy này nhanh cỡ
        nào (rescale)\").  Clamped: a 4x outlier is a new seed, not a scale.
        """
        ratios = [s.actual_wall_s / s.predicted_wall_s
                  for s in self.counted()
                  if s.predicted_wall_s > 0 and s.actual_wall_s > 0]
        if not ratios:
            return 1.0
        ratios.sort()
        mid = len(ratios) // 2
        med = (ratios[mid] if len(ratios) % 2
               else 0.5 * (ratios[mid - 1] + ratios[mid]))
        return float(min(max(med, SCALE_CLAMP[0]), SCALE_CLAMP[1]))

    def confidence(self) -> float:
        """Seed 10 %, +10 % per counted run, **100 % only after 10 counted
        runs** ("100 % sau 10 run") — and the 100 % level additionally
        requires the last 5 counted runs to have been within 10 % ("với 5
        run cuối lệch ≤10 %").  Until then the ceiling is 0.90.
        """
        counted = self.counted()
        n = len(counted)
        if n < FULL_CONFIDENCE_MIN_RUNS:
            return min(SEED_CONFIDENCE + CONFIDENCE_PER_RUN * n,
                       1.0 - CONFIDENCE_PER_RUN)
        if all(s.within_tolerance() for s in counted[-5:]):
            return 1.0
        return 1.0 - CONFIDENCE_PER_RUN


@dataclass(frozen=True)
class Estimate:
    """The pre-run status block: what, how long, how sure, what it needs."""

    n_frames: int
    frame_px: int
    out_px: int
    wall_s: float
    need_ram_bytes: int
    disk_bytes_masters: int
    disk_bytes_with_services: int
    confidence: float
    scale: float
    n_counted: int
    free_ram_bytes: int | None
    streamed: bool

    def as_dict(self) -> dict:
        return {
            "n_frames": self.n_frames,
            "frame_px": self.frame_px,
            "out_px": self.out_px,
            "wall_s": round(self.wall_s, 1),
            "need_ram_mb": round(self.need_ram_bytes / 1e6, 1),
            "disk_mb_masters": round(self.disk_bytes_masters / 1e6, 1),
            "disk_mb_with_services": round(
                self.disk_bytes_with_services / 1e6, 1),
            "confidence": round(self.confidence, 2),
            "scale": round(self.scale, 3),
            "n_counted": self.n_counted,
            "free_ram_mb": (None if self.free_ram_bytes is None
                            else round(self.free_ram_bytes / 1e6, 1)),
            "streamed": self.streamed,
            "basis": ("card 140 seed (card 134 phase map)"
                      if self.scale == 1.0 and not self.n_counted
                      else f"card 140 seed x local history ({self.n_counted} runs)"),
        }

    def status_line(self) -> str:
        """The one line shown before Start (card 95 §6.1)."""
        disk_mb = self.disk_bytes_with_services / 1e6
        ram_mb = self.need_ram_bytes / 1e6
        tail = " [STREAMED: needs > 3/4 of free RAM]" if self.streamed else ""
        return (f"Estimate: {self.n_frames} frames -> ~{self.wall_s:.0f} s "
                f"({self.confidence * 100:.0f} % confident), "
                f"~{ram_mb:.0f} MB RAM, ~{disk_mb:.0f} MB disk{tail}")


def estimate_run(n_frames: int, frame_px: int, out_px: int,
                 *, history: RunHistory | None = None,
                 with_services: bool = True) -> Estimate:
    """The pre-run estimate from the session's size plus what this machine
    has taught us (``history``; empty = the seed and 10 % confidence)."""
    hist = history if history is not None else RunHistory()
    scale = hist.scale()
    wall = model_wall_s(n_frames, out_px) * scale
    need = need_ram_bytes(frame_px, out_px)
    free = _free_ram_bytes()
    return Estimate(
        n_frames=int(n_frames), frame_px=int(frame_px), out_px=int(out_px),
        wall_s=float(wall),
        need_ram_bytes=int(need),
        disk_bytes_masters=int(disk_bytes(out_px, with_services=False)),
        disk_bytes_with_services=int(disk_bytes(out_px,
                                                with_services=with_services)),
        confidence=float(hist.confidence()),
        scale=float(scale),
        n_counted=len(hist.counted()),
        free_ram_bytes=free,
        streamed=bool(free is not None and need > FREE_RAM_SHARE * free),
    )


# --- local history file (one small file, never sent anywhere) --------------

def history_path() -> Path:
    """``ASTROSTACK_RUN_HISTORY`` override, else ``~/.astrostack/run_history.json``."""
    env = os.environ.get("ASTROSTACK_RUN_HISTORY")
    if env:
        return Path(env)
    return Path.home() / ".astrostack" / "run_history.json"


def load_history(path: Path | None = None) -> RunHistory:
    """Read the local history; a missing/corrupt file is an empty history
    (the estimate degrades to the seed — it never kills the run)."""
    p = Path(path) if path is not None else history_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        samples = tuple(RunSample.from_dict(d)
                        for d in data.get("samples", []))
        return RunHistory(samples=samples[-HISTORY_LIMIT:])
    except Exception:
        return RunHistory()


def save_history(history: RunHistory, path: Path | None = None) -> str:
    """Atomic write (truncate-on-open has burned this repo twice — S32).

    Returns ``"ok"`` or a named failure token (``HISTORY-SKIP(<reason>)``);
    it NEVER raises: the report must not kill the run.
    """
    p = Path(path) if path is not None else history_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"version": 1,
             "samples": [s.as_dict() for s in history.samples[-HISTORY_LIMIT:]]},
            indent=1)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, p)
        return "ok"
    except Exception as exc:  # loud token, never a crash (card 140)
        try:  # the atomic write must not leave its .tmp behind either
            tmp = p.with_suffix(p.suffix + ".tmp")
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        return f"HISTORY-SKIP({type(exc).__name__})"


# --- measured actuals (best effort; None is honest) ------------------------

def peak_ram_mb() -> float | None:
    """Peak working set of this process in MB, or None where unmeasurable."""
    try:
        import ctypes
        import ctypes.wintypes as wt

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        # GetProcessMemoryInfo lives in psapi.dll (kernel32 does not
        # export it to ctypes on this Windows).
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        # GetCurrentProcess() is the pseudo-handle (HANDLE)-1; without an
        # explicit 64-bit restype ctypes truncates it and the call fails
        # with ERROR_INVALID_HANDLE (measured: ok=0 err=6).
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        # (without argtypes ctypes truncates the 64-bit pseudo-handle and the
        # call dies with OverflowError — measured, then fixed here)
        handle = k32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb)
        if not ok:
            return None
        return float(counters.PeakWorkingSetSize) / 1e6
    except Exception:
        try:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return float(usage) / 1024.0  # KiB on Linux
        except Exception:
            return None


def _free_ram_bytes() -> int | None:
    """Host free RAM via the SAME reader the machine-sized gates use
    (``astrostack.device._free_ram_mb`` — doctrine #7: one implementation)."""
    try:
        from astrostack.device import _free_ram_mb

        mb = _free_ram_mb()
        return None if not mb else int(float(mb) * 1e6)
    except Exception:
        return None