"""Self-test for the live watchdog (--follow) in telemetry_monitor.py.

Plain script with asserts; also collectable by pytest (functions named
test_*, no fixtures used):

    py -3.13 scripts/test_telemetry_watch.py     (exits 0 on success)
    py -3.13 -m pytest scripts/test_telemetry_watch.py -q

Covers:
    - alert rules (vram cap, oom repeat, gpu_fallback, slow registration,
      slow done on a small run) via the FollowWatchdog engine
    - incremental JSONL reading: offset memory, partial lines, truncation,
      malformed lines, missing file
    - stall detection: warn once per quiet period, re-arm on activity,
      no stall after done
    - end-to-end follow: writer thread appends events with sleeps while
      follow_watchdog polls; every event seen exactly once + summary
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import telemetry_monitor as tm  # noqa: E402


def _mk(**kw) -> dict:
    """Synthetic telemetry event with a fixed timestamp."""
    ev = {"ts": "2026-11-05T10:00:00.000000+00:00"}
    ev.update(kw)
    return ev


def _dispatch(**kw) -> dict:
    base = dict(event="dispatch", device="cuda", tile_mb=64, workers=31,
                vram_free_mb=7041)
    base.update(kw)
    return _mk(**base)


def _append(path: Path, ev: dict) -> None:
    """Mimic the real producer: open-append-close one JSON line."""
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(ev) + "\n")


# ---------------------------------------------------------------------------
# Alert rules
# ---------------------------------------------------------------------------

def test_alert_rules() -> None:
    buf = io.StringIO()
    wd = tm.FollowWatchdog(out=buf)
    A = wd.alerts

    # baseline dispatch from the real acceptance file: vram 512 >= 500
    wd.handle_event(_dispatch(vram_free_mb=512))
    assert len(A) == 0
    assert wd.run_open and wd.oom_count == 0 and wd.run_frames is None
    assert "device=" in buf.getvalue() and "vram_free=512MB" in buf.getvalue()

    # rule: dispatch vram_free_mb < 500 -> pool-cap regression alert
    wd.handle_event(_dispatch(vram_free_mb=400))
    assert len(A) == 1, A
    assert "vram_free_mb=400" in A[-1] and "500" in A[-1]

    # rule: oom_fallback repeat > 2 in one run; 1st and 2nd stay quiet
    wd.handle_event(_mk(event="oom_fallback", attempt=1, tile_mb=32))
    wd.handle_event(_mk(event="oom_fallback", attempt=2, tile_mb=16))
    assert len(A) == 1
    assert wd.oom_count == 2
    wd.handle_event(_mk(event="oom_fallback", attempt=2, tile_mb=16))
    assert len(A) == 2, A
    assert "3x" in A[-1] and "oom" in A[-1]

    # rule: phases with phase_registration_s > 300 (slow CPU path)
    wd.handle_event(_mk(event="phases", n_frames=825, method="sigma-clip",
                        phase_registration_s=0.4, phase_normalize_s=24.2,
                        phase_setup_s=6.0))
    assert len(A) == 2
    wd.handle_event(_mk(event="phases", n_frames=825, method="sigma-clip",
                        phase_registration_s=350.0))
    assert len(A) == 3 and "registration" in A[-1] and "350" in A[-1]

    # rule: done elapsed_s > 300 with < 200 frames -> alert
    wd.handle_event(_dispatch())
    wd.handle_event(_mk(event="phases", n_frames=150, method="mean",
                        phase_registration_s=0.1))
    wd.handle_event(_mk(event="done", elapsed_s=350.0))
    assert len(A) == 4, A
    assert "elapsed_s=350" in A[-1] and "150" in A[-1]

    # same speed but 825 frames -> no alert
    wd.handle_event(_dispatch())
    wd.handle_event(_mk(event="phases", n_frames=825, method="mean",
                        phase_registration_s=0.1))
    wd.handle_event(_mk(event="done", elapsed_s=350.0))
    assert len(A) == 4

    # small run but fast done -> no alert
    wd.handle_event(_dispatch())
    wd.handle_event(_mk(event="phases", n_frames=150, method="mean",
                        phase_registration_s=0.1))
    wd.handle_event(_mk(event="done", elapsed_s=120.0))
    assert len(A) == 4
    assert wd.run_open is False

    # rule: any gpu_fallback -> alert
    wd.handle_event(_mk(event="gpu_fallback", attempt=1, tile_mb=64,
                        device="cpu"))
    assert len(A) == 5 and "gpu_fallback" in A[-1]

    # run boundary resets the oom counter
    wd.handle_event(_dispatch())
    assert wd.oom_count == 0 and wd.run_frames is None

    # summary lists every alert and counts events
    summary = "\n".join(wd.summary_lines())
    assert "WATCHDOG SUMMARY" in summary
    assert "alerts: 5" in summary
    assert summary.count("\U0001F6A8") >= 5
    assert wd.events_seen == 18

    # every alert was also printed live with the ALERT prefix
    live = buf.getvalue()
    assert live.count("\U0001F6A8 ALERT [") == 5


# ---------------------------------------------------------------------------
# Incremental reading (offset memory)
# ---------------------------------------------------------------------------

def test_read_new_events_incremental() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / ".astrostack-telemetry.jsonl"

        # missing file -> no events, offset stays 0
        evs, off = tm.read_new_events(p, 0)
        assert evs == [] and off == 0

        p.write_text('{"event":"a"}\n{"event":"b"}\n', encoding="utf-8")
        evs, off = tm.read_new_events(p, 0)
        assert [e["event"] for e in evs] == ["a", "b"]
        assert off == p.stat().st_size

        # nothing appended -> nothing new
        evs, off2 = tm.read_new_events(p, off)
        assert evs == [] and off2 == off

        # appended line only
        _append(p, _mk(event="c"))
        evs, off3 = tm.read_new_events(p, off)
        assert [e["event"] for e in evs] == ["c"]
        assert off3 == p.stat().st_size

        # producer caught mid-write: partial line not consumed
        with p.open("a", encoding="utf-8") as fh:
            fh.write('{"event":"d"')
        evs, off4 = tm.read_new_events(p, off3)
        assert evs == [] and off4 == off3
        with p.open("a", encoding="utf-8") as fh:
            fh.write("}\n")
        evs, off5 = tm.read_new_events(p, off3)
        assert [e["event"] for e in evs] == ["d"]

        # malformed line skipped, neighbours still parsed
        p.write_text("not json\n{\"event\":\"ok\"}\n", encoding="utf-8")
        evs, off6 = tm.read_new_events(p, 0)
        assert [e["event"] for e in evs] == ["ok"]

        # truncation/rotation: offset beyond EOF restarts from byte 0
        p.write_text('{"event":"z"}\n', encoding="utf-8")
        evs, off7 = tm.read_new_events(p, off6 + 10_000)
        assert [e["event"] for e in evs] == ["z"]
        assert off7 == p.stat().st_size


# ---------------------------------------------------------------------------
# Stall detection (fake clock)
# ---------------------------------------------------------------------------

def test_stall_unit() -> None:
    clock = {"now": 0.0}
    buf = io.StringIO()
    wd = tm.FollowWatchdog(out=buf, stall_after_s=600.0,
                           clock=lambda: clock["now"])

    # no dispatch -> never stalls
    clock["now"] = 999.0
    assert wd.check_stall() is None

    clock["now"] = 0.0
    wd.handle_event(_dispatch())  # dispatched at t=0
    clock["now"] = 5.0
    assert wd.check_stall() is None

    clock["now"] = 700.0  # quiet 700s > 600s threshold
    msg = wd.check_stall()
    assert msg is not None and "no new events" in msg and "11.7" in msg
    assert "STALL" in buf.getvalue()
    # only one warning per quiet period
    clock["now"] = 800.0
    assert wd.check_stall() is None
    assert len(wd.warnings) == 1

    # any new event re-arms stall detection
    clock["now"] = 1000.0
    wd.handle_event(_mk(event="gpu_pool", tile=1, used_mb=210.0))
    clock["now"] = 1100.0  # quiet 100s < threshold
    assert wd.check_stall() is None
    clock["now"] = 1610.0  # quiet 610s > threshold again
    msg2 = wd.check_stall()
    assert msg2 is not None and "no new events" in msg2

    # done closes the run: no stall no matter how quiet
    wd.handle_event(_mk(event="done", elapsed_s=5.0))
    clock["now"] = 5000.0
    assert wd.check_stall() is None
    assert len(wd.warnings) == 2


# ---------------------------------------------------------------------------
# End-to-end follow: writer thread + polling loop
# ---------------------------------------------------------------------------

def _run_follow(path: Path, buf: io.StringIO, stop: threading.Event,
                **kwargs) -> threading.Thread:
    t = threading.Thread(
        target=tm.follow_watchdog,
        args=(str(path),),
        kwargs=dict(out=buf, stop=stop.is_set, **kwargs),
        daemon=True,
    )
    t.start()
    return t


def test_follow_live() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / ".astrostack-telemetry.jsonl"
        buf = io.StringIO()
        stop = threading.Event()

        def writer():
            time.sleep(0.05)
            _append(p, _dispatch(workers=4))
            time.sleep(0.15)
            _append(p, _mk(event="phases", n_frames=150, method="mean",
                           phase_registration_s=0.2))
            time.sleep(0.15)
            _append(p, _mk(event="done", elapsed_s=42.0))

        th = threading.Thread(target=writer)
        th.start()
        t = _run_follow(p, buf, stop, interval=0.05, stall_after_s=600.0)
        deadline = time.monotonic() + 10
        while "done tile-work+write" not in buf.getvalue() \
                and time.monotonic() < deadline:
            time.sleep(0.02)
        stop.set()
        th.join()
        t.join(timeout=10)

        out = buf.getvalue()
        # every event seen exactly once -> offset memory works, no replays
        assert out.count("] dispatch device=") == 1, out
        assert "phases n=150" in out
        assert "done tile-work+write 42" in out
        assert "\U0001F6A8" not in out  # clean scenario raises no alerts
        assert "WATCHDOG SUMMARY" in out
        assert "events: 3" in out and "alerts: 0" in out
        assert "no alerts - run(s) clean" in out


def test_follow_stall_warning() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / ".astrostack-telemetry.jsonl"
        _append(p, _dispatch(workers=4))  # dispatch, then silence
        buf = io.StringIO()
        stop = threading.Event()
        t = _run_follow(p, buf, stop, interval=0.05, stall_after_s=0.5)
        deadline = time.monotonic() + 10
        while "STALL" not in buf.getvalue() and time.monotonic() < deadline:
            time.sleep(0.02)
        stop.set()
        t.join(timeout=10)

        out = buf.getvalue()
        assert "STALL: no new events for" in out
        assert "min" in out  # elapsed time is part of the warning
        assert "] dispatch device=" in out
        assert "stall warnings: 1" in out


# ---------------------------------------------------------------------------

def main() -> int:
    tests = [
        test_alert_rules,
        test_read_new_events_incremental,
        test_stall_unit,
        test_follow_live,
        test_follow_stall_warning,
    ]
    for fn in tests:
        fn()
        print(f"ok: {fn.__name__}")
    print(f"ALL {len(tests)} TEST GROUPS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
