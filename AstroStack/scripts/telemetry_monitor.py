"""Stack data-flow monitor: turn telemetry JSONL into a human-readable
flight-recorder report (like an anti-hack/intrusion dashboard: every stage,
every fallback, every number in one table).

Usage:
    py -3.13 scripts/telemetry_monitor.py <telemetry.jsonl> [--md out.md]
    py -3.13 scripts/telemetry_monitor.py <telemetry.jsonl> --follow

Events understood (telemetry schema):
    phases      pre-dispatch wall times per phase
    dispatch    device / tile_mb / workers / vram_free_mb
    oom_fallback, gpu_fallback   resilience events
    gpu_pool    per-tile pool usage
    weights_auto, normalize_stats  pre-pass outcomes
    done        elapsed_s for the tile loop + write

--follow (live watchdog): replays the file once, then polls every 2 s and
prints a one-line coloured status per new event, raising 🚨 ALERT lines for:
    - dispatch with vram_free_mb < 500        (pool-cap regression)
    - oom_fallback repeated > 2 in one run    (suspicious repeat)
    - gpu_fallback (any)                      (CUDA -> CPU degradation)
    - phases with phase_registration_s > 300  (slow path fell back to CPU)
    - done with elapsed_s > 300 on a < 200-frame run (suspiciously slow)
    - stall: dispatch seen, no done, no new events for > 10 min
and a final summary when the watch ends (Ctrl+C).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
DIM = "\033[2m"
RESET = "\033[0m"

# --- live watchdog thresholds -------------------------------------------
DISPATCH_VRAM_MIN_MB = 500.0   # dispatch below this -> pool-cap regression
OOM_SUSPICIOUS_COUNT = 2       # more oom_fallbacks than this in a run -> alert
REGISTRATION_SLOW_S = 300.0    # phase_registration_s above this -> CPU slow path
DONE_SLOW_S = 300.0            # done elapsed_s above this on a small run
DONE_FRAMES_MAX = 200          # ... with fewer frames than this
STALL_AFTER_S = 600.0          # dispatch seen + no events this long -> stall
DEFAULT_POLL_INTERVAL_S = 2.0

_PHASE_KEYS = (
    "phase_inspect_s",
    "phase_filter_s",
    "phase_weights_s",
    "phase_normalize_s",
    "phase_registration_s",
    "phase_setup_s",
)


def _fmt_s(v):
    if v is None:
        return "-"
    if isinstance(v, (int, float)):
        return f"{v:.2f}s"
    return str(v)


# ====================================================================
# Live watchdog (--follow): incremental JSONL tailing + alert engine
# ====================================================================

def _short_ts(ts) -> str:
    """ISO UTC timestamp -> 'HH:MM:SS' for compact live lines."""
    if isinstance(ts, str) and len(ts) >= 19 and ts[4] == "-" and "T" in ts:
        return ts[11:19]
    return "--:--:--"


def _phase_total(ev: dict) -> float:
    total = 0.0
    for k in _PHASE_KEYS:
        v = ev.get(k)
        if isinstance(v, (int, float)):
            total += float(v)
    return total


def read_new_events(path, offset: int):
    """Read only the lines appended to ``path`` since byte ``offset``.

    Returns ``(events, new_offset)``. Only complete (newline-terminated)
    lines are consumed, so a producer caught mid-write is picked up on the
    next poll. If the file was truncated or rotated (size < offset) the
    read restarts from byte 0; a missing file yields no events.
    """
    try:
        with open(path, "rb") as fh:
            fh.seek(0, io.SEEK_END)
            size = fh.tell()
            if size < offset:
                offset = 0
            fh.seek(offset)
            data = fh.read()
    except FileNotFoundError:
        return [], offset
    except OSError:
        return [], offset
    if not data:
        return [], offset
    cut = data.rfind(b"\n") + 1  # drop any trailing partial line
    if cut <= 0:
        return [], offset
    events = []
    for raw in data[:cut].splitlines():
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events, offset + cut


class FollowWatchdog:
    """Alert engine for a live stack run.

    Feed telemetry dicts to :meth:`handle_event`; call :meth:`check_stall`
    once per poll. Alerts and stall warnings are printed immediately (with
    emoji prefixes) and kept for the end-of-watch summary.
    """

    def __init__(self, out=None, stall_after_s: float = STALL_AFTER_S,
                 clock=time.monotonic):
        self.out = sys.stdout if out is None else out
        self.stall_after_s = float(stall_after_s)
        self.clock = clock
        self.alerts: list[str] = []
        self.warnings: list[str] = []
        self.events_seen = 0
        self.oom_count = 0
        self.run_open = False
        self.run_frames = None
        self.dispatch_mono = None
        self.last_event_mono = None
        self.stall_warned = False

    # -- output helpers -------------------------------------------------
    def _alert(self, kind: str, msg: str) -> None:
        self.alerts.append(msg)
        print(f"{RED}\U0001F6A8 ALERT [{kind}]: {msg}{RESET}",
              file=self.out, flush=True)

    def _status(self, line: str) -> None:
        print(line, file=self.out, flush=True)

    # -- event handling ---------------------------------------------------
    def handle_event(self, ev) -> None:
        if not isinstance(ev, dict):
            return
        self.events_seen += 1
        now = self.clock()
        self.last_event_mono = now
        self.stall_warned = False  # fresh activity re-arms stall detection
        kind = ev.get("event", "?")
        ts = _short_ts(ev.get("ts"))

        if kind == "dispatch":
            if self.run_open:
                self._status(
                    f"{DIM}[{ts}] note: new dispatch while the previous run "
                    f"never emitted done{RESET}")
            self.oom_count = 0
            self.run_frames = None
            self.run_open = True
            self.dispatch_mono = now
            device = str(ev.get("device", "?"))
            dev_s = f"{GREEN}{device}{RESET}" if device == "cuda" \
                else f"{YELLOW}{device}{RESET}"
            self._status(
                f"[{ts}] dispatch device={dev_s} tile={ev.get('tile_mb')}MB "
                f"workers={ev.get('workers')} "
                f"vram_free={ev.get('vram_free_mb')}MB")
            vram = ev.get("vram_free_mb")
            if isinstance(vram, (int, float)) and vram < DISPATCH_VRAM_MIN_MB:
                self._alert(
                    "vram",
                    f"dispatch vram_free_mb={vram:g} < "
                    f"{DISPATCH_VRAM_MIN_MB:g} (pool-cap regression)")
        elif kind == "phases":
            n = ev.get("n_frames")
            if isinstance(n, int):
                self.run_frames = n
            reg = ev.get("phase_registration_s")
            reg_s = _fmt_s(reg if isinstance(reg, (int, float)) else None)
            self._status(
                f"[{ts}] phases n={ev.get('n_frames')} "
                f"method={ev.get('method')} registration={reg_s} "
                f"total_pre_dispatch={_phase_total(ev):.2f}s")
            if isinstance(reg, (int, float)) and reg > REGISTRATION_SLOW_S:
                self._alert(
                    "registration",
                    f"phase_registration_s={reg:g} > {REGISTRATION_SLOW_S:g} "
                    "- slow registration path fell back to CPU")
        elif kind == "oom_fallback":
            self.oom_count += 1
            self._status(
                f"{YELLOW}[{ts}] oom_fallback attempt={ev.get('attempt')} "
                f"tile_mb={ev.get('tile_mb')} (run total "
                f"{self.oom_count}){RESET}")
            if self.oom_count > OOM_SUSPICIOUS_COUNT:
                self._alert(
                    "oom",
                    f"oom_fallback seen {self.oom_count}x in one run "
                    f"(attempt={ev.get('attempt')} "
                    f"tile_mb={ev.get('tile_mb')}) - suspicious repeat")
        elif kind == "gpu_fallback":
            self._status(
                f"{RED}[{ts}] gpu_fallback attempt={ev.get('attempt')} "
                f"tile_mb={ev.get('tile_mb')} dev={ev.get('device', '')}{RESET}")
            self._alert(
                "gpu",
                f"gpu_fallback to CPU (attempt={ev.get('attempt')} "
                f"tile_mb={ev.get('tile_mb')}) - CUDA backend degraded")
        elif kind == "method_fallback":
            self._status(
                f"{YELLOW}[{ts}] method_fallback "
                f"requested={ev.get('requested')} used={ev.get('used')}{RESET}")
        elif kind == "done":
            el = ev.get("elapsed_s")
            el_f = float(el) if isinstance(el, (int, float)) else None
            if el_f is not None:
                self._status(
                    f"{GREEN}[{ts}] done tile-work+write {el_f:.1f}s{RESET}")
            else:
                self._status(f"[{ts}] done (no elapsed_s)")
            if (el_f is not None and el_f > DONE_SLOW_S
                    and isinstance(self.run_frames, int)
                    and self.run_frames < DONE_FRAMES_MAX):
                self._alert(
                    "done",
                    f"done elapsed_s={el_f:g} > {DONE_SLOW_S:g} for a "
                    f"{self.run_frames}-frame run (<{DONE_FRAMES_MAX} "
                    "frames) - suspiciously slow")
            self.run_open = False
        elif kind == "gpu_pool":
            self._status(
                f"{DIM}[{ts}] gpu_pool tile={ev.get('tile')} "
                f"used_mb={ev.get('used_mb')}{RESET}")
        elif kind == "weights_auto":
            self._status(
                f"{DIM}[{ts}] auto-weight {ev.get('zeroed')}/"
                f"{ev.get('n_frames')} zeroed{RESET}")
        elif kind == "normalize_stats":
            self._status(
                f"{DIM}[{ts}] normalize mode={ev.get('mode')} "
                f"n={ev.get('n_frames')}{RESET}")
        else:
            self._status(f"{DIM}[{ts}] {kind}{RESET}")

    # -- stall detection --------------------------------------------------
    def check_stall(self):
        """Warn (once per quiet period) if a dispatched run went silent."""
        if (not self.run_open or self.stall_warned
                or self.last_event_mono is None
                or self.dispatch_mono is None):
            return None
        now = self.clock()
        quiet = now - self.last_event_mono
        if quiet <= self.stall_after_s:
            return None
        self.stall_warned = True
        open_s = now - self.dispatch_mono
        msg = (f"no new events for {quiet / 60.0:.1f} min while a dispatched "
               f"run has no done yet (open {open_s / 60.0:.1f} min) - stack "
               f"may be hung")
        self.warnings.append(msg)
        print(f"{YELLOW}\u23F0 STALL: {msg}{RESET}", file=self.out, flush=True)
        return msg

    # -- end-of-watch summary ----------------------------------------------
    def summary_lines(self) -> list[str]:
        lines = [
            f"{CYAN}=== WATCHDOG SUMMARY ==={RESET}",
            f"events: {self.events_seen} | alerts: {len(self.alerts)} | "
            f"stall warnings: {len(self.warnings)}",
        ]
        if not self.alerts and not self.warnings:
            lines.append(f"{GREEN}no alerts - run(s) clean{RESET}")
        for msg in self.warnings:
            lines.append(f" {YELLOW}\u23F0 {msg}{RESET}")
        for msg in self.alerts:
            lines.append(f" {RED}\U0001F6A8 {msg}{RESET}")
        return lines


def follow_watchdog(path, *, interval: float = DEFAULT_POLL_INTERVAL_S,
                    stall_after_s: float = STALL_AFTER_S, out=None,
                    stop=None, sleep=time.sleep) -> int:
    """Follow a telemetry JSONL file live, printing statuses and alerts.

    Replays existing content once (offset 0), then only reads appended
    lines every ``interval`` seconds until ``stop()`` returns True or
    Ctrl+C. ``stop``/``sleep``/``out`` are injectable for testing.
    """
    out = sys.stdout if out is None else out
    wd = FollowWatchdog(out=out, stall_after_s=stall_after_s)
    print(f"{CYAN}=== ASTROSTACK LIVE WATCHDOG ==={RESET} {path} "
          f"(poll {interval:g}s, Ctrl+C to stop)", file=out, flush=True)
    print(
        f"{DIM}alerts: vram_free<{DISPATCH_VRAM_MIN_MB:g}MB @dispatch | "
        f"oom_fallback x{OOM_SUSPICIOUS_COUNT + 1}+ in one run | "
        f"gpu_fallback | phase_registration>{REGISTRATION_SLOW_S:g}s | "
        f"done>{DONE_SLOW_S:g}s with <{DONE_FRAMES_MAX} frames | "
        f"stall>{stall_after_s / 60.0:g}min quiet{RESET}",
        file=out, flush=True)
    offset = 0
    missing_announced = False
    try:
        while True:
            if stop is not None and stop():
                break
            events, offset = read_new_events(path, offset)
            if events:
                missing_announced = False
                for ev in events:
                    wd.handle_event(ev)
            elif not Path(path).exists() and not missing_announced:
                print(f"{DIM}waiting for telemetry file {path} ...{RESET}",
                      file=out, flush=True)
                missing_announced = True
            wd.check_stall()
            sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        for line in wd.summary_lines():
            print(line, file=out, flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--md", default=None, help="also write a markdown report")
    ap.add_argument("--follow", action="store_true",
                    help="live watchdog: poll the file and alert on "
                         "fallbacks/stalls instead of the one-shot report")
    ap.add_argument("--interval", type=float, default=DEFAULT_POLL_INTERVAL_S,
                    help="follow poll interval in seconds (default: 2)")
    ap.add_argument("--stall-minutes", type=float, default=STALL_AFTER_S / 60.0,
                    help="quiet period after a dispatch that raises a stall "
                         "warning (default: 10 minutes)")
    args = ap.parse_args()

    if args.follow:
        # Alerts use emoji; never crash a redirected stream on cp1252.
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        return follow_watchdog(args.jsonl, interval=args.interval,
                               stall_after_s=args.stall_minutes * 60.0)

    events = []
    with open(args.jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    lines = []
    md = []
    lines.append(f"{CYAN}=== ASTROSTACK FLIGHT RECORDER ==={RESET} {args.jsonl}")
    md.append("# AstroStack flight recorder\n")
    md.append(f"Source: `{args.jsonl}`\n")

    # --- runs: split by dispatch boundaries ---
    runs = []
    current = None
    for ev in events:
        if ev.get("event") == "dispatch":
            if current:
                runs.append(current)
            current = {"dispatch": ev, "phases": None, "fallbacks": [],
                       "prepass": [], "pool": [], "done": None, "other": []}
        elif current is not None:
            k = ev.get("event")
            if k == "phases":
                current["phases"] = ev
            elif k in ("oom_fallback", "gpu_fallback"):
                current["fallbacks"].append(ev)
            elif k in ("weights_auto", "normalize_stats"):
                current["prepass"].append(ev)
            elif k == "gpu_pool":
                current["pool"].append(ev)
            elif k == "done":
                current["done"] = ev
                runs.append(current)
                current = None
            else:
                current["other"].append(ev)
    if current:
        runs.append(current)

    md.append(f"Runs detected: **{len(runs)}**\n")
    for i, run in enumerate(runs, 1):
        d = run["dispatch"]
        ts = d.get("ts", "?")
        lines.append(f"\n{CYAN}--- RUN {i} @ {ts} ---{RESET}")
        md.append(f"\n## Run {i} — {ts}\n")
        md.append("| item | value |\n|---|---|")
        dev = d.get("device", "?")
        dev_s = f"{GREEN}{dev}{RESET}" if dev == "cuda" else f"{YELLOW}{dev}{RESET}"
        lines.append(f"device={dev_s}  tile={d.get('tile_mb')}MB  workers={d.get('workers')}  vram_free={d.get('vram_free_mb')}MB")
        md.append(f"| device | {dev} |")
        md.append(f"| tile_mb / workers | {d.get('tile_mb')} / {d.get('workers')} |")
        md.append(f"| vram_free_mb | {d.get('vram_free_mb')} |")

        p = run["phases"]
        if p:
            phases = ["phase_inspect_s", "phase_filter_s", "phase_weights_s",
                      "phase_normalize_s", "phase_registration_s", "phase_setup_s"]
            total = sum(float(p.get(k) or 0) for k in phases)
            lines.append(f"{DIM}pre-dispatch total {total:.1f}s{RESET}")
            md.append(f"| pre-dispatch total | {total:.1f}s |")
            for k in phases:
                v = float(p.get(k) or 0)
                if v > 0:
                    bar = "#" * max(1, int(v / max(total, 0.01) * 30))
                    lines.append(f"  {k[6:-2]:13s} {v:7.2f}s {DIM}{bar}{RESET}")
                    md.append(f"| {k} | {v:.2f}s |")
            md.append(f"| n_frames / n_jobs | {p.get('n_frames')} / {p.get('n_jobs')} |")
            md.append(f"| method | {p.get('method')} |")

        for ev in run["prepass"]:
            k = ev["event"]
            if k == "weights_auto":
                lines.append(f"auto-weight: {ev.get('zeroed')}/{ev.get('n_frames')} zeroed (clip {ev.get('clip_percentile')}%)")
                md.append(f"| auto-weight zeroed | {ev.get('zeroed')}/{ev.get('n_frames')} |")
            elif k == "normalize_stats":
                lines.append(f"normalize: mode={ev.get('mode')} n={ev.get('n_frames')}")
                md.append(f"| normalize | mode={ev.get('mode')} n={ev.get('n_frames')} |")

        fb = run["fallbacks"]
        if fb:
            for ev in fb:
                k = ev["event"]
                color = YELLOW if k == "oom_fallback" else RED
                lines.append(f"{color}!! {k}: attempt={ev.get('attempt')} tile_mb={ev.get('tile_mb')} dev={ev.get('device', '')}{RESET}")
                md.append(f"| ⚠️ {k} | attempt={ev.get('attempt')} tile_mb={ev.get('tile_mb')} {ev.get('device','')} |")
        else:
            lines.append(f"{GREEN}no fallbacks ✓{RESET}")
            md.append("| fallbacks | none ✓ |")

        if run["pool"]:
            peak = max(float(e.get("used_mb") or 0) for e in run["pool"])
            lines.append(f"gpu_pool peak used: {peak:.0f} MB ({len(run['pool'])} samples)")
            md.append(f"| gpu_pool peak | {peak:.0f} MB |")

        dn = run["done"]
        if dn:
            el = float(dn.get("elapsed_s") or 0)
            lines.append(f"{GREEN}DONE: tile-work+write {el:.1f}s{RESET}")
            md.append(f"| **done elapsed_s** | **{el:.1f}s** |")
        else:
            lines.append(f"{RED}NO done event — run incomplete/aborted{RESET}")
            md.append("| **status** | ⚠️ no done event — aborted |")

    print("\n".join(lines))
    if args.md:
        Path(args.md).write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"\nmarkdown report: {args.md}")
    return 0


if __name__ == "__main__":
    main()
