"""AstroStack perf subsystem skeleton (card 40, P0).

Five modules, each <= 400 LOC, layering on ``device`` + ``gpu`` — never
duplicating backend classes.  Auto-routing is OFF by default: no caller
consults ``registry.select_impl`` unless ``ASTROSTACK_PERF_AUTO=1``, and v1
plans are logged, never enforced.  All decisions are logged to
``<perf_dir>/decisions.jsonl``.
"""

from astrostack.perf.capability import Fingerprint, collect_fingerprint, disk_kind, fingerprint_key
from astrostack.perf.microbench import OP_CLASSES, SIZES, bench_op, run_all
from astrostack.perf.planner import Plan, plan
from astrostack.perf.policy import PolicyError, auto_enabled, log_decision, perf_dir, resolve_tier
from astrostack.perf.registry import Decision, select_impl

__all__ = [
    "Fingerprint",
    "collect_fingerprint",
    "fingerprint_key",
    "disk_kind",
    "OP_CLASSES",
    "SIZES",
    "bench_op",
    "run_all",
    "Plan",
    "plan",
    "PolicyError",
    "auto_enabled",
    "log_decision",
    "perf_dir",
    "resolve_tier",
    "Decision",
    "select_impl",
]
