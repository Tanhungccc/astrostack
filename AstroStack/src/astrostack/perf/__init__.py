"""AstroStack perf subsystem (card 40 P0 skeleton + card 33 scheduler).

Six modules, each <= 400 LOC, layering on ``device`` + ``gpu`` — never
duplicating backend classes.  Auto-routing default is cache-gated ON (plan
item 9 safe rollout): ``ASTROSTACK_PERF_AUTO=0`` disables, ``=1`` forces on,
unset routes only when a valid microbench cache exists for the fingerprint
(first run collects + logs, no behavior flip).  All decisions are logged to
``<perf_dir>/decisions.jsonl``.  Backends never flip mid-run: wrap each
stack run in :func:`registry.run_scope` and resolve via
:func:`registry.resolve` (memoized per op/size-class, hysteresis frozen).
"""

from astrostack.perf.capability import Fingerprint, collect_fingerprint, disk_kind, fingerprint_key
from astrostack.perf.cost_model import fit_best, fit_linear, predict, size_class
from astrostack.perf.microbench import OP_CLASSES, SIZES, bench_op, cache_fresh, run_all
from astrostack.perf.planner import Plan, plan
from astrostack.perf.policy import (
    PolicyError,
    auto_enabled,
    auto_mode,
    log_decision,
    perf_dir,
    reset_auto_collect,
    resolve_tier,
)
from astrostack.perf.registry import (
    Decision,
    begin_run,
    end_run,
    resolve,
    run_scope,
    select_impl,
)

__all__ = [
    "Fingerprint",
    "collect_fingerprint",
    "fingerprint_key",
    "disk_kind",
    "fit_best",
    "fit_linear",
    "predict",
    "size_class",
    "OP_CLASSES",
    "SIZES",
    "bench_op",
    "cache_fresh",
    "run_all",
    "Plan",
    "plan",
    "PolicyError",
    "auto_enabled",
    "auto_mode",
    "reset_auto_collect",
    "log_decision",
    "perf_dir",
    "resolve_tier",
    "Decision",
    "begin_run",
    "end_run",
    "resolve",
    "run_scope",
    "select_impl",
]
