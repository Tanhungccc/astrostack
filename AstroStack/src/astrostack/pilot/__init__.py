"""Pilot: the autopilot's decisions as data, and (from card 51 M2) their executor.

``plan`` turns a dataset recommendation into an auditable :class:`Plan` whose every
field carries a reason and an evidence id.  The executor that feeds it to the
gated engines (``fits_stack.stack_fits``) is card 51 step M2/M3 — until then,
nothing in production imports this package (card 51 §3, step M1 is additive).
"""

from astrostack.pilot.plan import (
    DEFERRED_KEYS,
    RECOMMENDATION_KEYS,
    EngineChoice,
    Plan,
    build_plan,
    choose_drizzle_engine,
    to_stack_kwargs,
)

__all__ = ["DEFERRED_KEYS", "RECOMMENDATION_KEYS", "EngineChoice", "Plan",
           "build_plan", "choose_drizzle_engine", "to_stack_kwargs"]
