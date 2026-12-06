"""Pure Python session document for the AstroStack GUI (AP-14 Step 1).

No PySide6 / Qt imports are allowed in this module so the Easy <-> Expert
state, user-pinning contract, and Rules provenance projection can be unit
tested headlessly without a display server.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

VALID_VIEW_MODES = ("easy", "expert")

#: Clean panel defaults aligned with AP-23 (warm_fraction=0.0) and AP-6
#: (registration="auto").
DEFAULT_PANEL_CHOICES: dict[str, Any] = {
    "mode": "balanced",
    "stacking": "sigma_clip",
    "registration": "auto",
    "cfa_pattern": None,
    "export": "jpg",
    "drizzle": False,
    "quality_threshold": 0.0,
    "warm_fraction": 0.0,
    "cfa_split": False,
    "catalog_assisted_registration": False,
    "auto_finish": True,
    "finish_denoiser": "alcyone",
    "palette": "auto",
    "use_gpu": True,
    "nafnet_starless": False,
    "export_starless": False,
    "spatial_deconv": False,
}


@dataclass
class SessionDocument:
    """Single source of truth shared between Easy and Expert GUI views."""

    input_dir: Path | None = None
    output_path: Path | None = None
    view_mode: str = "easy"
    choices: dict[str, Any] = field(
        default_factory=lambda: dict(DEFAULT_PANEL_CHOICES)
    )
    pinned: set[str] = field(default_factory=set)
    last_run_result: Any = None
    pre_run_estimate: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.view_mode not in VALID_VIEW_MODES:
            raise ValueError(
                f"view_mode must be one of {VALID_VIEW_MODES}, got {self.view_mode!r}"
            )
        merged = dict(DEFAULT_PANEL_CHOICES)
        merged.update(self.choices)
        self.choices = merged
        self.pinned = set(self.pinned)

    def set_view_mode(self, mode: str) -> None:
        """Switch between 'easy' and 'expert' without losing choices or pins."""
        if mode not in VALID_VIEW_MODES:
            raise ValueError(
                f"view_mode must be one of {VALID_VIEW_MODES}, got {mode!r}"
            )
        self.view_mode = mode

    def set_choice(self, key: str, value: Any, *, pin: bool = True) -> None:
        """Update a panel choice and record or clear its user pin."""
        if key not in DEFAULT_PANEL_CHOICES:
            raise KeyError(f"Unknown panel choice key: {key!r}")
        self.choices[key] = value
        if pin:
            self.pinned.add(key)
        else:
            self.pinned.discard(key)

    def sync_choices(
        self,
        values: Mapping[str, Any],
        *,
        baseline: Mapping[str, Any] | None = None,
    ) -> None:
        """Sync all choices from a panel snapshot, pinning keys that differ from baseline."""
        ref = baseline if baseline is not None else DEFAULT_PANEL_CHOICES
        for key, value in values.items():
            if key not in DEFAULT_PANEL_CHOICES:
                continue
            self.choices[key] = value
            if value != ref.get(key):
                self.pinned.add(key)

    def unpin(self, key: str, *, reset_default: bool = False) -> None:
        """Remove a user pin; optionally restore the clean default value."""
        self.pinned.discard(key)
        if reset_default and key in DEFAULT_PANEL_CHOICES:
            self.choices[key] = DEFAULT_PANEL_CHOICES[key]

    def reset_choices(self) -> None:
        """Restore all choices to clean defaults and clear all user pins."""
        self.choices = dict(DEFAULT_PANEL_CHOICES)
        self.pinned.clear()

    def record_run(self, result: Any) -> None:
        """Store the latest RunResult for Rules / Provenance inspection."""
        self.last_run_result = result

    def build_rules_flow(self) -> list[dict[str, str]]:
        """Project ``last_run_result`` into an ordered Rules flowchart list.

        Every node has ``stage``, ``status`` (``applied``, ``not_applied``,
        ``skipped``, ``not_reached``, ``failed``), and ``detail``.
        """
        res = self.last_run_result
        if res is None:
            return [
                {"stage": name, "status": "not_reached", "detail": "Not reached (no run yet)"}
                for name in (
                    "Analyze & Regime",
                    "Plan & Pins",
                    "Quality Gate",
                    "Engine",
                    "Post-process / Services",
                    "Retry",
                    "Self-check",
                )
            ]

        plan = getattr(res, "plan", None)
        plan_audit = getattr(res, "plan_audit", None)
        not_app_list: list[str] = []
        if isinstance(plan_audit, dict):
            not_app_list = [
                k for k, v in plan_audit.items()
                if isinstance(v, dict) and not v.get("applied", True)
            ]
        elif plan is not None and hasattr(plan, "not_applied"):
            not_app_list = list(plan.not_applied())
        elif hasattr(plan_audit, "not_applied"):
            not_app_list = list(plan_audit.not_applied())

        regime = getattr(res, "regime", None)
        regime_label = (
            getattr(regime, "primary", None)
            or (regime.get("primary") if isinstance(regime, dict) else None)
            or "unknown"
        )
        nodes: list[dict[str, str]] = [
            {
                "stage": "Analyze & Regime",
                "status": "applied",
                "detail": f"n_frames={getattr(res, 'n_frames', '?')}, regime={regime_label}",
            }
        ]

        if isinstance(plan_audit, dict) or (plan is not None and hasattr(plan, "not_applied")) or hasattr(plan_audit, "not_applied"):
            pins_str = ", ".join(sorted(self.pinned)) if self.pinned else "none"
            nodes.append(
                {
                    "stage": "Plan & Pins",
                    "status": "applied",
                    "detail": (
                        f"user pins=[{pins_str}]; "
                        + (f"NOT_APPLIED={not_app_list}" if not_app_list else "all planned fields applied")
                    ),
                }
            )
        else:
            nodes.append(
                {
                    "stage": "Plan & Pins",
                    "status": "not_reached",
                    "detail": "Not reached",
                }
            )

        qgate = getattr(res, "quality_gate", None)
        if isinstance(qgate, dict):
            dropped = len(qgate.get("dropped") or ())
            nodes.append(
                {
                    "stage": "Quality Gate",
                    "status": "applied",
                    "detail": f"threshold={qgate.get('threshold', 0)}, dropped={dropped}",
                }
            )
        else:
            nodes.append(
                {
                    "stage": "Quality Gate",
                    "status": "not_reached",
                    "detail": "Not reached",
                }
            )

        route = getattr(res, "route", "stack_fits")
        fused_note = (
            " (engine=fused NOT_APPLIED on pilot)"
            if "engine" in not_app_list
            else ""
        )
        nodes.append(
            {
                "stage": "Engine",
                "status": "applied",
                "detail": f"route={route}, seconds={getattr(res, 'seconds', 0.0):.2f}s{fused_note}",
            }
        )

        services = getattr(res, "services", None)
        if services is not None:
            nodes.append(
                {
                    "stage": "Post-process / Services",
                    "status": "applied",
                    "detail": str(getattr(services, "summary", lambda: "services ran")() if callable(getattr(services, "summary", None)) else "services ran"),
                }
            )
        else:
            nodes.append(
                {
                    "stage": "Post-process / Services",
                    "status": "not_reached",
                    "detail": "Not reached (services disabled or skipped)",
                }
            )

        outcome = getattr(res, "outcome", None)
        retry_hist = (
            outcome.get("retry_history") if isinstance(outcome, dict) else getattr(outcome, "retry_history", None)
        )
        if retry_hist:
            nodes.append(
                {
                    "stage": "Retry",
                    "status": "applied",
                    "detail": f"attempts={len(retry_hist)}",
                }
            )
        else:
            nodes.append(
                {
                    "stage": "Retry",
                    "status": "not_reached",
                    "detail": "Not reached (no retry needed)",
                }
            )

        sc = getattr(res, "self_check", None)
        if isinstance(sc, dict):
            ok = bool(sc.get("ok", True))
            reasons = sc.get("reasons") or []
            nodes.append(
                {
                    "stage": "Self-check",
                    "status": "applied" if ok else "failed",
                    "detail": "ok=True" if ok else f"REFUSED: {reasons}",
                }
            )
        else:
            nodes.append(
                {
                    "stage": "Self-check",
                    "status": "not_reached",
                    "detail": "Not reached",
                }
            )
        return nodes

    def build_decision_rows(self) -> list[dict[str, Any]]:
        """Project ``last_run_result`` Plan decisions with provenance & applied status."""
        res = self.last_run_result
        if res is None:
            return []
        plan_audit = getattr(res, "plan_audit", None)
        if isinstance(plan_audit, dict):
            rows: list[dict[str, Any]] = []
            for label, entry in plan_audit.items():
                if not isinstance(entry, dict):
                    continue
                decided_by = entry.get("decided_by") or entry.get("source") or (
                    "user pin" if label in self.pinned else "rule"
                )
                rows.append(
                    {
                        "field": str(label),
                        "value": entry.get("value"),
                        "decided_by": str(decided_by),
                        "applied": bool(entry.get("applied", True)),
                        "reason": str(entry.get("reason", "")),
                        "evidence": str(entry.get("evidence", "")),
                    }
                )
            return rows

        plan = plan_audit or getattr(res, "plan", None)
        if plan is None:
            return []

        not_app: set[str] = set()
        if hasattr(plan, "not_applied"):
            not_app = set(plan.not_applied())

        try:
            from astrostack.pilot.plan import DECISION_FIELDS

            field_items = list(DECISION_FIELDS.items())
        except Exception:
            field_items = []

        rows = []
        for label, attr in field_items:
            choice = getattr(plan, attr, None)
            if choice is None:
                continue
            decided_by = getattr(choice, "source", None) or (
                "user pin" if label in self.pinned else "rule"
            )
            rows.append(
                {
                    "field": label,
                    "value": getattr(choice, "value", choice),
                    "decided_by": str(decided_by),
                    "applied": label not in not_app,
                    "reason": str(getattr(choice, "reason", "")),
                    "evidence": str(getattr(choice, "evidence", "")),
                }
            )
        return rows

    def build_estimate_summary(self) -> str:
        """Project AP-31(a) pre-run estimate and post-run actuals for Rules/Summary display."""
        res = self.last_run_result
        est = getattr(res, "estimate", None) if res is not None else self.pre_run_estimate
        act = getattr(res, "actuals", None) if res is not None else None
        if not isinstance(est, dict) or "wall_s" not in est:
            return "Estimate: chưa có ước lượng (hãy mở thư mục FITS để tính trước khi chạy)."
        conf = int(round(float(est.get("confidence", 0.1)) * 100))
        tag = " [STREAMED]" if est.get("streamed") else ""
        base = (
            f"Estimate: {est.get('n_frames', 0)} frames · "
            f"~{float(est.get('wall_s', 0.0)):.1f} s ({conf}% confident) · "
            f"RAM {float(est.get('need_ram_mb', 0.0)):.0f} MB / "
            f"{float(est.get('free_ram_mb', 0.0)):.0f} MB free · "
            f"Disk ~{float(est.get('disk_mb_with_services', 0.0)):.0f} MB{tag}"
        )
        if isinstance(act, dict) and "run_total_s" in act:
            peak = act.get("peak_ram_mb")
            peak_s = f", Peak RAM {float(peak):.0f} MB" if isinstance(peak, (int, float)) else ""
            base += f" | Actual: total {float(act['run_total_s']):.1f} s (engine {float(act.get('wall_s', 0.0)):.1f} s){peak_s}"
        return base

    def build_left_out_rows(self) -> list[dict[str, str]]:
        """Project AP-31(b) per-frame ``left_out_by`` provenance rows."""
        res = self.last_run_result
        if res is None:
            return []
        rows = getattr(res, "left_out_by", None)
        if isinstance(rows, list) and rows:
            return [
                {
                    "frame": str(r.get("frame", "")),
                    "by": str(r.get("by", "")),
                    "reason": str(r.get("reason", "")),
                }
                for r in rows
                if isinstance(r, dict)
            ]
        qgate = getattr(res, "quality_gate", None)
        if isinstance(qgate, dict):
            out: list[dict[str, str]] = []
            for d in qgate.get("dropped") or ():
                if isinstance(d, dict):
                    dropper = str(d.get("dropper", "rule:quality_threshold"))
                    out.append({
                        "frame": str(d.get("name", "")),
                        "by": "user" if dropper == "user pin" else "gate",
                        "reason": dropper,
                    })
            return out
        return []
