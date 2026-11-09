#!/usr/bin/env python
"""Watch Alcyone training progress (card 56 ops runbook).

Reads the live status the trainer writes:
  <out-dir>/status.json     — latest snapshot (--status-every, default 50)
  <out-dir>/status.jsonl    — full history (JSON lines)
and falls back to the older ``train_state.json`` (every-2500 snapshot) for
runs launched before the status writer existed — so this works on the
currently-running B-run #2 too.

Usage:
  py -3.13 scripts/watch_training.py <out-dir>          # one-shot
  py -3.13 scripts/watch_training.py <out-dir> --watch  # refresh every 5s
  py -3.13 scripts/watch_training.py <out-dir> --html   # write status.html
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from astrostack.ai.train_guard import diagnose

RUN_NAMES = {
    "runA": "A-run 30k (σ 2.8, weights 0.5/1.0, tanh ±1 — PRE-fix)",
    "runB": "B-run #2 30k (peak semantics + residual ×3 + flat-mix)",
    "tune_wf1_mf3": "tune 5k (weights 1.0/3.0 — retired)",
}


def _read_latest(out_dir: Path) -> dict:
    status = out_dir / "status.json"
    if status.exists():
        return json.loads(status.read_text(encoding="utf-8"))
    legacy = out_dir / "train_state.json"
    if legacy.exists():
        d = json.loads(legacy.read_text(encoding="utf-8"))
        return {
            "stage": d.get("stage", "?"),
            "step": d.get("step", 0),
            "steps_total": None,
            "pct": None,
            "loss": d.get("loss"),
            "canary": d.get("last_canary"),
            "elapsed_s": None,
            "eta_s": None,
            "steps_per_sec": None,
            "lr": None,
            "updated": legacy.stat().st_mtime,
            "_legacy": True,
        }
    return {}


def _line() -> str:
    return "─" * 78


def render_report(out_dir: Path) -> str:
    st = _read_latest(out_dir)
    if not st:
        return f"Không có dữ liệu tiến trình ở {out_dir}\n" \
               f"(chờ file status.json / train_state.json đầu tiên)"
    name = RUN_NAMES.get(out_dir.name, out_dir.name)
    lines = [f"🎓 Alcyone training — {name}", _line()]
    lines.append(f"Stage      : {st.get('stage')}")
    step = st.get("step")
    total = st.get("steps_total")
    if step is not None:
        pct = st.get("pct")
        bar = ""
        if pct is not None:
            filled = int(pct / 5)
            bar = f" [{'▰' * filled}{'▱' * (20 - filled)}] {pct:.1f}%"
        suffix = f"/ {total}" if total else ""
        lines.append(f"Step       : {step}{suffix}{bar}")
    # 🔥 Telemetry guard — early-NaN abort monitoring
    loss = st.get("loss")
    gn = st.get("grad_norm")
    rate = st.get("steps_per_sec")
    if loss is not None:
        lines.append(f"Loss       : {loss:.4f}")
    if gn is not None:
        # ⚠️ Telemetry guard: finite check before training loop continuation
        if math.isfinite(gn):
            lines.append(f"Grad norm  : {gn:.4f} [FINITE ✓]")
        else:
            lines.append(f"🛑 Grad norm  : {gn:.4f} [NaN/Inf → TELEMTRY LOSS!] ⚠️")
    if rate is not None:
        lines.append(f"Tốc độ    : {rate} step/s")
    eta = st.get("eta_s")
    if eta is not None:
        lines.append(f"ETA        : {eta // 60:.0f} phút {eta % 60:.0f} giây")
    elif st.get("elapsed_s") is not None:
        e = st["elapsed_s"]
        lines.append(f"Đã chạy  : {e // 60:.0f} phút {e % 60:.0f} giây")
    canary = st.get("canary")
    if canary:
        lines.append(_line())
        lines.append("Canary recovery (diagnostics — gate thật = battery G1–G7):")
        for amp in ("8", "16", "32", "64"):
            val = canary.get(amp)
            if val is not None:
                lines.append(f"  {amp:>2} ADU → {val:6.3f}")
    # 🔥 Real-time G1–G7 gate status (battery verdict integration).
    # verdict từ status.json (nếu trainer inject) hoặc <out-dir>/battery.json.
    verdict = st.get("verdict")
    battery_path = out_dir / "battery.json"
    if not isinstance(verdict, dict) and battery_path.exists():
        try:
            verdict = json.loads(battery_path.read_text(encoding="utf-8")
                                 ).get("verdict")
        except Exception:
            verdict = None
    if isinstance(verdict, dict):
        GATES = [
            ("G1_FPR", "G1_fpr_ok"),
            ("G2_NULL", "G2_null_ok"),
            ("G3_WHITENESS", "G3_whiteness_ok"),
            ("G4_COMPLETENESS", "G4_completeness_ok"),
            ("G5_FLUXRATIO", "G5_fluxratio_ok"),
            ("G6_PSF", "G6_psf_ok"),
            ("G7_HOLDOUT", "G7_holdout_ok"),
        ]
        lines.append(_line())
        lines.append("Gate Battery (real-time G1–G7):")
        for label, key in GATES:
            status = verdict.get(key)
            if status is None:
                lines.append(f"  🔵 PENDING — {label}")
            elif status:
                lines.append(f"  🟢 PASS — {label}")
            else:
                lines.append(f"  🔴 FAIL — {label}")
    upd = st.get("updated")
    if upd:
        if isinstance(upd, (int, float)):
            upd = time.strftime("%H:%M:%S", time.localtime(upd))
        lines.append(_line())
        lines.append(f"Cập nhật lúc {upd}")
    if st.get("_legacy"):
        lines.append("(legacy train_state.json — run khởi động trước status writer)")
    return "\n".join(lines)


HTML_TEMPLATE = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta http-equiv="refresh" content="5">
<title>Alcyone training — {name}</title>
<style>
  body {{ font: 14px/1.5 ui-monospace, Consolas, monospace; background:#0d1117;
        color:#e6edf3; margin:24px; max-width:900px; }}
  h1 {{ font-size:18px; color:#58a6ff; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:8px;
         padding:16px 20px; margin:12px 0; }}
  .k {{ color:#8b949e; display:inline-block; width:110px; }}
  .bar {{ background:#21262d; border-radius:4px; height:14px; width:100%;
        margin:6px 0; overflow:hidden; }}
  .fill {{ background:linear-gradient(90deg,#1f6feb,#58a6ff); height:100%;
         border-radius:4px; }}
  .big {{ font-size:20px; color:#fff; }}
  table {{ border-collapse:collapse; margin-top:8px; width:100%; }}
  td, th {{ padding:3px 10px; text-align:left; border-bottom:1px solid #21262d; }}
  .warn {{ color:#d29922; }}
  .ok {{ color:#3fb950; }}
  /* Gate status colors */
  .gate-pass {{ color:#3fb950; font-weight:bold; }}
  .gate-fail {{ color:#ff4444; font-weight:bold; }}
  .gate-pending {{ color:#6f42c1; font-style:italic; }}
</style>
</head>
<body>
<h1>🎓 Alcyone training — {name}</h1>
<div class="card">
  <div><span class="k">Stage</span><span class="big">{stage}</span></div>
  <div><span class="k">Step</span><span class="big">{step}</span> {pct_line}</div>
  <div class="bar"><div class="fill" style="width:{pct}%"></div></div>
  <div><span class="k">Loss</span>{loss_line}</div>
  <div><span class="k">Grad norm</span>{gn_line}</div>
  <div><span class="k">LR</span>{lr_line}</div>
  <div><span class="k">Tốc độ</span>{rate_line}</div>
  <div><span class="k">ETA</span>{eta_line}</div>
  <div><span class="k">Cập nhật</span>{updated_line}</div>
</div>
<div class="card">
  <b>Canary recovery</b> <span class="warn">(diagnostics — gate thật = battery G1–G7)</span>
  <table>
    <tr><th>amp</th><th>8 ADU</th><th>16 ADU</th><th>32 ADU</th><th>64 ADU</th></tr>
    <tr><td>tỉ lệ</td>{canary_cells}</tr>
  </table>
</div>
<div class="card">
  <b>🔥 Real-time Gate Status (G1–G7)</b>
  <p style="color:#8b949e; margin:6px 0">Each gate = battery G{number} from bench_denoise_battery.py — color-coded indicators:</p>
  <table>
    <tr><th>Gate</th><th>Status</th></tr>
    <tr><td>G1_FPR</td><td>{gate_g1}</td></tr>
    <tr><td>G2_NULL</td><td>{gate_g2}</td></tr>
    <tr><td>G3_WHITENESS</td><td>{gate_g3}</td></tr>
    <tr><td>G4_COMPLETENESS</td><td>{gate_g4}</td></tr>
    <tr><td>G5_FLUXRATIO</td><td>{gate_g5}</td></tr>
    <tr><td>G6_PSF</td><td>{gate_g6}</td></tr>
    <tr><td>G7_HOLDOUT</td><td>{gate_g7}</td></tr>
  </table>
</div>
</body>
</html>
"""


def render_html(out_dir: Path) -> str:
    st = _read_latest(out_dir)
    name = RUN_NAMES.get(out_dir.name, out_dir.name)
    if not st:
        return f"<html><body><h1>Chưa có dữ liệu ở {out_dir}</h1></body></html>"
    pct = st.get("pct") or 0
    canary = st.get("canary") or {}
    cells = "".join(
        f"<td>{canary.get(a, '—') if canary.get(a) is not None else '—'}</td>"
        for a in ("8", "16", "32", "64")
    )
    fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "—"
    upd = st.get("updated")
    if isinstance(upd, (int, float)):
        upd = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(upd))
    # Render gate status (from verdict, fallback battery.json)
    verdict = st.get("verdict") or {}
    if not isinstance(verdict, dict):
        verdict = {}
    battery_path = out_dir / "battery.json"
    if not verdict and battery_path.exists():
        try:
            verdict = json.loads(battery_path.read_text(encoding="utf-8")
                                 ).get("verdict") or {}
        except Exception:
            verdict = {}

    def gate_html(status):
        if status is None:
            return "<span class='gate-pending'>🔵 PENDING</span>"
        if status:
            return "<span class='gate-pass'>🟢 ✓ PASS</span>"
        return "<span class='gate-fail'>🔴 ✗ FAIL</span>"

    gate_g1 = gate_html(verdict.get("G1_fpr_ok"))
    gate_g2 = gate_html(verdict.get("G2_null_ok"))
    gate_g3 = gate_html(verdict.get("G3_whiteness_ok"))
    gate_g4 = gate_html(verdict.get("G4_completeness_ok"))
    gate_g5 = gate_html(verdict.get("G5_fluxratio_ok"))
    gate_g6 = gate_html(verdict.get("G6_psf_ok"))
    gate_g7 = gate_html(verdict.get("G7_holdout_ok"))
    return HTML_TEMPLATE.format(
        name=name, stage=st.get("stage", "?"), step=st.get("step", "?"),
        pct_line=f"<span class='warn'>tổng {st.get('steps_total')}</span>" if st.get("steps_total") else "",
        pct=pct, loss_line=fmt(st.get("loss")), gn_line=fmt(st.get("grad_norm")),
        lr_line=fmt(st.get("lr")),
        rate_line=f"{st['steps_per_sec']} step/s" if st.get("steps_per_sec") is not None else "—",
        eta_line=(f"{st['eta_s'] // 60} phút {st['eta_s'] % 60} giây"
                  if st.get("eta_s") is not None else "—"),
        updated_line=str(upd) if upd else "—",
        canary_cells=cells,
        gate_g1=gate_g1, gate_g2=gate_g2, gate_g3=gate_g3, gate_g4=gate_g4,
        gate_g5=gate_g5, gate_g6=gate_g6, gate_g7=gate_g7,
    )


def _read_history(out_dir: Path) -> list[dict]:
    history = out_dir / "status.jsonl"
    if not history.exists():
        return []
    rows = []
    for line in history.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def render_check(out_dir: Path, as_json: bool = False) -> tuple[str, int]:
    """Early-warning tripwires — returns (text, exit code 0/1/2)."""
    result = diagnose(_read_history(out_dir))
    code = {"ok": 0, "warn": 1, "critical": 2}[result["state"]]
    if as_json:
        return json.dumps(result, indent=2), code
    summary = result["summary"]
    lines = [f"GUARD {result['state'].upper()} — {out_dir.name}"]
    if summary.get("step") is not None:
        lines.append(
            f"  step={summary['step']}"
            f" loss={summary.get('loss')}"
            f" rate={summary.get('rate_last')} step/s"
            f" eta={(summary.get('eta_s') or 0) // 60}min"
            f" heartbeat_age={summary.get('heartbeat_age_s')!s:.6}"
        )
    for alert in result["alerts"]:
        lines.append(f"  [{alert['level'].upper()}] {alert['code']}: {alert['message']}")
    if not result["alerts"]:
        lines.append("  no tripwire fired")
    return "\n".join(lines), code


def main() -> int:
    ap = argparse.ArgumentParser(description="Xem tiến trình train Alcyone")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--watch", action="store_true", help="refresh mỗi 5s")
    ap.add_argument("--html", action="store_true",
                    help="ghi <out-dir>/status.html (tự refresh, mở bằng trình duyệt)")
    ap.add_argument("--check", action="store_true",
                    help="chạy tripwire giám sát sớm (exit 0 ok / 1 warn / 2 critical)")
    ap.add_argument("--json", action="store_true", help="với --check: in JSON")
    args = ap.parse_args()
    # Console may be cp1252 (Windows pipes): emoji/Vietnamese must not crash
    # a monitoring tool — the run itself is fine, only the report text matters.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):  # pragma: no cover - exotic stream
        pass

    if args.check:
        text, code = render_check(args.out_dir, as_json=args.json)
        print(text)
        return code

    if args.html:
        out = args.out_dir / "status.html"
        out.write_text(render_html(args.out_dir), encoding="utf-8")
        print(f"Đã ghi {out} — mở bằng trình duyệt (tự refresh 5s)")
        return 0

    if args.watch:
        try:
            while True:
                print(render_report(args.out_dir))
                text, code = render_check(args.out_dir)
                print(text)
                print()
                time.sleep(5)
        except KeyboardInterrupt:
            print("\nĐã dừng theo dõi.")
        return 0

    print(render_report(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
