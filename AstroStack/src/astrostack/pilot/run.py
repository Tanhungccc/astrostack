"""Card 51 M2 (roadmap AP-4): a Plan, executed by the one real engine.

Why this module exists
----------------------
The repo has two execution paths and the autonomy layer drives the wrong one:

* ``fits_stack.stack_fits`` — the out-of-core engine that carries the gated
  registration (cards 48b/49), the real rejection methods, tiled/fused routing
  and drizzle v2.  This is where the quality lives.
* ``integration/pipeline.py::IntegratedPipeline.process`` — the RAM pipeline the
  GUI and ``cli_advanced stack`` actually call, and what ``ai/agent.py``'s
  ``auto_configure`` tunes.  It holds whole sessions in memory and cannot reach
  12 of the 22 collected methods (card 51 §2).

``recommend_config`` produces 19 fields and ``auto_configure`` consumes 10, so the
brain was steering the weaker engine with a partial map.  AP-4's M2 is the switch:
**analysis -> recommend_config -> build_plan -> to_stack_kwargs -> stack_fits**,
with every decision written down next to the master it produced.

Contracts this module keeps
---------------------------
1. **One executor.**  ``run`` calls ``stack_fits`` and nothing else.  It never
   falls back to the RAM pipeline: a silent engine downgrade is the failure mode
   canon F48/doctrine #5 forbid, so an error here propagates as ``StackError``.
2. **Nothing dropped silently.**  Fields the engine does not consume yet are
   listed in ``Plan.deferred`` and land in the audit sidecar; a decision field
   that would change pixels is only ever sent as ``to_stack_kwargs`` produces it.
3. **Auditable output.**  Every run writes ``<master>.plan.json`` containing the
   plan (value/reason/evidence per field), the exact kwargs handed to the engine,
   the frame count, the wall time, and the header facts the engine recorded
   (``STACKMTH``/``NORMALIZ``/``REGMETH``/``REGMODEL``/``WARPCON``/``NSTACK``…).
   That is what makes a parity claim checkable after the fact — and it is why
   ``NORMALIZ`` had to be added to the writer first: a decision that never reaches
   the header cannot be audited without re-running the session.
4. **Parity is the gate (card 51 §5.2).**  For the same frames,
   ``run(inputs, out)`` and ``astrostack stack`` must produce the same pixels:
   median |Δ| = 0.000 ADU and corr = 1.0, pinned by
   ``tests/test_pilot_run.py`` on synthetic data and re-checked on real fields.

Known debt, stated rather than hidden: ``analyze`` reads frames to build the
analysis dict, which is a second pass over the data and therefore a Chronos law
D4 violation of the kind card 52 §1b profiled (42 % of a 12-frame fused run).  It
is inherited from ``auto_configure``'s existing behaviour, it does not affect
pixels, and AP-21 (Chronos) is where it gets paid back: the screening statistics
should ride the same stream as the stack.

Usage
-----
    from astrostack.pilot.run import run, plan_for, analyze
    res = run("path/to/lights", "master.fits", overwrite=True)
    print(res.summary())
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from astrostack.errors import StackError
from astrostack.fits_io import find_fits_files
from astrostack.pilot.plan import (
    DECISION_FIELDS,
    EXECUTED_LABELS,
    PILOT_EXECUTED_LABELS,
    Plan,
    build_plan,
    select_frames_by_quality,
    stack_route,
    to_stack_kwargs,
)

# Labels the executor acts on at all (card 51 + card 64): the engine kwargs
# surface AND the pilot's own frame gate / route dispatch.
_APPLIED_LABELS = frozenset(EXECUTED_LABELS) | frozenset(PILOT_EXECUTED_LABELS)

_LOG = logging.getLogger(__name__)

__all__ = [
    "AUDIT_SUFFIX",
    "RunResult",
    "analyze",
    "audit_path_for",
    "format_audit",
    "plan_for",
    "resolve_frames",
    "run",
]

#: Sidecar suffix holding the decisions that produced a master (card 51 §3.4).
AUDIT_SUFFIX = ".plan.json"

#: Header keys ``stack_fits`` really writes (verified against the writer,
#: fits_stack.py:6590-6621, after card 51 M2 found that ``COMBINE``/``NORMALIZ``
#: were names I had invented -- the engine writes ``STACKMTH`` and, until this
#: commit, wrote nothing at all for normalization).  Reading facts back is not
#: decoration: a plan that says one thing while the header says another is
#: precisely the silent fallback this module must never do.
_ENGINE_FACTS = (
    "STACKMTH", "NORMALIZ", "STACKDEV", "REGMETH", "REGMODEL", "REGMAP",
    "WARPCON", "NFRAMES", "NSTACK", "NEXCL", "EXCLPOL", "COSMWARM", "SATREJ",
    "MODE", "TOTALEXP", "VDITHER", "CFASPLIT", "EQCFA", "DRKOPT",
    "DRIZZLE", "DRIZSC", "DRZKRN", "DRZPFR",
)

#: Route-specific keys: ``ENGINE``/``REGGATE`` appear on the fused device route
#: (card 49), ``REGCACHE`` on a replayed tiled run, and ``CLIP*`` only on the RAM
#: pipeline -- which is exactly why M3 matters: today the same product goal is
#: audited through three different header dialects.
_ROUTE_FACTS = ("ENGINE", "REGGATE", "REGCACHE", "CLIPX", "CLIPY", "CLIPW",
                "CLIPH")


def _report(callback, msg: str, frac: float) -> None:
    """Progress is advisory: a broken callback must not kill a good stack.

    Unlike the RAM path (which swallows every exception here), the message is
    also logged, so a caller that watches the log still sees the step.
    """
    _LOG.info("pilot: %s", msg)
    if callback is None:
        return
    try:
        callback(msg, frac)
    except Exception:  # noqa: BLE001 - progress is never a correctness path
        _LOG.warning("pilot: progress callback raised; continuing", exc_info=True)


def _inspect_light_signature(path: Path) -> tuple[str, int, int, int, bool]:
    """Read FITS header-only light signature: (kind, naxis1, naxis2, naxis3, has_bayer)."""
    from astropy.io import fits as _fits

    try:
        hdr = _fits.getheader(path, 0)
        naxis = int(hdr.get("NAXIS", 0) or 0)
        if naxis == 0:
            # Compressed FITS store image dimensions in HDU[1]
            try:
                hdr1 = _fits.getheader(path, 1)
                znaxis = int(hdr1.get("ZNAXIS", hdr1.get("NAXIS", 0)) or 0)
                if znaxis > 0:
                    w = int(hdr1.get("ZNAXIS1", hdr1.get("NAXIS1", 0)) or 0)
                    h = int(hdr1.get("ZNAXIS2", hdr1.get("NAXIS2", 0)) or 0)
                    c = int(hdr1.get("ZNAXIS3", hdr1.get("NAXIS3", 1)) or 1) if znaxis >= 3 else 1
                    has_bayer = bool(hdr1.get("BAYERPAT") or hdr.get("BAYERPAT"))
                    kind = "raw2d" if (znaxis == 2 and w > 0 and h > 0) else f"cube{znaxis}d"
                    return (kind, w, h, c, has_bayer)
            except Exception:
                pass
            return ("empty0d", 0, 0, 0, False)
        w = int(hdr.get("NAXIS1", 0) or 0)
        h = int(hdr.get("NAXIS2", 0) or 0)
        c = int(hdr.get("NAXIS3", 1) or 1) if naxis >= 3 else 1
        has_bayer = bool(hdr.get("BAYERPAT"))
        if naxis == 2 and w > 0 and h > 0:
            return ("raw2d", w, h, 1, has_bayer)
        return (f"cube{naxis}d", w, h, c, has_bayer)
    except Exception:
        return ("unreadable", 0, 0, 0, False)


def filter_homogeneous_lights(
    frames: Sequence[Path],
    *,
    return_report: bool = False,
):
    """Pre-check FITS header homogeneity (``NAXIS``, ``NAXIS1/2/3``, ``BAYERPAT``).

    Detects stacked 3D RGB masters or mismatched-size leftovers sitting inside a
    raw lights folder BEFORE ``analyze`` / Quality Gate runs, filtering to the
    dominant raw 2D light group with a loud warning (or failing fast with an
    explicit ``StackError`` when inputs are hopelessly heterogeneous).
    """
    import sys as _sys_hom

    paths = [Path(f) for f in frames]
    if len(paths) < 2:
        return (paths, None) if return_report else paths

    sigs = [_inspect_light_signature(p) for p in paths]
    if any(s[0] in ("empty0d", "unreadable") for s in sigs):
        valid = [(p, s) for p, s in zip(paths, sigs) if s[0] not in ("empty0d", "unreadable")]
        if not valid:
            return (paths, None) if return_report else paths
    distinct = set(sigs)
    if len(distinct) <= 1:
        return (paths, None) if return_report else paths

    groups: dict[tuple[str, int, int, int, bool], list[int]] = {}
    for idx, s in enumerate(sigs):
        groups.setdefault(s, []).append(idx)

    raw_sigs = {k: v for k, v in groups.items() if k[0] == "raw2d"}
    if not raw_sigs:
        summary = ", ".join(f"{k}:{len(v)}" for k, v in groups.items())
        raise StackError(
            "pilot: input frames are not homogeneous raw 2D lights and have conflicting "
            f"dimensions/layers ({summary}). Remove pre-stacked or mismatched files."
        )

    dom_sig = max(raw_sigs, key=lambda k: (len(raw_sigs[k]), int(k[4]), -raw_sigs[k][0]))
    dom_indices = raw_sigs[dom_sig]
    other_raw_cnt = sum(len(v) for k, v in raw_sigs.items() if k != dom_sig)
    # Fail fast if raw 2D lights themselves are irreconcilably split (no >= 75% majority)
    if other_raw_cnt > 0 and len(dom_indices) < max(2, int(0.75 * (len(dom_indices) + other_raw_cnt))):
        summary = ", ".join(f"{k}:{len(v)}" for k, v in groups.items())
        raise StackError(
            "pilot: mixed light frame dimensions/CFA signatures with no clear dominant "
            f"raw group ({summary}) — separate sessions before stacking."
        )

    keep_set = set(dom_indices)
    kept = [paths[i] for i in dom_indices]
    dropped = [
        {"name": paths[i].name, "signature": list(sigs[i])}
        for i in range(len(paths))
        if i not in keep_set
    ]
    sample_names = ", ".join(d["name"] for d in dropped[:5])
    if len(dropped) > 5:
        sample_names += f", ... (+{len(dropped) - 5})"
    msg = (
        f"astrostack: WARNING: dropped {len(dropped)} non-matching file(s) from input "
        f"[{sample_names}] (kept {len(kept)} homogeneous raw {dom_sig[1]}x{dom_sig[2]} "
        f"{'CFA' if dom_sig[4] else 'mono'} frames)."
    )
    print(msg, file=_sys_hom.stderr, flush=True)
    _LOG.warning(msg)
    report = {
        "kept_count": len(kept),
        "dominant_signature": list(dom_sig),
        "dropped": dropped,
    }
    return (kept, report) if return_report else kept


def resolve_frames(inputs: Any) -> list[Path]:
    """Frames from a directory, a glob, or an explicit list — never a guess.

    ``find_fits_files`` is the discovery the CLI uses, so ``run`` sees exactly the
    frames ``astrostack stack`` would see (parity starts here, not in the
    combiner).  An empty result raises: an empty session must not "succeed" by
    stacking nothing. Performs header-only light homogeneity filtering so stray
    stacked 3D cubes or mismatched files are caught immediately.
    """
    if isinstance(inputs, (str, Path)):
        p = Path(inputs)
        files = find_fits_files(p) if p.is_dir() else (
            [Path(f) for f in sorted(p.parent.glob(p.name))])
    else:
        files = [Path(f) for f in inputs]
    files = [f for f in files if f.is_file()]
    if not files:
        raise StackError(
            f"pilot.run: no FITS frames found for {inputs!r} — refusing to "
            "produce an empty master (and refusing to fall back to another "
            "engine)")
    return filter_homogeneous_lights(files)


def _first_header(frames: Sequence[Path]) -> dict:
    """One representative frame's header (first readable) as a plain dict.

    A session has one camera and one filter, so one header answers the
    regime questions; a header read is not a pixel read (Chronos Đ4).
    """
    from astropy.io import fits as _fits

    for p in frames[:10]:
        try:
            return {k: v for k, v in _fits.getheader(p).items()}
        except Exception:
            continue
    return {}


def _session_pixels(frames: Sequence[Path]) -> tuple[int, int]:
    """``(frame_px, out_px)`` for the pre-run estimate — HEADER read only.

    A header read is not a data read (Chronos Đ4 is about pixel streams), and
    the estimate runs before the engine so it must not pay for one.  ``out_px``
    approximates the registered canvas with the frame's own size: CFA mosaics
    debayer to the same H×W, and a drifted canvas is a second-order term the
    history's ``scale`` absorbs anyway.
    """
    from astropy.io import fits as _fits

    for p in frames[:10]:
        try:
            hdr = _fits.getheader(p)
            px = int(hdr.get("NAXIS1", 0)) * int(hdr.get("NAXIS2", 0))
            if px > 0:
                return px, px
        except Exception:
            continue
    return 0, 0


def estimate_for_files(
    frames: Any,
    *,
    with_services: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Compute AP-31(a) pre-run estimate for CLI/GUI display before clicking Start."""
    try:
        from astrostack.pilot.estimate import estimate_run, load_history

        frame_list = resolve_frames(frames) if not isinstance(frames, (list, tuple)) else [Path(p) for p in frames]
        if not frame_list:
            return None, {"error": "empty frame list"}
        frame_px, out_px = _session_pixels(frame_list)
        hist = load_history()
        est = estimate_run(
            len(frame_list), frame_px, out_px, history=hist, with_services=with_services
        )
        est_dict = est.as_dict()
        try:
            from astrostack.fits_meta import summarize_fits_files_timing

            _tmeta = summarize_fits_files_timing(frame_list)
            if _tmeta is not None:
                est_dict["timing"] = {
                    "date_obs": _tmeta.date_obs,
                    "date_end": _tmeta.date_end,
                    "date_avg": _tmeta.date_avg,
                    "mjd_avg": round(_tmeta.mjd_avg, 7),
                    "total_exptime_s": round(_tmeta.total_exptime_s, 3),
                    "n_sessions": len(_tmeta.segments),
                    "gap_indices": list(_tmeta.gap_indices),
                    "gap_seconds": [round(g, 1) for g in _tmeta.gap_seconds],
                }
                if _tmeta.gap_indices:
                    est_dict["multi_session_warning"] = (
                        f"Detected {len(_tmeta.gap_indices)} inter-frame gap(s) > 3x median "
                        f"cadence ({', '.join(f'{g:.0f}s' for g in _tmeta.gap_seconds)})"
                    )
        except Exception:
            pass
        return est, est_dict
    except Exception as exc:
        return None, {"error": f"{type(exc).__name__}: {exc}"}


def analyze(frames: Sequence[Path], *, max_quality_files: int = 10) -> dict:
    """The same analysis dict ``auto_configure`` consumes (no new statistics).

    Kept separate so a caller that already measured the session (the GUI, or an
    AP-21 stream pass) can hand the numbers in instead of paying for a read.
    """
    from astrostack.ai.agent import ImageAnalyzer

    return ImageAnalyzer(max_quality_files=max_quality_files).analyze_files(
        list(frames))


def plan_for(analysis: Mapping[str, Any], *, pinned: Any = (),
             recommendation: Mapping[str, Any] | None = None,
             rotation_decision: Any = None,
             regime: Mapping[str, Any] | None = None) -> Plan:
    """recommend_config -> build_plan, with the pin set carried through (F48)."""
    from astrostack.ai.agent import recommend_config

    rec = dict(recommendation) if recommendation is not None else dict(
        recommend_config(dict(analysis)))
    return build_plan(
        rec,
        pinned=pinned,
        rotation_decision=rotation_decision,
        regime=regime,
        analysis=analysis,
    )


def audit_path_for(output: Path) -> Path:
    return output.with_suffix(AUDIT_SUFFIX)


def calibration_master(kind: str, frames: Sequence[Path], out_dir: Path) -> Path:
    """Median master for one calibration kind (card 60 §3).

    Same rule as ``cli_advanced.cmd_calibrate``: per-pixel median of the
    frames, stamped ``FRAMTYPE``.  A single frame IS its median and is passed
    through untouched.  Masters land in ``out_dir`` as ``master_<kind>.fits``
    (atomic write; S32) so the run is auditable and repeatable.
    """
    import os

    import numpy as np
    from astropy.io import fits

    frames = [Path(f) for f in frames]
    if not frames:
        raise StackError(f"calibration_master: no frames for kind {kind!r}")
    if len(frames) == 1:
        return frames[0]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"master_{kind}.fits"
    data = np.median(
        np.stack([
            np.asarray(fits.getdata(f), dtype=np.float32) for f in frames
        ]),
        axis=0,
    ).astype(np.float32)
    # The first frame's header is the base (CFA metadata BAYERPAT/XBAY*/
    # YBAY* travels to the master — the engine refuses calibration masters
    # without it, same as the lights).
    hdu = fits.PrimaryHDU(data=data, header=fits.getheader(frames[0]))
    hdu.header["FRAMTYPE"] = (str(kind).upper(), "calibration frame kind")
    tmp = out.with_name(out.name + ".tmp")
    hdu.writeto(tmp, overwrite=True)
    os.replace(tmp, out)
    return out


MIN_DARK_FRAMES = 3


def resolve_calibration_groups(
    groups: Mapping[str, Sequence[Path]],
    out_dir: Path,
    *,
    min_dark_frames: int = MIN_DARK_FRAMES,
    on_insufficient_dark=None,
) -> tuple[dict[str, Path], list[dict[str, Any]]]:
    """Build usable calibration masters cleanly, guarding small raw dark groups.

    AP-30 contract: a session without flat/bias, or with a raw dark group of
    fewer than ``min_dark_frames`` (default 3) frames, must NOT crash and must
    never silently abort the whole session or inject a noisy single-frame dark.
    Instead it either confirms with ``on_insufficient_dark(n, min_dark_frames)``
    or logs a loud named notice and returns ``stack-without-dark`` provenance.
    """
    import sys as _sys

    out_dir = Path(out_dir)
    calib: dict[str, Path] = {}
    skipped: list[dict[str, Any]] = []
    for kind in ("bias", "dark", "flat"):
        paths = [Path(p) for p in (groups.get(kind) or ()) if Path(p).is_file()]
        if not paths:
            continue
        if kind == "dark" and len(paths) < int(min_dark_frames):
            proceed = True
            if on_insufficient_dark is not None:
                proceed = bool(on_insufficient_dark(len(paths), int(min_dark_frames)))
            if not proceed:
                raise StackError(
                    f"pilot.run: raw dark group has {len(paths)} frame(s) "
                    f"(< {min_dark_frames} minimum) and stack-without-dark was declined"
                )
            reason = f"fewer_than_{int(min_dark_frames)}_darks"
            print(
                f"astrostack: notice: raw dark group has {len(paths)} frame(s) "
                f"(< {min_dark_frames} minimum) — proceeding stack-without-dark "
                f"(AP-30, {reason})",
                file=_sys.stderr,
                flush=True,
            )
            skipped.append({
                "kind": "dark",
                "path": f"{len(paths)} raw frame(s)",
                "reason": reason,
                "policy": "stack-without-dark",
                "n_frames": len(paths),
            })
            continue
        calib[f"{kind}_path"] = calibration_master(kind, paths, out_dir)
    return calib, skipped


def _collect_left_out_by(
    quality_gate_info: dict | None,
    engine_frames: Sequence[Path],
    master: Path,
) -> list[dict[str, Any]]:
    """Collect AP-31(b) per-frame ``left_out_by`` records from quality gate + master header."""
    rows: list[dict[str, Any]] = []
    if isinstance(quality_gate_info, dict):
        for entry in quality_gate_info.get("dropped") or ():
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", ""))
            dropper = str(entry.get("dropper", "rule:quality_threshold"))
            score = entry.get("score")
            by = "user" if dropper == "user pin" else "gate"
            reason = (
                f"{dropper} (score={float(score):.1f})"
                if isinstance(score, (int, float))
                else dropper
            )
            rows.append({"frame": name, "by": by, "stage": "quality_gate", "reason": reason})

    if not master.exists():
        return rows
    try:
        from astropy.io import fits as _fits

        with _fits.open(master, memmap=True) as _hd:
            hdr = _hd[0].header
            hist = [str(x) for x in hdr.get("HISTORY", [])]
            exclpol = str(hdr.get("EXCLPOL") or "ramp-v1")
    except Exception:
        return rows

    regfiles: set[str] = set()
    excluded_names: set[str] = set()
    saw_regfile = False
    in_excl = False
    excl_buf: list[str] = []
    for line in hist:
        if line.startswith("REGFILE "):
            saw_regfile = True
            parts = line.split(None, 2)
            if len(parts) >= 3:
                regfiles.add(parts[2].strip())
        if line.startswith("EXCLUDED:"):
            in_excl = True
            excl_buf.append(line.split(":", 1)[1])
        elif in_excl:
            if line.startswith("AstroStack"):
                in_excl = False
            else:
                excl_buf.append(line)
    if excl_buf:
        for chunk in ",".join(excl_buf).split(","):
            nm = chunk.strip()
            if nm:
                excluded_names.add(nm)
                rows.append({
                    "frame": nm,
                    "by": "rule",
                    "stage": "auto_exclusion",
                    "reason": f"rule:auto_exclusion ({exclpol})",
                })
    if saw_regfile:
        has_reg_cull = any("cull" in l.lower() for l in hist)
        for p in engine_frames:
            nm = Path(p).name
            if nm not in regfiles and nm not in excluded_names:
                rows.append({
                    "frame": nm,
                    "by": "gate" if has_reg_cull else "integration",
                    "stage": "registration" if has_reg_cull else "screening",
                    "reason": (
                        "registration support gate cull"
                        if has_reg_cull
                        else "screening/integration rejection"
                    ),
                })
    return rows


def _engine_facts(master: Path) -> dict[str, Any]:
    from astropy.io import fits

    # Card 120: the header is all this needs — the old form opened the
    # master with memmap=False and touched hd[0].data for the SHAPE,
    # loading the whole ~100 MB image (measured 2.1 s of the pilot's
    # "Reading engine provenance" step).  ``hd[0].shape`` reads it from
    # the header; memmap=True keeps astropy from materialising data.
    with fits.open(master, memmap=True) as hd:
        hdr = hd[0].header
        facts = {k: hdr.get(k) for k in _ENGINE_FACTS if k in hdr}
        facts.update({k: hdr.get(k) for k in _ROUTE_FACTS if k in hdr})
        facts["_shape"] = list(hd[0].shape) if hdr.get("NAXIS", 0) else None
    return facts


@dataclass(frozen=True)
class RunResult:
    """What actually happened, as data."""

    plan: Plan
    master: Path
    audit: Path
    kwargs: dict
    n_frames: int
    seconds: float
    engine_facts: dict = field(default_factory=dict)
    #: ``integration.services.ServiceResult`` when the caller requested the
    #: file-level post-stack chain (card 57); None otherwise.
    services: Any = None
    #: Card 64 / M4: which stacking call the executor made ("stack_fits" or
    #: "drizzle_v2" — the plan's drizzle_engine decision now DISPATCHES).
    route: str = "stack_fits"
    #: Card 64 / M4a: the quality-gate record (threshold, per-frame scores,
    #: dropped names) — the plan's ``quality_threshold`` now reaches pixels.
    quality_gate: Any = None
    #: Card 67 / AP-8: the end-of-chain self-check record (ok/reasons/
    #: warnings/measured) — broken masters are refused, loudly, not passed.
    self_check: Any = None
    #: Card 70 / AP-24: the repeat-site warm map record (n_sites/density or
    #: an error label) — decided AND applied via the engine's site repair.
    warm_sites: Any = None
    #: AP-31(a) / card 140: the pre-run estimate block (wall/RAM/disk + the
    #: confidence learned from the local run history) and the actuals it was
    #: judged against — the audit shows both, never just the promise.
    estimate: Any = None
    actuals: Any = None
    #: AP-20 M1 / card 141: the regime as DATA (headers + analysis, no new
    #: reads) and the outcome the run produced for it — the corpus loop's
    #: ``(regime, plan, outcome)`` record, so each mistake becomes a golden
    #: vector instead of an anecdote.
    regime: Any = None
    outcome: Any = None
    #: card 154: the plan as AUDITED (the applied flags follow the services
    #: that actually ran) — frozen dataclass, so it travels as a field.
    plan_audit: Any = None
    #: AP-31(b): per-frame exclusion ledger (user/rule/gate/integration).
    left_out_by: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> str:
        excluded = self.frames_excluded
        tail = f" excluded={excluded}" if excluded else ""
        if self.quality_gate and self.quality_gate.get("dropped"):
            tail += f" q-drop={len(self.quality_gate['dropped'])}"
        if self.route != "stack_fits":
            tail += f" route={self.route}"
        if self.self_check is not None:
            tail += (" self-check=OK" if self.self_check.get("ok")
                     else " self-check=REFUSED")
        if self.warm_sites and self.warm_sites.get("n_sites"):
            tail += f" warm-map={self.warm_sites['n_sites']}"
        return (f"{self.frames_kept}/{self.n_frames} frames -> {self.master.name} in "
                f"{self.seconds:.1f} s | STACKMTH={self.engine_facts.get('STACKMTH')} "
                f"normalize={self.engine_facts.get('NORMALIZ')} "
                f"{self.gate_claim} "
                f"REGMODEL={self.engine_facts.get('REGMODEL')} "
                f"route={self.engine_facts.get('ENGINE') or 'tiled'}{tail}")

    @property
    def gate_claim(self) -> str:
        """What the header can honestly say about the card-48b support gate.

        Measured 2026-11-16: with ``registration_model=star`` on the tiled route,
        ``ASTROSTACK_REG_GATE=on|off|warn`` produce bit-identical masters — the
        gate arbitrates *translation* estimates, so on the star route it never
        runs.  Printing ``gate=tiled`` there would read as "the gate was applied"
        (the same over-claim class as ``finish=noise2astro`` on an undenoised
        master), so the wording follows the header instead of the route name.
        """
        regmeth = str(self.engine_facts.get("REGMETH") or "")
        if "SUPPORT" in regmeth or "SUPPORT" in str(self.engine_facts.get("REGGATE") or ""):
            return f"gate={self.engine_facts.get('REGGATE') or 'SUPPORT'}"
        if regmeth:
            return f"gate=NOT_APPLIED({regmeth})"
        return "gate=unknown"

    @property
    def frames_kept(self) -> int:
        """Frames that reached the combine, as the ENGINE recorded it.

        Read from ``NSTACK`` in the master header rather than from a caller-side
        counter: F50 requires every dropped frame to have a reason, and a number
        the engine wrote is auditable while a number the caller guessed is not.
        Falls back to ``n_frames`` only for engines/routes that omit the key.
        """
        for key in ("NSTACK", "NFRAMES"):
            value = self.engine_facts.get(key)
            if isinstance(value, (int, float)) and value > 0:
                return int(value)
        return self.n_frames

    @property
    def frames_excluded(self) -> int:
        value = self.engine_facts.get("NEXCL")
        return int(value) if isinstance(value, (int, float)) else 0

    @property
    def not_applied(self) -> list[str]:
        """Decisions this executor recorded but did not act on.

        Callers print it; nobody may read ``plan.finish`` as "denoise ran".
        Post-stack services act OUTSIDE ``to_stack_kwargs`` (card 57), so a
        label leaves this list only when the service that would apply it
        actually ran on the master: ``colour`` by a palette mapping or the
        colour calibration, ``finish`` by ``<stem>_finish.fits``.
        """
        base = [label for label in DECISION_FIELDS if label not in _APPLIED_LABELS]
        covered: set = set()
        if self.route == "fused_gpu":
            covered.add("engine")
        if self.services is None:
            return [label for label in base if label not in covered]
        if self.services.palette or self.services.color_cal is not None:
            covered.add("colour")
        if self.services.finish_path is not None:
            covered.add("finish")
        if getattr(self.services, "rl", None) is not None:
            covered.add("deconv")
        return [label for label in base if label not in covered]

    def as_dict(self) -> dict:
        return {
            "master": str(self.master),
            "seconds": round(self.seconds, 2),
            "frames": self.n_frames,
            "engine_facts": self.engine_facts,
            "route": self.route,
            "quality_gate": self.quality_gate,
            "self_check": self.self_check,
            "warm_sites": self.warm_sites,
            "estimate": self.estimate,
            "actuals": self.actuals,
            "regime": self.regime,
            "outcome": self.outcome,
            "services": (self.services.as_dict()
                         if self.services is not None else None),
            "plan": self.plan_audit or _plan_dict(self.plan),
            "left_out_by": list(self.left_out_by),
            "engine_kwargs": {k: (str(v) if isinstance(v, Path) else v)
                              for k, v in self.kwargs.items()},
        }


def _plan_dict(plan: Plan) -> dict:
    """label -> {value, reason, evidence, applied}, walked through DECISION_FIELDS.

    The label is what a report prints (``registration``) and the attribute is what
    the dataclass holds (``registration_model``); conflating them once caused an
    AttributeError here, which is why the label->attribute table in ``plan.py`` is
    the only list either name should ever be read from.

    ``applied`` separates *decided* from *done*: a sidecar that says
    ``finish = noise2astro`` beside a master nobody denoised would be the audit
    lying about the run (see ``plan.EXECUTED_LABELS``).
    """
    out: dict[str, Any] = {}
    for label, attr in DECISION_FIELDS.items():
        choice = getattr(plan, attr)
        out[label] = {"value": (str(choice.value) if isinstance(choice.value, Path)
                                else choice.value),
                      "reason": choice.reason, "evidence": choice.evidence,
                      "source": choice.source, "decided_by": choice.source,
                      "applied": label in _APPLIED_LABELS}
    out["deferred"] = list(plan.deferred)
    out["pinned"] = sorted(plan.pinned)
    return out


def format_audit(plan: Plan) -> str:
    """Human-readable decision log — one line per field, value + why.

    Fields the executor cannot act on yet are stamped ``NOT APPLIED`` rather than
    printed as if they had run.
    """
    lines = [f"  {label:20s} = {getattr(plan, attr).as_line()}"
             + ("" if label in _APPLIED_LABELS
                else "  [NOT APPLIED by this executor — see pilot.EXECUTED_LABELS]")
             for label, attr in DECISION_FIELDS.items()]
    lines += [f"  (deferred) {entry}" for entry in plan.deferred]
    return "\n".join(lines)


def quality_gate_scores(
    frames,
    analysis,
    out_cache: dict | None = None,
    *,
    warm_needed: bool = False,
    out_trails: dict | None = None,
    out_shapes: dict | None = None,
) -> list:
    """The quality gate's per-frame scores (card 106).

    The brain's analysis already scored its sample with THIS SAME scorer
    on the SAME bytes (``analysis["files"][i]["quality"]``) — those
    scores are reused verbatim instead of re-reading and re-scoring the
    same frames (Chronos Đ4: one frame is measured once; the gate
    measured 5.00 s re-reading and re-scoring all 20 frames of which the
    analysis had already scored 10).  The reuse is also MORE
    reproducible: ``assess_image_quality`` is non-deterministic at the
    detection margin (card 93's side finding), so a recompute can flip a
    near-threshold frame while the recorded score cannot.  Only frames
    the analysis did not sample are read and scored here; a failure
    scores ``None`` (the gate keeps unmeasurable frames, by contract).

    Card 134: those frames are scored in a bounded pool — the sequential
    form cost 0.40 s x 10 frames = 4 s of the product wall while the
    analysis's own sample scores in parallel (0.23 s/frame).  Same
    scorer, same bytes, same order; only the executor changed.
    """
    import numpy as np

    from astropy.io import fits as _fits

    import inspect as _inspect

    from astrostack.integration.pipeline import assess_image_quality

    _sig_params = _inspect.signature(assess_image_quality).parameters
    _assess_kwargs = (
        {"compute_background": False}
        if "compute_background" in _sig_params
        else {}
    )
    _accepts_cfa = "cfa_pattern" in _sig_params

    screening_stats_from_data = None
    _stat_policy = None
    detect_cfa_pattern = None
    if out_cache is not None:
        from astrostack.fits_stack import screening_stats_from_data
        from astrostack.quality.auto_exclusion import ExclusionPolicy
        from astrostack.fits_io import detect_cfa_pattern

        _stat_policy = ExclusionPolicy()
        if not warm_needed:
            try:
                from astrostack.cosmetic import _rust_class_mads, class_mads_device_module
                if _rust_class_mads() is None:
                    class_mads_device_module()
            except Exception:
                pass

    pre_scores = {
        Path(e["path"]).name: e.get("quality")
        for e in (analysis or {}).get("files") or []
        if isinstance(e, dict) and e.get("quality") is not None
    }
    pre_trails = {
        Path(e["path"]).name: {
            "has_satellite_trail": bool(e.get("has_satellite_trail", False)),
            "trail_score": float(e.get("trail_score", 0.0)),
        }
        for e in (analysis or {}).get("files") or []
        if isinstance(e, dict) and "has_satellite_trail" in e
    }
    pre_shapes = {
        Path(e["path"]).name: {
            k: e[k]
            for k in ("median_ab", "ellipticity", "theta_coh", "central_ab", "roundness_score", "shape_n_stars")
            if k in e
        }
        for e in (analysis or {}).get("files") or []
        if isinstance(e, dict) and ("median_ab" in e or "shape_n_stars" in e)
    }
    missing = [
        (index, f) for index, f in enumerate(frames)
        if pre_scores.get(Path(f).name) is None
    ]
    results: dict[int, float | None] = {}
    trail_results: dict[int, dict[str, Any]] = {}
    shape_results: dict[int, dict[str, Any]] = {}

    def _screening_stats(f: Path, data, raw=None, hdr=None) -> None:
        # card 161 (user): the screening statistics ride THIS read (the same
        # float32 full-frame bytes the engine's ramp gate would re-read) --
        # identical values, one pass instead of two.
        if out_cache is None or screening_stats_from_data is None:
            return
        try:
            _hdr = hdr if hdr is not None else _fits.getheader(f)
            try:
                _pat = detect_cfa_pattern(_hdr) if detect_cfa_pattern is not None else None
            except Exception:
                _pat = None
            out_cache[Path(f)] = screening_stats_from_data(
                data, f, (data.shape[0], data.shape[1]),
                stat_policy=_stat_policy,
                cfa_pattern=_pat,
                want_medians=True,
                want_warm=bool(warm_needed),
                want_class_mads=not bool(warm_needed),
                raw=raw,
            )
        except Exception:
            pass

    def _score_one(item) -> None:
        index, f = item
        try:
            if out_cache is not None:
                with _fits.open(f, memmap=False) as _hdul:
                    _raw = _hdul[0].data
                    _hdr = _hdul[0].header
            else:
                _raw = _fits.getdata(f, memmap=False)
                _hdr = None
            data = np.asarray(_raw, dtype=np.float32)
            _kw = dict(_assess_kwargs)
            if _accepts_cfa and _hdr is not None and data.ndim == 2:
                try:
                    from astrostack.fits_io import detect_cfa_pattern as _d_cfa
                    _kw["cfa_pattern"] = _d_cfa(_hdr)
                except Exception:
                    pass
            if data.size:
                _q = assess_image_quality(data, **_kw)
                results[index] = float(_q["score"])
                if "has_satellite_trail" in _q:
                    trail_results[index] = {
                        "has_satellite_trail": bool(_q["has_satellite_trail"]),
                        "trail_score": float(_q.get("trail_score", 0.0)),
                    }
                if "median_ab" in _q or "shape_n_stars" in _q:
                    shape_results[index] = {
                        k: _q[k]
                        for k in ("median_ab", "ellipticity", "theta_coh", "central_ab", "roundness_score", "shape_n_stars")
                        if k in _q
                    }
            else:
                results[index] = None
            if out_cache is not None and data.size:
                _screening_stats(Path(f), data, raw=_raw, hdr=_hdr)
        except Exception:
            results[index] = None

    if len(missing) > 1:
        import math
        import os as _os
        from concurrent.futures import ThreadPoolExecutor

        workers = max(1, min(5, len(missing),
                             math.ceil((_os.cpu_count() or 2) * 0.5)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_score_one, missing))
    else:
        for item in missing:
            _score_one(item)
    scored: list = []
    for index, f in enumerate(frames):
        name = Path(f).name
        pre = pre_scores.get(name)
        if pre is not None:
            scored.append(float(pre))
            if out_trails is not None and name in pre_trails:
                out_trails[index] = pre_trails[name]
            if out_shapes is not None and name in pre_shapes:
                out_shapes[index] = pre_shapes[name]
        else:
            scored.append(results.get(index))
            if out_trails is not None and index in trail_results:
                out_trails[index] = trail_results[index]
            if out_shapes is not None and index in shape_results:
                out_shapes[index] = shape_results[index]
    return scored


def run(inputs: Any, output: Any, *, plan: Plan | None = None,
        analysis: Mapping[str, Any] | None = None,
        recommendation: Mapping[str, Any] | None = None,
        rotation_decision: Any = None, pinned: Any = (),
        calib: Mapping[str, Any] | None = None, overwrite: bool = False,
        resume: bool = False, tile_mb: int | None = None,
        wcs_header: Mapping[str, Any] | None = None,
        services: Any = None,
        progress_callback=None,
        stage_trace=None,
        on_self_check: str = "raise",
        warm_site_map: Any = None,
        dry_run: bool = False,
        max_retries: int = 1,
        filter_policy: str = "warn") -> RunResult:
    """Execute the session through ``stack_fits`` — the only engine here.

    Parameters
    ----------
    inputs
        Directory, glob, or explicit frame list.  Resolution uses
        ``fits_io.find_fits_files``, i.e. the same discovery as the CLI.
    plan / recommendation / analysis / rotation_decision / pinned
        Give a prepared ``Plan`` (then the rest is ignored), or let ``run`` build
        it from ``recommend_config`` over the analysis.  Passing a prepared
        ``analysis`` avoids a second read pass — do that when the caller already
        measured the session (Chronos D4).
    calib
        Calibration kwargs handed straight to the engine (``bias_path``,
        ``dark_path``, ``flat_path``, ``dark_optim``, ``dark_bias_subtracted``).
        Unknown keys raise: a typo must not quietly skip a calibration.
    dry_run
        Resolve and audit without touching pixels (``--dry-run`` parity with the
        CLI's existing preflight, cli.py:746).
    services
        An ``integration.services.ServiceOptions`` (or None): the file-level
        post-stack chain (palette, colour/PCC, RL, deblend, auto-finish,
        export) applied to the master after the engine wrote it (card 57).
        It runs HERE, never in a fallback engine — the master is always the
        gated engine's, and the audit records what actually ran.

    Raises
    ------
    StackError
        No frames, no master written, or an unusable calibration key.  Never
        caught and never re-routed: M2 exists to END the two-engine situation,
        so falling back to ``IntegratedPipeline.process`` here would reintroduce
        the bug in a new file.
    """
    if filter_policy not in ("warn", "dominant", "raise"):
        raise StackError(
            f"pilot.run: filter_policy must be 'warn', 'dominant', or 'raise', got {filter_policy!r}"
        )
    _plan_was_auto = plan is None
    _t_run_start = time.perf_counter()
    _t_post_start = _t_run_start          # overwritten after the engine
    _io_by_phase: dict = {}
    _phases: dict[str, float] = {}
    #: card 161: screening statistics computed on the quality gate's own
    #: bytes -- the ramp gate must not re-read frames that are already here.
    screening_cache: dict = {}
    #: card 161c: the warm-flag MASK only matters when warm_fraction > 0
    #: (at 0.0 it cannot change a pixel; the audits record warm_sites: null
    #: either way) -- the class_mads always ride on the device path.
    try:
        _warm_needed = float((config or {}).get("warm_fraction") or 0.0) > 0.0
    except Exception:
        _warm_needed = False
    frames = resolve_frames(inputs)
    out = Path(output)
    from astrostack.fits_io import unpack_compressed_fits_to_cache as _unpack_fits

    frames, unpack_info = _unpack_fits(
        frames, out.parent / f".{out.stem}_unpack_cache"
    )
    frames, homogeneity_info = filter_homogeneous_lights(frames, return_report=True)
    filter_mix_info: dict[str, Any] | None = None
    if len(frames) >= 2:
        try:
            import sys as _sys_flt
            from astrostack.fits_meta import detect_filter_groups

            _fmix = detect_filter_groups(frames)
            if _fmix.is_mixed:
                _counts_desc = ", ".join(
                    f"{k} (N={len(_fmix.groups[k])})" for k in _fmix.distinct_filters
                )
                filter_mix_info = {
                    "is_mixed": True,
                    "counts": {k: len(v) for k, v in _fmix.groups.items() if k},
                    "dominant": _fmix.dominant_filter,
                    "policy": filter_policy,
                    "action": filter_policy,
                }
                _msg = (
                    f"astrostack: WARNING: mixed FILTER headers detected ({_counts_desc}) — "
                    "stacking different optical filters together degrades star alignment & color accuracy."
                )
                if filter_policy == "raise":
                    raise StackError(_msg)
                elif filter_policy == "dominant":
                    _dom = _fmix.dominant_filter
                    _keep_idx = _fmix.groups[_dom]
                    _dropped_flt = len(frames) - len(_keep_idx)
                    frames = [frames[i] for i in _keep_idx]
                    filter_mix_info["selected"] = _dom
                    filter_mix_info["dropped_count"] = _dropped_flt
                    if analysis is not None and isinstance(analysis.get("files"), list):
                        _keep_names = {p.name for p in frames}
                        _an_ovr = dict(analysis)
                        _an_ovr["files"] = [
                            e for e in _an_ovr["files"]
                            if isinstance(e, dict) and Path(str(e.get("path", e.get("name", "")))).name in _keep_names
                        ]
                        _an_ovr["n_lights"] = len(frames)
                        analysis = _an_ovr
                    _msg += f" Keeping dominant FILTER={_dom} ({len(frames)} frame(s); dropped {_dropped_flt})."
                print(_msg, file=_sys_flt.stderr, flush=True)
                _LOG.warning(_msg)
        except StackError:
            raise
        except Exception:
            filter_mix_info = None
    pre_calib_skipped: list[dict[str, Any]] = []
    if calib:
        calib_work = dict(calib)
        existing_skipped = calib_work.pop("calib_skipped", None)
        if existing_skipped:
            pre_calib_skipped.extend(dict(item) for item in existing_skipped)
        on_insuff_dark = calib_work.pop("on_insufficient_dark", None)
        raw_groups: dict[str, Sequence[Path]] = {}
        for g_kind in ("bias", "dark", "flat"):
            g_key = f"{g_kind}_frames"
            if g_key in calib_work:
                g_vals = calib_work.pop(g_key)
                if g_vals:
                    raw_groups[g_kind] = g_vals
        if raw_groups:
            built_calib, grp_skipped = resolve_calibration_groups(
                raw_groups,
                out.parent,
                on_insufficient_dark=on_insuff_dark,
            )
            for k, v in built_calib.items():
                calib_work.setdefault(k, v)
            pre_calib_skipped.extend(grp_skipped)
        calib = calib_work or None
    if services is not None:
        from astrostack.integration.services import ServiceOptions

        if not isinstance(services, ServiceOptions):
            raise StackError(
                "pilot.run: services must be a services.ServiceOptions, got "
                f"{type(services).__name__} — fix the caller")

    # AP-31(a) / card 140: the pre-run estimate — shown BEFORE anything is
    # spent ("ước tính wall/RAM/disk trước khi bấm Start"), with the
    # confidence learned from this machine's own run history.  A failure here
    # is recorded as a named token and never kills the run (the report must
    # never be the reason a session dies).
    estimate_info: Any = None
    _hist = None
    _est = None
    try:
        from astrostack.pilot.estimate import (
            estimate_run, load_history, peak_ram_mb, save_history, RunSample)

        _hist = load_history()
        frame_px, out_px = _session_pixels(frames)
        _est = estimate_run(len(frames), frame_px, out_px, history=_hist,
                            with_services=services is not None)
        estimate_info = _est.as_dict()
        _report(progress_callback, _est.status_line(), 0.01)
    except Exception as exc:
        estimate_info = {"error": f"{type(exc).__name__}: {exc}"}
        _report(progress_callback,
                f"Estimate unavailable ({type(exc).__name__})", 0.01)

    # AP-20 M1 / card 141: the regime measurement layer — what is this
    # session, as data.  Classifies only where a named rule exists; every
    # unmeasured axis stays "unknown" (never a borrowed threshold).
    an = dict(analysis) if analysis is not None else None
    if plan is None:
        _report(progress_callback, "Analyzing dataset", 0.02)
        _t_an = time.perf_counter()
        if an is None:
            an = analyze(frames)
        _phases["pre_analyze_s"] = round(time.perf_counter() - _t_an, 3)

    regime_info: Any = None
    try:
        from astrostack.pilot.regime import infer_regime

        regime_info = infer_regime(_first_header(frames), an or {})
    except Exception as exc:
        regime_info = {"error": f"{type(exc).__name__}: {exc}"}

    if plan is None:
        _report(progress_callback, "Planning decisions", 0.05)
        _t_pl = time.perf_counter()
        plan = plan_for(an, pinned=pinned, recommendation=recommendation,
                        rotation_decision=rotation_decision,
                        regime=regime_info if isinstance(regime_info, dict) and "error" not in regime_info else None)
        _phases["pre_plan_s"] = round(time.perf_counter() - _t_pl, 3)

    kwargs = to_stack_kwargs(plan)
    if tile_mb is not None:
        kwargs["tile_mb"] = int(tile_mb)
    calib_skipped: list[dict[str, str]] = []
    if calib:
        import sys as _sys_cal

        allowed = {"bias_path", "dark_path", "flat_path", "dark_optim",
                   "dark_bias_subtracted"}
        unknown = set(calib) - allowed
        if unknown:
            raise StackError(
                f"pilot.run: calibration keys the engine does not take: "
                f"{sorted(unknown)} — fix the caller, do not drop them")
        for k, v in calib.items():
            if k in {"bias_path", "dark_path", "flat_path"} and v is not None:
                cp = Path(v)
                try:
                    ok_cal = cp.is_file() and cp.stat().st_size > 0
                except OSError:
                    ok_cal = False
                if not ok_cal:
                    kind = k.removesuffix("_path")
                    calib_skipped.append({
                        "kind": kind,
                        "path": str(cp),
                        "reason": "missing_or_empty_file",
                    })
                    print(
                        f"astrostack: notice: calibration skipped ({kind}: "
                        f"missing_or_empty_file — {cp}; proceeding without {kind})",
                        file=_sys_cal.stderr,
                        flush=True,
                    )
                    continue
                kwargs[k] = cp
            else:
                kwargs[k] = v
    if wcs_header:
        kwargs["wcs_header"] = dict(wcs_header)

    if dry_run:
        return RunResult(plan=plan, master=out, audit=audit_path_for(out),
                         kwargs=kwargs, n_frames=len(frames), seconds=0.0,
                         engine_facts={"_dry_run": True})

    # AP-30 pre-flight disk check: fail loudly before touching pixels if
    # output or TEMP lacks space for master + cache + temp intermediates.
    from astrostack.pilot.estimate import check_disk_space as _check_disk_space

    _est_out_px = (
        int(_est.out_px)
        if isinstance(_est, object) and getattr(_est, "out_px", 0)
        else _session_pixels(frames)[1]
    )
    _check_disk_space(
        out,
        len(frames),
        _est_out_px,
        with_services=services is not None,
    )

    # Card 64 / M4a: the plan's quality_threshold reaches pixels — every
    # frame is scored with the SAME scorer the brain's scale comes from
    # (integration.pipeline.assess_image_quality) and frames below the
    # threshold are dropped BEFORE the engine sees the list.  An unmeasurable
    # score is KEPT and recorded (never silently dropped).  One extra read
    # per frame: the RAM path paid the same; AP-21's stream pass can fold it
    # into an existing traversal later (Đ4 note, card 64 §3).
    quality_gate_info = None
    _warm_needed = bool(plan.warm_fraction.value > 0)
    _best_ref_path: Path | None = None
    if plan.quality_threshold.value > 0:
        _report(progress_callback, "Quality gate", 0.07)
        _t_qg = time.perf_counter()
        import numpy as np
        from astropy.io import fits as _fits

        from astrostack.integration.pipeline import assess_image_quality

        _sat_trails: dict[int, dict[str, Any]] = {}
        _frame_shapes: dict[int, dict[str, Any]] = {}
        scored: list = quality_gate_scores(
            frames, an, out_cache=screening_cache, warm_needed=_warm_needed,
            out_trails=_sat_trails, out_shapes=_frame_shapes,
        )
        _phases["pre_quality_gate_s"] = round(time.perf_counter() - _t_qg, 3)
        _shape_list = [_frame_shapes.get(i) for i in range(len(frames))]
        _drop_reasons: dict[int, str] = {}
        keep = select_frames_by_quality(
            scored,
            float(plan.quality_threshold.value),
            shapes=_shape_list,
            out_reasons=_drop_reasons,
        )
        # AP-31(b) / card 139: every dropped frame says WHO dropped it —
        # "user pin" when the threshold itself is pinned, else the rule name.
        dropper = ("user pin" if "quality_threshold" in plan.pinned
                   else "rule:quality_threshold")
        dropped = [
            {
                "name": frames[i].name,
                "score": scored[i],
                "dropper": _drop_reasons.get(i, dropper),
                **(
                    {
                        "median_ab": round(float(_frame_shapes[i]["median_ab"]), 3),
                        "theta_coh": round(float(_frame_shapes[i]["theta_coh"]), 3),
                    }
                    if i in _frame_shapes and "median_ab" in _frame_shapes[i]
                    else {}
                ),
            }
            for i in range(len(frames)) if i not in set(keep)
        ]

        # AP-35a: zero-extra-read satellite trail policy — keep when N >= 12
        # (sigma-clip removes transient streak), auto-exclude only when N < 6.
        from astrostack.quality.satellite import apply_satellite_trail_policy

        _sat_policy = apply_satellite_trail_policy(
            [frames[i].name for i in keep],
            [bool((_sat_trails.get(i) or {}).get("has_satellite_trail", False)) for i in keep],
            n_total=len(frames),
        )
        if _sat_policy["excluded_indices"]:
            _exc_pos = set(_sat_policy["excluded_indices"])
            for pos in sorted(_exc_pos):
                orig_idx = keep[pos]
                dropped.append({
                    "name": frames[orig_idx].name,
                    "score": scored[orig_idx],
                    "dropper": "rule:satellite_trail",
                })
            keep = [keep[pos] for pos in range(len(keep)) if pos not in _exc_pos]

        # Pick temporal-midpoint best frame on auto-planned Alt-Az star sessions
        # (halves cumulative field rotation & increases overlap across the night).
        if _plan_was_auto and str(plan.registration_model.value) == "star" and len(keep) >= 12:
            lo_m = int(0.30 * len(keep))
            hi_m = max(lo_m + 1, int(0.70 * len(keep)))
            mid_pos = len(keep) // 2
            _cands = [
                (
                    float(scored[keep[p]]) if scored[keep[p]] is not None and math.isfinite(float(scored[keep[p]])) else -1.0,
                    -abs(p - mid_pos),
                    keep[p],
                )
                for p in range(lo_m, hi_m)
            ]
            if _cands:
                _best_idx = max(_cands)[2]
                _best_ref_path = frames[_best_idx]

        quality_gate_info = {
            "threshold": float(plan.quality_threshold.value),
            "scored": int(sum(1 for s in scored if s is not None)),
            "kept": len(keep),
            "dropped": dropped,
            "dropper_source": dropper,
            "satellite_trails": _sat_policy,
            "wind_rejected": int(sum(1 for r in _drop_reasons.values() if r == "rule:wind_elongation")),
        }
        frames = [frames[i] for i in keep]
        if not frames:
            raise StackError(
                "pilot.run: the quality gate dropped every frame "
                f"({len(dropped)} scored below {plan.quality_threshold.value}); "
                "lower the threshold — nothing to stack"
            )
    if _best_ref_path is not None and "reference_path" not in kwargs:
        kwargs["reference_path"] = str(_best_ref_path)

    # card 161c: only compute screening statistics for frames not already
    # populated by quality_gate_scores (e.g. the 10-frame analyze sample or
    # when quality_threshold == 0) — Chronos Đ4: never re-read 100 frames.
    if screening_cache is not None:
        _missing_screen = [str(f) for f in frames if Path(f) not in screening_cache]
        if _missing_screen:
            _t_sf = time.perf_counter()
            from concurrent.futures import ThreadPoolExecutor as _ThPool
            from functools import partial as _partial

            from astrostack.fits_stack import screening_stats_for_path

            with _ThPool(max_workers=min(10, max(2, len(_missing_screen)))) as _pool:
                for _k, _res in _pool.map(
                    _partial(screening_stats_for_path, want_warm=_warm_needed),
                    _missing_screen,
                ):
                    screening_cache[Path(_k)] = _res
            _phases["pre_screen_fill_s"] = round(time.perf_counter() - _t_sf, 3)

    # Card 70 / AP-24: the session's repeat-site warm/hot map — sites flagged
    # in >= 75 % of the frames at the same detector coordinate are thermal
    # (noise does not repeat; stars drift with the dither).  Auto-computed for
    # dithered CFA sessions with enough frames; a still session is refused by
    # the rule's own premise (stars would alias as warm sites).  This is a
    # dedicated second read of every frame (Chronos D4: fold into AP-21's
    # stream pass when that lands) — recorded either way, applied or not.
    import sys as _sys

    import numpy as _np

    warm_map = warm_site_map
    warm_map_info: dict | None = None
    if warm_map is not None and not _np.asarray(warm_map).any():
        warm_map = None  # an empty map has nothing to repair; keep the CPU/GPU
        # cosmetic fast paths alive (the site map forces the CPU reference)
    # Card 121 part 2: the engine builds the AP-24 map from the flags that
    # ride its screening read (the D4 fold).  This block is now ONLY the
    # caller's explicit override — the second full read of every frame is
    # gone.  ASTROSTACK_WARM_MAP_FOLD=0 makes the engine skip the map, in
    # which case this block is the legacy fallback (set the env and call
    # this with warm_site_map=None to reproduce the old route).
    import os as _os

    _fold_off = (
        _os.environ.get("ASTROSTACK_WARM_MAP_FOLD", "1").strip().lower()
        in {"0", "off", "false"}
    )
    if _fold_off and warm_map is None and len(frames) >= 4 and bool((analysis or {}).get("dithered")):
        try:
            from astrostack.cosmetic import warm_site_map_from_frames

            def _mosaic_of(p):
                from astropy.io import fits as _f
                with _f.open(p, memmap=False) as hd:
                    return _np.asarray(hd[0].data, dtype=np.float32)

            if _mosaic_of(frames[0]).ndim == 2:
                warm_map, warm_map_info = warm_site_map_from_frames(
                    frames, _mosaic_of)
                print(
                    f"astrostack: AP-24 repeat-site map: "
                    f"{warm_map_info['n_sites']} site(s) flagged in >= "
                    f"{warm_map_info['min_fraction']:.0%} of "
                    f"{warm_map_info['n_frames']} frames",
                    file=_sys.stderr, flush=True)
        except Exception as exc:
            # The map is an improvement, not a correctness gate: a probe
            # failure is LABELLED and the run proceeds without repairs.
            print(f"astrostack: notice: AP-24 warm map unavailable ({exc})",
                  file=_sys.stderr, flush=True)
            warm_map, warm_map_info = None, {"error": str(exc)}
    route = stack_route(plan)
    fused_eligible = False
    fused_blockers: list[str] = []
    engine_choice = str(plan.engine.value)
    if route == "stack_fits" and engine_choice in ("auto", "fused"):
        if bool(plan.drizzle.value):
            fused_blockers.append("drizzle=True")
        if bool(plan.cfa_split.value):
            fused_blockers.append("cfa_split=True")
        if str(plan.device.value) == "cpu":
            fused_blockers.append("device=cpu")
        if str(plan.registration_model.value) != "translation":
            fused_blockers.append(
                f"registration_model={plan.registration_model.value}"
            )
        if str(plan.combine.value) not in ("mean", "sigma-clip", "hybrid"):
            fused_blockers.append(f"combine={plan.combine.value}")
        if resume:
            fused_blockers.append("resume=True")
        if warm_map_info and int(warm_map_info.get("n_sites", 0) or 0) > 0:
            fused_blockers.append("AP-24 warm_site_map has repeat sites")
        if len(frames) < 2:
            fused_blockers.append("n_frames < 2")
        if not fused_blockers:
            from astropy.io import fits as _fits
            from astrostack import device as _device
            from astrostack.fits_io import detect_cfa_pattern as _detect_cfa

            hdr0 = _fits.getheader(frames[0])
            shape0 = (int(hdr0.get("NAXIS2", 0)), int(hdr0.get("NAXIS1", 0)))
            if _detect_cfa(hdr0, None, shape0) is None:
                fused_blockers.append("mono/non-Bayer input")
            elif engine_choice == "auto" and shape0[0] * shape0[1] < 2_000_000:
                fused_blockers.append("frame < 2 Mpx (tiled cost lower)")
            elif not _device.gpu_available():
                fused_blockers.append("CUDA unavailable")
        if not fused_blockers:
            fused_eligible = True
            route = "fused_gpu"
        elif engine_choice == "fused":
            raise StackError(
                "pilot.run: engine='fused' requested but ineligible: "
                + "; ".join(fused_blockers)
            )
        else:
            print(
                "astrostack: notice: pilot engine=auto using tiled ("
                + "; ".join(fused_blockers) + ")",
                file=_sys.stderr, flush=True,
            )

    _report(progress_callback, f"Stacking {len(frames)} frames "
                              f"({plan.combine.value if hasattr(plan.combine, 'value') else plan.combine})",
            0.10)
    t0 = time.perf_counter()
    if warm_map is not None and warm_map_info is not None:
        warm_map_info["applied"] = (route == "stack_fits")
        if route == "drizzle_v2":
            warm_map_info["why_not"] = (
                "stack_drizzle_v2 has no site-repair input yet (card 70)")
        elif route == "fused_gpu":
            warm_map_info["why_not"] = (
                "fused engine has 0 AP-24 repeat sites needed here")
    if route == "drizzle_v2":
        # Card 64 / M4b: the plan's drizzle_engine decision DISPATCHES — the
        # same v2 engine the CLI honours.  output_mode="rgb" matches the
        # pilot's master layout (3,H,W) and requires scale=1.0 (drizzle_rgb.py).
        from astrostack.stacking.drizzle_v2_stack import stack_drizzle_v2

        if resume:
            raise StackError(
                "pilot.run: resume is not implemented for the drizzle-v2 "
                "route; run without resume")
        stack_drizzle_v2(
            [str(f) for f in frames], out,
            scale=1.0, pixfrac=0.9,
            normalize=str(plan.normalize.value),
            bias_path=(calib or {}).get("bias_path"),
            dark_path=(calib or {}).get("dark_path"),
            flat_path=(calib or {}).get("flat_path"),
            dark_bias_subtracted=bool((calib or {}).get("dark_bias_subtracted")),
            output_mode="rgb",
            registration_model=str(plan.registration_model.value),
            equalize_cfa=bool(plan.equalize_cfa.value),
            device=str(plan.device.value),
            overwrite=overwrite,
        )
    elif route == "fused_gpu":
        from astrostack.stacking.fused_gpu import stack_fused_gpu

        _t_engine_start = time.perf_counter()
        _phases["pre_analysis_s"] = round(_t_engine_start - _t_run_start, 3)
        try:
            from astrostack.fits_io import io_read_stats as _irs

            _io_mark = _irs()
        except Exception:
            _io_mark = {"calls": 0, "seconds": 0.0, "bytes": 0}
        _comb_map = {"mean": "mean", "sigma-clip": "sigma", "hybrid": "hybrid"}
        stack_fused_gpu(
            [str(f) for f in frames], out,
            warm_fraction=float(plan.warm_fraction.value),
            bias_path=(calib or {}).get("bias_path"),
            dark_path=(calib or {}).get("dark_path"),
            flat_path=(calib or {}).get("flat_path"),
            dark_bias_subtracted=bool((calib or {}).get("dark_bias_subtracted")),
            combine=_comb_map[str(plan.combine.value)],
            normalize=str(plan.normalize.value),
            auto_exclude=bool(plan.auto_exclude.value),
            registration_model="translation",
            equalize_cfa=bool(plan.equalize_cfa.value),
            overwrite=overwrite,
            resume=resume,
        )
    else:
        from astrostack.fits_stack import stack_fits

        if (
            _est is not None
            and _est.streamed
            and _est.free_ram_bytes
            and tile_mb is None
            and "tile_mb" not in plan.pinned
        ):
            from astrostack.pilot.estimate import FREE_RAM_SHARE

            _max_tile_mb = max(
                16,
                min(
                    128,
                    int((_est.free_ram_bytes * FREE_RAM_SHARE) // (4 * 1024 * 1024)),
                ),
            )
            kwargs["tile_mb"] = min(
                int(kwargs.get("tile_mb") or _max_tile_mb), _max_tile_mb
            )

        _t_engine_start = time.perf_counter()
        _phases["pre_analysis_s"] = round(_t_engine_start - _t_run_start, 3)
        try:
            from astrostack.fits_io import io_read_stats as _irs

            _io_mark = _irs()
        except Exception:
            _io_mark = {"calls": 0, "seconds": 0.0, "bytes": 0}
        stack_fits(input_paths=[str(f) for f in frames], output_path=str(out),
                   screening_cache=screening_cache,
                   warm_site_map=warm_map,
                   overwrite=overwrite, resume=resume, **kwargs)
    seconds = time.perf_counter() - t0

    if not out.exists():
        raise StackError(
            f"pilot.run: stack_fits returned without writing {out} — loud "
            "failure, and no fallback to the RAM pipeline (card 51 §5 risk "
            "'two sources of truth')")

    facts = _engine_facts(out)
    if homogeneity_info is not None:
        facts["input_homogeneity"] = homogeneity_info
    if filter_mix_info is not None:
        facts["filter_mix"] = filter_mix_info
    all_calib_skipped = list(pre_calib_skipped) + list(calib_skipped)
    if all_calib_skipped:
        facts["calib_skipped"] = all_calib_skipped
        _dark_skip = next((s for s in all_calib_skipped if s.get("kind") == "dark"), None)
        if _dark_skip is not None:
            try:
                from astropy.io import fits as _fits

                _fits.setval(
                    out,
                    "DARKSKIP",
                    value=str(_dark_skip.get("reason", "skipped"))[:68],
                    comment="AP-30 stack-without-dark provenance",
                )
            except Exception:
                pass
    if unpack_info.get("compressed"):
        facts["unpack_cache"] = dict(unpack_info)
    if _est is not None and _est.streamed:
        facts["streamed"] = True
    if stage_trace is not None:
        # The stage view (card 136): what the engine master looks like
        # before any service touches it.  A debug surface only — the
        # trace is opt-in and never changes a pixel.
        try:
            import numpy as _np
            from astropy.io import fits as _fits

            stage_trace.stage(
                "master",
                _np.asarray(_fits.getdata(out, memmap=False), dtype=_np.float32),
                seconds=seconds,
                note=str(facts.get("STACKMTH")),
            )
        except Exception:
            pass
    _report(progress_callback, "Reading engine provenance from the master header", 0.97)
    services_result = None
    engine_fwhm = None
    if services is not None:
        from astrostack.integration.services import apply_services

        _report(progress_callback, "Post-stack services", 0.98)
        # Card 77: the fwhm_regression anchor is the STACK's own output
        # ("stacking must not widen stars").  PSF-modifying master services
        # legitimately change the measured PSF afterwards — measured: the
        # local_bayes estimator service (gain 2.0) reads 4.23 px where the
        # engine master reads 3.46 px on the same stack, which made the
        # check refuse every run once that service landed.  The anchor is
        # captured here, before any service rewrites the master.
        try:
            import numpy as _np
            from astropy.io import fits as _fits

            from astrostack.qc.self_check import (
                measure_master_evidence as _mfe,
            )

            engine_fwhm = _mfe(
                _np.asarray(_fits.getdata(out), dtype=_np.float32)
            ).fwhm_px
        except Exception:
            engine_fwhm = None
        _t_post_start = time.perf_counter()
        _phases["engine_s"] = round(_t_post_start - _t_engine_start, 3)
        try:
            from astrostack.fits_io import io_read_stats as _irs

            _io_eng = _irs()
            _io_by_phase = {
                "pre": {k: _io_mark.get(k, 0) for k in ("calls", "bytes")},
                "engine": {k: _io_eng.get(k, 0) - _io_mark.get(k, 0)
                           for k in ("calls", "bytes")},
            }
        except Exception:
            _io_by_phase = {}
        _svc_in = services
        if (
            isinstance(regime_info, dict)
            and "error" not in regime_info
            and getattr(services, "scene_regime_info", None) is None
        ):
            from dataclasses import replace as _dc_replace_svc

            _svc_in = _dc_replace_svc(services, scene_regime_info=dict(regime_info))
        services_result = apply_services(out, _svc_in,
                                         stage_trace=stage_trace)
    if on_self_check not in ("raise", "record"):
        raise ValueError(
            "on_self_check must be 'raise' or 'record', got " + repr(on_self_check))
    self_check_info = None
    if not dry_run:
        # Card 67 / AP-8: end-of-chain self-check on the FINAL artifact (the
        # finish chain's output when it ran).  One measurement pass — a Chronos
        # D4 fold-in candidate like the quality gate's scoring pass.
        import sys

        import numpy as np
        from astropy.io import fits

        from astrostack.qc.self_check import (
            SelfCheckVerdict,
            measure_master_evidence,
            self_check as _run_self_check,
            stamp_self_check,
        )
        final_path = out
        if services_result is not None and getattr(services_result, "finish_path", None):
            final_path = services_result.finish_path
        # Card 70: the LINEAR master gets the full check (its metrics have the
        # linear contract); a post-processed artifact (auto-finish runs BE +
        # neutralise + SCNR + chroma flatten) gets the state-robust subset
        # only — on a real Helix finish artifact the beauty detector finds 0
        # of the visibly-present stars and delta_E reads 78 on a 0.033-ADU
        # pedestal.  The degenerate-content check there still catches the
        # all-zero artifact this self-check caught on day one.
        session_fwhm = None
        if analysis:
            try:
                session_fwhm = float(analysis.get("median_fwhm") or 0.0) or None
            except (TypeError, ValueError):
                session_fwhm = None
        # card 156 (user): the regression check used TWO estimators -- the
        # master's fwhm from measure_master_evidence (beauty basis) against
        # the session median from the analyzer (star-detection basis).  On
        # M45 those disagree 1.21x on the SAME frames (3.45 vs 2.86 px),
        # which is what pushed master/session to 1.227 at 20 frames and
        # tripped the 1.30 gate at 3 frames (3.56 vs 2.57).  The measured
        # reality in ONE basis (both sides beauty): 1.03-1.07 across
        # N = 3/5/10/20 -- the master fwhm is constant in N (3.55-3.60), so
        # this is NOT small-sample noise; the widening floor is the
        # debayer/warp interpolation (~0.9 px in quadrature).  The session
        # median is therefore re-measured in the BEAUTY basis from up to 3
        # frames, so both sides of the ratio are one estimator.
        if frames:
            try:
                from astrostack.qc.beauty_metrics import measure_master as _mb

                _basis = []
                for _fp in frames[:3]:
                    _img = np.asarray(fits.getdata(_fp), dtype=np.float32)
                    if _img.ndim == 3:
                        _img = _img[0]
                    _basis.append(_mb(_img, pattern=None, exposure_s=1.0,
                                      ceiling=None).fwhm_px)
                if _basis:
                    session_fwhm = float(np.median(_basis))
            except Exception:
                pass
        master_ev = measure_master_evidence(
            np.asarray(fits.getdata(out), dtype=np.float32),
            session_fwhm_px=session_fwhm,
        )
        measured_fwhm_px = master_ev.fwhm_px
        if engine_fwhm is not None:
            # anchor the regression check on the stack's own output (card 77)
            import dataclasses

            master_ev = dataclasses.replace(master_ev, fwhm_px=engine_fwhm)
        verdict = _run_self_check(master_ev)
        reasons = list(verdict.reasons)
        warnings = list(verdict.warnings)
        measured = dict(verdict.measured)
        # card 148 (user audit 2026-11-24): the dict used to carry the ENGINE
        # anchor as fwhm_px beside the post-service n_stars -- two times in
        # one table with no label.  Both are now named; the check still reads
        # fwhm_px (card 77's contract).
        measured["fwhm_px_basis"] = (
            "engine anchor (card 77)" if engine_fwhm is not None
            else "post-service measurement")
        measured["fwhm_px_measured"] = (
            float(measured_fwhm_px) if measured_fwhm_px is not None else None)
        if final_path != out:
            art_ev = measure_master_evidence(
                np.asarray(fits.getdata(final_path), dtype=np.float32),
                # Card 95: the finish artifact's verdict reads only the
                # state-robust subset (card 70) — measure exactly that
                # (the full beauty pass cost 8.4 s on a stretched
                # artifact and fed nothing the verdict reads).
                state_only=True,
            )
            art_verdict = _run_self_check(art_ev, state_only=True)
            reasons += [f"finish_artifact: {r}" for r in art_verdict.reasons]
            warnings += [f"finish_artifact: {w}" for w in art_verdict.warnings]
            measured["finish_artifact"] = art_verdict.measured
        verdict = SelfCheckVerdict(
            ok=not reasons, reasons=tuple(reasons), warnings=tuple(warnings),
            measured=measured)
        try:
            stamp_self_check(out, verdict)  # the science artifact says too
            if final_path != out:
                stamp_self_check(final_path, verdict)
        except Exception as exc:  # the verdict survives the stamp failure
            print(f"astrostack: notice: SELFCHK stamp failed ({exc})",
                  file=sys.stderr, flush=True)
        self_check_info = {
            "ok": verdict.ok,
            "reasons": list(verdict.reasons),
            "warnings": list(verdict.warnings),
            "measured": verdict.measured,
        }

    # AP-20 M3 + M4: post-run verification using the already-computed
    # self_check_info (zero extra measure_master_evidence calls on happy path),
    # with bounded retry (MAX_RETRIES=1, cap 2, never overrides user pin).
    retry_history: list[dict[str, Any]] = []
    retry_stopped_reason: str | None = None
    _m4_cap = max(0, min(2, int(max_retries)))
    _tried_actions: set[str] = set()

    def _pick_remediation(cur_plan: Plan, failed_axes: tuple[str, ...]):
        candidates: list[tuple[str, str, str, Any, str]] = []
        axes = set(failed_axes)
        if axes & {"fwhm_widened", "reg_degraded", "low_peak_sky"}:
            if cur_plan.registration_model.value != "star":
                candidates.append((
                    "switch_reg_star", "registration_model", "registration_model",
                    "star", "M4 retry: switch registration_model to 'star'",
                ))
        if axes & {"excess_drop", "low_n_stars", "low_n_stacked", "self_check"}:
            if float(cur_plan.quality_threshold.value) > 0.0:
                candidates.append((
                    "relax_quality_threshold", "quality_threshold", "quality_threshold",
                    0.0, "M4 retry: relax quality_threshold to 0.0",
                ))
        if "delta_e_sky_high" in axes:
            if not cur_plan.equalize_cfa.value and not cur_plan.cfa_split.value:
                candidates.append((
                    "enable_equalize_cfa", "equalize_cfa", "equalize_cfa",
                    True, "M4 retry: enable equalize_cfa",
                ))
        for cand in candidates:
            akey, pin_name, _attr, _val, _why = cand
            if akey in _tried_actions:
                continue
            if pin_name in cur_plan.pinned:
                return None, "retry_blocked_by_pin"
            return cand, None
        return None, "no_remediation_available"

    if (
        self_check_info is not None
        and _m4_cap > 0
        and isinstance(regime_info, dict)
        and "error" not in regime_info
    ):
        from astrostack.pilot.regime import verify_regime_outcome

        for _attempt in range(_m4_cap + 1):
            _m3_v = verify_regime_outcome(regime_info, None, self_check_info)
            if _m3_v.ok:
                break
            if _attempt >= _m4_cap:
                retry_stopped_reason = "max_retries_reached"
                break
            cand, stop_rsn = _pick_remediation(plan, _m3_v.failed_axes)
            if cand is None:
                retry_stopped_reason = stop_rsn
                break
            akey, _pin, attr, new_val, why = cand
            _tried_actions.add(akey)
            from dataclasses import replace as _dc_replace
            from astrostack.pilot.plan import EngineChoice as _EC

            plan = _dc_replace(
                plan,
                **{attr: _EC(new_val, why, "AP-20 M4 bounded retry", "m4_retry")},
            )
            kwargs = to_stack_kwargs(plan)
            if tile_mb is not None:
                kwargs["tile_mb"] = int(tile_mb)
            if _best_ref_path is not None and "reference_path" not in kwargs:
                kwargs["reference_path"] = str(_best_ref_path)
            from astrostack.fits_stack import stack_fits as _sf_m4

            _sf_m4(
                input_paths=[str(f) for f in frames],
                output_path=str(out),
                screening_cache=screening_cache,
                warm_site_map=warm_map,
                overwrite=True,
                resume=False,
                **kwargs,
            )
            facts = _engine_facts(out)
            if filter_mix_info is not None:
                facts["filter_mix"] = filter_mix_info
            if all_calib_skipped:
                facts["calib_skipped"] = all_calib_skipped
            if unpack_info.get("compressed"):
                facts["unpack_cache"] = dict(unpack_info)
            retry_history.append({
                "attempt": _attempt + 1,
                "failed_axes": list(_m3_v.failed_axes),
                "action": akey,
                "new_value": new_val,
            })
            _ev_r = measure_master_evidence(
                np.asarray(fits.getdata(out), dtype=np.float32),
                session_fwhm_px=session_fwhm,
            )
            _v_r = _run_self_check(_ev_r)
            self_check_info = {
                "ok": _v_r.ok,
                "reasons": list(_v_r.reasons),
                "warnings": list(_v_r.warnings),
                "measured": _v_r.measured,
            }

    if retry_history:
        facts["retry_history"] = retry_history
    if retry_stopped_reason is not None:
        facts["retry_stopped_reason"] = retry_stopped_reason
    # AP-31(a) / card 140: what actually happened is compared against the
    # promise, and the counted sample teaches the NEXT estimate (runs under
    # 5 s / failed never count — card 95 §6.1).  The history write cannot
    # fail the run: a named token lands in the audit instead.
    actuals_info: Any = None
    history_note = "not-recorded"
    try:
        if _est is not None and "_dry_run" not in facts:
            from astrostack.pilot.estimate import peak_ram_mb as _peak

            master_disk = out.stat().st_size if out.exists() else None
            peak = _peak()
            disk_mb = (None if master_disk is None else master_disk / 1e6)
            from astrostack.fits_io import io_read_stats as _io_read

            _io = _io_read()
            actuals_info = {
                "wall_s": round(float(seconds), 2),
                # AP-29 (card 157): non-overlapping phase split of the wall.
                "phase_wall_s": dict(_phases),
                "post_stack_s": round(time.perf_counter() - _t_post_start, 3),
                # card 158 (user): how many times the engine REALLY read a
                # FITS file (the hidden repeated-reads question under
                # streamed=true).
                "io_read_calls": _io.get("calls"),
                "io_read_s": round(float(_io.get("seconds") or 0.0), 3),
                "io_read_mb": round(float(_io.get("bytes") or 0) / 1e6, 1),
                "header_opens": _io.get("header_opens"),
                "header_hits": _io.get("header_hits"),
                "io_read_contract": "seconds=CUMULATIVE THREAD-TIME (pool overlap), not wall (card 159)",
                "io_read_by_phase": _io_by_phase,
                # card 160: the post-stack service split (from ServiceResult)
                "post_phase_s": dict(getattr(services_result, "phase_wall_s", {})
                                     or {}),
                "run_total_s": round(time.perf_counter() - _t_run_start, 3),
                "predicted_wall_s": round(float(_est.wall_s), 2),
                "error_pct": (round(100.0 * (seconds - _est.wall_s)
                                    / _est.wall_s, 1)
                              if _est.wall_s > 0 else None),
                "peak_ram_mb": peak,
                "master_disk_mb": disk_mb,
            }
            if seconds >= 5.0 and _hist is not None:
                sample = RunSample(
                    # the PREDICTION's basis, not the post-gate count:
                    # predicted/actual must describe the same run
                    n_frames=_est.n_frames, frame_px=_est.frame_px,
                    out_px=_est.out_px,
                    predicted_wall_s=float(_est.wall_s),
                    actual_wall_s=float(seconds), ok=True,
                    actual_ram_mb=peak, actual_disk_mb=disk_mb)
                history_note = save_history(_hist.record(sample))
            else:
                # card 95 §6.1: runs under 5 s never teach the machine
                history_note = "not-counted(<5s)"
            actuals_info["history"] = history_note
    except Exception as exc:
        history_note = f"HISTORY-SKIP({type(exc).__name__})"
        actuals_info = {"error": history_note}

    # AP-20 M1 / card 141: post-run outcome for the corpus — the sky-glow and
    # FPN axes are unknown pre-run and get their values HERE from the
    # measurements the chain already made (self-check block + warm-site map).
    # card 154 (user): the regime's dither axis must carry the MEASURED
    # shifts from the engine's REG transforms, not just the header claim
    # ("header-claim:no" on a session whose frames jump 78 px).
    if isinstance(regime_info, dict) and "error" not in regime_info:
        try:
            from astrostack.integration.services import (
                registration_shifts_from_history as _shifts,
            )

            from astropy.io import fits as _fits

            shifts = _shifts(_fits.getheader(out))
            if shifts:
                regime_info["dither"] = (
                    f"measured:dx{shifts['dx_px']}dy{shifts['dy_px']}px")
                regime_info["dither_source"] = (
                    f"engine REG maps ({shifts['n']} frames)")
        except Exception:
            pass

    outcome_info: Any = None
    try:
        from astrostack.pilot.regime import fold_outcome

        outcome_info = fold_outcome(regime_info, facts, self_check_info,
                                    warm_map_info, quality_gate_info)
    except Exception as exc:
        outcome_info = {"error": f"{type(exc).__name__}: {exc}"}

    # card 154 (user): decided != applied means the audit must follow the
    # SERVICES that actually ran (S31).  The plan labels `colour` (the Gaia
    # WB / PCC) and `finish` (the auto-finish chain) used to report
    # applied=false even when both ran.
    plan_audit = _plan_dict(plan)
    if route == "fused_gpu":
        plan_audit["engine"]["applied"] = True
        plan_audit["engine"]["applied_by"] = (
            "stack_fused_gpu (Pha 2 / card 49 / AP-12)"
        )
    if services_result is not None:
        ran = set(getattr(services_result, "applied", []) or [])
        if "auto_finish" in ran or getattr(services_result, "finish_path", None):
            plan_audit["finish"]["applied"] = True
            plan_audit["finish"]["applied_by"] = (
                "auto_finish service (finish artifact written)")
        if "color_calibrate" in ran:
            plan_audit["colour"]["applied"] = True
            plan_audit["colour"]["applied_by"] = "color_calibrate service"
        _fp = getattr(services_result, "finish_path", None)
        if _fp:
            try:
                from astropy.io import fits as _fits

                if int(_fits.getheader(_fp).get("WBSTARS") or 0) > 0:
                    plan_audit["colour"]["applied"] = True
                    plan_audit["colour"]["applied_by"] = (
                        "Gaia WB (guided pass, WBSTARS>0)")
            except Exception:
                pass
        _sc = getattr(services_result, "scene_classification", None)
        if isinstance(_sc, dict) and _sc.get("scene_class"):
            plan_audit["scene_regime"] = {
                "value": _sc.get("scene_class"),
                "raw_class": _sc.get("raw_class"),
                "confidence": _sc.get("confidence"),
                "d_ood": _sc.get("d_ood"),
                "decided_by": _sc.get("nafnet_decided_by") or _sc.get("decided_by"),
                "applied": bool(_sc.get("nafnet_applied")),
                "nafnet_selected": bool(_sc.get("nafnet_selected")),
                "wavelet_hdr_engaged": bool(_sc.get("wavelet_hdr_engaged", False)),
                "model_version": _sc.get("model_version"),
            }
            if not dry_run and "error" not in _sc:
                try:
                    from astropy.io import fits as _fits_ap40

                    with _fits_ap40.open(out, mode="update", memmap=False) as _hd_ap40:
                        _hd_ap40[0].header["AP40CLS"] = (
                            str(_sc["scene_class"])[:68],
                            "AP-40 scene regime classification",
                        )
                        _hd_ap40[0].header["AP40CONF"] = (
                            round(float(_sc.get("confidence") or 0.0), 4),
                            "AP-40 calibrated top-class probability",
                        )
                        _hd_ap40[0].header["AP40MOD"] = (
                            str(_sc.get("model_version") or "ap40_mlp16_v1")[:68],
                            "AP-40 scene classifier model version",
                        )
                        _hd_ap40.flush()
                except Exception:
                    pass

        _ap41 = getattr(services_result, "spatial_deconv", None)
        if isinstance(_ap41, dict) and _ap41.get("ap41_mode"):
            plan_audit["spatial_deconv"] = {
                "value": _ap41.get("ap41_mode"),
                "backend": _ap41.get("backend"),
                "psf_mode": _ap41.get("psf_mode"),
                "skip_reason": _ap41.get("skip_reason"),
                "fwhm_in_center": _ap41.get("fwhm_in_center"),
                "fwhm_in_corners": _ap41.get("fwhm_in_corners"),
                "ab_in_corners": _ap41.get("ab_in_corners"),
                "fwhm_out_center": _ap41.get("fwhm_out_center"),
                "fwhm_out_corners": _ap41.get("fwhm_out_corners"),
                "ab_out_corners": _ap41.get("ab_out_corners"),
                "ab_reduction_pct": _ap41.get("ab_reduction_pct"),
                "elapsed_s": _ap41.get("elapsed_s"),
                "psf_s": _ap41.get("psf_s"),
                "prep_s": _ap41.get("prep_s"),
                "ola_s": _ap41.get("ola_s"),
                "measure_after_s": _ap41.get("measure_after_s"),
                "peak_vram_mb": _ap41.get("peak_vram_mb"),
                "fallback_reason": _ap41.get("fallback_reason"),
                "decided_by": _ap41.get("decided_by"),
                "selected": bool(_ap41.get("selected")),
                "applied": bool(_ap41.get("applied")),
            }

    left_out_by = _collect_left_out_by(quality_gate_info, frames, out)
    _sc_lo = getattr(services_result, "scene_classification", None)
    if (
        isinstance(_sc_lo, dict)
        and _sc_lo.get("nafnet_selected")
        and not _sc_lo.get("nafnet_applied")
    ):
        left_out_by.append({
            "stage": "nafnet_starless",
            "reason": "selected_not_applied",
            "decided_by": _sc_lo.get("nafnet_decided_by") or _sc_lo.get("decided_by"),
            "left_out_by": "services:nafnet_skipped_or_unavailable",
        })
    _ap41_lo = getattr(services_result, "spatial_deconv", None)
    if (
        isinstance(_ap41_lo, dict)
        and _ap41_lo.get("selected")
        and not _ap41_lo.get("applied")
    ):
        left_out_by.append({
            "stage": "spatial_deconv",
            "reason": str(_ap41_lo.get("skip_reason") or "selected_not_applied"),
            "decided_by": _ap41_lo.get("decided_by"),
            "left_out_by": f"services:{_ap41_lo.get('ap41_mode', 'SKIP')}",
        })
    res = RunResult(plan=plan, master=out, audit=audit_path_for(out),
                    kwargs=kwargs, n_frames=len(frames), seconds=seconds,
                    engine_facts=facts, services=services_result,
                    route=route, quality_gate=quality_gate_info,
                    self_check=self_check_info,
                    warm_sites=warm_map_info,
                    estimate=estimate_info, actuals=actuals_info,
                    regime=regime_info, outcome=outcome_info,
                    plan_audit=plan_audit,
                    left_out_by=left_out_by)
    audit_path_for(out).write_text(json.dumps(res.as_dict(), indent=1,
                                              ensure_ascii=False), encoding="utf-8")
    if self_check_info is not None and not self_check_info["ok"] \
            and on_self_check == "raise":
        raise StackError(
            "pilot.run: self-check REFUSED the output ("
            + "; ".join(self_check_info["reasons"])
            + f"); master kept at {final_path} for inspection "
            "(on_self_check='record' keeps the RunResult instead)")
    _report(progress_callback, res.summary(), 1.0)
    return res
