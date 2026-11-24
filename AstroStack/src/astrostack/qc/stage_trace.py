"""Per-stage image trace (card 136).

The user's 2026-11-23 request: "test từng giai đoạn để biết ảnh đi qua
bước nào bị lỗi thì còn nhận dạng mà sửa ngay" — every pipeline stage
records what the image looks like AFTER it, so a defect is attributed to
the stage that produced it instead of guessed at from the final file.

The trace is a diagnostic VIEW, never a new measurement definition
(F52's spirit): the numbers are the same expressions the self-check's
state path uses — :func:`beauty_metrics.robust_sky` (finite median,
1.4826·MAD, NaN share), ``sat_fraction = mean(finite >= ceiling)`` and
``content_range = p99.9 - p0.1`` over the finite samples — plus the
per-channel sky ratios (the AP-18 colour view) and the wall seconds the
caller reports.

Output: ``<base>.stages.jsonl`` (one record per stage, machine-readable)
and ``<base>.stages.md`` (a human table with the per-stage deltas — the
"which step did this" view).  Optional JPEG snapshots per stage go to
``<base>.stages/`` via the PREVIEW contract (F53: preview pixels only).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from astrostack.qc.beauty_metrics import robust_sky


@dataclass(frozen=True)
class StageRecord:
    """One pipeline stage's snapshot of the image state."""

    stage: str
    index: int
    seconds: float | None
    metrics: dict = field(default_factory=dict)
    snapshot: str | None = None
    note: str | None = None


def image_state_metrics(image, *, ceiling: float | None = None) -> dict:
    """The light diagnostic set of an image state (same formulas as the
    self-check's state path — see the module docstring)."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        rgb = np.stack([arr] * 3, axis=-1)
        plane = arr
    elif arr.ndim == 3 and arr.shape[-1] == 3:
        rgb = arr
        plane = arr.mean(axis=2)
    elif arr.ndim == 3 and arr.shape[0] == 3:
        rgb = np.transpose(arr, (1, 2, 0))
        plane = rgb.mean(axis=2)
    else:
        raise ValueError(f"stage_trace: unsupported image shape {arr.shape}")

    sky = robust_sky(plane)
    finite = plane[np.isfinite(plane)]
    sat_fraction = (
        float(np.mean(finite >= float(ceiling)))
        if (ceiling is not None and finite.size) else 0.0
    )
    content_range = (
        float(np.percentile(finite, 99.9) - np.percentile(finite, 0.1))
        if finite.size else 0.0
    )
    with np.errstate(all="ignore"):
        ratios = {}
        g = float(np.median(rgb[:, :, 1][np.isfinite(rgb[:, :, 1])]))
        if np.isfinite(g) and g != 0.0:
            for name, ch in (("r_over_g", 0), ("b_over_g", 2)):
                v = rgb[:, :, ch][np.isfinite(rgb[:, :, ch])]
                ratios[name] = (
                    float(np.median(v)) / g if v.size else float("nan")
                )
    return {
        "sky_level": float(sky.median),
        "sky_sigma": float(sky.sigma),
        "nan_fraction": float(sky.nan_fraction),
        "sat_fraction": float(sat_fraction),
        "content_range": float(content_range),
        **ratios,
    }


class StageTrace:
    """Records the image state after every pipeline stage.

    ``base`` is the output path the run writes (the trace files take its
    stem: ``<base>.stages.jsonl`` / ``<base>.stages.md``); snapshots are
    optional JPEGs under ``<base>.stages/`` (the PREVIEW contract, F53 —
    never a FITS).
    """

    def __init__(self, base: Path, *, snapshots: bool = True,
                 jpeg_quality: int = 90) -> None:
        self.base = Path(base)
        self.snapshots = bool(snapshots)
        self.jpeg_quality = int(jpeg_quality)
        self.records: list[StageRecord] = []
        self._t0 = time.perf_counter()

    # -- recording ---------------------------------------------------

    def stage(self, name: str, image, *, seconds: float | None = None,
              note: str | None = None) -> StageRecord:
        metrics = image_state_metrics(image)
        snapshot = self._snapshot(name, image) if self.snapshots else None
        rec = StageRecord(
            stage=name,
            index=len(self.records),
            seconds=None if seconds is None else float(seconds),
            metrics=metrics,
            snapshot=snapshot,
            note=note,
        )
        self.records.append(rec)
        return rec

    def _snapshot(self, name: str, image) -> str | None:
        try:
            from astrostack.export import save_jpg_preview

            folder = self.base.with_suffix("").with_name(
                self.base.stem + ".stages")
            folder.mkdir(parents=True, exist_ok=True)
            out = folder / f"{len(self.records):02d}_{name}.jpg"
            arr = np.asarray(image)
            work = np.transpose(arr, (1, 2, 0)) if (
                arr.ndim == 3 and arr.shape[0] == 3) else arr
            save_jpg_preview(np.nan_to_num(work.astype(np.float32)),
                             out, quality=self.jpeg_quality)
            return str(out)
        except Exception:
            return None      # a trace must never fail the run

    # -- output ------------------------------------------------------

    def finish(self) -> dict:
        """Write the JSONL + the human table; return the summary dict."""
        jsonl = self.base.with_suffix(".stages.jsonl")
        md = self.base.with_suffix(".stages.md")
        with open(jsonl, "w", encoding="utf-8") as fh:
            for rec in self.records:
                fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        md.write_text(self._markdown(), encoding="utf-8")
        return {
            "jsonl": str(jsonl),
            "md": str(md),
            "stages": [r.stage for r in self.records],
            "total_seconds": float(time.perf_counter() - self._t0),
        }

    def _markdown(self) -> str:
        lines = [
            "# Stage trace",
            "",
            "| # | stage | s | sky | Δsky | nan | sat | content | Δcontent "
            "| R/G | B/G | note |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        prev = None
        for rec in self.records:
            m = rec.metrics
            d_sky = d_content = ""
            if prev is not None:
                d_sky = f"{m['sky_level'] - prev['sky_level']:+.4g}"
                d_content = f"{m['content_range'] - prev['content_range']:+.4g}"
            lines.append(
                "| {i} | {name} | {sec} | {sky:.4g} | {dsky} | {nan:.2e} "
                "| {sat:.2e} | {content:.4g} | {dcontent} | {rg:.4f} "
                "| {bg:.4f} | {note} |".format(
                    i=rec.index,
                    name=rec.stage,
                    sec="—" if rec.seconds is None else f"{rec.seconds:.2f}",
                    sky=m.get("sky_level", float("nan")),
                    dsky=d_sky,
                    nan=m.get("nan_fraction", float("nan")),
                    sat=m.get("sat_fraction", float("nan")),
                    content=m.get("content_range", float("nan")),
                    dcontent=d_content,
                    rg=m.get("r_over_g", float("nan")),
                    bg=m.get("b_over_g", float("nan")),
                    note=rec.note or "",
                )
            )
            prev = m
        lines += [
            "",
            "Deltas are against the previous stage: a jump in Δcontent or "
            "Δsky names the step that changed the image.",
            "",
        ]
        return "\n".join(lines)