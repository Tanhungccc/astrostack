# Card 136 — the per-stage image trace (the flow tooling): which step
# changed the image

Date: 2026-11-23 · Status: **landed** · Lane: the flow tooling (the
user's request: "làm xong mấy cái quản lí, flow… rồi mình test từng
giai đoạn để biết ảnh đi qua bước nào bị lỗi thì còn nhận dạng mà sửa
ngay").

## 1. What it is

`astrostack process <dir> -o out.fits --stage-trace` writes:

- `out.stages.jsonl` — one record per pipeline stage (name, seconds,
  metrics, snapshot path, the chain tag);
- `out.stages.md` — the human table with **per-stage deltas** (Δsky,
  Δcontent) — the column that NAMES the step that changed the image;
- `out.stages/NN_<stage>.jpg` — snapshots under the PREVIEW contract
  (F53: preview pixels only, never a FITS).

The stages: `master` (the engine output, with the stack seconds) →
`background_extract` → `denoise` → `guided` → `neutralize` → `scnr` →
`chroma_flatten` → `finish`.  Recorded in `run_auto_finish` and
`pilot.run` behind an optional `stage_trace=` (opt-in; a trace that
fails to write a snapshot records `None` and the run continues).

## 2. The measurements are the self-check's, not new ones (F52)

`image_state_metrics` = the same expressions the self-check's state
path uses — `beauty_metrics.robust_sky` (finite median, 1.4826·MAD, NaN
share), `sat_fraction = mean(finite >= ceiling)`,
`content_range = p99.9 - p0.1` — plus the per-channel sky ratios (the
AP-18 colour view).  A diagnostic VIEW of existing definitions, never a
new metric.

## 3. The 0-knob door keeps its contract

`test_process_exposes_no_processing_knobs` now separates the two sets:
the PROCESSING set must stay exactly `{input_dir, output, quiet}` and
diagnostics are allowed only by name (`stage_trace`) — a pixel-neutral
flag cannot become a tuning knob by accident.

## 4. First real run (20-frame Helix LP) — and what it shows

| # | stage | s | sky | Δsky | content | Δcontent | R/G |
|---|---|---|---|---|---|---|---|
| 0 | master | 19.65 | 1202 | | 64.82 | | 1.0005 |
| 1 | background_extract | | 1200 | −2.82 | 55.37 | −9.45 | 0.9999 |
| 2 | denoise | | 1200 | 0 | 55.37 | 0 | 0.9999 |
| 3 | guided | | 1193 | −7.01 | 64.12 | +8.74 | 0.9876 |
| 4 | neutralize | | 0.56 | −1192 | 45.17 | −18.94 | 1.5412 |
| 5 | scnr | | 0.47 | −0.09 | 44.09 | −1.08 | 3.0938 |
| 6 | chroma_flatten | | 0.44 | −0.03 | 44.13 | +0.03 | 3.0849 |
| 7 | finish | | 0.44 | 0 | 44.13 | 0 | 3.0849 |

Read: the BE removes 9.5 of content range (the sky structure), the
guided pass adds it back (the WB/guided), the neutralise removes the
1200-ADU pedestal (the −1192 is expected), and the last two steps are
chroma-level ops.  A defect appearing at a step now has a row naming
it.  Master parity with the trace ON: **0.000000 ADU / 0 px**.

Suite: 2110 passed / 0 failed (6 new pins: the metric formulas vs the
self-check's, the layout agreement, the JSONL/MD/snapshot output, the
never-fail-the-run rule, snapshots-off, and the chain wiring).
