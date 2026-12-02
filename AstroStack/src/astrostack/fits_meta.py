"""AP-34: Photometric FITS timing (`DATE-AVG`/`MJD-AVG`), gap-aware session splitting,
and uninterpolated CFA photometry channel extraction (`CFA_L`/`CFA_G`).

Algorithms (clean-room synthesis anchored to FITS timing conventions):
  1. Three FITS header timing conventions:
     - ``DATE-OBS`` + ``DATE-EXP``: ``DATE-OBS`` is exposure start; ``DATE-EXP``
       is diagnostic (warn if ``|(DATE-EXP - DATE-OBS) - EXPTIME| > max(1.0, 0.01*EXPTIME)``);
       true end = ``DATE-OBS + EXPTIME``.
     - ``DATE-OBS`` + ``DATE-END`` (no ``DATE-EXP``): ``DATE-END`` is exposure end.
     - Legacy ``DATE-OBS`` alone: ``DATE-OBS`` is exposure end; start = ``end - EXPTIME``.
  2. Exposure-weighted photometric midpoint:
     ``t_avg = sum_i (t_mid_i * exp_i) / sum_i exp_i``,
     ``MJD-AVG = t_avg / 86400.0 + 40587.0``, and ``EXPTIME = sum_i exp_i`` (gaps excluded).
  3. Gap-aware splitting: consecutive frame midpoint intervals
     ``dt_i > gap_multiplier * median(cadences)`` (default 3.0x) delimit sub-sessions.
  4. Uninterpolated CFA photometry split (`CFA_L`, `CFA_G`, `CFA_R`, `CFA_B`):
     replicates each measured Bayer sample / mean onto its 2x2 super-pixel block at
     native ``(H, W)`` dimensions without bilinear/VNG interpolation.

CPU acceleration: optional PyO3 native extension ``astrostack_core_rs.fits_meta``
(disabled safely via ``ASTROSTACK_DISABLE_RUST=1`` or automatic Python fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import os
import statistics
from typing import Any, Mapping, Sequence

import numpy as np

from astrostack.errors import StackError

log = logging.getLogger(__name__)

DEFAULT_EXPTIME_S = 10.0
TIMING_TOLERANCE_S = 1.0
GAP_MULTIPLIER_DEFAULT = 3.0
_UNIX_MJD_OFFSET = 40587.0
_SECONDS_PER_DAY = 86400.0

_CFA_PATTERNS: dict[str, dict[str, tuple[int, int]]] = {
    "RGGB": {"R": (0, 0), "G1": (0, 1), "G2": (1, 0), "B": (1, 1)},
    "GRBG": {"G1": (0, 0), "R": (0, 1), "B": (1, 0), "G2": (1, 1)},
    "BGGR": {"B": (0, 0), "G1": (0, 1), "G2": (1, 0), "R": (1, 1)},
    "GBRG": {"G1": (0, 0), "B": (0, 1), "R": (1, 0), "G2": (1, 1)},
}


def _rust_fits_meta():
    """Return ``astrostack_core_rs.fits_meta`` unless disabled or missing."""
    if os.environ.get("ASTROSTACK_DISABLE_RUST", "").strip().lower() in ("1", "true", "yes"):
        return None
    try:
        import astrostack_core_rs  # type: ignore

        return getattr(astrostack_core_rs, "fits_meta", None)
    except Exception:
        from pathlib import Path
        import sys

        rs_py = Path(__file__).resolve().parents[2] / "rust" / "astrostack_core_rs" / "python"
        if rs_py.is_dir() and str(rs_py) not in sys.path:
            sys.path.insert(0, str(rs_py))
            try:
                import astrostack_core_rs  # type: ignore

                return getattr(astrostack_core_rs, "fits_meta", None)
            except Exception:
                return None
        return None


@dataclass(frozen=True)
class FrameTiming:
    """Resolved UTC exposure timing bounds for one frame."""

    name: str
    start_unix_s: float
    end_unix_s: float
    midpoint_unix_s: float
    exptime_s: float
    timing_source: str
    warning: str | None = None


@dataclass(frozen=True)
class ExposureMetadata:
    """Session/master exposure timing summary."""

    date_obs: str
    date_end: str
    date_avg: str
    mjd_avg: float
    total_exptime_s: float
    n_frames: int
    segments: tuple[tuple[int, ...], ...] = ()
    gap_indices: tuple[int, ...] = ()
    gap_seconds: tuple[float, ...] = ()
    median_cadence_s: float = 0.0
    warnings: tuple[str, ...] = ()


def parse_iso_utc_timestamp(value: Any) -> float:
    """Parse FITS ISO-8601 timestamp string into Unix UTC seconds."""
    if value is None:
        raise StackError("Missing FITS timestamp")
    s = str(value).strip()
    if not s:
        raise StackError("Empty FITS timestamp")
    if s.endswith("Z") or s.endswith("z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError as exc:
        raise StackError(f"Invalid FITS ISO timestamp {value!r}: {exc}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return float(dt.timestamp())


def unix_to_iso_utc(ts_unix_s: float) -> str:
    """Format Unix UTC timestamp cleanly to ISO-8601 ``YYYY-MM-DDTHH:MM:SS.ffffffZ``."""
    dt = datetime.fromtimestamp(float(ts_unix_s), tz=timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def unix_to_mjd(ts_unix_s: float) -> float:
    """Convert Unix UTC seconds to Modified Julian Date (exact MJD at UTC)."""
    return float(ts_unix_s) / _SECONDS_PER_DAY + _UNIX_MJD_OFFSET


def _parse_positive_exptime(header: Mapping[str, Any], name: str) -> tuple[float, str | None]:
    raw = header.get("EXPTIME", header.get("EXPOSURE"))
    try:
        val = float(raw)
        if np.isfinite(val) and val > 0.0:
            return val, None
    except (TypeError, ValueError):
        pass
    return DEFAULT_EXPTIME_S, f"{name}: missing or non-positive EXPTIME; using {DEFAULT_EXPTIME_S:g}s"


def resolve_header_timing(header: Mapping[str, Any], name: str = "<frame>") -> FrameTiming:
    """Resolve exposure start/end/midpoint from a single FITS header."""
    exp_s, warn = _parse_positive_exptime(header, name)
    date_obs = header.get("DATE-OBS")
    if date_obs is None:
        raise StackError(f"{name}: missing required DATE-OBS")

    start_ts_or_obs = parse_iso_utc_timestamp(date_obs)
    if "DATE-EXP" in header and header.get("DATE-EXP") is not None:
        exp_ts = parse_iso_utc_timestamp(header.get("DATE-EXP"))
        diag_dur = exp_ts - start_ts_or_obs
        tol = max(TIMING_TOLERANCE_S, 0.01 * exp_s)
        if diag_dur <= 0.0 or abs(diag_dur - exp_s) > tol:
            warn_msg = (
                f"{name}: DATE-EXP interval ({diag_dur:.3f}s) differs from "
                f"EXPTIME ({exp_s:.3f}s); using DATE-OBS + EXPTIME"
            )
            warn = f"{warn}; {warn_msg}" if warn else warn_msg
        start_s = start_ts_or_obs
        end_s = start_s + exp_s
        source = "date_obs_date_exp"
    elif "DATE-END" in header and header.get("DATE-END") is not None:
        start_s = start_ts_or_obs
        end_s = parse_iso_utc_timestamp(header.get("DATE-END"))
        if end_s < start_s:
            end_s = start_s + exp_s
        source = "normalized_date_end"
    else:
        end_s = start_ts_or_obs
        start_s = end_s - exp_s
        source = "legacy_date_obs_end"

    return FrameTiming(
        name=name,
        start_unix_s=start_s,
        end_unix_s=end_s,
        midpoint_unix_s=start_s + 0.5 * exp_s,
        exptime_s=exp_s,
        timing_source=source,
        warning=warn,
    )


def _split_sessions_gap_aware_python(
    midpoints_s: Sequence[float],
    gap_multiplier: float = GAP_MULTIPLIER_DEFAULT,
) -> tuple[list[list[int]], list[int], list[float], float, float]:
    n = len(midpoints_s)
    if n == 0:
        return [], [], [], 0.0, 0.0
    if n == 1:
        return [[0]], [], [], 0.0, 0.0

    cadences = [float(midpoints_s[i + 1]) - float(midpoints_s[i]) for i in range(n - 1)]
    pos_cadences = [c for c in cadences if c > 0.0]
    med_cad = float(statistics.median(pos_cadences if pos_cadences else cadences))
    threshold = max(0.0, float(gap_multiplier) * med_cad)

    starts = [0]
    gap_indices: list[int] = []
    gap_seconds: list[float] = []
    for idx, dt in enumerate(cadences, start=1):
        if threshold > 0.0 and dt > threshold:
            starts.append(idx)
            gap_indices.append(idx)
            gap_seconds.append(float(dt))
    starts.append(n)
    segments = [list(range(a, b)) for a, b in zip(starts[:-1], starts[1:])]
    return segments, gap_indices, gap_seconds, med_cad, threshold


def split_sessions_gap_aware(
    midpoints_s: Sequence[float],
    *,
    gap_multiplier: float = GAP_MULTIPLIER_DEFAULT,
) -> dict[str, Any]:
    """Partition sorted frame timestamps into contiguous sessions on gaps ``> k * median(cadence)``."""
    if float(gap_multiplier) <= 0.0:
        raise StackError(f"gap_multiplier must be > 0, got {gap_multiplier}")
    mids = [float(x) for x in midpoints_s]
    rs = _rust_fits_meta()
    if rs is not None and hasattr(rs, "split_sessions_gap_aware_rs"):
        segments, gap_indices, gap_seconds, med_cad, threshold = rs.split_sessions_gap_aware_rs(
            mids, float(gap_multiplier)
        )
    else:
        segments, gap_indices, gap_seconds, med_cad, threshold = _split_sessions_gap_aware_python(
            mids, float(gap_multiplier)
        )
    return {
        "segments": [list(seg) for seg in segments],
        "gap_indices": list(gap_indices),
        "gap_seconds": [float(g) for g in gap_seconds],
        "median_cadence_s": float(med_cad),
        "threshold_s": float(threshold),
    }


def _weighted_midpoint_python(
    starts_s: Sequence[float], exptimes_s: Sequence[float]
) -> tuple[float, float, float, float]:
    total_exp = sum(float(e) for e in exptimes_s)
    if total_exp <= 0.0:
        raise StackError("Non-positive total exposure time")
    weighted_sum = sum(
        (float(s) + 0.5 * float(e)) * float(e)
        for s, e in zip(starts_s, exptimes_s, strict=True)
    )
    avg_s = weighted_sum / total_exp
    t_min = min(float(s) for s in starts_s)
    t_max = max(float(s) + float(e) for s, e in zip(starts_s, exptimes_s, strict=True))
    return t_min, t_max, avg_s, total_exp


def compute_exposure_metadata(
    timings: Sequence[FrameTiming],
    *,
    gap_multiplier: float = GAP_MULTIPLIER_DEFAULT,
) -> ExposureMetadata:
    """Compute exact exposure-weighted midpoint (`DATE-AVG`/`MJD-AVG`), real `EXPTIME`, and gaps."""
    if not timings:
        raise StackError("Cannot compute exposure metadata for an empty frame list")

    ordered = sorted(timings, key=lambda t: t.midpoint_unix_s)
    starts = [t.start_unix_s for t in ordered]
    exps = [t.exptime_s for t in ordered]
    mids = [t.midpoint_unix_s for t in ordered]

    rs = _rust_fits_meta()
    if rs is not None and hasattr(rs, "weighted_exposure_summary_rs"):
        t_min, t_max, avg_s, total_exp = rs.weighted_exposure_summary_rs(starts, exps)
    else:
        t_min, t_max, avg_s, total_exp = _weighted_midpoint_python(starts, exps)

    gap_info = split_sessions_gap_aware(mids, gap_multiplier=gap_multiplier)
    warnings = tuple(t.warning for t in ordered if t.warning)
    return ExposureMetadata(
        date_obs=unix_to_iso_utc(t_min),
        date_end=unix_to_iso_utc(t_max),
        date_avg=unix_to_iso_utc(avg_s),
        mjd_avg=unix_to_mjd(avg_s),
        total_exptime_s=float(total_exp),
        n_frames=len(ordered),
        segments=tuple(tuple(seg) for seg in gap_info["segments"]),
        gap_indices=tuple(gap_info["gap_indices"]),
        gap_seconds=tuple(gap_info["gap_seconds"]),
        median_cadence_s=float(gap_info["median_cadence_s"]),
        warnings=warnings,
    )


def summarize_fits_files_timing(
    paths: Sequence[Any],
    *,
    gap_multiplier: float = GAP_MULTIPLIER_DEFAULT,
) -> ExposureMetadata | None:
    """Inspect FITS headers for ``DATE-OBS`` and return photometric timing summary or None."""
    from astropy.io import fits

    timings: list[FrameTiming] = []
    for raw_p in paths:
        p = str(raw_p)
        try:
            hdr = fits.getheader(p)
        except Exception:
            continue
        if "DATE-OBS" not in hdr:
            continue
        try:
            timings.append(resolve_header_timing(hdr, name=os.path.basename(p)))
        except StackError as exc:
            log.debug("Skipping malformed FITS timing on %s: %s", p, exc)
    if not timings:
        return None
    return compute_exposure_metadata(timings, gap_multiplier=gap_multiplier)


def stamp_photometric_timing_header(header: Any, metadata: ExposureMetadata) -> None:
    """Stamp ``DATE-OBS``, ``DATE-END``, ``DATE-AVG``, ``MJD-AVG``, and ``EXPTIME``."""
    header["DATE-OBS"] = (metadata.date_obs, "UTC start of earliest used exposure (AP-34)")
    header["DATE-END"] = (metadata.date_end, "UTC end of latest used exposure (AP-34)")
    header["DATE-AVG"] = (metadata.date_avg, "Exposure-weighted UTC midpoint (AP-34)")
    header["MJD-AVG"] = (float(metadata.mjd_avg), "Exposure-weighted midpoint MJD (AP-34)")
    header["EXPTIME"] = (float(metadata.total_exptime_s), "Summed exposure excluding gaps, s (AP-34)")


def _extract_cfa_python(cfa_f32: np.ndarray, offsets: dict[str, tuple[int, int]], channel: str) -> np.ndarray:
    h, w = cfa_f32.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    if h2 == 0 or w2 == 0:
        return cfa_f32.copy()

    sub = cfa_f32[:h2, :w2]
    r0, c0 = offsets["R"]
    g1r, g1c = offsets["G1"]
    g2r, g2c = offsets["G2"]
    b0, bc = offsets["B"]

    if channel == "CFA_L":
        vals = 0.25 * (sub[r0::2, c0::2] + sub[g1r::2, g1c::2] + sub[g2r::2, g2c::2] + sub[b0::2, bc::2])
    elif channel == "CFA_G":
        vals = 0.5 * (sub[g1r::2, g1c::2] + sub[g2r::2, g2c::2])
    elif channel == "CFA_R":
        vals = sub[r0::2, c0::2]
    elif channel == "CFA_B":
        vals = sub[b0::2, bc::2]
    else:
        raise StackError(f"Unsupported CFA channel {channel!r}")

    out = cfa_f32.astype(np.float32, copy=True)
    block = np.repeat(np.repeat(vals.astype(np.float32, copy=False), 2, axis=0), 2, axis=1)
    out[:h2, :w2] = block
    return out


def extract_cfa_photometry_channel(
    cfa_hw: np.ndarray,
    pattern: str,
    channel: str = "CFA_L",
) -> np.ndarray:
    """Extract uninterpolated Bayer photometry plane (`CFA_L`, `CFA_G`, `CFA_R`, `CFA_B`).

    Each 2x2 Bayer cell maps to the measured mean (`(R+G1+G2+B)/4` for `CFA_L`,
    `(G1+G2)/2` for `CFA_G`, raw sample for `CFA_R`/`CFA_B`) replicated uniformly across
    the 2x2 super-pixel block at native `(H, W)` size — zero interpolation smoothing.
    """
    arr = np.asarray(cfa_hw, dtype=np.float32)
    if arr.ndim != 2:
        raise StackError(f"extract_cfa_photometry_channel requires 2D Bayer plane, got {arr.shape}")
    pat = str(pattern).strip().upper()
    if pat not in _CFA_PATTERNS:
        raise StackError(f"Unknown Bayer pattern {pattern!r}; expected RGGB/GRBG/BGGR/GBRG")
    ch = str(channel).strip().upper()
    if ch not in ("CFA_L", "CFA_G", "CFA_R", "CFA_B"):
        raise StackError(f"Unknown CFA photometry channel {channel!r}")

    # Kept zero-copy NumPy vector path (avoids 2x full-frame PyBytes copy over PyO3 FFI);
    # `astrostack_core_rs.fits_meta.extract_cfa_channel_rs` remains exported for Rust callers & parity tests.
    return _extract_cfa_python(arr, _CFA_PATTERNS[pat], ch)


@dataclass(frozen=True)
class FilterMixSummary:
    """Detected FILTER header distribution across a frame sequence."""

    groups: dict[str, list[int]]
    filters_per_frame: tuple[str, ...]
    distinct_filters: tuple[str, ...]
    dominant_filter: str
    is_mixed: bool


def detect_filter_groups(
    paths: Sequence[Any],
    headers: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]] | None = None,
) -> FilterMixSummary:
    """Inspect ``FILTER`` FITS headers and detect mixed-filter sessions (e.g. IRCUT + LP).

    Accepts optional pre-read headers (dict keyed by path str/name or aligned sequence)
    so callers that already opened FITS headers incur zero extra disk reads.
    """
    from astropy.io import fits

    groups: dict[str, list[int]] = {}
    per_frame: list[str] = []
    for idx, raw_p in enumerate(paths):
        p_str = str(raw_p)
        p_name = os.path.basename(p_str)
        hdr: Mapping[str, Any] | None = None
        if isinstance(headers, Mapping):
            hdr = headers.get(p_str) or headers.get(p_name)
        elif headers is not None and idx < len(headers):
            hdr = headers[idx]
        if hdr is None:
            try:
                hdr = fits.getheader(p_str)
            except Exception:
                hdr = {}
        raw_flt = hdr.get("FILTER", "") if hdr is not None else ""
        flt = str(raw_flt).strip().upper() if raw_flt is not None else ""
        if flt in ("NONE", "UNKNOWN", "N/A"):
            flt = ""
        per_frame.append(flt)
        groups.setdefault(flt, []).append(idx)

    non_empty = [f for f in groups if f]
    is_mixed = len(non_empty) >= 2
    if non_empty:
        dominant = max(non_empty, key=lambda k: (len(groups[k]), -groups[k][0]))
    else:
        dominant = next(iter(groups), "")
    return FilterMixSummary(
        groups=groups,
        filters_per_frame=tuple(per_frame),
        distinct_filters=tuple(sorted(non_empty, key=lambda k: (-len(groups[k]), k))),
        dominant_filter=dominant,
        is_mixed=is_mixed,
    )


def clamp_crop_border(
    left: int,
    right: int,
    top: int,
    bottom: int,
    height: int,
    width: int,
    *,
    max_edge_frac: float = 0.25,
    min_keep_frac: float = 0.50,
    min_dim_px: int = 64,
) -> tuple[int, int, int, int]:
    """Enforce hard safety bounds on finish edge cropping.

    Guarantees each edge trims at most ``max_edge_frac`` (25%) while retaining
    at least ``max(min_dim_px, ceil(min_keep_frac * dim))`` pixels in both
    height and width so empty slices or zero-division errors cannot occur.
    """
    import math

    H, W = int(height), int(width)
    if H < int(min_dim_px) or W < int(min_dim_px):
        return (0, 0, 0, 0)

    def _clamp_axis(a: int, b: int, dim: int) -> tuple[int, int]:
        a = max(0, int(a))
        b = max(0, int(b))
        cap = int(math.floor(float(max_edge_frac) * dim))
        a = min(a, cap)
        b = min(b, cap)
        min_keep = max(int(min_dim_px), int(math.ceil(float(min_keep_frac) * dim)))
        max_sum = max(0, dim - min_keep)
        if a + b > max_sum and (a + b) > 0:
            scale = max_sum / float(a + b)
            a = int(math.floor(a * scale))
            b = int(math.floor(b * scale))
        return a, b

    l_c, r_c = _clamp_axis(left, right, W)
    t_c, b_c = _clamp_axis(top, bottom, H)
    return l_c, r_c, t_c, b_c


def inscribed_coverage_border_from_maps(
    maps: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]],
    height: int,
    width: int,
    *,
    min_cov_frac: float = 0.85,
    grid_step: int = 8,
    safety_clamp: bool = True,
) -> tuple[int, int, int, int]:
    """Maximum-area inscribed rectangle having >= ``min_cov_frac`` center coverage.

    Each element of ``maps`` is ``((a, b, tx), (c, d, ty))`` mapping canvas
    ``(x, y)`` to source ``(sx, sy)``. Evaluates coverage on a coarse grid and
    solves the exact largest-rectangle-in-histogram problem in O(Hg * Wg) so
    rotated Alt-Az session wedges are excluded cleanly without bounding-box bugs.
    """
    import math

    H, W = int(height), int(width)
    if H < 64 or W < 64 or not maps:
        return (0, 0, 0, 0)
    step = max(2, min(int(grid_step), H // 32, W // 32))
    xs = np.arange(0, W, step, dtype=np.float32) + np.float32(0.5 * step)
    ys = np.arange(0, H, step, dtype=np.float32) + np.float32(0.5 * step)
    xs = np.minimum(xs, np.float32(W - 0.5))
    ys = np.minimum(ys, np.float32(H - 0.5))
    Hg, Wg = len(ys), len(xs)
    if Hg == 0 or Wg == 0:
        return (0, 0, 0, 0)

    Xg = xs[None, :]
    Yg = ys[:, None]
    cov = np.zeros((Hg, Wg), dtype=np.int32)
    w_lim = np.float32(W - 1.0)
    h_lim = np.float32(H - 1.0)
    for (a, b, tx), (c, d, ty) in maps:
        sx = np.float32(a) * Xg + np.float32(b) * Yg + np.float32(tx)
        sy = np.float32(c) * Xg + np.float32(d) * Yg + np.float32(ty)
        cov += (sx >= 0.0) & (sx <= w_lim) & (sy >= 0.0) & (sy <= h_lim)

    c_y0, c_y1 = Hg // 4, max(Hg // 4 + 1, 3 * Hg // 4)
    c_x0, c_x1 = Wg // 4, max(Wg // 4 + 1, 3 * Wg // 4)
    center_box = cov[c_y0:c_y1, c_x0:c_x1]
    ref_cov = int(np.percentile(center_box, 90)) if center_box.size else int(cov.max())
    if ref_cov <= 0:
        return (0, 0, 0, 0)
    need = math.ceil(float(min_cov_frac) * ref_cov)
    mask = cov >= need
    if not mask.any():
        return (0, 0, 0, 0)

    heights = [0] * Wg
    best_area = 0
    best_box = (0, Wg - 1, 0, Hg - 1)
    for r in range(Hg):
        row = mask[r]
        for c_idx in range(Wg):
            heights[c_idx] = heights[c_idx] + 1 if row[c_idx] else 0
        stack: list[tuple[int, int]] = []
        for c_idx in range(Wg + 1):
            cur_h = heights[c_idx] if c_idx < Wg else 0
            start = c_idx
            while stack and stack[-1][1] > cur_h:
                prev_c, prev_h = stack.pop()
                area = prev_h * (c_idx - prev_c)
                if area > best_area:
                    best_area = area
                    best_box = (prev_c, c_idx - 1, r - prev_h + 1, r)
                start = prev_c
            stack.append((start, cur_h))

    if best_area <= 0:
        return (0, 0, 0, 0)
    x0, x1, y0, y1 = best_box
    pad = step // 2
    left = 0 if x0 == 0 else int(x0 * step + pad)
    right = 0 if x1 == Wg - 1 else int(max(0, W - (x1 + 1) * step + pad))
    top = 0 if y0 == 0 else int(y0 * step + pad)
    bottom = 0 if y1 == Hg - 1 else int(max(0, H - (y1 + 1) * step + pad))
    if safety_clamp:
        return clamp_crop_border(left, right, top, bottom, H, W)
    return left, right, top, bottom

