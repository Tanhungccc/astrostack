"""AP-35a: Fast binned Radon/Hough satellite trail detection (Chronos D4 zero extra reads).

Operates on already-loaded thumbnails/images inside `pre_quality_gate` /
`assess_image_quality` via zero-copy `rust-numpy` (`PyReadonlyArray2<f32>`) + `rayon`,
with a pure Python/NumPy fallback controlled by `ASTROSTACK_DISABLE_RUST=1`.

Policy rule:
  - Flag ``has_satellite_trail`` on frame analysis records.
  - When ``N >= 12`` (and by default for ``6 <= N < 12``), keep flagged frames so
    ``sigma-clip`` removes the transient streak without losing total SNR.
  - When ``N < 6``, auto-exclude flagged frames (unless every frame is flagged).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _rust_quality():
    if os.environ.get("ASTROSTACK_DISABLE_RUST", "").strip().lower() in ("1", "true", "yes"):
        return None
    try:
        import astrostack_core_rs  # type: ignore

        mod = getattr(astrostack_core_rs, "quality", None)
        if mod is not None and hasattr(mod, "detect_satellite_trail_rs"):
            return mod
    except Exception:
        pass
    import sys as _sys

    rs_py = Path(__file__).resolve().parents[3] / "rust" / "astrostack_core_rs" / "python"
    if rs_py.is_dir() and str(rs_py) not in _sys.path:
        _sys.path.insert(0, str(rs_py))
        try:
            import astrostack_core_rs  # type: ignore

            mod = getattr(astrostack_core_rs, "quality", None)
            if mod is not None and hasattr(mod, "detect_satellite_trail_rs"):
                return mod
        except Exception:
            return None
    return None


def _box_mean_7x7_python(src: np.ndarray) -> np.ndarray:
    h, w = src.shape
    fin = np.isfinite(src)
    clean = np.where(fin, src, 0.0).astype(np.float32)
    cnt_x = np.zeros_like(src, dtype=np.float32)
    horiz = np.zeros_like(src, dtype=np.float32)
    for dx in range(-3, 4):
        xs = max(0, dx)
        xe = min(w, w + dx)
        txs = max(0, -dx)
        txe = txs + (xe - xs)
        horiz[:, txs:txe] += clean[:, xs:xe]
        cnt_x[:, txs:txe] += fin[:, xs:xe].astype(np.float32)
    row_mean = np.where(cnt_x > 0, horiz / np.maximum(cnt_x, 1.0), 0.0)
    out = np.zeros_like(src, dtype=np.float32)
    cnt_y = np.zeros_like(src, dtype=np.float32)
    for dy in range(-3, 4):
        ys = max(0, dy)
        ye = min(h, h + dy)
        tys = max(0, -dy)
        tye = tys + (ye - ys)
        out[tys:tye, :] += row_mean[ys:ye, :]
        cnt_y[tys:tye, :] += 1.0
    return out / np.maximum(cnt_y, 1.0)


def _chord_interval(cos_t: float, sin_t: float, rho: float, hx: float, hy: float) -> tuple[float, float] | None:
    s_lo, s_hi = -1e12, 1e12
    if abs(sin_t) > 1e-9:
        a, b = (rho * cos_t - hx) / sin_t, (rho * cos_t + hx) / sin_t
        s_lo = max(s_lo, min(a, b))
        s_hi = min(s_hi, max(a, b))
    elif abs(rho * cos_t) > hx:
        return None
    if abs(cos_t) > 1e-9:
        a, b = (-hy - rho * sin_t) / cos_t, (hy - rho * sin_t) / cos_t
        s_lo = max(s_lo, min(a, b))
        s_hi = min(s_hi, max(a, b))
    elif abs(rho * sin_t) > hy:
        return None
    return (s_lo, s_hi) if s_hi > s_lo else None


def _detect_satellite_trail_python(
    arr: np.ndarray, *, bin_target: int = 256, n_theta: int = 180
) -> dict[str, Any]:
    h, w = arr.shape
    step = max(1, max(h, w) // max(32, int(bin_target)))
    if step > 1:
        bh, bw = max(1, h // step), max(1, w // step)
        sub = arr[: bh * step, : bw * step].reshape(bh, step, bw, step)
        with np.errstate(invalid="ignore"):
            binned = np.nan_to_num(np.nanmean(sub, axis=(1, 3)), nan=0.0).astype(np.float32)
    else:
        bh, bw = h, w
        binned = np.nan_to_num(arr, nan=0.0).astype(np.float32)

    if bh < 16 or bw < 16:
        return {
            "has_satellite_trail": False,
            "trail_score": 0.0,
            "angle_deg": 0.0,
            "rho_px": 0.0,
            "active_frac": 0.0,
            "seg_hits": 0,
            "line_snr": 0.0,
            "binned_shape": (bh, bw),
        }

    hp = binned - _box_mean_7x7_python(binned)
    med = float(np.median(hp))
    sigma_hp = max(1.4826 * float(np.median(np.abs(hp - med))), 1e-6)
    inner = hp[2 : bh - 2, 2 : bw - 2] / sigma_hp
    yy, xx = np.nonzero(inner > 2.4)
    min_chord = max(24.0, 0.30 * float(min(bh, bw)))
    if yy.size < 12:
        return {
            "has_satellite_trail": False,
            "trail_score": 0.0,
            "angle_deg": 0.0,
            "rho_px": 0.0,
            "active_frac": 0.0,
            "seg_hits": 0,
            "line_snr": 0.0,
            "binned_shape": (bh, bw),
        }

    cx, cy = (bw - 1) * 0.5, (bh - 1) * 0.5
    xc = (xx + 2).astype(np.float64) - cx
    yc = (yy + 2).astype(np.float64) - cy
    zv = inner[yy, xx].astype(np.float64)
    wv = np.clip((zv - 2.4) / 2.0, 0.0, 1.0)
    zc = np.clip(zv - 1.5, 0.0, 6.0)

    hx, hy = bw * 0.5 - 2.0, bh * 0.5 - 2.0
    max_rho = math.hypot(hx, hy)
    rho_bin_px = 1.5
    n_rho = max(16, int(math.ceil(2.0 * max_rho / rho_bin_px))) + 2
    theta_steps = max(36, int(n_theta))

    best = {"score": 0.0, "angle_deg": 0.0, "rho_px": 0.0, "active_frac": 0.0, "seg_hits": 0, "line_snr": 0.0}
    rho_centers = -max_rho + (np.arange(n_rho) + 0.5) * rho_bin_px

    for t_idx in range(theta_steps):
        theta = t_idx * math.pi / theta_steps
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        intervals = [_chord_interval(cos_t, sin_t, float(rc), hx, hy) for rc in rho_centers]
        rho = xc * cos_t + yc * sin_t
        s = -xc * sin_t + yc * cos_t
        r_idx0 = np.floor((rho + max_rho) / rho_bin_px).astype(np.int64)

        sum_w = np.zeros(n_rho, dtype=np.float64)
        sum_z = np.zeros(n_rho, dtype=np.float64)
        seg_bits = np.zeros(n_rho, dtype=np.uint8)

        for dr in (0, 1):
            ri = r_idx0 + dr
            valid = (ri >= 0) & (ri < n_rho)
            if not np.any(valid):
                continue
            ri_v = ri[valid]
            dist = np.abs((rho[valid] + max_rho) - (ri_v + 0.5) * rho_bin_px)
            keep = dist <= 1.05 * rho_bin_px
            if not np.any(keep):
                continue
            ri_k = ri_v[keep]
            dist_k = dist[keep]
            s_k = s[valid][keep]
            wt = np.where(dist_k <= 0.6 * rho_bin_px, 1.0, 0.5)
            w_k = wv[valid][keep] * wt
            z_k = zc[valid][keep] * wt
            for idx_r, sv, wk, zk in zip(ri_k.tolist(), s_k.tolist(), w_k.tolist(), z_k.tolist()):
                iv = intervals[idx_r]
                if iv is None:
                    continue
                span = max(1e-6, iv[1] - iv[0])
                seg = min(7, max(0, int(((sv - iv[0]) / span) * 8.0)))
                sum_w[idx_r] += wk
                sum_z[idx_r] += zk
                seg_bits[idx_r] |= 1 << seg

        for r_i, iv in enumerate(intervals):
            if iv is None:
                continue
            chord = iv[1] - iv[0]
            if chord < min_chord:
                continue
            hits = int(seg_bits[r_i]).bit_count()
            if hits < 3:
                continue
            act = min(1.5, float(sum_w[r_i] / chord))
            lsnr = float(sum_z[r_i] / math.sqrt(chord))
            score = lsnr * (act / 0.5) * (hits / 8.0)
            if score > best["score"]:
                best = {
                    "score": score,
                    "angle_deg": math.degrees(theta),
                    "rho_px": float(rho_centers[r_i]),
                    "active_frac": act,
                    "seg_hits": hits,
                    "line_snr": lsnr,
                }

    has_trail = bool(best["active_frac"] >= 0.42 and best["seg_hits"] >= 5 and best["line_snr"] >= 6.5)
    return {
        "has_satellite_trail": has_trail,
        "trail_score": float(best["score"]),
        "angle_deg": float(best["angle_deg"]),
        "rho_px": float(best["rho_px"]),
        "active_frac": float(best["active_frac"]),
        "seg_hits": int(best["seg_hits"]),
        "line_snr": float(best["line_snr"]),
        "binned_shape": (bh, bw),
    }


def detect_satellite_trail(
    image: np.ndarray,
    *,
    bin_target: int = 256,
    n_theta: int = 180,
) -> dict[str, Any]:
    """Detect linear satellite/airplane trails via fast binned Radon (0 disk I/O)."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = np.mean(arr[..., :3], axis=-1, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"detect_satellite_trail requires 2D luminance array, got {arr.shape}")
    arr = np.ascontiguousarray(arr, dtype=np.float32)

    rs = _rust_quality()
    if rs is not None and hasattr(rs, "detect_satellite_trail_rs"):
        return dict(rs.detect_satellite_trail_rs(arr, int(bin_target), int(n_theta)))
    return _detect_satellite_trail_python(arr, bin_target=int(bin_target), n_theta=int(n_theta))


def apply_satellite_trail_policy(
    frame_names: Sequence[str],
    trail_flags: Sequence[bool],
    *,
    n_total: int | None = None,
) -> dict[str, Any]:
    """Decide keep vs auto-exclude for frames flagged with satellite trails.

    Rule (AP-35a):
      - When ``N >= 12``: keep flagged frames so sigma-clip cleans the transient streak.
      - When ``6 <= N < 12``: keep flagged frames with warning.
      - When ``N < 6``: auto-exclude flagged frames (keeping all if 100% are flagged).
    """
    n = int(len(frame_names) if n_total is None else n_total)
    flagged_indices = [i for i, flag in enumerate(trail_flags) if bool(flag)]
    flagged_names = [str(frame_names[i]) for i in flagged_indices]
    if not flagged_indices:
        return {
            "n_total": n,
            "flagged_indices": [],
            "flagged_names": [],
            "excluded_indices": [],
            "excluded_names": [],
            "action": "none",
        }
    if n < 6:
        if len(flagged_indices) >= len(frame_names):
            return {
                "n_total": n,
                "flagged_indices": flagged_indices,
                "flagged_names": flagged_names,
                "excluded_indices": [],
                "excluded_names": [],
                "action": "kept_all_trailed_fallback",
            }
        return {
            "n_total": n,
            "flagged_indices": flagged_indices,
            "flagged_names": flagged_names,
            "excluded_indices": flagged_indices,
            "excluded_names": flagged_names,
            "action": "auto_excluded_low_n",
        }
    action = "kept_for_sigma_clip" if n >= 12 else "kept_low_n_warning"
    return {
        "n_total": n,
        "flagged_indices": flagged_indices,
        "flagged_names": flagged_names,
        "excluded_indices": [],
        "excluded_names": [],
        "action": action,
    }
