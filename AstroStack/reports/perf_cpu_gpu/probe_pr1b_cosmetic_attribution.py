"""PR1b cosmetic-attribution probe (card 42 §1; PR1 deferral evidence).

One-shot, <60 s, GPU-idle-gated (run only when nvidia-smi shows 0 % util):

1. Time the cosmetic segment inside ``CudaBackend.fused_grbg_prep_batch``
   (verbatim copy of ``backends.py:994-1076``) on 3 canary frames — confirms
   the ~0.60 s/frame attribution measured in the PR1 combine-phase bench
   (``pr1_combine_phase.json``: combine 19.8 s, prep 18.1 s = 91 %).
2. Time the Phase-2 verified device cosmetic
   ``registration_gpu._cosmetic_mosaic_batch_device`` (sorting-network median,
   commit b6e6a75 evidence: 0.0565 s/frame) on the identical input.
3. Bit-identity: prep-segment output vs mosaic-device output
   (``np.array_equal(..., equal_nan=True)``) + CPU host-twin anchor
   (``cosmetic_correction(sigma=8)``, GPU route monkeypatched off so it takes
   the numpy-sort path, as in ``probe_phase2_gpu_cosmetic.py``).

Usage:
    py -3.13 -I reports/perf_cpu_gpu/probe_pr1b_cosmetic_attribution.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from astrostack.backends import CudaBackend  # noqa: E402
from astrostack.cosmetic import cosmetic_correction  # noqa: E402
from astrostack.fits_stack import _read_image  # noqa: E402
from astrostack.gpu import get_cupy  # noqa: E402
from astrostack.gpu.registration_gpu import _cosmetic_mosaic_batch_device  # noqa: E402

CANARY = REPO / "reports" / "acceptance_825" / "canary_work" / "frames30"
N_FRAMES = 3
OUT = REPO / "reports" / "perf_cpu_gpu" / "pr1b_cosmetic_attribution.json"


def prep_cosmetic_segment(cp, values, warm_fraction):
    """Verbatim copy of the cosmetic section of
    ``CudaBackend.fused_grbg_prep_batch`` (backends.py:994-1076, post-PR1).

    Input: calibrated device batch ``(B, H, W)`` fp32 (no masters applied ->
    unmodified upload). Returns the repaired device batch.
    """
    height, width = values.shape[1:]
    finite = cp.isfinite(values)
    padded = cp.pad(
        cp.where(finite, values, cp.nan),
        ((0, 0), (2, 2), (2, 2)),
        mode="constant",
        constant_values=cp.nan,
    )
    same_neighbours = cp.stack(
        [
            padded[:, 2 + dy:2 + dy + height,
                   2 + dx:2 + dx + width]
            for dy, dx in (
                (-2, -2), (-2, 0), (-2, 2), (0, -2),
                (0, 2), (2, -2), (2, 0), (2, 2),
            )
        ],
        axis=1,
    )
    same_median = cp.nanmedian(same_neighbours, axis=1)
    same_mad = cp.nanmedian(
        cp.abs(same_neighbours - same_median[:, None, ...]),
        axis=1,
    ) * 1.4826
    class_mads = cp.empty((values.shape[0], 2, 2), dtype=cp.float32)
    for row in (0, 1):
        for col in (0, 1):
            sub = values[:, row::2, col::2].reshape(values.shape[0], -1)
            class_median = cp.nanmedian(sub, axis=1)
            class_mad = cp.nanmedian(
                cp.abs(sub - class_median[:, None]),
                axis=1,
            )
            class_mads[:, row, col] = class_mad * 1.4826
    class_mads = cp.nan_to_num(class_mads, nan=0.0)
    row_grid = cp.arange(height)[:, None] % 2
    col_grid = cp.arange(width)[None, :] % 2
    class_floor = class_mads[:, row_grid, col_grid]
    same_mad = cp.where(cp.isfinite(same_mad), same_mad, cp.inf)
    same_mad = cp.maximum(same_mad, class_floor)
    cross_neighbours = cp.stack(
        [
            padded[:, 1:1 + height, 2:2 + width],
            padded[:, 3:3 + height, 2:2 + width],
            padded[:, 2:2 + height, 1:1 + width],
            padded[:, 2:2 + height, 3:3 + width],
        ],
        axis=1,
    )
    cross_median = cp.nanmedian(cross_neighbours, axis=1)
    scale = cp.maximum(same_mad, cp.float32(1e-6))
    same_max = cp.nanmax(same_neighbours, axis=1)
    suspect = (
        finite
        & cp.isfinite(same_median)
        & cp.isfinite(cross_median)
        & (cp.abs(values - same_median) > 8.0 * scale)
        & (cp.abs(values - cross_median) > 8.0 * scale)
        & (values > same_median)
        & (values > cross_median)
        & (values > same_max)
    )
    if warm_fraction > 0:
        hot_level = same_median + 8.0 * scale
        warm_level = same_median + warm_fraction * cp.maximum(
            hot_level - same_median,
            cp.float32(0.0),
        )
        warm = (
            finite
            & ~suspect
            & cp.isfinite(same_median)
            & cp.isfinite(cross_median)
            & cp.isfinite(warm_level)
            & (values > warm_level)
            & (values > cross_median + scale)
        )
        suspect |= warm
    return cp.where(
        suspect,
        cp.where(cp.isfinite(same_median), same_median, values),
        values,
    )


def timed(cp, fn, warmup=1, repeats=3):
    for _ in range(warmup):
        fn()
    cp.cuda.Device().synchronize()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        cp.cuda.Device().synchronize()
        samples.append(time.perf_counter() - t0)
    return samples


def main() -> int:
    frames = sorted(CANARY.glob("*.fit*"))[:N_FRAMES]
    if len(frames) < N_FRAMES:
        print(f"ABORT: canary fixture missing: {CANARY}", file=sys.stderr)
        return 2

    backend = CudaBackend()
    cp = get_cupy()
    batch_h, width = _read_image(frames[0], (2160, 3840)).shape
    mosaics = np.stack(
        [_read_image(p, (2160, 3840)) for p in frames], axis=0
    ).astype(np.float32)
    n = mosaics.shape[0]
    results = {
        "schema": 1,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "fixture": str(CANARY),
        "n_frames": n,
        "frame_shape": [int(mosaics.shape[1]), int(mosaics.shape[2])],
        "warm_fraction": 0.0,
        "cuda_batch_probe": 3,
        "pool_limit_bytes": int(cp.get_default_memory_pool().get_limit() or 0),
    }

    upload = timed(cp, lambda: cp.asarray(mosaics, dtype=cp.float32).copy(),
                   warmup=1, repeats=2)

    # 1. full fused_grbg_prep_batch (no masters -> cosmetic+pattern+debayer)
    prep = timed(
        cp,
        lambda: backend.fused_grbg_prep_batch(
            mosaics, bias=None, dark=None, dark_bias_subtracted=True,
            flat=None, flat_mean=None, pattern="GRBG", warm_fraction=0.0,
        ),
        warmup=1, repeats=3,
    )

    # 2. the cosmetic segment alone (verbatim) + output for parity
    values = cp.asarray(mosaics, dtype=cp.float32).copy()
    seg_out_dev = prep_cosmetic_segment(cp, values, 0.0)
    cp.cuda.Device().synchronize()
    seg = timed(cp, lambda: prep_cosmetic_segment(cp, values, 0.0),
                warmup=1, repeats=3)
    seg_out = cp.asnumpy(seg_out_dev)

    # 3. Phase-2 device cosmetic (sorting-network median)
    values2 = cp.asarray(mosaics, dtype=cp.float32).copy()
    mos_out_dev = _cosmetic_mosaic_batch_device(cp, values2, 0.0)
    cp.cuda.Device().synchronize()
    mos = timed(cp, lambda: _cosmetic_mosaic_batch_device(cp, values2, 0.0),
                warmup=1, repeats=5)
    mos_out = cp.asnumpy(mos_out_dev)

    # bit-identity: prep segment vs Phase-2 device kernel
    same_nan = (np.isnan(seg_out) == np.isnan(mos_out)).all()
    diff = np.where(np.isnan(seg_out) | np.isnan(mos_out),
                    seg_out != mos_out, seg_out != mos_out)
    n_diff = int((seg_out != mos_out).sum())
    results["bit_identity"] = {
        "prep_seg_vs_mosaic_device_array_equal": bool(
            np.array_equal(seg_out, mos_out, equal_nan=True)
        ),
        "nan_pattern_equal": bool(same_nan),
        "n_differing_pixels": n_diff,
        "max_abs_diff": float(
            np.nanmax(np.abs(seg_out - mos_out)) if n_diff else 0.0
        ),
    }

    # CPU host-twin anchor (numpy-sort path; GPU median route disabled)
    import astrostack.cosmetic as _cosmetic
    saved = _cosmetic._gpu_nanmedian_axis0
    _cosmetic._gpu_nanmedian_axis0 = lambda *a, **k: None
    try:
        t0 = time.perf_counter()
        cpu_out = np.stack([
            cosmetic_correction(m, sigma=8.0, warm_fraction=0.0)[0]
            for m in mosaics
        ])
        cpu_s = time.perf_counter() - t0
    finally:
        _cosmetic._gpu_nanmedian_axis0 = saved
    results["host_twin"] = {
        "cpu_path": "cosmetic_correction(sigma=8) numpy-sort route",
        "cpu_s_total": round(cpu_s, 3),
        "cpu_s_per_frame": round(cpu_s / n, 4),
        "cpu_vs_mosaic_device_array_equal": bool(
            np.array_equal(cpu_out, mos_out, equal_nan=True)
        ),
        "cpu_vs_prep_seg_array_equal": bool(
            np.array_equal(cpu_out, seg_out, equal_nan=True)
        ),
    }

    results["timing_s"] = {
        "upload": [round(s, 4) for s in upload],
        "prep_full": [round(s, 4) for s in prep],
        "prep_full_per_frame": [round(s / n, 4) for s in prep],
        "prep_cosmetic_segment": [round(s, 4) for s in seg],
        "prep_cosmetic_segment_per_frame": [round(s / n, 4) for s in seg],
        "mosaic_device": [round(s, 4) for s in mos],
        "mosaic_device_per_frame": [round(s / n, 4) for s in mos],
    }
    seg_best = min(seg) / n
    mos_best = min(mos) / n
    results["attribution"] = {
        "cosmetic_s_per_frame_best": round(seg_best, 4),
        "phase2_device_s_per_frame_best": round(mos_best, 4),
        "expected_speedup": round(seg_best / mos_best, 1),
    }
    free, total = cp.cuda.runtime.memGetInfo()
    results["vram_after_bytes_free"] = int(free)

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: results[k] for k in
                      ("timing_s", "bit_identity", "attribution")}, indent=1))
    print(f"host_twin: {results['host_twin']}")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
