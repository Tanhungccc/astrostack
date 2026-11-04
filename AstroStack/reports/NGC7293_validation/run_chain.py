"""Run one NGC 7293 validation chain (N frames through IntegratedPipeline
with the same AI auto-config path the CLI uses) and dump metrics + preview.

Usage:
    python run_chain.py <n_frames|all> <out_dir>        # stack + metrics
    python run_chain.py <n_frames|all> <out_dir> --reuse # metrics only
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

DATA_DIR = Path(r"D:/Users/LENOVO/Downloads/NGC 7293_sub-20261029T203715Z-1-007/NGC 7293_sub")


def main() -> int:
    n_arg, out_dir = sys.argv[1], Path(sys.argv[2])
    reuse = "--reuse" in sys.argv
    out_dir.mkdir(parents=True, exist_ok=True)

    from astrostack.integration.pipeline import IntegratedPipeline, ProcessingConfig
    from astrostack.ai.agent import auto_configure

    files = sorted(DATA_DIR.glob("*.fit"))
    if n_arg != "all":
        files = files[: int(n_arg)]
    n = len(files)
    print(f"[chain] {n_arg}: {n} frames", flush=True)

    config = ProcessingConfig(
        auto_config=True,  # same pre-stack AI analysis the CLI/GUI run
        use_cuda=True,
        export_format="none",
    )
    auto_configure(config, files)  # record the AI decisions up front
    ai_state = {
        "stacking": config.stacking_method.value,
        "registration": config.registration_method.value,
        "quality_threshold": config.quality_threshold,
        "warm_fraction": config.warm_fraction,
        "cfa_split": config.cfa_split,
        "palette": config.narrowband_palette,
        "mode": config.mode.value,
    }
    print(f"[chain] AI auto-config: {ai_state}", flush=True)

    pipeline = IntegratedPipeline(config)
    result = None
    wall = -1.0
    if not (reuse and (out_dir / "stack.fits").exists()):
        t0 = time.time()

        def progress(msg, frac):
            if abs(frac * 100) % 5 < 0.05 or "Reject" in str(msg):
                print(f"[{frac:5.1%}] {msg}", flush=True)

        result = pipeline.process(
            files,
            output_path=out_dir / "stack.fits",
            progress_callback=progress,
        )
        wall = time.time() - t0
        print(f"[chain] done in {wall:.0f}s: used={result.processed_count} "
              f"rejected={result.rejected_count}", flush=True)

    # ---- metrics on the saved stack -------------------------------------
    from astropy.io import fits
    from astrostack.integration.pipeline import assess_image_quality

    data = fits.getdata(out_dir / "stack.fits")  # (3, H, W)
    lum = data.mean(axis=0).astype(np.float32)
    q = assess_image_quality(lum)

    # After neutralization the sky sits at ~0; measure the background as the
    # median of POSITIVE pixels (above-sky signal floor) and guard ratios.
    bg = {}
    for c, name in enumerate("RGB"):
        ch = data[c]
        med = float(np.median(ch))
        mad = float(1.4826 * np.median(np.abs(ch - med)))
        keep = (ch < med + 3 * mad) & (ch > 0)
        bg[name] = float(np.median(ch[keep])) if np.any(keep) else 0.0
    g_bg = bg["G"] if bg["G"] > 0 else 1.0
    balance = {k: (round(bg[k] / g_bg, 4) if bg[k] > 0 else None) for k in bg}

    med = float(np.median(lum))
    mad_std = float(1.4826 * np.median(np.abs(lum - med)))
    signal = float(np.percentile(lum, 99.9)) - med
    snr_stack = signal / mad_std if mad_std > 0 else 0.0

    if result is not None:
        shifts = [
            (m["shift"][0], m["shift"][1])
            for m in result.metadata["per_frame"] if not m["rejected"]
        ]
        mags = [float(np.hypot(dx, dy)) for dx, dy in shifts]
        rejected_reasons = {}
        for m in result.metadata["per_frame"]:
            if m["rejected"]:
                key = (m.get("rejection_reason") or "unknown").split(":")[0][:60]
                rejected_reasons[key] = rejected_reasons.get(key, 0) + 1
        pfq = result.quality_scores
        processed = result.processed_count
        rejected = result.rejected_count
    else:
        # metrics-only re-run: recover counts from the FITS header
        header = fits.getheader(out_dir / "stack.fits")
        mags = []
        rejected_reasons = {}
        pfq = []
        processed = int(header.get("NSTACK", -1))
        rejected = int(header.get("REJECTED", -1))

    reg = {
        "n": len(mags),
        "median_px": round(float(np.median(mags)), 3) if mags else None,
        "p90_px": round(float(np.percentile(mags, 90)), 3) if mags else None,
        "max_px": round(float(np.max(mags)), 3) if mags else None,
    }

    report = {
        "chain": n_arg,
        "n_input": n,
        "processed": processed,
        "rejected": rejected,
        "rejection_reasons": rejected_reasons,
        "wall_time_s": round(wall, 1) if wall > 0 else None,
        "s_per_frame": round(wall / n, 2) if wall > 0 else None,
        "auto_config": ai_state,
        "per_frame_quality": {
            "mean": round(float(np.mean(pfq)), 2) if pfq else None,
            "median": round(float(np.median(pfq)), 2) if pfq else None,
            "std": round(float(np.std(pfq)), 2) if pfq else None,
            "min": round(float(np.min(pfq)), 2) if pfq else None,
            "max": round(float(np.max(pfq)), 2) if pfq else None,
        },
        "registration_shift_px": reg,
        "stack_metrics": {
            "quality_score": round(float(q["score"]), 2),
            "fwhm_px": round(float(q["fwhm"]), 3),
            "snr": round(float(q["snr"]), 2),
            "star_count": int(q["star_count"]),
            "saturation_frac": round(float(q["saturation"]), 6),
            "background_adu": round(float(q["background"]), 2),
            "snr_p999_over_mad": round(snr_stack, 2),
        },
        "channel_background_adu": {k: round(v, 2) for k, v in bg.items()},
        "channel_balance_vs_G": balance,
        "warnings": (result.warnings[:20] if result else []),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["stack_metrics"], indent=2), flush=True)

    # ---- fixed-stretch previews (comparable across chains) ---------------
    from astrostack.preview import render_display_uint8
    from PIL import Image

    rgb = np.moveaxis(data, 0, -1)
    for name, kwargs in (
        ("preview_asinh.png", dict(stretch="asinh", asinh_q=8.0)),
        ("preview_ghs.png", dict(stretch="ghs", ghs_d=5.0)),
    ):
        png = render_display_uint8(rgb, calibrate_color=True, **kwargs)
        Image.fromarray(png).save(out_dir / name)
    print(f"[chain] report + previews written to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
