"""Sentinel acceptance gates (DESIGN_SENTINEL_STACKING section 4).

Gate table measured end-to-end through ``fits_stack.stack_fits`` (the exact
implementation the CLI drives):

- S1  trail recovery: synthetic 50-frame canary (256^2, sky 100, sigma 20,
      20 faint stars at final-stack SNR 3-10) with a golden-rule trail in
      ONE frame at A in {6, 20, 100} x sigma, 3 seeds each -> after
      sentinel+repair the residual trail SNR <= 0.5 sigma_final.
- S2  false repair: clean control x 3 seeds -> repaired pixels <= 0.01%
      of the frame (expected 0).
- S3  star preservation: >= 99% of the 20 canary stars keep flux ratio in
      [0.98, 1.02] between the repaired stack and the plain stack.
- S4  overhead: clean-case wall time with --sentinel-map vs without
      <= 1.05x (median of 3 in-process runs).
- S5  sentinel parity: CUDA vs CPU z maps on identical synthetic inputs
      (GPU idle-checked FIRST; runs strictly sequential).
- R   real 50-frame canary (reports/acceptance_825/frames50): star-flux
      preservation >= 99% and clean-path overhead <= 5% with the sentinel
      on the registered RGB path.

Usage: py -3.13 -I scripts/inject_recover_trail.py [--skip-real] [--skip-gpu]
Outputs: reports/sentinel_probe/GATES.md + gate_results.json
"""

from __future__ import annotations

import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from astrostack.errors import StackError  # noqa: E402
from astrostack.fits_stack import stack_fits  # noqa: E402

OUT_DIR = ROOT / "reports" / "sentinel_probe"
N_FRAMES = 50
SIZE = 256
SKY = 100.0
SIGMA = 20.0
N_STARS = 20


def make_canary(folder: Path, seed: int, trail_amp_sigma: float = 0.0):
    """Write the synthetic canary; returns (star list, trail band)."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    stars = []
    for _ in range(N_STARS):
        sy = float(rng.uniform(20, SIZE - 20))
        sx = float(rng.uniform(20, SIZE - 20))
        amp = float(rng.uniform(3, 10)) * SIGMA / np.sqrt(N_FRAMES)
        stars.append((sy, sx, amp))
    band = None
    for index in range(N_FRAMES):
        frame = SKY + rng.normal(0.0, SIGMA, size=(SIZE, SIZE))
        for sy, sx, amp in stars:
            frame += amp * np.exp(
                -((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 1.5**2)
            )
        if trail_amp_sigma > 0 and index == 13:
            r0 = 60 + (xx - 40) * 0.5
            band = np.abs(yy - r0) <= 1.0
            band &= (xx >= 40) & (xx <= 40 + 120)
            frame[band] += trail_amp_sigma * SIGMA
        fits.PrimaryHDU(frame.astype(np.float32)).writeto(
            folder / f"frame_{index:03d}.fits"
        )
    return stars, band


def band_from_coords():
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    r0 = 60 + (xx - 40) * 0.5
    band = np.abs(yy - r0) <= 1.0
    band &= (xx >= 40) & (xx <= 40 + 120)
    return band


def star_fluxes(stack: np.ndarray, stars, box: int = 4):
    out = []
    for sy, sx, _amp in stars:
        cy, cx = int(round(sy)), int(round(sx))
        patch = stack[cy - box : cy + box + 1, cx - box : cx + box + 1]
        bg = np.nanmedian(stack)
        out.append(float(np.nansum(patch) - patch.size * bg))
    return np.asarray(out)


def run_stack(frames, out, sent, repair: bool, cap: float = 5.0):
    kwargs = dict(
        device="cpu",
        workers=4,
        tile_mb=16,
        combine="mean",
        normalize="none",
        overwrite=True,
    )
    if sent is not None:
        kwargs["sentinel_map"] = sent
    if repair:
        kwargs["sentinel_repair"] = True
        kwargs["sentinel_cap"] = cap
    stack_fits(sorted(frames.glob("*.fits")), out, **kwargs)


def residual_trail_snr(stack: np.ndarray, band: np.ndarray) -> float:
    ring = band.copy()
    for _ in range(12):
        ring = _dilate3(ring)
    control = ring & ~band
    finite = np.isfinite(stack)
    mad = 1.4826 * np.nanmedian(np.abs(stack[finite] - np.nanmedian(stack[finite])))
    resid = np.nanmean(stack[band]) - np.nanmedian(stack[control])
    return float(resid / max(mad, 1e-9))


def _dilate3(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    return ndimage.binary_dilation(mask, structure=np.ones((3, 3), dtype=bool))


def gate_s1_s2_s3(tmp: Path) -> dict:
    results = {"s1": {}, "s2": {}, "s3": {}}
    plain_flux_by_seed = {}
    for amp in (6.0, 20.0, 100.0):
        rows = []
        for seed in (11, 31, 51):
            frames = tmp / f"canary_a{int(amp)}_s{seed}"
            stars, band = make_canary(frames, seed=seed, trail_amp_sigma=amp)
            out = tmp / f"stack_a{int(amp)}_s{seed}.fits"
            sent = tmp / f"sent_a{int(amp)}_s{seed}.fits"
            try:
                run_stack(frames, out, sent, repair=True)
            except StackError as exc:
                rows.append({"seed": seed, "error": str(exc)[:120]})
                continue
            stack = fits.getdata(out).astype(np.float64)
            resid = residual_trail_snr(stack, band)
            import astropy.io.fits as fitsmod

            mask = fitsmod.open(sent)["MASK"].data
            plain = tmp / f"plain_a{int(amp)}_s{seed}.fits"
            run_stack(frames, plain, None, repair=False)
            plain_stack = fits.getdata(plain).astype(np.float64)
            flux_plain = star_fluxes(plain_stack, stars)
            flux_rep = star_fluxes(stack, stars)
            ratio = flux_rep / np.maximum(flux_plain, 1e-9)
            preserved = int(np.count_nonzero((ratio >= 0.98) & (ratio <= 1.02)))
            rows.append(
                {
                    "seed": seed,
                    "residual_snr": round(resid, 4),
                    "mask_px": int(mask.sum()),
                    "star_preserved": preserved,
                    "star_min_ratio": round(float(ratio.min()), 4),
                    "star_max_ratio": round(float(ratio.max()), 4),
                }
            )
            shutil.rmtree(frames, ignore_errors=True)
        results["s1"][f"A={int(amp)}sigma"] = rows
    # S2: clean control
    for seed in (11, 31, 51):
        frames = tmp / f"clean_s{seed}"
        make_canary(frames, seed=seed, trail_amp_sigma=0.0)
        out = tmp / f"clean_stack_s{seed}.fits"
        sent = tmp / f"clean_sent_s{seed}.fits"
        run_stack(frames, out, sent, repair=True)
        import astropy.io.fits as fitsmod

        mask = fitsmod.open(sent)["MASK"].data
        results["s2"][f"seed{seed}"] = {
            "repaired_px": int(mask.sum()),
            "fraction": round(int(mask.sum()) / mask.size, 8),
        }
        shutil.rmtree(frames, ignore_errors=True)
    return results


def gate_s4_overhead(tmp: Path) -> dict:
    timings = {"with": [], "without": []}
    for repeat in range(3):
        frames = tmp / "overhead_frames"
        make_canary(frames, seed=91, trail_amp_sigma=0.0)
        out = tmp / "overhead_stack.fits"
        t0 = time.perf_counter()
        run_stack(frames, out, None, repair=False)
        timings["without"].append(time.perf_counter() - t0)
        sent = tmp / "overhead_sent.fits"
        t0 = time.perf_counter()
        run_stack(frames, out, sent, repair=False)
        timings["with"].append(time.perf_counter() - t0)
        shutil.rmtree(frames, ignore_errors=True)
    return {
        "without_s": [round(v, 3) for v in timings["without"]],
        "with_s": [round(v, 3) for v in timings["with"]],
        "median_without": round(statistics.median(timings["without"]), 3),
        "median_with": round(statistics.median(timings["with"]), 3),
        "ratio": round(
            statistics.median(timings["with"])
            / max(statistics.median(timings["without"]), 1e-9),
            4,
        ),
    }


def gpu_idle() -> bool:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        utilization, memory = out.stdout.strip().splitlines()[0].split(",")
        return int(utilization) == 0 and int(memory) < 500
    except Exception:
        return False


def gate_s5_gpu(tmp: Path) -> dict:
    if not gpu_idle():
        return {"skipped": "GPU not idle (nvidia-smi)"}
    try:
        import cupy  # noqa: F401
    except Exception:
        return {"skipped": "cupy unavailable"}
    frames = tmp / "gpu_frames"
    make_canary(frames, seed=13, trail_amp_sigma=30.0)
    out_cpu = tmp / "gpu_cpu.fits"
    out_gpu = tmp / "gpu_cuda.fits"
    sent_cpu = tmp / "gpu_cpu_sent.fits"
    sent_gpu = tmp / "gpu_cuda_sent.fits"
    common = dict(workers=4, tile_mb=16, combine="mean", overwrite=True)
    stack_fits(
        sorted(frames.glob("*.fits")),
        out_cpu,
        device="cpu",
        sentinel_map=sent_cpu,
        **common,
    )
    stack_fits(
        sorted(frames.glob("*.fits")),
        out_gpu,
        device="cuda",
        sentinel_map=sent_gpu,
        **common,
    )
    import astropy.io.fits as fitsmod

    z_cpu = fitsmod.open(sent_cpu)[0].data
    z_gpu = fitsmod.open(sent_gpu)[0].data
    mask_cpu = fitsmod.open(sent_cpu)["MASK"].data
    mask_gpu = fitsmod.open(sent_gpu)["MASK"].data
    finite = np.isfinite(z_cpu) & np.isfinite(z_gpu)
    delta = np.abs(z_cpu[finite] - z_gpu[finite])
    agreement = float(np.mean(mask_cpu == mask_gpu))
    return {
        "finite_fraction": round(float(finite.mean()), 6),
        "z_delta_p999": round(float(np.percentile(delta, 99.9)), 5),
        "z_delta_max": round(float(delta.max()), 5),
        "mask_agreement": round(agreement, 6),
        "cpu_mask_px": int(mask_cpu.sum()),
        "gpu_mask_px": int(mask_gpu.sum()),
    }


def gate_real_50(tmp: Path) -> dict:
    real_dir = ROOT / "reports" / "acceptance_825" / "frames50"
    if not real_dir.is_dir():
        return {"skipped": "reports/acceptance_825/frames50 not found"}
    frames = sorted(real_dir.glob("*.fit"))[:50]
    if len(frames) < 50:
        return {"skipped": f"only {len(frames)} real frames"}
    work = tmp / "real"
    work.mkdir(parents=True, exist_ok=True)
    common = dict(
        device="cpu",
        workers=8,
        tile_mb=64,
        combine="mean",
        register_grbg=True,
        registration_model="translation",
        normalize="addscale",
        overwrite=True,
    )
    t0 = time.perf_counter()
    stack_fits(frames, work / "plain.fits", **common)
    plain_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    stack_fits(
        frames,
        work / "sentinel.fits",
        sentinel_map=work / "sent.fits",
        **common,
    )
    sentinel_time = time.perf_counter() - t0
    import astropy.io.fits as fitsmod

    plain = fits.getdata(work / "plain.fits").astype(np.float64)
    sent_stack = fits.getdata(work / "sentinel.fits").astype(np.float64)
    header = fitsmod.getheader(work / "sentinel.fits")
    mask = fitsmod.open(work / "sent.fits")["MASK"].data
    # Star preservation: FDR star detections on the plain stack luminance,
    # aperture flux ratio between the two stacks.
    from astrostack.faint_detection import (
        default_psf_kernel,
        fdr_threshold,
        mesh_background,
        psf_matched_significance,
    )

    luma = np.nanmean(plain, axis=0)
    finite = np.isfinite(luma)
    filled = np.where(finite, luma, np.nanmedian(luma[finite]))
    background = mesh_background(filled, box=64, filter_size=3)
    residual = filled - background
    kernel = default_psf_kernel(sigma=1.0, radius=4)
    sigma_map = np.full(luma.shape, 6.0)
    significance = psf_matched_significance(residual, sigma_map, kernel)
    threshold = fdr_threshold(significance[finite], q=0.01)
    from scipy import ndimage

    stars = finite & (significance >= threshold)
    labels, count = ndimage.label(stars)
    centers = ndimage.center_of_mass(stars, labels, range(1, count + 1))
    ratios = []
    for cy, cx in centers:
        cy_i, cx_i = int(round(cy)), int(round(cx))
        if cy_i < 6 or cx_i < 6 or cy_i >= luma.shape[0] - 6 or cx_i >= luma.shape[1] - 6:
            continue
        sl = (slice(cy_i - 4, cy_i + 5), slice(cx_i - 4, cx_i + 5))
        bg = np.nanmedian(luma)
        f_plain = float(np.nansum(plain[:, sl[0], sl[1]]) - plain[:, sl[0], sl[1]].size * bg)
        bg2 = np.nanmedian(sent_stack)
        f_sent = float(
            np.nansum(sent_stack[:, sl[0], sl[1]]) - sent_stack[:, sl[0], sl[1]].size * bg2
        )
        if f_plain > 50:
            ratios.append(f_sent / f_plain)
    ratios = np.asarray(ratios)
    preserved = int(np.count_nonzero((ratios >= 0.98) & (ratios <= 1.02)))
    return {
        "n_star_apertures": int(ratios.size),
        "preserved": preserved,
        "preserved_fraction": (
            round(preserved / ratios.size, 4) if ratios.size else None
        ),
        "ratio_median": (
            round(float(np.median(ratios)), 4) if ratios.size else None
        ),
        "plain_wall_s": round(plain_time, 2),
        "sentinel_wall_s": round(sentinel_time, 2),
        "overhead_ratio": round(sentinel_time / plain_time, 4),
        "sentinel_mask_px": int(mask.sum()),
        "sentinel_groups": str(header.get("SENTGRP", "")),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="sentinel_gates_"))
    report: dict = {"generated": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        print("== S1/S2/S3: injection canary ==", flush=True)
        report.update(gate_s1_s2_s3(tmp))
        print("== S4: overhead ==", flush=True)
        report["s4"] = gate_s4_overhead(tmp)
        print("== S5: GPU parity ==", flush=True)
        report["s5"] = gate_s5_gpu(tmp)
        print("== R: real 50-frame canary ==", flush=True)
        report["real"] = gate_real_50(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    (OUT_DIR / "gate_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    lines = ["# Sentinel gate results", "", f"Generated: {report['generated']}", ""]
    lines.append("## S1 trail recovery (residual <= 0.5 sigma_final)")
    for key, rows in report["s1"].items():
        for row in rows:
            lines.append(f"- {key} seed {row['seed']}: {row}")
    lines.append("")
    lines.append("## S2 false repair (<= 0.01% of frame)")
    for key, row in report["s2"].items():
        lines.append(f"- {key}: {row}")
    lines.append("")
    lines.append("## S3 star preservation")
    for key, rows in report["s1"].items():
        preserved = [row.get("star_preserved") for row in rows if "star_preserved" in row]
        if preserved:
            lines.append(f"- {key}: preserved per seed {preserved} of 20")
    lines.append("")
    lines.append(f"## S4 overhead: {report['s4']}")
    lines.append("")
    lines.append(f"## S5 GPU parity: {report['s5']}")
    lines.append("")
    lines.append(f"## R real 50-frame: {report['real']}")
    (OUT_DIR / "GATES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
