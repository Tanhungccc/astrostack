"""METHOD INTERACTION MATRIX — which stacking methods HELP or CANCEL each other.

Two pipeline paths tested on 50 real Helix frames:
- GUI in-memory (IntegratedPipeline): sigma_clip / weighted / median / drizzle
  / cfa_split / warm_repair / catalog_protect / auto_finish variants
- CLI out-of-core (stack_fits): mean / sigma-clip / winsorized-sigma, with and
  without --register-grbg translation model

Metrics per combo: star_flux (top-30 Gaia peaks), fwhm_top_snr, bg_sigma,
chroma_sigma (R-G mottle), rim_rg (Ha P90 radial), n_frames_used, time.

Run from repo root: python scripts/method_matrix.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA_DIR = Path(r"D:/Users/LENOVO/Downloads/NGC 7293_sub-20261029T203715Z-1-007/NGC 7293_sub")
OUT = ROOT / "reports/NGC7293_validation/method_matrix"
OUT.mkdir(parents=True, exist_ok=True)
GAIA_PX = ROOT / "reports/NGC7293_validation/chain_050/gaia_px.npy"

N_FRAMES = 50
CY, CX = 1680, 918


def load_stack(path: Path) -> np.ndarray:
    d = np.asarray(fits.getdata(path), dtype=np.float32)
    if d.ndim == 3 and d.shape[0] == 3:
        d = np.moveaxis(d, 0, -1)
    return np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)


def measure(img: np.ndarray, gaia: np.ndarray | None) -> dict:
    L = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.hypot(yy - CY, xx - CX)

    star_flux = float("nan")
    if gaia is not None:
        order = np.argsort(gaia[2])[:30]
        peaks = []
        for i in order:
            xi, yi = int(round(float(gaia[0, i]))), int(round(float(gaia[1, i])))
            if xi < 15 or yi < 15 or xi > W - 15 or yi > H - 15:
                continue
            win = L[yi - 6:yi + 7, xi - 6:xi + 7]
            ring = np.concatenate([win[0, :], win[-1, :], win[:, 0], win[:, -1]])
            peaks.append(float(win.max() - np.median(ring)))
        star_flux = float(np.sum(peaks)) if peaks else float("nan")

    med51 = np.median(L)
    dev = L - med51
    noise = 1.4826 * float(np.median(np.abs(dev[np.abs(dev) < 5])))
    from astrostack.quality.star_detection import detect_and_refine_stars
    stars = detect_and_refine_stars(dev, max_stars=40)
    bright = sorted((s for s in stars if s.brightness > 10 * max(noise, 1e-3)),
                   key=lambda s: -s.brightness)[:10]
    fwhms = [s.fwhm for s in bright if hasattr(s, "fwhm") and np.isfinite(s.fwhm)]
    fwhm_top = float(np.median(fwhms)) if fwhms else float("nan")

    far = (rr > 500) & np.isfinite(L)
    bg_L = L[far]
    bg_sigma = float(1.4826 * np.median(np.abs(bg_L - np.median(bg_L)))) if bg_L.size else float("nan")
    rg = (img[..., 0] - img[..., 1])[far]
    chroma_sigma = float(1.4826 * np.median(np.abs(rg - np.median(rg)))) if rg.size else float("nan")

    r_ex = img[..., 0] - np.maximum(img[..., 1], img[..., 2])
    bins = [(r0, r0 + 25) for r0 in range(75, 125, 25)]
    rim_vals = []
    for r0, r1 in bins:
        m = (rr >= r0) & (rr < r1) & np.isfinite(r_ex)
        if m.sum() > 100:
            rim_vals.append(float(np.percentile(r_ex[m], 90)))
    rim_rg = float(np.mean(rim_vals)) if rim_vals else float("nan")

    return dict(star_flux=star_flux, fwhm_top=fwhm_top, bg_sigma=bg_sigma,
                chroma_sigma=chroma_sigma, rim_rg=rim_rg)


files = sorted(DATA_DIR.glob("*.fit"))[:N_FRAMES]
print(f"using {len(files)} frames", flush=True)
gaia = np.load(GAIA_PX) if GAIA_PX.exists() else None
results = {}


def run_gui(name: str, cfg_kw: dict):
    """GUI in-memory path."""
    t0 = time.time()
    print(f"\n=== GUI {name} ===", flush=True)
    out_fits = OUT / f"gui_{name}.fits"
    if out_fits.exists():
        print("  cached", flush=True)
        img = load_stack(out_fits)
        results[f"gui_{name}"] = measure(img, gaia)
        results[f"gui_{name}"]["time_s"] = round(time.time() - t0, 1)
        return
    from astrostack.integration.pipeline import IntegratedPipeline, ProcessingConfig
    config = ProcessingConfig(mode="best", use_cuda=True, export_format="none", **cfg_kw)
    pipe = IntegratedPipeline(config)
    try:
        result = pipe.process(files, output_path=out_fits)
        print(f"  used {result.processed_count}/{len(files)} frames in {time.time()-t0:.0f}s", flush=True)
    except Exception as exc:
        print(f"  FAILED: {exc}", flush=True)
        results[f"gui_{name}"] = {"error": str(exc)[:120]}
        return
    img = load_stack(out_fits)
    m = measure(img, gaia)
    m["time_s"] = round(time.time() - t0, 1)
    m["n_used"] = result.processed_count
    results[f"gui_{name}"] = m
    print("  metrics:", {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()}, flush=True)


def run_cli(name: str, combine: str, extra_kw: dict):
    """CLI out-of-core path."""
    t0 = time.time()
    print(f"\n=== CLI {name} ===", flush=True)
    out_fits = OUT / f"cli_{name}.fits"
    if out_fits.exists():
        print("  cached", flush=True)
        img = load_stack(out_fits)
        results[f"cli_{name}"] = measure(img, gaia)
        results[f"cli_{name}"]["time_s"] = round(time.time() - t0, 1)
        return
    from astrostack.fits_stack import stack_fits
    try:
        stack_fits(files, out_fits, overwrite=True, tile_mb=64,
                   combine=combine, **extra_kw)
        print(f"  done in {time.time()-t0:.0f}s", flush=True)
    except Exception as exc:
        print(f"  FAILED: {exc}", flush=True)
        results[f"cli_{name}"] = {"error": str(exc)[:120]}
        return
    img = load_stack(out_fits)
    m = measure(img, gaia)
    m["time_s"] = round(time.time() - t0, 1)
    results[f"cli_{name}"] = m
    print("  metrics:", {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()}, flush=True)


# ---- GUI combos
run_gui("sigma_clip", {})
run_gui("weighted", {"stacking_method": "weighted"})
run_gui("median", {"stacking_method": "median"})
run_gui("drizzle", {"use_drizzle": True, "drizzle_scale": 2.0, "drizzle_pixfrac": 0.9})
run_gui("cfa_split", {"cfa_split": True})
run_gui("warm_repair", {"warm_fraction": 0.4})
run_gui("catalog_protect", {"catalog_assisted_registration": True})
run_gui("no_auto_finish", {"auto_finish": False})

# ---- CLI combos (out-of-core; register-grbg translation is the default workflow)
REG = {"register_grbg": True, "registration_model": "translation"}
run_cli("mean", "mean", REG)
run_cli("sigma_clip", "sigma-clip", REG)
run_cli("winsorized", "winsorized-sigma", REG)

lines = ["# METHOD INTERACTION MATRIX — 50 real Helix frames", "",
         "| combo | star_flux | fwhm | bg_sigma | chroma | rim_rg | time_s |",
         "|---|---|---|---|---|---|---|"]
for k, r in results.items():
    if "error" in r:
        lines.append(f"| {k} | ERROR: {r['error'][:40]} ||||")
        continue
    lines.append(
        f"| {k} | {r.get('star_flux', float('nan')):.0f} | "
        f"{r.get('fwhm_top', float('nan')):.2f} | "
        f"{r.get('bg_sigma', float('nan')):.3f} | "
        f"{r.get('chroma_sigma', float('nan')):.3f} | "
        f"{r.get('rim_rg', float('nan')):.2f} | "
        f"{r.get('time_s', 0):.0f}s |")
(OUT / "MATRIX.md").write_text("\n".join(lines), encoding="utf-8")
json.dump(results, (OUT / "matrix.json").open("w"), indent=2)
print(f"\nsaved {OUT/'MATRIX.md'}", flush=True)
