"""N2V v2 A/B: 10k-iteration vs 5k-iteration model, same seed (0), same
training stack (chain_all_v3/stack.fits) — the 5k net is the exact
iteration-5000 snapshot of the 10k run, so this measures early stopping.

Arms
----
orig  : the linear stack itself
n2v-10k : deployed model  ~/.astrostack/models/noise2astro_n2v.onnx
n2v-5k  : reports/NGC7293_validation/n2v_ab/n2v_5k.onnx

Stacks
------
NGC7293 (chain_all_v3) — in-sample deployment (GUI trains then denoises
the same stack); M45 test5 — cross-field generalisation (the default
model path gets applied to ANY stack via auto-finish).

Metrics (all measured at star positions DETECTED ON THE ORIGINAL —
identical positions across arms):
  sigma_sky   1.4826*MAD of pixels below the 60th percentile (green ch)
  flux_ret    median aperture-flux ratio after/before
  peak_ret    median peak ratio after/before
  killed      stars whose post-denoise peak < 5*sigma_sky(after)
  fwhm_med    median second-moment FWHM (px), same stars
  snr_top     peak/sigma of the brightest star
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # .../AstroStack
sys.path.insert(0, str(ROOT / "src"))

from astrostack.ai.onnx_denoise import OnnxDenoiser  # noqa: E402
from astrostack.quality.star_detection import (  # noqa: E402
    detect_and_refine_stars,
)
from astropy.io import fits  # noqa: E402

M10K = Path.home() / ".astrostack" / "models" / "noise2astro_n2v.onnx"
M5K = HERE / "n2v_5k.onnx"
STACKS = {
    "NGC7293(chain_all_v3)": HERE.parent / "chain_all_v3" / "stack.fits",
    "M45(test5,5fr)": ROOT / "test5_out.fits",
}


def load_hwc(path: Path) -> np.ndarray:
    d = np.asarray(fits.getdata(path), dtype=np.float32)
    if d.ndim == 3 and d.shape[0] == 3:
        d = np.moveaxis(d, 0, -1)
    return np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)


def sigma_sky(g: np.ndarray) -> float:
    dim = g[g < np.percentile(g, 60)]
    return float(1.4826 * np.median(np.abs(dim - np.median(dim))))


def stamp(g: np.ndarray, x: float, y: float, r: int) -> np.ndarray:
    h, w = g.shape
    x0, x1 = max(int(x) - r, 0), min(int(x) + r + 1, w)
    y0, y1 = max(int(y) - r, 0), min(int(y) + r + 1, h)
    return g[y0:y1, x0:x1]


def aperture_flux(g: np.ndarray, x: float, y: float, r: int = 6,
                  r_ann: int = 10) -> float:
    xi, yi = int(round(x)), int(round(y))
    h, w = g.shape
    x0, x1 = max(xi - r_ann, 0), min(xi + r_ann + 1, w)
    y0, y1 = max(yi - r_ann, 0), min(yi + r_ann + 1, h)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0.0
    win = g[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(xx - x, yy - y)
    ann = win[(rr > r_ann - 2) & (rr <= r_ann)]
    bg = float(np.median(ann)) if ann.size else 0.0
    ap = win[rr < r]
    return float(ap.sum() - bg * ap.size)


def fwhm_at(g: np.ndarray, x: float, y: float) -> float:
    s = stamp(g, x, y, 8).astype(np.float64)
    if s.size < 9:
        return np.nan
    bg = np.median(np.r_[s[0, :], s[-1, :], s[:, 0], s[:, -1]])
    s = np.clip(s - bg, 0, None)
    tot = s.sum()
    if tot <= 0:
        return np.nan
    yy, xx = np.mgrid[: s.shape[0], : s.shape[1]]
    cy = (s * yy).sum() / tot
    cx = (s * xx).sum() / tot
    var = (s * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / tot
    return float(2.3548 * np.sqrt(max(var, 1e-9)))


def measure(g: np.ndarray, stars, sigma: float) -> dict:
    fluxes, peaks, fwhms = [], [], []
    for st in stars:
        s = stamp(g, st.x, st.y, 6)
        if s.size < 9:
            continue
        fluxes.append(aperture_flux(g, st.x, st.y))
        peaks.append(float(s.max()))
        fwhms.append(fwhm_at(g, st.x, st.y))
    return {
        "sigma_sky": sigma,
        "flux_ret": float(np.median(fluxes)),
        "peak_ret": float(np.median(peaks)),
        "killed": int(sum(1 for p in peaks if p < 5 * sigma)),
        "fwhm_med": float(np.nanmedian(fwhms)),
        "snr_top": float(np.max(peaks) / sigma) if peaks else 0.0,
    }


def denoise(path: Path, model: Path, scale: float) -> np.ndarray:
    arr = load_hwc(path)
    return OnnxDenoiser(str(model), use_gpu=True).denoise_tiled(
        arr, tile=512, overlap=32, scale=scale
    )


def sidecar_scale(model: Path) -> float:
    return float(json.loads(model.with_suffix(".json").read_text())["scale"])


def png_crop(g: np.ndarray, out: Path, lo=0.5, hi=99.7) -> None:
    from PIL import Image

    a = np.arcsinh(g / max(np.percentile(g, hi) / 10.0, 1e-6))
    a = np.clip(a / np.percentile(a, 99.5), 0, 1)
    Image.fromarray((a * 255).astype(np.uint8)).save(out)


def main() -> None:
    results = {}
    for sname, spath in STACKS.items():
        orig = load_hwc(spath)
        g0 = orig[..., 1]
        stars = detect_and_refine_stars(g0, max_stars=60)
        base_flux = np.array([aperture_flux(g0, s.x, s.y) for s in stars])
        base_peak = np.array([stamp(g0, s.x, s.y, 6).max() for s in stars])
        res = {"orig": measure(g0, stars, sigma_sky(g0))}
        for label, mp in (("n2v-10k", M10K), ("n2v-5k", M5K)):
            out = denoise(spath, mp, sidecar_scale(mp))
            g = out[..., 1]
            m = measure(g, stars, sigma_sky(g))
            fl = np.array([aperture_flux(g, s.x, s.y) for s in stars])
            pk = np.array([stamp(g, s.x, s.y, 6).max() for s in stars])
            m["flux_ret"] = float(np.median(fl / np.maximum(base_flux, 1e-6)))
            m["peak_ret"] = float(np.median(pk / np.maximum(base_peak, 1e-6)))
            res[label] = m
            np.save(HERE / f"arr_{sname.split('(')[0]}_{label}.npy", out.astype(np.float16))
        results[sname] = res
        print(f"\n=== {sname} ({len(stars)} stars) ===")
        for k, v in res.items():
            print(f"{k:8s} sigma={v['sigma_sky']:7.3f}  flux_ret={v['flux_ret']:.3f}  "
                  f"peak_ret={v['peak_ret']:.3f}  killed={v['killed']:2d}  "
                  f"fwhm={v['fwhm_med']:.2f}  snr_top={v['snr_top']:8.1f}")

    (HERE / "ab_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
