"""METHOD SEARCH v2 — quét tổ hợp phương pháp, ĐÚNG THỨ TỰ pipeline.

Bài học round-1: chroma treatment (wavelet chroma + subsample) và N2V chỉ
hoạt động đúng trên dữ liệu RAW còn pedestal (sky band khỏe). Thứ tự đúng:
    denoise/chroma treatment trên RAW  ->  BE  ->  neutralize/SCNR/WB  ->  render
Render: white point = P99.9 luminance trên pixel KHÔNG PHẢI SAO (star-ONLY
mask — không dùng protect mask vì recurrence map gồm cả tinh vân).

Run from repo root:  python scripts/method_search.py
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from astrostack.ai.onnx_denoise import OnnxDenoiser  # noqa: E402
from astrostack.export import photo_export  # noqa: E402
from astrostack.finish_guided import (  # noqa: E402
    build_protect_mask,
    build_star_mask,
    guided_finish_pass,
    project_catalog,
    solve_stack_wcs,
)
from astrostack.postprocess import (  # noqa: E402
    nlmeans_denoise,
    process_background_and_noise,
)
from astrostack.stretch import background_neutralization, scnr_green  # noqa: E402

REF = Path(r"D:\Users\LENOVO\Downloads\Helix 32 bit.jpg")
STACK_B = ROOT / "reports/NGC7293_validation/chain_050/stack_cfa_825.fits"
STACK_A = ROOT / "reports/NGC7293_validation/chain_all_v3/stack.fits"
MODEL_B = ROOT / "reports/NGC7293_validation/chain_050/n2v_825.onnx"
GAIA_PX = ROOT / "reports/NGC7293_validation/chain_050/gaia_px.npy"
OUT = ROOT / "reports/NGC7293_validation/method_search"
CROPS = OUT / "crops"
FULL = OUT / "full"
WORK = OUT / "work"

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def load_hwc(path: Path) -> np.ndarray:
    d = np.asarray(fits.getdata(path), dtype=np.float32)
    if d.ndim == 3 and d.shape[0] == 3:
        d = np.moveaxis(d, 0, -1)
    return np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)


def metrics(img: np.ndarray, cy: int, cx: int,
            excl: np.ndarray | None = None) -> dict:
    from scipy.ndimage import uniform_filter

    r = 180
    ys0, xs0 = max(cy - r, 0), max(cx - r, 0)
    crop = img[ys0:cy + r, xs0:cx + r]
    ec = None if excl is None else excl[ys0:cy + r, xs0:cx + r]
    r_ex = crop[..., 0] - np.maximum(crop[..., 1], crop[..., 2])
    filt = r_ex if ec is None else np.where(ec, 0.0, r_ex)
    rs = uniform_filter(filt, 21)
    jy, jx = np.unravel_index(np.argmax(rs), rs.shape)
    wy0, wx0 = max(jy - 15, 0), max(jx - 15, 0)
    win = crop[wy0:jy + 15, wx0:jx + 15]
    wec = None if ec is None else ec[wy0:jy + 15, wx0:jx + 15]
    L = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]

    def m_mean(a, m):
        return float(np.mean(a)) if m is None else (
            float(np.mean(a[~m])) if (~m).sum() >= 20 else float(np.mean(a)))

    core = img[cy - 40:cy + 40, cx - 40:cx + 40]
    cec = None if ec is None else ec[cy - 40:cy + 40, cx - 40:cx + 40]
    return dict(
        bg=float(np.percentile(L[np.isfinite(L)], 30)),
        rim_rg=m_mean(win[..., 0] - win[..., 1], wec),
        rim_ratio=m_mean(win[..., 0], wec) / max(m_mean(win[..., 1], wec), 1e-6),
        core_gr=m_mean(core[..., 1] - core[..., 0], cec),
    )


def star_peaks(img: np.ndarray, gaia: np.ndarray) -> float:
    order = np.argsort(gaia[2])[:30]
    peaks = []
    H, W = img.shape[:2]
    for i in order:
        xi, yi = int(round(float(gaia[0, i]))), int(round(float(gaia[1, i])))
        if xi < 20 or yi < 20 or xi > W - 20 or yi > H - 20:
            continue
        win = img[yi - 6:yi + 7, xi - 6:xi + 7]
        if win.shape != (13, 13, 3):
            continue
        L = 0.299 * win[..., 0] + 0.587 * win[..., 1] + 0.114 * win[..., 2]
        ring = np.concatenate([L[0, :], L[-1, :], L[:, 0], L[:, -1]])
        peaks.append(float(L.max() - np.median(ring)))
    return float(np.median(peaks)) if peaks else float("nan")


def display_stats(img: np.ndarray, star_peak: float) -> tuple[float, float, float]:
    L = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    Lf = L[np.isfinite(L)]
    lo, hi = np.percentile(Lf, [25, 60])
    band = Lf[(Lf > lo) & (Lf < hi)]
    if band.size < 1000:
        band = Lf
    med = float(np.median(band))
    grain = float(1.4826 * np.median(np.abs(band - med)))
    rg = (img[..., 0] - img[..., 1])[np.isfinite(L)]
    rlo, rhi = np.percentile(rg, [25, 60])
    rband = rg[(rg > rlo) & (rg < rhi)]
    rmed = float(np.median(rband)) if rband.size else 0.0
    chroma = float(1.4826 * np.median(np.abs(rband - rmed))) if rband.size else 0.0
    return grain, chroma, star_peak / max(grain, 1e-4)


def _lin_rim_rg(arr: np.ndarray, cy: int, cx: int) -> float:
    from scipy.ndimage import uniform_filter

    r_ex = arr[..., 0] - arr[..., 1]
    crop = r_ex[max(cy - 180, 0):cy + 180, max(cx - 180, 0):cx + 180]
    rs = uniform_filter(crop, 21)
    jy, jx = np.unravel_index(np.argmax(rs), rs.shape)
    win = crop[max(jy - 15, 0):jy + 15, max(jx - 15, 0):jx + 15]
    return float(np.mean(win))


# ------------------------------------------------------------------ load
log("loading stacks + reference")
ref = np.asarray(Image.open(REF).convert("RGB"), dtype=np.float32) / 255.0
raw_b = load_hwc(STACK_B)
raw_a = load_hwc(STACK_A)
cy, cx = 1680, 918  # manual validated Helix centre (argmax latches onto stars)
REF_CY, REF_CX = 410, 430
gaia = np.load(GAIA_PX)
log(f"stack {raw_b.shape}, ref {ref.shape}")

WORK.mkdir(parents=True, exist_ok=True)
CROPS.mkdir(parents=True, exist_ok=True)
FULL.mkdir(parents=True, exist_ok=True)

star_excl = np.zeros(raw_b.shape[:2], dtype=bool)
for gx, gy in zip(gaia[0], gaia[1]):
    xi, yi = int(round(gx)), int(round(gy))
    star_excl[max(yi - 12, 0):yi + 13, max(xi - 12, 0):xi + 13] = True

# ------------------------------------------------------------- WCS / masks
wcs_b = cache_b = None
wcs_pkl = WORK / "wcs_B.pkl"
if wcs_pkl.exists():
    wcs_b, cache_b = pickle.loads(wcs_pkl.read_bytes())
    log("plate solve B: loaded from cache")
else:
    be0 = WORK / "be_probe.fits"
    if not be0.exists():
        process_background_and_noise(STACK_B, be0, overwrite=True,
                                     background_model="low-order")
    lum0 = (0.299 * load_hwc(be0)[..., 0] + 0.587 * load_hwc(be0)[..., 1]
            + 0.114 * load_hwc(be0)[..., 2]).astype(np.float32)
    solved = solve_stack_wcs(lum0)
    if solved:
        wcs_b, rms, cache_b = solved
        wcs_pkl.write_bytes(pickle.dumps((wcs_b, cache_b)))
        log(f"plate solve B ok rms={rms:.2f}\"")

star_only = None
if wcs_b is not None and cache_b is not None:
    xs_s, ys_s, mg_s, _bp = project_catalog(wcs_b, raw_b.shape, cache_b,
                                            mag_limit=18.0)
    if len(xs_s) >= 10:
        star_only = build_star_mask(raw_b.shape, xs_s, ys_s, mg_s)
        log(f"star-only white-point mask: {len(xs_s)} stars")

lum_raw = (0.299 * raw_b[..., 0] + 0.587 * raw_b[..., 1]
           + 0.114 * raw_b[..., 2]).astype(np.float32)
mask_b, minfo = build_protect_mask(lum_raw, wcs_b, cache_b)
lum_raw_a = (0.299 * raw_a[..., 0] + 0.587 * raw_a[..., 1]
             + 0.114 * raw_a[..., 2]).astype(np.float32)
mask_a, _ = build_protect_mask(lum_raw_a)
log(f"protect masks ready ({minfo.get('catalog_stars', 0)} catalog stars)")

# ------------------------------------------- STAGE 1: denoise on RAW (pedestal)
def n2v_raw(arr: np.ndarray, tag: str, exact_chroma: bool) -> np.ndarray:
    cache = WORK / f"n2vR_{tag}.npy"
    if cache.exists():
        log(f"N2V-raw {tag}: loaded from cache")
        return np.load(cache)
    side = MODEL_B.parent / (MODEL_B.stem + ".json")
    scale = float(json.loads(side.read_text())["scale"])
    dn = OnnxDenoiser(str(MODEL_B), use_gpu=True)
    t = time.time()
    out = dn.denoise_tiled(
        np.clip(arr, 0, None), scale=scale, mode="luma",
        chroma_sigma=0 if exact_chroma else 0.6,
        chroma_subsample=0 if exact_chroma else 4)
    np.save(cache, out)
    log(f"N2V-raw {tag}: {time.time() - t:.1f}s (scale {scale:.1f})")
    return out


n2vR = n2v_raw(raw_b, "B", exact_chroma=False)
n2vRx = n2v_raw(raw_b, "Bx", exact_chroma=True)

nlm_cache = WORK / "nlmR_B.npy"
if nlm_cache.exists():
    nlmR = np.load(nlm_cache)
    log("NL-means raw B: loaded from cache")
else:
    log("NL-means raw B ...")
    t = time.time()
    nlmR = nlmeans_denoise(raw_b)
    np.save(nlm_cache, nlmR)
    log(f"NL-means raw B: {time.time() - t:.1f}s")

guiR = guided_finish_pass(raw_b, mask_b)
guiA = guided_finish_pass(raw_a, mask_a)
nlm_cache_a = WORK / "nlmR_A.npy"
if nlm_cache_a.exists():
    nlmA = np.load(nlm_cache_a)
    log("NL-means raw A: loaded from cache")
else:
    log("NL-means raw A ...")
    t = time.time()
    nlmA = nlmeans_denoise(raw_a)
    np.save(nlm_cache_a, nlmA)
    log(f"NL-means raw A: {time.time() - t:.1f}s")

log("linear rim R-G (raw bases): "
    f"raw={_lin_rim_rg(raw_b, cy, cx):.2f} n2vR={_lin_rim_rg(n2vR, cy, cx):.2f} "
    f"n2vRx={_lin_rim_rg(n2vRx, cy, cx):.2f} guiR={_lin_rim_rg(guiR, cy, cx):.2f} "
    f"nlmR={_lin_rim_rg(nlmR, cy, cx):.2f}")

# --------------------------------- STAGE 2: BE each denoised base -> bases
def be_of(arr: np.ndarray, tag: str) -> np.ndarray:
    src = WORK / f"denR_{tag}.fits"
    dst = WORK / f"beR_{tag}.fits"
    if not dst.exists():
        if not src.exists():
            fits.PrimaryHDU(np.moveaxis(arr, -1, 0).astype(np.float32)).writeto(src)
        process_background_and_noise(src, dst, overwrite=True,
                                     background_model="low-order")
    return load_hwc(dst)


BASES = {
    "B_raw": be_of(raw_b, "raw"),
    "B_n2vR": be_of(n2vR, "n2vR"),
    "B_n2vRx": be_of(n2vRx, "n2vRx"),
    "B_nlmR": be_of(nlmR, "nlmR"),
    "B_guiR": be_of(guiR, "guiR"),
    "A_nlmR": be_of(nlmA, "nlmA"),
    "A_guiR": be_of(guiA, "guiA"),
}
log(f"bases ready: {list(BASES)}")

# ------------------------------------------------------- colour helpers
def wb_white_stars(rgb: np.ndarray, mag_limit: float = 15.0,
                   bp_range=(0.3, 1.1), snr_gate: float = 120.0):
    H, W = rgb.shape[:2]
    xs, ys, mags, bprp = project_catalog(wcs_b, rgb.shape, cache_b,
                                         mag_limit=mag_limit)
    G = rgb[..., 1]
    bgG = float(np.median(G))
    samples = []
    for x, y, c in zip(xs, ys, bprp):
        if not np.isfinite(c) or not (bp_range[0] <= c <= bp_range[1]):
            continue
        xi, yi = int(round(x)), int(round(y))
        if xi < 10 or yi < 10 or xi > W - 10 or yi > H - 10:
            continue
        win = G[yi - 8:yi + 9, xi - 8:xi + 9]
        if win.shape != (17, 17):
            continue
        jy, jx = np.unravel_index(np.argmax(win), win.shape)
        if win[jy, jx] - bgG < snr_gate:
            continue
        px, py = xi - 8 + jx, yi - 8 + jy
        stamp = rgb[py - 2:py + 3, px - 2:px + 3]
        if stamp.shape != (5, 5, 3):
            continue
        samples.append([float(np.median(stamp[..., i])) for i in range(3)])
    if len(samples) < 3:
        return rgb, (1.0, 1.0, 1.0), len(samples)
    med = np.median(np.asarray(samples), axis=0)
    gains = med[1] / np.maximum(med, 1e-6)
    out = rgb.copy()
    for c, g in ((0, gains[0]), (2, gains[2])):
        out[..., c] = rgb[..., c] * g
    return out, (float(gains[0]), 1.0, float(gains[2])), len(samples)


def colour(rgb, scnr_amt: float = 0.3, wb: bool = False):
    out, _ = background_neutralization(rgb)
    # ZERO the background chroma tint: after neutralization the sky mode is
    # ~0 per channel but the R-G / B-G medians over the far background keep
    # a +1-3 ADU blue/red skew (the purple cast) — subtract it exactly.
    H, W = out.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    far = (np.hypot(yy - cy, xx - cx) > 400) & (star_only < 0.2) \
        if star_only is not None else (np.hypot(yy - cy, xx - cx) > 400)
    for c in (0, 2):
        d = out[..., c] - out[..., 1]
        med = float(np.median(d[far])) if far.sum() > 1000 else 0.0
        out[..., c] = out[..., 1] + d - med
    gains = None
    if wb and wcs_b is not None and cache_b is not None:
        out, gains, n_used = wb_white_stars(out)
        log(f"  WB gains={tuple(round(g, 4) for g in gains)} n_used={n_used}")
    if scnr_amt > 0:
        out = scnr_green(out, scnr_amt)
    return out


# ------------------------------------------------------------- renderers
def render_neb(rgb: np.ndarray, q: float = 8.0, saturation: float = 1.6,
               bp_sigma: float = 4.0, target_bg: float = 0.05,
               rim_display: float = 0.68, flatten: bool = True) -> np.ndarray:
    from scipy.ndimage import zoom as _zoom

    rgb = np.asarray(rgb, dtype=np.float32)
    if flatten:
        f = 32
        H, W = rgb.shape[:2]
        H4, W4 = (H // f) * f, (W // f) * f
        out = rgb.copy()
        for c in (0, 2):
            ch = rgb[..., c] - rgb[..., 1]
            blk = ch[:H4, :W4].reshape(H4 // f, f, W4 // f, f).mean(axis=(1, 3))
            up = _zoom(blk, f, order=1, mode="nearest")
            up = (up[:H, :W] if up.shape[0] >= H and up.shape[1] >= W
                  else np.pad(up, ((0, H - up.shape[0]), (0, W - up.shape[1])),
                              mode="edge"))
            out[..., c] = rgb[..., 1] + up
        rgb = out
    L = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    Lfin = L[np.isfinite(L)]
    band = Lfin[(Lfin > 0.25) & (Lfin < np.percentile(Lfin, 60))]
    if band.size < 100:
        band = Lfin[Lfin < np.percentile(Lfin, 60)]
    sky = float(np.median(band))
    noise = 1.4826 * float(np.median(np.abs(band - sky))) if band.size else 1.0
    bp = sky + bp_sigma * noise
    if star_only is not None:
        bgpix = L[star_only < 0.3]
        bgpix = bgpix[np.isfinite(bgpix)]
        rim_level = float(np.percentile(bgpix, 99.5)) if bgpix.size else \
            float(np.percentile(Lfin, 99.5))
    else:
        rim_level = float(np.percentile(Lfin, 99.5))
    # RIM-ANCHORED white point: the Ha rim must land at ~rim_display AFTER
    # the asinh — invert the stretch (rim_target as a linear value made the
    # rim display at 0.85 = near white; the ref keeps it ~0.65-0.7)
    x_rim = float(np.sinh(rim_display * np.arcsinh(q)) / q) if q > 0 else rim_display
    white = bp + (rim_level - bp) / max(x_rim, 1e-6)
    x = np.clip((rgb - bp) / max(white - bp, 1e-6), 0, None)
    out = np.arcsinh(q * x) / np.arcsinh(q)
    Ls = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    out = np.clip(Ls[..., None] + saturation * (out - Ls[..., None]), 0, 1)
    # per-channel NEUTRAL lift: the far-background annulus must land on exact
    # neutral grey (target_bg each channel) — a common lift leaves the B>G
    # purple cast, and per-channel medians keep chroma STRUCTURE intact
    Hh, Ww = out.shape[:2]
    yye, xxe = np.mgrid[0:Hh, 0:Ww]
    farm = np.hypot(yye - cy, xxe - cx) > 500
    for c in range(3):
        med = float(np.median(out[..., c][farm])) if farm.sum() > 1000 else \
            float(np.percentile(
                0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2],
                30))
        out[..., c] += target_bg - med
    return np.clip(out, 0, 1)


# --------------------------------------------- scale via high-pass NCC
def ref_scale() -> float:
    from scipy.ndimage import median_filter as _mf, zoom
    from scipy.signal import fftconvolve

    def hp(a):
        return a - _mf(a, size=31, mode="nearest")

    g_ref = hp(0.299 * ref[..., 0] + 0.587 * ref[..., 1] + 0.114 * ref[..., 2])
    g_our = hp(0.299 * raw_b[..., 0] + 0.587 * raw_b[..., 1]
               + 0.114 * raw_b[..., 2])[cy - 500:cy + 500, cx - 500:cx + 500]
    g_ref = (g_ref - g_ref.mean()) / (g_ref.std() + 1e-9)
    best = (0.7, -1.0)
    for s in np.arange(0.45, 1.25, 0.05):
        sm = zoom(g_our, s, order=1)
        if sm.shape[0] > g_ref.shape[0] or sm.shape[1] > g_ref.shape[1]:
            continue
        sm = (sm - sm.mean()) / (sm.std() + 1e-9)
        corr = fftconvolve(g_ref, sm[::-1, ::-1], mode="valid")
        n = (corr.max() - corr.mean()) / corr.std()
        if n > best[1]:
            best = (float(s), float(n))
    log(f"NCC scale scan: best scale={best[0]:.2f} (significance {best[1]:.1f})")
    return best[0]


SCALE = ref_scale()
(WORK / "scale.json").write_text(json.dumps({"scale": SCALE}))
cy_s, cx_s = int(round(cy * SCALE)), int(round(cx * SCALE))


def metrics_at_ref_scale(out: np.ndarray) -> dict:
    w = int(round(out.shape[1] * SCALE))
    h = int(round(out.shape[0] * SCALE))
    small = np.asarray(
        Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8)).resize(
            (w, h), Image.LANCZOS), dtype=np.float32) / 255.0
    return metrics(small, cy_s, cx_s)


# --------------------------------- mottle killer: smooth OUTSIDE nebula+stars
def smooth_outside(arr: np.ndarray, mask: np.ndarray, sigma: float = 8.0,
                   feather: float = 15.0) -> np.ndarray:
    """Kill the 10-60px sensor FPN mottle in the BACKGROUND only — the
    nebula and stars (inside the protect mask) keep full structure."""
    from scipy.ndimage import gaussian_filter, maximum_filter

    sm = gaussian_filter(arr, sigma=(sigma, sigma, 0), mode="nearest")
    # dilate FIRST so small star stamps survive their own feather, then a
    # short gaussian just softens the transition edge
    mb = maximum_filter((mask > 0.3).astype(np.float32),
                        size=2 * int(feather) + 1, mode="nearest")
    m = np.clip(gaussian_filter(mb, feather / 2, mode="nearest"),
                0, 1)[..., None]
    return arr * m + sm * (1 - m)


# --------------------- chroma mottle killer: flatten chroma OUTSIDE nebula
def clean_outside(arr: np.ndarray, mask: np.ndarray, sigma_ch: float = 30.0,
                  feather: float = 3.0, k_luma: float = 2.0) -> np.ndarray:
    """Background clean-up OUTSIDE the nebula mask, star-preserving:

    - luma: replace only GRAIN-scale deviations (|L - med3| < k*noise) with
      the 3px median — star cores (FWHM ~2.8-5px, >> grain) survive intact;
      the previous gaussian REPLACEMENT smeared every unmasked faint star.
    - chroma: SUBTRACT the sigma_ch field computed on a star-FILLED chroma
      image (star pixels replaced by their local median before blurring) —
      the 20-60px FPN mottle and the broad tint die, while sharp star
      chroma survives (its sigma_ch-smeared copy is small and broad).
    """
    from scipy.ndimage import binary_dilation, gaussian_filter, median_filter

    m = np.clip(gaussian_filter(np.clip(mask, 0, 1).astype(np.float32),
                                feather, mode="nearest"), 0, 1)
    L = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    Lmed = median_filter(L, size=3, mode="nearest")
    dev = L - Lmed
    noise = 1.4826 * float(np.median(np.abs(dev - np.median(dev))))
    noise = max(noise, 1e-3)
    Lnew = np.where(np.abs(dev) < k_luma * noise, Lmed, L)
    dl = (Lnew - L)[..., None]

    peaks = (L - median_filter(L, 15, mode="nearest")) > 5.0 * noise
    smask = binary_dilation(peaks, iterations=3) | (mask > 0.3)
    med9_cache: dict[int, np.ndarray] = {}
    out = arr.copy()
    for c in (0, 2):
        ch = arr[..., c] - arr[..., 1]
        if c not in med9_cache:
            med9_cache[c] = median_filter(ch, size=9, mode="nearest")
        # the field must describe ONLY the background mottle: fill BOTH
        # stars and the nebula with their local median before blurring,
        # else the field carries the ring's red and subtracting it eats
        # the ring's extended chroma (rim 0.29 -> 0.10 regression)
        ch_filled = np.where(smask, med9_cache[c], ch)
        field = gaussian_filter(ch_filled, sigma_ch, mode="nearest")
        ch_new = ch - field
        out[..., c] = arr[..., 1] + ch * m + ch_new * (1 - m)
    return out + dl * (1 - m[..., None])


def render_mtf(rgb: np.ndarray, bp_sigma: float = 4.0,
               target_bg: float = 0.075, rim_display: float = 0.28,
               saturation: float = 1.0) -> np.ndarray:
    """MTF stretch calibrated to the ref's tone curve: bg -> target_bg,
    Ha rim -> rim_display, star cores -> 1.0.  Midtone solved numerically."""
    from scipy.ndimage import zoom as _zoom

    rgb = np.asarray(rgb, dtype=np.float32)
    f = 32
    H, W = rgb.shape[:2]
    H4, W4 = (H // f) * f, (W // f) * f
    out = rgb.copy()
    for c in (0, 2):
        ch = rgb[..., c] - rgb[..., 1]
        blk = ch[:H4, :W4].reshape(H4 // f, f, W4 // f, f).mean(axis=(1, 3))
        up = _zoom(blk, f, order=1, mode="nearest")
        up = (up[:H, :W] if up.shape[0] >= H and up.shape[1] >= W
              else np.pad(up, ((0, H - up.shape[0]), (0, W - up.shape[1])),
                          mode="edge"))
        out[..., c] = rgb[..., 1] + up
    rgb = out
    L = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    Lfin = L[np.isfinite(L)]
    band = Lfin[(Lfin > 0.25) & (Lfin < np.percentile(Lfin, 60))]
    if band.size < 100:
        band = Lfin[Lfin < np.percentile(Lfin, 60)]
    sky = float(np.median(band))
    noise = 1.4826 * float(np.median(np.abs(band - sky))) if band.size else 1.0
    bp = sky + bp_sigma * noise
    if star_only is not None:
        starpix = L[star_only > 0.6]
        starpix = starpix[np.isfinite(starpix)]
        star_level = float(np.percentile(starpix, 90)) if starpix.size else \
            float(np.percentile(Lfin, 99.9))
        bgpix = L[star_only < 0.3]
        bgpix = bgpix[np.isfinite(bgpix)]
        rim_level = float(np.percentile(bgpix, 99.5)) if bgpix.size else \
            float(np.percentile(Lfin, 99.5))
    else:
        star_level = float(np.percentile(Lfin, 99.9))
        rim_level = float(np.percentile(Lfin, 99.5))
    span = max(star_level - bp, 1e-6)
    x_rim = min(max((rim_level - bp) / span, 1e-4), 0.99)

    def mtf(x, m):
        return ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m)

    lo, hi = 1e-4, 0.4999
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mtf(x_rim, mid) < rim_display:
            lo = mid
        else:
            hi = mid
    midtone = 0.5 * (lo + hi)

    x = np.clip((rgb - bp) / span, 0, None)
    out = mtf(x, midtone)
    Ls = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    out = np.clip(Ls[..., None] + saturation * (out - Ls[..., None]), 0, 1)
    Lf = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    bgm = float(np.percentile(Lf[np.isfinite(Lf)], 30))
    out = np.clip(out + (target_bg - min(bgm, target_bg)), 0, 1)
    return out


# ------------------------------------------------------------------ combos
COMBOS = [
    ("R01_B_n2vR_s60",   "B_n2vR",  0.6, False, "neb", dict(saturation=1.6)),
    ("R02_B_n2vR_s30",   "B_n2vR",  0.3, False, "neb", dict(saturation=1.6)),
    ("R03_B_n2vR_s00",   "B_n2vR",  0.0, False, "neb", dict(saturation=1.6)),
    ("R04_B_n2vRx_s30",  "B_n2vRx", 0.3, False, "neb", dict(saturation=1.6)),
    ("R05_B_guiR_s30",   "B_guiR",  0.3, False, "neb", dict(saturation=1.6)),
    ("R06_B_nlmR_s30",   "B_nlmR",  0.3, False, "neb", dict(saturation=1.6)),
    ("R07_B_raw_s30",    "B_raw",   0.3, False, "neb", dict(saturation=1.6)),
    ("R08_B_n2vR_wb_s30","B_n2vR",  0.3, True,  "neb", dict(saturation=1.6)),
    ("R09_B_n2vR_sat20", "B_n2vR",  0.3, False, "neb", dict(saturation=2.0)),
    ("R10_B_n2vR_photo", "B_n2vR",  0.3, False, "photo", dict(saturation=1.15)),
    ("R11_A_nlmR_s30",   "A_nlmR",  0.3, False, "neb", dict(saturation=1.6)),
    ("R12_B_guiR_wb_s30","B_guiR",  0.3, True,  "neb", dict(saturation=1.6)),
    ("R13_B_n2vRx_s10",  "B_n2vRx", 0.3, False, "neb", dict(saturation=1.0)),
    ("R14_B_n2vRx_s08",  "B_n2vRx", 0.3, False, "neb", dict(saturation=0.8)),
    ("R15_B_nlmR_s10",   "B_nlmR",  0.3, False, "neb", dict(saturation=1.0)),
    ("R16_B_guiR_s10",   "B_guiR",  0.3, False, "neb", dict(saturation=1.0)),
    ("R17_B_n2vRx_s10_bp2","B_n2vRx",0.3, False, "neb", dict(saturation=1.0, bp_sigma=2.0)),
    ("S01_B_nlmR_mk",    "B_nlmR",  0.0, False, "neb", dict(saturation=1.0)),
    ("S02_B_nlmR_mk_bg75","B_nlmR",  0.0, False, "neb", dict(saturation=1.1, target_bg=0.075)),
    ("S03_B_nlmR_mk_s30","B_nlmR",  0.3, False, "neb", dict(saturation=1.0)),
    ("S04_B_n2vRx_mk",   "B_n2vRx", 0.3, False, "neb", dict(saturation=1.0)),
    ("S05_B_guiR_mk",    "B_guiR",  0.0, False, "neb", dict(saturation=1.0)),
    ("S06_B_nlmR_mk_wb", "B_nlmR",  0.0, True,  "neb", dict(saturation=1.0)),
    ("S07_B_n2vRx_mk_bg75","B_n2vRx",0.0, False, "neb", dict(saturation=1.1, target_bg=0.075)),
    ("S08_B_guiR_mk_s30","B_guiR",  0.3, False, "neb", dict(saturation=1.1, target_bg=0.075)),
    ("T01_B_nlmR_cc30",  "B_nlmR",  0.0, False, "neb", dict(saturation=1.0)),
    ("T02_B_nlmR_cc30_bg75","B_nlmR",0.0, False, "neb", dict(saturation=1.1, target_bg=0.075)),
    ("T03_B_nlmR_cc45",  "B_nlmR",  0.0, False, "neb", dict(saturation=1.0)),
    ("T04_B_guiR_cc30",  "B_guiR",  0.0, False, "neb", dict(saturation=1.0)),
    ("T05_B_n2vRx_cc30", "B_n2vRx", 0.0, False, "neb", dict(saturation=1.0)),
    ("T06_B_nlmR_cc30_wb","B_nlmR", 0.0, True,  "neb", dict(saturation=1.0)),
    ("T07_B_guiR_cc30_s30","B_guiR", 0.3, False, "neb", dict(saturation=1.0)),
    ("T08_B_n2vRx_cc30_bg75","B_n2vRx",0.0, False, "neb", dict(saturation=1.1, target_bg=0.075)),
    ("U01_B_nlmR",       "B_nlmR",  0.0, False, "neb", dict(saturation=1.0, target_bg=0.075)),
    ("U02_B_nlmR_s12",   "B_nlmR",  0.0, False, "neb", dict(saturation=1.2, target_bg=0.075)),
    ("U03_B_guiR",       "B_guiR",  0.0, False, "neb", dict(saturation=1.0, target_bg=0.075)),
    ("U04_B_n2vRx",      "B_n2vRx", 0.0, False, "neb", dict(saturation=1.0, target_bg=0.075)),
    ("U05_B_n2vRx_s12",  "B_n2vRx", 0.0, False, "neb", dict(saturation=1.2, target_bg=0.075)),
    ("U06_B_nlmR_wb",    "B_nlmR",  0.0, True,  "neb", dict(saturation=1.0, target_bg=0.075)),
    ("U07_B_guiR_s30",   "B_guiR",  0.3, False, "neb", dict(saturation=1.1, target_bg=0.075)),
    ("U08_B_n2vRx_bg05", "B_n2vRx", 0.0, False, "neb", dict(saturation=1.0, target_bg=0.05)),
    ("V01_B_nlmR",       "B_nlmR",  0.0, False, "neb", dict(saturation=1.0, target_bg=0.075)),
    ("V02_B_nlmR_s12",   "B_nlmR",  0.0, False, "neb", dict(saturation=1.2, target_bg=0.075)),
    ("V03_B_n2vRx",      "B_n2vRx", 0.0, False, "neb", dict(saturation=1.0, target_bg=0.075)),
    ("V04_B_n2vRx_s12",  "B_n2vRx", 0.0, False, "neb", dict(saturation=1.2, target_bg=0.075)),
    ("V05_B_guiR",       "B_guiR",  0.0, False, "neb", dict(saturation=1.0, target_bg=0.075)),
    ("V06_B_n2vRx_rd75", "B_n2vRx", 0.0, False, "neb", dict(saturation=1.0, target_bg=0.075, rim_display=0.75)),
    ("V07_B_nlmR_wb",    "B_nlmR",  0.0, True,  "neb", dict(saturation=1.0, target_bg=0.075)),
    ("V08_B_n2vRx_rd75_s12","B_n2vRx",0.0, False, "neb", dict(saturation=1.2, target_bg=0.075, rim_display=0.75)),
    ("W01_B_nlmR_mtf",   "B_nlmR",  0.0, False, "mtf", dict(saturation=1.0)),
    ("W02_B_n2vRx_mtf",  "B_n2vRx", 0.0, False, "mtf", dict(saturation=1.0)),
    ("W03_B_guiR_mtf",   "B_guiR",  0.0, False, "mtf", dict(saturation=1.0)),
    ("W04_B_n2vRx_mtf_s12","B_n2vRx",0.0, False, "mtf", dict(saturation=1.15)),
    ("W05_B_nlmR_mtf_s12","B_nlmR",  0.0, False, "mtf", dict(saturation=1.15)),
    ("W06_B_guiR_mtf_wb","B_guiR",  0.0, True,  "mtf", dict(saturation=1.0)),
    ("X01_B_nlmR",       "B_nlmR",  0.0, False, "neb", dict(saturation=1.0, target_bg=0.075, flatten=False)),
    ("X02_B_n2vRx",      "B_n2vRx", 0.0, False, "neb", dict(saturation=1.0, target_bg=0.075, flatten=False)),
    ("X03_B_guiR",       "B_guiR",  0.0, False, "neb", dict(saturation=1.0, target_bg=0.075, flatten=False)),
    ("X04_B_n2vRx_s12",  "B_n2vRx", 0.0, False, "neb", dict(saturation=1.2, target_bg=0.075, flatten=False)),
]

# reference metrics
refm = metrics(ref, REF_CY, REF_CX)
refL = 0.299 * ref[..., 0] + 0.587 * ref[..., 1] + 0.114 * ref[..., 2]
ref_grain, ref_chroma, _ = display_stats(ref, float("nan"))
log(f"REF: bg={refm['bg']:.4f} rim={refm['rim_rg']:.3f} "
    f"core={refm['core_gr']:+.4f} grain={ref_grain:.3f}")

rows = [dict(combo="REF_siril", **refm, grain_sigma=ref_grain,
             chroma_sigma=ref_chroma, top_star_snr=float("nan"),
             star_peak=float("nan"))]
csv = OUT / "results.csv"
csv.write_text("combo,bg,rim_rg,rim_ratio,core_gr,grain_sigma,chroma_sigma,"
               "star_peak,star_snr\n")
with csv.open("a", encoding="utf-8") as f:
    f.write(f"REF_siril,{refm['bg']:.4f},{refm['rim_rg']:.3f},"
            f"{refm['rim_ratio']:.3f},{refm['core_gr']:+.4f},{ref_grain:.3f},"
            f"{ref_chroma:.3f},nan,nan\n")


def save_crops(tag: str, img: np.ndarray) -> None:
    half = 375
    crop = img[max(cy - half, 0):cy + half, max(cx - half, 0):cx + half]
    arr8 = np.clip(crop * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr8).save(CROPS / f"{tag}_core.jpg", quality=92)


for tag, base, scnr_amt, wb, renderer, rkw in COMBOS:
    t = time.time()
    try:
        arr = BASES[base]
        if tag.startswith("S"):
            arr = smooth_outside(arr, mask_b, sigma=8.0)
        if tag[0] in "TUX":
            arr = clean_outside(arr, mask_b)
        arr = colour(arr, scnr_amt=scnr_amt, wb=wb)
        if renderer == "neb":
            out = render_neb(arr, **rkw)
        elif renderer == "mtf":
            out = render_mtf(arr, **rkw)
        else:
            out, _card = photo_export(arr, q=8.0, target_bg=0.05,
                                      chroma_flatten=True, report=True, **rkw)
        m = metrics_at_ref_scale(out)
        spk = star_peaks(out, gaia)
        grain_d, chroma_d, snr_d = display_stats(out, spk)
        with csv.open("a", encoding="utf-8") as f:
            f.write(f"{tag},{m['bg']:.4f},{m['rim_rg']:.3f},{m['rim_ratio']:.3f},"
                    f"{m['core_gr']:+.4f},{grain_d:.3f},{chroma_d:.3f},"
                    f"{spk:.4f},{snr_d:.0f}\n")
        save_crops(tag, out)
        # 4:4:4 (subsampling=0) — 4:2:0 chroma subsampling fabricates the
        # very colour mottle we just removed
        Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8)).save(
            FULL / f"{tag}.jpg", quality=95, subsampling=0)
        log(f"{tag}: bg={m['bg']:.4f} rim={m['rim_rg']:.3f} "
            f"core={m['core_gr']:+.4f} grain={grain_d:.3f} "
            f"chroma={chroma_d:.3f} peak={spk:.3f} snr={snr_d:.0f} "
            f"({time.time() - t:.1f}s)")
    except Exception as exc:
        import traceback
        log(f"{tag} FAILED: {exc}")
        traceback.print_exc()

lines = ["# METHOD SEARCH v2 — ket qua (denoise-on-RAW -> BE -> colour -> render)", "",
         f"Ref Siril: bg={refm['bg']:.4f} rim={refm['rim_rg']:.3f} "
         f"core={refm['core_gr']:+.4f} grain={ref_grain:.3f}", "",
         "| combo | bg | rim_rg | rim_ratio | core_gr | grain | chroma | star_peak | star_snr |",
         "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(
        "| {combo} | {bg:.4f} | {rim_rg:.3f} | {rim_ratio:.3f} | "
        "{core_gr:+.4f} | {grain_sigma:.3f} | {chroma_sigma:.3f} | "
        "{star_peak:.3f} | {top_star_snr:.0f} |".format(**r))
(OUT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
log(f"done -> {OUT / 'RESULTS.md'} (scale={SCALE:.2f})")
