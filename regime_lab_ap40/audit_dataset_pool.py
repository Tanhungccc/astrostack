"""Audit candidate real masters and sub-stacks (star integrity + border + stretched HDR check)."""
from pathlib import Path
from astropy.io import fits
import numpy as np

from astrostack.celestial.calib.star_integrity import measure_star_integrity
from astrostack.hdr_wavelet import should_engage_wavelet_hdr
from astrostack.stretch import auto_ghs_stretch

CANDIDATES = []
# 1. astro_masters
for p in sorted(Path(r"D:\tapcode\datasets\astro_masters").glob("*.fits")):
    CANDIDATES.append(("astro_masters", p))
# 2. astro_masters_cloud
for p in sorted(Path(r"D:\tapcode\datasets\astro_masters_cloud").glob("*.fit")):
    CANDIDATES.append(("cloud", p))
# 3. alcyone_lab_v10 b_cache & pairs
for sub in (r"D:\tmp\alcyone_lab_v10\b_cache", r"D:\tmp\alcyone_lab_v10\pairs\train", r"D:\tmp\alcyone_lab_v10\pairs\stress_eval", r"D:\tmp\audit_5objects\after_fix"):
    sd = Path(sub)
    if sd.is_dir():
        for p in sorted(sd.glob("*.fits")):
            if "_finish" in p.name:
                continue
            CANDIDATES.append((sd.name, p))
# 4. data_pairs_80 & data_pairs input/target
for dp in (Path(r"D:\tapcode\datasets\data_pairs"), Path(r"D:\tapcode\datasets\data_pairs_80")):
    for p in sorted(dp.glob("*/*.fits")):
        CANDIDATES.append((f"{dp.name}/{p.parent.name}", p))

print(f"Total candidates: {len(CANDIDATES)}")
for grp, p in CANDIDATES:
    with fits.open(p, memmap=False) as hdul:
        h = hdul[0].header
        arr = np.asarray(hdul[0].data, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.moveaxis(arr, 0, -1)
    if arr.ndim != 3 or arr.shape[2] != 3:
        print(f"[SKIP-SHAPE] {grp}/{p.name}: {arr.shape}")
        continue
    # Interior crop 6% to inspect core/star integrity cleanly
    hh, ww, _ = arr.shape
    y0, x0 = int(0.06 * hh), int(0.06 * ww)
    crop = arr[y0 : hh - y0, x0 : ww - x0]
    si = measure_star_integrity(crop)
    # Check stretched Wavelet HDR trigger
    fin = np.isfinite(crop).all(axis=2)
    sky = np.median(crop[fin], axis=0) if fin.any() else np.zeros(3, np.float32)
    rel = np.maximum(np.nan_to_num(crop, nan=0.0) - sky[None, None, :], 0.0)
    try:
        st01 = np.clip(auto_ghs_stretch(rel, snr_adaptive=True), 0.0, 1.0).astype(np.float32)
        hdr_eng, core_frac = should_engage_wavelet_hdr(st01)
    except Exception:
        hdr_eng, core_frac = False, 0.0
    print(
        f"{grp:22s} | {p.name:36s} | shape={str(arr.shape):15s} OBJ={str(h.get('OBJECT','?')):10s} "
        f"FILT={str(h.get('FILTER','?')):6s} | ok={str(si.ok):5s} pk/sky={si.peak_sky_ratio:6.2f} "
        f"hdr_st={str(hdr_eng):5s} cf={core_frac:.4f}"
    )
