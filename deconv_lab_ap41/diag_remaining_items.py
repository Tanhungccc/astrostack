import math
import numpy as np
from pathlib import Path
from astrostack.ai.nafnet_starless import NAFNetStarlessSeparator
from deconv_lab_ap41.psf_field import detect_and_refine_stars, estimate_rgb_psf_fields
from deconv_lab_ap41.ola_deconv import estimate_sky_and_noise
from deconv_lab_ap41.ap41_pipeline import run_ap41_lab_pipeline
from deconv_lab_ap41.run_g1_g5_eval import load_master, luma_of, MASTERS

sep = NAFNetStarlessSeparator(model_path=Path(r"D:\tapcode\AstroStack\src\astrostack\models\nafnet_starless_v3c.onnx"), use_gpu=True, use_tf32=0)

targets = {"M 42", "M 45", "C34_LP", "NGC 7023", "M 33"}
for name, path in MASTERS:
    if name not in targets:
        continue
    hwc, hdr = load_master(path)
    filt = "LP" if "LP" in name or str(hdr.get("FILTER", "")).upper() in ("LP", "DUO") else "IRCUT"
    res = run_ap41_lab_pipeline(hwc, filt=filt, nafnet_sep=sep)
    rgb_in = res.rgb_fields
    lin_in, lin_out = res.lin_baseline, res.lin_deconv
    sky_2d, sig_sky = estimate_sky_and_noise(lin_in)
    h, w, _ = lin_in.shape
    fin = np.isfinite(lin_in).all(axis=2) & np.isfinite(lin_out).all(axis=2)
    lum_in = luma_of(lin_in)
    max_v = float(np.nanmax(lin_in[fin]))
    sm_l = np.clip((np.nan_to_num(lum_in, nan=0.0) - np.median(sky_2d)) / max(max_v, 1.0), 0.0, 1.0).astype(np.float32)
    stars = detect_and_refine_stars(sm_l, sigma=2.0, threshold=5.0, min_separation=18, max_stars=150, refine=True)
    sat_ref = (0.95 * max_v if max_v >= 40000.0 else 65535.0)
    cands = []
    for st in stars:
        ix, iy = int(round(st.x)), int(round(st.y))
        if 16 <= ix < w - 16 and 16 <= iy < h - 16:
            p = lin_in[iy - 4 : iy + 5, ix - 4 : ix + 5]
            if np.all(np.isfinite(p)):
                pk = float(np.max(p))
                if 10000.0 <= pk <= min(52000.0, 0.84 * sat_ref):
                    cands.append((pk, ix, iy))
    cands.sort(reverse=True)
    yy, xx = np.mgrid[-10:11, -10:11]
    rr = np.hypot(xx, yy)
    edges = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    tgt_ref = max(2.02, 0.80 * rgb_in[1].fwhm_center)
    iters_rgb = [int(np.clip(round(12.0 * (rgb_in[c].fwhm_center / max(tgt_ref, 1.5)) ** 1.3), 10, 18)) for c in range(3)]
    print(f"\n=== {name} ({res.ap41_mode}) ===")
    print("  RGB IN  FWHM:", [round(f.fwhm_center, 3) for f in rgb_in], "beta:", [round(f.beta_med, 2) for f in rgb_in], "iters:", iters_rgb)
    _, rgb_o = estimate_rgb_psf_fields(lin_out, beta_max=10.0)
    print("  RGB OUT FWHM:", [round(f.fwhm_center, 3) for f in rgb_o], "beta:", [round(f.beta_med, 2) for f in rgb_o],
          f"|dFWHM_RG|={abs(rgb_o[0].fwhm_center - rgb_o[1].fwhm_center):.3f}")

    if name == "C34_LP":
        ix, iy = 1533, 3326
        sub_i = lin_in[iy - 10 : iy + 11, ix - 10 : ix + 11].astype(np.float64) - sky_2d[iy - 10 : iy + 11, ix - 10 : ix + 11]
        sub_o = lin_out[iy - 10 : iy + 11, ix - 10 : ix + 11].astype(np.float64) - sky_2d[iy - 10 : iy + 11, ix - 10 : ix + 11]
        print("  C34_LP Mid3 @(1533,3326) radial [0..7] R/G/B:")
        for c, cn in enumerate(["R", "G", "B"]):
            pi = [round(float(np.mean(sub_i[..., c][(rr >= e0) & (rr < e1)])), 1) for e0, e1 in zip(edges[:-1], edges[1:])]
            po = [round(float(np.mean(sub_o[..., c][(rr >= e0) & (rr < e1)])), 1) for e0, e1 in zip(edges[:-1], edges[1:])]
            print(f"    {cn} IN : {pi} | OUT: {po}")
        continue

    for pk, ix, iy in cands[:20]:
        sub_i = lin_in[iy - 10 : iy + 11, ix - 10 : ix + 11].astype(np.float64) - sky_2d[iy - 10 : iy + 11, ix - 10 : ix + 11]
        sub_o = lin_out[iy - 10 : iy + 11, ix - 10 : ix + 11].astype(np.float64) - sky_2d[iy - 10 : iy + 11, ix - 10 : ix + 11]
        if float(np.percentile(sub_i[(rr >= 6.0) & (rr <= 9.0), 1], 95)) > 0.25 * float(np.max(sub_i[..., 1])):
            continue
        ri_in, ri_out, ch_w = 0.0, 0.0, -1
        profs = {}
        for ch in range(3):
            for sub, tag in [(sub_i, "in"), (sub_o, "out")]:
                prof = [float(np.mean(sub[..., ch][(rr >= e0) & (rr < e1)])) for e0, e1 in zip(edges[:-1], edges[1:])]
                if tag == "out":
                    profs[ch] = prof
                run_min = prof[1]
                mb = 0.0
                for v in prof[2:7]:
                    if v < run_min:
                        run_min = v
                    else:
                        mb = max(mb, v - run_min)
                val = mb / max(float(sig_sky[ch]), 1e-6)
                if tag == "in":
                    ri_in = max(ri_in, val)
                elif val > ri_out:
                    ri_out = val
                    ch_w = ch
        if ri_out > 0.8:
            print(f"  Flagged @(x={ix}, y={iy}) pk={pk:.0f}: Ring_IN={ri_in:.2f}s -> Ring_OUT={ri_out:.2f}s (ch={ch_w})")
            print(f"    IN  ch={ch_w}: {[round(float(np.mean(sub_i[..., ch_w][(rr >= e0) & (rr < e1)])), 1) for e0, e1 in zip(edges[:-1], edges[1:])]}")
            print(f"    OUT ch={ch_w}: {[round(v, 1) for v in profs[ch_w]]}")
