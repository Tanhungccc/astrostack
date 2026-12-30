"""Quick 10s diagnostic: why did M42 Center hit a/b=1.53 and |dFWHM_RG|=1.798 on V1 target_c=0.72?"""
from __future__ import annotations
import warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from deconv_lab_ap41.psf_field import estimate_spatial_psf_field
from deconv_lab_ap41.ola_deconv import OLAConfig, deconvolve_spatial_ola, build_tile_kernel
from deconv_lab_ap41.test_psf_and_ablations import load_hwc, luma, measure_regions_psf

warnings.filterwarnings("ignore")

m42 = load_hwc(Path(r"D:\tapcode\datasets\astro_masters\M42_master_v3.fits"))
h, w, _ = m42.shape
# Inspect R, G, B input FWHM/a/b at Center & TL
print("INPUT M42 per-channel Center & TL:")
rois = {"Center": (h // 3, (2 * h) // 3, w // 3, (2 * w) // 3), "TL": (18, h // 3, 18, w // 3)}
for ch, cname in enumerate(("R", "G", "B")):
    m = measure_regions_psf(np.repeat(m42[..., ch : ch + 1], 3, axis=2), rois)
    print(f"  {cname}: Center={m['Center'][0]:.3f}/{m['Center'][1]:.3f} (n={m['Center'][2]}), TL={m['TL'][0]:.3f}/{m['TL'][1]:.3f} (n={m['TL'][2]})")

# Check beta_max=10 field vs beta_max=15 field on Center crop [720:1440, 1440:2400]
fld10 = estimate_spatial_psf_field(luma(m42), beta_max=10.0)
print(f"\nfld10: beta={fld10.beta_med:.2f}, fwhm_center={fld10.fwhm_center:.3f}, eval_center={fld10.eval_at_px(w/2, h/2)}, eval_TL={fld10.eval_at_px(w/6, h/6)}")

# Test just Center 512x512 crop of M42 with fld10 + single-layer vs split-layer (stars_only)
from dataclasses import replace
crop = m42[h // 2 - 256 : h // 2 + 256, w // 2 - 256 : w // 2 + 256].copy()
fld_c = estimate_spatial_psf_field(luma(crop), beta_max=10.0)
print(f"Center crop fld: fwhm={fld_c.fwhm_center:.3f}, eval={fld_c.eval_at_px(256, 256)}")

for tag, cfg in [
    ("target_c=0.78 iters=12", OLAConfig(mode="target_psf", target_c=0.78, tile=256, overlap=48, pad=24, iterations=12)),
    ("target_c=0.78 iters=6",  OLAConfig(mode="target_psf", target_c=0.78, tile=256, overlap=48, pad=24, iterations=6)),
    ("classic_rl iters=6",     OLAConfig(mode="classic_rl", target_c=0.78, tile=256, overlap=48, pad=24, iterations=6)),
]:
    out, info = deconvolve_spatial_ola(crop, fld_c, cfg)
    rc = {"C": (18, 494, 18, 494)}
    mr = measure_regions_psf(np.repeat(out[..., 0:1], 3, axis=2), rc)["C"]
    mg = measure_regions_psf(np.repeat(out[..., 1:2], 3, axis=2), rc)["C"]
    ml = measure_regions_psf(out, rc)["C"]
    print(f"  {tag:24s}: Luma={ml[0]:.3f}/ab={ml[1]:.3f} (n={ml[2]}) | R={mr[0]:.3f}/ab={mr[1]:.3f} | G={mg[0]:.3f}/ab={mg[1]:.3f} | |R-G|={abs(mr[0]-mg[0]):.3f}")
