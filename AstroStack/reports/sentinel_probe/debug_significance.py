"""Debug 2: is the FDR mask really flagging the trail, and what does the
opening keep? Print significance along the trail vs off it."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from astrostack import sentinel as S  # noqa: E402
from astrostack.faint_detection import (  # noqa: E402
    default_psf_kernel,
    fdr_threshold,
    mesh_background,
    psf_matched_significance,
)

rng = np.random.default_rng(11)
N, sigma = 50, 20.0
H = W = 256
yy, xx = np.mgrid[0:H, 0:W]
groups = S.build_sentinel_groups(N, mode="random", seed=None)[0]
frames = rng.normal(100.0, sigma, size=(N, H, W))
r0 = 60 + (xx - 40) * 0.5
band = np.abs(yy - r0) <= 1.0
band &= (xx >= 40) & (xx <= 160)
frames[13][band] += 100 * sigma

acc = S.SentinelBandAccumulator((H, W), groups, None)
for i in range(N):
    acc.observe(i, frames[i])
z_raw, sigma_frame, m_full, n_a, n_b, _ = acc.finish()
z_final, sigma_pred, _ = S.finalize_z(z_raw, sigma_frame, m_full, n_a, n_b)
stack = frames.mean(axis=0)

luminance = stack
filled = luminance
background = mesh_background(filled, box=64, filter_size=3)
residual = filled - background
kernel = default_psf_kernel(sigma=1.0, radius=4)
sig = psf_matched_significance(residual, sigma_pred / 2.0, kernel)
thr = fdr_threshold(sig.ravel(), q=0.05)
print("fdr threshold:", thr)
print("significance on trail: mean %.2f max %.2f" % (sig[band].mean(), sig[band].max()))
print("significance off trail: mean %.2f p99 %.2f" % (
    sig[~band].mean(), np.percentile(sig[~band], 99)))
stars = sig >= thr
print("fdr px:", int(stars.sum()), "on trail:", int((stars & band).sum()))
opened = ndimage.binary_opening(stars, structure=S._disk_structure(2))
print("opened px:", int(opened.sum()), "on trail:", int((opened & band).sum()))
labels, count = ndimage.label(stars)
sizes = ndimage.sum_labels(np.ones_like(labels), labels, np.arange(1, count + 1))
print("components:", count, "sizes>10:", int((sizes > 10).sum()))
# The trail component(s): are they big blobs?
for comp in range(1, count + 1):
    m = labels == comp
    inter = int((m & band).sum())
    if inter > 20:
        print(f"comp {comp}: size {int(m.sum())} trail-px {inter}")
