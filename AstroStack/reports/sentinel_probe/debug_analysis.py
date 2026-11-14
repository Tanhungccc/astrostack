"""Debug: why does the Hough confirmation not accept the trail?"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from astrostack import sentinel as S  # noqa: E402

rng = np.random.default_rng(3)
N, sigma = 50, 20.0
H = W = 256
yy, xx = np.mgrid[0:H, 0:W]

# Build group means directly (groups: random deal)
groups = S.build_sentinel_groups(N, mode="random", seed=42)[0]
n_a = int((groups == 0).sum())
n_b = int((groups == 1).sum())
print("groups", n_a, n_b)

frames = rng.normal(100.0, sigma, size=(N, H, W))
# trail in frame 13
r0 = 60 + (xx - 40) * 0.5
band = np.abs(yy - r0) <= 1.0
band &= (xx >= 40) & (xx <= 160)
A = 100 * sigma
frames[13][band] += A

# emulate the band accumulator over the full frame
acc = S.SentinelBandAccumulator((H, W), groups, None)
for i in range(N):
    acc.observe(i, frames[i])
z_raw, sigma_frame, m_full, n_a_map, n_b_map, stats = acc.finish()
print("finish stats", stats)
z_final, sigma_pred, fstats = S.finalize_z(z_raw, sigma_frame, m_full, n_a_map, n_b_map)
print("finalize stats", fstats)
print("z_final max", np.nanmax(z_final), "at", np.unravel_index(np.nanargmax(np.abs(z_final)), z_final.shape))
print("trail z mean", np.nanmean(z_final[band]))

analysis = S.analyze_sentinel(z_final, None, z_trig=2.0, cap_pixels=int(0.01 * H * W))
print("stats:", analysis.stats)
print("segments:", analysis.segments)
print("mask px:", int(analysis.mask.sum()))

# step through: trigger pixels
work = np.where(np.isfinite(z_final), z_final, 0.0).astype(np.float64)
from astrostack.faint_detection import mesh_background
bg = mesh_background(work, box=64, filter_size=3)
workd = work - bg
trig = np.abs(workd) >= 2.0
print("trigger px:", int(trig.sum()), "trail trigger px:", int((trig & band).sum()))
seeds = S._hough_seed_segments(
    np.nonzero(trig)[0].astype(np.float64), np.nonzero(trig)[1].astype(np.float64),
    (H, W), min_votes=15, max_line_gap=6, min_length=20,
)
print("seed segments:", len(seeds), seeds[:6])
