"""Debug: protected mask + analysis with stars present (smoke replica)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from astrostack import sentinel as S  # noqa: E402

rng = np.random.default_rng(11)
N, sigma = 50, 20.0
H = W = 256
yy, xx = np.mgrid[0:H, 0:W]

groups = S.build_sentinel_groups(N, mode="random", seed=None)[0]
stars = []
for i in range(20):
    sy = float(rng.uniform(20, 236))
    sx = float(rng.uniform(20, 236))
    amp = float(rng.uniform(3, 10)) * sigma / np.sqrt(N)
    stars.append((sy, sx, amp))

frames = rng.normal(100.0, sigma, size=(N, H, W))
for sy, sx, amp in stars:
    frames += amp * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 1.5 ** 2))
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

protected = S.build_protected_mask(stack, sigma_map=sigma_pred / 2.0)
print("protected px:", int(protected.sum()), "of", H * W)
print("trail protected px:", int((protected & band).sum()))

analysis = S.analyze_sentinel(z_final, protected, z_trig=2.0, cap_pixels=int(0.01 * H * W))
print("stats:", analysis.stats)
print("segments:", len(analysis.segments))
print("mask px:", int(analysis.mask.sum()))
