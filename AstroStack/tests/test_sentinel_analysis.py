"""Sentinel analysis: trigger -> global Hough confirmation -> mask.

Covers DESIGN 1d (global confirmation, width gate, extension) and the
RISK_AUDIT amendments: dynamic star-core blob gate (S2-2), no per-tile
geometry (S2-5), budget reporting.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from astrostack.sentinel import (
    DEFAULT_CORE_BLOB_RADIUS,
    DEFAULT_STAR_PROTECT_RADIUS,
    SentinelBandAccumulator,
    analyze_sentinel,
    build_sentinel_groups,
    build_protected_mask,
    boxes_from_mask,
)


def _zmap_with_trail(
    seed: int,
    amplitude_sigma: float,
    size: int = 128,
    n_frames: int = 30,
    frame_noise: float = 10.0,
    trail_len: int = 60,
    trail_width: float = 1.0,
    stars: int = 0,
    slope: float = 0.4,
):
    """Synthetic sentinel z map: sky noise + optional single-frame trail."""
    rng = np.random.default_rng(seed)
    frames = rng.normal(
        100.0, frame_noise, size=(n_frames, size, size)
    )
    yy, xx = np.mgrid[0:size, 0:size]
    band = None
    if amplitude_sigma > 0:
        r0 = size * 0.25 + (xx - size * 0.15) * slope
        band = np.abs(yy - r0) <= trail_width
        band &= (xx >= size * 0.15) & (xx <= size * 0.15 + trail_len)
        frames[n_frames // 3][band] += amplitude_sigma * frame_noise
    for _ in range(stars):
        sy = float(rng.uniform(10, size - 10))
        sx = float(rng.uniform(10, size - 10))
        amp = float(rng.uniform(5, 20)) * frame_noise / np.sqrt(n_frames)
        frames += amp * np.exp(
            -((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 1.5 ** 2)
        )
    groups, _ = build_sentinel_groups(n_frames, mode="random", seed=seed)
    acc = SentinelBandAccumulator((size, size), groups, None)
    for index in range(n_frames):
        acc.observe(index, frames[index])
    z_raw, sigma_frame, m_full, n_a, n_b, _ = acc.finish()
    from astrostack.sentinel import finalize_z

    z_final, sigma_pred, _ = finalize_z(z_raw, sigma_frame, m_full, n_a, n_b)
    return z_final, band


def test_trail_detected_and_mask_covers_band():
    for seed in (11, 31, 51):
        z, band = _zmap_with_trail(seed, amplitude_sigma=30.0)
        analysis = analyze_sentinel(
            z, None, z_trig=2.0, cap_pixels=int(0.05 * z.size)
        )
        assert analysis.stats["accepted"] >= 1
        coverage = np.count_nonzero(band & analysis.mask) / int(band.sum())
        assert coverage >= 0.9
        # The confirmed mask is the geometric band, dilated once.
        assert analysis.mask.sum() >= analysis.band_mask.sum()


def test_single_frame_trail_below_per_pixel_threshold_still_found():
    # A = 8 sigma: per-pixel sentinel SNR ~1 -> most trail pixels never
    # trigger individually; only the signed band integral sees it
    # (DESIGN 1d steps 5-7; the mask must NOT be a per-pixel threshold).
    z, band = _zmap_with_trail(11, amplitude_sigma=8.0)
    analysis = analyze_sentinel(
        z, None, z_trig=2.0, cap_pixels=int(0.05 * z.size)
    )
    assert analysis.stats["accepted"] >= 1
    coverage = np.count_nonzero(band & analysis.mask) / int(band.sum())
    assert coverage >= 0.75


def test_clean_control_confirms_nothing():
    for seed in (200, 201, 202, 203, 204):
        z, _ = _zmap_with_trail(seed, amplitude_sigma=0.0)
        analysis = analyze_sentinel(z, None, z_trig=2.0)
        assert analysis.stats["accepted"] == 0
        assert analysis.mask.sum() == 0
        assert not analysis.stats["budget_exceeded"]


def test_width_gate_rejects_wide_bar():
    # An 8-px-wide bar is outside the golden rule (<= 3 px); its solid
    # trigger blob is also protected by the star-core gate, so no segment
    # is confirmed.
    rng = np.random.default_rng(17)
    n, sigma, size = 30, 10.0, 128
    frames = rng.normal(100.0, sigma, size=(n, size, size))
    yy, xx = np.mgrid[0:size, 0:size]
    bar = (yy >= 60) & (yy <= 68) & (xx >= 20) & (xx <= 110)
    frames[9][bar] += 40.0 * sigma
    groups, _ = build_sentinel_groups(n, mode="random", seed=17)
    acc = SentinelBandAccumulator((size, size), groups, None)
    for index in range(n):
        acc.observe(index, frames[index])
    from astrostack.sentinel import finalize_z

    z_raw, sigma_frame, m_full, n_a, n_b, _ = acc.finish()
    z, sigma_pred, _ = finalize_z(z_raw, sigma_frame, m_full, n_a, n_b)
    analysis = analyze_sentinel(
        z, None, z_trig=2.0, cap_pixels=int(0.10 * z.size)
    )
    assert analysis.stats["accepted"] == 0
    assert analysis.mask.sum() == 0


def test_star_cores_are_protected_not_confirmed():
    # Round star cores (registration-residual excursions) must not become
    # "segments": the blob gate protects them and the width gate rejects
    # any seed through them (RISK_AUDIT S2-2).
    z, band = _zmap_with_trail(
        23, amplitude_sigma=0.0, stars=25, n_frames=30
    )
    analysis = analyze_sentinel(
        z, None, z_trig=2.0, cap_pixels=int(0.05 * z.size)
    )
    assert analysis.stats["accepted"] == 0
    assert analysis.stats["confirmed_pixels"] == 0


def test_bright_star_rim_ring_does_not_confirm_segments():
    # A BRIGHT star's registration-residual z forms a thin high-z ANNULUS
    # around a quiet core — invisible to the blob gate.  With the level +
    # sigma maps the registration-residual veto protects the rim and no
    # segment is confirmed (measured failure mode: 5 spurious segments).
    rng = np.random.default_rng(41)
    n, sigma, size = 24, 8.0, 128
    yy, xx = np.mgrid[0:size, 0:size]
    frames = 100.0 + rng.normal(0.0, sigma, size=(n, size, size))
    frames += 900.0 * np.exp(
        -((yy - 64) ** 2 + (xx - 64) ** 2) / (2 * 4.0**2)
    )
    groups, _ = build_sentinel_groups(n, mode="random", seed=41)
    acc = SentinelBandAccumulator((size, size), groups, None)
    for index in range(n):
        acc.observe(index, frames[index])
    from astrostack.sentinel import finalize_z

    z_raw, sigma_frame, m_full, n_a, n_b, _ = acc.finish()
    z, sigma_pred, _ = finalize_z(z_raw, sigma_frame, m_full, n_a, n_b)
    analysis = analyze_sentinel(
        z,
        None,
        z_trig=2.0,
        cap_pixels=int(0.05 * z.size),
        level_map=m_full,
        sigma_map=sigma_frame,
    )
    assert analysis.stats["accepted"] == 0
    assert analysis.stats["confirmed_pixels"] == 0


def test_blob_gate_protects_compact_cores_but_never_a_thin_trail():
    rng = np.random.default_rng(29)
    size = 96
    trigger = np.zeros((size, size), dtype=bool)
    yy, xx = np.mgrid[0:size, 0:size]
    trigger |= (yy - 30) ** 2 + (xx - 30) ** 2 <= 4  # solid round core
    trigger |= (np.abs(yy - (20 + 0.4 * (xx - 10))) <= 1) & (
        (xx >= 10) & (xx <= 80)
    )  # 2-px thin trail line
    blob_cores = ndimage.binary_opening(
        trigger, structure=_disk(DEFAULT_CORE_BLOB_RADIUS)
    )
    protected = ndimage.binary_dilation(
        blob_cores, structure=_disk(DEFAULT_STAR_PROTECT_RADIUS)
    )
    core_region = (yy - 30) ** 2 + (xx - 30) ** 2 <= 36
    # Protection = dilate(blob core r=2, star r=4): the r<=6 disk is
    # covered except for isolated corner stencils of the disk structure.
    assert protected[core_region].mean() > 0.85  # core protected
    trail_line = (np.abs(yy - (20 + 0.4 * (xx - 10))) <= 0) & (
        (xx >= 15) & (xx <= 75)
    )
    assert protected[trail_line].mean() < 0.2  # thin trail NOT protected


def _disk(radius: int) -> np.ndarray:
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return (xx * xx + yy * yy) <= radius * radius


def test_budget_exceeded_reported_not_silently_clipped():
    z, band = _zmap_with_trail(11, amplitude_sigma=40.0)
    analysis = analyze_sentinel(z, None, z_trig=2.0, cap_pixels=10)
    assert analysis.stats["budget_exceeded"] is True
    # The analysis does NOT shrink the mask to the budget: the caller
    # decides the flood policy (abort vs report-only).
    assert analysis.mask.sum() > 10


def test_boxes_from_mask_merges_and_pads():
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:12, 10:40] = True
    mask[10:12, 42:60] = True  # adjacent piece -> one merged box
    boxes = boxes_from_mask(mask, pad=4, dilate=2)
    assert len(boxes) == 1
    y0, y1, x0, x1 = boxes[0]
    # The component dilates to rows 8..13, cols 8..62; pad 4 then clip.
    assert y0 == 4 and x0 == 4
    assert x1 == 64
    # A distant second component stays its own box.
    mask2 = np.zeros((64, 64), dtype=bool)
    mask2[10:12, 10:20] = True
    mask2[50:52, 50:60] = True
    assert len(boxes_from_mask(mask2, pad=4, dilate=2)) == 2


def test_build_protected_mask_is_coverage_plus_saturation():
    stack = np.ones((8, 8), dtype=np.float32)
    stack[2, 2] = np.nan  # never-sampled
    sat = np.zeros((8, 8), dtype=bool)
    sat[5, 5] = True
    protected = build_protected_mask(stack, saturation_mask=sat)
    assert protected[2, 2]
    assert not protected[0, 0]
    # Saturation is dilated by its radius.
    assert protected[5, 6]
    assert protected[6, 5]
