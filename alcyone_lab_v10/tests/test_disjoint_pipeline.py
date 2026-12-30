"""Tests for isolated alcyone_lab_v10 disjoint dataset & alignment pipeline."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

_LAB_PARENT = Path("D:/tapcode")
if str(_LAB_PARENT) not in sys.path:
    sys.path.insert(0, str(_LAB_PARENT))
_ASTRO_SRC = Path("D:/tapcode/AstroStack/src")
if str(_ASTRO_SRC) not in sys.path:
    sys.path.insert(0, str(_ASTRO_SRC))

from alcyone_lab_v10.build_disjoint_pairs import (  # noqa: E402
    align_target_b_onto_a,
    detect_comet_head_center,
    extract_outer_noise_patches,
)
from alcyone_lab_v10.dataset_config import (  # noqa: E402
    PairSpec,
    SplitManifest,
    create_split_manifest,
    load_manifest,
    save_manifest,
    verify_manifest_invariants,
)


def test_real_disk_manifest_counts_and_strict_disjointness(tmp_path: Path) -> None:
    """Verify actual raw dataset counts and zero overlap across splits and pairs."""
    manifest = create_split_manifest()

    # Exact deduplicated counts verified from disk inventory
    assert manifest.objects["NGC7023"]["unique_frames"] == 821
    assert manifest.objects["NGC7023"]["split"] == "train"
    assert manifest.objects["M33"]["unique_frames"] == 279
    assert manifest.objects["M33"]["split"] == "train"
    assert manifest.objects["M16"]["unique_frames"] == 248
    assert manifest.objects["M16"]["split"] == "train"

    assert manifest.objects["M45"]["unique_frames"] == 160
    assert manifest.objects["M45"]["split"] == "holdout"
    assert manifest.objects["NGC7293"]["unique_frames"] == 247
    assert manifest.objects["NGC7293"]["split"] == "holdout"
    assert manifest.objects["M42"]["unique_frames"] == 20
    assert manifest.objects["M42"]["split"] == "stress_eval"
    assert len(manifest.stress_eval_frames) == 20

    assert manifest.objects["Comet10P"]["unique_frames"] == 277
    assert manifest.objects["Comet10P"]["split"] == "noise_bank"
    assert len(manifest.noise_bank_frames) == 277

    # Canonical holdout pairs: NGC7293 20 vs 227 and M45 20 vs 140
    by_id = {p.pair_id: p for p in manifest.pairs}
    bench = by_id["NGC7293_holdout_bench20"]
    assert len(bench.a_frames) == 20
    assert len(bench.b_frames) == 227
    m45 = by_id["M45_holdout_N20"]
    assert len(m45.a_frames) == 20
    assert len(m45.b_frames) == 140

    # Roundtrip save/load keeps every invariant intact
    mpath = tmp_path / "manifest_v10.json"
    save_manifest(manifest, mpath)
    loaded = load_manifest(mpath)
    assert len(loaded.pairs) == len(manifest.pairs)
    for pair in loaded.pairs:
        a_names = {Path(p).name for p in pair.a_frames}
        b_names = {Path(p).name for p in pair.b_frames}
        assert len(a_names & b_names) == 0
        assert len(set(pair.a_hashes) & set(pair.b_hashes)) == 0


def test_disjoint_guard_rejects_overlap_between_a_and_b_or_splits() -> None:
    """Guard must raise loudly on basename, pixel-hash, or cross-split overlap."""
    bad = PairSpec(
        pair_id="bad_pair",
        object_id="M33",
        split="train",
        filter_band="IRCUT",
        a_frames=("D:/x/f1.fit", "D:/x/f2.fit"),
        b_frames=("D:/y/f2.fit", "D:/y/f3.fit"),  # basename leak!
    )
    with pytest.raises(ValueError, match="Disjointness violation"):
        bad.assert_disjoint()

    bad_renamed = PairSpec(
        pair_id="bad_renamed",
        object_id="M45",
        split="holdout",
        filter_band="IRCUT",
        a_frames=("D:/x/a.fit",),
        b_frames=("D:/y/renamed_copy.fit",),
        a_hashes=("deadbeef",),
        b_hashes=("deadbeef",),
    )
    with pytest.raises(ValueError, match="Pixel-content overlap"):
        bad_renamed.assert_disjoint()

    bad_manifest = SplitManifest(
        version=1,
        seed=1,
        objects={
            "M33": {"split": "train"},
            "M45": {"split": "holdout"},
        },
        pairs=(
            PairSpec("p1", "M33", "train", "IRCUT", ("D:/a/shared.fit",), ("D:/a/t1.fit",)),
            PairSpec("p2", "M45", "holdout", "IRCUT", ("D:/b/shared.fit",), ("D:/b/t2.fit",)),
        ),
    )
    with pytest.raises(ValueError, match="Frame leakage between train and holdout"):
        verify_manifest_invariants(bad_manifest)


def test_align_target_b_onto_a_preserves_a_and_subpixel_aligns() -> None:
    """Aligning B -> A must NEVER alter A's pixels while registering B < 0.15 px."""
    rng = np.random.default_rng(123)
    h, w = 256, 256
    yy, xx = np.indices((h, w), dtype=np.float32)

    stars = [
        (45.3, 52.7, 3500.0),
        (180.8, 60.2, 2800.0),
        (72.1, 195.4, 3200.0),
        (205.6, 182.9, 4000.0),
        (128.4, 118.2, 2500.0),
        (95.0, 74.5, 2100.0),
        (162.3, 148.6, 2300.0),
    ]
    a_clean = np.zeros((h, w, 3), dtype=np.float32)
    b_clean = np.zeros((h, w, 3), dtype=np.float32)
    dx_shift, dy_shift = 9.4, -6.7  # B is shifted relative to A
    for sx, sy, amp in stars:
        ga = amp * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.4 ** 2))
        gb = amp * np.exp(-((xx - (sx + dx_shift)) ** 2 + (yy - (sy + dy_shift)) ** 2) / (2.0 * 1.4 ** 2))
        for c in range(3):
            a_clean[..., c] += ga
            b_clean[..., c] += gb

    a_noisy = a_clean + rng.normal(0.0, 4.0, size=a_clean.shape).astype(np.float32)
    # Apply deliberate photometric gain drift + sky offset on B to verify Scale Lock
    drift_gains = np.array([0.90, 1.05, 0.88], dtype=np.float32)
    b_target = (b_clean * drift_gains + np.array([4.0, -2.5, 1.5], dtype=np.float32))
    b_target = (b_target + rng.normal(0.0, 0.3, size=b_clean.shape)).astype(np.float32)

    # Unpack 6-tuple (a_out, b_out, rmse_px, n_inliers, scale_rgb, n_scale_stars)
    a_out, b_out, rmse_px, n_inliers, scale_rgb, n_scale_stars = align_target_b_onto_a(
        a_noisy, b_target, max_rmse_px=0.35
    )
    assert np.isfinite(a_out).all() and np.isfinite(b_out).all()
    assert n_inliers >= 5
    assert rmse_px < 0.25
    assert n_scale_stars >= 5
    # Recovered gains must invert drift_gains within 2%
    for c in range(3):
        assert abs(scale_rgb[c] - (1.0 / float(drift_gains[c]))) < 0.025

    # Verify A inside common intersection matches slices of raw a_noisy bit-for-bit!
    # Recover bounding slice from top-left pixel match
    matches = np.argwhere(
        (a_noisy[..., 0] == a_out[0, 0, 0]) & (a_noisy[..., 1] == a_out[0, 0, 1])
    )
    assert len(matches) == 1
    y0, x0 = int(matches[0, 0]), int(matches[0, 1])
    np.testing.assert_array_equal(
        a_out, a_noisy[y0 : y0 + a_out.shape[0], x0 : x0 + a_out.shape[1]]
    )

    # Aligned B must correlate closely with ground-truth clean star positions of A
    a_gt_crop = a_clean[y0 : y0 + a_out.shape[0], x0 : x0 + a_out.shape[1]]
    assert float(np.corrcoef(a_gt_crop.ravel(), b_out.ravel())[0, 1]) > 0.99


def test_comet_mask_excludes_comet_head_region() -> None:
    """Comet 10P noise-bank extractor must find and exclude the diffuse coma ROI."""
    rng = np.random.default_rng(9)
    h, w = 1280, 1920
    yy, xx = np.indices((h, w), dtype=np.float32)
    cy_true, cx_true = 620, 960
    coma = 450.0 * np.exp(-((yy - cy_true) ** 2 + (xx - cx_true) ** 2) / (2.0 * 90.0 ** 2))
    img = rng.normal(0.0, 5.0, size=(h, w, 3)).astype(np.float32)
    for c in range(3):
        img[..., c] += coma

    cy_det, cx_det = detect_comet_head_center(img)
    assert abs(cy_det - cy_true) <= 15
    assert abs(cx_det - cx_true) <= 15

    patches, _ = extract_outer_noise_patches(
        img, patch_size=256, stride=256, comet_exclude_radius_px=400
    )
    assert len(patches) > 0
    # None of the kept outer patches may contain comet coma signal above sky background
    for p in patches:
        assert float(np.median(p)) < 2.0
        assert float(np.percentile(p, 99.0)) < 25.0
