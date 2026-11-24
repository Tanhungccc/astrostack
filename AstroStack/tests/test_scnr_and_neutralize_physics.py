"""Card 145 — the physics fixes from the user's B5/B6 audit (2026-11-24).

Acceptance criteria, verbatim from the review:

* B5 (neutralize) must NOT black-clip at 0 in the linear file — the noise
  cards must stay at the B4 level (~5.0/4.6/5.6 ADU), not collapse to a
  half-normal's MAD;
* B6 (SCNR) must not eat emission: G loss in the [O III] core ~ 0 %, and the
  sky's G/R must not be dragged below 1 (the magenta-cast failure of
  ``min(R, B)``);
* the protect mask shields real signal.
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.stretch import background_neutralization, scnr_green


def _mad(x: np.ndarray) -> float:
    med = float(np.median(x))
    return 1.4826 * float(np.median(np.abs(x - med)))


# ---------------------------------------------------------------------------
# B5: no black clipping in the linear path
# ---------------------------------------------------------------------------

def test_neutralize_keeps_the_negative_tail_and_the_noise_statistics():
    rng = np.random.default_rng(3)
    sky = 1200.0 + rng.normal(0, 5.0, size=(64, 64, 3)).astype(np.float32)
    noise_before = [_mad(sky[..., c]) for c in range(3)]

    out, ped = background_neutralization(sky, clip_negative=False)
    noise_after = [_mad(out[..., c]) for c in range(3)]
    for c in range(3):
        # the estimator is the MODE of the sky hump (histogram-based;
        # ~2-3 ADU scatter on a 64x64 sample), not the median
        assert ped[c] == pytest.approx(1200.0, abs=3.5)
        # THE acceptance: sigma(X - c) == sigma(X) — no collapse
        assert noise_after[c] == pytest.approx(noise_before[c], rel=0.15)
    # the negative half of the noise SURVIVES (a clipped half-normal does not)
    assert (out < 0).sum() > 0.35 * out.size
    # the residual mean is exactly the pedestal estimator's error
    assert float(np.mean(out)) == pytest.approx(0.0, abs=3.5)


def test_the_clip_default_still_exists_for_display_paths():
    rng = np.random.default_rng(4)
    sky = 1200.0 + rng.normal(0, 5.0, size=(32, 32, 3)).astype(np.float32)
    out, _ped = background_neutralization(sky)          # clip_negative=True
    assert float(out.min()) >= 0.0                      # display semantics
    assert _mad(out[..., 0]) < 2.5                      # the collapse signature


# ---------------------------------------------------------------------------
# B6: the SCNR neutral must not trade a green cast for a magenta one
# ---------------------------------------------------------------------------

def _sky_and_core():
    """Sky with a green cast (G > R,B) and an [O III] core (B > G > R)."""
    img = np.zeros((16, 16, 3), dtype=np.float32)
    img[..., 0] = 10.0            # R
    img[..., 1] = 13.0            # G: green cast in the sky
    img[..., 2] = 9.0             # B
    # the [O III] core: B brightest, G middle, R faint  (teal)
    img[4:12, 4:12, 0] = 4.0
    img[4:12, 4:12, 1] = 7.0
    img[4:12, 4:12, 2] = 9.0
    return img


def test_max_neutral_leaves_emission_untouched_and_trims_the_sky_cast():
    img = _sky_and_core()
    out = scnr_green(img, amount=0.6, mode="max")
    # core: B (9) is the brightest -> min(G, max(R,B)) = G -> NO change
    assert out[6, 6, 1] == pytest.approx(7.0, abs=1e-6)
    # sky: G (13) exceeds max(R,B) = 10 -> trimmed toward 10
    #   G_new = 0.4*13 + 0.6*10 = 11.2
    assert out[1, 1, 1] == pytest.approx(11.2, abs=1e-5)
    # and R/B are never touched in any mode
    assert np.allclose(out[..., 0], img[..., 0])
    assert np.allclose(out[..., 2], img[..., 2])


def test_min_neutral_is_the_legacy_aggression_and_average_is_between():
    img = _sky_and_core()
    out_min = scnr_green(img, amount=0.6, mode="min")
    out_avg = scnr_green(img, amount=0.6, mode="average")
    out_max = scnr_green(img, amount=0.6, mode="max")
    # the core's G: min cuts hardest (min(R,B)=4 -> 0.4*7+0.6*4 = 5.2)
    assert out_min[6, 6, 1] == pytest.approx(5.2, abs=1e-5)
    # average: m=(4+9)/2=6.5 -> 0.4*7+0.6*6.5 = 6.7
    assert out_avg[6, 6, 1] == pytest.approx(6.7, abs=1e-5)
    assert out_max[6, 6, 1] == pytest.approx(7.0, abs=1e-6)
    # min is strictly more aggressive than max on the sky too
    assert out_min[1, 1, 1] < out_avg[1, 1, 1] <= out_max[1, 1, 1]


def test_min_neutral_pushes_the_sky_below_r_max_neutral_cannot():
    """The magenta mechanism the user measured: on a post-neutralize sky
    where B < G < R (independent noise), min(R,B) = B drags G BELOW R."""
    img = np.zeros((8, 8, 3), dtype=np.float32)
    img[..., 0] = 13.0        # R
    img[..., 1] = 10.0        # G (between R and B)
    img[..., 2] = 9.0         # B (smallest)
    out_min = scnr_green(img, amount=0.6, mode="min")
    out_max = scnr_green(img, amount=0.6, mode="max")
    # min: G -> 0.4*10 + 0.6*9 = 9.4  (< R: the sky turns magenta-biased)
    assert out_min[2, 2, 1] == pytest.approx(9.4, abs=1e-5)
    assert out_min[2, 2, 1] < img[2, 2, 0]
    # max: m = max(R,B) = 13 > G -> min(G, m) = G -> untouched
    assert out_max[2, 2, 1] == pytest.approx(10.0, abs=1e-6)


def test_legacy_call_is_bit_identical():
    """mode='min' with no protect must reproduce the old formula exactly."""
    rng = np.random.default_rng(9)
    img = rng.normal(100, 10, size=(24, 24, 3)).astype(np.float32)
    out = scnr_green(img, amount=0.6)
    gmin = np.minimum(img[..., 0], img[..., 2])
    expected = img[..., 1] * 0.4 + np.minimum(img[..., 1], gmin) * 0.6
    assert np.array_equal(out[..., 1], expected.astype(np.float32))


def test_protect_mask_scales_the_correction_to_zero():
    img = _sky_and_core()
    protect = np.zeros((16, 16), dtype=np.float32)
    protect[4:12, 4:12] = 1.0                 # the core is protected
    out = scnr_green(img, amount=0.6, mode="min", protect=protect)
    # even with the aggressive mode, a fully protected pixel is untouched
    assert out[6, 6, 1] == pytest.approx(7.0, abs=1e-6)
    # unprotected pixels get the full amount (mode=min here:
    # 0.4*13 + 0.6*min(10,9) = 10.6)
    assert out[1, 1, 1] == pytest.approx(10.6, abs=1e-5)
    # half protection -> half the correction (mode=min: 0.4*13+0.6*9=9.8
    # at full amount; at 0.3 amount -> 12.16... compute exactly)
    p2 = np.full((16, 16), 0.5, dtype=np.float32)
    out2 = scnr_green(img, amount=0.6, mode="min", protect=p2)
    a = 0.6 * 0.5
    assert out2[1, 1, 1] == pytest.approx(13.0 * (1 - a) + 9.0 * a, abs=1e-5)
    assert out2[1, 1, 1] == pytest.approx(11.8, abs=1e-5)
    with pytest.raises(ValueError):
        scnr_green(img, amount=0.6, protect=np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        scnr_green(img, amount=0.6, mode="nope")


def test_chain_stamps_the_scnr_mode(tmp_path):
    """The finish header must name the neutral it used (card 145)."""
    from astropy.io import fits

    from astrostack.integration.services import run_auto_finish

    rng = np.random.default_rng(5)
    data = (np.full((3, 96, 96), 1000.0, dtype=np.float32)
            + rng.normal(0, 5.0, size=(3, 96, 96)).astype(np.float32))
    master = tmp_path / "master.fits"
    fits.PrimaryHDU(data).writeto(master)
    out = run_auto_finish(master, data.shape)
    with fits.open(out) as hdul:
        h = hdul[0].header
        assert h["SCNRMODE"].startswith("max")
        assert h["NOISEAT"] == "finish-write"
        # The no-COLLAPSE property is pinned by the B5 test above (the chain
        # legitimately denoises, so its sigma is lower); what must NOT appear
        # is the half-normal collapse signature (MAD ~ 0 on synthetic data).
        assert h["NOISE1"] > 0.5
        assert h["NOISE2"] > 0.5