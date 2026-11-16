"""Card 53 / AP-23 contract: the cosmetic gate may repair defects, never sources.

Three properties, each measured on frames large enough for the *rate* to mean
something (the bug this file pins was invisible at 64x64):

1. A clean noise frame must not be repaired at any ``warm_fraction``.  A warm
   pixel is a physical site, so the flag rate is itself an acceptance metric:
   the old relative threshold ``median + f*sigma*scale`` sits ~2.1 sigma into
   the noise distribution and flagged 1.78 % of a real frame at f=0.3.
2. No pixel inside a star footprint may be replaced, whatever the amplitude of
   the star or the setting of ``warm_fraction``.  The old gate protected PSF
   *wings* (via ``centre > same_max``) but a star *core* is precisely the pixel
   that beats every same-colour neighbour, so cores were the hot gate's main
   product: 74 of 75 repairs on real data landed inside star footprints.
3. Real isolated defects must still die — "just disable it" is not a fix, the
   Helix/M45 folders do contain hot and warm sites.

PSF model: mosaic-space Gaussian, FWHM 3.5 px (measured on the Helix LP masters
by card 50 ``measure_master``), sky 1200 ADU, class MAD 59 ADU — the statistics
of one 10 s Seestar LP sub, so the thresholds are exercised at the noise level
that produced the bug.
"""
from __future__ import annotations

import numpy as np
import pytest

from astrostack.cosmetic import cosmetic_correction

SKY = 1200.0
NOISE = 59.0          # per-pixel class MAD, ADU (measured on a real LP sub)
FWHM_MOSAIC = 3.5     # px, card 50 fwhm_px on the same data
PSF_SIGMA = FWHM_MOSAIC / (2.0 * np.sqrt(2.0 * np.log(2.0)))
H = W = 1024          # 1 M px: a 1 % overreach is 10 000 pixels, not 6
STARS = [(200, 300), (200, 700), (520, 500), (820, 250), (860, 820)]
FOOTPRINT_R = 5       # px; 3.4 sigma of the PSF, where repair would move flux
WARM_SITES = [(60, 60), (60, 940), (500, 120), (940, 500), (480, 480)]


def _frame(*, stars=True, warm=0.0, hot=0.0, seed=7):
    rng = np.random.default_rng(seed)
    mosaic = (SKY + rng.normal(0.0, NOISE, (H, W))).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    if stars:
        for sy, sx in STARS:
            # 2000x the noise at the core: a bright, unsaturated star
            mosaic += (
                2000.0 * NOISE * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * PSF_SIGMA**2))
            )
    if warm:  # isolated elevated sites, well below a hot spike
        for wy, wx in WARM_SITES:
            mosaic[wy, wx] += warm * NOISE
    if hot:
        for i, (hy, hx) in enumerate([(300, 100), (700, 900), (120, 620)]):
            mosaic[hy, hx] = SKY + (8000.0 + 500.0 * i) * NOISE * (1 if hot > 0 else 0)
    return mosaic


def _in_footprint(shape):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    field = np.zeros(shape, dtype=bool)
    for sy, sx in STARS:
        field |= (yy - sy) ** 2 + (xx - sx) ** 2 <= FOOTPRINT_R**2
    return field


# --- 1. clean frames must not be repaired -----------------------------------
# Acceptance bar: <= 1e-4 of a pure-noise frame may be repaired.  This is a
# *collateral-damage bound*, not a claim that 1e-4 is free: at the 4-MAD floor
# the measured rate (4.5e-5) matches the analytic tail P(z > 4/1.13) ~ 3.2e-5,
# because the excess centre-minus-median-of-8 carries 1.13x the pixel sigma.
# Flooring higher cannot keep genuine sites, which measure ~4 MADs on this
# camera — that is why the default is 0.0 and why the real detector is the
# multi-frame repeat-site map (AP-24).  The pre-fix rate at warm_fraction=0.3
# was 1.78 % (147 281 px of 8.3 M), i.e. 180x this bound, and it cost 50 % of
# the detections in a real 4-frame stack.
@pytest.mark.parametrize("warm_fraction", [0.0, 0.15, 0.3, 0.5, 1.0])
def test_clean_noise_frame_is_not_repaired(warm_fraction):
    mosaic = _frame(stars=False, warm=0.0)
    fixed, mask = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=warm_fraction)
    rate = float(mask.sum()) / mask.size
    assert rate <= 1e-4, (
        f"warm_fraction={warm_fraction} repaired {100 * rate:.4f} % of a pure-noise "
        f"frame ({int(mask.sum())} px of {mask.size}); a warm pixel is a physical "
        f"site, not the upper tail of sky noise"
    )

    # The contract "only replaced pixels change" must survive the guards.
    np.testing.assert_array_equal(fixed[~mask], mosaic[~mask])


# --- 2. star footprints are untouchable -------------------------------------
@pytest.mark.parametrize("warm_fraction", [0.0, 0.15, 0.3, 0.5])
def test_star_cores_and_wings_are_never_replaced(warm_fraction):
    mosaic = _frame()
    _, mask = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=warm_fraction)
    field = _in_footprint(mosaic.shape)
    hit = int((mask & field).sum())
    assert hit == 0, (
        f"{hit} repaired pixels inside star footprints at warm_fraction="
        f"{warm_fraction} — replacing a PSF pixel by its same-colour median shaves "
        f"the profile (measured on real data: fwhm +14.6 %, detections -50 %)"
    )


@pytest.mark.parametrize("warm_fraction", [0.0, 0.3])
def test_star_photometry_survives_the_repair(warm_fraction):
    """The footprint test is geometric; this one is the flux it is meant to protect."""
    mosaic = _frame()
    fixed, _ = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=warm_fraction)
    for sy, sx in STARS:
        ref = mosaic[sy - 6 : sy + 7, sx - 6 : sx + 7].sum()
        got = fixed[sy - 6 : sy + 7, sx - 6 : sx + 7].sum()
        assert got >= 0.995 * ref, (
            f"star at ({sy},{sx}) lost {100 * (1 - got / ref):.2f} % of its 13x13 flux"
        )


# --- 3. real defects still die ---------------------------------------------
def test_isolated_warm_sites_are_still_repaired():
    """An isolated site ~35 sigma above sky, alone among background neighbours."""
    mosaic = _frame(stars=False, warm=35.0)
    fixed, mask = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=0.3)
    caught = [(wy, wx) for wy, wx in WARM_SITES if mask[wy, wx]]
    assert len(caught) == len(WARM_SITES), (
        f"only {len(caught)}/{len(WARM_SITES)} isolated warm sites repaired — the "
        f"star guard must not disarm genuine defects"
    )
    for wy, wx in WARM_SITES:
        assert abs(float(fixed[wy, wx]) - SKY) < 4 * NOISE, "repair must return to sky"


def test_hot_spikes_are_still_repaired_next_to_stars():
    """A hot pixel one pixel away from a star core must die while the core lives."""
    sy, sx = STARS[0]
    mosaic = _frame()
    hot_y, hot_x = sy, sx + 2
    mosaic[hot_y, hot_x] = SKY + 6000.0 * NOISE
    _, mask = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=0.3)
    assert mask[hot_y, hot_x], "hot pixel adjacent to a star must still be repaired"
    field = _in_footprint(mosaic.shape)
    field[hot_y, hot_x] = False  # the injected defect is allowed inside by design
    assert int((mask & field).sum()) == 0, "no other footprint pixel may be touched"


# --- 4. CPU/GPU twins must agree (both implement the same contract) ---------
def test_gpu_twin_matches_cpu_on_star_frames():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no GPU")
    from astrostack.cosmetic import _cosmetic_gpu

    mosaic = _frame()
    cpu_fixed, cpu_mask = cosmetic_correction(mosaic, sigma=8.0, warm_fraction=0.3)
    gpu_fixed, gpu_mask = _cosmetic_gpu(mosaic, 8.0, 0.3)
    assert int((cpu_mask ^ gpu_mask).sum()) == 0, "CPU and GPU repair masks differ"
    np.testing.assert_allclose(cpu_fixed, gpu_fixed, rtol=0, atol=1e-4)
